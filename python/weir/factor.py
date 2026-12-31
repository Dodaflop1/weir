"""Judging a factor: what each quantile bucket earned, outside ``@signal`` (design 0024, §3.6).

``quantile_report(buckets, prices)`` takes the buckets a Weir backtest assigned
(``weir.cs_bucket``) and what happened to the prices next, so like
``weir.research`` it may look ahead: it runs after the signal.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import checks
from .diagnostics import WeirWarning

__all__ = ["quantile_report", "QuantileReport"]

ENTRIES = ("next_open", "close")
EMPTY_SHARE = 0.05  # W0921: a bucket empty in more than this share of the periods


def quantile_report(buckets, prices, *, rebalance=None, entry="next_open", signal=None, cost=0.0, k=None, periods=None,
                    actions=None):
    """The return of each quantile bucket from one rebalance to the next, and of the top one minus the bottom one.

    ``buckets``: a Series indexed by (timestamp, instrument) with whole numbers
    from 1 to ``k``, or NaN: a ``cs_bucket`` output of a backtest, or of
    ``backtest(live.log)``. Buckets computed any other way are accepted too, but
    then nothing has checked them for lookahead.
    ``prices``: the panel the backtest ran on, a DataFrame with the same kind of
    index and the columns ``close`` and, for ``entry="next_open"``, ``open``.
    ``rebalance``: a condition per timestamp, or per (timestamp, instrument),
    true if it is for any instrument. Without it, every timestamp with a bucket.
    ``entry``: ``"next_open"`` (the default) trades at the open of the next
    timestamp in the panel, as ``@portfolio`` does; ``"close"`` at the
    rebalance's own close, for comparison with published research.
    ``signal``: the raw signal, for the rank correlation with the returns (``ic``).
    ``cost``: a fraction of what the top-minus-bottom book trades, for
    ``net_spread``: an estimate. Real costs come from a ``@portfolio``.
    ``k``: the number of buckets, the largest one seen unless given.
    ``periods``: rebalances per year, counted from the first one to the last unless given: about 52 for weekly
    ones, 261 for every weekday.
    ``actions``: the splits, if ``prices`` are the ones that traded: the table that ``backtest(actions=)`` takes.
    Without it the prices must be split-adjusted, or a 2-for-1 split reads as a loss of half. The
    table's dividends and rolls are ignored: neither is added to the returns.

    A period runs from one rebalance to the next, the last one to the panel's
    last timestamp. An instrument without a price to enter at is counted in
    ``missed`` and left out. One whose data ends during the period exits at its
    last close and is counted in ``delisted``: leaving it out would be
    survivorship bias. One without a row at the exit is valued at its last close
    before it. A bucket's return is the plain mean of its instruments': an equal
    weight portfolio, held. Returns a :class:`QuantileReport`."""
    import pandas as pd

    if entry not in ENTRIES:
        raise ValueError(f"entry={entry!r}: use \"next_open\" or \"close\"")
    b = _panel_series(buckets, "buckets")
    need = ["close"] if entry == "close" else ["open", "close"]
    if not isinstance(prices, pd.DataFrame) or prices.index.nlevels != 2:
        raise TypeError("`prices` must be a DataFrame indexed by (timestamp, instrument)")
    lost = [c for c in need if c not in prices.columns]
    if lost:
        raise KeyError(f"`prices` has no column {lost[0]!r}, which entry={entry!r} needs")
    if prices.index.has_duplicates:
        raise ValueError("`prices` has two rows for one instrument at one timestamp")
    for index, name in ((b.index, "buckets"), (prices.index, "prices")):
        checks.index_way(index, name)
    if actions is not None:
        prices = _in_first_shares(prices[need], actions)
    if not cost >= 0.0 or math.isinf(cost):
        raise ValueError(f"cost={cost!r}: use a fraction of the turnover, such as 0.001")
    values = b.to_numpy()
    on = ~np.isnan(values)
    if not on.any():
        raise ValueError("`buckets` has no bucket: every value is NaN")
    if np.any(values[on] != np.floor(values[on])) or values[on].min() < 1:
        raise ValueError("`buckets` must hold whole numbers from 1 (the lowest), or NaN, as `cs_bucket` gives them; "
                         "`pd.qcut(labels=False)` counts from 0")
    top = int(values[on].max())
    k = top if k is None else k
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < max(2, top):
        raise ValueError(f"k={k!r}: use a whole number of buckets, at least 2 and at least the largest bucket ({top})")
    k = int(k)

    grid = _Grid(prices, entry)
    times = b.index.get_level_values(0)
    starts = _rebalances(rebalance, b, on)
    starts = starts[starts < grid.times[-1]]  # a rebalance on the last timestamp has no period
    if not len(starts):
        raise ValueError("no rebalance comes before the panel's last timestamp")
    P = len(starts)
    ends = starts[1:].append(pd.DatetimeIndex([grid.times[-1]]) if isinstance(starts, pd.DatetimeIndex)
                             else pd.Index([grid.times[-1]]))
    # every member of a bucket at a rebalance: its period, instrument and bucket
    at = starts.get_indexer(times)
    rows = np.flatnonzero(on & (at >= 0))
    period, bucket = at[rows], values[rows].astype(np.int64) - 1
    lane = grid.lanes.get_indexer(b.index.get_level_values(1)[rows])
    ret, missed, delisted = grid.returns(period, lane, starts, ends)

    index = pd.Index(starts, name="rebalance")
    names = pd.RangeIndex(1, k + 1, name="bucket")

    def table(weights=None, where=slice(None), dtype=float):
        w = None if weights is None else weights[where]
        cells = np.bincount(period[where] * k + bucket[where], weights=w, minlength=P * k)
        return pd.DataFrame(cells.reshape(P, k).astype(dtype), index=index, columns=names)

    entered = ~missed
    counts = table(where=entered, dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = table(ret, entered) / counts
    spread = (returns[k] - returns[1]).rename("spread")
    book = np.zeros((P, len(grid.lanes) + 1))  # the last column takes instruments the panel doesn't have: all missed
    signs = np.where(bucket == k - 1, 1.0, np.where(bucket == 0, -1.0, 0.0))
    leg = entered & (signs != 0.0) & spread.notna().to_numpy()[period]
    book[period[leg], lane[leg]] = signs[leg] / counts.to_numpy()[period[leg], bucket[leg]]
    moved = np.zeros_like(book)
    moved[period[leg], lane[leg]] = ret[leg]
    ic = None
    if signal is not None:
        s = _panel_series(signal, "signal").reindex(b.index[rows]).to_numpy()
        ic = pd.Series([_rank_correlation(s[m], ret[m]) for m in _by_period(period, P)], index=index, name="ic")
    turnover = _turnover(period, lane, bucket, P, k, len(grid.lanes) + 1)
    traded = pd.Series(_book_turnover(book, moved), index=index, name="spread_turnover")
    report = QuantileReport(
        returns=returns, counts=counts, missed=table(where=missed, dtype=np.int64),
        delisted=table(where=delisted, dtype=np.int64), spread=spread,
        turnover=pd.DataFrame(turnover, index=index, columns=names), spread_turnover=traded,
        net_spread=(spread - cost * traded).rename("net_spread"), ic=ic, k=k, entry=entry,
        periods=_periods_per_year(starts, ends) if periods is None else periods, _ends=ends)
    empty = (counts == 0).mean()
    worst = empty[empty > EMPTY_SHARE]
    if len(worst):
        from .engine_py import _user_stacklevel
        which = ", ".join(f"{n} ({share:.0%})" for n, share in worst.items())
        warnings.warn(f"W0921: buckets that are empty in more than {EMPTY_SHARE:.0%} of the {P} periods: {which}. Their "
                      "mean covers the other periods only; use fewer buckets, or a signal with fewer equal values",
                      WeirWarning, stacklevel=_user_stacklevel())
    return report


class QuantileReport:
    """What :func:`quantile_report` found. One row per rebalance, one column per bucket (1 the lowest):

    * ``returns``: the bucket's return over the period, NaN when it is empty;
    * ``counts``, ``missed``, ``delisted``: how many instruments it held, had no price to enter at, and
      exited at their last close;
    * ``turnover``: the share of its instruments that weren't in it at the rebalance before.

    One value per rebalance: ``spread``, the top bucket's return less the bottom one's; ``spread_turnover``, what
    that long/short book trades at the rebalance, as a share of its equity; ``net_spread``, the spread less
    ``cost`` times that; and ``ic``, the rank correlation of the signal and the returns (None without ``signal=``).
    ``k``, ``entry`` and ``periods`` (rebalances per year) are what it was made with."""

    def __init__(self, *, returns, counts, missed, delisted, spread, turnover, spread_turnover, net_spread, ic, k,
                 entry, periods, _ends):
        self.returns, self.counts, self.missed, self.delisted = returns, counts, missed, delisted
        self.spread, self.turnover, self.spread_turnover = spread, turnover, spread_turnover
        self.net_spread, self.ic, self.k, self.entry, self.periods = net_spread, ic, k, entry, periods
        self._ends = _ends

    def cumulative(self):
        """The growth of 1 in each bucket and in the spread (column ``"spread"``), from the first rebalance to the
        end of the last period. A period in which a bucket is empty, or the spread has an empty side, is cash."""
        import pandas as pd
        r = self.returns.fillna(0.0)
        growth = pd.concat([r, self.spread.fillna(0.0)], axis=1).to_numpy()
        grown = np.vstack([np.ones(self.k + 1), np.cumprod(1.0 + growth, axis=0)])
        index = self.returns.index[:1].append(pd.Index(self._ends)).rename("time")
        return pd.DataFrame(grown, index=index, columns=[*self.returns.columns, "spread"])

    def summary(self):
        """One row per bucket and one for the spread: ``mean`` (per period), ``annualised`` (compounded), ``t``
        (the mean over its standard error; the periods don't overlap) and ``periods``, how many it counts: those in
        which the bucket held something, and for the spread those in which both its buckets did. For the spread also
        its Sharpe ratio with Lo's 95% interval, over the same periods (``weir.research.stats`` on the compounded
        spread), and ``monotonicity``, the rank correlation of the buckets' numbers and their mean returns: 1 when
        every bucket earned more than the one below it."""
        import pandas as pd

        from .research import stats
        rows = {}
        for name, r in [*((f"Q{b}", self.returns[b]) for b in self.returns), (f"Q{self.k}-Q1", self.spread)]:
            r = r.dropna().to_numpy()
            n = len(r)
            sd = r.std(ddof=1) if n > 1 else math.nan
            growth = float(np.prod(1.0 + r)) if n and (r > -1.0).all() else 0.0 if n else math.nan
            with np.errstate(over="ignore"):  # a few minutes' gain, held for a year, can be more than a float holds
                annualised = float(np.float64(growth) ** (self.periods / n)) - 1.0 if n else math.nan
            rows[name] = {"mean": r.mean() if n else math.nan, "annualised": annualised,
                          "t": r.mean() / (sd / math.sqrt(n)) if sd > 0 else math.nan, "periods": n}
        out = pd.DataFrame(rows).T.astype({"periods": int})
        both = self.spread.notna().to_numpy()  # an empty period is cash in `cumulative`, but no return to judge
        times = self.spread.index[:1].append(self._ends[both])
        grown = pd.Series(np.cumprod([1.0, *(1.0 + self.spread[both])]), index=times)
        st = stats(grown, [], 1.0, periods=self.periods, freq=None)
        last = out.index[-1]
        for c in ("sharpe", "sharpe_lo", "sharpe_hi"):
            out.loc[last, c] = st[c]
        means = out["mean"].iloc[:-1].to_numpy()
        out.loc[last, "monotonicity"] = _rank_correlation(np.arange(self.k, dtype=float), means, 2)
        return out

    def __repr__(self) -> str:
        return f"<weir QuantileReport: {self.k} buckets, {len(self.returns)} periods, entry={self.entry!r}>"


class _Grid:
    """The panel's prices by timestamp and instrument, and where each instrument's data ends."""

    def __init__(self, prices, entry):
        close = prices["close"].astype(float).unstack().sort_index()
        self.times, self.lanes, self.entry = close.index, close.columns, entry
        self.held = close.ffill().to_numpy()  # the last close at or before each timestamp
        traded = close if entry == "close" else prices["open"].astype(float).unstack().reindex(
            index=close.index, columns=close.columns)
        self.trade = traded.to_numpy()
        present = close.notna().to_numpy()
        T = len(self.times)
        self.last = np.where(present.any(axis=0), T - 1 - present[::-1].argmax(axis=0), -1)

    def returns(self, period, lane, starts, ends):
        """``(return, missed, delisted)`` of each member: an instrument in a bucket at a rebalance."""
        after = self.times.searchsorted(starts, side="right")  # the first row after each rebalance
        out = self.times.searchsorted(ends, side="right")
        known = lane >= 0
        j = np.where(known, lane, 0)
        if self.entry == "close":
            i, x = self.times.get_indexer(starts)[period], out[period] - 1
            X = self.held[x, j]  # the close there, or the last one before it
        else:
            out[-1] = len(self.times) - 1  # the last period ends at the panel's last close, not at an open after it
            i, x = after[period], out[period]
            final = period == len(starts) - 1
            opened = np.where(final, np.nan, self.trade[x, j])
            X = np.where(np.isnan(opened), self.held[np.where(final, x, x - 1), j], opened)
        E = np.where(known & (i >= 0), self.trade[i, j], np.nan)
        delisted = known & (self.last[j] < x)
        missed = ~((E > 0.0) & np.isfinite(E))
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.where(missed, np.nan, X / E - 1.0)
        return ret, missed, delisted & ~missed


def _in_first_shares(prices, actions):
    """``prices`` times the shares that one share at the instrument's first row has become, so a split is no return."""
    from .actions import split_column
    with warnings.catch_warnings():
        # W0911, an action announced late, is about what a signal knew: the report looks back, and the split was one
        warnings.filterwarnings("ignore", message="W0911")
        split = split_column(prices, actions)
    split = split.unstack().sort_index().fillna(1.0)
    shares = split.cumprod().stack().reindex(prices.index)
    return prices.mul(shares, axis=0)


def _panel_series(x, name):
    import pandas as pd
    if not isinstance(x, pd.Series) or x.index.nlevels != 2:
        raise TypeError(f"`{name}` must be a Series indexed by (timestamp, instrument), such as one output of a "
                        "panel's backtest")
    if x.index.has_duplicates:
        raise ValueError(f"`{name}` has two values for one instrument at one timestamp")
    return x.astype(float)


def _rebalances(rebalance, buckets, on):
    """The timestamps to rebalance at, sorted."""
    import pandas as pd
    if rebalance is None:
        return buckets.index.get_level_values(0)[on].unique().sort_values()
    if not isinstance(rebalance, pd.Series):
        raise TypeError("`rebalance` must be a Series of conditions, by timestamp or by (timestamp, instrument)")
    yes = rebalance.astype(float).fillna(0.0) != 0.0
    return yes.index.get_level_values(0)[yes.to_numpy()].unique().sort_values()


def _periods_per_year(starts, ends):
    import pandas as pd
    if not isinstance(starts, pd.DatetimeIndex):
        raise ValueError("pass `periods=`, the rebalances per year: these timestamps aren't dates")
    # the last period may be cut short by the panel's end, so it counts only when it is the only one
    n, span = (len(starts) - 1, starts[-1] - starts[0]) if len(starts) > 1 else (1, ends[0] - starts[0])
    rate = n * (pd.Timedelta(days=365.25) / span)
    return round(rate) if rate >= 1.0 else rate  # 0.5 for a rebalance every two years


def _by_period(period, P):
    order = np.argsort(period, kind="stable")
    return np.split(order, np.searchsorted(period[order], np.arange(1, P)))


def _rank_correlation(a, b, least=3) -> float:
    """Spearman's correlation where both are finite, ties sharing their average rank; NaN with fewer than ``least``."""
    import pandas as pd
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < least:
        return math.nan
    a, b = (pd.Series(v[m]).rank().to_numpy() for v in (a, b))
    a, b = a - a.mean(), b - b.mean()
    size = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / size) if size > 0 else math.nan


def _turnover(period, lane, bucket, P, k, N):
    """Per period and bucket, the share of its instruments that weren't in it at the rebalance before."""
    held = np.full((P, N), -1, dtype=np.int64)
    held[period, lane] = bucket
    out = np.full((P, k), np.nan)
    for b in range(k):
        here = held == b
        n = here[1:].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[1:, b] = np.where(n > 0, (here[1:] & ~here[:-1]).sum(axis=1) / n, np.nan)
    return out


def _book_turnover(book, moved):
    """``sum |target - drifted weight|`` at each rebalance: the weights before it, moved by their returns."""
    grown = book * (1.0 + moved)
    equity = 1.0 + (book * moved).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        drifted = np.where(equity > 0.0, grown / equity, np.nan)
    before = np.vstack([np.zeros((1, book.shape[1])), drifted[:-1]])
    return np.abs(book - before).sum(axis=1)
