"""Evaluation helpers that are *allowed* to look into the future.

Signals must be causal, but judging a signal means comparing it with what
happened next. These helpers live outside ``@signal`` on purpose: they work on
plain numpy arrays, after the signal has been computed.
"""

from __future__ import annotations

import numpy as np


def forward_returns(prices, k: int = 1) -> np.ndarray:
    """Simple return over the *next* ``k`` ticks: ``p[t+k] / p[t] - 1`` (NaN for the last ``k``)."""
    p = np.asarray(prices, dtype=np.float64)
    out = np.full_like(p, np.nan)
    if k < len(p):
        out[:-k] = p[k:] / p[:-k] - 1.0
    return out


def information_coefficient(signal_values, fwd_returns, method: str = "spearman") -> float:
    """Correlation between a signal and forward returns over rows where both are finite."""
    s = np.asarray(signal_values, dtype=np.float64)
    r = np.asarray(fwd_returns, dtype=np.float64)
    m = np.isfinite(s) & np.isfinite(r)
    if m.sum() < 3:
        return float("nan")
    s, r = s[m], r[m]
    if method == "spearman":
        s = np.argsort(np.argsort(s)).astype(np.float64)
        r = np.argsort(np.argsort(r)).astype(np.float64)
    return float(np.corrcoef(s, r)[0, 1])


def stats(equity, trade_pnl, capital: float, periods: int = 252, freq: str | None = "B") -> dict:
    """Summary of a backtest.

    ``equity``: mark-to-market equity per bar (a pandas Series; with a
    DatetimeIndex it is resampled to ``freq`` first, otherwise each bar is one
    period). ``trade_pnl``: net P&L per closed trade. ``periods``: periods per
    year, for annualising.

    Sharpe uses Lo's (2002) standard error, ``sqrt((1 + SR^2 / 2) / n)``, for a
    95% interval. ``halves`` is the Sharpe of the first and second half of the
    sample: a strategy that only worked once shows up there.

    **A ruined account.** Weir's brokers have no margin call or liquidation, so
    equity can reach zero or go below it (a short with no stop, say). Returns
    then mean nothing: from -$10,000 to -$20,000 would read as +100%. So an
    account is *ruined* at the first bar whose equity is zero or below:
    ``ruined`` is that bar's index label (None if it never happens), its return
    is -100%, and nothing after it counts. The Sharpe ratio, its interval and
    ``halves`` are computed up to that bar, and ``max_drawdown_pct`` is -100.
    The half that holds the ruin always counts its -100%: when the ruin is the
    only point of the second half (its first bar, or its first period after
    resampling), it joins the first half, and the second half is NaN; a half
    that starts after the ruin is NaN too. A Sharpe ratio needs two returns, so
    an account ruined on its first or second period has a NaN Sharpe (there is
    no spread to measure); ``ruined`` and the drawdown still show the ruin. ``return_pct`` stays the true final
    equity against ``capital``, so the size of the loss is still visible. A
    ruined account warns W0910.
    """
    return _stats(equity, trade_pnl, capital, periods, freq)


def _stats(equity, trade_pnl, capital: float, periods: int = 252, freq: str | None = "B", last=None) -> dict:
    """``stats``; ``last``, if given, stands in for ``e.resample(freq).last()``
    and must return the same series (a sweep's cached bins, design 0017 §5.3)."""
    import math
    import os
    import sys
    import warnings

    import pandas as pd

    from .diagnostics import WeirWarning

    eq = pd.Series(equity).astype(float)
    pnl = np.asarray(trade_pnl, dtype=np.float64)
    at_or_below = np.flatnonzero(eq.to_numpy() <= 0.0)
    ruined = None
    live = eq                                    # the equity that counts: all of it, or up to the ruin
    if len(at_or_below):
        k = int(at_or_below[0])
        ruined = eq.index[k]
        live = eq.iloc[:k + 1].copy()
        live.iloc[k] = 0.0                       # a return of -100% at the ruin, whatever the equity there
        if isinstance(ruined, np.integer):
            ruined = int(ruined)
        # point the warning at the user's call: the first frame outside the weir package (Result.stats(),
        # PanelResult.stats(), random_entry_control and so on call this function)
        pkg, level, f = os.path.dirname(os.path.abspath(__file__)) + os.sep, 1, sys._getframe(0)
        while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
            f, level = f.f_back, level + 1
        warnings.warn(f"W0910: equity reached {eq.iloc[k]:,.2f} at {ruined}: the account was ruined there. "
                      "Sharpe, halves and max drawdown count up to that bar; a real broker would have liquidated "
                      "earlier", WeirWarning, stacklevel=level)

    def sharpe(e):
        if isinstance(e.index, pd.DatetimeIndex) and freq:
            e = e.resample(freq).last() if last is None else last(e)
        e = e.ffill().dropna()
        r = e.pct_change().dropna()
        r = r[np.isfinite(r)]
        sd = r.std(ddof=1) if len(r) > 1 else 0.0
        sr = r.mean() / sd if sd > 0 else math.nan
        se = math.sqrt((1 + 0.5 * sr ** 2) / max(1, len(r)))
        return sr * math.sqrt(periods), se * math.sqrt(periods), e

    sr, se, sampled = sharpe(live)
    valid = eq.dropna()
    final = valid.iloc[-1] if len(valid) else math.nan
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    # the halves split the whole sample, ruined or not; each keeps only the equity that counts
    mid = len(eq) // 2
    if isinstance(eq.index, pd.DatetimeIndex) and len(eq):
        cut = eq.index[0] + (eq.index[-1] - eq.index[0]) / 2
        first, second = live[live.index < cut], live[live.index >= cut]
    else:
        first, second = live.iloc[:mid], live.iloc[mid:]
    if ruined is not None and len(second) and len(sharpe(second)[2]) == 1:
        # the ruin is the second half's only point: alone there its -100% is no return at all, so it joins the
        # first half, which then shows it
        first, second = live, live.iloc[:0]
    if ruined is not None:
        dd = -100.0
    else:
        dd = float((sampled / sampled.cummax() - 1).min() * 100) if len(sampled) else math.nan
    # Plain Python numbers, not numpy scalars, so the dict prints and serialises cleanly.
    return {
        "sharpe": float(sr), "sharpe_lo": float(sr - 1.96 * se), "sharpe_hi": float(sr + 1.96 * se),
        "return_pct": float((final / capital - 1) * 100),
        "max_drawdown_pct": dd,
        "trades": int(len(pnl)), "win_rate_pct": float(len(wins) / max(1, len(pnl)) * 100),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() else math.inf,
        "halves": (float(sharpe(first)[0]), float(sharpe(second)[0])),
        "ruined": ruined,
    }


def random_entry_control(strategy, data=None, *, runs: int = 300, seed: int = 0, start: int = 0,
                         periods: int = 252, freq: str | None = "B", engine: str | None = None, **cols) -> dict:
    """Is the strategy's *timing* worth anything? Keep its exits, levels, sizing
    and costs, and give it as many entry signals as it really had (with the
    same sides) at random bars, ``runs`` times.

    Returns the strategy's Sharpe, the Sharpe of every random run, and the
    percentage of runs the strategy beats. A strategy whose edge is in its
    entries should beat most of them; one that sits in the middle is mostly
    exits, costs and market drift. Random signals that arrive while in a
    position follow the strategy's ``when_in_position`` policy, as real ones do.
    ``start`` skips a warm-up period when placing random entries.

    A strategy taken from a sweep (``SweepResult.program(i)``) warns W0908:
    it was selected among the sweep's settings, so its percentile against
    single random runs is biased upward. ``SweepResult.random_entry_control``
    compares the best setting with the best of random runs (design 0017, D12).
    """
    among = getattr(strategy, "_selected_among", None)
    if among is not None:
        _warn_selected(among)
    res = strategy.backtest(data, engine=engine, **cols)
    plan, total = _entry_plan(res, start)
    probe = strategy.with_entries()
    rng = np.random.default_rng(seed)
    sharpes = np.empty(runs)
    for k in range(runs):
        column = _entry_column(plan, rng, res, data, cols)
        r = probe.backtest(data, engine=engine, **{**cols, probe.ENTRY_INPUT: column})
        sharpes[k] = r.stats(periods=periods, freq=freq)["sharpe"]
    own = res.stats(periods=periods, freq=freq)["sharpe"]
    return {"sharpe": own, "runs": sharpes, "entries": total, **_ranked(own, sharpes)}


def _warn_selected(among) -> None:
    """W0908, pointed at the user's call (the first frame outside the package)."""
    import os
    import sys
    import warnings

    from .diagnostics import WeirWarning

    n, row = among
    pkg, level, f = os.path.dirname(os.path.abspath(__file__)) + os.sep, 1, sys._getframe(0)
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
        f, level = f.f_back, level + 1
    warnings.warn(f"W0908: this setting (row {row} of a sweep) was selected among {n}; its percentile is biased "
                  "upward. Compare the best with the best: SweepResult.random_entry_control(runs=, sample=)",
                  WeirWarning, stacklevel=level)


def _ranked(own, sharpes) -> dict:
    """``own``'s percentile among the runs (NaN runs dropped), with their median and 5th/95th percentiles."""
    ok = sharpes[~np.isnan(sharpes)]
    return {"percentile": float((ok < own).mean() * 100) if len(ok) else float("nan"),
            "median": float(np.median(ok)) if len(ok) else float("nan"),
            "p5": float(np.percentile(ok, 5)) if len(ok) else float("nan"),
            "p95": float(np.percentile(ok, 95)) if len(ok) else float("nan")}


def _entry_plan(res, start: int) -> tuple[list, int]:
    """Where a strategy's random entries may go, from its real backtest: a
    list of (rows that may take an entry, the real entries' sides), one per
    instrument that had entries, and the number of entries.

    One instrument: the bars from ``start`` to the last but one. A panel
    (design 0004, phase 5): each instrument's own rows in time order, after
    its first ``start``, never its last. Raises if there is no entry, or no
    room for them."""
    if not hasattr(res, "instruments"):
        bars = res.bars
        filled = np.flatnonzero(~np.isnan(bars["entry_price"].to_numpy()))
        sides = np.sign(bars["position"].to_numpy()[filled])
        T = len(bars)
        if len(filled) == 0 or T - 1 - start < len(filled):
            raise ValueError(f"need at least one entry and room for {len(filled)} random ones")
        return [(np.arange(start, T - 1), sides)], len(filled)
    pos = res.bars["position"].to_numpy()
    filled = ~np.isnan(res.bars["entry_price"].to_numpy())
    plan = []
    total = 0
    for name in res.instruments:
        rows = res._rows[name]
        own = rows[filled[rows]]
        if len(own) == 0:
            continue
        room = rows[start:len(rows) - 1]
        if len(room) < len(own):
            raise ValueError(f"instrument {name!r} needs room for {len(own)} random entries after bar {start}")
        plan.append((room, np.sign(pos[own])))
        total += len(own)
    if total == 0:
        raise ValueError("need at least one entry")
    return plan, total


def _entry_column(plan, rng, res, data, cols):
    """One run's random entries, drawn from ``rng`` in the plan's order (for
    each instrument: the sides' order, then the rows, since Python evaluates
    an assignment's right side before its subscript), as the ``_entry``
    column ``with_entries()`` reads: an array for one instrument, a long
    Series or a wide frame for a panel, matching the data."""
    entry = np.zeros(len(res.bars))
    for room, sides in plan:
        entry[rng.choice(room, size=len(sides), replace=False)] = rng.permutation(sides)
    if not hasattr(res, "instruments"):
        return entry
    import pandas as pd

    from . import panel

    column = pd.Series(entry, index=res.bars.index)
    if panel.kind(data, cols) == panel.WIDE:
        column = column.unstack(level=1).sort_index()
    return column


# Overfitting statistics on a returns matrix (design 0017, phase 1).
from .overfitting import (
    choice,
    deflated_sharpe,
    effective_trials,
    ic_series,
    integers,
    loguniform,
    pbo,
    random_settings,
    uniform,
    walk_forward,
)
