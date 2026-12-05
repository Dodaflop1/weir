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
    """
    import math

    import pandas as pd

    eq = pd.Series(equity).astype(float)
    pnl = np.asarray(trade_pnl, dtype=np.float64)

    def sharpe(e):
        if isinstance(e.index, pd.DatetimeIndex) and freq:
            e = e.resample(freq).last()
        e = e.ffill().dropna()
        r = e.pct_change().dropna()
        r = r[np.isfinite(r)]
        sd = r.std(ddof=1) if len(r) > 1 else 0.0
        sr = r.mean() / sd if sd > 0 else math.nan
        se = math.sqrt((1 + 0.5 * sr ** 2) / max(1, len(r)))
        return sr * math.sqrt(periods), se * math.sqrt(periods), e

    sr, se, sampled = sharpe(eq)
    valid = eq.dropna()
    final = valid.iloc[-1] if len(valid) else math.nan
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    mid = len(eq) // 2
    if isinstance(eq.index, pd.DatetimeIndex) and len(eq):
        cut = eq.index[0] + (eq.index[-1] - eq.index[0]) / 2
        first, second = eq[eq.index < cut], eq[eq.index >= cut]
    else:
        first, second = eq.iloc[:mid], eq.iloc[mid:]
    # Plain Python numbers, not numpy scalars, so the dict prints and serialises cleanly.
    return {
        "sharpe": float(sr), "sharpe_lo": float(sr - 1.96 * se), "sharpe_hi": float(sr + 1.96 * se),
        "return_pct": float((final / capital - 1) * 100),
        "max_drawdown_pct": float((sampled / sampled.cummax() - 1).min() * 100) if len(sampled) else math.nan,
        "trades": int(len(pnl)), "win_rate_pct": float(len(wins) / max(1, len(pnl)) * 100),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() else math.inf,
        "halves": (float(sharpe(first)[0]), float(sharpe(second)[0])),
    }


def random_entry_control(strategy, data=None, *, runs: int = 300, seed: int = 0, start: int = 0,
                         periods: int = 252, freq: str | None = "B", engine: str | None = None,
                         eligible=None, **cols) -> dict:
    """Is the strategy's *timing* worth anything? Keep its exits, levels, sizing
    and costs, and give it as many entry signals as it really had (with the
    same sides) at random bars, ``runs`` times.

    Returns the strategy's Sharpe, the Sharpe of every random run, and the
    percentage of runs the strategy beats. A strategy whose edge is in its
    entries should beat most of them; one that sits in the middle is mostly
    exits, costs and market drift. Random signals that arrive while in a
    position follow the strategy's ``when_in_position`` policy, as real ones do.
    ``start`` skips a warm-up period when placing random entries.
    ``eligible`` (optional) restricts them further to the bars where it is
    true: a boolean array with one value per bar (per row of the result's
    ``bars`` for a panel; a pandas Series is aligned to them by index). Use it
    when the strategy may only enter on some bars, e.g. while an instrument
    is in a universe, so the random entries face the same restriction.
    """
    res = strategy.backtest(data, engine=engine, **cols)
    ok_bar = None if eligible is None else _eligible(eligible, res.bars)
    if hasattr(res, "instruments"):  # a panel (design 0004, phase 5)
        return _random_entry_control_panel(strategy, res, data, cols, runs=runs, seed=seed, start=start,
                                           periods=periods, freq=freq, engine=engine, eligible=ok_bar)
    bars = res.bars
    filled = np.flatnonzero(~np.isnan(bars["entry_price"].to_numpy()))
    sides = np.sign(bars["position"].to_numpy()[filled])
    T = len(bars)
    room = np.arange(start, T - 1)
    if ok_bar is not None:
        room = room[ok_bar[room]]
    if len(filled) == 0 or len(room) < len(filled):
        raise ValueError(f"need at least one entry and room for {len(filled)} random ones")
    probe = strategy.with_entries()
    rng = np.random.default_rng(seed)
    sharpes = np.empty(runs)
    for k in range(runs):
        entry = np.zeros(T)
        entry[rng.choice(room, size=len(filled), replace=False)] = rng.permutation(sides)
        r = probe.backtest(data, engine=engine, **{**cols, probe.ENTRY_INPUT: entry})
        sharpes[k] = r.stats(periods=periods, freq=freq)["sharpe"]
    own = res.stats(periods=periods, freq=freq)["sharpe"]
    ok = sharpes[~np.isnan(sharpes)]
    return {"sharpe": own, "runs": sharpes, "entries": len(filled),
            "percentile": float((ok < own).mean() * 100) if len(ok) else float("nan"),
            "median": float(np.median(ok)) if len(ok) else float("nan"),
            "p5": float(np.percentile(ok, 5)) if len(ok) else float("nan"),
            "p95": float(np.percentile(ok, 95)) if len(ok) else float("nan")}


def _eligible(eligible, bars) -> np.ndarray:
    """``eligible`` as a boolean array with one value per row of ``bars``."""
    if hasattr(eligible, "reindex") and hasattr(eligible, "index"):
        eligible = eligible.reindex(bars.index)
    ok = np.asarray(eligible)
    if ok.shape != (len(bars),):
        raise ValueError(f"`eligible` has shape {ok.shape}; it needs one value per bar ({len(bars)})")
    return np.where(np.isnan(ok.astype(float)), False, ok.astype(float) != 0.0)


def _random_entry_control_panel(strategy, res, data, cols, *, runs, seed, start, periods, freq, engine,
                                eligible=None) -> dict:
    """``random_entry_control`` on a panel: each instrument gets as many
    random entries as it really had, with the same sides, at random bars of
    its own (after its first ``start`` bars, never its last, and only where
    ``eligible``); the account's Sharpe is compared."""
    import pandas as pd

    from . import panel

    pos = res.bars["position"].to_numpy()
    filled = ~np.isnan(res.bars["entry_price"].to_numpy())
    plan = []  # (rows of the instrument in time order that may take an entry, sides)
    total = 0
    for name in res.instruments:
        rows = res._rows[name]
        own = rows[filled[rows]]
        if len(own) == 0:
            continue
        room = rows[start:len(rows) - 1]
        if eligible is not None:
            room = room[eligible[room]]
        if len(room) < len(own):
            raise ValueError(f"instrument {name!r} needs room for {len(own)} random entries after bar {start}")
        plan.append((room, np.sign(pos[own])))
        total += len(own)
    if total == 0:
        raise ValueError("need at least one entry")
    probe = strategy.with_entries()
    kind = panel.kind(data, cols)
    rng = np.random.default_rng(seed)
    sharpes = np.empty(runs)
    for k in range(runs):
        entry = np.zeros(len(res.bars))
        for room, sides in plan:
            entry[rng.choice(room, size=len(sides), replace=False)] = rng.permutation(sides)
        column = pd.Series(entry, index=res.bars.index)
        if kind == panel.WIDE:
            column = column.unstack(level=1).sort_index()
        r = probe.backtest(data, engine=engine, **{**cols, probe.ENTRY_INPUT: column})
        sharpes[k] = r.stats(periods=periods, freq=freq)["sharpe"]
    own = res.stats(periods=periods, freq=freq)["sharpe"]
    ok = sharpes[~np.isnan(sharpes)]
    return {"sharpe": own, "runs": sharpes, "entries": total,
            "percentile": float((ok < own).mean() * 100) if len(ok) else float("nan"),
            "median": float(np.median(ok)) if len(ok) else float("nan"),
            "p5": float(np.percentile(ok, 5)) if len(ok) else float("nan"),
            "p95": float(np.percentile(ok, 95)) if len(ok) else float("nan")}
