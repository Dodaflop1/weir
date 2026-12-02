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
    return {
        "sharpe": sr, "sharpe_lo": sr - 1.96 * se, "sharpe_hi": sr + 1.96 * se,
        "return_pct": (final / capital - 1) * 100,
        "max_drawdown_pct": float((sampled / sampled.cummax() - 1).min() * 100) if len(sampled) else math.nan,
        "trades": len(pnl), "win_rate_pct": len(wins) / max(1, len(pnl)) * 100,
        "profit_factor": wins.sum() / abs(losses.sum()) if losses.sum() else math.inf,
        "halves": (sharpe(first)[0], sharpe(second)[0]),
    }
