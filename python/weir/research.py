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
