"""Overfitting statistics on a returns matrix (design 0017, phase 1).

Every function here takes per-period returns as a matrix, one row per period
and one column per parameter setting (a pandas DataFrame or a 2-D array), so
it applies to any search, including one run in pandas. They are re-exported
from :mod:`weir.research`.

Conventions shared by every function:

- **Sharpe ratios are per period** (mean / sd with ``ddof=1``), not annualised,
  unless a column says ``annualised``.
- **NaN is a zero return** (no position), after dropping the rows that are
  NaN in every column (the first row of a ``pct_change``).
- **Identical columns count once.** Settings that trade identically are one
  trial, whatever their parameters; the first in the table represents them.
- **Flat columns** (zero variance: a setting that never trades) have no Sharpe
  ratio and are left out of N and V.
- **Deterministic:** the multiplier draws come from ``numpy.random.default_rng(seed)``
  in fixed chunks, so a given seed gives the same draws on every run.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.research import ...``.
"""

from __future__ import annotations

import functools
import itertools
import math
import warnings
from statistics import NormalDist

import numpy as np

from . import durations
from .clock import as_index, time_index
from .frames import LABELS, pandas_float64
from .sums import aligned, dot, matmul

__all__ = [
    "choice",
    "deflated_sharpe",
    "effective_trials",
    "ic_series",
    "integers",
    "loguniform",
    "pbo",
    "random_settings",
    "uniform",
    "walk_forward",
]

_N = NormalDist()
_EULER = 0.5772156649015329
_CHUNK = 500  # multiplier draws per matrix product (fixed: the draws depend on it)


# --------------------------------------------------------------------------- inputs


def _matrix(returns, *, mask: bool = False):
    """(R, labels, index): R is T x N float64, NaN read as 0. With ``mask``,
    also the rows of the input that were kept. R keeps the input's memory
    layout: converting a large matrix between layouts costs more than the
    statistics."""
    import pandas as pd

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    if isinstance(returns, pd.DataFrame):
        labels, index = list(returns.columns), time_index(returns.index)
        R = np.array(pandas_float64(returns), dtype=np.float64, order="K", copy=True)
    else:
        R = np.array(returns, dtype=np.float64, order="K", copy=True)
        if R.ndim == 1:
            R = R[:, None]
        labels, index = list(range(R.shape[1])), pd.RangeIndex(R.shape[0])
    if R.ndim != 2:
        raise ValueError("returns must be a matrix: one row per period, one column per setting")
    nan = np.isnan(R)
    keep = ~nan.all(axis=1)
    if not keep.all():
        R, index, nan = R[keep], index[keep], nan[keep]
    R[nan] = 0.0
    if not np.isfinite(R).all():
        raise ValueError("returns contain infinite values")
    R += 0.0  # -0.0 -> 0.0, so equal columns have equal bits
    if mask:
        return R, labels, index, keep
    return R, labels, index


def _fingerprints(R) -> np.ndarray:
    """One uint64 per column from its exact bits (a weighted sum mod 2**64,
    so equal columns always get equal fingerprints, whatever the layout)."""
    T = R.shape[0]
    w = (np.arange(T, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)) | np.uint64(1)
    bits = R.view(np.uint64)
    out = np.zeros(R.shape[1], dtype=np.uint64)
    step = max(1, (1 << 22) // max(1, R.shape[1]))
    with np.errstate(over="ignore"):
        for a in range(0, T, step):
            out += (bits[a:a + step] * w[a:a + step, None]).sum(axis=0, dtype=np.uint64)
    return out


def _moments(R) -> tuple[np.ndarray, np.ndarray]:
    """Each column's mean and sd (``ddof=1``), two passes, in row chunks so a
    large matrix is never copied whole."""
    T, N = R.shape
    mean = R.mean(axis=0)
    ss = np.zeros(N)
    step = max(1, (1 << 20) // max(1, N))
    for a in range(0, T, step):
        d = R[a:a + step] - mean
        ss += np.einsum("ij,ij->j", d, d)
    sd = np.sqrt(ss / (T - 1)) if T > 1 else np.zeros(N)
    sd[sd <= 1e-12 * np.abs(mean)] = 0.0  # a constant column's rounding noise is not variance
    return mean, sd


def _distinct(R, sd=None) -> np.ndarray:
    """Positions of the distinct, non-flat columns, first occurrence first."""
    if sd is None:
        sd = _moments(R)[1]
    fp = _fingerprints(R)
    seen: dict[int, list[int]] = {}
    out = []
    for j in np.flatnonzero(sd > 0).tolist():
        group = seen.setdefault(int(fp[j]), [])
        if any(np.array_equal(R[:, i], R[:, j]) for i in group):
            continue  # a true duplicate; a fingerprint collision alone never merges
        group.append(j)
        out.append(j)
    return np.asarray(out, dtype=np.int64)


def _sharpe(R, moments=None) -> np.ndarray:
    """Per-period Sharpe ratio of each column (ddof=1); NaN when flat."""
    mean, sd = _moments(R) if moments is None else moments
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, mean / sd, np.nan)


TIE = 1e-12  # how close two values are when only rounding tells them apart


def _sharpe_tie(sr):
    """How far a Sharpe ratio (per period) can be from ``sr`` and still tie with it. The rounding of the mean is about
    that of one return, so it doesn't shrink with the ratio; that of the variance counts more when the variance is
    small next to the mean."""
    a = np.abs(sr)
    return TIE * np.maximum(1.0, a) * (1.0 + a * a)


def _first_best(sr) -> int:
    """The position of the best Sharpe ratio (per period), the first of those that tie with it; NaN never wins. Each
    is compared with the highest one only, so what ties doesn't depend on the order of the settings."""
    best = np.nanmax(sr)
    with np.errstate(invalid="ignore"):
        return int(np.argmax((sr >= best - _sharpe_tie(best)) | (sr == best)))


def _prepare(returns):
    """The matrix, its labels, and the distinct non-flat columns with their moments."""
    R, labels, _ = _matrix(returns)
    mean, sd = _moments(R)
    cols = _distinct(R, sd)
    if len(cols) == R.shape[1]:
        X = R  # nothing to drop: no copy
    else:
        X, mean, sd = R[:, cols], mean[cols], sd[cols]
    return X, labels, cols, (mean, sd)


# ------------------------------------------------------------------- D7: DSR


def _psr(sr: float, sr_star: float, T: int, skew: float, kurt: float, lrv: float = 1.0) -> float:
    """Probabilistic Sharpe ratio (Bailey and López de Prado 2012/2014).

    ``sr`` and ``sr_star`` are per-period Sharpe ratios; ``kurt`` is the
    kurtosis, not the excess (3 for a normal distribution). ``lrv`` scales
    the variance of the estimate for serial dependence (1: i.i.d., as published)."""
    den = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) * lrv
    if not den > 0 or T < 2:
        return math.nan
    return _N.cdf((sr - sr_star) * math.sqrt(T - 1) / math.sqrt(den))


def _lrv_ratio(r, block: int) -> float:
    """The long-run variance of a mean over its i.i.d. variance, estimated
    from sums over non-overlapping blocks of ``block`` periods (1 at block=1).

    It is the variance of the multiplier statistic of §4.3 for this column,
    relative to 1/T, so DSR and the max-statistic test read serial dependence
    from the same blocks."""
    if block <= 1:
        return 1.0
    z = (r - r.mean()) / r.std(ddof=1)
    sums = np.add.reduceat(z, np.arange(0, len(z), block))
    return float(np.sum(sums * sums) / (len(z) - 1))


def _check_horizon(horizon):
    """None, or a whole number of periods of at least 1 (design 0030 D12)."""
    if horizon is None:
        return None
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError(f"horizon= must be a whole number of periods of at least 1, or None, not {horizon!r}")
    return int(horizon)


def _overlap_ratio(x, horizon: int) -> tuple[float, str]:
    """The long-run variance of a mean of ``x`` over its i.i.d. variance, for
    a series whose periods overlap ``horizon`` - 1 neighbours on each side
    (design 0030 D12): ``(ratio, method)``.

    Hansen and Hodrick (1980): the autocovariances at lags 1 to ``horizon``
    - 1, equally weighted, ``1 + 2 * sum(gamma_j) / gamma_0``. That sum can
    come out zero or negative; then Newey and West (1987), Bartlett weights
    over ``horizon`` lags, which never does. ``method`` says which:
    ``"hansen_hodrick"`` or ``"newey_west"``. NaN periods are missing: a lag
    pairs periods by position, and only pairs where both are finite count.
    1.0 at ``horizon=1`` (no overlap), and for fewer than two finite periods."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if horizon <= 1 or n < 2:
        return 1.0, "hansen_hodrick"
    d = np.where(ok, x - x[ok].mean(), 0.0)  # a missing period adds nothing to any lag's sum
    g0 = dot(d, d) / n
    if not g0 > 0:
        return 1.0, "hansen_hodrick"
    g = [dot(d[j:], d[:len(d) - j]) / n if j < len(d) else 0.0 for j in range(1, horizon + 1)]
    hh = g0 + 2.0 * sum(g[:horizon - 1])
    if hh > 0:
        return hh / g0, "hansen_hodrick"
    nw = g0 + 2.0 * sum((1.0 - j / (horizon + 1)) * g[j - 1] for j in range(1, horizon + 1))
    return nw / g0, "newey_west"


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


@functools.lru_cache(maxsize=256)
def _t_quantile(p: float, df: float) -> float:
    """The Student-t quantile at ``p`` (> 0.5) with ``df`` > 0 degrees of
    freedom, by bisection on the CDF (the incomplete beta function), to about
    1e-12. Pure Python: Weir depends on no statistics library."""
    if not 0.5 < p < 1.0 or not df > 0:
        raise ValueError("_t_quantile needs 0.5 < p < 1 and df > 0")
    tail = 1.0 - p  # P(T > t) = I_{df / (df + t^2)}(df / 2, 1 / 2) / 2

    def upper(t):
        return 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1.0
    while upper(hi) > tail:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if upper(mid) > tail:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    return 0.5 * (lo + hi)


def _overlap_se(x, sr: float, horizon: int) -> tuple[float, float]:
    """The Sharpe ratio's standard error and the critical value for a 95%
    interval on a score of this horizon (design 0030 §14, item 5 as amended
    by the owner): Lo's ``sqrt((q + sr²/2) / n)`` with the Hansen–Hodrick
    ratio ``q`` divided by ``1 - (2H - 1) / n`` (demeaning biases the summed
    autocovariances down by about that factor), and Student's t with
    ``n / H - 1`` degrees of freedom. ``(nan, nan)`` below ``2H`` finite
    periods, where the correction is undefined (the caller warns W0977)."""
    x = np.asarray(x, dtype=np.float64)
    n = int(np.isfinite(x).sum())
    if n < 2 * horizon:
        return math.nan, math.nan
    q, _ = _overlap_ratio(x, horizon)
    q /= 1.0 - (2 * horizon - 1) / n
    return math.sqrt((q + 0.5 * sr ** 2) / n), _t_quantile(0.975, n / horizon - 1.0)


def _overlap_block(horizon) -> int:
    """The multiplier block for statistics on a score of this horizon: three
    horizons. 1 without one. On no-edge overlapping scores the max-statistic
    p-value then reads about 8% (6–10%) at a nominal 5%; no longer block
    does better, as fewer blocks leave the multiplier's null too narrow
    (design 0030 §14)."""
    h = _check_horizon(horizon)
    return 1 if h is None or h == 1 else 3 * h


def _expected_max(n: float) -> float:
    """e(N): the expected maximum of N independent standard normals, as
    approximated in Bailey and López de Prado (2014). 0 for N <= 1."""
    if n <= 1:
        return 0.0
    return (1 - _EULER) * _N.inv_cdf(1 - 1 / n) + _EULER * _N.inv_cdf(1 - 1 / (n * math.e))


def _skew_kurt(r) -> tuple[float, float]:
    """Skewness and kurtosis (not excess) from population moments."""
    d = r - r.mean()
    m2 = float(np.mean(d * d))
    if not m2 > 0:
        return math.nan, math.nan
    return float(np.mean(d ** 3) / m2 ** 1.5), float(np.mean(d ** 4) / m2 ** 2)


# ---------------------------------------------------------- D8/D9: draws


def _multiplier_sums(R, *, draws: int, block: int, seed: int, moments=None):
    """Chunks of sum_t g_t Z_tn / sqrt(T (T - 1)): one row per draw, one column per setting.

    Z is each column's returns minus its mean, over its sd: the null (every
    true Sharpe ratio zero) with the columns' correlations kept, so each
    column has variance 1/T and the columns have the settings' correlations.
    The multipliers g are standard normal, equal within blocks of ``block``
    periods and independent between them, so serial dependence inside a
    block is kept too. No N x N matrix is formed."""
    T, N = R.shape
    if block < 1:
        raise ValueError("block must be at least 1")
    if T < 2:
        raise ValueError("need at least two periods")
    mean, sd = _moments(R) if moments is None else moments
    scale = 1.0 / (sd * math.sqrt(T * (T - 1)))
    Z = aligned(R.shape, np.float32)  # float32: the draws' noise dwarfs its rounding
    step = max(1, (1 << 20) // max(1, N))
    for a in range(0, T, step):
        Z[a:a + step] = (R[a:a + step] - mean) * scale
    if block > 1:
        starts = np.arange(0, T, block)  # block sums: one multiplier each
        Z = np.add.reduceat(Z, starts, axis=0, out=aligned((len(starts), N), np.float32))
    rng = np.random.default_rng(seed)
    for start in range(0, draws, _CHUNK):
        g = aligned((min(_CHUNK, draws - start), Z.shape[0]), np.float32)
        rng.standard_normal(dtype=np.float32, out=g)
        yield matmul(g, Z)


def _null_maxima(R, *, draws: int, block: int, seed: int, moments=None) -> np.ndarray:
    """M_b = max_n of the multiplier sums, b = 1 .. draws (design 0017 §4.3)."""
    if draws < 1:
        raise ValueError("draws must be at least 1")
    return np.concatenate([Y.max(axis=1) for Y in
                           _multiplier_sums(R, draws=draws, block=block, seed=seed, moments=moments)]).astype(np.float64)


def _solve_n_eff(target: float, sd_sr: float, n: int) -> float:
    """N_eff: sqrt(V) * e(N_eff) = target on [2, n]; 1 below e(2), n above e(n)."""
    if n < 2 or not sd_sr > 0:
        return float(n)
    lo, hi = 2.0, float(n)
    if target <= sd_sr * _expected_max(lo):
        return 1.0
    if target >= sd_sr * _expected_max(hi):
        return hi
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if sd_sr * _expected_max(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-12:
            break
    return math.sqrt(lo * hi)


def _grid_projections(Z, starts, multipliers, most: int) -> np.ndarray:
    """Design 0027, §4.6: ``g · z`` of each column of ``Z`` (a trial's
    standardised returns, one row per block of a dataset's grid) in each draw:
    one row per trial, one column per draw. ``multipliers(starts)`` gives the
    draws of the blocks that begin at ``starts``, one row per block, and is
    asked for ``most`` blocks at a time."""
    Y = None
    for a in range(0, len(starts), most):
        g = multipliers(starts[a:a + most])
        part = matmul(Z[a:a + most].T.astype(np.float32), g)
        Y = part if Y is None else Y + part
    return Y


def _ledger_statistics(sharpes, M, chosen) -> dict:
    """§4.6's figures for one trial, ``chosen`` = (Sharpe ratio, periods,
    skew, kurtosis) or None, against the counted trials' ``sharpes`` and their
    pooled null maxima ``M`` (None: not known)."""
    n = len(sharpes)
    V = float(np.var(sharpes, ddof=1)) if n > 1 else 0.0
    out = {"n_ledger": n, "V_ledger": V, "n_eff_ledger": math.nan, "dsr_ledger": math.nan,
           "dsr_eff_ledger": math.nan, "p_max_ledger": math.nan}
    em = None if M is None else float(M.mean())
    if em is not None:
        out["n_eff_ledger"] = _solve_n_eff(em, math.sqrt(V), n)
    if chosen is not None:
        sr, T, skew, kurt = chosen
        out["dsr_ledger"] = _psr(sr, math.sqrt(V) * _expected_max(n), T, skew, kurt)
        if em is not None:
            out["dsr_eff_ledger"] = _psr(sr, em, T, skew, kurt)
            out["p_max_ledger"] = float((1 + np.count_nonzero(M >= sr)) / (len(M) + 1))
    return out


MIN_PERIODS = 30


def _check_length(T: int) -> None:
    if T < MIN_PERIODS:
        raise ValueError(f"{T} periods are too few: deflated_sharpe and effective_trials need at least "
                         f"{MIN_PERIODS} (the Sharpe ratios' moments would be noise)")


_MIN_BLOCKS = 10  # fewer leave the null too narrow: with no edge, `p_max` at 5% rejected 6 to 46% of the time


def _too_few_blocks(T: int, block: int, blank: str) -> bool:
    """Whether ``T`` periods hold fewer than ten blocks of more than one period; then W0977 says that ``blank`` is
    NaN."""
    if block <= 1 or T >= _MIN_BLOCKS * block:
        return False
    from .engine_py import _user_stacklevel
    warnings.warn(f"W0977: {T} periods are too few for blocks of {block}: with fewer than {_MIN_BLOCKS} blocks these "
                  f"statistics call noise significant, so {blank} NaN. Use at least {_MIN_BLOCKS * block} periods",
                  _weir_warning(), stacklevel=_user_stacklevel())
    return True


def effective_trials(returns, *, draws: int = 10_000, block: int = 1, seed: int = 0) -> dict:
    """The effective number of independent trials (design 0017 D8).

    N_eff is the number of independent trials whose expected maximum Sharpe
    ratio, scaled by the observed spread of the settings' Sharpe ratios
    (sqrt(V)), equals the expected maximum of *these* settings' Sharpe
    ratios when none has an edge. That expectation is estimated from the
    settings' own return correlations with Gaussian multiplier draws (fixed
    ``seed``: deterministic). ``block`` > 1 keeps serial dependence within
    blocks of that many periods; ``n_eff`` is NaN, with W0977, on fewer
    than ten blocks.

    N_eff reads low and moves a lot: e(N) grows slowly, so a 1% change in
    the expected maximum moves N_eff by about 7% at N = 100. On 100
    independent settings with no edge its median is about 80 (e(N)
    overstates the exact expected maximum by 0.9%, and the sample V runs
    about 5% above the null's), with a quartile range of about 70 to 96;
    on 10 clusters of 10 nearly identical settings, about 12 (design 0017 §12).

    Returns ``n_eff``, ``n`` (distinct non-flat settings), ``expected_max``
    (per-period Sharpe) and ``draws`` (the null's maxima, one per draw).
    """
    X, _, cols, mom = _prepare(returns)
    _check_length(X.shape[0])
    if len(cols) == 0:
        raise ValueError("every setting is flat: no Sharpe ratio to compare")
    M = _null_maxima(X, draws=draws, block=block, seed=seed, moments=mom)
    sr = _sharpe(X, mom)
    sd_sr = float(np.std(sr, ddof=1)) if len(sr) > 1 else 0.0
    em = float(M.mean())
    few = _too_few_blocks(X.shape[0], block, "n_eff is")
    return {"n_eff": math.nan if few else _solve_n_eff(em, sd_sr, len(cols)), "n": len(cols),
            "expected_max": em, "draws": M}


def deflated_sharpe(returns, *, draws: int = 10_000, block: int = 1, seed: int = 0) -> dict:
    """The deflated Sharpe ratio of the best setting (Bailey and López de Prado 2014),
    with the effective number of trials and the max-statistic p-value (design 0017 D7–D9).

    ``returns``: per-period returns, one column per setting (settings with
    identical columns are counted once, flat ones not at all).

    - ``dsr``: PSR of the best setting against SR0 = sqrt(V) * e(N), N the
      distinct settings and V the sample variance of their Sharpe ratios, as
      published. Conservative: on settings with no edge it is above 0.95 at
      most about 5% of the time, often far less.
    - ``dsr_eff``: the same against the expected maximum under the null from
      the multiplier draws (the formula at N = ``n_eff``).
    - ``p_max``: the probability that the best Sharpe ratio among these
      settings, none having an edge, reaches the observed best (White's 2000
      reality check, Gaussian-multiplier form). Reads at its stated rate.

    Also: ``dsr_serial`` (below), ``sr0``, ``n``, ``n_eff``, ``expected_max``, ``best`` (the column
    label; ties go to the first in the table), ``sharpe_best`` (per period),
    ``skew``, ``kurtosis`` (not excess), ``T``, ``V`` and ``draws``.

    ``block`` (default 1: i.i.d. periods) is for serially dependent returns:
    the multipliers are drawn per block of that many periods, so ``p_max``,
    ``n_eff`` and ``dsr_eff``'s benchmark read the dependence. ``dsr`` and
    ``dsr_eff`` stay the published PSR, which assumes i.i.d. periods.
    ``dsr_serial`` is ``dsr`` with PSR's variance multiplied by the best
    setting's long-run variance ratio, estimated from the same blocks (Lo
    2002); it equals ``dsr`` at ``block=1`` (design 0017 §12). With fewer
    than ten blocks in the periods, these four are NaN, with W0977: so few
    blocks call noise significant.

    Needs at least 30 periods: below that, the moments PSR reads are noise.
    """
    X, labels, cols, mom = _prepare(returns)
    T = X.shape[0]
    _check_length(T)
    if len(cols) == 0:
        raise ValueError("every setting is flat: no Sharpe ratio to compare")
    sr = _sharpe(X, mom)
    i = _first_best(sr)  # first of ties, in table order
    best = float(sr[i])
    skew, kurt = _skew_kurt(X[:, i])
    n = len(cols)
    V = float(np.var(sr, ddof=1)) if n > 1 else 0.0
    sr0 = math.sqrt(V) * _expected_max(n)
    M = _null_maxima(X, draws=draws, block=block, seed=seed, moments=mom)
    em = float(M.mean())
    few = _too_few_blocks(T, block, "p_max, n_eff, dsr_eff and dsr_serial are")
    return {
        "dsr": _psr(best, sr0, T, skew, kurt), "sr0": sr0, "n": int(n),
        "n_eff": math.nan if few else _solve_n_eff(em, math.sqrt(V), n),
        "dsr_eff": math.nan if few else _psr(best, em, T, skew, kurt),
        "dsr_serial": math.nan if few else _psr(best, sr0, T, skew, kurt, _lrv_ratio(X[:, i], block)),
        "expected_max": em, "p_max": math.nan if few else float((1 + np.count_nonzero(M >= best)) / (len(M) + 1)),
        "best": labels[int(cols[i])], "sharpe_best": best, "skew": skew, "kurtosis": kurt,
        "T": int(T), "V": V, "draws": M,
    }


# ------------------------------------------------------------------- D10: PBO


def _split_stats(C, s1, s2, cnt, metric):
    """Per split (rows of C) and setting: the metric over the blocks C selects."""
    n = (C * cnt).sum(axis=1)[:, None]
    mean = matmul(C, s1)
    mean /= n
    if metric == "mean":
        return mean
    var = matmul(C, s2)
    var -= n * mean * mean
    var /= n - 1
    flat = ~(var > 1e-300)
    np.maximum(var, 1e-300, out=var)
    np.sqrt(var, out=var)
    mean /= var
    mean[flat] = 0.0  # a half with no variance (no trades in it) has a Sharpe ratio of 0, not NaN
    return mean


def _rank_winner(ins, oos, N, size=None):
    """Per split: the in-sample winner (first of ties), its logit, and its metric in and out. Values that only rounding
    tells apart tie: in sample with the highest one, out of sample with the winner's own. ``size``: for means, each
    setting's typical return, which sets their rounding; None for Sharpe ratios."""
    rows = np.arange(len(ins))
    top = np.argmax(ins, axis=1)
    best = ins[rows, top]
    star = np.argmax(ins >= (best - (_sharpe_tie(best) if size is None else TIE * size[top]))[:, None], axis=1)
    x = oos[rows, star]
    tie = _sharpe_tie(x) if size is None else TIE * size[star]
    below = np.count_nonzero(oos < (x - tie)[:, None], axis=1)
    equal = np.count_nonzero(oos <= (x + tie)[:, None], axis=1) - below
    w = (below + (equal + 1) / 2.0) / (N + 1)
    return np.log(w / (1 - w)), ins[rows, star], x


def pbo(returns, *, blocks: int = 16, metric: str = "sharpe", horizon=None) -> dict:
    """The probability of backtest overfitting by combinatorially symmetric
    cross-validation (Bailey, Borwein, López de Prado and Zhu 2017; design 0017 D10).

    The periods are cut into ``blocks`` contiguous blocks (``np.array_split``'s
    rule). For every way of choosing half of them as the in-sample set, the
    setting with the best in-sample ``metric`` ("sharpe" or "mean"; ties to the
    first in the table) is ranked among all settings out of sample
    (1 = worst, ties averaged), giving a relative rank w and its logit.

    Returns ``pbo`` (the share of splits whose in-sample winner is at or below
    the median out of sample), ``logits``, ``degradation`` (slope and intercept
    of the winner's out-of-sample metric on its in-sample one), ``p_oos_loss``
    (the share of splits where the winner loses out of sample), ``is_metric``
    and ``oos_metric`` (the winner's, per split), ``n`` and ``splits``.

    **A measure of whether selection generalises, not a significance test.**
    If every setting shared one lucky path, the in-sample winner stays near
    the top out of sample and PBO is low with no edge at all; use
    ``deflated_sharpe``'s ``p_max`` for "is the best setting luck?". CSCV is
    not causal by design: a split may train on blocks after its test blocks.

    ``horizon``: for a score whose periods overlap (an IC against ``horizon``-period
    forward returns, design 0030 D12), the last ``horizon`` - 1 periods of every
    block but the last are left out of both halves, so no in-sample period
    shares a forward return with an out-of-sample one. None (or 1) leaves
    every period in.
    """
    if metric not in ("sharpe", "mean"):
        raise ValueError(f"metric must be 'sharpe' or 'mean', not {metric!r}")
    if blocks < 2 or blocks % 2:
        raise ValueError("blocks must be an even number, at least 2")
    X, _, cols, _ = _prepare(returns)
    T = X.shape[0]
    if T < 2 * blocks:
        raise ValueError(f"{T} periods are too few for {blocks} blocks (need at least 2 per block)")
    N = len(cols)
    if N < 2:
        raise ValueError("PBO needs at least two distinct, non-flat settings")
    parts = np.array_split(np.arange(T), blocks)
    h = _check_horizon(horizon)
    if h is not None and h > 1:
        parts = [p[:len(p) - (h - 1)] if k < blocks - 1 else p for k, p in enumerate(parts)]
        if min(len(p) for p in parts) < 2:
            raise ValueError(f"{T} periods are too few for {blocks} blocks at horizon {h} (each block needs "
                             f"at least 2 periods after its last {h - 1} are left out)")
    s1 = np.stack([X[p[0]:p[-1] + 1].sum(axis=0) for p in parts])
    s2 = np.stack([np.einsum("ij,ij->j", X[p[0]:p[-1] + 1], X[p[0]:p[-1] + 1]) for p in parts])
    cnt = np.array([len(p) for p in parts], dtype=np.float64)
    size = np.sqrt(s2.sum(axis=0) / cnt.sum()) if metric == "mean" else None
    combos = list(itertools.combinations(range(blocks), blocks // 2))
    S = len(combos)
    Call = np.zeros((S, blocks))
    for k, c in enumerate(combos):
        Call[k, list(c)] = 1.0
    # Every split's complement is another split: one half-sample's statistics
    # serve as one split's in-sample set and its mirror's out-of-sample set.
    where = {c: k for k, c in enumerate(combos)}
    full = frozenset(range(blocks))
    first = [k for k, c in enumerate(combos) if k < where[tuple(sorted(full - set(c)))]]
    mirror = [where[tuple(sorted(full - set(combos[k])))] for k in first]
    logits = np.empty(S)
    is_best = np.empty(S)
    oos_best = np.empty(S)
    step = max(1, min(1000, (1 << 21) // N))
    for a in range(0, len(first), step):
        P, Q = first[a:a + step], mirror[a:a + step]
        A = _split_stats(Call[P], s1, s2, cnt, metric)
        B = _split_stats(Call[Q], s1, s2, cnt, metric)
        logits[P], is_best[P], oos_best[P] = _rank_winner(A, B, N, size)
        logits[Q], is_best[Q], oos_best[Q] = _rank_winner(B, A, N, size)
    dx = is_best - is_best.mean()
    sxx = dot(dx, dx)
    if np.ptp(is_best) > 0 and sxx > 0:  # least squares
        slope = dot(dx, oos_best - oos_best.mean()) / sxx
        intercept = oos_best.mean() - slope * is_best.mean()
    else:
        slope, intercept = math.nan, float(oos_best.mean())
    return {"pbo": float(np.mean(logits <= 0)), "logits": logits,
            "degradation": {"slope": float(slope), "intercept": float(intercept)},
            "p_oos_loss": float(np.mean(oos_best < 0)), "is_metric": is_best, "oos_metric": oos_best,
            "n": int(N), "splits": int(S)}


# ------------------------------------------------------------ D11: walk-forward


def _window_length(x, what: str):
    import pandas as pd

    try:
        return pd.Timedelta(durations.parse(x) * 1_000, "ns")
    except durations.DurationError as e:
        raise ValueError(f"{what} must be a duration such as \"365D\" or a number of periods, not {x!r}: "
                         f"{e.hint}") from None


def walk_forward(returns, *, train, test, anchored: bool = True, select="sharpe", min_trades: int = 0,
                 trades=None, switch_cost=None, first_test=None, reference=None, periods: int = 252,
                 horizon=None, score: bool = False, overlap: str = "hansen_hodrick") -> dict:
    """Walk-forward selection on a returns matrix (design 0017 D11).

    ``train`` and ``test`` are durations (``"365D"``, a ``Timedelta``; the
    index must be a ``DatetimeIndex``) or numbers of periods. Test windows
    are consecutive from ``first_test`` (default: the end of the first
    training window) to the end; the last may be shorter. The training
    window is every earlier period (``anchored=True``) or the ``train``
    immediately before the test window (rolling). A period is in a window
    when its timestamp is.

    In each training window the setting with the highest Sharpe ratio is
    selected, among those with at least ``min_trades`` trades closed in the
    window (``trades``: a matrix like ``returns`` of trades closed per
    period); ties go to the first setting in the table. A window where none
    qualifies stays in cash (return 0). ``select`` may instead be a function
    of the training rows (a DataFrame of the qualifying settings, those rows
    only) returning a column label, or None for cash.

    The out-of-sample series is each pick's own returns over its test window.
    At a boundary where the pick changes (from the second window on; cash
    counts as a pick), ``switch_cost`` is charged at the boundary close: a
    fraction of equity (a number, or a function ``(k, old, new, boundary) ->
    fraction``), so the first test period returns ``(1 - c)(1 + r) - 1``.
    None charges nothing. ``switch_cost_model`` in the result says which was
    used: ``"given"`` or ``"none"``. A cost from the settings' holdings needs
    their runs: ``SweepResult.walk_forward`` (design 0017, phase 3).

    Returns ``returns`` (the out-of-sample series), ``windows`` (one row per
    window: dates, pick, annualised training and test Sharpe, the pick's test
    rank among the distinct settings (1 = best), the switching cost, and the
    median setting's and ``reference``'s test Sharpe), ``stats``
    (:func:`weir.research.stats` of the series, with ``periods`` per year),
    ``picks`` (distinct picks) and ``cash_windows``.

    ``horizon``: for a score whose period *t* is known only ``horizon``
    periods later (an IC against ``horizon``-period forward returns, design
    0030 D9 and D12). The training rows of a test window that starts at
    period *a* are then those before *a* - ``horizon``: the periods whose
    score is known by the end of the period before the window, when the pick
    must exist. Positions count the input's own periods, those NaN in every
    column included. ``windows`` gains ``purged_periods`` (the training
    periods left out, as not yet known), and the out-of-sample Sharpe
    ratio's interval in ``stats`` reads the overlap of its periods
    (Hansen–Hodrick, as a sweep's table). None, the default, purges
    nothing, as before.

    ``score=True``: the matrix holds a score per period (an IC from
    :func:`ic_series`, or a score function of your own), not returns. The
    picks and ``windows`` are as above, but nothing is compounded: there is
    no equity curve, and ``stats`` is the sweep table's row for the spliced
    series (``sharpe``, the information ratio for an IC, its interval,
    ``score_mean``, the mean out-of-sample score, and ``periods``). A pick's
    NaN scores stay NaN in ``returns`` and are left out of ``stats``, as in
    the table, and so do the periods NaN in every column, which the spliced
    series keeps in place: its periods are the input's, by position, so a
    horizon's lags and ``"skip"``'s stride read them as the table does. A
    cash window scores 0, or NaN where no setting has a score. ``overlap`` (``"hansen_hodrick"``,
    ``"skip"`` or ``"iid"``, as :func:`ic_series`) chooses the interval with a
    ``horizon``. A switching cost is a fraction of equity, which a score
    doesn't have, so ``switch_cost`` must be None. ``kind`` in the result is
    ``"score"`` or ``"returns"`` (design 0030 §15).

    No lookahead: the selection for a window reads its training rows only,
    and window boundaries are set from the first period, never the last, so
    truncating the data leaves every earlier out-of-sample return unchanged.
    """
    import pandas as pd

    from .research import stats as _stats

    if isinstance(switch_cost, str):
        raise ValueError(f"switch_cost={switch_cost!r}: a cost from holdings needs the settings' runs, so it is "
                         "SweepResult.walk_forward's; here give a fraction of equity, a function "
                         "(k, old, new, boundary) -> fraction, or None")
    if overlap not in OVERLAPS:
        raise ValueError(f"overlap= must be one of {', '.join(map(repr, OVERLAPS))}, not {overlap!r}")
    if not score and overlap != "hansen_hodrick":
        raise ValueError("overlap= is for scores: give score=True")
    if score and switch_cost is not None:
        raise ValueError("switch_cost: a switching cost is a fraction of equity, and a score has no equity; "
                         "give switch_cost=None with score=True")
    R, labels, index, kept = _matrix(returns, mask=True)
    T, N = R.shape
    h = _check_horizon(horizon)
    if score and overlap == "skip" and h is None:
        raise ValueError("overlap=\"skip\" scores every horizon-th period: it needs horizon=")
    # a score's own values on the input's whole timeline, NaN kept (R reads NaN as 0 and drops the periods NaN in
    # every column): its out-of-sample series keeps every period by position, as the table does (design 0030 §15)
    raw, full_index = _raw(returns) if score else (None, None)
    pos = np.flatnonzero(kept)  # each kept row's position among the input's periods: a horizon counts those
    if len(set(map(repr, labels))) != len(labels):
        raise ValueError("walk_forward needs unique column labels")
    if T == 0:
        raise ValueError("no periods")
    timed = durations.is_duration(train) or durations.is_duration(test)
    if timed and not (durations.is_duration(train) and durations.is_duration(test)):
        raise ValueError(f"train={train!r} and test={test!r}: give both as durations (\"365D\") "
                         "or both as numbers of periods, not one of each")
    if timed:
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError("train= and test= as durations need returns with a DatetimeIndex")
        key = index
        tr, te = _window_length(train, "train="), _window_length(test, "test=")
        if first_test is None:
            start = key[0] + tr
        elif isinstance(first_test, (int, float, np.number)):  # microseconds, as everywhere
            start = as_index([first_test], "first_test")[0]
            if key.tz is not None:
                start = start.tz_localize("UTC").tz_convert(key.tz)
        else:
            start = pd.Timestamp(first_test)
        if start.tzinfo is None and key.tz is not None:
            start = start.tz_localize(key.tz)
        if not key.is_monotonic_increasing:
            raise ValueError("returns' index must be sorted")
    else:
        tr, te = int(train), int(test)
        if tr < 1 or te < 1:
            raise ValueError("train and test must be at least one period")
        key = np.arange(T)
        start = int(first_test) if first_test is not None else tr
    tc = None
    if trades is not None:
        tdf = trades if isinstance(trades, pd.DataFrame) else pd.DataFrame(np.asarray(trades))
        if tdf.shape[1] != N:
            raise ValueError("trades must have one column per setting")
        tc = np.nan_to_num(np.asarray(tdf, dtype=np.float64))
        if tc.shape[0] != len(kept):
            raise ValueError("trades must have one row per period of returns")
        tc = tc[kept]  # the rows _matrix kept
    elif min_trades > 0:
        raise ValueError("min_trades needs trades=")

    dist = _distinct(R)
    ref = None
    if reference is not None:
        ref = next((j for j, l in enumerate(labels) if l == reference), None)
        if ref is None:
            raise ValueError(f"reference {reference!r} is not a column")
    ann = math.sqrt(periods)

    def choose(lo: int, hi: int):
        """The pick for training rows [lo, hi): a position, or None for cash."""
        if hi <= lo:
            return None, math.nan
        ok = np.ones(N, dtype=bool)
        if min_trades > 0:
            ok &= tc[lo:hi].sum(axis=0) >= min_trades
        if callable(select):
            elig = np.flatnonzero(ok)
            if len(elig) == 0:
                return None, math.nan
            frame = pd.DataFrame(R[lo:hi][:, elig], index=index[lo:hi], columns=[labels[j] for j in elig])
            got = select(frame)
            if got is None:
                return None, math.nan
            pos = next((j for j in elig if labels[j] == got), None)
            if pos is None:
                raise ValueError(f"select returned {got!r}, not a qualifying column")
            return pos, float(_sharpe(R[lo:hi, pos:pos + 1])[0])
        if select != "sharpe":
            raise ValueError(f"select must be 'sharpe' or a function, not {select!r}")
        sr = _sharpe(R[lo:hi]) if hi - lo > 1 else np.full(N, np.nan)
        sr = np.where(ok, sr, np.nan)
        if np.isnan(sr).all():
            return None, math.nan
        pos = _first_best(sr)  # first of ties
        return pos, float(sr[pos])

    rows, out_idx, out_ret = [], [], []
    prev, k = None, 0
    s = start
    last = key[-1]
    while s <= last:
        e = s + te
        a, b = int(np.searchsorted(key, s, "left")), int(np.searchsorted(key, e, "left"))
        if b > a:
            lo = 0 if anchored else int(np.searchsorted(key, s - tr, "left"))
            # the training rows known at the window's start: period t is known at the end of t + horizon, and
            # the pick must exist by the end of the period before a, so t < a - horizon (in input periods)
            hi = a if h is None else max(lo, int(np.searchsorted(pos, pos[a] - h, "left")))
            pick, train_sr = choose(lo, hi)
            if score:  # the test span on the input's timeline: the periods dropped inside it come back as NaN
                fa, fb = int(pos[a]), (int(pos[b]) if b < T else int(pos[b - 1]) + 1)
                r = (raw[fa:fb, pick].copy() if pick is not None
                     else np.where(np.isnan(raw[fa:fb]).all(axis=1), np.nan, 0.0))  # cash: 0 where any scored
            else:
                r = R[a:b, pick].copy() if pick is not None else np.zeros(b - a)
            cost = 0.0
            if k > 0 and pick != prev and not score:  # a score has no cost, and (1 + s) - 1 would round it
                if callable(switch_cost):
                    cost = float(switch_cost(k, None if prev is None else labels[prev],
                                             None if pick is None else labels[pick], index[a]))
                elif switch_cost is not None:
                    cost = float(switch_cost)
                r[0] = (1.0 - cost) * (1.0 + r[0]) - 1.0
            test_sr = _sharpe(R[a:b][:, dist]) if b - a > 1 else np.full(len(dist), np.nan)
            own = float(_sharpe(R[a:b, pick:pick + 1])[0]) if (pick is not None and b - a > 1) else math.nan
            rank = (int(np.sum(test_sr > own + _sharpe_tie(own))) + 1) if np.isfinite(own) else None
            rows.append({
                "train_start": index[lo] if hi > lo else None, "train_end": index[hi - 1] if hi > lo else None,
                "test_start": index[a], "test_end": index[b - 1], "train_periods": hi - lo, "test_periods": b - a,
                "pick": None if pick is None else labels[pick], "train_sharpe": train_sr * ann,
                "test_sharpe": own * ann, "test_rank": rank, "settings": len(dist), "switch_cost": cost,
                "median_test_sharpe": float(np.nanmedian(test_sr)) * ann if np.isfinite(test_sr).any() else math.nan,
                "reference_test_sharpe": (float(_sharpe(R[a:b, ref:ref + 1])[0]) * ann
                                          if ref is not None and b - a > 1 else math.nan),
            })
            if h is not None:
                rows[-1]["purged_periods"] = a - max(lo, hi)
            out_idx.append(full_index[fa:fb] if score else index[a:b])
            out_ret.append(r)
            prev, k = pick, k + 1
        s = e
    if not rows:
        raise ValueError("no test window: the first training window covers all the data")
    oos = pd.Series(np.concatenate(out_ret), index=out_idx[0].append(out_idx[1:]) if len(out_idx) > 1 else out_idx[0],
                    name="walk_forward")
    windows = pd.DataFrame(rows)
    picks = windows["pick"].dropna()
    if score:
        return {"returns": oos, "windows": windows, "stats": _score_wf_stats(oos, periods, h, overlap),
                "picks": int(picks.map(repr).nunique()), "cash_windows": int(windows["pick"].isna().sum()),
                "switch_cost_model": "none", "kind": "score"}
    equity = np.concatenate([[1.0], np.cumprod(1.0 + oos.to_numpy())])
    st = _stats(pd.Series(equity), [], capital=1.0, periods=periods, freq=None)
    if h is not None and h > 1:
        _overlap_interval(st, pd.Series(equity).pct_change().dropna().to_numpy(), h, periods)
    return {"returns": oos, "windows": windows, "stats": st,
            "picks": int(picks.map(repr).nunique()), "cash_windows": int(windows["pick"].isna().sum()),
            "switch_cost_model": "none" if switch_cost is None else "given", "kind": "returns"}


def _raw(returns) -> tuple:
    """(X, index): the input as a T x N float64 matrix with every period,
    NaN kept (``_matrix`` reads NaN as 0 and drops the periods NaN in every
    column), and its index."""
    import pandas as pd

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    if isinstance(returns, pd.DataFrame):
        return pandas_float64(returns), time_index(returns.index)
    X = np.asarray(returns, dtype=np.float64)
    X = X[:, None] if X.ndim == 1 else X
    return X, pd.RangeIndex(X.shape[0])


def _score_wf_stats(oos, periods: int, horizon, overlap: str) -> dict:
    """Walk-forward's ``stats`` for a score (design 0030 §15): the sweep
    table's row for the spliced series, never an equity curve. Below two
    horizons of periods the interval is NaN, with W0977."""
    from .sweep import _score_short, _score_stats

    if horizon is not None and horizon > 1 and overlap != "iid" and _score_short(oos, horizon, overlap):
        warnings.warn(_short_score_warning(1, horizon, "walk-forward's out-of-sample series"), _weir_warning(),
                      stacklevel=3)
    return _score_stats(oos, periods, horizon, overlap)


def _overlap_interval(st: dict, r, horizon: int, periods: int) -> None:
    """``stats()``'s Sharpe interval, as a sweep's row computes it for a
    score of this horizon (``_overlap_se``): in place. NaN, with W0977, below
    two horizons of periods, where no interval can be estimated."""
    r = r[np.isfinite(r)]
    if len(r) < 2 * horizon:
        st["sharpe_lo"] = st["sharpe_hi"] = math.nan
        warnings.warn(_short_score_warning(1, horizon, "walk-forward's out-of-sample series"), _weir_warning(),
                      stacklevel=3)
        return
    sr = st["sharpe"] / math.sqrt(periods)
    if not math.isfinite(sr):
        return
    se, crit = _overlap_se(r, sr, horizon)
    se *= math.sqrt(periods)
    st["sharpe_lo"], st["sharpe_hi"] = float(st["sharpe"] - crit * se), float(st["sharpe"] + crit * se)


def _weir_warning():
    from .diagnostics import WeirWarning
    return WeirWarning


def _short_score_warning(count: int, horizon: int, what: str) -> str:
    """W0977's text for scores too short for their horizon (design 0030 §14)."""
    return (f"W0977: {what} has fewer than two horizons of periods ({2 * horizon})"
            f"{'' if count == 1 else f' in {count} rows'}: its periods overlap too much for an interval to be "
            "estimated, so its sharpe_lo and sharpe_hi are NaN. Score over at least twice the horizon")


# ------------------------------------------------------- random search (D5)


class _Dist:
    def sample(self, rng, n):  # pragma: no cover - abstract
        raise NotImplementedError


class uniform(_Dist):
    """A float drawn uniformly from [low, high)."""

    def __init__(self, low: float, high: float):
        if not high > low:
            raise ValueError("uniform needs high > low")
        self.low, self.high = float(low), float(high)

    def sample(self, rng, n):
        return rng.uniform(self.low, self.high, n)

    def __repr__(self):
        return f"uniform({self.low}, {self.high})"


class loguniform(_Dist):
    """A float whose logarithm is uniform on [log(low), log(high)): for scales such as windows or costs."""

    def __init__(self, low: float, high: float):
        if not (high > low > 0):
            raise ValueError("loguniform needs high > low > 0")
        self.low, self.high = float(low), float(high)

    def sample(self, rng, n):
        return np.exp(rng.uniform(math.log(self.low), math.log(self.high), n))

    def __repr__(self):
        return f"loguniform({self.low}, {self.high})"


class integers(_Dist):
    """An integer drawn uniformly from low to high, both included."""

    def __init__(self, low: int, high: int):
        if int(high) < int(low):
            raise ValueError("integers needs high >= low")
        self.low, self.high = int(low), int(high)

    def sample(self, rng, n):
        return rng.integers(self.low, self.high, n, endpoint=True)

    def __repr__(self):
        return f"integers({self.low}, {self.high})"


class choice(_Dist):
    """One of ``options``, each equally likely."""

    def __init__(self, options):
        self.options = list(options)
        if not self.options:
            raise ValueError("choice needs at least one option")

    def sample(self, rng, n):
        picks = rng.integers(0, len(self.options), n)
        return [self.options[i] for i in picks]

    def __repr__(self):
        return f"choice({self.options!r})"


def random_settings(space: dict, n: int, seed: int = 0):
    """``n`` settings drawn from ``space`` with a seeded generator: a DataFrame,
    one row per setting, one column per key (in the dict's order).

    Values are distributions (``uniform``, ``loguniform``, ``integers``,
    ``choice``) or constants. The draws are column by column in key order
    from ``numpy.random.default_rng(seed)``, so the same seed and space give
    the same table.
    """
    import pandas as pd

    if n < 0:
        raise ValueError("n must be non-negative")
    rng = np.random.default_rng(seed)
    cols = {}
    for name, dist in space.items():
        if isinstance(dist, _Dist):
            cols[name] = dist.sample(rng, n)
        elif isinstance(dist, (list, tuple, set, dict)):
            raise TypeError(f"{name!r}: use choice([...]) for a list of options")
        else:
            cols[name] = [dist] * n
    return pd.DataFrame(cols, index=pd.RangeIndex(n))


# --------------------------------------------------------------- ic_series (D5)


def _wide(x):
    import pandas as pd

    if isinstance(x, pd.Series) and isinstance(x.index, pd.MultiIndex):
        x = x.unstack(level=1)
    if isinstance(x, pd.DataFrame):
        return x.set_axis(time_index(x.index))
    return pd.DataFrame(np.asarray(x, dtype=np.float64))


def _labelled(x, other, name: str, others: str):
    """``x``, a table without labels, with those of ``other`` if both have the same shape: they are then the same rows.
    Otherwise nothing says which row is which, and matching them anyway would give NaN everywhere."""
    import pandas as pd

    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x
    x = np.asarray(x, dtype=np.float64)
    if isinstance(other, (pd.Series, pd.DataFrame)):
        if x.shape == other.shape:
            return other.__class__(x, index=other.index, **({"columns": other.columns} if x.ndim == 2 else {}))
        why = f"has the shape {x.shape} and {others} {other.shape}, so nothing says which row is which"
    elif x.ndim == 2:
        return x
    else:
        why = f"is an array of one column, as {others} is, so nothing says which row belongs to which instrument"
    raise ValueError(f"ic_series compares instruments at each time, but {name} {why}. Give both as a pandas Series "
                     "indexed by (time, instrument), such as "
                     "`pd.Series(forward_returns(close, k), index=close.index)`, or as wide tables")


OVERLAPS = ("hansen_hodrick", "skip", "iid")


def ic_series(fwd, method: str = "spearman", *, horizon=None, overlap: str = "hansen_hodrick"):
    """A score for signal sweeps: returns a function from a panel signal's
    values to its cross-sectional information coefficient per timestamp.

    ``fwd``: forward returns aligned with the signal, long (a Series indexed
    by (timestamp, instrument)) or wide (a DataFrame, timestamps by
    instruments); the signal may be either too. ``method``: "spearman"
    (ranks, ties averaged) or "pearson". A timestamp with fewer than three
    instruments where both are finite, or where the signal or the returns are
    all equal, has a NaN IC. An array has no labels: it is taken row by row if
    the other is a pandas table of the same shape, and refused otherwise. The statistics treat the
    IC series as a return series, so its Sharpe ratio is the information ratio.

    ``horizon``: the periods ``fwd`` looks ahead (``forward_returns(p, 20)``
    is 20; design 0030 D12). Consecutive ICs against 20-period returns share
    19 of them, so an interval that treats the ICs as independent excludes
    zero far more often than it says. With a horizon, ``weir.sweep`` gives the
    score's Sharpe ratio a Hansen–Hodrick interval, its walk-forward trains
    only on the periods known at each window's start, PBO leaves the
    periods next to its block boundaries out, and DSR's multiplier draws
    come in blocks of three horizons (where ``p_max`` reads about 8% at a
    nominal 5%, not 5%: design 0030 §14). ``overlap``: ``"hansen_hodrick"`` (the
    default), ``"skip"`` (the sweep's row, Sharpe ratio and interval, from every
    ``horizon``-th period only, counted from the first finite one) or ``"iid"`` (the interval as if the periods were independent, which
    warns W0977). Without a horizon a sweep warns W0977 and uses the
    independent interval; ``horizon=1`` says the periods don't overlap. A label
    of a training set, ``ts.y["fwd_20"]``, brings its own horizon.

    The function returned carries ``horizon`` and ``overlap`` as attributes,
    which the sweep reads; a score function of your own may set them too.
    """
    import pandas as pd

    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson', not {method!r}")
    if horizon is None:  # a training set's label knows how far it looks ahead (design 0030, D12)
        horizon = (getattr(fwd, "attrs", None) or {}).get(LABELS, {}).get(getattr(fwd, "name", None))
    horizon = _check_horizon(horizon)
    if overlap not in OVERLAPS:
        raise ValueError(f"overlap= must be one of {', '.join(map(repr, OVERLAPS))}, not {overlap!r}")
    if overlap == "skip" and horizon is None:
        raise ValueError("overlap=\"skip\" scores every horizon-th period: it needs horizon=")
    if isinstance(fwd, pd.Series) and isinstance(fwd.index, pd.MultiIndex) and fwd.index.nlevels == 2:
        from . import checks
        checks.index_way(fwd.index, "fwd")
    labels = isinstance(fwd, (pd.Series, pd.DataFrame))
    f_known = _wide(fwd).astype(float) if labels else None

    def score(signal_values):
        f_wide = f_known if labels else _wide(_labelled(fwd, signal_values, "`fwd`", "the signal")).astype(float)
        s = _wide(_labelled(signal_values, fwd, "the signal", "`fwd`")).astype(float)
        f = f_wide.reindex(index=s.index, columns=s.columns)
        ok = np.isfinite(s.to_numpy()) & np.isfinite(f.to_numpy())
        a = s.where(ok)
        b = f.where(ok)
        if method == "spearman":
            a, b = a.rank(axis=1), b.rank(axis=1)
        a, b = a.to_numpy(), b.to_numpy()
        cnt = ok.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows: NaN IC
            # a mean isn't exact, so equal values can miss theirs by a hair: they are tested, as they are
            varies = (np.nanmax(a, axis=1) > np.nanmin(a, axis=1)) & (np.nanmax(b, axis=1) > np.nanmin(b, axis=1))
            a = a - np.nanmean(a, axis=1, keepdims=True)
            b = b - np.nanmean(b, axis=1, keepdims=True)
            num = np.nansum(a * b, axis=1)
            den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
            ic = np.where((cnt >= 3) & (den > 0) & varies, num / den, np.nan)
        return pd.Series(ic, index=s.index, name="ic")

    score.horizon, score.overlap, score._ic_series = horizon, overlap, True
    return score
