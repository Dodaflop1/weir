"""NumPy's functions on a series (``Expr.__array_function__``).

Without this, NumPy wrapped the series in an array of one element and worked on that, so ``np.median(close)`` was
``close`` itself. A function is passed through to NumPy only if that is right for a series: it works value by value, or
only arranges series side by side. Every other one is refused. NumPy's ufuncs (``np.abs``, ``np.add``) don't come here.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
"""

from __future__ import annotations

import os

import numpy as np

from .diagnostics import Diagnostic, caller_loc

_NUMPY = os.path.dirname(os.path.abspath(np.__file__)) + os.sep

# Older NumPy's other names of the same functions.
_ALIASES = {"round_": "round", "product": "prod", "cumproduct": "cumprod", "sometrue": "any", "alltrue": "all"}

# Value by value, or about the type or the layout only: right on a series, so NumPy runs them as before.
_PASSED = frozenset("""
    array asarray asanyarray ascontiguousarray asfortranarray require copy
    atleast_1d atleast_2d atleast_3d expand_dims squeeze reshape ravel transpose permute_dims matrix_transpose
    broadcast_to broadcast_arrays stack vstack column_stack dstack block row_stack
    zeros_like ones_like full_like empty_like copyto
    clip real imag real_if_close isreal iscomplex isrealobj iscomplexobj
    ndim shape result_type min_scalar_type can_cast common_type may_share_memory shares_memory
    array_repr array_str array2string
""".split())

# A sum of products over the ticks when both are series, but a plain product of one series and a number.
_PRODUCTS = frozenset("dot inner vdot kron outer tensordot multi_dot matmul vecdot".split())

# Not about the whole history, but not right on a series either: what to write instead.
_INSTEAD = {
    "where": "`where(cond, a, b)`",
    "select": "`where(cond1, a, where(cond2, b, c))`",
    "piecewise": "`where(cond1, a, where(cond2, b, c))`",
    "nan_to_num": "`fillna(x, 0.0)`",
    "round": "`round(x, decimals)`",
    "around": "`round(x, decimals)`",
    "fix": "`where(x >= 0, floor(x), ceil(x))`",
    "polyval": "`a * x * x + b * x + c`",
    "isclose": "`abs(x - y) <= tolerance`",
    "diff": "`diff(x, k)`, the change over k ticks",
    "ediff1d": "`diff(x, 1)`",
    "cumsum": "`cumsum(x)`",
    "cumulative_sum": "`cumsum(x)`",
    "nancumsum": "`cumsum(fillna(x, 0.0))`",
    "cumprod": "`cumprod(x)`",
    "cumulative_prod": "`cumprod(x)`",
    "nancumprod": "`cumprod(fillna(x, 1.0))`",
    "choose": "`where(k == 0, a, b)`",
    "convolve": "`rolling_weighted(x, weights)`",
    "correlate": "`rolling_weighted(x, weights)`",
}

# These join series one after the other in time; most people want them side by side.
_JOINS = frozenset(("append", "hstack", "concatenate"))

_MEAN = "`rolling_mean(x, n)` or `expanding_mean(x)`"
_STD = "`rolling_std(x, n)` or `expanding_std(x)`"
_MAX = "`rolling_max(x, n)` or `cummax(x)`"
_MIN = "`rolling_min(x, n)` or `cummin(x)`"
_SUM = "`rolling_sum(x, n)` or `cumsum(x)`"
_QUANTILE = "`rolling_quantile(x, n, q)`, with q from 0 to 1"
_PRODUCT = "`rolling_sum(x * y, n)` or `cumsum(x * y)`"

# The version of each statistic that ends at the current tick.
_CAUSAL = {
    "mean": _MEAN, "nanmean": _MEAN, "average": f"{_MEAN}; with weights, `rolling_weighted(x, weights)`",
    "median": "`rolling_median(x, n)`", "nanmedian": "`rolling_median(x, n)`",
    "percentile": _QUANTILE, "nanpercentile": _QUANTILE, "quantile": _QUANTILE, "nanquantile": _QUANTILE,
    "std": _STD, "nanstd": _STD, "var": "`rolling_var(x, n)`", "nanvar": "`rolling_var(x, n)`",
    "max": _MAX, "amax": _MAX, "nanmax": _MAX, "min": _MIN, "amin": _MIN, "nanmin": _MIN,
    "ptp": "`rolling_max(x, n) - rolling_min(x, n)`",
    "sum": _SUM, "nansum": _SUM, "prod": "`cumprod(x)`", "nanprod": "`cumprod(x)`",
    "argmax": "`bars_since_highest(x, n)`", "nanargmax": "`bars_since_highest(x, n)`",
    "argmin": "`bars_since_lowest(x, n)`", "nanargmin": "`bars_since_lowest(x, n)`",
    "argsort": "`rolling_rank(x, n)`", "sort": "`rolling_rank(x, n)` or `rolling_quantile(x, n, q)`",
    "all": "`rolling_count(cond, n) == n`", "any": "`rolling_count(cond, n) > 0` or `bars_since(cond)`",
    "count_nonzero": "`rolling_count(cond, n)`", "size": "`rolling_count(~isnan(x), n)`",
    "corrcoef": "`rolling_corr(x, y, n)`", "cov": "`rolling_cov(x, y, n)`",
    "polyfit": "`rolling_regression(y, n, x=x)`", "lstsq": "`rolling_regression(y, n, x=x)`",
    "roll": "`lag(x, k)`", "gradient": "`diff(x, 1)`",
    "norm": "`sqrt(rolling_sum(x * x, n))`", "vector_norm": "`sqrt(rolling_sum(x * x, n))`",
    **dict.fromkeys(_PRODUCTS, _PRODUCT),
}
# Read the whole history too, with no one version that ends at the current tick.
_WHOLE = frozenset("""
    flip flipud fliplr rot90 take sort_complex partition argpartition trim_zeros
    unique unique_all unique_counts unique_inverse unique_values
    histogram histogram_bin_edges histogram2d histogramdd bincount trapezoid trapz einsum
    fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn fftshift ifftshift
""".split())
_ANY = "one that ends at the current tick, such as `rolling_mean(x, n)`, `rolling_max(x, n)` or `lag(x, k)`"
_OWN = "functions and operators, such as `where(cond, a, b)`, `clip(x, lo, hi)` or `rolling_mean(x, n)`"


def _plain(condition) -> bool:
    """Whether a condition (or an index) holds no series, and is the same on every tick."""
    try:
        a = np.asarray(condition)
    except ValueError:  # a ragged list
        return False
    return a.dtype != object and (a.ndim == 0 or a.shape[-1] == 1)


def _runs(name: str, args: tuple, kwargs: dict) -> bool:
    """Whether NumPy's function ``name`` is right on these arguments as it stands."""
    from .expr import Expr

    if name in _PASSED:
        return True
    if name in _PRODUCTS:
        given = [*args, *kwargs.values()]
        if name == "multi_dot" and args and isinstance(args[0], (list, tuple)):
            given = list(args[0])
        return sum(isinstance(a, Expr) for a in given) < 2
    if name == "einsum":  # `"...,...->..."` works value by value; without the dots on the right it sums
        return bool(args) and isinstance(args[0], str) and args[0].replace(" ", "").endswith("->...")
    if name == "where":  # a setting that is True or False picks one of the two
        return len(args) == 3 and _plain(args[0])
    if name == "choose":
        return _plain(args[0] if args else kwargs.get("a"))
    if name == "select":
        conditions = args[0] if args else kwargs.get("condlist")
        return isinstance(conditions, (list, tuple)) and all(map(_plain, conditions))
    return False


def call(func, args: tuple, kwargs: dict):
    """``func(*args, **kwargs)`` where one of the arguments is a series."""
    from .expr import _poison, report

    name = _ALIASES.get(func.__name__, func.__name__)
    if _runs(name, args, kwargs):
        return func._implementation(*args, **kwargs)
    # the user's line: before 1.25 NumPy has a frame of its own in between
    loc = caller_loc(skip=(_NUMPY, "<__array_function__ internals>"))
    shown = f"{func.__module__}.{'round' if name == 'round' else func.__name__}".replace("numpy", "np", 1)
    if name in _CAUSAL or name in _WHOLE:
        report(Diagnostic("W0102", f"lookahead bias: `{shown}` works on the whole history, including the future", loc,
                          "full-sample function", [f"use a causal version: {_CAUSAL.get(name, _ANY)}"]))
    else:
        help = ("to combine series on each bar, use `(x + y) / 2`, or `np.stack([x, y])` with `axis=0`"
                if name in _JOINS else f"use Weir's own: {_INSTEAD.get(name, _OWN)}")
        report(Diagnostic("W0301", f"`{shown}` does not work on a series", loc, "NumPy function", [help]))
    return _poison(loc)
