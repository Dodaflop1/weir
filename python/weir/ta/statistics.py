"""Rolling statistics: ``percentile_nearest_rank`` (design 0019, §3.6 and D3).

``ta.percentile_linear_interpolation`` and ``ta.median`` follow once TradingView's
exported values say which interpolation they use (D3).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ta``.
"""

from __future__ import annotations

from ..diagnostics import Diagnostic, caller_loc
from ..expr import _numeric_input, report, rolling_quantile
from ._core import bar_count, indicator, number, ok


@indicator()
def percentile_nearest_rank(source, length, percentage):
    """The ``percentage``-th percentile of the last ``length`` bars by the nearest-rank
    method: the value at sorted position ``ceil(percentage / 100 · k)`` (1-based,
    the smallest for 0), with ``percentage`` read as the decimal you wrote (D3's snap).

    **Convention:** TradingView's ``ta.percentile_nearest_rank(source, length, percentage)``;
    ``rolling_quantile(source, length, percentage / 100, interpolation="nearest_rank")``. It
    selects a window value, so a ticked price keeps its tick.
    **Warm-up:** NaN until ``length`` bars have been seen.
    **NaN:** NaN while a NaN is among the last ``length`` bars.
    **Reference test:** ``tests/test_ta.py``: TradingView's export when one is present, the Pine transcription."""
    loc = caller_loc()
    x, n = _numeric_input(source, "ta.percentile_nearest_rank", loc), bar_count(length, "percentile_nearest_rank")
    p = number(percentage, "percentile_nearest_rank", "percentage")
    if p is not None and not 0.0 <= p <= 100.0:
        report(Diagnostic("W0301", f"`ta.percentile_nearest_rank` percentage must be in [0, 100], found {p!r}", loc,
                          f"percentage = {p!r}", ["a percentage, e.g. `90` for the 90th percentile"]))
        p = None
    if not ok(x, n, p):
        return None
    return rolling_quantile(x, n, p / 100.0, interpolation="nearest_rank")
