# The regression has an intercept already: a constant exposure adds nothing.
from weir import Price, Ratio, cs_residual, pct_change, signal


@signal
def neutral(close: Price, beta: Ratio) -> Ratio:
    return cs_residual(pct_change(close, 20), [beta, 1.0])
