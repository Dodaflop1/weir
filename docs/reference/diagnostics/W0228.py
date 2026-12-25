# pandas' `qcut(labels=False)` counts from 0; Weir's lowest bucket is 1.
from weir import Price, Ratio, cs_bucket, pct_change, signal, where


@signal
def short_leg(close: Price) -> Ratio:
    return where(cs_bucket(pct_change(close, 20), 5) == 0, -1.0, 0.0)
