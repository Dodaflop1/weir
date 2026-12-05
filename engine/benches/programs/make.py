"""Write the programs `engine/benches/tick.rs` times, with Weir's Python
package, as `signal.save()` does for any user:

    python engine/benches/programs/make.py

The files are checked in, so the benchmark needs no Python; run this again
only to change the set. ATR Trend and its strategy are the case study's
(case-studies/tradingview-strategies/strategies.py).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "case-studies", "tradingview-strategies")]

from weir import Price, Ratio, Time, ema, rolling_mean, rolling_std, signal  # noqa: E402
from strategies import atr_trend, atr_trend_strategy  # noqa: E402


@signal
def zscore(close: Price) -> Ratio:
    """A 20-bar z-score."""
    return (close - rolling_mean(close, 20)) / rolling_std(close, 20)


@signal
def time_ema(close: Price, t: Time) -> Ratio:
    """Distance from a 5-minute half-life EMA, in 10-minute standard deviations:
    two time windows, whose deques hold every tick of the last 10 minutes."""
    return (close - ema(close, halflife="5min", t=t)) / rolling_std(close, "10min", t=t)


if __name__ == "__main__":
    for name, sig in [("zscore", zscore), ("atr_trend", atr_trend), ("time_ema", time_ema),
                      ("atr_trend_strategy", atr_trend_strategy())]:
        path = os.path.join(HERE, name + ".weir-ir")
        sig.save(path)
        print("wrote", os.path.relpath(path, ROOT))
