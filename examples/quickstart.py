"""Quickstart: one signal, backtested on history and then run live tick by tick."""
import numpy as np

from weir import Price, Ratio, Volume, ema, rolling_mean, rolling_std, signal


@signal
def mean_rev(close: Price, vol: Volume) -> Ratio:
    """Distance from a 20-tick EMA in units of recent volatility,
    only when volume is above its 50-tick average."""
    z = (close - ema(close, 20)) / rolling_std(close, 20)
    return z.where(vol > rolling_mean(vol, 50))


rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 5_000)))
vol = rng.lognormal(5, 1, 5_000)

print(mean_rev)
print(mean_rev.explain())

history = mean_rev.backtest(close=close, vol=vol)          # backtest: whole history at once

live = mean_rev.live()                                     # live: one tick at a time
ticks = [live.update(close=c, vol=v) for c, v in zip(close, vol)]

print("last 3 backtest:", history[-3:])
print("last 3 live:    ", np.array(ticks[-3:]))
print("identical:", np.array_equal(history, np.array(ticks), equal_nan=True))
