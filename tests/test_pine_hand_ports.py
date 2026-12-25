"""Imported against ported by hand (design 0033, §9.3): Pine written for this test from the case study's ports, in the
ports' own conventions, translated and run beside them. Equity must match bit for bit, and so must every trade.

The ports seed Wilder's average with its first value and hold back until every indicator is defined, which the Pine
here writes out. Weir's brackets act on the fill bar in an import, as TradingView's do (design 0036, D6); the
momentum port, written before that option, is compared with the option on."""

import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "tradingview-strategies")
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_tools as tools  # noqa: E402
from weir import Orders, pine  # noqa: E402

if os.path.isdir(STUDY):
    sys.path.insert(0, STUDY)
    import strategies  # noqa: E402

UT_BOT = """//@version=5
strategy("Trailing stop signals", overlay = true, initial_capital = 10000,
     default_qty_type = strategy.percent_of_equity, default_qty_value = 100)
key = input.float(1.0, "Key value")
period = input.int(10, "ATR period")
heikin = input.bool(false, "Signals from Heikin Ashi candles")
loss = key * ta.ema(ta.tr, 2 * period - 1)
src = heikin ? request.security(ticker.heikinashi(syminfo.tickerid), timeframe.period, close) : close
line = 0.0
before = nz(line[1], 0)
line := na(src[1]) or na(loss) ? before : src > before and src[1] > before ? math.max(before, src - loss) :
   src < before and src[1] < before ? math.min(before, src + loss) : src > before ? src - loss : src + loss
shown = na(src[1]) or na(loss) ? na : line
buy = src > shown and src[1] <= shown[1]
sell = src < shown and src[1] >= shown[1]
plot(line, "Stop", color = src > line ? color.green : color.red)
if buy
    strategy.entry("Long", strategy.long)
if sell
    strategy.entry("Short", strategy.short)
"""

EWO = """//@version=6
strategy("Oscillator and exhaustion", overlay = true, initial_capital = 10000, default_qty_type = strategy.cash,
     default_qty_value = 10000)
wilder(x, n) => ta.ema(x, 2 * n - 1)
ewo = ta.sma(hl2, 5) - ta.sma(hl2, 34)
move = close - close[1]
gain = wilder(math.max(move, 0), 14)
loss = wilder(math.max(-move, 0), 14)
rsi = na(gain) ? na : gain + loss > 0 ? 100 * gain / (gain + loss) : 0
typical = hlc3
rise = typical - typical[1]
flow = typical * volume
upFlow = math.sum(na(rise) ? na : rise > 0 ? flow : 0, 14)
downFlow = math.sum(na(rise) ? na : rise < 0 ? flow : 0, 14)
mfi = 100 - 100 / (1 + upFlow / downFlow)
volOk = volume > 0.8 * ta.sma(volume, 20)
ready = not na(ewo[1]) and not na(mfi)
crossUp = rsi > 40 and rsi[1] <= 40
crossDown = rsi < 60 and rsi[1] >= 60
breakout = close > ta.highest(high, 10)[1]
sell = crossDown and mfi < 70 and ewo < ewo[1] and volOk
var bool zone = false
var int last = 0
if rsi < 30 and ready
    zone := true
buy = crossUp and mfi > 30 and ewo > ewo[1] and volOk and (breakout or zone)
if buy
    zone := false
goLong = buy and last != 1
if goLong
    last := 1
goShort = sell and last != -1
if goShort
    last := -1
bgcolor(zone ? color.new(color.blue, 90) : na)
if goLong
    strategy.entry("Buy", strategy.long)
if goShort
    strategy.entry("Sell", strategy.short)
"""

MOMENTUM = """//@version=6
strategy("Run of closes", overlay = true, initial_capital = 50000, default_qty_type = strategy.fixed,
     default_qty_value = 1, commission_type = strategy.commission.cash_per_contract, commission_value = 2.5, slippage = 1)
n = input.int(5, "Candles")
rr = input.float(1.5, "Reward / risk")
mainLow = low[n]
setup = close[n] < open[n]
for i = 0 to n - 1
    setup := setup and close[i] > open[i] and low[i] > mainLow
    if i < n - 1
        setup := setup and close[i] > close[i + 1]
if setup and strategy.position_size == 0
    strategy.entry("Long", strategy.long)
    strategy.exit("Exit", "Long", stop = mainLow, limit = close + (close - mainLow) * rr)
plotshape(setup)
"""

ATR_TREND = """//@version=5
strategy("Trend with percentile exits", overlay = true, initial_capital = 10000, slippage = 2,
     default_qty_type = strategy.percent_of_equity, default_qty_value = 10, commission_value = 0.04)
ma = ta.ema(close, 100)[1]
atr = ta.ema(ta.tr, 2 * 7 - 1)[1]
upRaw = high > ma + 3.0 * atr
downRaw = low < ma - 3.0 * atr
defined = not na(ma[2]) and not na(atr[2])
var int trend = 0
if defined and ta.barssince(not upRaw) == 2
    trend := 1
if defined and ta.barssince(not downRaw) == 2
    trend := -1
var float[] best = array.new_float()
var float[] worst = array.new_float()
if trend != trend[1]
    array.push(best, high - low)
    array.push(worst, high - low)
tp_pct = array.percentile_linear_interpolation(best, 70)
sl_pct = array.percentile_linear_interpolation(worst, 70)
flip = trend != trend[1] and not na(trend[1])
if flip and trend == 1 and strategy.position_size == 0
    strategy.entry("Trend", strategy.long)
if flip and trend == -1 and strategy.position_size == 0
    strategy.entry("TrendDown", strategy.short)
side = strategy.position_size > 0 ? 1 : -1
if strategy.position_size != 0 and not na(tp_pct) and not na(sl_pct)
    strategy.exit("TP/SL", stop = strategy.position_avg_price * (1 - side * sl_pct / 100),
         limit = strategy.position_avg_price * (1 + side * tp_pct / 100))
"""


class FillBarOrders(Orders):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw, exits_on_fill_bar=True)


def candles(seed, n=3000) -> pd.DataFrame:
    """Prices with calm and wild stretches, so that every strategy trades."""
    rng = np.random.default_rng(seed)
    vol = np.repeat(rng.choice([0.002, 0.006, 0.015], n // 250 + 1), 250)[:n]
    close = 100 * np.exp(np.cumsum(vol * rng.standard_normal(n) + 0.0003))
    open_ = np.r_[close[:1], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(0.002 * rng.standard_normal(n)))
    low = np.minimum(open_, close) * (1 - np.abs(0.002 * rng.standard_normal(n)))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.lognormal(8, 0.5, n).round()})


@unittest.skipUnless(os.path.isdir(STUDY), "the case study is not here")
class HandPorts(unittest.TestCase):
    def same(self, source, port, at_least, columns=None, **options) -> None:
        t = pine.translate(source, **options)
        self.assertTrue(t.ok, t.report())
        trades = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(6):
                df = candles(seed)
                extra = columns(df) if columns else {}
                for engine in tools.ENGINES:
                    a, b = (s.backtest(df, engine=engine, **extra) for s in (t.make(), port))
                    np.testing.assert_array_equal(np.asarray(a.equity), np.asarray(b.equity), f"seed {seed}, {engine}")
                    pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)
                trades += len(a.trades)
        self.assertGreater(trades, at_least)

    def test_ut_bot(self):
        self.same(UT_BOT, strategies.ut_bot_strategy(), 1000)

    def test_ewo(self):
        self.same(EWO, strategies.ewo_strategy(), 40)

    def test_momentum(self):
        with mock.patch.object(strategies, "Orders", FillBarOrders):
            port = strategies.momentum_strategy()[0]
        self.same(MOMENTUM, port, 40, tick=0.25, point_value=20)

    def test_atr_trend_in_part(self):
        def columns(df):
            tp, sl = strategies.trend_targets(df)
            return {"tp_pct": tp, "sl_pct": sl}
        self.assertFalse(pine.translate(ATR_TREND, tick=1).ok)
        self.same(ATR_TREND, strategies.atr_trend_strategy(), 30, columns, tick=1, partial=True)


if __name__ == "__main__":
    unittest.main()
