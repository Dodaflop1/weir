"""The system under test: hourly prices in, one decision per hour out.

study.py investigates it; tests/test_lookahead_replay.py checks it. Everything
here is deterministic: the same seed always gives the same prices, inputs and
decisions, bit for bit.

The pipeline has two parts, as most real ones do:

1. **Inputs, prepared in pandas** (`build_inputs`): momentum, volatility and a
   daily trend taken from a separate daily table. Weir never sees how these
   were made; they reach it as finished columns.
2. **The decision rule, in Weir** (`position`): Weir compiles it and refuses
   to compile a rule that reads future values of its inputs.

The planted bugs are all in this file, each behind a switch, so every version
of the pipeline can be run side by side.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from weir import Ratio, WeirError, clip, lag, signal  # noqa: E402

# -----------------------------------------------------------------------------
# The data: two years of hourly prices from a random walk
# -----------------------------------------------------------------------------
# Every hourly move is random and independent of everything before it, so no
# rule can predict the next one: the honest long-run Sharpe ratio of any
# strategy is about 0. The market trades around the clock, and each price is
# stamped with the moment it was recorded, at the end of its hour, in the
# exchange's local time.

LOCAL_TZ = "Etc/GMT+5"  # UTC-5 all year, no daylight saving. (The sign in these zone names is inverted.)
NEW_YORK = "America/New_York"  # UTC-5 in winter, UTC-4 in summer: used for the daylight-saving run
HOURS = 2 * 365 * 24
HOURLY_MOVE = 0.003  # typical size of one hour's move: 0.3%
TYPICAL_DAY = HOURLY_MOVE * np.sqrt(24)  # typical size of one day's move
DESIGN_SEED = 7  # the one price history used while finding and fixing the bug


def make_prices(seed, tz=LOCAL_TZ):
    rng = np.random.default_rng(seed)
    stamps = pd.date_range("2024-01-01 01:00", periods=HOURS, freq="h", tz=tz)
    moves = rng.normal(0, HOURLY_MOVE, HOURS)
    return pd.Series(100 * np.exp(np.cumsum(moves)), index=stamps, name="price")


def change_the_future(prices, cutoff, rng):
    """Keep every price up to and including position `cutoff`; replace every
    later price with a different random path that starts from the same point."""
    p = prices.to_numpy().copy()
    later = len(p) - cutoff - 1
    p[cutoff + 1:] = p[cutoff] * np.exp(np.cumsum(rng.normal(0, HOURLY_MOVE, later)))
    return pd.Series(p, index=prices.index, name="price")


# -----------------------------------------------------------------------------
# The inputs, prepared in pandas
# -----------------------------------------------------------------------------
# momentum    : how much the price moved over the last 24 hours
# volatility  : how much it has been jumping around over the last week
# daily_trend : how the latest daily closing price compares with the one before
#
# The daily closes come from a separate daily table, the way a data vendor
# ships them: one row per date, no time of day, no time zone. Each local day
# ends at local midnight, and that is when its close becomes known.

def daily_table(prices):
    """One closing price per local day: the price recorded at the midnight that ends it."""
    close = prices.resample("1D", closed="right", label="left").last()
    return from_day_before(prices, pd.DataFrame({"date": close.index.tz_localize(None), "close": close.to_numpy()}))


def known_at_flawed(dates, tz):
    # The time each day's close becomes known: midnight at the end of that day.
    return (dates + pd.Timedelta(days=1)).dt.tz_localize("UTC")


def known_at_fixed(dates, tz):
    # The same, read in the exchange's local time, which is what the dates are.
    return (dates + pd.Timedelta(days=1)).dt.tz_localize(tz)


INPUT_NAMES = ["momentum", "volatility", "daily_trend"]
BUGS = (None, "whole_history", "centred")


def build_inputs(prices, known_at, bug=None):
    """The three inputs. `bug` plants one of two more lookahead bugs:
    "whole_history" standardises daily_trend with its average and spread over
    the whole history; "centred" smooths momentum with a window centred on
    each hour, half of it in the future."""
    if bug not in BUGS:
        raise ValueError(f"unknown bug {bug!r}")
    hourly_change = np.log(prices).diff()
    inputs = pd.DataFrame({
        "price": prices,
        "momentum": prices / prices.shift(24) - 1,
        "volatility": hourly_change.rolling(24 * 7).std(),
    })
    if bug == "centred":
        inputs["momentum"] = inputs["momentum"].rolling(25, center=True).mean()

    daily = daily_table(prices)
    daily["daily_trend"] = daily["close"] / daily["close"].shift(1) - 1
    if bug == "whole_history":
        trend = daily["daily_trend"]
        daily["daily_trend"] = (trend - trend.mean()) / trend.std() * TYPICAL_DAY
    daily["known_at"] = known_at(daily["date"], prices.index.tz).dt.tz_convert("UTC")

    # Each hour takes the latest daily row whose close is already known.
    hours = pd.DataFrame({"stamp": prices.index.tz_convert("UTC")})
    joined = pd.merge_asof(hours, daily, left_on="stamp", right_on="known_at")
    inputs["daily_trend"] = joined["daily_trend"].to_numpy()
    inputs["daily_row_used"] = joined["date"].to_numpy()  # kept for the trace
    return inputs


# -----------------------------------------------------------------------------
# The decision rule, in Weir
# -----------------------------------------------------------------------------
# Follow the trend when the daily trend and the 24-hour momentum agree, hold
# less when only one of them points somewhere and none when they cancel out,
# and scale the position down when the market is jumpy.

@signal
def position(momentum: Ratio, volatility: Ratio, daily_trend: Ratio) -> Ratio:
    trend_score = daily_trend / TYPICAL_DAY + momentum / TYPICAL_DAY
    size = clip(HOURLY_MOVE / volatility, 0.0, 2.0)
    return clip(trend_score / 2.0, -1.0, 1.0) * size


def decide(inputs):
    inputs["decision"] = position.backtest(**{name: inputs[name].to_numpy() for name in INPUT_NAMES})
    return inputs


def run_pipeline(prices, known_at, bug=None):
    """Raw prices in, one decision per hour out. Everything is rebuilt from scratch."""
    return decide(build_inputs(prices, known_at, bug))


def run_delivered(data):
    """The fourth bug: daily_trend arrives ready-made, in the data itself.

    `data` has a price column and a daily_trend column that someone else
    computed, with the clock bug, from the whole history before handing it
    over. The pipeline only builds the other two inputs."""
    inputs = build_inputs(data["price"], known_at_fixed)
    inputs["daily_trend"] = data["daily_trend"].to_numpy()
    return decide(inputs)


def deliver(prices):
    """The data as delivered for the fourth bug: prices plus a finished, leaky daily_trend."""
    leaky = build_inputs(prices, known_at_flawed)["daily_trend"]
    return pd.DataFrame({"price": prices, "daily_trend": leaky})


# -----------------------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------------------
def backtest(run):
    """The decision at each hour is held until the next hour's price. No trading costs."""
    price = run["price"].to_numpy()
    next_hour = np.append(price[1:] / price[:-1] - 1, np.nan)
    pnl = np.nan_to_num(run["decision"].to_numpy()) * next_hour
    pnl = pnl[np.isfinite(pnl)]
    sharpe = pnl.mean() / pnl.std() * np.sqrt(365 * 24)
    equity = np.cumprod(1 + pnl)
    return sharpe, equity[-1] - 1, equity


def hours_ahead(run):
    """For each hour: how many hours after it was the daily close it used recorded?
    Zero or less is fine. More than zero means the decision used a future price."""
    tz = run.index.tz
    recorded = (pd.to_datetime(run["daily_row_used"]) + pd.Timedelta(days=1)).dt.tz_localize(tz)
    return ((recorded - run.index.to_series()).dt.total_seconds() / 3600).to_numpy()


# -----------------------------------------------------------------------------
# The same leaks written inside the Weir rule
# -----------------------------------------------------------------------------
def compile_attempts():
    """Try to compile three leaky rules. Returns {name: the compiler's message, or None if it compiled}."""
    out = {}
    try:
        @signal
        def peeks(momentum: Ratio) -> Ratio:
            return lag(momentum, -1)  # next hour's value
        out["peeks"] = None
    except WeirError as e:
        out["peeks"] = str(e).strip()
    try:
        @signal
        def whole_history(daily_trend: Ratio) -> Ratio:
            return daily_trend - daily_trend.mean()  # average over the whole history
        out["whole_history"] = None
    except WeirError as e:
        out["whole_history"] = str(e).strip()
    try:
        @signal
        def centred(momentum: Ratio) -> Ratio:
            return momentum.rolling(25, center=True).mean()  # half the window in the future
        out["centred"] = None
    except WeirError as e:
        out["centred"] = str(e).strip()
    return out


def from_day_before(prices, daily):
    """The daily table, starting with the empty day before the first price: pandas 3 puts it there, older versions
    leave it out. (At the end of the file because the study's report prints line numbers of the code above.)"""
    day_before = prices.index[0].tz_localize(None).normalize() - pd.Timedelta(days=1)
    if daily["date"].iloc[0] == day_before:
        return daily
    return pd.concat([pd.DataFrame({"date": [day_before], "close": [np.nan]}), daily], ignore_index=True)
