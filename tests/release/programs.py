"""The programs a release saves (``scripts/release_fixtures.py``), one per feature, with their data.

Each release keeps its own copy of this file beside what its wheel gave (``tests/release/0.8.1/programs.py``), so a
change here is a change for the next release only. To add a feature, add a program at the end.

The rules that keep the results the same bits on every system:

- only Weir's public API, so that every later version can still compile the source;
- data from whole numbers over a power of two or a hundred (``Whole``, in plain Python integers), never from numpy's
  random numbers, whose stream may change;
- ``log``, ``exp`` and powers only where the exact answer is a whole number, since they call the system's maths
  library (``maths_library``);
- calendars that start and end in the past: a program holds its calendar, and the time-zone database may still change
  what it says about the years to come (Weir's own default runs to 2099);
- prices and fills above 0: what happens at 0 and below was changed on purpose after 0.8.1 (LUC-173, LUC-175).
"""

import warnings

import numpy as np
import pandas as pd

import weir
import weir.futures as wf
from weir import (Bool, Breakeven, Calendar, Capacity, Category, Costs, Events, Margin, Orders, Price, Ratio, Time,
                  Volume, Weights, actions, adjusted, as_float, as_traded, bars_since, bars_since_highest,
                  bars_since_lowest, both, by_time, ceil, clip, contracts, crossover, crossunder, cs_bottom, cs_count,
                  cs_demean, cs_mean, cs_rank, cs_sum, cs_top, cs_zscore, cummax, cummin, cumprod, cumsum,
                  day_of_month, diff, either, ema, exp, expanding_mean, expanding_std, ffill, fillna, floor,
                  from_entry, highest, hour, hours, isnan, lag, limit, local_date, log, lowest, maximum, minimum,
                  minute, minute_of_day, month, notional, pct_change, percent_of_equity, portfolio, retick, risk,
                  rolling_corr, rolling_count, rolling_cov, rolling_kurt, rolling_max, rolling_mean, rolling_meandev,
                  rolling_median, rolling_min, rolling_quantile, rolling_rank, rolling_regression, rolling_skew,
                  rolling_std, rolling_sum, rolling_var, rolling_vwap, rolling_weighted, scan,
                  session_close, session_open, sign, signal, sqrt, stop, stop_limit, strategy, ta, timeframe, trail,
                  units, valuewhen, vwap, weekday, where, year, zscore)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close

QUARTER = Price(tick=0.25)
CENT = Price(tick=0.01)
HOUR = 3_600_000_000  # microseconds
NEW_YORK = Calendar.session("America/New_York", "09:30", "16:00", holidays=["2024-03-29"],
                            early_closes={"2024-03-13": "13:00"}, start="2024-01-01", end="2024-12-31",
                            name="New York")
CHICAGO = Calendar.session("America/Chicago", "17:00", "16:00", holidays=["2025-12-25"], start="2025-06-01",
                           end="2026-06-30", name="Chicago")
FX = Calendar.session("America/New_York", "17:00", "17:00", start="2024-01-01", end="2024-12-31", name="FX")
MIDNIGHTS = Calendar("America/New_York", start="2024-01-01", end="2024-12-31", name="New York midnights")
CHICAGO_2024 = Calendar.session("America/Chicago", "17:00", "16:00", start="2024-01-01", end="2024-12-31",
                                name="Chicago")

PROGRAMS = {}  # name -> (the program, its data: a function giving (data, {event input: table}))


def _add(data):
    def add(program):
        PROGRAMS[program.name] = (program, data)
        return program
    return add


# --- data ---------------------------------------------------------------------------------------------------------
class Whole:
    """Whole numbers that look random, the same on every system: a 64-bit linear congruential generator."""

    def __init__(self, seed):
        self.x = seed

    def one(self, low, high) -> int:
        """A whole number from ``low`` to ``high``, both included."""
        self.x = (self.x * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407) % 2 ** 64
        return low + (self.x >> 33) % (high - low + 1)

    def many(self, n, low, high) -> list:
        return [self.one(low, high) for _ in range(n)]


def _column(whole, over=1) -> np.ndarray:
    return np.array(whole, dtype=np.float64) / over


def _bars(w, n, over=8, level=800, step=14, gap=6, wick=9) -> dict:
    """Open, high, low and close in whole parts of ``1 / over``, a walk that stays above half of where it starts."""
    o, h, lo, c = [], [], [], []
    last = level
    for _ in range(n):
        opened = max(last + w.one(-gap, gap), level // 2)
        last = max(opened + w.one(-step, step), level // 2)
        o.append(opened)
        c.append(last)
        h.append(max(opened, last) + w.one(0, wick))
        lo.append(min(opened, last) - w.one(0, wick))
    return {"open": _column(o, over), "high": _column(h, over), "low": _column(lo, over), "close": _column(c, over)}


def _blank(columns, rows, names=("open", "high", "low", "close")) -> dict:
    """``columns`` with nothing (NaN) in the rows ``rows`` of ``names``."""
    for n in names:
        columns[n][list(rows)] = np.nan
    return columns


def _sides(w, n, one_in=5) -> np.ndarray:
    """An entry request on one row in ``one_in``: 1 for long, -1 for short, else 0."""
    return _column([0 if w.one(1, one_in) > 1 else 2 * w.one(0, 1) - 1 for _ in range(n)])


def _times(n, start="2024-03-06 09:00", freq="1h", w=None, missing=0) -> pd.DatetimeIndex:
    """``n`` bar starts in UTC; with ``missing``, about one bar in ``missing`` is left out."""
    if w is None:
        return pd.date_range(start, periods=n, freq=freq, tz="UTC")
    all_of_them = pd.date_range(start, periods=2 * n, freq=freq, tz="UTC")
    kept = [i for i in range(2 * n) if i == 0 or w.one(1, missing) > 1]
    return all_of_them[kept[:n]]


def _panel(frames) -> pd.DataFrame:
    """A long panel from ``{instrument: frame}``, in time order."""
    parts = []
    for name, df in frames.items():
        df = df.copy()
        df.index = pd.MultiIndex.from_arrays([df.index, [name] * len(df)], names=["t", "instrument"])
        parts.append(df)
    return pd.concat(parts).sort_index(kind="stable")


def _lanes(seed, n, columns, freq="1h", over=8) -> pd.DataFrame:
    """Four instruments over ``n`` bars: A and B throughout, C lists late, D delists early; some bars missing.
    ``columns(w, bars, rows)`` adds columns."""
    times = _times(n, freq=freq)
    frames = {}
    for j, (name, first, last) in enumerate([("A", 0, n), ("B", 0, n), ("C", n // 4, n), ("D", 0, 3 * n // 4)]):
        w = Whole(seed + j)
        rows = [i for i in range(first, last) if i in (first, last - 1) or w.one(1, 12) > 1]
        bars = _bars(w, len(rows), over, level=(400 + 300 * j) * over // 8)
        frames[name] = pd.DataFrame({**bars, **columns(w, bars, len(rows))}, index=times[rows])
    return _panel(frames)


def _prices(seed, n=90, over=8, blank=(17, 18, 52), start="2024-03-06 09:00", freq="1h", missing=0, more=None, **kw):
    def data():
        w = Whole(seed)
        bars = _blank(_bars(w, n, over, **kw), blank)
        if more is not None:
            bars.update(more(w, n, bars))
        return pd.DataFrame(bars, index=_times(n, start, freq, w if missing else None, missing)), {}
    return data


def _with_side(w, n, bars):
    return {"side": _sides(w, n)}


# --- signals ------------------------------------------------------------------------------------------------------
def _two_columns():
    w = Whole(101)
    a, b = _column(w.many(60, -40, 40), 8), _column(w.many(60, -40, 40), 8)
    a[[9, 30]] = np.nan
    b[[9, 41]] = np.nan
    b[20] = a[20]
    return pd.DataFrame({"a": a, "b": b}), {}


@_add(_two_columns)
@signal
def arithmetic(a: Ratio, b: Ratio):
    return {"sum": a + b, "difference": a - b, "product": a * b, "quotient": a / b, "negative": -a, "size": abs(a),
            "sign": sign(a), "root": sqrt(a), "smaller": minimum(a, b), "larger": maximum(a, b),
            "above": where(a > b, 1.0, 0.0), "at_least": where(a >= b, 1.0, 0.0), "below": where(a < b, 1.0, 0.0),
            "at_most": where(a <= b, 1.0, 0.0), "equal": where(a == b, 1.0, 0.0), "other": where(a != b, 1.0, 0.0),
            "logic": where(((a > 0.0) & (b > 0.0)) | ~(a > -2.0), a, b), "missing": where(isnan(a), 1.0, 0.0),
            "filled": fillna(a, 0.5), "clipped": clip(a, -1.5, 2.5), "square": a ** 2}


@_add(_prices(102, more=lambda w, n, b: {"volume": _column(w.many(n, 100, 900))}))
@signal
def count_windows(close: Price, high: Price, volume: Volume):
    return {"lag": lag(close, 3), "diff": diff(close, 2), "change": pct_change(close), "sum": rolling_sum(close, 5),
            "mean": rolling_mean(close, 7), "var": rolling_var(close, 6), "std": rolling_std(close, 6),
            "min": rolling_min(close, 9), "max": rolling_max(high, 9), "zscore": zscore(close, 10),
            "ema": ema(close, 8), "count": rolling_count(close > lag(close), 6),
            "since": bars_since(close > rolling_max(lag(high), 4)), "vwap": rolling_vwap(close, volume, 5)}


@_add(_prices(103, blank=(17, 18), more=lambda w, n, b: {"volume": _column(w.many(n, 100, 900))}))
@signal
def running_values(close: Price, volume: Volume):
    c = ffill(close)
    return {"sum": cumsum(volume), "max": cummax(c), "min": cummin(c), "mean": expanding_mean(c),
            "std": expanding_std(c), "ffill": c, "vwap": vwap(c, volume)}


@_add(_prices(104, freq="1min", missing=4))
@signal
def time_windows(t: Time, close: Price):
    return {"sum": rolling_sum(close, "5min"), "mean": rolling_mean(close, "7min"), "var": rolling_var(close, "9min"),
            "std": rolling_std(close, "9min"), "min": rolling_min(close, "6min"), "max": rolling_max(close, "6min"),
            "ema": ema(close, halflife="4min"), "gap": (t - lag(t)) / weir.minutes(1)}


@_add(_prices(106))
@signal
def loop_state(close: Price, low: Price):
    def step(level, count):
        up = close > level
        return where(up, maximum(level, low * 1.0), level * 0.75 + low * 0.25), where(up, count + 1.0, 0.0)
    level, count = scan((0.0, 0.0), step, unit=(Price, Ratio))
    return {"level": level, "count": count, "mean": rolling_mean(level, 4)}


@_add(_prices(107, over=4))
@signal
def tick_prices(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER):
    return {"range": high - low, "sum": open + close, "double": close * 2, "moves": cumsum(close - open),
            "window": rolling_sum(high - low, 5), "float": as_float(close), "half": retick(close, 0.125),
            "coarse": retick(close, 0.5, rounding="nearest"), "average": retick(ema(close, 5), 0.25, rounding="nearest"),
            "highest": rolling_max(high, 4), "above": where(close > open, 1.0, 0.0)}


def _exact_arguments():
    w = Whole(108)
    return pd.DataFrame({"zero_or_one": _column(w.many(40, 0, 1)), "power": _column([2 ** k for k in w.many(40, 0, 5)]),
                         }), {}


@_add(_exact_arguments)
@signal
def maths_library(zero_or_one: Ratio, power: Ratio):
    return {"log": log(zero_or_one), "exp": exp(zero_or_one * 0.0), "cube": power ** 3, "inverse": power ** -1}


@_add(_prices(109, n=80, start="2024-03-09 15:10", freq="35min"))
@signal
def calendar_fields(t: Time, close: Price):
    ny = "America/New_York"
    return {"year": year(t), "month": month(t, ny), "day": day_of_month(t, ny), "weekday": weekday(t, ny),
            "hour": hour(t, ny), "minute": minute(t), "minute_of_day": minute_of_day(t, "Europe/London"),
            "date": local_date(t, ny), "opens": where(session_open(t, "09:30", ny), 1.0, 0.0),
            "closes": where(session_close(t, "16:00", ny, bar="35min"), 1.0, 0.0), "close": rolling_mean(close, 2)}


@_add(_prices(110, n=110, freq="1h", missing=9, start="2024-03-06 13:00"))
@signal
def timeframes(t: Time, open: Price, high: Price, low: Price, close: Price):
    h4, d1 = timeframe("4h", bar="1h"), timeframe("1D", bar="1h", calendar=MIDNIGHTS)
    bar = h4.ohlc(open, high, low, close)
    return {"open": bar["open"], "high": bar["high"], "low": bar["low"], "close": bar["close"],
            "count": h4.count(close), "sum": h4.sum(close), "so_far": h4.so_far.max(high), "opened": h4.so_far.first(open),
            "closed": where(h4.closed, 1.0, 0.0), "fresh": where(h4.fresh, 1.0, 0.0),
            "ema": ema(bar["close"], 3, on=h4), "day_high": d1.max(high), "day_low": d1.so_far.min(low),
            "since": (t - d1.start) / hours(1), "until": (d1.end - t) / hours(1), "date": d1.date}


@_add(_prices(111, n=110, freq="3h", start="2024-02-27 02:00"))
@signal
def session_timeframes(t: Time, high: Price, close: Price):
    day = timeframe("1D", bar="1h", calendar=NEW_YORK)
    week = timeframe("1W", bar="1h", calendar=NEW_YORK)
    months = timeframe("month", bar="1h", calendar=NEW_YORK)
    return {"day": day.last(close), "day_count": day.count(close), "day_date": day.date, "week": week.max(high),
            "month": months.first(close), "month_so_far": months.so_far.last(close),
            "mean": rolling_mean(day.last(close), 3, on=day)}


@_add(_prices(112, n=60, freq="4h", start="2024-03-07 01:00"))
@signal
def fx_days(t: Time, close: Price):
    day = timeframe("1D", bar="1h", calendar=FX)
    return {"last": day.last(close), "count": day.count(close), "sum": day.so_far.sum(close)}


def _pairs():
    w = Whole(113)
    x, y = _column(w.many(80, -30, 30), 4), _column(w.many(80, 200, 260), 4)
    x[[22, 23]] = np.nan
    y[50] = np.nan
    return pd.DataFrame({"x": x, "y": y}, index=_times(80, freq="1min", w=w, missing=5)), {}


@_add(_pairs)
@signal
def rolling_statistics(t: Time, x: Ratio, y: Price):
    line, trend = rolling_regression(y, 8, x=x), rolling_regression(y, 7)
    return {"median": rolling_median(y, 7), "quantile": rolling_quantile(y, 9, 0.25),
            "nearest": rolling_quantile(y, 9, 0.9, interpolation="nearest_rank"), "rank": rolling_rank(y, 8),
            "percent": rolling_rank(y, 8, method="max", pct=True), "cov": rolling_cov(x, y, 8),
            "corr": rolling_corr(x, y, 8), "slope": line.slope, "intercept": line.intercept, "r2": line.r2,
            "trend": trend.slope, "fitted": trend.fitted, "meandev": rolling_meandev(y, 6),
            "weighted": rolling_weighted(y, [0.125, 0.25, 0.625]), "median_time": rolling_median(y, "8min"),
            "rank_time": rolling_rank(y, "8min"), "corr_time": rolling_corr(x, y, "12min")}


@_add(_prices(114))
@signal
def rounding_and_memory(open: Price, high: Price, low: Price, close: Price):
    r = close / 7.0 / lag(close, 1) * lag(close, 1)
    fast, slow = rolling_mean(close, 3), rolling_mean(close, 8)
    return {"remainder": close % 3.0, "floor": floor(r / 1.0), "ceil": ceil(r), "round": round(r, 2),
            "tens": r.round(-1), "product": cumprod(fillna(close / open, 1.0)), "skew": rolling_skew(close, 8),
            "kurt": rolling_kurt(close, 8), "highest": highest(high, 6), "lowest": lowest(low, 6),
            "since_high": bars_since_highest(high, 6), "since_low": bars_since_lowest(low, 6),
            "value": valuewhen(crossover(fast, slow), close), "before": valuewhen(crossunder(fast, slow), close, 1),
            "both": where(both(close > open, fast > slow), 1.0, 0.0),
            "either": where(either(close > open, fast > slow), 1.0, 0.0)}


@_add(_prices(115, n=100, blank=()))
@signal
def indicators(high: Price, low: Price, close: Price):
    macd, bands, channel = ta.macd(close, 5, 9, 4), ta.bb(close, 10, 2.0), ta.kc(high, low, close, 10, 1.5)
    k, d = ta.stoch_kd(high=high, low=low, source=close, period_k=8, smooth_k=3, period_d=3)
    plus, minus, adx = ta.dmi(high, low, close, 7, 7)
    return {"sma": ta.sma(close, 5), "ema": ta.ema(close, 6), "rma": ta.rma(close, 6), "wma": ta.wma(close, 6),
            "atr": ta.atr(high, low, close, 7), "stdev": ta.stdev(close, 8), "rsi": ta.rsi(close, 7),
            "macd": macd[0], "signal": macd[1], "upper": bands[1], "lower": bands[2], "channel": channel[1],
            "stoch": ta.stoch(close, high, low, 8), "k": k, "d": d, "cci": ta.cci(close, 9), "plus": plus,
            "minus": minus, "adx": adx, "percentile": ta.percentile_nearest_rank(close, 9, 75.0)}


# --- several instruments, events, adjusted prices -----------------------------------------------------------------
def _universe():
    return _lanes(120, 40, lambda w, b, n: {"volume": _column(w.many(n, 100, 900)),
                                            "sector": _column(w.many(1, 1, 2) * n)}), {}


@_add(_universe)
@signal
def cross_section(close: Price, volume: Volume, sector: Category):
    r = close / lag(close, 3) - 1.0
    liquid = rolling_mean(volume, 3) > 300.0
    return {"rank": cs_rank(r), "in_sector": cs_rank(r, by=sector), "mean": cs_mean(r, among=liquid),
            "demean": cs_demean(r), "zscore": cs_zscore(r), "count": cs_count(r > 0.0), "sum": cs_sum(volume),
            "top": where(cs_top(r, 1), 1.0, 0.0), "bottom": where(cs_bottom(r, 2, among=liquid), 1.0, 0.0),
            "smooth": ema(cs_rank(r), 4)}


def _us(times) -> np.ndarray:
    return np.asarray(times.as_unit("us").asi8)


def _reports():
    w = Whole(121)
    times = _times(80, w=w, missing=7)
    first = int(_us(times)[0])
    known = [first + w.one(-4 * 60, 95 * 60) * 60_000_000 for _ in range(34)]
    known = sorted(known + [first + 20 * HOUR] * 2)  # two at once, exactly on a bar's end
    quarter = [k // 3 for k in range(36)]
    eps = pd.DataFrame({"known_at": known, "actual": _column(w.many(36, 40, 90), 64),
                        "estimate": _column(w.many(36, 40, 90), 64),
                        "period": [first - 400 * HOUR + 20 * HOUR * q for q in quarter],
                        "revision": [k % 3 for k in range(36)]})
    eps.loc[[5, 17], "actual"] = np.nan
    funding = pd.DataFrame({"known_at": [first + 8 * HOUR * k for k in range(13)],
                            "rate": _column(w.many(13, -20, 40), 2 ** 16), "mark": _column(w.many(13, 390, 410), 4)})
    x = _column(w.many(80, -8, 8), 4)
    return pd.DataFrame({"x": x}, index=times), {"eps": eps, "funding": funding}


@_add(_reports)
@signal
def event_tables(t: Time, x: Ratio,
                 eps: Events(actual=Price, estimate=Price, bar="1h", delay="5min", period=True, revision=True,
                             vintage="pit"),
                 funding: Events(rate=Ratio, mark=QUARTER, bar="1h")):
    surprise = eps.actual - eps.estimate
    return {"actual": eps.actual, "before": lag(eps.actual, 2), "mean": rolling_mean(surprise, 3),
            "age": eps.age / hours(1), "count": eps.count(), "count_3h": eps.count("3h"),
            "arrived": where(eps.arrived, 1.0, 0.0), "new": eps.new_count, "new_sum": eps.new_sum(surprise),
            "known": (eps.known_at - t) / hours(1), "period": (eps.period - t) / hours(1),
            "first": eps.first(eps.actual), "latest": eps.latest(eps.actual),
            "year_ago": eps.period_ago(eps.actual, 1, revisions="latest"), "at_open": eps.at_open.actual * x,
            "funding": funding.new_sum(funding.rate * funding.mark), "mark": funding.mark}


def _panel_reports():
    df = _lanes(122, 36, lambda w, b, n: {})[["close"]]
    w = Whole(129)
    first = int(_us(df.index.levels[0])[0])
    known = sorted(first + w.one(-3 * 60, 38 * 60) * 60_000_000 for _ in range(30))
    names = ["ABCD"[w.one(0, 3)] for _ in range(30)]
    names[0] = names[2] = "C"  # reports of an instrument that hasn't listed yet
    news = pd.DataFrame({"known_at": known, "instrument": names, "score": _column(w.many(30, -16, 16), 8)})
    rates = pd.DataFrame({"known_at": [first + (7 * k - 2) * HOUR for k in range(6)],
                          "rate": _column(w.many(6, 200, 300), 64)})
    return df, {"news": news, "rates": rates}


@_add(_panel_reports)
@signal
def panel_events(t: Time, close: Price, news: Events(score=Ratio, bar="1h"),
                 rates: Events(rate=Ratio, bar="1h", scope="global")):
    return {"score": news.score, "new": news.new_count, "rate": rates.rate, "change": rates.rate - lag(rates.rate, 1),
            "rank": cs_rank(news.score, among=news.age < hours(12)), "close": rolling_mean(close, 3)}


def _actions(rows) -> pd.DataFrame:
    """The actions table from ``(instrument or None, effective, kind, value, announced)`` rows, in the order they
    were announced."""
    rows = sorted(rows, key=lambda r: r[4])
    df = pd.DataFrame({"instrument": [r[0] for r in rows], "effective": pd.DatetimeIndex([r[1] for r in rows]),
                       "kind": [r[2] for r in rows], "value": [r[3] for r in rows],
                       "announced": pd.DatetimeIndex([r[4] for r in rows])})
    if rows[0][0] is None:
        df = df.drop(columns="instrument")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return actions.events(df)


def _split_prices(bars, splits, names=("open", "high", "low", "close")) -> dict:
    """``bars`` as they traded: divided by each split's ``value`` (a power of two) from its row on."""
    for row, value in splits:
        for n in names:
            bars[n][row:] /= value
    return bars


def _adjusted_bars():
    w = Whole(123)
    times = _times(70, freq="1D", start="2024-01-02 14:30")
    bars = _split_prices(_bars(w, 70), [(20, 2.0), (48, 0.25)])
    bars["volume"] = _column(w.many(70, 1_000, 9_000))
    day = pd.Timedelta("1D")
    table = _actions([(None, times[20], "split", 2.0, times[12]), (None, times[30] - day / 4, "dividend", 0.5, times[25]),
                      (None, times[40], "roll", 1.03125, times[39]), (None, times[48], "split", 0.25, times[44]),
                      (None, times[60], "dividend", 0.25, times[60])])
    return pd.DataFrame(bars, index=times), {"actions": table}


def _session_news():
    w = Whole(124)
    times = pd.DatetimeIndex([t for t in _times(40, start="2024-03-05 15:00", freq="1D") if t.weekday() < 5
                              and t != pd.Timestamp("2024-03-29 15:00", tz="UTC")])
    first = int(_us(times)[0])
    known = sorted(first + w.one(0, 38 * 24 * 60) * 60_000_000 for _ in range(20))
    news = pd.DataFrame({"known_at": known, "score": _column(w.many(20, -16, 16), 8),
                         "beat": _column(w.many(20, 0, 1))})
    return pd.DataFrame(_bars(w, len(times)), index=times), {"news": news}


@_add(_session_news)
@signal
def session_events(t: Time, close: Price, news: Events(score=Ratio, beat=Bool, bar="session", calendar=NEW_YORK)):
    return {"score": news.score, "count": news.count(), "beat": where(news.beat, 1.0, 0.0),
            "move": where(news.arrived, close - lag(close, 1), 0.0)}


@_add(_adjusted_bars)
@signal
def adjusted_prices(t: Time, high: Price, low: Price, close: Price, volume: Volume):
    a, v = adjusted(close), adjusted(volume)
    return {"return": a / lag(a, 1) - 1.0, "volume": v / lag(v, 2), "stop": as_traded(rolling_min(adjusted(low), 5)),
            "range": (rolling_max(adjusted(high), 4) - rolling_min(adjusted(low), 4)) / a,
            "var": as_traded(rolling_var(a, 4)) / (close * close)}


# --- strategies ---------------------------------------------------------------------------------------------------
@_add(_prices(130, n=100))
@strategy(size=units(3), costs=Costs(commission_pct=0.05, commission_per_order=1.0, slippage=0.0625),
          capital=20_000.0)
def market_orders(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 4), ema(close, 11)
    return Orders(entry=where(fast > slow, 1.0, -1.0), exit=bars_since(crossover(fast, slow)) > 14.0,
                  stop=from_entry(-0.03), target=from_entry(0.04))


@_add(_prices(131, n=100, over=4, level=1_600, more=_with_side))
@strategy(size=risk(400), costs=Costs(commission_per_unit=0.25, slippage_ticks=1, half_spread_ticks=1),
          capital=50_000.0)
def ticks_and_risk(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, side: Ratio) -> Orders:
    distance = rolling_mean(high - low, 6) * 2.0
    return Orders(entry=side, stop=as_float(close) - side * distance, target=from_entry(0.02), frozen=True)


@_add(_prices(6132, n=110, over=4, level=1_600, more=lambda w, n, b: {"side": _sides(w, n, 4)}))
@strategy(size=notional(9_000), costs=Costs(commission_pct=0.02, slippage_ticks=1), capital=30_000.0)
def reverse_and_on_close(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, side: Ratio) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.02), when_in_position="reverse",
                  exit_on_close=open < lag(close, 1) * 0.9975)


@_add(_prices(133, n=110, more=lambda w, n, b: {"side": _sides(w, n, 4)}))
@strategy(size=percent_of_equity(50), costs=Costs(commission_pct=0.03), capital=10_000.0)
def limit_entries(open: Price, high: Price, low: Price, close: Price, side: Ratio) -> Orders:
    return Orders(entry=side, entry_type=limit(close * (1.0 - side / 128.0)), expire=4, cancel=close > lag(high, 2),
                  stop=from_entry(-0.02), target=from_entry(0.015))


@_add(_prices(134, n=110, more=lambda w, n, b: {"side": _sides(w, n, 4)}))
@strategy(size=units(5), costs=Costs(slippage=0.03125), capital=10_000.0)
def stop_entries(open: Price, high: Price, low: Price, close: Price, side: Ratio) -> Orders:
    return Orders(entry=side, entry_type=stop(close * (1.0 + side / 128.0)), stop=from_entry(-0.012),
                  target=from_entry(0.012), exits_on_fill_bar=True)


@_add(_prices(135, n=110, over=4, level=1_600, more=lambda w, n, b: {"side": _sides(w, n, 4)}))
@strategy(size=contracts(2, point_value=20), costs=Costs(commission_per_unit=2.0, slippage_ticks=1),
          capital=100_000.0)
def stop_limit_entries(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, side: Ratio) -> Orders:
    trigger = as_float(close) * (1.0 + side / 256.0)
    return Orders(entry=side, entry_type=stop_limit(trigger, trigger * (1.0 + side / 512.0)), expire=6,
                  target=from_entry(0.01), stop=from_entry(-0.01))


@_add(_prices(136, n=120, more=_with_side))
@strategy(size=units(4), costs=Costs(commission_per_order=0.5), capital=10_000.0)
def trailing_stop(open: Price, high: Price, low: Price, close: Price, side: Ratio) -> Orders:
    return Orders(entry=side, stop=trail(rolling_mean(high - low, 5) * 1.5, activate=from_entry(0.005)),
                  breakeven=Breakeven(from_entry(0.0075), moves="stop", offset=0.125), target=from_entry(0.05))


@_add(_prices(137, n=100, over=4, level=1_600, more=_with_side))
@strategy(size=units(10), costs=Costs(commission_pct=0.01, slippage_pct=0.03, half_spread_pct=0.02), capital=50_000.0)
def percent_costs(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, side: Ratio) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.015), target=from_entry(0.02), breakeven=from_entry(-0.01))


def _spreads(w, n, bars):
    spread = _column(w.many(n, 1, 6), 32)
    spread[[0, 1, 30, 31, 32, 33, 34]] = np.nan
    return {"side": _sides(w, n, 4), "spread": spread}


@_add(_prices(6138, n=120, freq="15min", start="2024-03-08 13:00", more=_spreads))
@strategy(size=units(10), capital=20_000.0)
def costs_over_time(t: Time, open: Price, high: Price, low: Price, close: Price, side: Ratio,
                    spread: Price) -> Orders:
    by_hour = by_time([("09:30", "10:30", 0.125), ("15:30", "16:00", 0.0625, "Mon-Fri")], 0.03125,
                      calendar=MIDNIGHTS, bar="15min")
    return Orders(entry=side, stop=from_entry(-0.01), target=from_entry(0.012),
                  costs=Costs(commission_pct=0.02, half_spread=spread, slippage=by_hour, max_age=3))


@_add(_prices(139, n=110, more=lambda w, n, b: {"side": _sides(w, n, 4), "volume": _column(w.many(n, 0, 900))}))
@strategy(size=units(120), costs=Costs(slippage=0.03125), capital=100_000.0, capacity=Capacity(0.2, impact=0.02))
def capped_by_volume(open: Price, high: Price, low: Price, close: Price, volume: Volume, side: Ratio) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.02), target=from_entry(0.02), when_in_position="reverse",
                  open_volume=rolling_mean(volume, 3))


def _margin_columns(w, n, bars):
    initial = _column(w.many(n, 2, 4), 8)
    initial[[7, 40]] = np.nan
    rate = _column(w.many(n, 2, 40))
    rate[w.many(12, 0, n - 1)] = np.nan  # nothing to borrow: a short is refused
    funding = _column([w.one(-4, 6) if i % 8 == 7 else 0 for i in range(n)], 64)
    return {"side": _sides(w, n, 4), "initial": initial, "rate": rate, "paid": funding}


@_add(_prices(4140, n=120, step=50, gap=40, wick=24, more=_margin_columns))
@strategy(size=percent_of_equity(350), costs=Costs(commission_pct=0.04), capital=10_000.0,
          margin=Margin(0.25, 0.15, 1.0, initial_short=0.5, maintenance_short=0.25), borrow_pct=10.0, cash_pct=8.0,
          funding_pct=0.01, funding_every="8h", bar="1h")
def margin_and_financing(t: Time, open: Price, high: Price, low: Price, close: Price, side: Ratio, initial: Ratio,
                         rate: Ratio, paid: Price) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.3), when_in_position="reverse", initial_margin=initial,
                  maintenance_margin=initial * 0.5, borrow=rate, funding=paid)


@_add(_prices(11_141, n=150, over=4, level=1_600))
@strategy(size=contracts(3, point_value=2), costs=Costs(commission_per_unit=0.5, slippage_ticks=1), capital=5_000.0,
          bar="1h", account_rules=AccountRules(
              CHICAGO_2024, daily_loss=DailyLoss(60), max_drawdown=MaxDrawdown(260, trail="intraday"),
              max_contracts=2, max_trades_per_day=4, flat_by="14:45", target=150, min_days=2, max_day_share=0.75,
              on_pass="continue"))
def account_rules(t: Time, open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER) -> Orders:
    return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0), stop=from_entry(-0.01),
                  when_in_position="reverse")


@_add(_prices(37_142, n=150))
@strategy(size=units(4), costs=Costs(slippage=0.0625), capital=5_000.0, bar="1h", account_rules=AccountRules(
    MIDNIGHTS, daily_loss=DailyLoss(40, basis="realized"),
    max_drawdown=MaxDrawdown(180, trail="eod", lock_at=None), flat_by=before_close("90min"), target=120, min_days=2,
    start="2024-03-06 15:00", path="worst"))
def account_rules_worst_path(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > lag(close, 3), 1.0, -1.0), entry_type=limit(close * 1.0), stop=from_entry(-0.01),
                  target=from_entry(0.01))


def _sleeve_data():
    return _lanes(1150, 60, lambda w, b, n: {"side": _sides(w, n, 4)}), {}


@_add(_sleeve_data)
@strategy(size=percent_of_equity(80), costs=Costs(commission_pct=0.05, slippage=0.03125), capital=40_000.0, sleeves=4)
def sleeves(open: Price, high: Price, low: Price, close: Price, side: Ratio) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.03), target=from_entry(0.03))


def _split_strategy():
    w = Whole(151)
    times = _times(100, start="2024-03-06 14:00", freq="1h")
    bars = _split_prices(_bars(w, 100), [(35, 2.0), (70, 0.5)])
    bars["side"] = _sides(w, 100, 4)
    return pd.DataFrame(bars, index=times), {"actions": _actions([(None, times[35], "split", 2.0, times[20]),
                                                                (None, times[70], "split", 0.5, times[60])])}


@_add(_split_strategy)
@strategy(size=units(100), costs=Costs(commission_per_unit=0.0078125), capital=50_000.0)
def held_across_splits(t: Time, open: Price, high: Price, low: Price, close: Price, side: Ratio) -> Orders:
    return Orders(entry=side, stop=as_traded(rolling_min(adjusted(low), 12)), target=from_entry(0.05))


# --- portfolios ---------------------------------------------------------------------------------------------------
@_add(lambda: (_lanes(160, 50, lambda w, b, n: {}, freq="1D"), {}))
@portfolio(capital=100_000.0, costs=Costs(commission_pct=0.05, slippage=0.03125))
def top_two(t: Time, open: Price, close: Price) -> Weights:
    best = cs_top(close / lag(close, 4), 2)
    return Weights(where(best, 0.5, 0.0), rebalance=(weekday(t) == 1.0) | (weekday(t) == 4.0))


@_add(lambda: (_lanes(170, 50, lambda w, b, n: {"lot": _column(w.many(1, 1, 5) * n)}, freq="1D", over=100), {}))
@portfolio(capital=20_000.0, long_only=False, max_gross=1.5, cash_buffer=0.0, borrow_pct=6.0, min_notional=300.0,
           costs=Costs(commission_per_order=1.0, slippage_ticks=1), cost_basis="pre_trade")
def long_short_lots(open: CENT, close: CENT, lot: Volume) -> Weights:
    r = as_float(close) / lag(as_float(close), 3)
    return Weights(where(isnan(r), 0.0, cs_rank(r) - 0.5), lot=lot)


@_add(lambda: (_lanes(175, 40, lambda w, b, n: {}, freq="1D"), {}))
@portfolio(capital=30_000.0, fills="close", costs=Costs(commission_pct=0.05), max_gross=2.0, borrow_pct=8.0,
           long_only=False)
def filled_at_the_close(open: Price, close: Price) -> Weights:
    r = close / lag(close, 2)
    return Weights(where(isnan(r), 0.0, cs_demean(cs_rank(r))) * 3.0)


def _split_portfolio():
    df = _lanes(180, 50, lambda w, b, n: {}, freq="1D")
    times = df.index.levels[0]
    rows = [("A", times[15], "split", 2.0, times[10]), ("B", times[30], "split", 0.5, times[28]),
            ("B", times[20], "dividend", 0.5, times[18]), ("C", times[35], "split", 4.0, times[33])]
    for name, when, kind, value, _ in rows:
        if kind == "split":
            here = (df.index.get_level_values(1) == name) & (df.index.get_level_values(0) >= when)
            df.loc[here, ["open", "high", "low", "close"]] /= value
    return df, {"actions": _actions(rows)}


@_add(_split_portfolio)
@portfolio(capital=50_000.0, costs=Costs(commission_pct=0.02))
def adjusted_momentum(t: Time, open: Price, close: Price) -> Weights:
    a = adjusted(close)
    return Weights(where(cs_top(a / lag(a, 4), 2), 0.5, 0.0), lot=1.0)


# --- futures ------------------------------------------------------------------------------------------------------
def _chain(seed, first, last, freq_hours, open_interest=False):
    def data():
        w = Whole(seed)
        table = wf.NQ.listing("2025-12", "2026-03", calendar=CHICAGO)
        rows = []
        for j, name in enumerate(table["contract"]):
            hourly = [t for t in pd.date_range(first, last, freq=f"{freq_hours}h", tz="UTC") if _open(t)]
            bars = _bars(w, len(hourly), 4, level=84_000 + 1_140 * j, step=60, gap=8, wick=30)
            traded = w.many(len(hourly), 400, 900)  # the next contract's grows past it two thirds of the way
            for i, t in enumerate(hourly):
                if i and w.one(1, 25) == 1:
                    continue
                rows.append((t, name, *(bars[c][i] for c in ("open", "high", "low", "close")),
                             float(traded[i] // 4 * 4 * i // len(hourly) * 3 // 2 if j else traded[i])))
        frame = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        interest = None
        if open_interest:  # published each day at 14:30 UTC: the next contract's passes the held one's on the fifth
            days = pd.date_range(first, last, freq="1D", tz="UTC").normalize() + pd.Timedelta("14h30min")
            interest = pd.DataFrame([(name, t, 1_000.0 * (5 + (i if j else 8 - i)) + w.one(0, 400))
                                     for i, t in enumerate(days) for j, name in enumerate(table["contract"])],
                                    columns=["contract", "known_at", "open_interest"])
        return wf.Chain(frame, table, open_interest=interest), {}
    return data


def _open(t) -> bool:
    """Whether the Chicago session is open at ``t`` (December: UTC-6): Sunday 17:00 to Friday 16:00, but 16:00
    to 17:00 each day."""
    local = t - pd.Timedelta("6h")
    day, h = local.weekday(), local.hour
    return h != 16 and day != 5 and not (day == 4 and h > 16) and not (day == 6 and h < 17)


@_add(_chain(3190, "2025-12-08 06:00", "2025-12-12 12:00", 1))
@strategy(futures=wf.Futures(wf.NQ, bar="1h", calendar=CHICAGO), size=contracts(2), capital=1_000_000,
          costs=Costs(commission_per_unit=2.5, slippage_ticks=1))
def futures_by_expiry(t: Time, open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER) -> Orders:
    average = ema(adjusted(close), 9)
    up = adjusted(close) > average
    return Orders(entry=where(up, 1.0, -1.0), when_in_position="reverse",
                  stop=as_traded(average) * where(up, 0.984375, 1.015625))


@_add(_chain(83_191, "2025-12-02 06:00", "2025-12-12 12:00", 2))
@strategy(futures=wf.Futures(wf.NQ, roll=wf.Roll.volume(), bar="1h", calendar=CHICAGO), size=percent_of_equity(80),
          capital=900_000, costs=Costs(commission_per_unit=2.5, slippage_ticks=1),
          roll_costs=Costs(commission_per_unit=1.0, slippage_ticks=2), roll_fill="spread",
          margin=Margin.per_contract(initial=60_000, maintenance=50_000))
def futures_by_volume(t: Time, open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER) -> Orders:
    return Orders(entry=1.0, stop=as_traded(ema(adjusted(close), 12)) * 0.984375, target=from_entry(0.012))


@_add(_chain(192, "2025-12-01 06:00", "2025-12-09 12:00", 2, open_interest=True))
@signal(futures=wf.Futures(wf.NQ, roll=wf.Roll.open_interest(), bar="1h", calendar=CHICAGO))
def futures_by_open_interest(t: Time, close: QUARTER):
    a = adjusted(close)
    return {"return": a / lag(a, 1) - 1.0, "mean": as_traded(rolling_mean(a, 8)), "close": as_float(close)}


# A stop or a target that the open's gap passes, filled only in part: 0.8.1 charges the rest no funding on that bar
# (LUC-178)
def _funding_columns(w, n, bars):
    return {"side": _sides(w, n, 3), "volume": _column(w.many(n, 100, 500)),
            "paid": _column([1 + w.one(0, 5) for _ in range(n)], 64)}


@_add(_prices(39_200, n=110, gap=36, step=10, more=_funding_columns))
@strategy(size=units(90), costs=Costs(slippage=0.03125), capital=50_000.0, capacity=Capacity(0.2, impact=0.02),
          funding_pct=0.01, funding_every="8h", bar="1h")
def funding_and_capped_stops(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                             side: Ratio, paid: Price) -> Orders:
    return Orders(entry=side, stop=from_entry(-0.02), target=from_entry(0.02), funding=paid)
