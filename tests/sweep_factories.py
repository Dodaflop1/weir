"""Factories and data for tests/test_sweep.py (design 0017, phase 2).

Top-level functions in a module of their own, so that worker processes
started with ``spawn`` (Windows, macOS) can import them. The structures come
from the existing random generators (test_orders' strategies, test_two_exits'
stop-and-reverse brokers, test_panel_strategies' panels); the parameters
substitute numbers into their windows, multipliers, costs and sizing.
"""

import functools
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

from test_orders import ohlc, program_strategy  # noqa: E402
from test_panel_strategies import ohlc_panel  # noqa: E402
from test_two_exits import panel_data, reversing_strategy, single_data  # noqa: E402
from weir import (Bool, Costs, Orders, Price, Ratio, Time, Weights, contracts, cs_rank, cs_top, cs_zscore,  # noqa: E402
                  ema, from_entry, isnan, lag, limit, notional, percent_of_equity, portfolio, risk, rolling_max,
                  rolling_min, signal, strategy, units, weekday, where)
from weir.orders import Strategy  # noqa: E402

NAN = float("nan")


# --- strategies ----------------------------------------------------------------------------
def orders_factory(seed=0, fast=5, slow=20, comm=0.05, width=0.01, pct=20.0, sleeves=None, capital=100_000.0):
    """test_orders.random_strategy's structures (policy, levels, sizing, limit
    entries, market-on-close, break-even: drawn from ``seed``), with the
    windows, the level width, the commission and the sizing as parameters."""
    rng = np.random.default_rng(seed)
    policy = ["ignore", "reverse"][rng.integers(2)]
    frozen = bool(rng.integers(2))
    kind = int(rng.integers(4))
    size = [units(3), contracts(2, point_value=5.0), notional(5_000), percent_of_equity(pct), risk(50.0)][rng.integers(5)]
    if size.mode == 3.0 and kind == 0:
        kind = 1
    use_exit = bool(rng.integers(2))
    extra = int(rng.integers(8)) if policy == "ignore" else 0
    use_limit, use_moc, use_be = bool(extra & 1), bool(extra & 2), bool(extra & 4)

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        f, s = ema(close, fast), ema(close, slow)
        entry = where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, where((f < s) & (lag(f, 1) >= lag(s, 1)), -1.0, 0.0))
        stop = target = None
        if kind == 1:
            stop, target = rolling_min(low, slow), rolling_max(high, slow) * (1.0 + width)
        elif kind == 2:
            stop, target = from_entry(-width), from_entry(1.5 * width)
        elif kind == 3:
            stop = from_entry(-width)
        more = {}
        if use_limit:
            more["entry_type"] = limit(close * (1.0 - entry * width * 0.3))
        if use_moc:
            more["exit_on_close"] = (open > lag(high, 1)) | (lag(close, 1) < lag(s, 1) * 0.995)
        if use_be:
            more["breakeven"] = from_entry(-width * 0.4)
        return Orders(entry=entry, exit=(abs(close - f) / close > width) if use_exit else None, stop=stop,
                      target=target, when_in_position=policy, frozen=frozen, **more)

    return Strategy(rules, f"orders{seed}", size=size, costs=Costs(commission_pct=comm, slippage=0.1),
                    capital=capital, sleeves=sleeves)


def program_factory(seed=0, sleeves=None):
    """test_orders.program_strategy: arbitrary random expressions, one structure per seed."""
    s = program_strategy(seed)
    return Strategy(s.fn, s.name, size=s.size, costs=s.costs, capital=s.capital, sleeves=sleeves)


def reversing_factory(seed=0, sleeves=None):
    """test_two_exits' stop-and-reverse brokers: with a market-on-close, a second exit slot (design 0016)."""
    return reversing_strategy(seed, sleeves=sleeves, capital=None if sleeves is None else 25_000.0 * sleeves,
                              clock=False)


def unused_factory(fast=5, unused=0):
    """``unused`` never reaches the program: equal programs."""
    return orders_factory(3, fast=fast)


def branch_factory(fast=5, k=2.0):
    """``k`` feeds a branch never taken (prices are positive): different programs that trade identically."""

    @strategy(size=units(1), capital=10_000.0)
    def branch(open: Price, high: Price, low: Price, close: Price) -> Orders:
        f = ema(close, fast)
        entry = where(close < 0.0, k, where(close > f, 1.0, -1.0))
        return Orders(entry=entry, when_in_position="reverse")

    return branch


def failing_factory(fast=5):
    """A window of 0 fails to compile; a negative one raises in the factory."""
    if fast < 0:
        raise ValueError("fast must not be negative")
    return orders_factory(1, fast=fast)


@functools.lru_cache(maxsize=None)
def column_data(T=400, seed=5):
    return ohlc(T=T, seed=seed)


def column_factory(shift=1, scale=1.0):
    """A setting with its own column (§3, per-setting inputs): ``sig`` computed in Python from the data."""
    df = column_data()
    c = df["close"].to_numpy()
    sig = np.sign(c - np.roll(c, shift)) * scale
    sig[:shift] = 0.0

    @strategy(size=units(1), capital=10_000.0, costs=Costs(commission_pct=0.02))
    def from_column(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=where(sig > 0.0, 1.0, where(sig < 0.0, -1.0, 0.0)), when_in_position="reverse")

    return from_column, {"sig": sig}


# --- portfolios and signals ------------------------------------------------------------------
def portfolio_factory(kind="top", k=1, scale=0.5, day=2, fee=0.1, long_only=True, fills="tradingview", lot=None,
                      min_notional=0.0, per_order=0.0):
    """A portfolio from test_portfolio's random structures, with its numbers as parameters."""

    @portfolio(name=f"pf_{kind}", costs=Costs(commission_pct=fee, commission_per_order=per_order),
               long_only=long_only, fills=fills,
               max_gross=1.5, capital=100_000.0, min_notional=min_notional)
    def pf(t: Time, open: Price, close: Price, x: Ratio, flag: Bool) -> Weights:
        if kind == "top":
            w = where(cs_top(close / lag(close, 3), k), 1.0, 0.0) / float(k)
        elif kind == "z":
            w = cs_zscore(x) * scale
        elif kind == "const":
            w = where(isnan(lag(close, 1)), NAN, scale)
        else:
            w = cs_rank(x, pct=True) - 0.5
        return Weights(w, rebalance=(weekday(t, "UTC") == day) | flag, lot=lot)

    return pf


def momentum_signal(n=3):
    @signal
    def mom(close: Price) -> Ratio:
        return cs_rank(close / lag(close, n), pct=True)

    return mom


def plain_signal(n=3):
    @signal
    def z(close: Price) -> Ratio:
        return close / ema(close, n) - 1.0

    return z


class NextReturnScore:
    """A picklable score for signal sweeps: the per-bar mean of ``signal x next bar's return``."""

    def __init__(self, close):
        self.fwd = close.shift(-1) / close - 1.0

    def __call__(self, values):
        return (values * self.fwd.reindex(values.index)).fillna(0.0)


# --- data --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def single(T=600, seed=0, nan_rate=0.01):
    return ohlc(T=T, seed=seed, nan_rate=nan_rate)


@functools.lru_cache(maxsize=None)
def two_exit_single(seed=0):
    df = single_data(seed)
    return df.drop(columns=["t"])


@functools.lru_cache(maxsize=None)
def a_panel(seed=3, n=5, T=200):
    return ohlc_panel(seed, n=n, T=T)


@functools.lru_cache(maxsize=None)
def two_exit_panel(seed=1):
    return panel_data(seed)


@functools.lru_cache(maxsize=None)
def portfolio_panel(seed=4):
    rng = np.random.default_rng(seed + 7)
    df = ohlc_panel(seed, n=6, T=200)
    df["x"] = np.round(rng.normal(0, 1, len(df)), 2)
    df["flag"] = (rng.random(len(df)) < 0.1).astype(float)
    return df


def wide(df):
    """A long panel as wide frames, one per column."""
    return {c: df[c].unstack(level=1) for c in df.columns}


def random_grid(_seed, n, **ranges):
    """n random settings: each parameter drawn from its list of values."""
    rng = random.Random(_seed)
    return [{k: rng.choice(v) for k, v in ranges.items()} for _ in range(n)]


def ruin_factory(n=0.1):
    """Always short ``n`` units on a small account: with a large ``n`` a rise ruins it (equity <= 0)."""

    @strategy(size=units(n), capital=1_000.0)
    def short_always(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=where(close > 0.0, -1.0, 0.0))

    return short_always


def order_factory(swap=False, only_a=False, k=1.0):
    """The same columns read in a different order (``swap``), or fewer of them (``only_a``): a layout is
    per input set, so none of these may share one."""
    if only_a:
        def rules(open: Price, high: Price, low: Price, close: Price, a: Ratio) -> Orders:
            return Orders(entry=where(a * k > 0.0, 1.0, -1.0), when_in_position="reverse")
    elif swap:
        def rules(open: Price, high: Price, low: Price, close: Price, b: Ratio, a: Ratio) -> Orders:
            return Orders(entry=where(a * k > b, 1.0, -1.0), when_in_position="reverse")
    else:
        def rules(open: Price, high: Price, low: Price, close: Price, a: Ratio, b: Ratio) -> Orders:
            return Orders(entry=where(a * k > b, 1.0, -1.0), when_in_position="reverse")
    return Strategy(rules, "ordered", size=units(1), costs=Costs(commission_pct=0.02), capital=10_000.0)


@functools.lru_cache(maxsize=None)
def order_data(T=600, seed=21):
    df = ohlc(T=T, seed=seed)
    rng = np.random.default_rng(seed)
    df["a"] = rng.normal(0, 1, T).cumsum()
    df["b"] = rng.normal(0, 1, T).cumsum() * 0.5
    return df


def recapitalised_factory(capital=10_000.0):
    """The same compiled program, its capital changed after compiling: a setting that differs only outside the
    program's text (the results read ``capital``), so the dedupe must not merge them."""
    s = orders_factory(2, fast=4)
    s.capital = float(capital)
    return s


# --- phase 3: hand cases for switching costs and the control -----------------------------------
QUARTER = Price(tick="0.25")
HAND_COSTS = {"commission_pct": 0.1, "commission_per_unit": 0.01, "commission_per_order": 1.0}


def hold_factory(side=1.0, n=1.0, pv=1.0, ticked=False, capital=10_000.0):
    """Enters ``side`` (+1, -1, or 0: never) at the first bar's signal and holds ``n`` units (contracts of
    point value ``pv`` when ``pv != 1``) for ever: its holdings at any close are known by hand. Costs: 0.1%
    commission, 0.01 per unit and 1.0 per order; an adverse move of 0.07 (slippage 0.05 plus half spread
    0.02), or 2 ticks of 0.25 on a tick grid."""
    size = units(n) if pv == 1.0 else contracts(n, point_value=pv)
    if ticked:
        costs = Costs(slippage_ticks=1, half_spread_ticks=1, **HAND_COSTS)

        def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER) -> Orders:
            return Orders(entry=where(close > 0.0, side, 0.0))
    else:
        costs = Costs(slippage=0.05, half_spread=0.02, **HAND_COSTS)

        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > 0.0, side, 0.0))
    return Strategy(rules, "hold", size=size, costs=costs, capital=capital)


def marks_factory(k=1.0, sleeves=None, on_close=False):
    """Enters on the data's ``sig`` column (+1, -1, 0), reversing: with alternating sides, a fill on the bar
    after every mark, so a setting's real entries are the marks. ``k`` (> 0) changes the program, not the
    trades. ``on_close``: every trade also closes at the close of its fill bar (a market-on-close exit), so
    the position after each fill is 0."""

    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        more = {"exit_on_close": lag(sig, 1) != 0.0} if on_close else {}
        return Orders(entry=where(sig * k > 0.0, 1.0, where(sig * k < 0.0, -1.0, 0.0)), when_in_position="reverse",
                      **more)

    return Strategy(rules, "marks", size=units(1), capital=10_000.0, sleeves=sleeves)


def marks_data(marks, T=60, missing=()):
    """``hand_data`` with a ``sig`` column holding ``marks`` ({bar: side}), and no prices on the bars in
    ``missing``."""
    df = hand_data(T).copy()
    sig = np.zeros(T)
    for b, side in marks.items():
        sig[b] = side
    df["sig"] = sig
    for b in missing:
        df.iloc[b, :4] = np.nan
    return df


def marks_panel(marks, T=60, listed=None):
    """A long panel of ``hand_data``-like bars, one instrument per key of ``marks`` ({name: {bar: side}}),
    each listing at ``listed[name]`` (bar 0 by default) and trading to the end."""
    listed = listed or {}
    frames = []
    base = hand_data(T)
    for j, (name, m) in enumerate(marks.items()):
        df = base.iloc[listed.get(name, 0):].copy()
        df[["open", "high", "low", "close"]] += 10.0 * j
        sig = np.zeros(T)
        for b, side in m.items():
            sig[b] = side
        df["sig"] = sig[listed.get(name, 0):]
        df["instrument"] = name
        frames.append(df)
    out = pd.concat(frames).set_index("instrument", append=True).sort_index()
    out.index.names = [None, None]
    return out


def null_factory(fast=5, slow=20):
    """§17.4's structure 3 on a true null: an EMA crossover that reverses on every signal, with no stops (always
    in the market), its signal computed on the column ``a`` (another price path) and traded on the data's own
    prices. The settings' entries are as correlated as a real grid's, and carry no information."""

    def rules(open: Price, high: Price, low: Price, close: Price, a: Price) -> Orders:
        f, s = ema(a, fast), ema(a, slow)
        entry = where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, where((f < s) & (lag(f, 1) >= lag(s, 1)), -1.0, 0.0))
        return Orders(entry=entry, when_in_position="reverse")

    return Strategy(rules, "null", size=units(1), capital=100_000.0)


def null_data(seed, T=1000):
    """Two independent random paths: the traded bars, and ``a``, the path the entries are computed on."""
    df = ohlc(T=T, seed=10_000 + seed)
    df["a"] = ohlc(T=T, seed=20_000 + seed)["close"].to_numpy()
    return df


@functools.lru_cache(maxsize=None)
def hand_data(T=60, step=0.5):
    """Daily bars whose open and close are 100 + step * t: every price is known (and on a 0.25 grid)."""
    t = np.arange(T, dtype=float)
    c = 100.0 + step * t
    idx = pd.date_range("2024-01-01", periods=T, freq="D", tz="UTC")
    return pd.DataFrame({"open": c, "high": c + 1.0, "low": c - 1.0, "close": c}, index=idx)
