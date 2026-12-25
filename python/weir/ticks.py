"""Conversions at the boundary between floating prices and integer ticks.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import math
import sys
import warnings
from fractions import Fraction

import numpy as np

from . import frames
from .units import MAX_TICK_PART, Price, tick_fits, tick_text

MAX_TICKS = 2**53
NEAREST_TIES_UP = 0  # p2t IR rounding mode


def warn_overflow(count: int, first_row: int | None, lots: bool = False) -> None:
    if count:
        what = ("exceeded ±2^53 ticks or lots, or had a lot that isn't a positive decimal with at most 15 "
                "places (that instrument got no order)") if lots else "exceeded ±2^53 ticks"
        warnings.warn(f"fixed-point overflow: {count} result(s) {what} "
                      f"(first at row {first_row})", RuntimeWarning, stacklevel=3)


def _scale_scalar(value: float, p: int, q: int) -> float:
    # p and q are at most 2^53 (W0210), so both are exact as floats.
    return (value * q) / p


def _scaled(values: np.ndarray, tick: Fraction) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return (values * tick.denominator) / tick.numerator


def tick_counts(values: np.ndarray, tick: Fraction, name: str, *, start: int = 0) -> np.ndarray:
    """Validate a column or one live price, allowing NaN and small float noise."""
    scaled = _scaled(values, tick)
    counts = np.rint(scaled)
    with np.errstate(invalid="ignore"):
        # Permit a few ulps of float noise, but never let the tolerance grow to half a tick.
        tolerance = np.clip(4 * np.spacing(np.abs(counts)), 1e-6, 0.125)
        on_grid = np.isfinite(scaled) & (np.abs(scaled - counts) <= tolerance)
    out_of_range = np.abs(counts) > MAX_TICKS
    # Near the tick-count limit, the extra rounding in x*q/p can lose a tick or
    # reject a price that is already the correctly rounded float of a grid point.
    large = np.flatnonzero(np.isfinite(values) & (np.abs(scaled) >= 2**48))
    for row in large:
        value = float(values[row])
        exact = Fraction(value) / tick
        nearest = round(exact)
        out_of_range[row] = abs(nearest) > MAX_TICKS
        if not out_of_range[row]:
            counts[row] = nearest
            on_grid[row] = (value == ticks_to_price(nearest, tick.numerator, tick.denominator)
                            or abs(exact - nearest) <= tolerance[row])
    bad = np.flatnonzero(~np.isnan(values) & (~on_grid | out_of_range))
    if bad.size:
        row = int(bad[0])
        reason = ("outside ±2^53 ticks" if np.isfinite(values[row]) and out_of_range[row]
                  else "off the tick grid")
        error = ValueError(f"input `{name}` at row {start + row}: {float(values[row])!r} is {reason} "
                           f"for tick {tick_text(tick)}")
        error.row = row  # for a caller that names the price in its own words (`futures.check_grid`)
        raise error
    return counts


def tick_count(value, tick: Fraction, name: str, *, row: int = 0) -> float:
    """One live price as a tick count: ``tick_counts`` on ``np.array([value])``, the same float bit for bit
    (-0.0 included), without the column machinery. Anything the plain float steps don't settle (NaN, a value
    off the grid or out of range, ``|value / tick|`` at or past 2^48, a value that isn't a number) goes through
    ``tick_counts`` itself, so its errors and its rounding near the limit are the column's."""
    if isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, np.timedelta64):
        x = float(value)
        scaled = (x * tick.denominator) / tick.numerator  # as ``_scaled``: both are exact as floats (W0210)
        if abs(scaled) < 2.0 ** 48:  # False for NaN and inf
            count = float(round(scaled))  # round half to even, like np.rint
            if count == 0.0:
                count = math.copysign(0.0, scaled)  # np.rint keeps the sign: rint(-0.0) and rint(-0.3) are -0.0
            # np.spacing is math.ulp for a finite count >= 0; clipped as in ``tick_counts``
            if abs(scaled - count) <= min(max(4 * math.ulp(abs(count)), 1e-6), 0.125):
                return count
    return float(tick_counts(np.array([value], dtype=np.float64), tick, name, start=row)[0])


def ticks_to_price(count, p: int, q: int) -> float:
    if math.isnan(count):
        return math.nan
    # Multiply as integers, then round once when converting the rational to float.
    try:
        return (int(count) * p) / q
    except OverflowError:
        return math.copysign(math.inf, count)


def count_to_price(count, p: int, q: int) -> float:
    """A tick count as a price, as ``ticks_to_price``; a fractional count (design 0020: a broker's average price
    after a split, which is not a level and stays exact) is ``(count * p) / q`` in floats."""
    if math.isfinite(count) and count != math.floor(count):
        return (count * p) / q
    return ticks_to_price(count, p, q)


def prices(counts, tick: Fraction) -> np.ndarray:
    """Tick counts back to prices: each the correctly rounded float of its grid point, which ``tick_counts``
    maps back to the same count (a live log records prices, design 0023)."""
    return np.array([ticks_to_price(float(c), tick.numerator, tick.denominator) for c in counts], dtype=np.float64)


def _nearest(scaled):
    floor = np.floor(scaled)
    with np.errstate(invalid="ignore"):
        return floor + (scaled - floor >= 0.5)


def price_to_ticks(value, p: int, q: int, mode: int, *source_tick: int):
    """Nearest tick, ties up. For a ticked source, round the rational directly."""
    if mode != NEAREST_TIES_UP:
        raise ValueError(f"unknown p2t rounding mode {mode}")
    if not math.isfinite(value):
        return value
    if source_tick:
        source_p, source_q = source_tick
        denominator = source_q * p
        whole, remainder = divmod(int(value) * source_p * q, denominator)
        return whole + (2 * remainder >= denominator)
    scaled = _scale_scalar(float(value), p, q)
    if not math.isfinite(scaled):
        return scaled
    whole = math.floor(scaled)
    return whole + (scaled - whole >= 0.5)


# A broker level within this relative distance of a grid point is on the grid
# (design 0002, D7): float arithmetic such as avg * (1 + r) can land a few ulps
# off the tick it means. The cap keeps the window far below half a tick.
LEVEL_SNAP = 2.0 ** -36
LEVEL_SNAP_MAX = 2.0 ** -4


def level_to_ticks(value, p: int, q: int, up: bool):
    """Place a float order level on the grid, against the trader (D7).

    A level reached by a rise (buy stop, sell limit) rounds up, one reached by
    a fall (buy limit, sell stop) rounds down, so the rounded order fills only
    where the unrounded one would have. A level within ``LEVEL_SNAP`` of a grid
    point, relative to that point's tick count (at most ``LEVEL_SNAP_MAX``
    ticks), snaps to it instead. The Rust broker mirrors this step for step."""
    if not math.isfinite(value):
        return value
    scaled = _scale_scalar(float(value), p, q)
    if not math.isfinite(scaled):
        return scaled
    whole = math.floor(scaled)
    nearest = whole + (scaled - whole >= 0.5)
    if abs(scaled - nearest) <= min(abs(nearest) * LEVEL_SNAP, LEVEL_SNAP_MAX):
        return nearest
    return whole + 1 if up else whole


def levels_to_ticks(values: np.ndarray, p: int, q: int, up: bool) -> np.ndarray:
    """``level_to_ticks`` of an array, step for step."""
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (values * q) / p
        whole = np.floor(scaled)
        nearest = whole + (scaled - whole >= 0.5)
        snapped = np.abs(scaled - nearest) <= np.minimum(np.abs(nearest) * LEVEL_SNAP, LEVEL_SNAP_MAX)
        return np.where(np.isfinite(scaled), np.where(snapped, nearest, whole + 1 if up else whole), scaled)


def _round_column(column, tick, name):
    values = frames.as_float64(column, name)
    counts = _nearest(_scaled(values, tick))
    bad = np.flatnonzero(~np.isnan(values) & (~np.isfinite(counts) | (np.abs(counts) > MAX_TICKS)))
    if bad.size:
        raise ValueError(f"input `{name}` at row {bad[0]} cannot be rounded to a finite price within ±2^53 ticks")
    return np.array([ticks_to_price(n, tick.numerator, tick.denominator) for n in counts])


def round_to_tick(data, ticks):
    """Return a copy with selected price columns rounded to the nearest tick, ties up.

    `ticks` maps column names to tick sizes. Accepts the same frame types and
    column dictionaries as a signal backtest.
    """
    for name, tick in ticks.items():
        tick = Price(tick=tick).tick
        if not tick_fits(tick):
            raise ValueError(f"tick {tick_text(tick)} for `{name}` is out of range: its numerator and "
                             f"denominator must be at most 2^53 ({MAX_TICK_PART})")
    kind = frames.frame_kind(data)
    if kind == frames.POLARS:
        pl = sys.modules["polars"]
        columns = []
        for name, tick in ticks.items():
            source = data.get_column(name)
            rounded = pl.Series(name, _round_column(source, Price(tick=tick).tick, name))
            columns.append(rounded.set(source.is_null(), None))
        return data.with_columns(columns)
    if kind == frames.ARROW:
        pa = sys.modules["pyarrow"]
        result = data
        for name, tick in ticks.items():
            index = data.schema.get_field_index(name)
            if index < 0:
                raise KeyError(name)
            source = data.column(index)
            rounded = pa.array(_round_column(source, Price(tick=tick).tick, name),
                               mask=source.is_null().to_numpy(zero_copy_only=False))
            field = data.schema.field(index).with_type(pa.float64())
            result = result.set_column(index, field, rounded)
        return result
    result = data.copy()
    for name, tick in ticks.items():
        result[name] = _round_column(data[name], Price(tick=tick).tick, name)
    return result
