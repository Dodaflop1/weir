"""Reference engine in pure Python.

This mirrors ``engine/src/kernels.rs`` operation for operation (same
summation order, same compensation, same recompute points), so it serves as a
readable specification of the semantics and as an oracle in tests. It is slow;
the Rust engine is what you use for real work.

The core idea, shared by both engines: every stateful operator is a single
``step(x) -> y`` kernel. A *backtest* runs each kernel over its whole input
column (column schedule); *live* runs every kernel once per tick (row schedule).
Each kernel sees the same inputs in the same order either way, so the two
modes produce bit-identical results by construction.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import bisect
import math
import operator
import struct
from collections import deque, namedtuple

import numpy as np

from . import clock
from . import snapshot as _snap
from .events import ADJUST
from .ticks import (LEVEL_SNAP, MAX_TICKS, NEAREST_TIES_UP, count_to_price, level_to_ticks, price_to_ticks, ticks_to_price,
                    warn_overflow)

NAN = float("nan")

# The one NaN every output is written as (LUC-137): the positive quiet NaN,
# ``kernels::OUTPUT_NAN`` in the Rust engine. ``float("nan")`` and ``np.nan``
# have these bits on every platform Weir supports (CPython 3.11+ takes C99's
# ``NAN``); spelling it by its bits keeps the definition from depending on it.
OUTPUT_NAN = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000))[0]


def _isnan(x: float) -> bool:
    return x != x


def _output(x: float) -> float:
    """A value as an output is written: every NaN as ``OUTPUT_NAN`` (``output`` in kernels.rs says why)."""
    return OUTPUT_NAN if x != x else x


def _outputs(a: np.ndarray) -> np.ndarray:
    """``_output`` over an array, in place."""
    a[np.isnan(a)] = OUTPUT_NAN
    return a


# --- stateless scalar ops (IEEE semantics, never raise) ---------------------
def _div(a, b):
    if b != 0.0:
        return a / b
    if _isnan(a) or _isnan(b) or a == 0.0:
        return NAN
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _log(x):
    if _isnan(x) or x < 0.0:
        return NAN
    if x == 0.0:
        return -math.inf
    return math.log(x)


def _exp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _sqrt(x):
    if _isnan(x) or x < 0.0:
        return NAN
    return math.sqrt(x)


def _pow(x, k):
    """C's ``pow``, which Rust's ``powf`` calls: Python's raises where the answer is infinite. That infinity is
    negative for a negative ``x`` (-0.0 too) and an odd whole ``k``, as ``-2.0 ** 3`` is."""
    try:
        return math.pow(x, k)
    except (ValueError, ZeroDivisionError):
        if not (x == 0.0 and k < 0):
            return NAN
    except OverflowError:
        pass
    return math.copysign(math.inf, x) if abs(math.fmod(k, 2.0)) == 1.0 else math.inf


def _sign(x):
    if _isnan(x):
        return NAN
    return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)


def _cmp(f):
    def g(a, b):
        if _isnan(a) or _isnan(b):
            return NAN
        return 1.0 if f(a, b) else 0.0
    return g


def _min2(a, b):
    if _isnan(a) or _isnan(b):
        return NAN
    return a if a <= b else b


def _max2(a, b):
    if _isnan(a) or _isnan(b):
        return NAN
    return a if a >= b else b


def _and(a, b):
    if _isnan(a) or _isnan(b):
        return NAN
    return 1.0 if (a != 0.0 and b != 0.0) else 0.0


def _or(a, b):
    if _isnan(a) or _isnan(b):
        return NAN
    return 1.0 if (a != 0.0 or b != 0.0) else 0.0


def _not(a):
    if _isnan(a):
        return NAN
    return 1.0 if a == 0.0 else 0.0


def _whole(r, x):
    """``r``, a whole number found from ``x``, with ``x``'s sign on a zero, as C's ``floor``, ``ceil`` and
    ``rint`` give it (Python's ``math.floor`` returns an int, which has no -0)."""
    return math.copysign(0.0, x) if r == 0.0 else r


def _floor(x):
    return x if not math.isfinite(x) else _whole(float(math.floor(x)), x)


def _ceil(x):
    return x if not math.isfinite(x) else _whole(float(math.ceil(x)), x)


def _rint(x):
    """Round half to even, as C's ``rint`` (Python's ``round`` of a float is exact)."""
    return x if not math.isfinite(x) else _whole(float(round(x)), x)


def round_fn(decimals):
    """numpy's ``around`` (pandas' ``Series.round``): ``rint(x * 10**d) / 10**d``, or ``rint(x / 10**-d) * 10**-d``
    for negative ``d``; ``10**|d|`` is exact for ``|d| <= 15`` (design 0040, §3.7)."""
    d = int(decimals)
    f = 10.0 ** abs(d)
    if d >= 0:
        return lambda x: _rint(x * f) / f
    return lambda x: _rint(x / f) * f


def _mod(a, b):
    """Python's (and numpy's) float remainder, with the divisor's sign; NaN for ``b == 0`` or an infinite ``a``
    (design 0040, §3.6)."""
    if _isnan(a) or _isnan(b) or b == 0.0 or math.isinf(a):
        return NAN
    r = math.fmod(a, b)
    if r == 0.0:
        return math.copysign(0.0, b)
    if (b < 0.0) != (r < 0.0):
        r += b
    return r


def _where(c, a, b):
    if _isnan(c):
        return NAN
    return a if c != 0.0 else b


UNARY = {
    "neg": lambda x: -x,
    "abs": abs,
    "sign": _sign,
    "log": _log,
    "exp": _exp,
    "sqrt": _sqrt,
    "not": _not,
    "isnan": lambda x: 1.0 if _isnan(x) else 0.0,
    "floor": _floor,
    "ceil": _ceil,
}

BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": _div,
    "min2": _min2,
    "max2": _max2,
    "gt": _cmp(lambda a, b: a > b),
    "ge": _cmp(lambda a, b: a >= b),
    "lt": _cmp(lambda a, b: a < b),
    "le": _cmp(lambda a, b: a <= b),
    "eq": _cmp(lambda a, b: a == b),
    "ne": _cmp(lambda a, b: a != b),
    "and": _and,
    "or": _or,
    "mod": _mod,
}

CHECKED = {"iadd", "isub", "imul", "icumsum", "irsum", "p2t"}

# The largest tick counter a snapshot may hold (`MAX_COUNTER` in kernels.rs).
_MAX_COUNTER = 1 << 62


class _Overflow:
    """Per-run overflow accounting, shared with every nested scan."""

    def __init__(self):
        self.row = 0
        self.count = 0
        self.first = None

    def record(self) -> float:
        """Count one result that can't be represented (NaN), at ``row``."""
        self.first = self.row if self.count == 0 else min(self.first, self.row)
        self.count += 1
        return NAN

    def checked(self, value):
        if abs(value) <= MAX_TICKS:
            return float(value)
        if _isnan(value):
            return NAN
        self.first = self.row if self.count == 0 else min(self.first, self.row)
        self.count += 1
        return NAN

    def header(self) -> tuple:
        """The snapshot header's (count, first row)."""
        return self.count, 0 if self.first is None else self.first

    def restore(self, count, first) -> None:
        self.count, self.first = count, (first if count or first else None)

    def at(self, row, fn, *args):
        self.row = row
        return fn(*args)

class IntSum:
    """Cumulative sum, or a full rolling window when a size is supplied."""

    def __init__(self, overflow, size=None):
        self.overflow = overflow
        self.size = size
        self.values = deque()
        self.total = 0
        self.nans = 0

    def step(self, value):
        missing = _isnan(value)
        item = None if missing else int(value)
        if self.size is None:
            if missing:
                return NAN
            self.total += item
        else:
            if len(self.values) == self.size:
                old = self.values.popleft()  # the value as it came, NaN payload and all (Rust keeps the f64)
                if _isnan(old):
                    self.nans -= 1
                else:
                    self.total -= int(old)
            self.values.append(value)
            if missing:
                self.nans += 1
            else:
                self.total += item
            if len(self.values) < self.size or self.nans:
                return NAN
        return self.overflow.checked(self.total)

    # Snapshots: Rust's `Fixed::CumSum` (an i128) or `IntRollSum` (the window, its NaN count, the total).
    def save(self, w) -> None:
        if self.size is None:
            w.i128(self.total)
            return
        w.u64(len(self.values))
        for x in self.values:
            w.f64(x)
        w.u64(self.nans)
        w.i128(self.total)

    def load(self, r) -> None:
        if self.size is None:
            self.total = r.i128()
            r.check(abs(self.total) <= 1 << 126, "a cumulative sum out of range")
            return
        n = r.len(8)
        r.check(n <= self.size, "a window holds more points than it can")
        self.values = deque(r.f64() for _ in range(n))
        self.nans = r.u64()
        self.total = r.i128()
        nans = sum(1 for x in self.values if _isnan(x))
        total = sum(int(x) for x in self.values if not _isnan(x))
        r.check(self.nans == nans and self.total == total, "a rolling sum that doesn't match its window")


# --- compensated summation (Neumaier) ---------------------------------------
class _Neumaier:
    __slots__ = ("s", "c")

    def __init__(self):
        self.s = 0.0
        self.c = 0.0

    def add(self, v):
        t = self.s + v
        if abs(self.s) >= abs(v):
            self.c += (self.s - t) + v
        else:
            self.c += (v - t) + self.s
        self.s = t

    def value(self):
        return self.s + self.c

    def save(self, w) -> None:
        """The sum and its compensation term, both."""
        w.f64(self.s)
        w.f64(self.c)

    def load(self, r) -> None:
        self.s = r.f64()
        self.c = r.f64()


# --- stateful kernels -------------------------------------------------------
class Lag:
    def __init__(self, k):
        self.k = k
        self.buf = [NAN] * k
        self.i = 0

    def step(self, x):
        y = self.buf[self.i]
        self.buf[self.i] = x
        self.i += 1
        if self.i == self.k:
            self.i = 0
        return y

    def save(self, w) -> None:
        w.f64s(self.buf)
        w.u64(self.i)

    def load(self, r) -> None:
        self.buf = r.f64s(self.k)
        self.i = r.u64()
        r.check(self.i < self.k, "a ring position outside its buffer")


def _check_ring(r, buf, head, count, nans) -> list:
    """A ring buffer read from a snapshot: ``head`` inside it, ``count`` values
    seen, written from slot 0 until it is full, ``nans`` NaN among them.
    Returns the window's values."""
    n = len(buf)
    r.check(head < n and count <= n and (count == n or head == count), "a ring position outside its buffer")
    window = buf[:count]
    r.check(nans == sum(1 for v in window if _isnan(v)), "a NaN count that doesn't match the window")
    return window


class _Run:
    """How many of the latest values are equal (NaN left out; ``-0.0`` equals ``0.0``). A window is flat when
    the run covers it: its mean is then the value itself and its spread exactly 0, where the running sums can
    be an ulp off (design 0019, §13). Not in a snapshot: ``load`` counts it again from the window's values."""
    __slots__ = ("last", "len")

    def __init__(self):
        self.last = NAN
        self.len = 0

    def push(self, x):
        self.len = self.len + 1 if x == self.last else 1
        self.last = x

    def covers(self, k) -> bool:
        """Whether the latest ``k`` values are one finite value."""
        return self.len >= k and math.isfinite(self.last)

    def count(self, newest_first) -> None:
        self.last, self.len = NAN, 0
        for v in newest_first:
            if _isnan(v):
                continue
            if self.len and v != self.last:
                return
            if not self.len:
                self.last = v
            self.len += 1


def _newest_first(buf, head, count):
    """The ``count`` values of a ring whose next slot to write is ``head``."""
    n = len(buf)
    return (buf[(head - 1 - i) % n] for i in range(count))


class RollSum:
    """Rolling sum of the last n values. NaN until n values seen or while a NaN
    is in the window. Compensated add/remove, with an exact recompute every n
    ticks so floating-point drift stays bounded (amortised O(1)). The mean of a
    flat window is its value (``_Run``)."""

    def __init__(self, n, mean=False):
        self.n = n
        self.mean = mean
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.nans = 0
        self.acc = _Neumaier()
        self.run = _Run()

    def step(self, x):
        n = self.n
        if self.count == n:
            old = self.buf[self.head]
            if _isnan(old):
                self.nans -= 1
            else:
                self.acc.add(-old)
        else:
            self.count += 1
        self.buf[self.head] = x
        if _isnan(x):
            self.nans += 1
        else:
            self.acc.add(x)
            self.run.push(x)
        self.head += 1
        if self.head == n:
            self.head = 0
            if self.count == n:  # periodic exact recompute
                acc = _Neumaier()
                for v in self.buf:
                    if not _isnan(v):
                        acc.add(v)
                self.acc = acc
        if self.count < n or self.nans > 0:
            return NAN
        if self.mean and self.run.covers(n):
            return self.run.last + 0.0  # -0.0 becomes 0.0, as in a sum
        s = self.acc.value()
        return s / n if self.mean else s

    def save(self, w) -> None:
        w.f64s(self.buf)
        w.u64(self.head)
        w.u64(self.count)
        w.u64(self.nans)
        self.acc.save(w)

    def load(self, r) -> None:
        self.buf = r.f64s(self.n)
        self.head, self.count, self.nans = r.u64(), r.u64(), r.u64()
        _check_ring(r, self.buf, self.head, self.count, self.nans)
        self.acc.load(r)
        self.run.count(_newest_first(self.buf, self.head, self.count))


class RollVar:
    """Rolling sample variance (ddof=1): Welford add/remove on values shifted by
    a pivot, with an exact two-pass recompute (and re-centring) every n ticks.
    Exactly 0 on a flat window (``_Run``)."""

    def __init__(self, n, std=False):
        self.n = n
        self.std = std
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.nans = 0
        self.k = 0  # number of non-NaN values in the window
        self.pivot = NAN
        self.mean = 0.0
        self.m2 = 0.0
        self.run = _Run()

    def _add(self, x):
        if self.k == 0:
            self.pivot = x
        x = x - self.pivot
        self.k += 1
        d = x - self.mean
        self.mean += d / self.k
        self.m2 += d * (x - self.mean)

    def _remove(self, x):
        self.k -= 1
        if self.k == 0:
            self.mean = 0.0
            self.m2 = 0.0
            return
        x = x - self.pivot
        d = x - self.mean
        self.mean -= d / self.k
        self.m2 -= d * (x - self.mean)

    def step(self, x):
        n = self.n
        if self.count == n:
            old = self.buf[self.head]
            if _isnan(old):
                self.nans -= 1
            else:
                self._remove(old)
        else:
            self.count += 1
        self.buf[self.head] = x
        if _isnan(x):
            self.nans += 1
        else:
            self._add(x)
            self.run.push(x)
        self.head += 1
        if self.head == n:
            self.head = 0
            if self.count == n:
                self._recompute()
        if self.count < n or self.nans > 0:
            return NAN
        if self.run.covers(n):
            return 0.0
        v = self.m2 / (n - 1)
        if v < 0.0:
            v = 0.0
        return math.sqrt(v) if self.std else v

    def _recompute(self):
        self.pivot = next((v for v in self.buf if not _isnan(v)), NAN)
        k = 0
        s = _Neumaier()
        for v in self.buf:
            if not _isnan(v):
                k += 1
                s.add(v - self.pivot)
        self.k = k
        if k == 0:
            self.mean = 0.0
            self.m2 = 0.0
            return
        mean = s.value() / k
        m2 = _Neumaier()
        for v in self.buf:
            if not _isnan(v):
                d = (v - self.pivot) - mean
                m2.add(d * d)
        self.mean = mean
        self.m2 = m2.value()

    def save(self, w) -> None:
        w.f64s(self.buf)
        for v in (self.head, self.count, self.nans, self.k):
            w.u64(v)
        for v in (self.pivot, self.mean, self.m2):
            w.f64(v)

    def load(self, r) -> None:
        self.buf = r.f64s(self.n)
        self.head, self.count, self.nans, self.k = r.u64(), r.u64(), r.u64(), r.u64()
        self.pivot, self.mean, self.m2 = r.f64(), r.f64(), r.f64()
        window = _check_ring(r, self.buf, self.head, self.count, self.nans)
        r.check(self.k == len(window) - self.nans, "a value count that doesn't match the window")
        self.run.count(_newest_first(self.buf, self.head, self.count))


class RollExt:
    """Rolling min or max via a monotonic deque: amortised O(1) per tick."""

    def __init__(self, n, is_max):
        self.n = n
        self.is_max = is_max
        self.dq = deque()  # (t, value)
        self.t = 0
        self.last_nan = -1

    def step(self, x):
        t = self.t
        self.t += 1
        n = self.n
        if _isnan(x):
            self.last_nan = t
        else:
            dq = self.dq
            if self.is_max:
                while dq and dq[-1][1] <= x:
                    dq.pop()
            else:
                while dq and dq[-1][1] >= x:
                    dq.pop()
            dq.append((t, x))
        while self.dq and self.dq[0][0] <= t - n:
            self.dq.popleft()
        if t + 1 < n or self.last_nan > t - n:
            return NAN
        return self.dq[0][1]

    def save(self, w) -> None:
        w.u64(len(self.dq))
        for i, x in self.dq:
            w.i64(i)
            w.f64(x)
        w.i64(self.t)
        w.i64(self.last_nan)

    def load(self, r) -> None:
        n = self.n
        k = r.len(16)
        r.check(k <= n, "a window holds more points than it can")
        dq = deque()
        for _ in range(k):
            p = (r.i64(), r.f64())
            r.check(not _isnan(p[1]), "a window point that can't be there")
            dq.append(p)
        self.dq = dq
        self.t, self.last_nan = r.i64(), r.i64()
        t = self.t
        r.check(0 <= t <= _MAX_COUNTER and -1 <= self.last_nan < t, "a rolling extreme's tick counter out of range")
        prev = None
        for i, x in dq:  # the points still in the window, oldest first, strictly monotonic
            ordered = prev is None or (prev[0] < i and (prev[1] > x if self.is_max else prev[1] < x))
            r.check(ordered and t - 1 - n < i < t, "a rolling extreme's deque out of order")
            prev = (i, x)


class Ema:
    def __init__(self, span):
        self.alpha = 2.0 / (float(span) + 1.0)
        self.m = NAN
        self.has = False

    def step(self, x):
        if _isnan(x):
            return NAN
        if not self.has:
            self.m = x
            self.has = True
        else:
            self.m = (1.0 - self.alpha) * self.m + self.alpha * x
        return self.m

    def save(self, w) -> None:
        w.f64(self.m)
        w.bool(self.has)

    def load(self, r) -> None:
        self.m = r.f64()
        self.has = r.bool()


class CumSum:
    def __init__(self):
        self.acc = _Neumaier()

    def step(self, x):
        if _isnan(x):
            return NAN
        self.acc.add(x)
        return self.acc.value()

    def save(self, w) -> None:
        self.acc.save(w)

    def load(self, r) -> None:
        self.acc.load(r)


class CumExt:
    def __init__(self, is_max):
        self.is_max = is_max
        self.v = NAN

    def step(self, x):
        if _isnan(x):
            return NAN
        if _isnan(self.v) or (x > self.v if self.is_max else x < self.v):
            self.v = x
        return self.v

    def save(self, w) -> None:
        w.f64(self.v)

    def load(self, r) -> None:
        self.v = r.f64()


class ExpStats:
    """Expanding mean or sample std (Welford)."""

    def __init__(self, std):
        self.std = std
        self.k = 0
        self.pivot = 0.0
        self.mean = 0.0
        self.m2 = 0.0

    def step(self, x):
        if _isnan(x):
            return NAN
        if self.k == 0:
            self.pivot = x
        y = x - self.pivot
        self.k += 1
        d = y - self.mean
        self.mean += d / self.k
        self.m2 += d * (y - self.mean)
        if not self.std:
            return self.pivot + self.mean
        if self.k < 2:
            return NAN
        v = self.m2 / (self.k - 1)
        if v < 0.0:
            v = 0.0
        return math.sqrt(v)

    def save(self, w) -> None:
        w.u64(self.k)
        for v in (self.pivot, self.mean, self.m2):
            w.f64(v)

    def load(self, r) -> None:
        self.k = r.u64()
        self.pivot, self.mean, self.m2 = r.f64(), r.f64(), r.f64()
        r.check(self.k <= _MAX_COUNTER, "an expanding count out of range")


class FFill:
    def __init__(self):
        self.v = NAN

    def step(self, x):
        if not _isnan(x):
            self.v = x
        return self.v

    def save(self, w) -> None:
        w.f64(self.v)

    def load(self, r) -> None:
        self.v = r.f64()


class BarsSince:
    """Ticks since the condition was last true (nonzero). NaN until it has been
    true once, and on a tick where it is NaN; a NaN tick still counts as a tick
    that passed, so it never resets the count."""

    def __init__(self):
        self.t = 0
        self.last = -1  # the tick it was last true on; -1 before the first time

    def step(self, c):
        t = self.t
        self.t += 1
        if _isnan(c):
            return NAN
        if c != 0.0:
            self.last = t
        if self.last < 0:
            return NAN
        return float(t - self.last)

    def save(self, w) -> None:
        w.i64(self.t)
        w.i64(self.last)

    def load(self, r) -> None:
        self.t, self.last = r.i64(), r.i64()
        r.check(0 <= self.t <= _MAX_COUNTER and -1 <= self.last < self.t, "a bar counter out of range")


class RollCount:
    """How many of the last n conditions were true (nonzero). Same window rules
    as ``RollSum``: NaN until n ticks are seen and while a NaN is in the window.
    Integer counts, so it is exact and never drifts."""

    def __init__(self, n):
        self.n = n
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.trues = 0
        self.nans = 0

    def step(self, c):
        n = self.n
        if self.count == n:
            old = self.buf[self.head]
            if _isnan(old):
                self.nans -= 1
            elif old != 0.0:
                self.trues -= 1
        else:
            self.count += 1
        self.buf[self.head] = c
        if _isnan(c):
            self.nans += 1
        elif c != 0.0:
            self.trues += 1
        self.head += 1
        if self.head == n:
            self.head = 0
        if self.count < n or self.nans > 0:
            return NAN
        return float(self.trues)

    def save(self, w) -> None:
        w.f64s(self.buf)
        for v in (self.head, self.count, self.trues, self.nans):
            w.u64(v)

    def load(self, r) -> None:
        self.buf = r.f64s(self.n)
        self.head, self.count, self.trues, self.nans = r.u64(), r.u64(), r.u64(), r.u64()
        window = _check_ring(r, self.buf, self.head, self.count, self.nans)
        trues = sum(1 for c in window if not _isnan(c) and c != 0.0)
        r.check(self.trues == trues, "a true count that doesn't match the window")


# --- time windows (#3) --------------------------------------------------------
# pandas' `rolling("5min")`: the window at tick t holds the ticks in (t - w, t]
# (closed on the right) and skips NaN values (min_periods=1). Each kernel keeps
# a deque of (t, x) pairs; a step evicts pairs with t' <= t - w, then pushes
# (t, x). These mirror the `Time*` kernels in engine/src/kernels.rs.
_LN2 = 0.6931471805599453  # std::f64::consts::LN_2
_INF = math.inf


def _save_pairs(dq, w) -> None:
    w.u64(len(dq))
    for t, x in dq:
        w.f64(t)
        w.f64(x)


def _load_time_pairs(r) -> deque:
    """A time window's points: non-NaN values at non-NaN timestamps."""
    dq = deque()
    for _ in range(r.len(16)):
        p = (r.f64(), r.f64())
        r.check(not _isnan(p[0]) and not _isnan(p[1]), "a window point that can't be there")
        dq.append(p)
    return dq


def half_pow(y):
    """``0.5 ** y`` for ``y >= 0`` with ``+ - * /`` only, so both engines agree
    bit for bit on every platform (libm's ``pow`` may differ by an ulp)."""
    if _isnan(y) or y <= 0.0:
        return 1.0
    if y >= 1000.0:
        return 0.0
    n = math.floor(y)
    z = -(y - n) * _LN2
    p = 1.0
    k = 20.0
    while k >= 1.0:
        p = 1.0 + z * p / k
        k -= 1.0
    return p * math.ldexp(1.0, -n)


class TimeSum:
    """Sum or mean over a time window. Finite values use Neumaier add/remove,
    infinities are counted; an exact recompute runs whenever as many steps have
    passed as the window holds values (amortised O(1)). The mean of a flat
    window is its value (``_Run``)."""

    def __init__(self, w, mean=False):
        self.w = w
        self.mean = mean
        self.dq = deque()
        self.acc = _Neumaier()
        self.pinf = 0
        self.ninf = 0
        self.since = 0
        self.run = _Run()

    def step(self, x, t):
        if _isnan(t):
            return NAN
        dq = self.dq
        edge = t - self.w
        while dq and dq[0][0] <= edge:
            v = dq.popleft()[1]
            if v == _INF:
                self.pinf -= 1
            elif v == -_INF:
                self.ninf -= 1
            else:
                self.acc.add(-v)
        if not _isnan(x):
            dq.append((t, x))
            if self.mean:
                self.run.push(x)
            if x == _INF:
                self.pinf += 1
            elif x == -_INF:
                self.ninf += 1
            else:
                self.acc.add(x)
        self.since += 1
        if self.since >= len(dq):
            self.since = 0
            acc = _Neumaier()
            for _, v in dq:
                if math.isfinite(v):
                    acc.add(v)
            self.acc = acc
        n = len(dq)
        if n == 0 or (self.pinf and self.ninf):
            return NAN
        if self.mean and self.run.covers(n):
            return self.run.last + 0.0
        s = _INF if self.pinf else (-_INF if self.ninf else self.acc.value())
        return s / n if self.mean else s

    def save(self, w) -> None:
        _save_pairs(self.dq, w)
        self.acc.save(w)
        for v in (self.pinf, self.ninf, self.since):
            w.u64(v)

    def load(self, r) -> None:
        self.dq = _load_time_pairs(r)
        self.acc.load(r)
        self.pinf, self.ninf, self.since = r.u64(), r.u64(), r.u64()
        r.check(self.pinf == sum(1 for _, v in self.dq if v == _INF)
                and self.ninf == sum(1 for _, v in self.dq if v == -_INF), "infinity counts that don't match the window")
        r.check(self.since < max(len(self.dq), 1), "a recompute counter out of range")
        self.run.count(v for _, v in reversed(self.dq))


class TimeVar:
    """Sample variance / std (ddof=1) over a time window (see ``RollVar``).
    NaN with fewer than two values or while an infinity is in the window,
    exactly 0 on a flat window (``_Run``)."""

    def __init__(self, w, std=False):
        self.w = w
        self.std = std
        self.dq = deque()
        self.inf = 0
        self.since = 0
        self.k = 0
        self.pivot = NAN
        self.mean = 0.0
        self.m2 = 0.0
        self.run = _Run()

    _add = RollVar._add
    _remove = RollVar._remove

    def _recompute(self):
        self.pivot = next((v for _, v in self.dq if math.isfinite(v)), NAN)
        k = 0
        s = _Neumaier()
        for _, v in self.dq:
            if math.isfinite(v):
                k += 1
                s.add(v - self.pivot)
        self.k = k
        if k == 0:
            self.mean = 0.0
            self.m2 = 0.0
            return
        mean = s.value() / k
        m2 = _Neumaier()
        for _, v in self.dq:
            if math.isfinite(v):
                d = (v - self.pivot) - mean
                m2.add(d * d)
        self.mean = mean
        self.m2 = m2.value()

    def step(self, x, t):
        if _isnan(t):
            return NAN
        dq = self.dq
        edge = t - self.w
        while dq and dq[0][0] <= edge:
            v = dq.popleft()[1]
            if math.isfinite(v):
                self._remove(v)
            else:
                self.inf -= 1
        if not _isnan(x):
            dq.append((t, x))
            self.run.push(x)
            if math.isfinite(x):
                self._add(x)
            else:
                self.inf += 1
        self.since += 1
        if self.since >= len(dq):
            self.since = 0
            self._recompute()
        if self.inf or self.k < 2:
            return NAN
        if self.run.covers(self.k):
            return 0.0
        v = self.m2 / (self.k - 1)
        if v < 0.0:
            v = 0.0
        return math.sqrt(v) if self.std else v

    def save(self, w) -> None:
        _save_pairs(self.dq, w)
        for v in (self.inf, self.since, self.k):
            w.u64(v)
        for v in (self.pivot, self.mean, self.m2):
            w.f64(v)

    def load(self, r) -> None:
        self.dq = _load_time_pairs(r)
        self.inf, self.since, self.k = r.u64(), r.u64(), r.u64()
        self.pivot, self.mean, self.m2 = r.f64(), r.f64(), r.f64()
        finite = sum(1 for _, v in self.dq if math.isfinite(v))
        r.check(self.k == finite and self.inf == len(self.dq) - finite, "value counts that don't match the window")
        r.check(self.since < max(len(self.dq), 1), "a recompute counter out of range")
        self.run.count(v for _, v in reversed(self.dq))


class TimeExt:
    """Min or max over a time window: a monotonic deque of (t, x)."""

    def __init__(self, w, is_max):
        self.w = w
        self.is_max = is_max
        self.dq = deque()

    def step(self, x, t):
        if _isnan(t):
            return NAN
        dq = self.dq
        edge = t - self.w
        while dq and dq[0][0] <= edge:
            dq.popleft()
        if not _isnan(x):
            if self.is_max:
                while dq and dq[-1][1] <= x:
                    dq.pop()
            else:
                while dq and dq[-1][1] >= x:
                    dq.pop()
            dq.append((t, x))
        return dq[0][1] if dq else NAN

    def save(self, w) -> None:
        _save_pairs(self.dq, w)

    def load(self, r) -> None:
        self.dq = _load_time_pairs(r)


class TimeEma:
    """pandas' ``ewm(halflife=h, times=t).mean()`` (adjust=True, ignore_na=False),
    step for step: past weight decays by ``0.5 ** (dt / h)`` every tick, and a
    NaN value leaves the average unchanged and outputs it."""

    def __init__(self, h):
        self.h = h
        self.m = NAN
        self.old = 1.0
        self.last = NAN
        self.started = False

    def step(self, x, t):
        if _isnan(t):
            return NAN
        if not self.started:
            self.started = True
            self.m = x
        elif not _isnan(self.m):
            self.old *= half_pow((t - self.last) / self.h)
            if not _isnan(x):
                if self.m != x:
                    self.m = self.old * self.m + x
                    self.m /= self.old + 1.0
                self.old += 1.0
        elif not _isnan(x):
            self.m = x
        self.last = t
        return self.m

    def save(self, w) -> None:
        for v in (self.m, self.old, self.last):
            w.f64(v)
        w.bool(self.started)

    def load(self, r) -> None:
        self.m, self.old, self.last = r.f64(), r.f64(), r.f64()
        self.started = r.bool()


TIME_OPS = {"trsum", "trmean", "trvar", "trstd", "trmin", "trmax", "tema", "trord", "trco"}


# --- design 0019: rolling order statistics, co-moments and filters ----------------
# The Rust kernels (engine/src/rolling.rs, phase 2 of design 0019) mirror these
# operation for operation.
def _tkey(v):
    """IEEE total order without NaN (Rust's ``f64::total_cmp``): -0.0 sorts before +0.0."""
    return (v, math.copysign(1.0, v))


def _sorted_insert(s: list, x) -> None:
    """Insert ``x`` (not NaN) into ``s``, the window's values in total order (D2)."""
    bisect.insort(s, x, key=_tkey)  # equal keys are equal bits, so where among them doesn't matter


def _sorted_remove(s: list, x) -> None:
    """Remove one value with ``x``'s bits from ``s``: the first one in total order, so -0.0 and +0.0 stay apart."""
    del s[bisect.bisect_left(s, _tkey(x), key=_tkey)]


def _sorted_window(values) -> list:
    return sorted((v for v in values if not _isnan(v)), key=_tkey)


NEAREST_RANK_TOL = 2.0 ** -49  # 8 * 2^-52: the snap of `nearest_rank` (design 0019, D3)
INTERP_LINEAR, INTERP_LOWER, INTERP_HIGHER, INTERP_NEAREST, INTERP_MIDPOINT, INTERP_NEAREST_RANK = range(6)


def quantile_of(s: list, q, interp):
    """The ``q`` quantile of the sorted values ``s`` (at least one): pandas'
    ``roll_quantile`` expressions, then the nearest rank with its snap (D3)."""
    k = len(s)
    if k == 1:
        return s[0]
    if interp == INTERP_NEAREST_RANK:
        p = q * k
        r = math.floor(p + 0.5)
        rank = r if abs(p - r) <= NEAREST_RANK_TOL * max(p, 1.0) else math.ceil(p)
        return s[max(rank, 1) - 1]
    f = q * (k - 1)
    i = int(f)
    if i == f:
        return s[i]
    if interp == INTERP_LINEAR:
        lo, hi = s[i], s[i + 1]
        return lo + (hi - lo) * (f - i)
    if interp == INTERP_LOWER:
        return s[i]
    if interp == INTERP_HIGHER:
        return s[i + 1]
    if interp == INTERP_NEAREST:  # round half to even on the index, as pandas
        frac = f - i
        if frac == 0.5:
            return s[i] if i % 2 == 0 else s[i + 1]
        return s[i] if frac < 0.5 else s[i + 1]
    return (s[i] + s[i + 1]) / 2.0  # midpoint


def rank_of(s: list, x, method, ascending, pct):
    """pandas' ``rolling().rank()`` of ``x`` among the sorted values ``s`` (``x``
    among them): numeric comparison, so -0.0 and +0.0 tie."""
    k = len(s)
    below = bisect.bisect_left(s, x)
    upto = bisect.bisect_right(s, x)
    if ascending:
        lo, hi = below + 1, upto
    else:
        lo, hi = k - upto + 1, k - below
    r = (lo + hi) / 2.0 if method == 0 else float(lo) if method == 1 else float(hi)
    return r / k if pct else r


class _Order:
    """What an order statistic reads from the sorted window (params: kind, n or w, q, interp, method, ascending, pct)."""

    def _setup(self, params):
        kind, _, q, interp, method, ascending, pct = params
        self.kind, self.q, self.interp, self.method = int(kind), q, int(interp), int(method)
        self.ascending, self.pct = ascending != 0.0, pct != 0.0
        self.sorted = []

    def value(self, x):
        s = self.sorted
        k = len(s)
        if self.kind == 2:
            return NAN if _isnan(x) else rank_of(s, x, self.method, self.ascending, self.pct)
        if k == 0:
            return NAN
        if self.kind == 1:
            return quantile_of(s, self.q, self.interp)
        m = k // 2  # the median: pandas' `roll_median_c`
        if k % 2:
            return s[m]
        return (s[m] + s[m - 1]) / 2.0


class RollOrder(_Order):
    """Median, quantile or rank of the last n values (design 0019, §3.1): a ring
    of the window and its non-NaN values sorted (binary search and insert). NaN
    until n values are seen and while a NaN is in the window."""

    def __init__(self, params):
        self._setup(params)
        self.n = n = int(params[1])
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.nans = 0

    def step(self, x):
        n = self.n
        if self.count == n:
            old = self.buf[self.head]
            if _isnan(old):
                self.nans -= 1
            else:
                _sorted_remove(self.sorted, old)
        else:
            self.count += 1
        self.buf[self.head] = x
        if _isnan(x):
            self.nans += 1
        else:
            _sorted_insert(self.sorted, x)
        self.head += 1
        if self.head == n:
            self.head = 0
        if self.count < n or self.nans > 0:
            return NAN
        return self.value(x)

    # Snapshots: the ring, its head, the values seen and the NaNs. The sorted
    # window is rebuilt from the ring, so an inconsistent one can't be loaded.
    def save(self, w) -> None:
        w.f64s(self.buf)
        for v in (self.head, self.count, self.nans):
            w.u64(v)

    def load(self, r) -> None:
        self.buf = r.f64s(self.n)
        self.head, self.count, self.nans = r.u64(), r.u64(), r.u64()
        self.sorted = _sorted_window(_check_ring(r, self.buf, self.head, self.count, self.nans))


class TimeOrder(_Order):
    """Median, quantile or rank over a time window ``(t - w, t]``, NaN values
    skipped: a deque of (t, x) and the sorted values. NaN when the window is
    empty; a rank is NaN when the current value is."""

    def __init__(self, params):
        self._setup(params)
        self.w = params[1]
        self.dq = deque()

    def step(self, x, t):
        if _isnan(t):
            return NAN
        dq = self.dq
        edge = t - self.w
        while dq and dq[0][0] <= edge:
            _sorted_remove(self.sorted, dq.popleft()[1])
        if not _isnan(x):
            dq.append((t, x))
            _sorted_insert(self.sorted, x)
        return self.value(x)

    def save(self, w) -> None:
        _save_pairs(self.dq, w)

    def load(self, r) -> None:
        self.dq = _load_time_pairs(r)
        self.sorted = _sorted_window(x for _, x in self.dq)


_TINY = 2.2250738585072014e-308  # the smallest normal float (f64::MIN_POSITIVE)


def _geometric(a, b) -> float:
    """``sqrt(a * b)`` for positive ``a`` and ``b``, by their own roots where the product is too small for a float."""
    p = a * b
    return math.sqrt(p) if p >= _TINY else math.sqrt(a) * math.sqrt(b)


class _CoMoments:
    """Bivariate Welford add / remove on values shifted by a pivot per input,
    and the exact two-pass recompute that re-centres both (design 0019, D5)."""

    # A window that becomes constant by sliding keeps a rounding residue in Cxx (or Cyy) until the next
    # recompute, so `Cxx <= 0` alone wouldn't make its slope NaN. As pandas' `roll_var` does with
    # `num_consecutive_same_value`, the run of equal x (and of equal y) among the latest pairs added says
    # when the window is constant: a run of at least k pairs makes Cxx (Cyy) exactly 0, and Cxy with it.
    __slots__ = ("k", "px", "py", "mx", "my", "cxx", "cyy", "cxy", "lx", "ly", "rx", "ry")

    def __init__(self):
        self.k = 0
        self.px = self.py = NAN
        self.mx = self.my = self.cxx = self.cyy = self.cxy = 0.0
        self.lx = self.ly = NAN  # the latest pair added
        self.rx = self.ry = 0    # how many pairs in a row, ending with it, have its x (its y)

    def _runs(self, x, y):
        self.rx = min(self.rx + 1, _MAX_COUNTER) if x == self.lx else 1
        self.ry = min(self.ry + 1, _MAX_COUNTER) if y == self.ly else 1
        self.lx, self.ly = x, y

    def add(self, x, y):
        self._runs(x, y)
        if self.k == 0:
            self.px, self.py = x, y
        dx, dy = x - self.px, y - self.py
        self.k += 1
        ex, ey = dx - self.mx, dy - self.my
        self.mx += ex / self.k
        self.my += ey / self.k
        self.cxx += ex * (dx - self.mx)
        self.cyy += ey * (dy - self.my)
        self.cxy += ex * (dy - self.my)

    def remove(self, x, y):
        self.k -= 1
        if self.k == 0:
            self.mx = self.my = self.cxx = self.cyy = self.cxy = 0.0
            return
        dx, dy = x - self.px, y - self.py
        ex, ey = dx - self.mx, dy - self.my
        self.mx -= ex / self.k
        self.my -= ey / self.k
        self.cxx -= ex * (dx - self.mx)
        self.cyy -= ey * (dy - self.my)
        self.cxy -= ex * (dy - self.my)

    def recompute(self, pairs: list):
        """``pairs``: the window's finite complete pairs, oldest first. The pivots move to the oldest."""
        if pairs:
            self.px, self.py = pairs[0]
        else:
            self.px = self.py = NAN
        px, py = self.px, self.py
        k = len(pairs)
        self.k = k
        if k == 0:
            self.mx = self.my = self.cxx = self.cyy = self.cxy = 0.0
            return
        sx, sy = _Neumaier(), _Neumaier()
        for x, y in pairs:
            sx.add(x - px)
            sy.add(y - py)
        mx, my = sx.value() / k, sy.value() / k
        cxx, cyy, cxy = _Neumaier(), _Neumaier(), _Neumaier()
        for x, y in pairs:
            ex, ey = (x - px) - mx, (y - py) - my
            cxx.add(ex * ex)
            cyy.add(ey * ey)
            cxy.add(ex * ey)
        self.mx, self.my = mx, my
        self.cxx, self.cyy, self.cxy = cxx.value(), cyy.value(), cxy.value()

    def value(self, kind, has_x, x, y):
        """Output ``kind`` (0 cov, 1 corr, 2 slope, 3 intercept, 4 fitted, 5 residual, 6 r2) at the current
        ``(x, y)``, in the order of design 0019, §3.2. NaN with fewer than two pairs."""
        k = self.k
        if k < 2:
            return NAN
        cxx, cyy, cxy = self.cxx, self.cyy, self.cxy
        if self.rx >= k:  # x constant in the window: exactly 0 (see the class comment)
            cxx = cxy = 0.0
        if self.ry >= k:
            cyy = cxy = 0.0
        if kind == 0:
            return cxy / (k - 1)
        if kind == 1 or kind == 6:
            if cxx <= 0.0 or cyy <= 0.0:
                return NAN
            if kind == 1:
                c = cxy / _geometric(cxx, cyy)
                return -1.0 if c < -1.0 else 1.0 if c > 1.0 else c
            p = cxx * cyy
            if p >= _TINY:
                r2 = cxy * cxy / p
            else:  # the product is too small for a float, though r2 isn't
                c = cxy / _geometric(cxx, cyy)
                r2 = c * c
            return 1.0 if r2 > 1.0 else r2
        if cxx <= 0.0:
            return NAN
        slope = cxy / cxx
        if kind == 2:
            return slope
        ybar = self.ly + 0.0 if self.ry >= k else self.my + self.py  # y constant: exactly its value
        if kind == 3 and has_x:
            return ybar - slope * (self.mx + self.px)
        fitted = ybar + slope * ((x - self.px) - self.mx)
        return y - fitted if kind == 5 else fitted

    def save(self, w) -> None:
        for v in (self.px, self.py, self.mx, self.my, self.cxx, self.cyy, self.cxy, self.lx, self.ly):
            w.f64(v)
        w.u64(self.rx)
        w.u64(self.ry)

    def load(self, r) -> None:
        (self.px, self.py, self.mx, self.my, self.cxx, self.cyy, self.cxy, self.lx,
         self.ly) = (r.f64() for _ in range(9))
        self.rx, self.ry = r.u64(), r.u64()

    def check_runs(self, r, pairs: list) -> None:
        """Loaded runs that agree with the window's finite complete ``pairs``, oldest first: the latest is
        (lx, ly), and each run is the number of trailing pairs with its value, or more once it covers them all."""
        r.check(self.rx <= _MAX_COUNTER and self.ry <= _MAX_COUNTER, "a run of equal values out of range")
        if not pairs:
            return
        r.check(pairs[-1] == (self.lx, self.ly), "the latest pair differs from the window's")
        for run, values, last in ((self.rx, [a for a, _ in pairs], self.lx), (self.ry, [b for _, b in pairs], self.ly)):
            trailing = 0
            for v in reversed(values):
                if v != last:
                    break
                trailing += 1
            r.check(min(run, len(values)) == trailing, "a run of equal values that doesn't match the window")


def _pair_kind(x, y) -> int:
    """0: a finite complete pair (in the moments); 1: an incomplete one (a NaN); 2: one with an infinity."""
    if _isnan(x) or _isnan(y):
        return 1
    return 0 if math.isfinite(x) and math.isfinite(y) else 2


class RollCo:
    """Covariance, correlation or one output of the regression of y on x over
    the last n ticks (design 0019, §3.2). Without ``x=`` (``has_x`` 0) x is the
    row counter. A tick where either is NaN is an incomplete pair: NaN until n
    ticks are seen and while an incomplete pair or an infinity is in the window.
    Exact recompute (and re-centring) every n ticks, as ``RollVar``."""

    def __init__(self, params):
        kind, n, has_x = params
        self.kind, self.n, self.has_x = int(kind), int(n), has_x != 0.0
        self.bx = [0.0] * self.n
        self.by = [0.0] * self.n
        self.head = 0
        self.count = 0
        self.nans = 0  # incomplete pairs in the window
        self.infs = 0  # complete pairs with an infinity
        self.row = 0   # ticks seen: x without `x=`
        self.m = _CoMoments()

    def step(self, y, x):
        if not self.has_x:
            x = float(self.row)
            self.row += 1
        n, m = self.n, self.m
        if self.count == n:
            ox, oy = self.bx[self.head], self.by[self.head]
            kind = _pair_kind(ox, oy)
            if kind == 1:
                self.nans -= 1
            elif kind == 2:
                self.infs -= 1
            else:
                m.remove(ox, oy)
        else:
            self.count += 1
        self.bx[self.head], self.by[self.head] = x, y
        kind = _pair_kind(x, y)
        if kind == 1:
            self.nans += 1
        elif kind == 2:
            self.infs += 1
        else:
            m.add(x, y)
        self.head += 1
        if self.head == n:
            self.head = 0
            if self.count == n:  # periodic exact recompute, oldest first (head 0 is the oldest)
                m.recompute([(a, b) for a, b in zip(self.bx, self.by) if _pair_kind(a, b) == 0])
        if self.count < n or self.nans > 0 or self.infs > 0:
            return NAN
        return m.value(self.kind, self.has_x, x, y)

    def save(self, w) -> None:
        for a, b in zip(self.bx, self.by):
            w.f64(a)
            w.f64(b)
        for v in (self.head, self.count, self.nans, self.infs, self.m.k, self.row):
            w.u64(v)
        self.m.save(w)

    def load(self, r) -> None:
        n = self.n
        pairs = [(r.f64(), r.f64()) for _ in range(n)]
        self.bx, self.by = [a for a, _ in pairs], [b for _, b in pairs]
        self.head, self.count, self.nans, self.infs, k, self.row = (r.u64() for _ in range(6))
        self.m.load(r)
        self.m.k = k
        r.check(self.head < n and self.count <= n and (self.count == n or self.head == self.count),
                "a ring position outside its buffer")
        r.check(self.row <= _MAX_COUNTER, "a row counter out of range")
        window = [_pair_kind(a, b) for a, b in pairs[:self.count]]
        r.check(self.nans == window.count(1) and self.infs == window.count(2) and k == window.count(0),
                "pair counts that don't match the window")
        order = [(self.head + j) % n for j in range(n)] if self.count == n else range(self.count)
        self.m.check_runs(r, [(self.bx[i], self.by[i]) for i in order if _pair_kind(self.bx[i], self.by[i]) == 0])
        if not self.has_x:  # the counter's last values, oldest first
            r.check(self.row >= self.count, "a row counter that doesn't match the window")
            seen = [self.row - self.count + j for j in range(self.count)]
            order = [(self.head + j) % n for j in range(self.count)] if self.count == n else range(self.count)
            r.check(all(self.bx[i] == float(v) for i, v in zip(order, seen)), "a row counter that doesn't match "
                    "the window")


class TimeCo:
    """``RollCo`` over a time window ``(t - w, t]``: incomplete pairs are
    skipped, NaN with fewer than two pairs or while an infinity is in the
    window. Without ``x=``, x is the time (us). Exact recompute whenever as many
    steps have passed as the window holds pairs (as ``TimeVar``)."""

    def __init__(self, params):
        kind, w, has_x = params
        self.kind, self.w, self.has_x = int(kind), w, has_x != 0.0
        self.dq = deque()  # (t, x, y): complete pairs
        self.infs = 0
        self.since = 0
        self.m = _CoMoments()

    def step(self, y, x, t):
        if _isnan(t):
            return NAN
        if not self.has_x:
            x = t
        dq, m = self.dq, self.m
        edge = t - self.w
        while dq and dq[0][0] <= edge:
            _, ox, oy = dq.popleft()
            if _pair_kind(ox, oy) == 0:
                m.remove(ox, oy)
            else:
                self.infs -= 1
        kind = _pair_kind(x, y)
        if kind != 1:
            dq.append((t, x, y))
            if kind == 0:
                m.add(x, y)
            else:
                self.infs += 1
        self.since += 1
        if self.since >= len(dq):
            self.since = 0
            m.recompute([(a, b) for _, a, b in dq if _pair_kind(a, b) == 0])
        if self.infs > 0 or m.k < 2:
            return NAN
        return m.value(self.kind, self.has_x, x, y)

    def save(self, w) -> None:
        w.u64(len(self.dq))
        for t, x, y in self.dq:
            w.f64(t)
            w.f64(x)
            w.f64(y)
        for v in (self.infs, self.since, self.m.k):
            w.u64(v)
        self.m.save(w)

    def load(self, r) -> None:
        dq = deque()
        for _ in range(r.len(24)):
            p = (r.f64(), r.f64(), r.f64())
            r.check(not _isnan(p[0]) and _pair_kind(p[1], p[2]) != 1 and (self.has_x or p[1] == p[0]),
                    "a window point that can't be there")
            dq.append(p)
        self.dq = dq
        self.infs, self.since, k = r.u64(), r.u64(), r.u64()
        self.m.load(r)
        self.m.k = k
        finite = sum(1 for _, a, b in dq if _pair_kind(a, b) == 0)
        r.check(k == finite and self.infs == len(dq) - finite, "pair counts that don't match the window")
        self.m.check_runs(r, [(a, b) for _, a, b in dq if _pair_kind(a, b) == 0])
        r.check(self.since < max(len(dq), 1), "a recompute counter out of range")


class _Ring:
    """A ring of the last n values with the NaN count: NaN until n are seen and while a NaN is inside."""

    def _setup(self, n):
        self.n = n
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.nans = 0

    def push(self, x) -> bool:
        """Add ``x``; True when the window is full and NaN-free. ``head`` is then the oldest value."""
        n = self.n
        if self.count == n:
            if _isnan(self.buf[self.head]):
                self.nans -= 1
        else:
            self.count += 1
        self.buf[self.head] = x
        if _isnan(x):
            self.nans += 1
        self.head += 1
        if self.head == n:
            self.head = 0
        return self.count == n and self.nans == 0

    def save(self, w) -> None:
        w.f64s(self.buf)
        for v in (self.head, self.count, self.nans):
            w.u64(v)

    def load(self, r) -> None:
        self.buf = r.f64s(self.n)
        self.head, self.count, self.nans = r.u64(), r.u64(), r.u64()
        _check_ring(r, self.buf, self.head, self.count, self.nans)


class RollMeanDev(_Ring):
    """Mean absolute deviation around the window's mean (Pine's ``ta.dev``;
    design 0019, §3.3): two compensated passes over the ring, oldest first. O(n).
    Exactly 0 on a flat window (design 0019, §13)."""

    def __init__(self, n):
        self._setup(int(n))

    def step(self, x):
        if not self.push(x):
            return NAN
        n, buf, head = self.n, self.buf, self.head
        if math.isfinite(x) and all(v == x for v in buf):
            return 0.0
        s = _Neumaier()
        for i in range(n):
            s.add(buf[(head + i) % n])
        m = s.value() / n
        d = _Neumaier()
        for i in range(n):
            d.add(abs(buf[(head + i) % n] - m))
        return d.value() / n


class RollWeighted(_Ring):
    """``Σ wᵢ · x[t - n + 1 + i]``, the weights oldest first (design 0019, §3.4):
    one pass newest first, multiply then add, from 0.0. O(n)."""

    def __init__(self, params):
        self._setup(int(params[0]))
        self.w = list(params[1:])

    def step(self, x):
        if not self.push(x):
            return NAN
        n, buf, w = self.n, self.buf, self.w
        acc = 0.0
        j = self.head  # one past the newest
        for i in range(n - 1, -1, -1):
            j = j - 1 if j > 0 else n - 1
            acc += w[i] * buf[j]
        return acc


# --- design 0040: everyday operators --------------------------------------------
class CumProd:
    """The running product (pandas' ``cumprod``): a NaN gives NaN and leaves the product alone."""

    def __init__(self):
        self.p = NAN
        self.has = False

    def step(self, x):
        if _isnan(x):
            return NAN
        self.p = self.p * x if self.has else x
        self.has = True
        return self.p

    def save(self, w) -> None:
        w.f64(self.p)
        w.bool(self.has)

    def load(self, r) -> None:
        self.p = r.f64()
        self.has = r.bool()


class RollMoment(_Ring):
    """Sample skewness (kind 0) or excess kurtosis (kind 1), pandas' bias-corrected formulas from central moments
    (design 0040, §3.9): compensated passes over the ring, oldest first, as ``RollMeanDev``: the mean, the largest
    deviation (which scales them all), the mean's rounding (subtracted from every deviation), then the moments,
    clamped to the statistic's exact bounds. O(n). NaN on a window of identical values."""

    def __init__(self, params):
        self._setup(int(params[0]))
        self.kurt = params[1] == 1.0

    def step(self, x):
        if not self.push(x):
            return NAN
        n, buf, head = self.n, self.buf, self.head
        first = buf[head]
        if all(buf[i] == first for i in range(n)):
            return NAN
        s = _Neumaier()
        for i in range(n):
            s.add(buf[(head + i) % n])
        m = s.value() / n
        top = 0.0  # the largest |x - m|: deviations are scaled by it, so d⁴ can't overflow nor d² underflow
        for i in range(n):
            a = abs(buf[(head + i) % n] - m)
            if a > top:
                top = a
        if top == 0.0:
            return NAN
        r = _Neumaier()  # the mean's own rounding: Σ(x - m) isn't 0, and on a near-flat window it is the spread
        for i in range(n):
            r.add((buf[(head + i) % n] - m) / top)
        e = r.value() / n
        s2, s3, s4 = _Neumaier(), _Neumaier(), _Neumaier()
        for i in range(n):
            d = (buf[(head + i) % n] - m) / top - e
            d2 = d * d
            s2.add(d2)
            s3.add(d2 * d)
            s4.add(d2 * d2)
        k = float(n)  # s2 > 0: one |d| is about 1, the largest scaled deviation
        m2 = s2.value() / k
        if self.kurt:
            m4 = s4.value() / k
            g = ((k * k - 1.0) * m4 / (m2 * m2) - 3.0 * (k - 1.0) * (k - 1.0)) / ((k - 2.0) * (k - 3.0))
            lo, hi = -2.0 * (k - 1.0) / (k - 3.0), k
        else:
            g = math.sqrt(k * (k - 1.0)) / (k - 2.0) * (s3.value() / k) / (m2 * math.sqrt(m2))
            hi = math.sqrt(k)
            lo = -hi
        # the bounds, both reached (a two-point window), can be passed by rounding: clamp to them
        if g > hi:
            return hi
        if g < lo:
            return lo
        return g


class RollArgExt(RollExt):
    """Ticks since the window's maximum (or minimum): ``RollExt``'s deque holds it at its front, at its most recent
    tick (design 0040, §3.4). The same state and window rule."""

    def step(self, x):
        v = super().step(x)
        return NAN if _isnan(v) else float(self.t - 1 - self.dq[0][0])


class ValueWhen:
    """``x`` on the tick ``cond`` was true for the ``k``-th most recent time (0: the latest), from a ring of the
    last ``k + 1`` captures (design 0040, §3.5). A NaN ``cond`` gives NaN and captures nothing."""

    def __init__(self, k):
        self.size = int(k) + 1
        self.buf = [NAN] * self.size
        self.head = 0
        self.count = 0

    def step(self, c, x):
        if _isnan(c):
            return NAN
        size = self.size
        if c != 0.0:
            self.buf[self.head] = x
            self.head = self.head + 1 if self.head + 1 < size else 0
            if self.count < size:
                self.count += 1
        return self.buf[self.head] if self.count == size else NAN

    def save(self, w) -> None:
        w.f64s(self.buf)
        w.u64(self.head)
        w.u64(self.count)

    def load(self, r) -> None:
        self.buf = r.f64s(self.size)
        self.head, self.count = r.u64(), r.u64()
        size = self.size
        r.check(self.head < size and (self.count == size or self.head == self.count),
                "a valuewhen ring's counters out of range")


# --- higher timeframes (design 0018) --------------------------------------------
# A `tf` node's params: kind, mode (0 completed, 1 so far), period and origin
# in us (0 with a table), the base bar length in us, and a calendar table id
# (`calendars.get_table`; -1: buckets by `fmod`). Its args: (x, t).
TF_FIRST, TF_LAST, TF_MAX, TF_MIN, TF_SUM, TF_COUNT, TF_CLOSED, TF_FRESH, TF_START, TF_END, TF_DATE = range(11)
DAY_US = 86_400_000_000.0


def tf_bucket(t, period, origin):
    """The fixed-period bucket ``[start, end)`` containing ``t``: ``fmod`` is exact
    in IEEE 754, so are the subtraction and the addition (whole µs below 2^53);
    a division could round across a boundary (design 0018, §3.2)."""
    r = math.fmod(t - origin, period)
    if r < 0.0:
        r += period  # times before the origin
    start = t - r
    return start, start + period


def tf_date(start):
    """Days since 1970-01-01 (UTC) of the instant ``start``, exactly."""
    r = math.fmod(start, DAY_US)
    if r < 0.0:
        r += DAY_US
    return (start - r) / DAY_US


class Tf:
    """One accessor of a higher timeframe, stepped once per base row (§3.3).

    Each row ``t``: (1) find its bucket; on the stream's first row, the bucket
    counts only if ``t`` is its start (D5: a day seen from 13:00 has the wrong
    high); if that partial bucket ends without a row in it (the stream began in a
    break and nothing came after it), the buckets after it count: a row before
    their start has been seen; (2) finish an open bucket whose end ``t`` has reached (its last bar
    never came), before this row counts; (3) open the row's bucket if none is
    open; (4) accumulate the value, skipping NaN; (5) the clock rule: finish
    the bucket if ``t + bar >= end``; (6) output.

    Finishing a counted bucket makes its value the completed one (NaN if it
    holds no value; ``count`` is 0), with its bounds and date, and marks the
    row ``closed``. A completed accessor outputs the last completed value (NaN
    before the first); a ``so_far`` accessor the accumulator of the row's own
    bucket, including the row (NaN in the partial first bucket). Fixed-size
    state, O(1) per row.

    ``fresh`` (D8) is true where the last completed bucket is the latest one
    that has ended by the row's end ``t + bar``: no bucket of the calendar ends
    in ``(done_end, t + bar]``. Buckets are sorted and don't overlap, so that
    is ``t + bar < next_end``, the end of the bucket after the completed one
    (the calendar's, whether or not this stream had a row in it): found when a
    bucket completes, ``done_end + period`` on ``fmod`` buckets, or a second
    forward cursor on a table. It reads only this stream's rows and the
    calendar, and is a function of ``done_end``, so a snapshot needs nothing
    more."""

    def __init__(self, params):
        kind, mode, period, origin, bar = params[:5]
        self.kind = int(kind)
        self.so_far = mode != 0.0
        self.period, self.origin, self.bar = period, origin, bar
        tid = params[5] if len(params) > 5 else -1.0
        if tid >= 0.0:
            from .calendars import get_table
            self.table = get_table(int(tid))
        else:
            self.table = None
        self.cursor = None     # the table cursor: the first part that ends after the last row looked up,
        self.cursor_t = NAN    # `cursor_t` (NaN before the first): a snapshot holds `cursor_t`
        self.date = NAN        # the open bucket's trading date (a table's)
        self.started = False
        self.counting = True   # False while in the partial first bucket
        self.open = False
        self.start = NAN
        self.end = NAN
        self._reset()
        self.done = NAN        # the last completed bucket: value, bounds and date
        self.done_start = NAN
        self.done_end = NAN
        self.done_date = NAN
        self.closed = False
        self.fresh = self.kind == TF_FRESH and not self.so_far
        self.next_cur = None   # `fresh`: the table cursor at `done_end` (its first part ending after it)
        self.next_end = NAN    # `fresh`: the end of the calendar's bucket after the completed one
        self.row_end = NAN     # `fresh`: this row's end, t + bar

    def _reset(self):
        self.n = 0
        self.first = NAN
        self.last = NAN
        self.hi = NAN
        self.lo = NAN
        self.acc = _Neumaier()

    def _add(self, x):
        if self.n == 0:
            self.first = x
            self.hi = x
            self.lo = x
        else:
            if x > self.hi:
                self.hi = x
            if x < self.lo:
                self.lo = x
        self.last = x
        self.acc.add(x)
        self.n += 1

    def _value(self):
        k = self.kind
        if k == TF_FIRST:
            return self.first
        if k == TF_LAST:
            return self.last
        if k == TF_MAX:
            return self.hi
        if k == TF_MIN:
            return self.lo
        if k == TF_SUM:
            return self.acc.value() if self.n else NAN
        if k == TF_COUNT:
            return float(self.n)
        return NAN

    def _reaches(self, t, end):
        """D4: the bucket closes on the first row whose bar ends at or after its end."""
        return t + self.bar >= end

    def _finish(self):
        if self.counting:
            self.done = self._value()
            self.done_start = self.start
            self.done_end = self.end
            self.done_date = tf_date(self.start) if self.table is None else self.date
            self.closed = True
            if self.fresh:
                self._find_next()
        self.counting = True
        self.open = False

    def _find_next(self):
        """``next_end``: the end of the calendar's bucket after the completed one (infinite past the table)."""
        if self.table is None:
            self.next_end = self.done_end + self.period
            return
        tab = self.table
        cur = tab.locate(self.done_end) if self.next_cur is None else tab.advance(self.next_cur, self.done_end)
        if cur is None:
            self.next_end = math.inf
        else:
            self.next_cur = cur
            self.next_end = tab.bucket(cur)[1]

    def step(self, x, t):
        if _isnan(t):
            return NAN
        self.closed = False
        self.row_end = t + self.bar
        before = self.cursor_t
        if self.table is None:
            start, end = tf_bucket(t, self.period, self.origin)
            inside = True
        else:
            start, end, date, inside = self._lookup(t)
        if not self.started:                      # 1. the first row: a partial first bucket doesn't count
            self.started = True
            self.counting = t <= start           # the stream saw the bucket start (out of hours before it opened)
        elif not self.counting and not self.open and before < start:
            self.counting = True                 # the partial bucket ended without a row: this is one after it
        if self.open and t >= self.end:           # 2. a bucket whose last bar never came
            self._finish()
        if not self.open and inside:              # 3. open the row's bucket
            self.open = True
            self.start, self.end = start, end
            if self.table is not None:
                self.date = date
            self._reset()
        if not self.open:                         # a row in no bucket (a break, a weekend, out of hours)
            return self._output(NAN)
        if inside and not _isnan(x):              # 4. accumulate (a row between a bucket's sessions doesn't)
            self._add(x)
        developing = self._value() if self.counting and inside else NAN
        if self._reaches(t, self.end):            # 5. the clock rule
            self._finish()
        return self._output(developing)

    def _lookup(self, t):
        """The table bucket containing ``t``: the cursor moves forward past the
        buckets that end at or before ``t`` (a binary search on the first row)."""
        tab = self.table
        cur = tab.locate(t) if self.cursor is None else tab.advance(self.cursor, t)
        self.cursor_t = t
        if cur is None:
            from .calendars import range_error
            raise range_error("t", None, t, tab)
        self.cursor = cur
        start, end, date, part = tab.bucket(cur)
        return start, end, date, part <= t

    def save(self, w) -> None:
        """The kernel's state (Rust's ``Tf::save``): the cursor as the last row
        looked up (the cursor is a function of it), the flags, the open bucket
        and its accumulators, and the last completed bucket."""
        w.f64(self.cursor_t)
        for b in (self.started, self.counting, self.open, self.closed):
            w.bool(b)
        for v in (self.start, self.end, self.date):
            w.f64(v)
        w.u64(self.n)
        for v in (self.first, self.last, self.hi, self.lo):
            w.f64(v)
        self.acc.save(w)
        for v in (self.done, self.done_start, self.done_end, self.done_date):
            w.f64(v)

    def load(self, r) -> None:
        t = r.f64()
        if self.table is None:
            r.check(_isnan(t), "a cursor on a timeframe without a table")
            self.cursor = None
        elif _isnan(t):
            self.cursor = None
        else:
            r.check(self.table.contains(t), "a timeframe's cursor outside its calendar table")
            self.cursor = self.table.locate(t)
        self.cursor_t = t
        self.started, self.counting, self.open, self.closed = r.bool(), r.bool(), r.bool(), r.bool()
        self.start, self.end, self.date = r.f64(), r.f64(), r.f64()
        n = r.u64()
        r.check(n <= 1 << 62, "a count beyond any history")
        self.n = n
        self.first, self.last, self.hi, self.lo = r.f64(), r.f64(), r.f64(), r.f64()
        self.acc.load(r)
        self.done, self.done_start, self.done_end, self.done_date = r.f64(), r.f64(), r.f64(), r.f64()
        self.next_cur, self.next_end = None, NAN
        if self.fresh and not _isnan(self.done_end):
            if self.table is not None:
                lo, hi = self.table.bounds()
                r.check(lo < self.done_end <= hi, "a completed bucket outside its calendar table")
            self._find_next()                     # a function of `done_end`: nothing more in the snapshot

    def _output(self, developing):
        if self.so_far:                           # 6. output
            return developing
        k = self.kind
        if k == TF_CLOSED:
            return 1.0 if self.closed else 0.0
        if k == TF_FRESH:
            return 1.0 if self.row_end < self.next_end else 0.0
        if k == TF_START:
            return self.done_start
        if k == TF_END:
            return self.done_end
        if k == TF_DATE:
            return self.done_date
        return self.done


# --- event inputs (design 0023) ---------------------------------------------------------------------------
class PeriodState:
    """``first`` / ``latest`` / ``period_ago`` on a point-in-time table (design 0023, §3.5): a ring of the last
    ``n + 1`` periods seen, oldest first, each ``[period, first print, latest revision]``. An event for a period
    in the ring revises its latest value; a new newest period is appended (the oldest dropped when the ring is
    full); a first print for a period between two in the ring is inserted in order; one older than a full ring
    is ignored. The output is the period ``n`` before the newest: its first print (``which`` 0) or its latest
    revision (1); NaN while the ring has fewer periods."""

    def __init__(self, params):
        self.n, self.which = int(params[0]), int(params[1])
        self.cap = self.n + 1
        self.ring: list = []

    def step(self, x, p):
        ring = self.ring
        j = 0
        while j < len(ring) and ring[j][0] < p:
            j += 1
        if j < len(ring) and ring[j][0] == p:
            ring[j][2] = x
        elif j > 0 or len(ring) < self.cap:
            ring.insert(j, [p, x, x])
            if len(ring) > self.cap:
                del ring[0]
        i = len(ring) - 1 - self.n
        return ring[i][1 + self.which] if i >= 0 else NAN

    def save(self, w) -> None:
        """The ring: its length, then each period with its first and latest print."""
        w.u64(len(self.ring))
        for entry in self.ring:
            for v in entry:
                w.f64(v)

    def load(self, r) -> None:
        n = r.len(24)
        r.check(n <= self.cap, "a period ring longer than its capacity")
        self.ring = [[r.f64(), r.f64(), r.f64()] for _ in range(n)]
        r.check(all(a[0] < b[0] for a, b in zip(self.ring, self.ring[1:])), "a period ring out of order")


def event_program_columns(nodes, columns, E, overflow=None) -> list:
    """Column schedule of an event program over ``E`` events: ``columns`` are its inputs (each field, ``e``,
    ``period``), lists of floats. Returns every node's column (a list of E floats each)."""
    cols = [None] * len(nodes)
    for i, node in enumerate(nodes):
        PyProgram._column(i, node, cols, columns, E, overflow, None)
    return cols


def _new_sum(col, lo, hi) -> float:
    """``new_sum``: ``col[lo:hi]`` added in event order with Neumaier's compensation, NaN values skipped; NaN if
    nothing was added (D5)."""
    acc, any_ = _Neumaier(), False
    for j in range(lo, hi):
        v = col[j]
        if v == v:
            acc.add(v)
            any_ = True
    return acc.value() if any_ else NAN


class AdjustState:
    """The adjust kernel of one lane (design 0020, §4.2 and §6.1): the actions visible but not yet effective, and
    the factors so far. An action (its fields: ``effective``, ``split`` q, ``cash`` D, ``roll``) is taken when it
    becomes visible (design 0023's rule) and is due on the first row starting at or after its ``effective`` time:
    on that row q and roll multiply into their products and into the row's step (q / roll), and the cash amounts
    are summed into the row's D, which is per share trading on the row: an amount is first divided by the q of each
    split due on the row that takes effect after it, in other shares than its own day's (one taking effect with it is
    in the same shares). The due actions are folded in order of ``effective``, then in the order taken
    (``e``, sequence), with ``*``, ``/`` and ``+`` only. Every factor starts at 1 on the lane's first row (its
    start ``first``): an action effective at or before it is absorbed, whenever it becomes visible, so ``M`` is
    anchored at the first row (§4.3) and the data's first row is already in the shares of every action before it.
    The column and row schedules both step this class, so their bits agree.

    With ``gaps`` (phase 5, IR 28) an action has a fifth field, ``gap``: a difference roll's new - old in price (0 when
    none), added into ``g``, the offset of the back-adjusted prices. Without it ``g`` stays 0 and a snapshot doesn't
    hold it.

    ``prev`` and ``exposed`` are the live checks' memory (``actions.watch``, W0217 and W0218): the last raw close
    seen and whether a position or an order was held into the next row. Only a live stream's checks write them; a
    snapshot keeps them, so the checks continue after a restore as the backtest's do."""

    __slots__ = ("first", "q", "r", "d", "s", "g", "gaps", "pending", "prev", "exposed", "capacity")

    def __init__(self, capacity=None, gaps=False):
        self.g, self.gaps = 0.0, gaps
        self.first, self.q, self.r, self.d, self.s, self.pending = NAN, 1.0, 1.0, 0.0, 1.0, []
        self.prev, self.exposed = NAN, 0.0
        # design 0020, §6.1: the pending actions it may hold after a row (`reserve_actions`; not state, as in Rust)
        self.capacity = DEFAULT_ACTION_CAPACITY if capacity is None else int(capacity)

    def after(self, t, more=()) -> int:
        """The actions pending after a row starting at ``t`` that also takes ``more`` (their ``effective`` times):
        those not yet effective. Nothing changes."""
        return sum(1 for a in self.pending if not a[0] <= t) + sum(1 for e in more if not e <= t)

    def take(self, fields) -> None:
        self.pending.append([float(v) for v in fields[:5 if self.gaps else 4]])

    def settle(self, t) -> None:
        """The row starting at ``t``: apply what is due."""
        if _isnan(self.first):
            self.first = t
        due = [a for a in self.pending if a[0] <= t]
        if due:
            self.pending = [a for a in self.pending if not a[0] <= t]
            due.sort(key=lambda a: a[0])  # stable: the order taken breaks ties
            later = at = 1.0  # the splits taking effect after the action, and those at its own time and after
            for i in range(len(due) - 1, -1, -1):
                a = due[i]
                if i + 1 == len(due) or a[0] < due[i + 1][0]:
                    later = at
                at *= a[1]
                if a[2] != 0.0:
                    a[2] = a[2] / later
        self.d, self.s = 0.0, 1.0
        for a in due:
            if a[0] <= self.first:  # effective before the data starts: its first row already trades after it
                continue
            self.q *= a[1]
            self.d += a[2]
            self.r *= a[3]
            self.s = self.s * a[1] / a[3]
            if self.gaps:
                self.g += a[4]

    def read(self, channel) -> float:
        return (self.q, self.r, self.d, self.s, self.g)[int(channel)]

    def rolled(self) -> tuple:
        """The rolls so far, their product and the sum of their gaps: what W0217 compares (``actions.roll_steps``)."""
        return self.r, self.g

    def save(self, w) -> None:
        w.u8(TAG_ADJUST)
        w.u8(ADJUST_STATE_VERSION)
        w.f64(self.first)
        w.f64(self.q)
        w.f64(self.r)
        w.f64(self.d)
        w.f64(self.s)
        w.u64(len(self.pending))
        for a in self.pending:
            for v in a:
                w.f64(v)
        if self.gaps:
            w.f64(self.g)
        w.f64(self.prev)
        w.f64(self.exposed)

    def load(self, r) -> None:
        r.check(r.u8() == TAG_ADJUST, "the adjust kernel's state differs from the program's")
        version = r.u8()
        if version != ADJUST_STATE_VERSION:
            raise _snap.WrongProgramError(0, 0, note=(
                f"the snapshot's adjust kernel state is format {version}, from an earlier build of design 0020's "
                f"phase 1; this build reads format {ADJUST_STATE_VERSION}: take a new snapshot (phase 1 isn't "
                "released, so its snapshots don't carry over between builds)"))
        self.first = r.f64()
        self.q, self.r, self.d, self.s = r.f64(), r.f64(), r.f64(), r.f64()
        width = 5 if self.gaps else 4
        self.pending = [[r.f64() for _ in range(width)] for _ in range(r.len(8 * width))]
        if self.gaps:
            self.g = r.f64()
        r.check(all(not _isnan(a[0]) for a in self.pending), "a pending action without an effective time")
        self.prev, self.exposed = r.f64(), r.f64()


DEFAULT_ACTION_CAPACITY = 8  # design 0020, §6.1: pending actions per lane before `reserve_actions`


def _action_capacity(n) -> None:
    """Design 0020, §6.1: an adjust kernel holds at least one pending action (Rust's ``TickError::ActionCapacity``)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"`reserve_actions` takes a whole number of actions, at least 1, not {n!r}")


class ActionsFull(ValueError):
    """Design 0020, §6.1: a row would leave more actions announced but not yet effective than the adjust kernel
    holds (``Rust's TickError::ActionsFull``). ``row`` is a backtest's row on the lane (None live)."""

    def __init__(self, event, lane, row, capacity):
        self.event, self.lane, self.row, self.capacity = event, lane, row, capacity
        where = "".join([f" in lane {lane}" if lane is not None else "", f" on row {row}" if row is not None else ""])
        super().__init__(f"the adjust kernel (design 0020) would hold more than {capacity} actions announced but not "
                         f"yet effective{where}: the update is refused and nothing changed; reserve more with "
                         "`reserve_actions(n)` at start-up")


class EventReads:
    """The column schedule's reads of one event input on one lane (design 0023, §3.3): ``e`` the events'
    effective times (sorted), ``node_cols`` the event program's node columns over those events, ``t`` and ``h``
    the lane's row starts and ends. Row ``r`` sees the events ``[0, vis[r])``: ``e <= h[r]`` (plain) or
    ``e <= t[r]`` (``at_open``). ``fields`` are the events' inputs (each field, then ``e``, then ``period``),
    which the adjust kernel reads (design 0020)."""

    def __init__(self, e, node_cols, t, h, fields=None, capacity=None, event=0, gaps=False):
        self.e, self.node_cols, self.fields = e, node_cols, fields
        self.bound = (np.asarray(h, dtype=np.float64), np.asarray(t, dtype=np.float64))
        self.vis = [np.searchsorted(e, b, side="right") for b in self.bound]
        self._adjust = None
        self.capacity, self.event, self.gaps = capacity, event, gaps

    def _adjust_columns(self) -> tuple:
        """The adjust kernel's channels on every row (``AdjustState``, stepped as the row schedule does). A row
        that leaves more pending actions than the capacity raises ``ActionsFull`` (its ``row`` the lane's row), as
        live refuses that update."""
        if self._adjust is None:
            st, f = AdjustState(self.capacity, self.gaps), self.fields
            out = ([], [], [], [], [])
            prev = 0
            for r, (v, t) in enumerate(zip(self.vis[0].tolist(), self.bound[1].tolist())):
                for i in range(prev, v):
                    st.take([c[i] for c in f[:5]])
                prev = v
                st.settle(t)
                if len(st.pending) > st.capacity:
                    raise ActionsFull(self.event, None, r, st.capacity)
                for c in range(5):
                    out[c].append(st.read(c))
            self._adjust = out
        return self._adjust

    def column(self, params) -> list:
        _k, kind, node, n, mode = params
        kind, node, mode = int(kind), int(node), int(mode)
        if kind == ADJUST:  # the adjust kernel (design 0020): channel n
            return list(self._adjust_columns()[int(n)])
        vis = self.vis[mode].tolist()
        prev = [0] + vis[:-1]
        e = self.e
        if kind == 0:    # held: the value after the last visible event
            col = self.node_cols[node]
            return [col[v - 1] if v else NAN for v in vis]
        if kind == 1:    # age: end(t) - e of the last visible event
            h = self.bound[mode].tolist()
            return [h[r] - float(e[v - 1]) if v else NAN for r, v in enumerate(vis)]
        if kind == 2:    # count: all visible events, or those with e in (h - n, h]
            if n == 0.0:
                return [float(v) for v in vis]
            lo = np.searchsorted(e, self.bound[mode] - n, side="right").tolist()
            return [float(v - a) for v, a in zip(vis, lo)]
        if kind == 3:    # arrived
            return [1.0 if v > p else 0.0 for v, p in zip(vis, prev)]
        if kind == 4:    # new_count
            return [float(v - p) for v, p in zip(vis, prev)]
        col = self.node_cols[node]  # new_sum
        return [_new_sum(col, p, v) for v, p in zip(vis, prev)]


class _Arrivals:
    """What one lane needs to say what arrived since its own last row (design 0023, D7): the cursor's count at
    that row, and each ``new_sum`` node's compensated sum over the events taken since, in event order."""

    __slots__ = ("prev", "sums", "seen")

    def __init__(self, n):
        self.prev = 0
        self.sums = [_Neumaier() for _ in range(n)]
        self.seen = [False] * n

    def add(self, vals, nodes) -> None:
        for j, node in enumerate(nodes):
            v = vals[node]
            if v == v:
                self.sums[j].add(v)
                self.seen[j] = True

    def reset(self, count) -> None:
        self.prev = count
        for s in self.sums:
            s.s = s.c = 0.0
        self.seen = [False] * len(self.sums)

    def copy(self) -> "_Arrivals":
        a = _Arrivals(len(self.sums))
        a.prev, a.seen = self.prev, list(self.seen)
        for mine, theirs in zip(a.sums, self.sums):
            mine.s, mine.c = theirs.s, theirs.c
        return a

    def save(self, w) -> None:
        w.u64(self.prev)
        for s, seen in zip(self.sums, self.seen):
            s.save(w)
            w.bool(seen)

    def load(self, r, count) -> None:
        self.prev = r.u64()
        r.check(self.prev <= count, "a lane's arrival count beyond the cursor's")
        for j, s in enumerate(self.sums):
            s.load(r)
            self.seen[j] = r.bool()


class EventCursor:
    """One visibility (plain or ``at_open``) of one event input (design 0023, §3.3): the event program stepped
    once per event, in (``e``, sequence) order, the count windows, and per lane reading it what arrived since that
    lane's last row. A per-instrument input has a cursor per lane, read by that lane; a global input on a panel
    one cursor read by every lane (``shared``), which keeps the arrivals since the first event for lanes that list
    later (D7). Its reads agree with ``EventReads`` bit for bit."""

    def __init__(self, nodes, overflow, sums, windows, adjust=False, shared=False):
        self.adjust = AdjustState(gaps=adjust == "gaps") if adjust else None  # design 0020: the adjust kernel reads this cursor's events
        self.rows = _Rows(nodes, overflow)
        self.last_e, self.count, self.h = NAN, 0, NAN
        self.sum_nodes = sorted(sums)
        self.sum_index = {node: j for j, node in enumerate(self.sum_nodes)}
        self.windows = {w: deque() for w in sorted(windows)}
        self.start = _Arrivals(len(self.sum_nodes)) if shared else None
        self.lanes = [] if shared else [_Arrivals(len(self.sum_nodes))]

    def add_lane(self) -> None:
        """A lane listing: what arrived before its first row is every event so far."""
        self.lanes.append(self.start.copy())

    def take(self, e, inputs) -> None:
        """Step 2 of §3.3 for one event: its program inputs are its fields, then ``e``, then ``period``."""
        vals = self.rows.run(inputs)
        if self.adjust is not None:
            self.adjust.take(inputs)
        for a in self.lanes:
            a.add(vals, self.sum_nodes)
        if self.start is not None:
            self.start.add(vals, self.sum_nodes)
        for dq in self.windows.values():
            dq.append(e)
        self.last_e = e
        self.count += 1

    def expire(self, h) -> None:
        """Step 3: the row's horizon, and the count windows' times ``<= h - window`` dropped."""
        self.h = h
        for w, dq in self.windows.items():
            while dq and dq[0] <= h - w:
                dq.popleft()

    def read(self, lane, kind, node, n) -> float:
        if kind == ADJUST:
            return self.adjust.read(n)
        if kind == 0:
            return self.rows.vals[node] if self.count else NAN
        if kind == 1:
            return self.h - self.last_e if self.count else NAN
        if kind == 2:
            return float(self.count) if n == 0.0 else float(len(self.windows[n]))
        a = self.lanes[lane]
        if kind == 3:
            return 1.0 if self.count > a.prev else 0.0
        if kind == 4:
            return float(self.count - a.prev)
        j = self.sum_index[node]
        return a.sums[j].value() if a.seen[j] else NAN

    def done(self, lane) -> None:
        """After the lane's row has read: the next row's arrivals start here."""
        self.lanes[lane].reset(self.count)

    def save(self, w) -> None:
        self.rows.save(w)
        w.f64s(self.rows.vals)
        w.f64(self.last_e)
        w.u64(self.count)
        w.f64(self.h)
        for dq in self.windows.values():
            w.f64s(dq)
        for a in ([self.start] if self.start is not None else []) + self.lanes:
            a.save(w)
        if self.adjust is not None:
            self.adjust.save(w)

    def load(self, r) -> None:
        """Load what ``save`` wrote into a fresh cursor with as many lanes."""
        self.rows.load(r)
        self.rows.vals = r.f64s(len(self.rows.vals))
        self.last_e = r.f64()
        self.count = r.u64()
        r.check((self.count == 0) == _isnan(self.last_e), "an event cursor's last time and count disagree")
        self.h = r.f64()
        for w in self.windows:
            dq = deque(r.f64() for _ in range(r.len(8)))
            r.check(len(dq) <= self.count and all(a <= b for a, b in zip(dq, list(dq)[1:])),
                    "an event count window out of order")
            self.windows[w] = dq
        for a in ([self.start] if self.start is not None else []) + self.lanes:
            a.load(r, self.count)
        if self.adjust is not None:
            self.adjust.load(r)


def check_event(known_at, values, width, delay, last_known, revisions=None) -> None:
    """Reject a push before anything changes (D10, §5.3's order): the field count, then ``known_at`` (whole µs
    below 2^53 with the delay, and not before the last one pushed to the same queue), then, given the queue's
    ``revisions``, a revision lower than one already pushed for the same period (D6, in the order the vendor
    published them, as a backtest checks)."""
    if len(values) != width:
        raise ValueError(f"an event needs {width} values (fields, period, revision, reported, pushed), got "
                         f"{len(values)}")
    if _isnan(known_at) or math.isinf(known_at) or abs(known_at + delay) >= 2.0 ** 53 \
            or known_at != math.floor(known_at):
        raise ValueError(f"`known_at` must be whole microseconds below 2^53, not {known_at!r}")
    if known_at < last_known:
        raise ValueError(f"`known_at` went back: {known_at:.0f} us after {last_known:.0f} us; within one input "
                         "and instrument, events are pushed in order of `known_at`")
    n = width - 4
    rev, period = values[n + 1], values[n]
    if revisions is not None and not _isnan(rev) and rev < revisions.get(period, -math.inf):
        raise ValueError(f"`revision` goes down within a period ({rev:g} after {revisions[period]:g})")


class EventSource:
    """Live state of one event input on one lane, or of a global input shared by a panel's lanes (design 0023,
    D10 and D11): the queue of pushed events not yet visible, the events visible to the plain cursor but not yet
    to ``at_open``'s, a cursor per visibility the program reads, and the highest revision pushed per period.

    An event is ``[e, seq, known_at, values]``, ``values`` its fields, then ``period``, ``revision``, the time the
    vendor gave (``reported``) and the live clock when it was pushed (``pushed``, NaN for history), which only
    the event log and the lateness rules read. On time, ``e = known_at + delay``. It is *late*, and its ``e`` is
    the end of the row that takes it, when it was pushed after a row whose end had already reached it (``e`` is
    NaN until then), or, for a program that reads ``at_open``, when it was pushed after the row's open although
    known before it (the open's reads didn't have it). A row takes its events in order of (``e``, sequence)."""

    def __init__(self, k, spec, needs, overflow, shared=False):
        decl = spec.decl
        self.delay = decl.delay
        self.n_fields = len(decl.fields)
        self.width = self.n_fields + 4
        self.queue: list = []
        self.opened: list = []
        self.cursors = [EventCursor(spec.nodes, overflow, *needs[(k, mode)], shared=shared)
                        if (k, mode) in needs else None for mode in (0, 1)]
        self.h = -math.inf          # the end of the last row taken
        self.last_known = -math.inf  # the last known_at pushed (an event log's `reported_known_at`)
        self.revisions: dict = {}   # period -> the highest revision pushed: one number per period, as D6 checks
        self.flagged: list = []     # events the last row made late for `at_open`

    def check(self, known_at, values, revisions=True) -> None:
        check_event(known_at, values, self.width, self.delay, self.last_known,
                    self.revisions if revisions else None)

    def push(self, seq, known_at, values) -> bool:
        """Queue a checked event; returns whether it is late."""
        e = known_at + self.delay
        late = e <= self.h
        ev = [NAN if late else e, seq, known_at, list(values)]
        # an action of an event log that no row had taken is on time here, with a time after the last row's end: a late
        # one pushed after it goes before it, with the other late events, and an on-time one in order of `e`
        i = len(self.queue)
        while i and not _isnan(self.queue[i - 1][0]) and (late or self.queue[i - 1][0] > e):
            i -= 1
        self.queue.insert(i, ev)
        # an event log's `known_at` of a late event is the time it was used at: the last push is the time pushed
        self.last_known = max(self.last_known, self._pushed_at(ev))
        p, rev = values[self.n_fields], values[self.n_fields + 1]
        if not _isnan(rev):
            self.revisions[p] = max(rev, self.revisions.get(p, -math.inf))
        return late

    def _pushed_at(self, ev) -> float:
        """The ``known_at`` a queued event was pushed with: the time the vendor gave, unless none is kept."""
        reported = ev[3][self.n_fields + 2]
        return ev[2] if _isnan(reported) else reported

    def add_lane(self) -> None:
        for c in self.cursors:
            if c is not None:
                c.add_lane()

    @property
    def adjust(self):
        """The adjust kernel this source's events feed (design 0020), or None."""
        return None if self.cursors[0] is None else self.cursors[0].adjust

    def actions_after(self, t, h):
        """Design 0020, §6.1: ``(pending, capacity)`` of the adjust kernel after a row starting at ``t`` and ending
        at ``h``, had it taken its events (nothing changes); None for a source no adjust kernel reads."""
        st = self.adjust
        if st is None:
            return None
        more = []
        for ev in self.queue:  # the late events, then on-time ones in order of `e`: the row takes a prefix
            if not (_isnan(ev[0]) or ev[0] <= h):
                break
            more.append(ev[3][0])
        return st.after(t, more), st.capacity

    def check_actions(self, k, lane, t, h) -> None:
        """Raise ``ActionsFull`` if the row would leave the adjust kernel over its capacity."""
        got = self.actions_after(t, h)
        if got is not None and got[0] > got[1]:
            raise ActionsFull(k, lane, None, got[1])

    def _inputs(self, ev) -> list:
        v = ev[3]
        return v[:self.n_fields] + [ev[0], v[self.n_fields]]

    def advance(self, t, h) -> list:
        """Steps 1 to 3 of §3.3 for a row starting at ``t`` and ending at ``h``: late events take ``e = h``, every
        queued event with ``e <= h`` is taken in order of (``e``, sequence), then ``at_open``'s cursor takes those
        with ``e <= t``. Returns the events taken, for the event log."""
        plain, opening = self.cursors
        pushed = self.n_fields + 3
        q, self.flagged = self.queue, []
        j = 0  # the queue holds its late events, then on-time ones in order of `e`: walk only those taken
        while j < len(q) and (_isnan(q[j][0]) or q[j][0] <= h):
            ev = q[j]
            if _isnan(ev[0]):
                ev[0] = h
            elif opening is not None and ev[0] <= t and ev[3][pushed] > t:
                ev[0] = h
                self.flagged.append(ev)
            j += 1
        taken = sorted(q[:j], key=lambda ev: (ev[0], ev[1]))
        del q[:j]
        for ev in taken:
            if plain is not None:
                plain.take(ev[0], self._inputs(ev))
            if opening is not None:
                self.opened.append(ev)
        if plain is not None:
            plain.expire(h)
            if plain.adjust is not None:
                plain.adjust.settle(t)
        if opening is not None:
            i = 0
            while i < len(self.opened) and self.opened[i][0] <= t:
                opening.take(self.opened[i][0], self._inputs(self.opened[i]))
                i += 1
            del self.opened[:i]
            opening.expire(t)
        self.h = h
        return taken

    def read(self, mode, lane, kind, node, n) -> float:
        return self.cursors[mode].read(lane, kind, node, n)

    def done(self, lane) -> None:
        for c in self.cursors:
            if c is not None:
                c.done(lane)

    def _save_events(self, w, events) -> None:
        w.u64(len(events))
        for e, seq, known_at, values in events:
            w.f64(e)
            w.u64(seq)
            w.f64(known_at)
            for v in values:
                w.f64(v)

    def _load_events(self, r, queue) -> list:
        """Events written by ``_save_events``: the queue holds late events (``e`` NaN) and then on-time ones in
        order of ``e`` and ``known_at``; the events waiting for ``at_open`` all have their ``e``, in order."""
        n = r.len(8 * (3 + self.width))
        out = []
        for _ in range(n):
            e, seq, known_at = r.f64(), r.u64(), r.f64()
            values = [r.f64() for _ in range(self.width)]
            prev = out[-1] if out else None
            r.check(not _isnan(known_at), "a queued event without a known_at")
            if _isnan(e):
                r.check(queue and (prev is None or _isnan(prev[0])), "a late event out of place")
            else:
                r.check(prev is None or _isnan(prev[0]) or prev[0] <= e, "queued events out of order")
            ev = [e, seq, known_at, values]
            if queue and prev is not None:  # late events of an event log keep its times, those pushed after it theirs
                r.check(prev[2] <= known_at or (_isnan(e) and self._pushed_at(prev) <= self._pushed_at(ev)),
                        "queued events out of order")
            out.append(ev)
        return out

    def save(self, w) -> None:
        """The queue, the events waiting for ``at_open``, the last row's end, the last ``known_at`` pushed, the
        revisions by period, then each cursor (D11)."""
        w.u8(TAG_EVENTS)
        w.f64(self.h)
        w.f64(self.last_known)
        self._save_events(w, self.queue)
        self._save_events(w, self.opened)
        w.u64(len(self.revisions))
        for p in sorted(self.revisions):
            w.f64(p)
            w.f64(self.revisions[p])
        for c in self.cursors:
            if c is not None:
                c.save(w)

    def load(self, r) -> None:
        r.check(r.u8() == TAG_EVENTS, "an event input's state differs from the program's")
        self.h = r.f64()
        self.last_known = r.f64()
        self.queue = self._load_events(r, True)
        self.opened = self._load_events(r, False)
        r.check(all(self._pushed_at(ev) <= self.last_known for ev in self.queue), "a queued event after the last push")
        pairs = [(r.f64(), r.f64()) for _ in range(r.len(16))]
        r.check(all(a[0] < b[0] for a, b in zip(pairs, pairs[1:])), "revisions out of order")
        self.revisions = dict(pairs)
        for c in self.cursors:
            if c is not None:
                c.load(r)


def _lane_horizons(decl, t, labels=None) -> np.ndarray:
    from .events import horizons
    return horizons(decl, t, decl_input_name(decl), labels)


def _ends_after(decl, t, last) -> np.ndarray:
    """``end(t)`` of rows ``t`` that follow a lane's last row at ``last`` (-inf for none), after the checks a
    backtest makes on them (§3.1): rows inside sessions, and no closer to the one before than ``bar``. Raises
    before anything changes."""
    t = np.asarray(t, dtype=np.float64)
    if last == -math.inf:
        return _lane_horizons(decl, t)
    return _lane_horizons(decl, np.concatenate(([last], t)))[1:]


class EventInputs:
    """A stream's event inputs (design 0023, phase 2): an ``EventSource`` per input (on a panel, per lane for a
    per-instrument input, one shared for a global one), the next sequence number of each input, and what a live
    object reads after each push or update through the stream's ``drain_events``: the events taken
    (``(input, lane, event)``, lane None for a global input) and the late ones (``(input, lane, seq, known_at,
    e)``, ``e`` NaN until a row takes it)."""

    def __init__(self, ir, overflow, panel=False):
        self.specs = ir.events
        self.needs = event_read_needs(ir)
        self.overflow = overflow
        self.next_seq = [0] * len(ir.events)
        self.actions = DEFAULT_ACTION_CAPACITY  # design 0020: each new source's adjust kernel's capacity
        self.global_ = [panel and spec.decl.scope == "global" for spec in ir.events]
        self.shared = [self.source(k, shared=True) if g else None for k, g in enumerate(self.global_)]
        self.taken: list = []
        self.late: list = []
        self.end = NAN  # the latest row end of the last update: the live contract's check (W0919)

    def source(self, k, shared=False) -> EventSource:
        src = EventSource(k, self.specs[k], self.needs, self.overflow, shared)
        if src.adjust is not None:
            src.adjust.capacity = self.actions
        return src

    def push(self, src, k, known_at, values, lane=None, revisions=True) -> tuple:
        """Check, then queue an event with the next sequence number: ``(seq, late)``. ``revisions`` False skips the
        revision check, for a table a backtest's validation has checked (it may be an event log, whose events
        are in the order applied, not published)."""
        src.check(known_at, values, revisions)
        seq = self.next_seq[k]
        late = src.push(seq, known_at, values)
        self.next_seq[k] += 1
        if late:
            self.late.append((k, lane, seq, known_at, NAN))
        return seq, late

    def advance(self, src, k, lane, t, h) -> None:
        """One row of ``src`` (``lane`` None for a global input): what it takes, and what it made late."""
        self.taken += [(k, lane, ev) for ev in src.advance(t, h)]
        self.late += [(k, lane, ev[1], ev[2], ev[0]) for ev in src.flagged]

    def drain(self) -> tuple:
        out = (self.taken, self.late)
        self.taken, self.late = [], []
        return out

    def save_seqs(self, w) -> None:
        for n in self.next_seq:
            w.u64(n)

    def load_seqs(self, r) -> None:
        self.next_seq = [r.u64() for _ in self.next_seq]


def bind_reads(rows, sources) -> None:
    """Point a one-lane row schedule's ``ev`` nodes at the event sources' cursors."""
    for i, node in enumerate(rows.nodes):
        if node.op == "ev":
            k, kind, j, n, mode = node.params
            rows.fns[i] = (lambda src=sources[int(k)], mode=int(mode), kind=int(kind), j=int(j), n=n:
                           src.read(mode, 0, kind, j, n))


def decl_input_name(decl) -> str:
    return f"t` of event input `{decl.name}"


def _event_reads(ir, events, lane_cols, labels, actions=None) -> list:
    """For each lane, its ``EventReads`` per event input (column schedule). A global table's event program runs
    once, shared by every lane (D7)."""
    out = [[None] * len(ir.events) for _ in lane_cols]
    for k, (spec, (how, tables)) in enumerate(zip(ir.events, events)):
        decl = spec.decl
        shared = None
        for lane, cols in enumerate(lane_cols):
            table = tables if how == "global" else tables[lane]
            if how == "global" and shared is not None:
                node_cols = shared
            else:
                node_cols = event_program_columns(spec.nodes, table.columns, len(table))
                if how == "global":
                    shared = node_cols
            t = np.asarray(cols[decl.t_input], dtype=np.float64)
            h = _lane_horizons(decl, t, labels[lane])
            out[lane][k] = EventReads(table.e, node_cols, t, h, table.columns, actions, k, decl.gaps)
    return out


def adjust_lanes(ir, events, lane_cols, actions=None) -> list:
    """Design 0020: each lane's adjust kernel channels on every row (``AdjustState``, as the program's reads see
    them), for the runtime checks a backtest makes after the run (W0217, W0218) and its capacity check before it
    (``ActionsFull``, with the lane's index and its row there). ``events`` and ``lane_cols`` as ``_event_reads``
    takes them; ``actions`` the capacity (8 by default)."""
    k = next(k for k, spec in enumerate(ir.events) if spec.decl.actions)
    reads = _event_reads(ir, events, lane_cols, [None] * len(lane_cols), actions)
    out = []
    for j, lane in enumerate(reads):
        try:
            out.append([np.asarray(c, dtype=np.float64) for c in lane[k]._adjust_columns()])
        except ActionsFull as e:
            raise ActionsFull(e.event, j, e.row, e.capacity) from None
    return out


def event_read_needs(ir) -> dict:
    """``{(k, mode): (newsum nodes, count windows, adjust)}``: which cursors a row schedule needs, and what they keep
    (``adjust``: whether the adjust kernel of design 0020 reads it, ``"gaps"`` with difference rolls)."""
    need: dict = {}
    for n in ir.nodes:
        if n.op == "ev":
            k, kind, node, w, mode = int(n.params[0]), int(n.params[1]), int(n.params[2]), n.params[3], int(
                n.params[4])
            sums, windows, adjust = need.setdefault((k, mode), (set(), set(), False))
            if kind == 5:
                sums.add(node)
            if kind == 2 and w != 0.0:
                windows.add(w)
            if kind == ADJUST:  # design 0020: the adjust kernel
                need[(k, mode)] = (sums, windows, "gaps" if ir.events[k].decl.gaps else True)
    return need


def gate_open(g) -> bool:
    """Whether a gated node steps on this row: its gate is true (non-zero, not NaN)."""
    return g == g and g != 0.0


def tf_spacing(ir) -> list:
    """``[(input index, bar)]``: for each timestamp input a timeframe reads, the
    longest ``bar=`` declared on it. Rows closer together than that would make
    the clock rule fire early (design 0018, §3.6)."""
    bars: dict = {}
    for n in ir.nodes:
        if n.op == "tf":
            i = int(ir.nodes[n.args[1]].params[0])
            bars[i] = max(bars.get(i, 0.0), n.params[4])
    return sorted(bars.items())


def tf_tables(ir) -> list:
    """``[(input index, table)]``: the calendar tables the timeframes read, per
    timestamp input, then the cost timetables' (design 0039) and the account
    rules' (design 0037). A row outside a table's range is an error (§3.7)."""
    from .calendars import get_table, get_timetable
    out, seen = [], set()
    for n in ir.nodes:
        if n.op == "tf" and len(n.params) > 5 and n.params[5] >= 0.0:
            key = (int(ir.nodes[n.args[1]].params[0]), int(n.params[5]))
            if key not in seen:
                seen.add(key)
                out.append((key[0], get_table(key[1])))
        elif n.op == "broker" and broker_cost_series(n.params):  # design 0039, D5: a cost timetable's range
            kinds = series_kinds(n.params)
            if SERIES_TIMETABLE not in [k for k, _ in kinds]:
                continue
            last = broker_blocks(n.params)[FLAG_COST_SERIES][1] + series_arg_count(k for k, _ in kinds) - 1
            t = ir.nodes[n.args[last]]
            if t.op != "input":
                continue
            for k, tid in kinds:
                if k == SERIES_TIMETABLE:
                    key = (int(t.params[0]), ("timetable", int(tid)))
                    if key not in seen:
                        seen.add(key)
                        out.append((key[0], get_timetable(tid)))  # it has a table's range interface
        if n.op == "broker" and broker_account(n.params):  # design 0037, D1: the account rules' calendar table
            at, a = broker_blocks(n.params)[FLAG_ACCOUNT]
            t = ir.nodes[n.args[a]]
            if t.op != "input":
                continue
            key = (int(t.params[0]), ("account", int(n.params[at + 1]), float(n.params[at])))
            if key not in seen:  # checked from the evaluation's start on (before it no day is looked up)
                from .calendars import AccountRange
                seen.add(key)
                out.append((key[0], AccountRange(get_table(int(n.params[at + 1])), float(n.params[at]))))
    return out


def check_tf_range(ir, columns, presence=None, rows=None, cells=None, key=None) -> None:
    """Raise ``ValueError`` naming the first row outside a calendar table's
    range, before anything runs. For a panel, ``columns`` are (T, N) grids and
    only the ``presence`` cells are rows; ``rows`` labels them. For a long
    panel, ``columns`` are (R,) cells, ``cells`` (R,) their long rows and
    ``key`` (R,) their grid order (row, then lane), the order checked in."""
    for i, tab in tf_tables(ir):
        us = np.asarray(columns[i], dtype=np.float64)
        labels = None
        if presence is not None:
            order = np.argwhere(presence)              # row-major: in time order
            us = us[presence]
            labels = order[:, 0] if rows is None else np.asarray(rows)[presence]
        elif key is not None:
            order = np.argsort(np.asarray(key), kind="stable")
            us = us[order]
            labels = np.asarray(cells)[order]
        tab.check(us, ir.inputs[i][0], labels)


def session_close_bars(ir) -> list:
    """``(column, time column, bar, calendar key)`` for each ``session_close(..., calendar=)`` in ``ir``: its
    ``to_session_end`` input column, the timestamp it reads, and the ``bar=`` it compares with (the constant
    of the ``le`` node reading it)."""
    if not getattr(ir, "derived", None):
        return []
    first = len(ir.inputs) - len(ir.derived)
    found = []
    for k, (fld, key, src) in enumerate(ir.derived):
        if fld != "to_session_end":
            continue
        col = first + k
        for n in ir.nodes:
            if n.op == "le" and len(n.args) == 2:
                a, b = (ir.nodes[i] for i in n.args)
                if a.op == "input" and int(a.params[0]) == col and b.op == "const":
                    found.append((col, src, float(b.params[0]), key))
    return found


def _user_stacklevel() -> int:
    """The ``stacklevel`` that points a warning given by this module's caller at the first frame outside the
    weir package (the user's ``backtest`` line)."""
    import os
    import sys
    pkg = os.path.dirname(os.path.abspath(__file__)) + os.sep
    f, level = sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
        f, level = f.f_back, level + 1
    return level


def warn_session_close(ir, values_of) -> None:
    """W0244 (runtime, at most once per backtest): ``session_close(..., calendar=)`` can never fire on these
    rows, though they span at least one of the calendar's session closes: none is inside a session (daily
    bars stamped at midnight or at the close), or none's end (``t + bar``) reaches its session's close
    (``bar=`` shorter than the rows' spacing). A slice of data that spans no close (one morning) doesn't
    warn. ``values_of(col)`` gives a column's present values, flattened."""
    judge_session_close((bar, key, session_close_facts(values_of(col), values_of(src), bar))
                        for col, src, bar, key in session_close_bars(ir))


def session_close_facts(left, t, bar) -> tuple | None:
    """What W0244 reads of some rows: ``(whether one is inside a session, whether one's bar reaches its close, the
    first time, the last)``, or None without rows. ``left``: the time left to each row's session close."""
    left, t = np.asarray(left, dtype=np.float64), np.asarray(t, dtype=np.float64)
    t = t[~np.isnan(t)]
    if not len(t):
        return None
    inside = ~np.isnan(left)
    return bool(inside.any()), bool((inside & (left <= bar)).any()), float(t.min()), float(t.max())


def judge_session_close(found) -> None:
    """W0244, once, from ``(bar, calendar key, session_close_facts(...))`` of each ``session_close``."""
    import warnings
    from .calendars import session_table
    from .diagnostics import WeirWarning
    for bar, key, facts in found:
        if facts is None or facts[1]:
            continue
        inside, _, first, last = facts
        lo, hi = first, last + bar
        _, ends, _ = session_table(key).arrays(lo, hi)
        if not ((ends > lo) & (ends <= hi)).any():
            continue                                  # the data spans no session close: nothing to judge
        name = key.rsplit("@", 1)[0]
        what = ("no row is inside a session of the calendar (daily bars stamped at midnight or at the close, "
                "say)" if not inside else
                "no row's bar reaches its session's close (`bar=` shorter than the rows' spacing?)")
        warnings.warn(f"W0244: `session_close(..., calendar={name!r})` never fires in this backtest, though the "
                      f"data spans a session close: {what}. It is true on the bar whose end, its start plus "
                      "`bar=`, reaches the session's close; check the timestamps (a bar's start) and `bar=`",
                      WeirWarning, stacklevel=_user_stacklevel())
        return                                        # once per backtest


def tf_checks(ir, columns) -> None:
    """A backtest's checks on a program with a timeframe, before anything runs
    (either engine): the `bar=` spacing (§3.6), the calendar range (§3.7), and
    W0909 for straddling bars. Also W0244 for ``session_close(..., calendar=)``."""
    warn_session_close(ir, lambda c: columns[c])
    if ir.timeframes:
        for i, bar in tf_spacing(ir):
            check_spacing(columns[i], bar, ir.inputs[i][0])
        check_tf_range(ir, columns)
        warn_straddling(ir, columns)
    elif ir.timetables or getattr(ir, "account_rules", False):  # design 0039's timetables, 0037's calendar
        check_tf_range(ir, columns)


def tf_panel_checks(ir, columns, presence, rows=None, present=None) -> None:
    """`tf_checks` on a panel's (T, N) grids, each lane on its own rows (D8)."""
    warn_session_close(ir, lambda c: np.asarray(columns[c])[np.asarray(presence, dtype=bool)])
    if ir.timeframes:
        if present is None:
            present = [np.flatnonzero(presence[:, lane]) for lane in range(presence.shape[1])]
        for i, bar in tf_spacing(ir):
            for lane, p in enumerate(present):
                check_spacing(np.asarray(columns[i])[p, lane], bar, f"{ir.inputs[i][0]}` of lane `{lane}")
        check_tf_range(ir, columns, presence, rows)
        warn_straddling(ir, columns, presence, rows)
    elif ir.timetables or getattr(ir, "account_rules", False):  # design 0039's timetables, 0037's calendar
        check_tf_range(ir, columns, presence, rows)


def tf_long_checks(ir, columns, t, lane, N, cells=None, present=None) -> None:
    """`tf_checks` on a long panel's present cells (LUC-57), each lane on its own cells."""
    warn_session_close(ir, lambda c: columns[c])
    if ir.timeframes:
        t, lane = np.asarray(t, dtype=np.intp), np.asarray(lane, dtype=np.intp)
        if present is None:
            present = lane_cells(lane, N)
        for i, bar in tf_spacing(ir):
            for j, p in enumerate(present):
                check_spacing(np.asarray(columns[i])[p], bar, f"{ir.inputs[i][0]}` of lane `{j}")
        key = t.astype(np.int64) * max(N, 1) + lane
        long_rows = np.arange(len(t)) if cells is None else cells
        check_tf_range(ir, columns, cells=long_rows, key=key)
        warn_straddling(ir, columns, labels=long_rows, key=key)
    elif ir.timetables or getattr(ir, "account_rules", False):  # design 0039's timetables, 0037's calendar
        t, lane = np.asarray(t, dtype=np.intp), np.asarray(lane, dtype=np.intp)
        long_rows = np.arange(len(t)) if cells is None else cells
        check_tf_range(ir, columns, cells=long_rows, key=t.astype(np.int64) * max(N, 1) + lane)


def spacing_error(name, row, bar, gap) -> ValueError:
    """``row`` None: a live update, checked against the previous update."""
    where = "this update" if row is None else f"row {row}"
    return ValueError(f"timestamp `{name}`: {where} comes {gap:.0f} us after the previous one, closer than the "
                      f"timeframe's bar ({bar:.0f} us): `bar=` declares the base bars' length, and a shorter gap "
                      "would close higher-timeframe bars early (design 0018, §3.6)")


def check_spacing(us, bar, name, after=None) -> None:
    """Raise if two consecutive timestamps (``after`` first, if given) are closer than ``bar``."""
    us = np.asarray(us, dtype=np.float64)
    if after is not None and len(us) and us[0] - after < bar:
        raise spacing_error(name, 0, bar, us[0] - after)
    if len(us) > 1:
        gaps = np.diff(us)
        bad = np.flatnonzero(gaps < bar)
        if len(bad):
            raise spacing_error(name, int(bad[0]) + 1, bar, gaps[bad[0]])


def warn_straddling(ir, columns, presence=None, rows=None, labels=None, key=None) -> None:
    """W0909 (runtime, once): a base bar that straddles a bucket boundary,
    ``t < boundary < t + bar``: bars not aligned with the buckets, or a bar
    that starts out of hours and ends inside a session (hourly bars at :00 on
    a 09:30 open). It belongs to the bucket of its start, and closes it
    (design 0018, §3.1). For a panel, ``columns`` are (T, N) grids and only
    the ``presence`` cells are rows; ``rows`` (T, N), if given, labels them as
    the long frame's rows. For a long panel, ``columns`` are (R,) cells,
    ``labels`` (R,) their long rows and ``key`` (R,) their grid order (row,
    then lane): the first straddling cell in that order is reported, as on
    the grid."""
    for i, params in straddling_clocks(ir):
        us = np.asarray(columns[i], dtype=np.float64)
        names = None if labels is None else np.asarray(labels)  # a long panel's cells
        if presence is not None:
            us = us[presence]
            names = None if rows is None else np.asarray(rows)[presence]
        bad = straddling_rows(params, us)
        if key is not None and len(bad):
            bad = bad[np.argsort(np.asarray(key)[bad], kind="stable")]
        if len(bad):
            say_straddling(params, len(bad), int(bad[0] if names is None else names[bad[0]]), 6)
            return


def straddling_clocks(ir) -> list:
    """``(input index, the `tf` node's params)`` of each clock W0909 checks, once each."""
    seen, out = set(), []
    for n in ir.nodes:
        if n.op != "tf":
            continue
        i = int(ir.nodes[n.args[1]].params[0])
        key = (i, *n.params[2:5], n.params[5] if len(n.params) > 5 else -1.0)
        if key not in seen:
            seen.add(key)
            out.append((i, n.params))
    return out


def straddling_rows(params, us) -> np.ndarray:
    """The positions of the bars in ``us`` that straddle a boundary of a `tf` node's clock (W0909)."""
    _, _, period, origin, bar = params[:5]
    tid = params[5] if len(params) > 5 else -1.0
    if not len(us):
        return np.zeros(0, dtype=np.intp)
    if tid < 0.0:
        r = np.fmod(us - origin, period)
        r = np.where(r < 0.0, r + period, r)
        return np.flatnonzero(period - r < bar)
    from .calendars import get_table
    starts, ends = get_table(int(tid)).part_arrays(float(us.min()), float(us.max()) + bar)
    j = np.searchsorted(ends, us, side="right")           # the first in-session part ending after t
    inside = j < len(ends)
    jj = np.minimum(j, len(ends) - 1)
    nxt = np.where(starts[jj] <= us, ends[jj], starts[jj])  # its end if t is in it, else its start
    return np.flatnonzero(inside & (nxt < us + bar))


def say_straddling(params, count, first, stacklevel) -> None:
    import warnings
    from .diagnostics import WeirWarning
    from .timeframes import clock_label
    warnings.warn(f"W0909: {count} base bar(s) straddle a {clock_label(params)} boundary (first at row {first}): a "
                  f"bar of `bar=` {params[4]:.0f} us starting there ends after the bucket's boundary. It counts in the "
                  "bucket of its start and closes it; align the bars with the buckets, or check `bar=`", WeirWarning,
                  stacklevel=stacklevel)


def make_stateful(op, params):
    if op in ("trsum", "trmean"):
        return TimeSum(params[0], mean=op == "trmean")
    if op in ("trvar", "trstd"):
        return TimeVar(params[0], std=op == "trstd")
    if op in ("trmin", "trmax"):
        return TimeExt(params[0], is_max=op == "trmax")
    if op == "tema":
        return TimeEma(params[0])
    if op == "lag":
        return Lag(int(params[0]))
    if op in ("rsum", "rmean"):
        return RollSum(int(params[0]), mean=op == "rmean")
    if op in ("rvar", "rstd"):
        return RollVar(int(params[0]), std=op == "rstd")
    if op in ("rmin", "rmax"):
        return RollExt(int(params[0]), is_max=op == "rmax")
    if op == "ema":
        return Ema(params[0])
    if op == "cumsum":
        return CumSum()
    if op in ("cummax", "cummin"):
        return CumExt(is_max=op == "cummax")
    if op in ("expmean", "expstd"):
        return ExpStats(std=op == "expstd")
    if op == "ffill":
        return FFill()
    if op == "barssince":
        return BarsSince()
    if op == "rcount":
        return RollCount(int(params[0]))
    if op == "tf":
        return Tf(params)
    if op == "rord":
        return RollOrder(params)
    if op == "trord":
        return TimeOrder(params)
    if op == "rco":
        return RollCo(params)
    if op == "trco":
        return TimeCo(params)
    if op == "rmdev":
        return RollMeanDev(params[0])
    if op == "rwsum":
        return RollWeighted(params)
    if op == "evper":
        return PeriodState(params)
    if op == "cumprod":
        return CumProd()
    if op == "rmom":
        return RollMoment(params)
    if op == "rargext":
        return RollArgExt(int(params[0]), is_max=params[1] == 1.0)
    if op == "valuewhen":
        return ValueWhen(params[0])
    raise ValueError(f"unknown stateful op {op!r}")


def _node_fn(op, params, overflow=None):
    """A per-tick function for one IR node: f(*arg_values) -> value."""
    if op in UNARY:
        return UNARY[op]
    if op in BINARY:
        return BINARY[op]
    if op == "where":
        return _where
    if op == "pow":
        k = params[0]
        return lambda x: _pow(x, k)
    if op == "round":
        return round_fn(params[0])
    if op in ("iadd", "isub"):
        combine = operator.add if op == "iadd" else operator.sub
        return lambda a, b: NAN if _isnan(a) or _isnan(b) else overflow.checked(combine(int(a), int(b)))
    if op == "imul":
        return lambda x: NAN if _isnan(x) else overflow.checked(int(x) * params[0])
    if op == "irsum":
        return IntSum(overflow, int(params[0])).step
    if op == "icumsum":
        return IntSum(overflow).step
    if op == "t2p":
        return lambda x: count_to_price(x, *params)
    if op == "p2t":
        return lambda x: overflow.checked(price_to_ticks(x, *params))
    return make_stateful(op, params).step


def make_multi(node, overflow=None):
    """A kernel with several outputs: ``step(list_of_args) -> list of n_out values``.
    Outputs 1..k-1 land in the ``slot`` nodes that follow the node."""
    if node.op == "scan":
        return Scan(node.body, node.params, overflow)
    if node.op == "broker":
        return Broker(node.params, overflow)
    if node.op == PORTFOLIO:
        return PortfolioOne(node.params, overflow)
    if node.op == TRADE:
        return None  # half of its broker's: ``link_trade``
    raise ValueError(f"unknown multi-output op {node.op!r}")


# --- the order layer --------------------------------------------------------
# Broker params, in order (see weir.orders, which builds them):
#   policy (0 ignore entries while in a position, 1 reverse), size mode
#   (0 units, 1 notional, 2 fraction of cash, 3 amount at risk to the stop), size value, point value,
#   capital, adverse move per fill (price units or ticks), commission
#   rate (of notional), commission per unit, commission per order,
#   stop mode, target mode (0 none, 1 absolute price, 2 relative to the fill:
#   fill * (1 + side * r), 3 already in ticks), frozen (1: fixed at the signal bar),
#   entry type (0 market, 1 absolute limit, 2 limit in ticks), break-even mode,
#   market-on-close flag, optional exact tick numerator and denominator.
# Args: open, high, low, close, entry, exit, stop, target, limit price,
#   exit on close, break-even trigger.
# A broker that can have two exits in one bar (design 0016: "reverse" with a
# market-on-close argument) has three more outputs, the second exit slot.
#
# A capacity broker (design 0021) has the flag word of design 0022 (§5.1
# there) with bit 0 set: its params are the 15 above, the tick pair, always
# written (0 0 off a tick grid), the flag word, then max participation (a
# fraction in (0, 1], or +inf for no cap), k (the impact coefficient) and the
# open reference (0: the decision bar, 1: the backtest-only "fill_bar"). Its
# args are the 11 above, then the open reference volume (its value at the
# decision bar), the bar's `volume` input and the delisting flag (`_delist`, a
# constant false without sleeves). It has 22 outputs: the 18 below, then
# `entry_req`, `exit_qty`, `exit2_qty` and `impact` (design 0021, §3.5).
#
# A broker with stop entries, stop-limit entries, expiry or cancel (design
# 0036, phase 1) sets bit 7 of the flag word, the entry-orders bit. Its block's
# params are the stop type (0 none, 1 an absolute stop level, 2 a stop level in
# ticks; with a limit too, the order is a stop-limit) and `expire` (0: rest
# until filled or replaced, else the number of bars it may fill on); its args
# the stop level and `cancel`; its outputs `entry_stop` (the resting stop
# level, NaN once a stop-limit has triggered and rests as a limit),
# `entry_bars_left` (the bars a resting entry may still fill on, NaN without
# `expire`) and `stop_limit_refused` (W0955: a stop-limit with its limit on the
# wrong side of its stop, placed nothing on this bar).
#
# A broker with trade management (design 0036, phase 2) sets bit 9 of the flag
# word, the management bit. Its block's params are `exits_on_fill_bar` (0 or
# 1), the trail flag (1: the `stop` arg is a trailing distance, in the form the
# stop mode gives: 1 a float price, 2 `from_entry(r)`, a fraction of the fill
# price, 3 in ticks), the activation level's mode (0 none, else as a bracket's),
# the breakeven-moves-the-stop flag (1: the break-even trigger floors the stop
# instead of pinning the target) and the breakeven offset's mode (0 none: the
# floor is the entry price itself, else as a bracket's); its args the
# activation level and the offset; its outputs `best_price` (the most
# favourable price since the fill, NaN while flat) and `stop_floor` (the
# breakeven floor once triggered, else NaN).
BROKER_OUTPUTS = ("position", "avg_price", "cash", "equity", "entry_price", "exit_price", "exit_reason",
                  "trade_pnl", "next_entry", "next_exit", "stop", "target", "entry_qty", "entry_limit", "on_close",
                  "exit2_price", "exit2_reason", "exit2_pnl", "entry_req", "exit_qty", "exit2_qty", "impact",
                  "liq_price", "maintenance", "margin_capped", "margin_clamped", "forgiven",
                  "funding", "borrow", "carry", "borrow_refused", "entry_stop", "entry_bars_left",
                  "stop_limit_refused")
ONE_EXIT_OUTPUTS, TWO_EXIT_OUTPUTS, CAPACITY_OUTPUTS = 15, 18, 22
STOP, TARGET, EXIT, REVERSE, CLOSE, REST, LIQUIDATION = 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0  # exit_reason codes
ACCOUNT_EXIT, FLAT_TIME = 8.0, 9.0  # design 0037: an account rule's forced flatten, and the flat-by flatten
ROLL, EXPIRY = 10.0, 11.0  # design 0038: a roll's legs (the roll block's own columns, never an exit slot), and expiry
REVERSING_LIMIT = ("a reversing limit entry is not supported: use when_in_position=\"ignore\", or a market entry "
                   "(design 0016, §3.4)")
REVERSING_STOP = ("a reversing stop entry is not supported: use when_in_position=\"ignore\", or a market entry "
                  "(design 0036, D1)")
# REHEARSAL of the merges after 0.9.0: refused until a design says what a late order's size, trade and legs are
STRESSED_PLACEMENT = ("the delay and the worst fill (design 0026) are not supported with design 0036's sizing (a size series, "
                      "`size_at=\"decision\"`, `lot=`), its trade state (`Trade`) or its scaling (`pyramiding`, `part()`, "
                      "legs)")
STRESSED_ROLL = "the delay and the worst fill (design 0026) are not supported with futures rolls"
FILL_BAR_REVERSE_CAPACITY = ("fill-bar brackets with \"reverse\" are not supported with capacity: a reversal, a capped "
                             "stop on the new position and a market-on-close would be three exits in one bar (design "
                             "0036, D6)")
# The broker flag word (design 0022, §5.1): param 17 when present. Bit 0 is capacity (design 0021), bit 2 margin
# and bit 3 financing (design 0022); bits 1 and 4 belong to design 0020, 5 (the worst fill) and 6 (the delay) to 0026;
# bit 7 is the entry orders of design 0036 (stop and stop-limit entries, expiry, cancel); bit 8 the percent costs
# of design 0039 (`slippage_pct`, `half_spread_pct`); bit 9 design 0036's trade management (phase 2); bit 10
# design 0039's cost series (phase 2: costs given as series or timetables, `max_age`).
FLAG_WORD, FLAG_CAPACITY, FLAG_MARGIN, FLAG_FINANCING, FLAG_ENTRY_ORDERS, FLAG_PERCENT_COSTS = 17, 1, 4, 8, 128, 256
FLAG_MANAGEMENT = 512  # bit 9: design 0036's trade management (fill-bar brackets, `trail()`, `Breakeven(moves="stop")`)
FLAG_COST_SERIES = 1024
FLAG_ACCOUNT = 2048  # bit 11: design 0037's account rules
FLAG_SPLIT = 2  # bit 1: design 0020's splits (phase 3): one arg, the bar's `_split` (q new shares per old, else 1)
SPLIT_VERSION = 18  # the first IR with bit 1 (design 0020, §6.1 and §6.3)
FLAG_DIVIDEND = 16  # bit 4: design 0020's cash dividends (phase 4, IR 28): one arg, the bar's `_cash` (per share, else 0)
# bit 12: design 0038's roll block (phase 2, the Python engine only: phase 3 gives it an IR version and Rust). Its
# params: whether `roll_costs` is given, then its adverse move (slippage + half spread: a price, whole ticks on a
# grid), commission rate, per unit and per order, percent fractions summed and the off-grid constants a grid rounds
# with them (design 0039), `roll_fill` (0 legs, 1 spread), and whether the margin rates are per contract (1: they
# are divided by the roll's factor at its fill, so they keep the stated dollars on the new contract). Its args:
# `_roll`, `_roll_old_open`, `_expire`.
FLAG_ROLL = 4096
# bit 13: a stop or target that fills only in part at the open leaves the rest paying the bar's funding (LUC-178, IR
# 27). No params, args or outputs. Without it (a program saved before) that bar charges the rest nothing.
FLAG_REST_FUNDING = 8192
# bit 14: design 0036's sizing (phase 3, IR 29): two params (whether the size is a series, read from the block's
# first arg in place of param 2; whether the quantity is fixed at the decision close, D5), two args (the size, the
# lot: a constant NaN without one) and four outputs (`SIZING_OUTPUT_NAMES`).
FLAG_SIZING = 16384
# bit 15: design 0036's trade state (phase 4, IR 30): the broker's step is split between two nodes over its one state.
# The `trade` node runs the bar's fills and gives the rules the trade as it stands at the close (`TRADE_FIELDS`); the
# broker node then places the orders they return. No params, no outputs, one arg: the `trade` node.
FLAG_TRADE = 32768
# bit 16: design 0036's scaling (phase 5, IR 31): several entries in one position and exits in parts. Five params: the
# most entries a position takes (`pyramiding`, 1 to 16), whether the exit arg is `part(x)`'s fraction, the number of
# target legs (1: the plain target), and the level modes of the second and third leg (0 none). Four args: the first
# and second leg's fractions, the second and third leg's levels. The outputs are `scaling_output_names`.
FLAG_SCALING = 65536
# bits 5 and 6: design 0026's stresses (IR 33). Bit 5, the worst fill: market orders and stops fill at the bar's worst
# price (§3.3), a bound for a backtest only; no params, args or outputs. Bit 6, the delay: one param `d` (1 to
# MAX_DELAY), no args or outputs: the broker reads the order args the rules gave `d` bars before (§3.2).
FLAG_WORST_FILL = 32
FLAG_DELAY = 64
MAX_DELAY = 64
FLAG_KNOWN = (FLAG_CAPACITY | FLAG_SPLIT | FLAG_MARGIN | FLAG_FINANCING | FLAG_DIVIDEND | FLAG_WORST_FILL
              | FLAG_DELAY | FLAG_ENTRY_ORDERS | FLAG_PERCENT_COSTS
              | FLAG_MANAGEMENT | FLAG_COST_SERIES | FLAG_ACCOUNT | FLAG_ROLL | FLAG_REST_FUNDING | FLAG_SIZING
              | FLAG_TRADE | FLAG_SCALING)
FLAG_RESERVED = ~((1 << 17) - 1)  # bits 17 and up must be 0
FLAG_ORDER = (FLAG_CAPACITY, FLAG_SPLIT, FLAG_MARGIN, FLAG_FINANCING, FLAG_DIVIDEND, FLAG_WORST_FILL, FLAG_DELAY,
              FLAG_ENTRY_ORDERS, FLAG_PERCENT_COSTS,
              FLAG_MANAGEMENT, FLAG_COST_SERIES, FLAG_ACCOUNT, FLAG_ROLL, FLAG_REST_FUNDING, FLAG_SIZING,
              FLAG_TRADE, FLAG_SCALING)
CAPACITY_PARAMS = 21             # 15 + the tick pair + the flag word + 3
# design 0022 (§5.1): each set bit's params, args and outputs follow in bit order
BLOCK_PARAMS = {FLAG_CAPACITY: 3, FLAG_SPLIT: 0, FLAG_MARGIN: 6, FLAG_FINANCING: 5, FLAG_DIVIDEND: 0, FLAG_WORST_FILL: 0,
                FLAG_DELAY: 1, FLAG_ENTRY_ORDERS: 2,
                FLAG_PERCENT_COSTS: 4, FLAG_MANAGEMENT: 5, FLAG_COST_SERIES: 10, FLAG_ACCOUNT: 18, FLAG_ROLL: 9,
                FLAG_REST_FUNDING: 0, FLAG_SIZING: 2, FLAG_TRADE: 0,
                FLAG_SCALING: 5}
BLOCK_ARGS = {FLAG_CAPACITY: 3, FLAG_SPLIT: 1, FLAG_MARGIN: 2, FLAG_FINANCING: 3, FLAG_DIVIDEND: 1, FLAG_WORST_FILL: 0,
              FLAG_DELAY: 0, FLAG_ENTRY_ORDERS: 2,
              FLAG_PERCENT_COSTS: 0, FLAG_MANAGEMENT: 2, FLAG_ACCOUNT: 1, FLAG_ROLL: 3,
              FLAG_REST_FUNDING: 0, FLAG_SIZING: 2, FLAG_TRADE: 1, FLAG_SCALING: 4}
CAPACITY_OUTPUT_NAMES = BROKER_OUTPUTS[18:22]
# margin (bit 2): the level for the next bar, the requirement at the close, and per-bar counts: an entry cut by
# initial margin (W0914), a margin series value clamped (W0916), the deficit forgiven (deficit="forgive")
MARGIN_OUTPUT_NAMES = BROKER_OUTPUTS[22:27]
# financing (bit 3): cumulative funding, borrow and carry (costs positive), and a short entry refused because its
# borrow rate was NaN on the decision bar
FINANCING_OUTPUT_NAMES = BROKER_OUTPUTS[27:31]
# entry orders (bit 7, design 0036): the resting stop level, the bars a resting entry may still fill on, and a
# stop-limit refused on this bar (W0955)
ENTRY_ORDER_OUTPUT_NAMES = BROKER_OUTPUTS[31:34]
MAX_EXPIRE = 1 << 16  # design 0036, D3: 1 <= expire <= 2^16
# percent costs (bit 8, design 0039 phase 1): each fill's adverse move per unit as charged, impact included, one
# column per slot (the entry, the first exit slot, and the second on a broker with two); with capacity too, each
# fill's impact per unit (a price, before a tick grid's round-up). Only brokers with the bit have these columns.
ADVERSE_OUTPUT_NAMES = ("entry_adverse", "exit_adverse", "exit2_adverse")
IMPACT_OUTPUT_NAMES = ("entry_impact", "exit_impact", "exit2_impact")
# trade management (bit 9, design 0036 phase 2): the most favourable price since the fill (the trail's anchor,
# §3.5) and the breakeven floor (D8). Only brokers with the bit have these columns.
MANAGEMENT_OUTPUT_NAMES = ("best_price", "stop_floor")
# cost series (bit 10, design 0039 phase 2). Params: the scale (0026's stresses), max_age (0: none), then for each
# field, slippage, half spread, slippage percent and half-spread percent in that order, its kind (0 a constant,
# not in the block; 1 a series in price units or percent; 2 a series in tick counts; 3 a timetable) and its
# timetable's id (-1 for none). Args: each series field's series, in that order, then `t` (the bar's start) when
# a timetable is used. Outputs: the value each field gives this bar's fills (a price, or a percent), then per bar
# the series fields held at this close (W0970), and an entry refused because a series had no valid value yet
# (W0971) or a value was older than max_age (W0972). Under either cost bit the per-slot adverse columns follow
# the entry orders' outputs.
COST_SERIES_FIELDS = ("slippage", "half_spread", "slippage_pct", "half_spread_pct")
COST_VALUE_NAMES = tuple(f"cost_{n}" for n in COST_SERIES_FIELDS)
COST_COUNT_NAMES = ("cost_held", "cost_unseen", "cost_stale")
SERIES_KINDS = (0.0, 1.0, 2.0, 3.0)
SERIES_TIMETABLE = 3.0
MAX_AGE_LIMIT = float(1 << 32)
# account rules (bit 11, design 0037 phase 1, §5.1): the evaluation's state (ACCOUNT_STATES) and day number, the
# day's P&L at the close, the daily floor `F` and the drawdown threshold `T` in force at the close, the account
# level `A` for the next bar (the nearer of `A(F)` and `A(T)`, like `liq_price`), this bar's counts (an entry
# refused, an entry cut by `max_contracts`, an ambiguous bar: 1 reached on the bar's path only, 2 missed on it
# only, a position flattened at the open by the flat-by rule after a gap: W0962), the bar's decisive event
# (ACCOUNT_EVENTS), the lowest equity marked on the bar, and the price before costs of the bar's `account` or
# `flat_time` flatten, then what an executor needs to follow the entries (§3.2 step 5): whether no entry can fill on
# the next bar (decided at this close; the live intents leave entries out then), today's flat-by instant (µs, UTC)
# and today's entries left under `max_trades_per_day`. Only brokers with the bit have these columns.
ACCOUNT_OUTPUT_NAMES = ("eval_state", "eval_day", "day_pnl", "daily_floor", "dd_threshold", "rule_level",
                        "rule_refused", "rule_cut", "rule_ambiguous", "flat_gap", "eval_event", "eval_low", "rule_fill",
                        "entry_blocked", "flat_at", "trades_left")
RULE_LEVEL = ACCOUNT_OUTPUT_NAMES.index("rule_level")
# design 0038, phase 2 (bit 12): a roll's legs on its fill bar (the old contract's fill, the new one's, the roll's
# costs in money: commissions and adverse moves), NaN and 0 elsewhere, and an entry whose size rounded to 0 contracts
ROLL_OUTPUT_NAMES = ("roll_old_price", "roll_new_price", "roll_cost", "zero_size")
# design 0036, phase 3 (bit 14): the quantity decided for the entry waiting or resting now (signed, NaN with
# `size_at="fill"` or without one), then per bar: an entry not placed because its size was no size (W0952), an entry
# rounded to 0 lots (W0953), a decision-sized buy that cost more than the cash (W0954)
SIZING_OUTPUT_NAMES = ("entry_size", "size_invalid", "size_zero", "cash_short")
# design 0036, phase 4: the `trade` node's outputs, `Trade`'s fields (D9, §4.3), as of the bar's close after its fills
TRADE = "trade"
TRADE_FIELDS = ("position", "side", "in_position", "entry_price", "bars", "entries", "filled", "exited", "exit_reason",
                "open_profit", "open_pnl", "open_r", "best", "worst", "stop", "target", "pending")
MAX_PYRAMIDING = 16  # design 0036, D13
MAX_LEGS = 3         # design 0036, D14
# a part or a leg that would leave at most this fraction of what is held closes all of it: the rest is rounding, not a
# position to pay a commission on
CRUMB = 1e-12
SCALING_REFUSED = "pyramiding or partial exits with capacity or margin are not supported (design 0036, D16)"
S_WAIT, S_ACTIVE, S_PAUSED, S_FAILED, S_PASSED = 0.0, 1.0, 2.0, 3.0, 4.0
ACCOUNT_STATES = {S_WAIT: "not started", S_ACTIVE: "active", S_PAUSED: "paused", S_FAILED: "failed",
                  S_PASSED: "passed"}
EV_DAILY, EV_DRAWDOWN, EV_PASS = 1.0, 2.0, 3.0
ACCOUNT_EVENTS = {EV_DAILY: "daily loss", EV_DRAWDOWN: "drawdown", EV_PASS: "profit target"}
ACCOUNT_CAPACITY = "account rules with `capacity=` are not supported yet"
ACCOUNT_CAPACITY_WHY = ("phase 1 of design 0037 runs account rules without capacity: a capped exit would leave a rest "
                        "on the account level's path; drop `capacity=`")
_AcctBar = namedtuple("_AcctBar", "o h l out w_open w_bar")  # one bar, as the account rules' walk reads it
_Walk = namedtuple("_Walk", "path seg start")  # the bar's path, and the position's start on it (segment, price)
ACCOUNT_PARAMS = ("start", "table", "flat_kind", "flat_value", "daily", "basis", "daily_fails", "dd", "trail", "lock",
                  "path", "target", "min_days", "max_share", "max_trades", "max_contracts", "on_pass", "bar")
FIRST_BLOCK_PARAM = 18
YEAR_US_BROKER = 365.25 * 86_400_000_000.0  # design 0015's YEAR, shared by design 0022's accruals
MIN_INITIAL = 1e-6                          # design 0022, §3.1: the smallest initial rate a series may give
MAX_MAINTENANCE = 1.0 - 1e-6
# a long's liquidation level at most this fraction of its average price is no level (§3.2: an unlevered long
# can't be liquidated): rounding leaves a fully funded long's exact 0 a few ulps above it (LUC-106's review)
NO_LONG_LEVEL = 1e-9
# LUC-177: a relative allowance on the entry cut where the initial margin is dollars per contract
POINTS_SNAP = 1e-12


# design 0026, §3.2: what a delayed broker reads before the first decision, by order arg: entry, exit, stop, target,
# limit, breakeven, the entry's stop level, cancel, the trail's activation level, the breakeven's offset
DELAY_EMPTY = (0.0, 0.0, NAN, NAN, NAN, NAN, NAN, 0.0, NAN, NAN)


def broker_flags(params) -> int:
    """The broker's flag word (design 0022, §5.1), 0 for a broker without one."""
    return int(params[FLAG_WORD]) if len(params) > FLAG_WORD else 0


def broker_capacity(params) -> bool:
    """Whether a broker with these params caps its fills by volume (design 0021: flag bit 0)."""
    return bool(broker_flags(params) & FLAG_CAPACITY)


def _fractional(x) -> bool:
    """A finite value that isn't a whole number: on a tick grid, a count that is no tick (design 0020)."""
    return abs(x) < math.inf and x != math.floor(x)


def broker_split(params) -> bool:
    """Whether a broker rescales its position and levels on a split bar (design 0020, phase 3: flag bit 1)."""
    return bool(broker_flags(params) & FLAG_SPLIT)


def split_ratio(q) -> float:
    """The split a bar's ``_split`` arg gives the broker: ``q`` when finite and above 0, else 1 (no split). A NaN
    is a bar with no split; the Python front end refuses every other bad value before a run (design 0020, §6.3)."""
    return q if 0.0 < q < math.inf else 1.0


def broker_dividends(params) -> bool:
    """Whether a broker is paid cash dividends on the position it holds (design 0020, phase 4: flag bit 4)."""
    return bool(broker_flags(params) & FLAG_DIVIDEND)


def dividend_cash(d) -> float:
    """The dividend a bar's ``_cash`` arg gives the broker: the cash per share when finite and above 0, else 0 (none),
    as ``split_ratio`` reads ``_split`` (design 0020, phase 4)."""
    return d if 0.0 < d < math.inf else 0.0


def broker_margin(params) -> bool:
    """Whether a broker has margin (design 0022: flag bit 2)."""
    return bool(broker_flags(params) & FLAG_MARGIN)


def broker_financing(params) -> bool:
    """Whether a broker charges financing: borrow, carry or funding (design 0022: flag bit 3)."""
    return bool(broker_flags(params) & FLAG_FINANCING)


def broker_entry_orders(params) -> bool:
    """Whether a broker has stop entries, expiry or cancel (design 0036, phase 1: flag bit 7)."""
    return bool(broker_flags(params) & FLAG_ENTRY_ORDERS)


def broker_percent_costs(params) -> bool:
    """Whether a broker charges percent slippage or half spread (design 0039, phase 1: flag bit 8)."""
    return bool(broker_flags(params) & FLAG_PERCENT_COSTS)


def broker_management(params) -> bool:
    """Whether a broker has trade management: fill-bar brackets, a trailing stop or a breakeven that moves the
    stop (design 0036, phase 2: flag bit 9)."""
    return bool(broker_flags(params) & FLAG_MANAGEMENT)


def broker_account(params) -> bool:
    """Whether a broker has account rules (design 0037, phase 1: flag bit 11)."""
    return bool(broker_flags(params) & FLAG_ACCOUNT)


def broker_roll(params) -> bool:
    """Whether a broker trades futures rolls (design 0038, phase 2: flag bit 12)."""
    return bool(broker_flags(params) & FLAG_ROLL)


def broker_sizing(params) -> bool:
    """Whether a broker has design 0036's sizing block: a size series, sizing at the decision, or lots (phase 3:
    flag bit 14)."""
    return bool(broker_flags(params) & FLAG_SIZING)


def broker_trade(params) -> bool:
    """Whether a broker's step is split with a ``trade`` node (design 0036, phase 4: flag bit 15)."""
    return bool(broker_flags(params) & FLAG_TRADE)


def broker_scaling(params) -> bool:
    """Whether a broker adds to a position or closes it in parts (design 0036, phase 5: flag bit 16)."""
    return bool(broker_flags(params) & FLAG_SCALING)


def broker_legs(params) -> int:
    """The number of target legs of a scaling broker (1: the plain target, or none); 0 for any other broker."""
    return int(params[broker_blocks(params)[FLAG_SCALING][0] + 2]) if broker_scaling(params) else 0


def scaling_output_names(params) -> tuple:
    """A scaling broker's own outputs (design 0036, D15): the units each of the first two exit slots closed (signed,
    as with capacity), then for each slot beyond the second, up to one more than its legs, its price, reason, P&L,
    units and (with a cost bit) adverse move; then the position's entry fills so far, how many of the bar's exits
    came before its entry (NaN without one), the units a pending ``part()`` exit closes (NaN without one), whether a
    leg rounded to 0 lots on this bar (W0956), with legs the units each still has to close, the second and
    third leg's levels (the first leg's is ``target``) and which leg filled each exit slot (from 1; 0 for none), and
    with futures rolls the units rolled on this bar (NaN without a roll): a part, or a leg passed at the old
    contract's open, closes before the rest rolls."""
    legs = broker_legs(params)
    names = ("exit_qty", "exit2_qty")
    for i in range(3, legs + 2):
        names += (f"exit{i}_price", f"exit{i}_reason", f"exit{i}_pnl", f"exit{i}_qty")
        if broker_cost_bits(params):
            names += (f"exit{i}_adverse",)
    names += ("entries", "entry_after", "exit_size", "leg_merged")
    if legs > 1:
        names += ("target_qty", "target2_qty", "target3_qty")[:legs] + ("target2", "target3")[:legs - 1]
        names += ("exit_leg", "exit2_leg", "exit3_leg", "exit4_leg")[:legs + 1]
    if broker_roll(params):
        names += ("roll_qty",)
    return names


def broker_fill_args(params) -> list:
    """The positions of the args the broker reads during the bar's fills (design 0036, D12), which are the ``trade``
    node's own args, in this order: open, high, low, close, exit-on-close, then in bit order capacity's three, the
    split, financing's three, the bar's cash dividend, the cost timetables' clock, the account rules' clock and the roll's three."""
    out, blocks = [0, 1, 2, 3, 9], broker_blocks(params)
    for bit in (FLAG_CAPACITY, FLAG_SPLIT, FLAG_FINANCING, FLAG_DIVIDEND, FLAG_COST_SERIES, FLAG_ACCOUNT, FLAG_ROLL):
        if bit not in blocks:
            continue
        a = blocks[bit][1]
        if bit == FLAG_COST_SERIES:
            kinds = [k for k, _ in series_kinds(params)]
            if SERIES_TIMETABLE in kinds:
                out.append(a + sum(k in (1.0, 2.0) for k in kinds))
        else:
            out += range(a, a + BLOCK_ARGS[bit])
    return out


def broker_rest_funding(params) -> bool:
    """Whether the rest of a stop or target part-filled at the open pays the bar's funding (LUC-178: flag bit 13)."""
    return bool(broker_flags(params) & FLAG_REST_FUNDING)


def broker_worst_fill(params) -> bool:
    """Whether a broker fills market orders and stops at the bar's worst price (design 0026, D6: flag bit 5)."""
    return bool(broker_flags(params) & FLAG_WORST_FILL)


def broker_delay(params) -> int:
    """The bars a broker's orders reach it late (design 0026, D4: flag bit 6's param), 0 without the bit."""
    if not broker_flags(params) & FLAG_DELAY:
        return 0
    return int(params[broker_blocks(params)[FLAG_DELAY][0]])


def broker_order_args(params) -> tuple:
    """The positions of a broker's order args, what the rules decide at a close and a delay holds back (design 0026,
    §3.2): entry, exit, stop, target, limit and breakeven; with entry orders the stop level and `cancel`; with
    trade management the activation level and the offset. Not the market-on-close (nor a sleeve's delisting)."""
    blocks = broker_blocks(params)
    out = (4, 5, 6, 7, 8, 10)
    for bit in (FLAG_ENTRY_ORDERS, FLAG_MANAGEMENT):
        if bit in blocks:
            out += (blocks[bit][1], blocks[bit][1] + 1)
    return out


def broker_fill_bar(params) -> bool:
    """Whether a broker's brackets act on their entry's fill bar (design 0036, D6: the management block's first
    param)."""
    if not broker_management(params):
        return False
    return float(params[broker_blocks(params)[FLAG_MANAGEMENT][0]]) == 1.0
def broker_cost_series(params) -> bool:
    """Whether a broker reads costs as series or timetables (design 0039, phase 2: flag bit 10)."""
    return bool(broker_flags(params) & FLAG_COST_SERIES)


def broker_cost_bits(params) -> bool:
    """Whether a broker has either cost bit (design 0039): its fills' adverse moves are outputs."""
    return bool(broker_flags(params) & (FLAG_PERCENT_COSTS | FLAG_COST_SERIES))


def series_kinds(params) -> tuple:
    """A cost-series broker's kind and timetable id per field (slippage, half spread, their percents)."""
    at = broker_blocks(params)[FLAG_COST_SERIES][0] + 2
    return tuple((float(params[at + 2 * j]), float(params[at + 2 * j + 1])) for j in range(4))


def series_arg_count(kinds) -> int:
    """The series block's args from its fields' kinds (``series_kinds``' first items): one per series field, and
    `t` with a timetable."""
    kinds = list(kinds)
    return sum(k in (1.0, 2.0) for k in kinds) + (1 if SERIES_TIMETABLE in kinds else 0)


def broker_blocks(params) -> dict:
    """{bit: (first param, first arg)} for each set bit of the flag word, in bit order (design 0022, §5.1)."""
    flags = broker_flags(params)
    out, p, a = {}, FIRST_BLOCK_PARAM, 11
    for bit in FLAG_ORDER:
        if flags & bit:
            out[bit] = (p, a)
            if bit == FLAG_COST_SERIES:  # design 0039: its args are counted from its own params' kinds
                n_args = series_arg_count(float(params[p + 2 + 2 * j]) for j in range(4))
                p, a = p + BLOCK_PARAMS[bit], a + n_args
            else:
                p, a = p + BLOCK_PARAMS[bit], a + BLOCK_ARGS[bit]
    return out


def broker_param_count(params) -> int:
    """The param count a broker's flag word implies (the parser checks it; never read from the length)."""
    flags = broker_flags(params)
    return FIRST_BLOCK_PARAM + sum(n for bit, n in BLOCK_PARAMS.items() if flags & bit)


def broker_two_exits(params) -> bool:
    """Whether a broker with these params can have two exits in one bar (design
    0016, D3): the "reverse" policy (param 0) with a market-on-close argument
    (param 14: ``exit_on_close=`` given, or sleeves, whose ``_delist`` is ORed
    in), or a capacity broker (design 0021, §3.5: a carried rest and a
    market-on-close are two exits even without reversals), or a reversing
    broker with margin (design 0022, D14: a reversal at the open and a
    liquidation of the new position intrabar), or a reversing broker whose
    brackets act on the fill bar (design 0036, D6: a reversal at the open and
    a stop or target of the new position intrabar), or a reversing broker
    with account rules (design 0037, D13: a reversal at the open, then an
    `account` or `flat_time` flatten of the new position), or a scaling broker
    (design 0036, D15: one slot more than its legs, so two at least)."""
    reverse = float(params[0]) == 1.0
    return (broker_scaling(params) or (reverse and float(params[14]) != 0.0) or broker_capacity(params)
            or (reverse and broker_margin(params)) or (reverse and broker_fill_bar(params))
            or (reverse and broker_account(params)))


def broker_output_names(params) -> tuple:
    """The broker's outputs, in order: 0016's 15 or 18, then each set bit's (design 0022, §5.1)."""
    names = BROKER_OUTPUTS[:TWO_EXIT_OUTPUTS if broker_two_exits(params) else ONE_EXIT_OUTPUTS]
    if broker_capacity(params):
        names += CAPACITY_OUTPUT_NAMES
    if broker_margin(params):
        names += MARGIN_OUTPUT_NAMES
    if broker_financing(params):
        names += FINANCING_OUTPUT_NAMES
    if broker_entry_orders(params):
        names += ENTRY_ORDER_OUTPUT_NAMES
    if broker_cost_bits(params):
        names += ADVERSE_OUTPUT_NAMES[:3 if broker_two_exits(params) else 2]
        if broker_capacity(params):  # a capacity broker always has two exit slots
            names += IMPACT_OUTPUT_NAMES
    if broker_management(params):
        names += MANAGEMENT_OUTPUT_NAMES
    if broker_cost_series(params):
        names += tuple(n for n, (k, _) in zip(COST_VALUE_NAMES, series_kinds(params)) if k != 0.0)
        names += COST_COUNT_NAMES
    if broker_account(params):
        names += ACCOUNT_OUTPUT_NAMES
    if broker_roll(params):
        names += ROLL_OUTPUT_NAMES
    if broker_sizing(params):
        names += SIZING_OUTPUT_NAMES
    if broker_scaling(params):
        names += scaling_output_names(params)
    return names


def broker_outputs(params) -> int:
    """The broker's output count: 15 or 18 (two exit slots), plus 4 with capacity, 5 with margin, 4 with
    financing, 3 with entry orders, one per slot (2 or 3) with a cost bit (3 more with capacity too), 2 with trade
    management, then with cost series one per field it gives and 3 counts, 16 with account rules, 4 with futures
    rolls, 4 with sizing (design 0036, phase 3) and ``scaling_output_names`` with scaling (its phase 5)."""
    if not broker_flags(params):
        return TWO_EXIT_OUTPUTS if broker_two_exits(params) else ONE_EXIT_OUTPUTS
    return len(broker_output_names(params))


def after_entry_mask(reasons):
    """``after_entry`` on an array of exit reasons."""
    import numpy as np
    return np.isin(np.asarray(reasons, dtype=float), (CLOSE, LIQUIDATION, STOP, TARGET, ACCOUNT_EXIT, FLAT_TIME))


def after_entry(reason) -> bool:
    """Whether an exit in slot 1 comes after the bar's entry (design 0022, §3.2): a market-on-close, which fills
    at the close, a liquidation, which (in a bar with an entry) is always of the new position, or a stop or a
    target, which in a bar with an entry can only be a fill-bar bracket (design 0036, D6: without it brackets
    never act on an entry's bar, and a reversal puts `reverse` in slot 1), or an `account` or `flat_time` flatten
    (design 0037: in a bar with an entry, of the new position; a reversal puts `reverse` in slot 1). Two exits of a
    position held before the bar are not seen here, but by ``orders.roll_fills``: one at a futures roll's open, and an
    `account` flatten at the open after a breach at the last close, which an entry asked for there can follow."""
    return (reason == CLOSE or reason == LIQUIDATION or reason == STOP or reason == TARGET or reason == ACCOUNT_EXIT
            or reason == FLAT_TIME)


def tv_exit_fill(side, o, h, l, stop, target, ticked=False, worst=False):
    """TradingView's broker emulator for one bar with an active stop and/or
    target: a gap through a level fills at the open; when the bar touches both,
    the path goes to the extreme nearer the open first. Returns (price, reason)
    or (None, 0.0). It is ``path_exit`` from the open of ``tv_path`` (which
    never reads the close: the open stands in for it). ``worst``: the stop
    first when the bar touches both (``worst_exit_at``)."""
    fill, why, _ = tv_exit_at(side, o, h, l, stop, target, ticked, worst)
    return fill, why


def tv_exit_at(side, o, h, l, stop, target, ticked=False, worst=False):
    """``tv_exit_fill`` with the point of the path where the exit happens, as ``path_exit_at`` gives it."""
    path = tv_path(o, h, l, o, ticked)
    walk = worst_exit_at if worst else path_exit_at
    return walk(side, path, 0, o, stop, target, 1 if path[1] == h else 2)


def tv_path(o, h, l, c, ticked=False) -> tuple:
    """TradingView's intrabar path (design 0036, §3.4): open -> the extreme nearer the open -> the other extreme ->
    close, with the high first only when it is strictly nearer (in ticks on a grid)."""
    high_first = (int(h) - int(o) < int(o) - int(l)) if ticked else (h - o) < (o - l)
    return (o, h, l, c) if high_first else (o, l, h, c)


def path_segment(path, level) -> int:
    """The first segment of ``path`` (``k``: from point ``k`` to ``k + 1``) that reaches ``level``: where an entry
    filled inside the bar at ``level`` filled (§3.4). A level the path never reaches is on the last segment."""
    for k in range(3):
        a, b = path[k], path[k + 1]
        if (a <= level <= b) if a <= b else (b <= level <= a):
            return k
    return 2


def path_exit(side, path, seg, start, stop, target, high=None):
    """The first bracket level a position on ``side`` reaches along ``path`` from ``start`` on segment ``seg``
    (design 0036, §3.4): a level already passed at ``start`` fills there (the stop checked first, as a gap through
    a level fills at the open); else the points after ``start`` in the path's order, each extreme against its own
    level (a long's stop against the low, its target against the high; a short's the other way round) and the
    close against the level the last leg moves toward (the stop after the high, for a long), filling at the level.
    ``high`` is the index of the bar's high in ``path`` (1 or 2; by default the larger extreme). On any bar this is
    the walk along the path; testing each extreme against its own level also keeps ``tv_exit_fill``'s rule for a
    bar whose high is below its low. From the open (segment 0) the close never decides, and it is
    ``tv_exit_fill``. Returns (price, reason) or (None, 0.0)."""
    fill, why, _ = path_exit_at(side, path, seg, start, stop, target, high)
    return fill, why


def path_exit_at(side, path, seg, start, stop, target, high=None):
    """``path_exit`` with the point of ``path`` where the exit happens: (price, reason, k), ``k`` 0 at ``start``
    (a level already passed there) or the point after it that reaches the level; (None, 0.0, None) for none."""
    has_s, has_t = not (_isnan(stop) or math.isinf(stop)), not (_isnan(target) or math.isinf(target))
    if side > 0:
        if has_s and start <= stop:
            return start, STOP, 0
        if has_t and start >= target:
            return start, TARGET, 0
    else:
        if has_s and start >= stop:
            return start, STOP, 0
        if has_t and start <= target:
            return start, TARGET, 0
    if high is None:
        high = 1 if path[1] >= path[2] else 2
    for k in range(seg + 1, 4):
        b = path[k]
        if path_favourable(k, high, side):
            if has_t and ((b >= target) if side > 0 else (b <= target)):
                return target, TARGET, k
        elif has_s and ((b <= stop) if side > 0 else (b >= stop)):
            return stop, STOP, k
    return None, 0.0, None


def worst_exit_at(side, path, seg, start, stop, target, high=None):
    """``path_exit_at`` for the worst fill (design 0026, §3.3): when the path from ``start`` on reaches both levels, the
    stop fills first, whatever the order. A target already passed at ``start`` still fills there: the stop can't
    come before it."""
    fill, why, k = path_exit_at(side, path, seg, start, stop, target, high)
    if why == TARGET and k != 0:
        first = path_exit_at(side, path, seg, start, stop, NAN, high)
        if first[0] is not None:
            return first
    return fill, why, k


def path_favourable(k, high, side) -> bool:
    """Whether point ``k`` (1 to 3) of a path whose high is point ``high`` (1 or 2) is a favourable point for a
    position on ``side``: the target's extreme (a long's high, a short's low), or the close when the last leg
    moves away from the other extreme (in the position's favour)."""
    return ((k == high) if k < 3 else (high != 2)) == (side > 0)


def path_best(side, path, seg, start):
    """The most favourable price of ``path`` from ``start`` on segment ``seg`` on (§3.5): the highest for a long,
    the lowest for a short."""
    pts = (start,) + tuple(path[seg + 1:])
    return max(pts) if side > 0 else min(pts)


def cost_ticks(x, tick) -> float:
    """Design 0039, D9: a fill's float cost ``x`` (a price) in whole ticks of ``tick`` (``(p, q)``), rounded up
    once after 0002's snap (``level_to_ticks``); 0 when ``x`` isn't above 0."""
    return level_to_ticks(x, tick[0], tick[1], True) if x > 0.0 else 0.0


def percent_adverse(adv, off, fsum, r, tick, imp=0.0, checked=float) -> float:
    """Design 0039, §3.2: the adverse move per unit of a fill whose price before costs has absolute value ``r``
    (a price), with percent costs. Off a grid (``tick`` empty) ``adv + r * fsum``; on a grid (``tick`` the pair
    ``(p, q)``, ``adv`` whole ticks) ``adv`` plus the float part ``(off + r * fsum) + imp`` rounded up once
    (``cost_ticks``), in ticks, each step through ``checked`` (the broker's ±2^53 check; NaN beyond). ``off`` is
    the off-grid constant slippage plus half spread (``A_s + A_h``), ``imp`` 0021's impact before rounding.
    Shared by the broker and walk-forward's switch cost."""
    if not tick:
        return adv + r * fsum
    n = checked(cost_ticks((off + r * fsum) + imp, tick))
    if _isnan(n):
        return NAN
    return checked(int(adv) + int(n))


def series_adverse(adv, off, ser, fsum, r, tick, imp=0.0, checked=float) -> float:
    """Design 0039, §3.2 with cost series (phase 2): ``ser`` is ``k * (S + H)`` (the scaled absolute series and
    timetables, prices) and ``fsum`` ``(fs_c + fh_c) + k * (fs_s + fh_s)``. Off a grid ``(adv + ser) + r * fsum``;
    on a grid ``adv`` plus the float part ``((off + ser) + r * fsum) + imp`` rounded up once, in ticks."""
    if not tick:
        return (adv + ser) + r * fsum
    n = checked(cost_ticks(((off + ser) + r * fsum) + imp, tick))
    if _isnan(n):
        return NAN
    return checked(int(adv) + int(n))


def series_price(v, tick) -> float:
    """A tick-count series value as a price, ``(v * p) / q`` (a fractional count too; §3.2's ``price(v)``)."""
    return (v * tick[0]) / tick[1]


def broker_costs(params) -> dict:
    """A broker's cost params, read from its line: the point value ``pv``, ``adv`` (param 5: whole ticks on a
    grid), the commission's ``rate``, ``unit`` and ``order``, ``tick`` (the pair ``(p, q)``, or ``()`` off a
    grid), and design 0039's percent block, ``fs``, ``fh`` and ``off`` (``A_s + A_h``), 0 without one."""
    tick = tuple(int(x) for x in params[15:17])
    if len(tick) < 2 or not tick[1]:  # no pair, or `0 0` (a broker with a flag word off a grid)
        tick = ()
    fs = fh = off = 0.0
    if broker_percent_costs(params):
        at = broker_blocks(params)[FLAG_PERCENT_COSTS][0]
        fs, fh, a_s, a_h = (float(x) for x in params[at:at + 4])
        off = a_s + a_h
    return {"pv": float(params[3]), "adv": float(params[5]), "rate": float(params[6]), "unit": float(params[7]),
            "order": float(params[8]), "tick": tick, "fs": fs, "fh": fh, "off": off}


def roll_level(x, r, up, tick, checked=float):
    """A level in the contract a futures roll moves to (design 0038, §4.1 step 2): ``x * r``. On a tick grid (``tick`` =
    ``(p, q)``) ``x`` is a tick count, and the result goes back on the grid by direction (``up`` for a level reached by
    a rise), with 0002 D7's snap. ``checked`` counts a level beyond the grid (the broker's). The broker moves its
    levels with it, and a live futures strategy lists its orders with it before the roll fills."""
    if _isnan(x) or not tick:
        return x * r
    return checked(level_to_ticks(ticks_to_price(x, *tick) * r, *tick, up))


def roll_brackets(side, stop, target, move) -> tuple:
    """A position's ``(stop, target)`` after a roll, each rounded as a level of that side: ``move(x, up)`` is
    ``roll_level`` with the roll's factor and the grid."""
    return move(stop, Broker._stop_up(side)), move(target, Broker._target_up(side))


def roll_entry(side, limit, stop, move) -> tuple:
    """A resting entry's ``(limit, stop)`` after a roll (``move``: as in ``roll_brackets``). A stop-limit's limit takes
    its stop's rounding, so the rounding can't put it on the wrong side of the stop."""
    stop_limit = not _isnan(stop) and not _isnan(limit)
    return (move(limit, Broker._target_up(side) if stop_limit else Broker._stop_up(side)),
            move(stop, Broker._target_up(side)))


class Broker:
    """One position, TradingView fill rules. Each bar:

    1. at the open: fill a pending market entry (closing an opposite position
       first), else a pending market exit; else, when flat, check a resting
       limit entry intrabar (a gap through the limit fills at the open, a touch
       at the limit); else check the brackets intrabar. Brackets are placed at a
       close, so they are never active on the bar their entry filled;
    2. at the close: a market-on-close exit fills at the close; then update
       non-frozen levels, check the break-even trigger, read this bar's orders
       for the next bar, and mark equity to market.

    A resting limit entry works from the bar after it is placed until it fills
    or a new entry request replaces it. It is placed even while in a position
    (where a market entry request is ignored), and can fill only while flat,
    from the bar after the position closes: TradingView keeps an entry order
    that the pyramiding limit blocks. Limit entries need the "ignore" policy.

    A bar has at most one entry and two exits (design 0016): only a reversal
    at the open followed by a market-on-close of the new position at the close
    exits twice. The first exit of a bar goes in ``exit_price``,
    ``exit_reason``, ``trade_pnl`` (slot 1), a second in ``exit2_price``,
    ``exit2_reason``, ``exit2_pnl`` (slot 2), chosen by a per-step exit
    counter. Only a broker with the "reverse" policy and a market-on-close
    argument can exit twice; it has those three extra outputs (18), every other
    broker 15.

    The break-even trigger: once a bar trades beyond it (the low below it for a
    long, the high above it for a short; checked at each close from the fill
    bar on), the target moves to the entry price for the rest of the trade.

    A bar with a NaN open/high/low/close is skipped: no fills, no decisions,
    NaN equity, state kept.

    Entry orders (design 0036, phase 1, flag bit 7): a buy stop at ``S``
    fills at the open if the bar opens at or above ``S``, else at ``S`` if
    the high reaches it; a buy stop-limit ``(S, L)`` fills at the open if it
    opens between them, triggers on an open above ``L`` (then rests as a
    limit at ``L``, filling there if the low comes back), else fills at ``S``
    if the high reaches it (sells are the mirror image). Both rest like a
    limit (placed in a position, filled only while flat). A resting entry
    ages by one at each close with prices after the one that placed it, and
    is cancelled when its age reaches ``expire``; ``cancel`` cancels it at a
    close, before that close's request is placed.

    Percent costs (design 0039, phase 1, flag bit 8): every fill's adverse
    move per unit adds ``|price(raw)| * (fs + fh)`` (the constant
    ``slippage_pct`` and ``half_spread_pct`` as fractions) to ``adv``, with
    ``raw`` the fill's price before costs (D2). On a tick grid everything
    that isn't whole ticks (the percentages, the off-grid constants ``A_s``
    and ``A_h``, and design 0021's impact) is summed as a float and rounded up
    once to whole ticks (D9). Each slot's adverse move as charged, impact
    included, is an output, and with capacity each slot's impact per unit
    (a price, before the round-up), so ``res.costs()`` needs only the bars.

    Trade management (design 0036, phase 2, flag bit 9). With
    ``exits_on_fill_bar`` (D6) the brackets act from the entry's fill on, along
    TradingView's intrabar path (``tv_path``: open, the extreme nearer the
    open, the other extreme, close), at the levels decided with the entry and
    priced from the fill, as ``frozen`` places them; an entry at the open
    checks the whole bar, one filled inside it only the path after its fill.
    A trailing stop (D7) is the best price since the fill (``path_best`` on
    the fill bar, the bar's extreme after it) less the distance, recomputed at
    each close and never loosened; with an activation level it starts at the
    first close whose bar traded beyond that level. ``Breakeven(moves="stop")``
    (D8): once a bar trades beyond the trigger in the trade's favour (on the
    fill bar, the path after the fill), the stop is floored at the entry
    price plus the offset for the rest of the trade.

    Sizing (design 0036, phase 3, flag bit 14). The size may be a series, read
    at the decision close and kept with the order (D4): a value that is NaN,
    0, negative or infinite places no order. With sizing at the decision (D5,
    §3.6) the quantity itself is fixed at that close, priced at the close for
    a market entry and at its own level for a resting one (a stop-limit: the
    stop), each moved by the adverse costs known there; ``percent_of_equity``
    reads that close's equity. A lot, also read at the decision, rounds the
    quantity toward zero (``lot_units``), at the decision or, sized at the
    fill, after the size; a quantity of 0 lots places nothing. The volume cap
    and the initial margin still cut at the fill, as without it.

    Trade state (design 0036, phase 4, flag bit 15). A bar's step has two
    halves: ``_fill`` (everything up to the close's mark: the fills,
    financing, the account rules' checks) and ``_place`` (the levels, this
    close's orders, the outputs). With the bit the ``trade`` node calls
    ``fill``, the rules read the trade it returns (``TRADE_FIELDS``), and the
    broker node calls ``_place``; without it ``step`` calls both, in the same
    order. The bit adds state only the ``trade`` node reads: the bars since the
    entry's fill, the best and worst prices since it (§3.5), ``R`` per unit (the
    distance from the fill to the decision's stop priced from it, D9), and the
    stop, target and pending side last shown, which a bar with NaN prices
    repeats.

    Scaling (design 0036, phase 5, flag bit 16). An entry on the side of the
    position held adds to it (D13), up to ``pyramiding`` entries, at one
    average price, which is a float even on a tick grid; ``part()`` closes a
    fraction of it at the next open; and up to three target legs each close
    their part, the last what is left (D14). A bar has one exit slot more than
    there are legs (D15). The rest of a bar is walked event by event along its
    path (``_scaled_walk``): the stop, the nearest leg, the account level and
    the resting add, an exit first at one price.

    The worst fill (design 0026, D6, flag bit 5), a bound for a backtest only:
    every fill at the open (a market entry or exit, either leg of a reversal,
    0021's rest) and every triggered stop, an entry's too, has the bar's high
    (a buy) or low (a sell) as its price before costs, and a bar whose path
    reaches both the stop and the target fills the stop. Limits and targets
    keep their level (a stop-limit's price is never past its limit), and so do
    a market-on-close, a liquidation and a fill at an account rule's level.
    Which orders fill, and the volume
    they read, don't change.

    The delay (design 0026, D4, flag bit 6): the order args
    (``broker_order_args``) are the ones the rules gave ``d`` bars before,
    counting the bars with prices, and before the first of those no entry, no
    exit and no levels. Every other arg is this bar's. A split in between rescales the waiting prices as it
    does the pending ones.

    The arithmetic order (``gross = (qty * pv) * (px - avg)``, ``pnl = gross -
    commission``) is part of the specification: the Rust kernel mirrors it."""

    def __init__(self, params, overflow=None):
        (self.policy, self.size_mode, self.size_value, self.pv, capital, self.adv, self.c_rate, self.c_unit,
         self.c_order, self.stop_mode, self.target_mode, self.frozen, self.entry_type, self.be_mode,
         self.moc) = params[:15]
        flags = broker_flags(params)
        if flags & FLAG_RESERVED or flags & ~FLAG_KNOWN:
            raise ValueError(f"broker flag word {flags}: only bits 0 (capacity, design 0021), 1 (splits, design "
                             "0020), 2 (margin) and 3 (financing, design 0022), 4 (cash dividends, design 0020), 5 (worst "
                             "fill) and 6 (delay, design 0026), 7 "
                             "(entry orders, design 0036), 8 "
                             "(percent costs, design 0039), 9 (trade management, design 0036), 10 (cost series, "
                             "design 0039), 11 (account rules, design 0037), 12 (futures rolls, design 0038), 13 (funding "
                             "on a part-filled exit's rest, LUC-178), 14 (sizing, design 0036), 15 (trade state, design "
                             "0036) and 16 (scaling, design 0036) are supported")
        self.rest_funding = bool(flags & FLAG_REST_FUNDING)
        if self.rest_funding and not (flags & FLAG_CAPACITY and flags & FLAG_FINANCING):
            raise ValueError("broker flag bit 13 (funding on a part-filled exit's rest) needs capacity and financing")
        # design 0026: the worst fill, and the delay's line, the order args of the last `d` bars
        self.worst_fill = bool(flags & FLAG_WORST_FILL)
        self.delay, self.d_pos, self.d_at, self.line, self._late = 0, (), 0, [], None
        if flags & (FLAG_WORST_FILL | FLAG_DELAY) and flags & FLAG_ROLL:
            raise ValueError(STRESSED_ROLL)
        if flags & (FLAG_WORST_FILL | FLAG_DELAY) and flags & (FLAG_SIZING | FLAG_TRADE | FLAG_SCALING):
            raise ValueError(STRESSED_PLACEMENT)
        self.capacity = bool(flags & FLAG_CAPACITY)
        # design 0020, phase 3: the bar's split, read before anything else on the row (§6.3)
        self.split = bool(flags & FLAG_SPLIT)
        self.dividend = bool(flags & FLAG_DIVIDEND)  # phase 4: the bar's cash dividend, right after the split
        self.management = bool(flags & FLAG_MANAGEMENT)
        self.margin = bool(flags & FLAG_MARGIN)
        self.financing = bool(flags & FLAG_FINANCING)
        self.entry_orders = bool(flags & FLAG_ENTRY_ORDERS)
        self.pct = bool(flags & FLAG_PERCENT_COSTS)
        self.series = bool(flags & FLAG_COST_SERIES)
        self.costbits = self.pct or self.series
        self.blocks = broker_blocks(params)
        if flags:
            if len(params) != broker_param_count(params):
                raise ValueError(f"a broker with flag word {flags} has {broker_param_count(params)} params, "
                                 f"not {len(params)}")
            p, q = params[15:17]
            self.tick = (p, q) if q else ()  # 0 0: no tick grid
        else:
            self.tick = params[15:]
        if flags & FLAG_DELAY:
            d = float(params[self.blocks[FLAG_DELAY][0]])
            if not (1.0 <= d <= MAX_DELAY and d == math.floor(d)):
                raise ValueError(f"broker: invalid delay {d} (a whole number of bars from 1 to {MAX_DELAY})")
            self.delay, self.d_pos = int(d), broker_order_args(params)
            self.line = [[DELAY_EMPTY[j] for j in self._order_fields(flags)] for _ in range(self.delay)]
        if self.capacity:
            at = self.blocks[FLAG_CAPACITY][0]
            self.cap, self.k, self.open_from = (float(x) for x in params[at:at + 3])
        self.q_arg = self.blocks[FLAG_SPLIT][1] if self.split else -1
        # design 0020: the product of the splits since the last bar the broker stepped, which latched the open
        # reference volume a fill at the next open reads (design 0021, D2): that volume is in the shares before them
        self.ref_q = 1.0
        # design 0020, phase 4: the open trade's dividends so far (a short's below 0), added to its P&L when it closes;
        # and those paid since the last bar the broker stepped, which the account rules count in the day that bar
        # starts, as they count the open's fall in price
        self.d_arg = self.blocks[FLAG_DIVIDEND][1] if self.dividend else -1
        self.div = 0.0
        # design 0022: the margin block (initial, maintenance, initial and maintenance for shorts with NaN as
        # "the same as long", the liquidation fee as a fraction of notional, the deficit rule) and the financing
        # block (borrow and carry per year, funding per settlement, the settlement grid and the bar length, in µs)
        self.i_l = self.i_s = self.m_l = self.m_s = NAN
        if self.margin:
            at = self.blocks[FLAG_MARGIN][0]
            i, m, i_s, m_s, self.liq_fee, deficit = (float(x) for x in params[at:at + 6])
            self.c_i, self.c_m = i, m
            self.c_is = i if _isnan(i_s) else i_s
            self.c_ms = m if _isnan(m_s) else m_s
            # an explicit short constant wins for shorts over a series (the owner's decision on LUC-106)
            self.own_is, self.own_ms = not _isnan(i_s), not _isnan(m_s)
            self.forgive = deficit == 1.0
            # the rates read at the last close (constants until a series says otherwise)
            self.i_l, self.i_s, self.m_l, self.m_s = self.c_i, self.c_is, self.c_m, self.c_ms
        if self.financing:
            at = self.blocks[FLAG_FINANCING][0]
            self.b_rate, self.k_rate, self.f_rate, self.f_every, self.bar_us = (float(x) for x in params[at:at + 5])
        # design 0036: the stop type (0 none, 1 absolute, 2 in ticks) and `expire` (0: none)
        self.stop_type = self.expire = 0.0
        if self.entry_orders:
            at = self.blocks[FLAG_ENTRY_ORDERS][0]
            self.stop_type, self.expire = (float(x) for x in params[at:at + 2])
            if self.stop_type not in ((0.0, 1.0, 2.0) if self.tick else (0.0, 1.0)):
                raise ValueError(f"broker: invalid stop type {self.stop_type}")
            if not (self.expire == 0.0 or (1.0 <= self.expire <= MAX_EXPIRE and self.expire == math.floor(self.expire))):
                raise ValueError(f"broker: invalid expire {self.expire} (0 for none, else a whole number from 1 to 2^16)")
        # design 0039: the constant percents as fractions, summed once (§3.2's `fsum`), and the off-grid constant
        # slippage and half spread a tick grid rounds with them (D9)
        self.fsum = self.off = 0.0
        if self.pct:
            at = self.blocks[FLAG_PERCENT_COSTS][0]
            fs, fh, a_s, a_h = (float(x) for x in params[at:at + 4])
            if not (0.0 <= fs < 1.0 and 0.0 <= fh < 1.0):
                raise ValueError(f"broker: invalid percent costs {fs}, {fh} (fractions at least 0 and below 1)")
            if not (0.0 <= a_s < math.inf and 0.0 <= a_h < math.inf) or (not self.tick and (a_s or a_h)):
                raise ValueError(f"broker: invalid off-grid costs {a_s}, {a_h} (finite, at least 0, and only on a "
                                 "tick grid)")
            self.fsum, self.off = fs + fh, a_s + a_h
        # design 0036, phase 2: fill-bar brackets, the trail (the `stop` arg is then a distance) and its activation
        # level's mode, a breakeven that moves the stop and its offset's mode
        self.fill_bar = self.trail = self.be_stop = False
        self.act_mode = self.off_mode = 0.0
        if self.management:
            at = self.blocks[FLAG_MANAGEMENT][0]
            fb, tr, self.act_mode, bs, self.off_mode = (float(x) for x in params[at:at + 5])
            modes = (0.0, 1.0, 2.0, 3.0) if self.tick else (0.0, 1.0, 2.0)
            if (fb not in (0.0, 1.0) or tr not in (0.0, 1.0) or bs not in (0.0, 1.0)
                    or self.act_mode not in modes or self.off_mode not in modes
                    or (tr == 1.0 and self.stop_mode == 0.0) or (self.act_mode != 0.0 and tr == 0.0)
                    or (bs == 1.0 and self.be_mode == 0.0) or (self.off_mode != 0.0 and bs == 0.0)):
                raise ValueError(f"broker: invalid trade management block {params[at:at + 5]}")
            self.fill_bar, self.trail, self.be_stop = fb == 1.0, tr == 1.0, bs == 1.0
            if self.fill_bar and self.capacity and self.policy != 0.0:
                raise ValueError(FILL_BAR_REVERSE_CAPACITY)
        # design 0039, phase 2: the cost series block
        self.kinds = (0.0,) * 4
        self.k_scale, self.max_age = 1.0, 0.0
        if self.series:
            at, a0 = self.blocks[FLAG_COST_SERIES]
            self.k_scale, self.max_age = float(params[at]), float(params[at + 1])
            if not (0.0 <= self.k_scale < math.inf):
                raise ValueError(f"broker: invalid cost scale {self.k_scale} (finite, at least 0)")
            if not (self.max_age == 0.0 or (1.0 <= self.max_age <= MAX_AGE_LIMIT
                                              and self.max_age == math.floor(self.max_age))):
                raise ValueError(f"broker: invalid max_age {self.max_age} (0 for none, else a whole number from 1 "
                                 "to 2^32)")
            kinds = series_kinds(params)
            self.kinds = tuple(k for k, _ in kinds)
            self.tables = [None] * 4
            self.s_arg = [-1] * 4
            arg = a0
            for j, (k, tid) in enumerate(kinds):
                if k not in SERIES_KINDS or (k == 2.0 and (not self.tick or j >= 2)) or \
                        (k == SERIES_TIMETABLE) != (tid >= 0.0):
                    raise ValueError(f"broker: invalid cost series kind {k} (timetable {tid}) for field {j}")
                if k in (1.0, 2.0):
                    self.s_arg[j] = arg
                    arg += 1
                elif k == SERIES_TIMETABLE:
                    from .calendars import get_timetable
                    tt = get_timetable(tid)
                    if any(not (0.0 <= v < math.inf) or (j >= 2 and v >= 100.0) for v in tt.values):
                        raise ValueError(f"broker: timetable {tid}'s values out of range for field {j}")
                    self.tables[j] = tt
            self.t_arg = arg if SERIES_TIMETABLE in self.kinds else -1
            if self.max_age and not any(k in (1.0, 2.0) for k in self.kinds):
                raise ValueError("broker: max_age without a cost series")
            if not any(self.kinds):
                raise ValueError("broker: a cost-series block with no series or timetable")
        # per series field: the value latched at the last close with prices, whether one was ever valid, and the
        # closes with prices since (§3.3); per step, the values this bar's fills read (`v_bar`), and a
        # market-on-close's (`v_close`, a timetable with `bar=` read at the bar's end)
        self.latched, self.seen, self.ages = [NAN] * 4, [False] * 4, [0.0] * 4
        self.v_bar = self.v_close = self.v_fill = (0.0,) * 4
        self.fin = 0.0           # the open trade's financing so far (design 0022, D12)
        self.t_prev = NAN        # the last stepped bar's time
        self.g_skip = 0.0        # funding per unit on bars skipped since (a NaN price), charged on the next
        self.cum_funding = self.cum_borrow = self.cum_carry = 0.0
        # per step: the slot whose fill last brought a trade to 0, and whether a liquidation filled
        self.closed_slot = -1
        self.liquidated = False
        self.overflow = overflow
        if self.policy != 0.0 and self.entry_type != 0.0:
            raise ValueError(REVERSING_LIMIT)
        if self.policy != 0.0 and self.stop_type != 0.0:
            raise ValueError(REVERSING_STOP)
        self.n_out = broker_outputs(params)
        self.two_exits = broker_two_exits(params)
        names = broker_output_names(params)
        self.o_liq, self.o_maint, self.o_capped, self.o_clamped, self.o_forgiven = (
            (names.index(n) for n in MARGIN_OUTPUT_NAMES) if self.margin else (-1,) * 5)
        self.o_funding = names.index("funding") if self.financing else -1
        self.o_entry_stop = names.index("entry_stop") if self.entry_orders else -1
        self.o_adverse = names.index("entry_adverse") if self.costbits else -1
        self.o_impact = names.index("entry_impact") if self.costbits and self.capacity else -1
        self.o_cost = [names.index(n) if n in names else -1 for n in COST_VALUE_NAMES]
        self.o_held = names.index("cost_held") if self.series else -1
        self.exits = 0           # exits filled in the current step (0, 1 or 2): picks the slot
        # design 0021: a rest is pending (an exit filled in part or not at all); per step, the units filled so
        # far (`u`, shared by every fill of the bar) and whether an exit was due on this bar
        self.exiting = False
        self.u = 0.0
        self.due = False
        self.cash = capital
        self.qty = 0.0
        self.avg = NAN
        self.entry_comm = 0.0
        self.pend = 0.0          # side of the entry waiting for the next open (market) or resting (limit)
        self.pend_limit = NAN    # the resting entry's limit price; NaN for a market entry
        self.pend_trigger = NAN  # design 0036: the resting entry's stop level; NaN for a limit (or a triggered stop-limit)
        self.age = 0.0           # design 0036: closes with prices since the resting entry was placed
        self.pend_exit = False   # a market exit waiting for the next open
        self.pend_stop = NAN     # stop/target values read at the signal bar (frozen levels)
        self.pend_target = NAN
        self.stop = NAN          # active levels
        self.target = NAN
        self.pinned = False      # the break-even trigger fired: the target stays at the entry price
        # design 0036, phase 2: the most favourable price since the fill, whether the trail is on (it waits for its
        # activation level), the trail's distance decided with the entry (read when `frozen`), the breakeven floor
        self.best = NAN
        self.trail_on = False
        self.trail_d = NAN
        self.floor = NAN
        self.o_best = names.index("best_price") if self.management else -1
        # design 0037, phase 1: account rules (§5.1), and the bar's path, which they need on every bar
        self.acct = bool(flags & FLAG_ACCOUNT)
        self.o_acct = names.index("eval_state") if self.acct else -1
        self.realized = False  # a daily loss on closed trades only (`_init_account`)
        if self.acct:
            at, self.a_arg = self.blocks[FLAG_ACCOUNT]
            self._init_account([float(x) for x in params[at:at + BLOCK_PARAMS[FLAG_ACCOUNT]]], float(capital))
        # design 0038, phase 2: the roll block (§4.1): the roll's costs and fill mode, the args' first index
        self.roll = bool(flags & FLAG_ROLL)
        self.o_roll = names.index("roll_old_price") if self.roll else -1
        # the open trade's cash from its rolls: each roll's legs, adjustment and costs. With `basis="realized"` the
        # costs are in `entry_comm` instead: they are paid, and the rest is still the open trade's profit (0037, D3)
        self.roll_cash = 0.0
        self.rolls = 0.0         # the open trade's rolls so far
        self.expired = False     # an `_expire` bar closed the contract: no entry fills until the next one is held
        self.last_c = NAN        # the last stepped close (an expiry with no bar fills there, §3.3)
        self._fill_bar_roll = False
        self.rc_per_contract = False
        self.points = (NAN, NAN)  # per step: the initial and maintenance dollars in force before this close, as points
        if self.roll:
            at, self.r_arg = self.blocks[FLAG_ROLL]
            given, adv, rate, unit, order, fsum, off, mode, per_contract = (float(x) for x in params[at:at + 9])
            if given not in (0.0, 1.0) or mode not in (0.0, 1.0) or (mode == 1.0 and given == 0.0) \
                    or per_contract not in (0.0, 1.0) or (per_contract == 1.0 and not self.margin):
                raise ValueError(f"broker: invalid roll block {params[at:at + 9]} (roll_fill=\"spread\" needs "
                                 "roll_costs, W0242; per-contract margin needs margin)")
            self.rc_per_contract = per_contract == 1.0
            if not all(0.0 <= x < math.inf for x in (adv, rate, unit, order, off)) or not 0.0 <= fsum < 2.0 \
                    or (not self.tick and off):
                raise ValueError(f"broker: invalid roll costs {params[at:at + 8]}")
            if self.capacity or self.financing:
                raise ValueError("broker: a futures roll block with capacity or financing is not supported "
                                 "(design 0038, phase 2)")
            self.rc_given, self.rc_spread = given == 1.0, mode == 1.0
            self.rc = (adv, rate, unit, order, fsum, off)
        # design 0036, phase 3: whether the size is a series and whether the quantity is fixed at the decision; the
        # waiting entry's size, lot and decided quantity
        self.sizing = bool(flags & FLAG_SIZING)
        self.size_series = self.at_decision = False
        self.o_size = names.index("entry_size") if self.sizing else -1
        self.pend_size = self.pend_lot = self.pend_qty = NAN
        if self.sizing:
            at, self.z_arg = self.blocks[FLAG_SIZING]
            ser, dec = (float(x) for x in params[at:at + 2])
            if ser not in (0.0, 1.0) or dec not in (0.0, 1.0):
                raise ValueError(f"broker: invalid sizing block {params[at:at + 2]}")
            self.size_series, self.at_decision = ser == 1.0, dec == 1.0
        # design 0036, phase 4: the trade's running values (`best` is phase 2's), and what the bar's fills hand to its
        # orders
        self.trade = bool(flags & FLAG_TRADE)
        self.t_bars = self.t_worst = self.r_unit = self.t_stop = self.t_target = NAN
        self.t_pend = 0.0
        self.t_reason = 0.0      # per step: the reason of the bar's last exit fill (0: none)
        self.fill_args = broker_fill_args(params) if self.trade else []
        self._carry = None
        # design 0036, phase 5: the position's entry fills, its legs (the units each still closes, which have filled,
        # the second and third's levels, the fractions, from_entry ratios and lot decided with the entry), and the
        # units a pending `part()` exit closes with the lot they are rounded to
        self.scaling = bool(flags & FLAG_SCALING)
        self.pyramiding, self.legs, self.part = 1.0, 1, False
        self.leg_modes = (self.target_mode, 0.0, 0.0)
        self.entries, self.added = 0.0, False
        self.leg_qty, self.leg_done, self.leg_levels = [0.0] * 3, [False] * 3, [NAN] * 2
        self.pend_x, self.pend_levels, self.first = [NAN] * 2, [NAN] * 2, [NAN] * 4
        self.leg_lot = self.part_qty = self.part_lot = NAN
        if self.scaling:
            at, self.g_arg = self.blocks[FLAG_SCALING]
            pyr, part, legs, m2, m3 = block = tuple(float(x) for x in params[at:at + 5])
            modes = (1.0, 2.0, 3.0) if self.tick else (1.0, 2.0)
            if (not (1.0 <= pyr <= MAX_PYRAMIDING and pyr == math.floor(pyr)) or part not in (0.0, 1.0)
                    or legs not in (1.0, 2.0, 3.0) or (pyr == 1.0 and part == 0.0 and legs == 1.0)
                    or (m2 not in modes if legs > 1.0 else m2 != 0.0) or (m3 not in modes if legs > 2.0 else m3 != 0.0)
                    or (legs > 1.0 and (self.target_mode == 0.0 or (self.be_mode != 0.0 and not self.be_stop)))):
                raise ValueError(f"broker: invalid scaling block {block}")
            if self.capacity or self.margin:
                raise ValueError(f"broker: {SCALING_REFUSED}")
            self.pyramiding, self.part, self.legs = pyr, part == 1.0, int(legs)
            self.leg_modes = (self.target_mode, m2, m3)
            self.o_scale = names.index("entries")
            self.o_slot = names.index("exit_qty")
            self.slot_step = 5 if self.costbits else 4
        # what a bar asks of a plain broker, once: whether any of design 0036's phases 3 to 5 is on, whether the bar's
        # path is needed, and whether the best price since the fill is kept
        self.extended = self.sizing or self.trade or self.scaling
        self.walks = self.management or self.acct or self.trade or self.scaling
        self.tracks = self.management or self.trade

    def _price(self, px):
        return count_to_price(px, *self.tick) if self.tick else px

    def _avg_price(self):
        """The average price as a price: itself for a scaling broker, whose average is always one (design 0036, §3.7),
        else the tick count converted."""
        return self.avg if self.scaling else self._price(self.avg)

    def _avg_level(self, up):
        """The average price as a level (a breakeven floor, a target pinned at the entry): itself, but on a tick grid
        after a split, where it is a fraction of a tick (design 0020), back on the grid by direction."""
        if self.tick and (self.scaling or _fractional(self.avg)):
            return self._round_level(self._avg_price(), up)
        return self.avg

    # --- design 0020, phase 3: a split (§6.3) ------------------------------------------
    def _split_level(self, x, q, up):
        """A level held as a price (a tick count on a grid) in the shares after a split of ``q``: ``x / q``, and on a
        grid back on it by direction (``up`` for a level reached by a rise), with 0002 D7's snap."""
        if _isnan(x) or not self.tick:
            return x / q
        return self._round_level(self._price(x) / q, up)

    def _split_arg(self, v, mode, q, up):
        """A pending stop or target (the rules' raw argument, ``level()`` turns it into a price at the fill) after a
        split: an absolute price (mode 1) divided by ``q``, a tick count (mode 3) divided and re-rounded by
        direction, a ``from_entry`` ratio (mode 2) unchanged."""
        if mode == 1.0:
            return v / q
        if mode == 3.0:
            return self._split_level(v, q, up)
        return v

    def _split(self, q):
        """The bar's split, ``q`` new shares per old (not 1), before anything else on the row (design 0020, §6.3):
        the quantity is multiplied by ``q`` and every price-valued field divided by it. Cash, the entry's commission
        and so equity don't change. Levels on a tick grid go back on it by direction (0002 D7); the average price
        is not a level, so it stays exact (a fraction of a tick on a grid)."""
        self.qty = self.qty * q
        side = 1.0 if self.qty > 0.0 else -1.0  # read only while in a position
        if self.qty != 0.0:
            self.avg = self.avg / q
            self.stop = self._split_level(self.stop, q, self._stop_up(side))
            self.target = self._split_level(self.target, q, self._target_up(side))
            # design 0036, phase 2: the best price since the fill (it sets a trailing stop: rounded as the stop) and
            # the breakeven floor (a stop level); a trail's distance is a price (mode 1) or ticks (mode 3)
            self.best = self._split_level(self.best, q, self._stop_up(side))
            self.floor = self._split_level(self.floor, q, self._stop_up(side))
            if self.trail:
                self.trail_d = self._split_arg(self.trail_d, self.stop_mode, q, True)
        # the pending entry's levels: its side, else the position's
        ps = self.pend if self.pend != 0.0 else (side if self.qty != 0.0 else 1.0)
        self.pend_stop = self._split_arg(self.pend_stop, self.stop_mode, q, True if self.trail else self._stop_up(ps))
        self.pend_target = self._split_arg(self.pend_target, self.target_mode, q, self._target_up(ps))
        # a buy limit is reached by a fall; a stop-limit's takes its stop's rounding, as at a roll (`_rescale`), so
        # the rounding can't put it on the wrong side of the stop
        stop_limit = not _isnan(self.pend_trigger) and not _isnan(self.pend_limit)
        self.pend_limit = self._split_level(self.pend_limit, q, self._target_up(ps) if stop_limit else self._stop_up(ps))
        self.pend_trigger = self._split_level(self.pend_trigger, q, self._target_up(ps))  # a buy stop: by a rise
        if self.sizing:  # design 0036, phase 3: a quantity read or decided before the split is in the old shares
            if self.size_series and self.size_mode == 0.0:
                self.pend_size = self.pend_size * q
            self.pend_qty = lot_units(self.pend_qty * q, self.pend_lot)
        if self.scaling:
            self._split_scaling(q, side, ps)
        if self.trade and self.qty != 0.0:  # design 0036, phase 4: the trade's prices, rounded as the stop and target
            self.t_worst = self._split_level(self.t_worst, q, self._stop_up(side))
            self.r_unit = self.r_unit / q
            self.t_stop = self._split_level(self.t_stop, q, self._stop_up(side))
            self.t_target = self._split_level(self.t_target, q, self._target_up(side))
        if self.series:  # design 0039: a latched slippage or half spread is per unit (a price, or ticks rounded up)
            for j in range(2):
                if self.kinds[j] == 1.0:
                    self.latched[j] = self.latched[j] / q
                elif self.kinds[j] == 2.0:
                    self.latched[j] = self._split_level(self.latched[j], q, True)
        self.g_skip = self.g_skip / q  # design 0022: funding per unit, carried from skipped bars
        self.ref_q = self.ref_q * q
        if self.delay:
            self._split_line(q)

    # --- design 0026: the delay (§3.2) ------------------------------------------------------
    @staticmethod
    def _order_fields(flags) -> tuple:
        """The order args a broker has, as indices into ``DELAY_EMPTY`` (``broker_order_args``' order)."""
        return (tuple(range(6)) + ((6, 7) if flags & FLAG_ENTRY_ORDERS else ())
                + ((8, 9) if flags & FLAG_MANAGEMENT else ()))

    def _split_line(self, q) -> None:
        """The delay's waiting rows across a split, in the order their turns come. A row's levels are its own
        entry's (not one the policy will ignore), else those of the position held when its turn comes, as far as the
        orders ahead of it say: a market entry placed or waiting ahead (nor one ignored), else the position unless an
        exit is, else a resting entry, which fills only once flat."""
        resting = self.entry_type != 0.0 or self.stop_type != 0.0
        held = 0.0 if self.qty == 0.0 else (1.0 if self.qty > 0.0 else -1.0)
        rest = self.pend if self._rests() else 0.0
        if self.pend != 0.0 and rest == 0.0:
            held = self.pend
        elif self.pend_exit:
            held = 0.0
        for k in range(self.delay):
            row = self.line[(self.d_at + k) % self.delay]
            own = 0.0 if row[0] == 0.0 or _isnan(row[0]) else (1.0 if row[0] > 0.0 else -1.0)
            taken = own != 0.0 and (resting or held == 0.0 or self.policy == 1.0)
            side = own if taken else held or rest or 1.0
            # frozen levels are read with an entry only: this one's, should the position close before its turn
            self._split_row(row, q, side, own if self.frozen != 0.0 and own != 0.0 else side)
            if taken and not resting and held != own:
                held = own
                continue
            if own != 0.0 and resting:
                rest = own
            if not _isnan(row[1]) and row[1] != 0.0:
                held = 0.0

    def _split_row(self, row, q, side, bracket) -> None:
        """A waiting row of the delay across a split (design 0020, §6.3): its prices as ``_split`` rescales the
        pending ones, for a trade on ``side`` (its stop and target for one on ``bracket``)."""
        row[2] = self._split_arg(row[2], self.stop_mode, q, True if self.trail else self._stop_up(bracket))
        row[3] = self._split_arg(row[3], self.target_mode, q, self._target_up(bracket))
        stop_up, target_up = self._stop_up(side), self._target_up(side)
        # a stop-limit's limit takes its stop's rounding, as the pending one's (`_split`)
        stop_limit = self.stop_type != 0.0 and self.entry_type != 0.0
        behind = stop_limit and self._crossed(side, row[6], row[4])
        row[4] = self._split_arg(row[4], 3.0 if self.entry_type == 2.0 else self.entry_type, q,
                                 target_up if stop_limit else stop_up)
        row[5] = self._split_arg(row[5], self.be_mode, q, target_up if self.be_stop else stop_up)
        j = 6
        if self.entry_orders:
            row[6] = self._split_arg(row[6], 3.0 if self.stop_type == 2.0 else self.stop_type, q, target_up)
            if stop_limit and not behind and self._crossed(side, row[6], row[4]):  # only the stop's rounding did that
                row[4] = self._price(row[6]) if self.entry_type == 1.0 else row[6]
            j = 8
        if self.management:
            row[j] = self._split_arg(row[j], self.act_mode, q, target_up)
            row[j + 1] = self._split_arg(row[j + 1], self.off_mode, q, False)  # the floor rounds as a stop does

    def _crossed(self, side, stop_in, limit_in) -> bool:
        """Whether a stop-limit's limit is on the wrong side of its stop, as ``_place_rest`` compares them (prices)."""
        s_px = self._price(stop_in) if self.stop_type == 2.0 else stop_in
        l_px = self._price(limit_in) if self.entry_type == 2.0 else limit_in
        return l_px < s_px if side > 0.0 else l_px > s_px

    def _delayed(self, args) -> list:
        """The bar's args with the order args the rules gave ``delay`` bars before; keeps this bar's in the line. A
        row without prices leaves the line as it is: the broker places no order on one, so the orders waiting keep
        their turn for the bars with prices."""
        if any(_isnan(x) for x in args[:4]):
            return args
        args = list(args)
        waiting = self.line[self.d_at]
        self.line[self.d_at] = [args[p] for p in self.d_pos]
        self.d_at = (self.d_at + 1) % self.delay
        for p, v in zip(self.d_pos, waiting):
            args[p] = v
        return args

    # --- design 0026: the worst fill (§3.3) -------------------------------------------------
    def _worst(self, side, raw, h, l):
        """The price before costs of a fill at the open or at a stop (``side``: +1 a buy): the bar's high for a buy
        and its low for a sell with the worst fill, else ``raw``."""
        return raw if not self.worst_fill else (h if side > 0.0 else l)

    def _worst_rest(self, side, raw, h, l):
        """``_worst`` for a resting entry filled at ``raw``, after ``_rest_fill``: a stop's; a limit's price stays (a
        stop-limit its gap triggered is one), and a stop-limit's is never past its limit."""
        if not self.worst_fill or _isnan(self.pend_trigger):
            return raw
        px, lim = self._worst(side, raw, h, l), self.pend_limit
        if side > 0.0:
            return lim if px > lim else px
        return lim if px < lim else px

    def _pay_dividend(self, d):
        """The bar's cash dividend, ``d`` per share now trading (not 0), after its split and before anything else on the
        row (design 0020, phase 4): ``d`` times the position held into the bar, credited on a long and debited on a
        short. Levels are not moved."""
        if self.qty == 0.0:
            return
        money = (self.qty * self.pv) * d
        self.cash = self.cash + money
        self.div = self.div + money

    # --- design 0038, phase 2: a futures roll (§4.1) ---------------------------------------
    def _roll_level(self, x, r, up):
        """``roll_level`` on this broker's grid."""
        return roll_level(x, r, up, self.tick, self.overflow.checked if self.tick else float)

    def _roll_arg(self, v, mode, r, up):
        """A pending stop or target after a roll: an absolute price (mode 1) times ``r``, a tick count (mode 3)
        rescaled and re-rounded by direction, a ``from_entry`` ratio (mode 2) unchanged."""
        if mode == 1.0:
            return v * r
        if mode == 3.0:
            return self._roll_level(v, r, up)
        return v

    def _rescale(self, r, held):
        """§4.1 step 2: every price-valued field times ``r``, levels re-rounded by direction on a grid. With a
        position rolled (``held``), its average (not re-rounded: a fraction of a tick on a grid, as after a
        split), stop, target, best price and breakeven floor; a trail's distance is read as given (§9.1). Always,
        the pending entry's levels held as prices: a stop-limit's limit takes its stop's rounding, so the
        rounding can't put it on the wrong side of the stop."""
        def move(x, up):
            return self._roll_level(x, r, up)
        side = 1.0 if self.qty > 0.0 else -1.0
        if held:
            self.avg = self.avg * r
            self.stop, self.target = roll_brackets(side, self.stop, self.target, move)
            self.best = self._roll_level(self.best, r, self._stop_up(side))
            self.floor = self._roll_level(self.floor, r, self._stop_up(side))
            if self.trade:  # design 0036, phase 4
                self.t_worst = self._roll_level(self.t_worst, r, self._stop_up(side))
                self.r_unit = self.r_unit * r
                self.t_stop = self._roll_level(self.t_stop, r, self._stop_up(side))
                self.t_target = self._roll_level(self.t_target, r, self._target_up(side))
        ps = self.pend if self.pend != 0.0 else (side if self.qty != 0.0 else 1.0)
        if not self.trail:
            self.pend_stop = self._roll_arg(self.pend_stop, self.stop_mode, r, self._stop_up(ps))
        self.pend_target = self._roll_arg(self.pend_target, self.target_mode, r, self._target_up(ps))
        self.pend_limit, self.pend_trigger = roll_entry(ps, self.pend_limit, self.pend_trigger, move)
        for i in range(self.legs - 1):  # design 0036, phase 5: the second and third leg's levels, held and decided
            if held:
                self.leg_levels[i] = self._roll_level(self.leg_levels[i], r, self._target_up(side))
            self.pend_levels[i] = self._roll_arg(self.pend_levels[i], self.leg_modes[i + 1], r, self._target_up(ps))

    def _rc_adverse(self, raw):
        """The adverse move per unit of a roll leg at ``raw`` under ``roll_costs`` (in ticks on a grid)."""
        adv, _, _, _, fsum, off = self.rc
        checked = self.overflow.checked if self.tick else float
        return percent_adverse(adv, off, fsum, abs(self._price(raw)), self.tick, 0.0, checked)

    def _rc_comm(self, q, px):
        _, rate, unit, order, _, _ = self.rc
        a = abs(q)
        return ((a * self.pv) * abs(self._price(px))) * rate + a * unit + order

    def _adv_money(self, q, a):
        """The money ``|q|`` units pay for an adverse move of ``a`` per unit (ticks on a grid)."""
        weight = abs(q) * self.pv
        if not self.tick:
            return weight * a
        p, denom = self.tick
        return (weight * (int(a) * p)) / denom

    def _roll_legs(self, r, old_open, o, out) -> bool:
        """§4.1 steps 1 to 3: the old contract closed at its open, the levels rescaled, the same count bought (sold)
        at the new open. Cash gets each leg's P&L and costs, and ``u * pv * (avg * r - f)``, so equity at any
        price is what the real fills make it (§4.2). Returns False (nothing traded) when a ticked fill overflows."""
        side = 1.0 if self.qty > 0.0 else -1.0
        q = self.qty
        if self.rc_spread:  # §4.4: both legs at the opens, one `roll_costs` for the pair, on the new leg
            a_old, a_new = 0.0, self._rc_adverse(o)
        elif self.rc_given:
            a_old, a_new = self._rc_adverse(old_open), self._rc_adverse(o)
        else:
            a_old, a_new = self._adverse(old_open), self._adverse(o)
        f_old = self._fill_price(old_open, -side * a_old)
        f_new = self._fill_price(o, side * a_new)
        if self.tick and (_isnan(f_old) or _isnan(f_new)):
            return False
        if self.rc_spread:
            c_old, c_new = 0.0, self._rc_comm(q, f_new)
        elif self.rc_given:
            c_old, c_new = self._rc_comm(q, f_old), self._rc_comm(q, f_new)
        else:
            c_old, c_new = self._comm(q, f_old), self._comm(q, f_new)
        before = self.cash
        self.cash = self.cash + (self._money_move(q, f_old) - c_old)   # the old leg's P&L, realised
        self._rescale(r, True)
        self.cash = self.cash - self._money_move(q, f_new)              # u * pv * (avg * r - f)
        self.cash = self.cash - c_new
        moved = self.cash - before
        cost = (c_old + c_new) + (self._adv_money(q, a_old) + self._adv_money(q, a_new))
        if self.realized:
            moved = moved + cost
            self.entry_comm = self.entry_comm + cost
        self.roll_cash = self.roll_cash + moved
        self.rolls = self.rolls + 1.0
        at = self.o_roll
        out[at], out[at + 1], out[at + 2] = f_old, f_new, cost
        if self.scaling:
            out[-1] = q
        if self.acct:
            self._filled()
        return True

    def _roll_open(self, r, old_open, o, out) -> None:
        """§4.1 on a roll's fill bar, at the open: with a position, its stop, target and liquidation level checked
        against the old contract's open (step 0: a gap fills there, and nothing is rolled); a pending exit or
        reversal replaces the roll (the step's open closes the old contract at its open); else the two legs. The
        pending entry's levels are rescaled either way (with no factor, ``r`` is taken as 1: §3.4)."""
        no_factor = _isnan(r)
        r = 1.0 if no_factor else r
        if self.qty != 0.0 and _isnan(old_open) and not _isnan(self.last_c):
            self._close(self.last_c, EXPIRY, out)  # nothing to roll from (the old contract is gone): its last close
        roll = False
        if self.qty != 0.0 and not _isnan(old_open) and self.scaling and self.pend_exit and not _isnan(self.part_qty):
            # design 0036, phase 5: a part closes at the old contract's open; the rest rolls
            self.pend_exit = False
            self._exit_part(old_open, out)
        if self.qty != 0.0 and not _isnan(old_open):
            replaced = self.pend_exit or (self.pend != 0.0 and not self._rests() and not self._adds())
            if not replaced and self.scaling:
                roll = not self._scaled_gap(old_open, out)
            elif not replaced:
                side = 1.0 if self.qty > 0.0 else -1.0
                stop, is_liq = self.stop, False
                if self.margin:
                    stop, is_liq = self._with_level(side, self.stop)
                fill, why = tv_exit_fill(side, old_open, old_open, old_open, stop, self.target, bool(self.tick))
                if fill is not None:  # step 0: the old contract gapped through a level
                    if why == STOP and is_liq:
                        self._liquidate(fill, out, NAN)
                    else:
                        self._close(fill, why, out)
                    if self.acct:
                        self._post_fill(fill)
                else:
                    roll = True
        self._roll_rates(self._no_factor_ratio(o) if no_factor else r)
        if roll and self._roll_legs(r, old_open, o, out):
            self.expired = False
            if self.acct:  # D10: the roll is indivisible; its costs count, checked after both legs
                self._roll_check(o, out)
            return
        self._rescale(r, False)
        self.expired = False

    def _no_factor_ratio(self, o) -> float:
        """What a roll with no factor divides per-contract rates by (LUC-175): where a price is below 0, the size of
        the new contract's open ``o`` over the old one's last close, else 1, as when either is 0 or missing."""
        c = self.last_c
        if _isnan(o) or _isnan(c) or o == 0.0 or c == 0.0 or not (o < 0.0 or c < 0.0):
            return 1.0
        return abs(o / c)

    def _roll_rates(self, r) -> None:
        """Per-contract margin (D7, §4.3, as the owner decided on LUC-145): the rates read at the decision close
        are the old contract's (``dollars / (close · pv)`` at its own close), which step 0 used; from here, the new
        contract's open on, they are divided by ``r``, the ratio of the two decision closes, so they give the stated
        dollars on the new contract until the next close reads its own."""
        if self.margin and self.rc_per_contract and r != 1.0:
            if self.m_l < 0.0:  # the dollars themselves (`_rates`, LUC-177), the same on any contract
                return
            self.i_l, self.m_l = self.i_l / r, self.m_l / r
            self.i_s, self.m_s = self.i_s / r, self.m_s / r

    def _expire_open(self, o, out) -> None:
        """§3.3 / W0967: a position closed at this open (reason ``expiry``), and no entry until the chain holds the
        next contract: a market entry waiting for this open is dropped, a resting one stays."""
        if self.qty != 0.0:
            self.pend_exit = False
            if self._close(o, EXPIRY, out) and self.acct:
                self._post_fill(o)
        self.expired = True
        if self.pend != 0.0 and not self._rests():
            self.pend = 0.0

    def _roll_skipped(self, roll_r, old_open, o, expire, out) -> None:
        """A row without full prices on a roll or expiry bar: the contract changes all the same. An expiry with no
        bar of the old contract fills at its last close (§3.3); a roll whose new contract has an open but no
        high, low or close trades its legs at the opens, or, when a pending exit or reversal replaces it, closes
        the old contract at its open (a reversal opening at the new open). Account rules: the reversal's entry is cut
        to ``max_contracts`` and counts toward the day's trades here; the checks of the equity wait for the next row
        with prices. Where the position closed here and none is open, the equity is the cash, whatever the prices: there
        may be no later row to count the exit on."""
        if expire:
            if self.qty != 0.0 and not _isnan(self.last_c):
                self.pend_exit = False
                self._close(self.last_c, EXPIRY, out)
            self.expired = True
            if self.pend != 0.0 and not self._rests():
                self.pend = 0.0
        elif self._fill_bar_roll:
            if not _isnan(o):
                acct, self.acct = self.acct, False
                try:
                    self._roll_open(roll_r, old_open, o, out)
                    if self.qty != 0.0 and not _isnan(old_open) and (
                            self.pend_exit or (self.pend != 0.0 and not self._rests() and not self._adds())):
                        # a pending exit or reversal replaced the roll (§4.1): the old contract closes at its open
                        # here, as on a row with prices, and a reversal's new position opens at the new open; the
                        # old contract has no later row to close on, so waiting for one would book the carry
                        reverse = self.pend != 0.0 and not self._rests()
                        self.pend_exit = False
                        if self._close(old_open, REVERSE if reverse else EXIT, out) and reverse \
                                and self.qty == 0.0 and not self.expired:
                            self.acct = acct  # the entry's own rules need no price of this row but its open
                            if acct:  # not `min_days`: the row's day only starts on the next row with prices
                                days = self.tdays, self.filled_today
                            self._open(self.pend, o, out)
                            if acct:
                                self.tdays, self.filled_today = days
                                self._opened_today()
                                out[self.o_acct:self.o_acct + len(ACCOUNT_OUTPUT_NAMES)] = self._account_outputs(NAN)
                finally:
                    self.acct = acct
            else:
                self._rescale(1.0 if _isnan(roll_r) else roll_r, False)
                self.expired = False
        out[0], out[1], out[2] = self.qty, self.avg, self.cash
        if self.exits and self.qty == 0.0:
            out[3] = self.cash
        out[8], out[10], out[11], out[13] = self.pend, self.stop, self.target, self.pend_limit
        if self._fill_bar_roll or expire:  # the levels in force from here on: the new contract's, or none once closed
            if self.margin:
                out[self.o_liq] = self._liq_shown(NAN)
            if self.entry_orders:
                out[self.o_entry_stop] = self.pend_trigger
            if self.acct:
                out[self.o_acct + RULE_LEVEL] = self._rule_level()
            if self.management:
                out[self.o_best], out[self.o_best + 1] = self.best, self.floor

    def _roll_check(self, o, out) -> None:
        """Design 0037 after a roll's two legs (0038 §9.2): equity at the new open against the thresholds; a breach
        flattens the new leg at the same open."""
        if not self._armed():
            return
        equity = self._equity_at(o)
        self.a_low = min(self.a_low, equity)
        if self.a_trail == 2.0:
            self.peak = max(self.peak, equity)
        rule = self._reached(equity, True)
        if rule:
            self._breach(rule)
            if self._close(o, ACCOUNT_EXIT, out):
                self.a_fill = o
                self._post_fill(o)

    def _round_level(self, px, up):
        """A float level to ticks: ``up`` for a level reached by a rise (a buy
        stop, a sell limit), else down (``ticks.level_to_ticks``)."""
        if self.tick:
            return self.overflow.checked(level_to_ticks(px, *self.tick, up))
        return px

    def _level(self, mode, v, side, px, up):
        """The level an order's value ``v`` gives a position on ``side`` filled at ``px`` (None: at its average)."""
        if mode == 3.0:
            return v
        if mode == 1.0:
            return self._round_level(v, up)
        if mode == 2.0:
            p = self._price(px) if px is not None else self.avg if self.scaling else self._price(self.avg)
            # LUC-175's rule for `from_entry`: a fraction of the fill price's size, so below 0 the sign turns
            return self._round_level(p * (1.0 - side * v) if p < 0.0 else p * (1.0 + side * v), up)
        return NAN

    # --- design 0036, phase 2: the trail's and the breakeven floor's levels ---------------
    def _trail_level(self, best, d, side, ref):
        """A trailing stop ``d`` behind ``best`` (D7), on the grid the way a stop rounds: ``d`` a float price
        (stop mode 1), ``from_entry``'s fraction of ``ref``, the fill price or average (mode 2), or whole ticks
        (mode 3). A distance that is NaN, negative or infinite gives no level (NaN)."""
        if not (d >= 0.0 and d < math.inf) or _isnan(best):
            return NAN
        m, up = self.stop_mode, self._stop_up(side)
        if m == 3.0:
            return self.overflow.checked(int(best) - int(side * d))
        dist = d if m == 1.0 else abs(self._avg_price() if ref is None else self._price(ref)) * d
        return self._round_level(self._price(best) - side * dist, up)

    def _entry_stop(self, v, side, px, raw):
        """The stop a position filled at ``px`` (``raw`` before costs) starts with, from the decision's value ``v``:
        a trail's level behind ``raw``, the fill point on the bar's path where its best price starts (none while it
        waits for its activation level), else the bracket's, priced from ``px``."""
        if self.trail:
            return self._trail_level(raw, v, side, px) if self.act_mode == 0.0 else NAN
        return self._level(self.stop_mode, v, side, px, self._stop_up(side))

    def _floor_level(self, off, side):
        """The breakeven floor (D8): the entry price, plus ``off`` in the trade's favour (a float price, a
        fraction of the average, or whole ticks), on the grid the way a stop rounds; NaN for a NaN offset."""
        m = self.off_mode
        if m == 0.0:
            return self._avg_level(self._stop_up(side))
        if m == 3.0:
            return (NAN if not abs(off) < math.inf
                    else self.overflow.checked(int(self._avg_level(self._stop_up(side))) + int(side * off)))
        if m == 2.0:
            return self._level(2.0, off, side, None, self._stop_up(side))
        return self._round_level(self._avg_price() + side * off, self._stop_up(side))

    def _floored(self, side):
        """The stop floored at the breakeven floor (D8): never looser than it, once it is set."""
        return self._tighter(side, self.stop, self.floor)

    def _tighter(self, side, a, b):
        """The tighter of two stop levels for a position on ``side`` (the higher for a long); a NaN is no level."""
        if _isnan(a):
            return b
        if _isnan(b):
            return a
        return max(a, b) if side > 0.0 else min(a, b)

    def _trailed(self, side, d):
        """The stop after this close's ratchet (D7): the trail's level from ``best`` with distance ``d``, never
        looser than the stop in force; the stop unchanged while the trail waits for its activation level."""
        if not self.trail_on:
            return self.stop
        return self._tighter(side, self.stop, self._trail_level(self.best, d, side, None))

    # Which way each level rounds, for a position or entry on `side`: the way
    # price must move to reach it. A long's stop (a sell stop), break-even
    # trigger and entry limit (a buy limit) are reached by a fall; its target
    # (a sell limit) by a rise. A short's are the mirror image.
    @staticmethod
    def _stop_up(side):
        return side < 0.0

    @staticmethod
    def _target_up(side):
        return side > 0.0

    def _fill_price(self, raw, offset):
        if self.tick:
            if _isnan(offset):  # a cost beyond ±2^53 ticks (design 0039, already counted): no fill
                return NAN
            return self.overflow.checked(int(raw) + int(offset))
        return raw + offset

    def _money_move(self, q, px):
        weight = q * self.pv
        if not self.tick:
            return weight * (px - self.avg)
        if self.scaling:  # design 0036, §3.7: the average is a price
            return weight * (self._price(px) - self.avg)
        p, denom = self.tick
        if _fractional(self.avg):  # design 0020: a fractional average after a split
            return (weight * ((px - self.avg) * p)) / denom
        delta = int(px) - int(self.avg)
        # p and denom are at most 2^53 (W0210): round the integer product once, as the Rust broker does
        return (weight * (delta * p)) / denom

    def _comm(self, q, px):
        a = abs(q)  # LUC-175: a percent of the notional's size, so a cost at a negative price too
        return ((a * self.pv) * abs(self._price(px))) * self.c_rate + a * self.c_unit + self.c_order

    def _size(self, side, px, stop):
        """The quantity sized at the fill, from the size and the lot read at the decision (design 0036, D4, D5)."""
        size = self.pend_size if self.size_series else self.size_value
        # an add (design 0036, phase 5) takes a percentage of the equity marked at its own fill
        equity = self._equity_at(px) if self.scaling else self.cash
        return self._whole_lots(self._size_units(side, px, stop, size, equity), self.pend_lot)

    def _whole_lots(self, q, lot):
        """``q`` toward zero to whole contracts (design 0038, D7) and to whole lots (design 0036, §3.6: 0015 D8's
        rule); itself for a broker with neither."""
        if self.roll and not _isnan(q):  # design 0038, D7: whole contracts, rounded toward zero
            q = float(math.trunc(q)) if abs(q) < math.inf else q
        return lot_units(q, lot) if self.sizing and abs(q) < math.inf else q

    def _size_units(self, side, px, stop, size, equity):
        m = self.size_mode
        if m == 0.0:
            return side * size
        if m == 1.0 or m == 2.0:
            value = size if m == 1.0 else size * equity
            if m == 2.0 and equity <= 0.0 and not self.margin:
                # LUC-128: no equity to take a percentage of (the negative one flipped the side); with margin,
                # the initial-margin cut already refuses it, and counts it (design 0022, D8)
                return NAN
            denom = self._price(px) * self.pv
            # LUC-111: no size at a price at or below 0 (a negative one would flip the side), nor where the
            # division overflows (a subnormal price): NaN, no entry
            if not denom > 0.0:
                return NAN
            q = value / denom
            return side * q if abs(q) < math.inf else NAN
        # risk: a fixed amount lost if the stop is hit
        delta = (int(px) - int(stop)) if self.tick and not _isnan(stop) else px - stop
        dist = self._price(abs(delta)) * self.pv
        if not dist > 0.0:
            return NAN
        q = size / dist
        return side * q if abs(q) < math.inf else NAN  # LUC-111: a subnormal distance overflows: no entry

    # --- design 0036, phase 3: sizes and lots read at the decision close (D4, D5, §3.6) ----------
    def _sized(self, side, raw, stop_in, args, c, out):
        """This close's size for an entry on ``side`` that will fill near ``raw`` (its level, or the close for a
        market entry), as ``(size, lot, quantity)`` to keep with the order, or None when it places nothing: the
        size is NaN, 0, negative or infinite, or the lot isn't one (W0952), or the quantity rounds to 0 lots
        (W0953). The quantity is NaN when the fill sizes it."""
        size = args[self.z_arg] if self.size_series else self.size_value
        lot = args[self.z_arg + 1]
        bad_lot = not (_isnan(lot) or lot == 0.0) and lot_scale(lot) is None
        if bad_lot or (self.size_series and not 0.0 < size < math.inf):
            out[self.o_size + 1] = 1.0
            return None
        if not self.at_decision:
            return size, lot, NAN
        q = self._decided(side, raw, stop_in, size, args, c)
        if not 0.0 < side * q < math.inf:
            out[self.o_size + 1] = 1.0
            return None
        q = self._whole_lots(q, lot)
        if self.acct and not _isnan(q):  # design 0037, §9: the contract limit after the lot, toward zero to the lot
            q = self._whole_lots(self._contract_cut(q), lot)
        if _isnan(q):  # more lots than a double counts
            out[self.o_size + 1] = 1.0
            return None
        if q == 0.0:
            if not self._at_limit(side):
                self._zero_lots(out)
            return None
        return size, lot, q

    def _decided(self, side, raw, stop_in, size, args, c):
        """§3.6: the quantity at the decision close, before lots: the entry's price ``raw`` moved by the adverse costs
        known at this close (a cost series' value just latched; a timetable's at this bar), the equity marked at
        this close, and for ``risk()`` the stop priced from that price as the fill prices it."""
        if self.series:
            self.v_fill = self._field_values(args)
        px = self._fill_price(raw, side * self._adverse(raw))
        if self.tick and _isnan(px):
            return NAN
        stop = NAN
        if self.size_mode == 3.0:  # an add's risk is to the stop in force (design 0036, §3.7)
            stop = self.stop if self._adding(side) else self._entry_stop(stop_in, side, px, raw)
        equity = self._equity_at(c)
        if self.size_mode == 2.0 and not equity > 0.0:
            return NAN  # nothing to take a percentage of, with margin too: the order can't be sized
        return self._size_units(side, px, stop, size, equity)

    def _cut_lots(self, q, out):
        """An entry's quantity after a margin cut or a volume cap, toward zero to whole lots again (design 0036, §18):
        a venue doesn't fill part of a lot. Nothing left is an entry of 0 lots (W0953). Exits are never rounded."""
        if not self.sizing or q == 0.0:
            return q
        cut = self._whole_lots(q, self.pend_lot)
        if cut == 0.0:
            self._zero_lots(out)
        return cut

    def _zero_lots(self, out) -> None:
        """An entry whose quantity is 0 lots (W0953), or 0 whole contracts (design 0038, D7)."""
        out[self.o_size + 2] = 1.0
        if self.roll:
            out[self.o_roll + 3] = 1.0

    def _cash_short(self, q, fill, comm) -> bool:
        """D5: whether a buy sized at the decision costs more at its fill than the account's cash (W0954). Without
        margin, and not for contracts, which are margined and not paid for (a point value other than 1, or a
        futures chain)."""
        return (q > 0.0 and not self.margin and not self.roll and self.pv == 1.0
                and (q * self._price(fill) + (self.qty * self.avg if self.scaling and self.qty != 0.0 else 0.0)) + comm
                > self.cash)

    def _entry_size(self) -> float:
        """``entry_size``: the quantity decided for the entry waiting or resting now, NaN without one."""
        return self.pend_qty if self.at_decision and self.pend != 0.0 else NAN

    # --- design 0021: the volume cap and price impact (§3.1) ---------------------
    def _capped(self, r, W):
        """``sign(r) * min(|r|, max(0, B - u))`` with the budget ``B = cap * W``:
        0 when ``W`` is NaN, zero or negative (even with no cap, D3), +inf when
        ``W`` is +inf. ``r`` itself whenever it fits, so an uncapped fill is
        today's quantity bit for bit. Room of at most 2^-36 of what the bar has
        already filled is only the rounding of ``cap * W`` and ``u``: none."""
        if W > 0.0:
            budget = math.inf if W == math.inf else self.cap * W
        else:
            budget = 0.0
        room = budget - self.u
        if not room > 0.0:  # max(0, B - u), and a NaN (inf - inf) is no room
            return 0.0
        if abs(r) <= room:
            return r
        return 0.0 if room <= self.u * LEVEL_SNAP else math.copysign(room, r)

    def _impact(self, raw, W, u):
        """The impact of a fill that brings the bar's filled total to ``u``
        (D8): ``|price(raw)| * (k * sqrt(p))`` with the participation ``p = u / W``,
        0 for ``W = +inf`` and 1 for a forced fill with no usable volume (D3),
        or one whose ``u / W`` overflows (LUC-108); ``k = 0`` is no impact at
        all. On a tick grid, a whole number of ticks rounded up (against the trader)
        after 0002's snap: ``level_to_ticks(impact, p, q, up=True)``."""
        if self.k == 0.0:
            return 0.0  # no impact, whatever the volume (LUC-108)
        if W > 0.0 and W < math.inf:
            part = u / W
        elif W == math.inf:
            part = 0.0
        else:
            part = 1.0
        if not math.isfinite(part):
            part = 1.0  # a forced fill on a volume so small that u / W overflows: D3's floor, as with no volume
        # of |price(raw)|, so it is always a cost (0039 §3.7 with percent costs, LUC-175 without)
        impact = abs(self._price(raw)) * (self.k * math.sqrt(part))
        if self.tick and not self.costbits:
            return self.overflow.checked(level_to_ticks(impact, self.tick[0], self.tick[1], True))
        return impact  # with percent costs, a tick grid rounds it with them, once (design 0039, D9)

    def _impact_price(self, raw, side, imp):
        """(the fill, its adverse move per unit): ``raw + side * (adv + impact)``; on a tick grid in whole
        ticks, checked against ±2^53. With percent costs, ``adv`` is the fill's own adverse move (§3.2), and
        on a tick grid the impact rounds up with its float part."""
        if self.tick:
            if _isnan(imp):
                return NAN, NAN
            off = self._adverse(raw, imp) if self.costbits else int(self.adv) + int(imp)
            if _isnan(off):
                return NAN, NAN
            off = int(off)
            return self.overflow.checked(int(raw) + (off if side > 0.0 else -off)), float(off)
        off = self._adverse(raw) + imp
        return raw + side * off, off

    def _impact_money(self, q, imp):
        """The money ``|q|`` units paid in impact (``money_move``'s formula on a tick grid; with percent costs
        the impact before the grid's round-up, a price)."""
        weight = abs(q) * self.pv
        if not self.tick or self.costbits:
            return weight * imp
        p, denom = self.tick
        return (weight * (int(imp) * p)) / denom

    # --- design 0039: percent costs (§3.2) --------------------------------------------
    def _adverse(self, raw, imp=0.0):
        """The adverse move per unit of a fill at ``raw`` (its price before costs, D2): ``adv`` without percent
        costs (impact is then added apart). With them, off a grid ``adv + |raw| * fsum``; on a grid the float
        part ``(A_s + A_h) + |price(raw)| * fsum``, plus 0021's impact before rounding (``imp``), rounded up once
        to whole ticks after 0002's snap and added to ``adv``'s whole ticks, checked against ±2^53 (NaN
        beyond)."""
        if not self.costbits:
            return self.adv
        checked = self.overflow.checked if self.tick else float
        if not self.series:
            return percent_adverse(self.adv, self.off, self.fsum, abs(self._price(raw)), self.tick, imp, checked)
        s, h, fs, fh = self.v_fill
        k = self.k_scale
        return series_adverse(self.adv, self.off, k * (s + h), self.fsum + k * (fs + fh), abs(self._price(raw)),
                              self.tick, imp, checked)

    # --- design 0039, phase 2: costs as series and timetables (§3.3, §3.4) -----------------
    def _field_values(self, args, t_end=False):
        """(S, H, fs, fh) for this bar's fills: a series field's value latched at the last close (a price, a tick
        count converted, or a percent as a fraction), a timetable's at the bar's start (``t_end``: at its last
        instant, for a market-on-close with ``bar=``), 0 for a constant field (its value is a param)."""
        out = [0.0] * 4
        t = args[self.t_arg] if self.t_arg >= 0 else NAN
        for j, k in enumerate(self.kinds):
            if k == 0.0:
                continue
            if k == SERIES_TIMETABLE:
                tt = self.tables[j]
                v = tt.at(t + (tt.bar_us - 1.0)) if t_end and tt.bar_us else tt.at(t)
            else:
                v = self.latched[j]
                if k == 2.0:
                    v = series_price(v, self.tick)
            out[j] = v / 100.0 if j >= 2 else v
        return tuple(out)

    def _latch(self, args, out) -> None:
        """At each close with prices, after the bar's fills (§3.3): each series field latches a valid value
        (finite, at least 0, a percent below 100); an invalid one keeps the last valid value and ages it, and
        before any valid value nothing moves (warm-up)."""
        held = 0
        for j, k in enumerate(self.kinds):
            if k not in (1.0, 2.0):
                continue
            v = args[self.s_arg[j]]
            if 0.0 <= v < math.inf and (j < 2 or v < 100.0):
                self.latched[j], self.seen[j], self.ages[j] = v, True, 0.0
            elif self.seen[j]:
                self.ages[j] = self.ages[j] + 1.0
                held += 1
        out[self.o_held] = float(held)

    def _cost_refused(self, out) -> bool:
        """Whether this close's entry is refused (D4): a series field has had no valid value yet (W0971), or a
        latched value is older than ``max_age`` (W0972); counted."""
        series = [j for j, k in enumerate(self.kinds) if k in (1.0, 2.0)]
        if any(not self.seen[j] for j in series):
            out[self.o_held + 1] = 1.0
            return True
        if self._stale():
            out[self.o_held + 2] = 1.0
            return True
        return False

    def _stale(self) -> bool:
        """Whether a series field's latched value is older than ``max_age`` (D4)."""
        return bool(self.max_age) and any(self.ages[j] > self.max_age for j, k in enumerate(self.kinds)
                                          if k in (1.0, 2.0))

    def _w(self, W, forced=False):
        """The extra arguments of ``_open`` / ``_close`` for a capacity broker (the reference volume, forced);
        none otherwise, so a broker without capacity calls them exactly as before design 0021."""
        if not self.capacity:
            return ()
        return (W, True) if forced else (W,)

    # --- design 0022: margin and financing ------------------------------------------
    def _margin_cut(self, q, px, out):
        """D3 / §3.3: the entry needs ``E - commission >= i * |q| * px`` at the
        price before impact ``px``, with ``E`` the equity just before it (the
        account is flat here, so its cash) and ``i`` the initial rate read at
        the decision close. A larger entry is cut to ``q_max = (E - per_order) /
        (px * (i + rate) + unit)``; the cut is counted (W0914) unless the request
        fit before its commission. An entry on an equity at or below 0 places
        nothing and is counted, and so does one at a price at or below 0 (or
        whose notional underflows to 0), where no initial margin is defined."""
        i = self.i_l if q > 0.0 else self.i_s
        E = self.cash
        notional = self._price(px) * self.pv
        if not E > 0.0:  # an entry on an equity at or below 0 places nothing, whatever its size: counted
            out[self.o_capped] = 1.0
            return 0.0
        if q == 0.0:
            return q
        # LUC-177: below 0, the initial margin is dollars per contract, whatever the price
        denom = (notional * (i + self.c_rate) if not i < 0.0 else notional * self.c_rate - i * self.pv) + self.c_unit
        if not (notional > 0.0 and denom > 0.0):
            # no initial margin is defined at a price at or below 0 (or a notional that underflows to 0): nothing
            # placed, counted
            out[self.o_capped] = 1.0
            return 0.0
        q_max = (E - self.c_order) / denom
        if i < 0.0:  # the dollars were read back from a rate, so exactly the stated ones can come out a few ulps short
            q_max *= 1.0 + POINTS_SNAP
        if not q_max > 0.0:
            q_max = 0.0
        if abs(q) <= q_max:
            return q
        if (i * (abs(q) * notional) if not i < 0.0 else -i * (abs(q) * self.pv)) > E:  # not only the commission's room
            out[self.o_capped] = 1.0
        return math.copysign(q_max, q)

    def _liq_level(self, m_l, m_s, below=False):
        """§3.2 step 2: the price at which equity meets the maintenance
        requirement, with the position, average and cash now. A long's level
        ``(u * avg - cash) / (u * (1 - m))`` (none when at most
        ``NO_LONG_LEVEL`` times its average price: a fully funded long, whose
        exact level is 0 or below, can come out a few ulps above 0, which a tick
        grid would round up to a whole tick), a short's
        ``(cash + s * avg) / (s * (1 + m))``, or with ``below`` over ``s * (1 - m)`` when that is below 0, where
        the requirement is on the value's size (LUC-175); on a tick grid rounded against the
        trader (up for a long, down for a short). NaN: no level, also when the
        divisor isn't above 0 (a subnormal position rounds it to 0)."""
        if self.qty == 0.0:
            return NAN
        avg = self._price(self.avg)
        if (m_l if self.qty > 0.0 else m_s) < 0.0:  # LUC-177: dollars per contract
            level = self._points_level(m_l, m_s)
            if self.qty > 0.0 and not level > NO_LONG_LEVEL * avg:
                return NAN
        elif self.qty > 0.0:
            w = self.qty * self.pv
            d = w * (1.0 - m_l)
            if not d > 0.0:  # a subnormal position (times its point value) can round the divisor to 0: no level
                return NAN
            level = (w * avg - self.cash) / d
            if not level > NO_LONG_LEVEL * avg:  # before the grid: a rounding residue isn't a level
                return NAN
        else:
            w = -self.qty * self.pv
            have = self.cash + w * avg
            d = w * ((1.0 - m_s) if below and have < 0.0 else (1.0 + m_s))
            if not d > 0.0:
                return NAN
            level = have / d
        if not (level > -math.inf and level < math.inf):
            return NAN
        if self.tick:
            up = self.qty > 0.0
            n = level_to_ticks(level, self.tick[0], self.tick[1], up)
            if _isnan(n) or abs(n) > MAX_TICKS:  # beyond the grid: a long's level is always reached, a short's never
                return float(MAX_TICKS) if up and not _isnan(n) else NAN
            return n
        return level

    def _points_level(self, m_l, m_s):
        """The price at which equity meets a maintenance in dollars per contract, ``D`` points of price (``-m``,
        ``_rates``): ``avg + D - cash / u`` for a long, ``avg + cash / s - D`` for a short (LUC-177)."""
        avg = self._price(self.avg)
        if self.qty > 0.0:
            w = self.qty * self.pv
            return avg - m_l - self.cash / w if w > 0.0 else NAN
        w = -self.qty * self.pv
        return avg + self.cash / w + m_s if w > 0.0 else NAN

    def _liq_shown(self, c):
        """``liq_price``: ``_liq_level``, a short's below 0 on the value's size only where a price in use, the close
        ``c`` or the average, is below 0: above 0 the column keeps its old bits, though charges can leave an account
        with a level below 0 there (it is past it either way)."""
        return self._liq_level(self.m_l, self.m_s, self._price(c) < 0.0 or self._price(self.avg) < 0.0)

    def _liq_check(self, m_l, m_s):
        """The level the price is checked against: ``_liq_level``'s, or for a long whose level is at or below 0,
        which ``liq_price`` doesn't show, ``(u * avg - cash) / (u * (1 + m))``: there the requirement is on the
        value's size (LUC-175). A fully funded long's is 0, a rounding residue on either side included. NaN: no
        level."""
        if not self.qty > 0.0:
            return self._liq_level(m_l, m_s, True)
        avg = self._price(self.avg)
        w = self.qty * self.pv
        if m_l < 0.0:  # LUC-177: dollars per contract
            level = self._points_level(m_l, m_s)
            if level > max(NO_LONG_LEVEL * avg, 0.0):
                return self._liq_level(m_l, m_s)
        else:
            owed = w * avg - self.cash
            if _isnan(owed):
                return NAN
            d = w * (1.0 - m_l)
            if d > 0.0 and owed / d > max(NO_LONG_LEVEL * avg, 0.0):
                return self._liq_level(m_l, m_s)
            if owed > -NO_LONG_LEVEL * abs(w * avg):
                owed = 0.0
            d = w * (1.0 + m_l)
            if not d > 0.0:
                return NAN
            level = owed / d
        if not level > -math.inf:
            return NAN
        if self.tick:
            n = level_to_ticks(level, self.tick[0], self.tick[1], True)
            return NAN if _isnan(n) or abs(n) > MAX_TICKS else n
        return level

    def _rates(self, i_series, m_series, out, c=NAN):
        """The margin rates read at this close (§3.1, as the owner decided on LUC-106). For each side, a series
        value applies where it is given and not NaN, except that an explicit ``initial_short`` /
        ``maintenance_short`` wins for shorts; otherwise the side's constant. A series value out of range
        (``initial`` below 1e-6, ``maintenance`` negative, at or above 1 - 1e-6, or above the side's
        initial) is treated as missing on that bar (the side's constant applies) and counted (W0916). If a
        valid initial from a series is below the side's constant maintenance, the constant initial applies too,
        so the pair always satisfies ``0 <= maintenance <= initial`` and ``maintenance < 1``.

        With ``Margin.per_contract`` the series is dollars over the close ``c``'s value. Where the dollars are at
        least what the contract is worth, no rate below 1 gives them, so both margins are kept as the dollars themselves
        (LUC-177): minus their points of price, ``-(dollars / point value)``, for both sides (a rate is never below 0).
        At a close of 0, which no rate can be read from, they are the points in force before it."""
        bad = False
        if self.roll and self.rc_per_contract:  # LUC-175: dollars over a negative close are still those dollars
            i_series, m_series = abs(i_series), abs(m_series)
            if m_series > MAX_MAINTENANCE:
                px = abs(self._price(c))
                i, m = i_series * px, m_series * px
                if not i < math.inf:
                    i, m = self.points
                if 0.0 < m <= i < math.inf:
                    self.i_l = self.i_s = -i
                    self.m_l = self.m_s = -m
                    return
        rates = []
        for ci, cm, own_i, own_m in ((self.c_i, self.c_m, False, False),
                                     (self.c_is, self.c_ms, self.own_is, self.own_ms)):
            i, m = ci, cm
            if not own_i and not _isnan(i_series):
                if i_series >= MIN_INITIAL:
                    i = i_series
                else:
                    bad = True
            if not own_m and not _isnan(m_series):
                if m_series >= 0.0 and m_series <= MAX_MAINTENANCE and m_series <= i:
                    m = m_series
                else:
                    bad = True
            if m > i:  # a series initial below the constant maintenance: that initial is out of range too
                i, bad = ci, True
            rates += [i, m]
        self.i_l, self.m_l, self.i_s, self.m_s = rates
        if bad:
            out[self.o_clamped] = 1.0

    def _settlements(self, t) -> int:
        """Constant funding's settlements visible on the bar at ``t`` and not on the last stepped bar
        (0023's rule, ``t + bar >= known_at``, on a UTC grid of ``funding_every``), in integer microseconds."""
        every, bar = int(self.f_every), int(self.bar_us)
        end = int(t) + bar
        start = int(self.t_prev) + bar if not _isnan(self.t_prev) else int(t)
        if end <= start:
            return 0
        return end // every - start // every

    def _financing(self, t, u_open, c, borrow_in, funding_in, out):
        """§3.2 step 4: funding on the position after the open's fills, borrow and carry on the position held
        now for the time since the last stepped bar, each rounded once, taken from cash in that order."""
        g = (0.0 if _isnan(funding_in) else funding_in) + self.g_skip
        if self.f_rate != 0.0 and self.f_every > 0.0:
            g = g + (self.f_rate * self._settlements(t)) * abs(self._price(c))  # LUC-175: longs pay a positive rate
        funding = (u_open * self.pv) * g if u_open != 0.0 else 0.0
        borrow = carry = 0.0
        if self.qty != 0.0 and not _isnan(self.t_prev):
            dt = t - self.t_prev
            notional = (self.qty * self.pv) * self._price(c)
            if self.qty < 0.0:
                b = self.b_rate if _isnan(borrow_in) else borrow_in / 100.0
                borrow = ((b * dt) / YEAR_US_BROKER) * abs(notional)  # LUC-175: always a cost
            elif self.k_rate != 0.0:
                equity = self.cash + self._money_move(self.qty, c)
                owed = notional - equity
                carry = ((self.k_rate * dt) / YEAR_US_BROKER) * owed if owed > 0.0 else 0.0
        self.cash = self.cash - funding
        self.cash = self.cash - borrow
        self.cash = self.cash - carry
        self.cum_funding = self.cum_funding + funding
        self.cum_borrow = self.cum_borrow + borrow
        self.cum_carry = self.cum_carry + carry
        if self.qty != 0.0:  # the open trade's: it holds the position after the open (or opened since)
            self.fin = self.fin + funding + borrow + carry
        elif funding != 0.0 and self.closed_slot >= 0:  # the trade that held it closed in this bar: its last slot
            shown = self.closed_slot == 5 or self.two_exits  # (`_close`)
            if shown:
                out[self.closed_slot + 2] = out[self.closed_slot + 2] - funding
            if self.liquidated and self.margin and self.forgive and self.cash < 0.0:
                out[self.o_forgiven] = out[self.o_forgiven] - self.cash
                if shown:
                    out[self.closed_slot + 2] = out[self.closed_slot + 2] - self.cash
                self.cash = 0.0
        self.t_prev = t
        self.g_skip = 0.0

    def _request(self, side, raw):
        """The entry's price before impact (``raw ± a``, ``a`` its adverse move), whether it is
        valid, the stop a ``risk()`` size reads, the requested quantity
        (D10: sized from the price without impact), and ``a``."""
        a = self._adverse(raw)
        px = self._fill_price(raw, side * a)
        valid = not (self.tick and _isnan(px))
        stop = NAN
        if valid and self.size_mode == 3.0:  # an add's risk is to the stop in force (design 0036, §3.7)
            stop = self.stop if self.scaling and self.qty != 0.0 else self._entry_stop(self.pend_stop, side, px, raw)
        q = (self.pend_qty if self.at_decision else self._size(side, px, stop)) if valid else NAN
        return px, valid, stop, q, a

    def _open(self, side, raw, out, W=NAN):
        """Fill the pending entry at ``raw`` (before costs). A capacity broker
        fills what the budget of ``W`` allows and cancels the rest (D4)."""
        px, valid, stop, q, adverse = self._request(side, raw)
        if self.acct and valid:  # design 0037, D7: the contract limit, then margin, then capacity
            q = self._contract_cut(q)
            if self.roll and not _isnan(q):  # design 0038, D7: the cut rounds toward zero, to whole contracts
                q = float(math.trunc(q))
            if self.sizing:  # design 0036, phase 3: and to whole lots
                q = lot_units(q, self.pend_lot)
        if self.sizing and q == 0.0 and not self._at_limit(side):
            self._zero_lots(out)
        if self.margin and valid and not _isnan(q):
            q = self._margin_cut(q, px, out)  # design 0022, §3.3: after the size, before the volume cap
            if self.roll:  # design 0038, D7: the cut rounds toward zero, to whole contracts
                q = float(math.trunc(q))
            q = self._cut_lots(q, out)
        if self.roll and valid and q == 0.0 and not self._at_limit(side):
            out[self.o_roll + 3] = 1.0  # design 0038, D7: a size that rounds to 0 contracts places nothing
        if self.capacity and valid:
            out[18] = q
        fill = px
        if not _isnan(q) and q != 0.0 and self.capacity:
            q = self._cut_lots(self._capped(q, W), out)
            if q != 0.0:
                u = self.u + abs(q)
                imp = self._impact(raw, W, u)
                fill, adverse = self._impact_price(raw, side, imp)
                if self.tick and _isnan(fill):
                    q = 0.0
                else:
                    self.u = u
                    out[21] = out[21] + self._impact_money(q, imp)
        if not _isnan(q) and q != 0.0:
            comm = self._comm(q, fill)
            if self.at_decision and self._cash_short(q, fill, comm):
                out[self.o_size + 3] = 1.0
            self.cash = self.cash - comm
            if self.scaling:
                out[self.o_scale + 1] = float(self.exits)
                if self.qty != 0.0:
                    self._added(q, fill, comm, adverse, out)
                    self.pend, self.pend_limit, self.pend_trigger = 0.0, NAN, NAN
                    return
            self.qty, self.avg, self.entry_comm = q, (self._price(fill) if self.scaling else fill), comm
            self.roll_cash, self.rolls = 0.0, 0.0
            self.pinned = False
            if self.acct:  # design 0037, D6: an entry fill counts toward the day's trades and trading days
                self.trades = self.trades + 1.0
                self._filled()
            if self.management:  # design 0036, phase 2: the trade's own state starts at its fill
                self.best, self.floor, self.trail_d = NAN, NAN, self.pend_stop
                self.trail_on = self.trail and self.act_mode == 0.0
            if self.trade:  # design 0036, phase 4
                self.best = self.t_worst = self.t_stop = self.t_target = NAN
                self.t_bars, self.r_unit = -1.0, self._initial_r(side, fill, raw)
            if self.frozen != 0.0 or self.fill_bar:
                # brackets from_entry are relative to the fill price, impact included (D10); with fill-bar brackets
                # (design 0036, D6) they act from the fill on at these levels, re-read at the close unless frozen
                if self.trail:  # a trail from the fill point (D7, §3.5): on the fill bar's path only, once on
                    self.stop = (self._trail_level(raw, self.pend_stop, side, fill)
                                 if self.fill_bar and self.trail_on else NAN)
                else:
                    self.stop = (stop if self.size_mode == 3.0 and fill == px
                                 else self._level(self.stop_mode, self.pend_stop, side, fill, self._stop_up(side)))
                self.target = self._level(self.target_mode, self.pend_target, side, fill, self._target_up(side))
            if self.scaling:
                # design 0036, phase 5: the first entry of a position
                self.entries, self.leg_done = 1.0, [False] * 3
                self.first = [self.pend_stop, self.pend_target, *self.pend_levels]
                self._size_legs(out)
                for i in range(self.legs - 1):
                    self.leg_levels[i] = (self._level(self.leg_modes[i + 1], self.pend_levels[i], side, fill,
                                                      self._target_up(side))
                                          if self.frozen != 0.0 or self.fill_bar else NAN)
            out[4], out[12] = fill, q
            if self.costbits:
                out[self.o_adverse] = adverse
            if self.o_impact >= 0:
                out[self.o_impact] = imp
        self.pend, self.pend_limit, self.pend_trigger = 0.0, NAN, NAN

    def _slot(self) -> int:
        """The output index of the next exit slot (its price; then its reason and P&L), -1 when the broker has none
        left."""
        if self.exits == 0:
            return 5
        if self.exits == 1 or not self.scaling:
            return 15
        return self.o_slot + 2 + (self.exits - 2) * self.slot_step if self.exits <= self.legs else -1

    def _close(self, px, reason, out, W=NAN, forced=False, units=math.inf):
        """Close the position at ``px`` (before costs). A capacity broker
        closes what the budget of ``W`` allows (all of it when ``forced``: a
        delisting, D7) and keeps the rest (D5). Returns False only when a
        ticked fill price overflows (nothing happens, as without capacity);
        an exit capped to nothing returns True, writes only its reason and a
        quantity of 0 in its slot (no price, P&L or commission), and the rest
        carries. ``units`` closes only so many (design 0036, D14: a part or a
        leg), the brackets staying in force on the rest."""
        side = 1.0 if self.qty > 0.0 else -1.0
        q = -self.qty if abs(self.qty) - units <= CRUMB * abs(self.qty) else -side * units
        if self.capacity:
            if not forced:
                q = self._capped(q, W)
                if abs(q) >= abs(self.qty) * (1.0 - LEVEL_SNAP):
                    q = -self.qty  # what the cap would leave is only the rounding of the fills before: a full close
            if q == 0.0:  # due, but nothing fills: the reason and a 0 quantity mark the slot, no price or P&L
                self.due = True
                slot = 5 if self.exits == 0 else 15
                out[slot + 1] = reason
                out[19 if slot == 5 else 20] = 0.0
                self.exits += 1
                return True
            u = self.u + abs(q)
            imp = self._impact(px, W, u)
            px, adverse = self._impact_price(px, -side, imp)
        else:
            adverse = self._adverse(px)
            px = self._fill_price(px, -side * adverse)
        if self.tick and _isnan(px):
            return False
        left = 0.0 if q == -self.qty else self.qty + q  # a full close is flat, an infinite position too
        if self.capacity:
            # an exit that leaves part of the position starts a rest (a full close, e.g. a reversal's, does not)
            self.u, self.due = u, self.due or left != 0.0
            out[21] = out[21] + self._impact_money(q, imp)
        gross = self._money_move(-q, px)
        pnl = gross - self._comm(q, px)
        if reason == LIQUIDATION:  # design 0022, D6: the fee, a fraction of the fill's notional
            pnl = pnl - self.liq_fee * ((abs(q) * self.pv) * abs(self._price(px)))
        self.cash = self.cash + pnl
        slot = self._slot()  # the first empty slot (design 0016, §3.1; design 0036, D15)
        # the entry commission is subtracted in the slot of the fill that brings the position to 0 (0021, §3.3),
        # and so is the trade's financing (design 0022, §3.2 step 2)
        if left == 0.0:
            closing = pnl - self.entry_comm
            if self.financing:
                closing = closing - self.fin
                self.fin = 0.0
            if self.roll:  # design 0038, §4.2: the trade's P&L carries its rolls' legs and costs
                closing = closing + self.roll_cash
                self.roll_cash = 0.0
            if self.dividend:  # design 0020, phase 4: and its dividends
                closing = closing + self.div
                self.div = 0.0
            self.closed_slot = slot
        elif self.scaling:
            part = abs(q) / abs(self.qty)
            if self.roll:  # design 0036, phase 5: the part's share of what the rolls so far made
                share = self.roll_cash * part
                pnl = pnl + share
                self.roll_cash = self.roll_cash - share
            if self.dividend:  # and of the dividends paid so far (design 0020, phase 4)
                share = self.div * part
                pnl = pnl + share
                self.div = self.div - share
        elif self.dividend:  # an exit cut by the volume cap, too
            share = self.div * (abs(q) / abs(self.qty))
            pnl = pnl + share
            self.div = self.div - share
        # a futures position closed at a roll's open and the bar's new one closed too are two exits, whatever the
        # broker: with one slot, the second is in no column (`Broker::settle` in Rust)
        shown = slot == 5 or (self.two_exits and slot >= 0)
        if shown:
            out[slot], out[slot + 1], out[slot + 2] = px, reason, closing if left == 0.0 else pnl
        if reason == LIQUIDATION and self.forgive and self.cash < 0.0:
            # deficit="forgive" (D8): the account is floored at 0 and the amount forgiven counted
            out[self.o_forgiven] = out[self.o_forgiven] - self.cash
            if shown:
                out[slot + 2] = out[slot + 2] - self.cash
            self.cash = 0.0
        if self.capacity:
            out[19 if slot == 5 else 20] = q
        if self.acct:
            self._filled()
        if self.costbits and shown:
            out[slot + 4 if slot > 15 else self.o_adverse + (1 if slot == 5 else 2)] = adverse
        if self.scaling and shown:
            out[slot + 3 if slot > 15 else self.o_slot + (0 if slot == 5 else 1)] = q
        if self.o_impact >= 0:
            out[self.o_impact + (1 if slot == 5 else 2)] = imp
        self.exits += 1
        self.t_reason = reason
        if left == 0.0:
            self.qty, self.avg, self.entry_comm = 0.0, NAN, 0.0
            if self.scaling:
                self._flattened(side)
        else:
            self.qty = left
            if self.scaling:  # a part or a leg: the levels keep acting on the rest
                return True
        self.stop = self.target = NAN
        self.pinned = False
        self.trail_on, self.floor = False, NAN
        if left == 0.0:
            self.best = NAN
            if self.trade:
                self.t_bars = self.t_worst = self.r_unit = self.t_stop = self.t_target = NAN
        return True

    # --- design 0036, phase 4: the trade as the rules read it (D9, §3.9) ------------------------
    def _gap(self, a, b):
        """``a - b`` as a price: on a grid the difference in ticks, converted once."""
        return self._price(a - b)

    def _initial_r(self, side, fill, raw):
        """R per unit (D9): the distance from the entry's fill to the decision's stop priced from it, or NaN without a
        stop. Read only by the trade, so a level beyond the grid's range isn't counted a second time here."""
        if self.stop_mode == 0.0:
            return NAN
        overflow, self.overflow = self.overflow, _Overflow()
        try:
            stop = self._entry_stop(self.pend_stop, side, fill, raw)
        finally:
            self.overflow = overflow
        return NAN if _isnan(stop) else abs(self._gap(fill, stop))

    def _trade_values(self, out, c) -> list:
        """``TRADE_FIELDS`` after the bar's fills, ``c`` its close (NaN on a bar without prices: no mark)."""
        qty = self.qty
        side = 0.0 if qty == 0.0 else (1.0 if qty > 0.0 else -1.0)
        profit = pnl = r = NAN
        if qty != 0.0 and not _isnan(c):
            profit = side * (self._price(c) - self.avg if self.scaling else self._gap(c, self.avg))
            pnl = self._money_move(qty, c) - self.entry_comm
            if self.financing:
                pnl = pnl - self.fin
            if self.roll:
                pnl = pnl + self.roll_cash
            if self.dividend:  # design 0020, phase 4
                pnl = pnl + self.div
            if 0.0 < self.r_unit < math.inf:
                r = profit / self.r_unit
        held = 1.0 if qty != 0.0 else 0.0
        entries = self.entries if self.scaling else held
        return [qty, side, held, self.avg, self.t_bars, entries, 0.0 if _isnan(out[4]) else 1.0,
                1.0 if self.t_reason != 0.0 else 0.0, self.t_reason, profit, pnl, r, self.best,
                self.t_worst, self.t_stop, self.t_target, self.t_pend]

    def fill(self, targs) -> list:
        """The ``trade`` node's step: the bar's fills, from its own args (``broker_fill_args``), and the trade after
        them. The broker node's ``step`` then places this close's orders."""
        args = [NAN] * (self.blocks[FLAG_TRADE][1] + 1)
        for i, x in zip(self.fill_args, targs):
            args[i] = x
        self._carry = self._fill(args)
        return self._carry[-1]

    def step(self, args) -> list:
        """One bar: its fills, then the orders its close decides. With a ``trade`` node, which ran the fills
        (``fill``), only the orders."""
        return self._place(args, self._carry if self.trade else self._fill(args))

    def _fill(self, args) -> tuple:
        """The first half of a bar (§3.1, steps 1 to 4): every fill, the financing and the trade's running values, from
        the args known by then (``broker_fill_args``). Returns what ``_place`` needs: the outputs so far, whether the
        bar had prices, the market-on-close flag, whether a rest was pending, the bar's best price for the position
        (NaN without trade management) and the trade's fields (empty without a ``trade`` node)."""
        o, h, l, c = args[:4]
        on_close = args[9]
        if self.split:  # design 0020, §6.3: before anything else on the row, a bar with NaN prices included
            q = split_ratio(args[self.q_arg])
            if q != 1.0:
                self._split(q)
        if self.dividend:  # phase 4: the ex-date's dividend, on the shares held into the bar
            d = dividend_cash(args[self.d_arg])
            if d != 0.0:
                self._pay_dividend(d)
        if self.delay:  # design 0026, §3.2: on every bar with prices (``_place`` reads them)
            args = self._late = self._delayed(args)
            on_close = args[9]
        out = [self.qty, self.avg, self.cash, NAN, NAN, NAN, 0.0, NAN, self.pend, 0.0, self.stop, self.target,
               NAN, self.pend_limit, 0.0]
        if self.two_exits:
            out += [NAN, 0.0, NAN]
        if self.capacity:
            out += [NAN, NAN, NAN, 0.0]  # entry_req, exit_qty, exit2_qty, impact
        if self.margin:
            # liq_price (the level for the next bar), maintenance, and this bar's counts (design 0022)
            out += [self._liq_shown(NAN), NAN, 0.0, 0.0, 0.0]
        if self.financing:
            out += [self.cum_funding, self.cum_borrow, self.cum_carry, 0.0]
        if self.entry_orders:
            out += [self.pend_trigger, self._bars_left(), 0.0]  # entry_stop, entry_bars_left, stop_limit_refused
        if self.costbits:
            out += [NAN] * (3 if self.two_exits else 2)  # entry_adverse, exit_adverse (, exit2_adverse)
            if self.capacity:
                out += [NAN] * 3  # entry_impact, exit_impact, exit2_impact
        if self.management:
            out += [self.best, self.floor]  # best_price, stop_floor
        if self.series:
            self.v_bar = self.v_fill = self._field_values(args)
            self.v_close = self._field_values(args, True) if self.moc else self.v_bar
            for j, k in enumerate(self.kinds):  # the values this bar's fills read, as prices and percents
                if k != 0.0:
                    out.append(self.v_bar[j] * 100.0 if j >= 2 else self.v_bar[j])
            out += [0.0, 0.0, 0.0]  # cost_held, cost_unseen, cost_stale
        if self.acct:  # design 0037: the evaluation's outputs
            self._acct_scratch()
            if (_isnan(o) or _isnan(h) or _isnan(l) or _isnan(c)) and not _isnan(args[self.a_arg]):
                self.last_t = args[self.a_arg]  # a row without prices: the next bar's entries are decided from it
            out += self._account_outputs(NAN)
        roll_r, old_open, expire = 1.0, NAN, False
        if self.roll:  # design 0038: the roll's legs, its costs, an entry rounded to 0 contracts
            out += [NAN, NAN, 0.0, 0.0]
        if self.extended:
            if self.sizing:  # design 0036, phase 3: entry_size, size_invalid, size_zero, cash_short
                out += [self._entry_size(), 0.0, 0.0, 0.0]
            self.added = False
            if self.scaling:  # design 0036, phase 5
                out += self._scaling_outputs()
            self.t_reason = 0.0
            if self.trade and not (_isnan(o) or _isnan(h) or _isnan(l) or _isnan(c)):
                self.t_pend = self.pend  # the entry the last close left pending or resting
        if self.roll:
            roll_r, old_open = args[self.r_arg], args[self.r_arg + 1]
            expire = args[self.r_arg + 2] == 1.0
            # a roll's fill bar: a factor other than 1, the old contract's open, or the next contract held after an
            # expiry (`_expire` 2); a factor of exactly 1 (no carry) still trades both legs
            if args[self.r_arg + 2] == 2.0 or not _isnan(old_open):
                self._fill_bar_roll = True
            else:
                self._fill_bar_roll = roll_r != 1.0
        self.exits = 0
        if _isnan(o) or _isnan(h) or _isnan(l) or _isnan(c):
            if self.roll:
                self._roll_skipped(roll_r, old_open, o, expire, out)
            if self.sizing:
                out[self.o_size] = self._entry_size()  # a roll or an expiry can drop the entry on a row without prices
            out[9] = 1.0 if self.pend_exit else 0.0
            if self.scaling:
                self._show_scaling(out)
            if self.financing:  # a skipped bar charges nothing; its funding goes to the next stepped bar (§3.2)
                funding_in = args[self.blocks[FLAG_FINANCING][1] + 2]
                if not _isnan(funding_in):
                    self.g_skip = self.g_skip + funding_in
            trade = ()
            if self.trade:  # the last bar's values: no mark, and no fill but a futures roll's or expiry's
                if self.t_bars == -1.0:
                    self.t_bars, self.t_stop, self.t_target = 0.0, self.stop, self._shown_target()
                trade = self._trade_values(out, NAN)
            return out, False, False, False, NAN, trade

        # design 0021: the two reference volumes (D1). A fill at the open reads the open reference, known at the
        # decision close (or, with the backtest-only open_from="fill_bar", this bar's volume); a fill inside the
        # bar or at its close reads this bar's volume. `u` counts the units filled on this bar, at any time.
        w_open = w_bar = NAN
        delist = False
        resting = self.exiting
        if self.capacity:
            w_bar = args[12]
            # the open reference latched at the decision close is in the shares before any split since (design 0020)
            w_open = w_bar if self.open_from == 1.0 else (args[11] * self.ref_q if self.ref_q != 1.0 else args[11])
            delist = not _isnan(args[13]) and args[13] != 0.0
            self.u, self.due = 0.0, False
        self.ref_q = 1.0  # this bar latches the next open's reference, in the shares now trading
        self.closed_slot, self.liquidated = -1, False
        u_open = self.qty  # design 0022 (D10): the position after the open's fills
        t_acct = NAN
        # design 0038, §4.1: on a roll's fill bar, a position still held is the old contract's, so what closes it at
        # this open (a pending exit, a reversal's closing leg, an account rule's flatten) fills at the old open
        rolling = self.roll and self._fill_bar_roll
        if self.rc_per_contract and self.margin:  # LUC-177: the dollars in force, as points of price
            k = -1.0 if self.m_l < 0.0 else abs(self._price(self.last_c))
            self.points = (self.i_l * k, self.m_l * k)
        o_close = old_open if rolling and self.qty != 0.0 and not _isnan(old_open) else o
        if self.acct:  # design 0037, §3.2 step 0: the evaluation's start or a new day, then a forced flatten
            t_acct = args[self.a_arg]
            late = self._account_roll(t_acct)
            if self._forced_open(self._worst(-self.qty, o_close, h, l), t_acct, out, late):
                u_open = 0.0
        if expire:  # design 0038, §3.3: the contract can't be rolled in time: closed at this open, entries stop
            self._expire_open(o, out)
            u_open = self.qty
        elif rolling:
            self._roll_open(roll_r, old_open, o, out)
            u_open = self.qty
        if self.roll:
            self.last_c = c

        # 1. the open, then intrabar
        brackets = False
        start = o  # design 0022: where the path after the fills starts (a limit filled inside the bar: there)
        # design 0036, phase 2: the bar's intrabar path, and the segment of it where this bar's entry filled (-1: no
        # entry filled on this bar)
        path = tv_path(o, h, l, c, bool(self.tick)) if self.walks else ()
        seg = -1
        if self.expired and self.pend != 0.0 and not self._rests():
            self.pend = 0.0  # design 0038: no entry from an expiry until the next contract is held
        if self.pend != 0.0 and not self._rests():
            side = self.pend
            held = self.qty != 0.0
            add = self.scaling and self._adds()  # design 0036, D13: it joins the position
            closed = add or self.qty == 0.0 or self._close(self._worst(-self.qty, o_close, h, l), REVERSE,
                                                           out, *self._w(w_open))
            if self.acct and held and closed and not add:  # design 0037: a breach on the closing leg cancels it (D5)
                self._post_fill(o_close)
            if add:
                if self.acct and self._refuse_entry(t_acct):
                    self.pend = 0.0
                else:
                    self._open(side, o, out)
                u_open = self._scaled_bar(_AcctBar(o, h, l, out, NAN, NAN), _Walk(path, 0, o), True, NAN, t_acct)[0]
                brackets = True
            elif self.acct and closed and self.qty == 0.0 and (self.pend == 0.0 or self._refuse_entry(t_acct)):
                self.pend = 0.0
            elif closed and self.qty == 0.0:
                self._open(side, self._worst(side, o, h, l), out, *self._w(w_open))
                seg = 0
            else:
                if closed and self.capacity:  # the close leg filled in part: the new entry is cancelled (D6)
                    px, valid, _, r, _ = self._request(side, self._worst(side, o, h, l))
                    if valid:
                        out[18] = r
                self.pend = 0.0
            if not add:
                u_open = self.qty
        elif self.pend != 0.0 and self.qty == 0.0 and self.series and self._stale():
            # design 0039, D4: while a cost is older than max_age a resting entry is a new trade that can't open:
            # it keeps resting (its age still counts at the close), and the bar is counted (W0972)
            out[self.o_held + 2] = 1.0
        elif self.pend != 0.0 and self.qty == 0.0:  # a resting entry: a limit, a stop or a stop-limit
            side = self.pend
            # design 0038: from an expiry on it rests, and neither fills nor triggers until the next contract is held
            raw = NAN if self.expired else self._rest_fill(o, h, l)
            if self.acct and not _isnan(raw) and self._refuse_entry(t_acct):
                raw = NAN  # design 0037: it stays resting, and fills only once entries are allowed again
            w = w_open if raw == o else w_bar  # at the open on a gap (the open reference), else the bar's volume
            if not _isnan(raw):
                self._open(side, self._worst_rest(side, raw, h, l), out, *self._w(w))
                seg = 0 if raw == o or not path else path_segment(path, raw)
                if raw == o:  # filled at the open; a limit filled inside the bar holds nothing across it (D10)
                    u_open = self.qty
                else:
                    start = raw  # its position exists from the limit on: the level's path starts there
        elif self.scaling and self.qty != 0.0 and not (self.pend_exit and _isnan(self.part_qty)):
            # design 0036, phase 5: a part at the open, then the brackets, the legs and a resting add along the path
            if self.pend_exit:
                self._exit_part(o_close, out)
            if self.qty != 0.0:
                # a stale cost keeps an add waiting, as it does an entry: it neither fills nor triggers (0039, D4)
                raw = self._rest_fill(o, h, l) if self._adds() and self._rests() and not (
                    self.series and self._stale_add(out)) else NAN
                u_open = self._scaled_bar(_AcctBar(o, h, l, out, NAN, NAN), _Walk(path, 0, o), True, raw, t_acct)[0]
            else:
                u_open = 0.0
            brackets = True
        elif self.pend_exit and self.qty != 0.0:
            if self._close(self._worst(-self.qty, o_close, h, l), REST if resting else EXIT, out,
                           *self._w(w_open)) and self.acct:
                self._post_fill(o_close)
            u_open = self.qty
        elif self.qty != 0.0 and self.acct:  # design 0037: the brackets with the account level on the path
            brackets = True
            u_open, _ = self._account_bar(_AcctBar(o, h, l, out, w_open, w_bar), _Walk(path, 0, o), u_open, True,
                                          False)
        elif self.qty != 0.0:  # brackets: never on the bar the entry filled (the branches above)
            brackets = True
            side = 1.0 if self.qty > 0.0 else -1.0
            stop, is_liq = self.stop, False
            if self.margin:
                stop, is_liq = self._with_level(side, self.stop)
            fill, why, at = tv_exit_at(side, o, h, l, stop, self.target, bool(self.tick), self.worst_fill)
            if fill is not None:
                if why == STOP and is_liq:
                    why = LIQUIDATION
                if why == LIQUIDATION:
                    self._liquidate(fill, out, w_open if fill == o else w_bar)
                else:
                    # a gap through the level fills at the open; a level crossed inside the bar, at the level
                    px = self._worst(-side, fill, h, l) if why == STOP else fill
                    self._close(px, why, out, *self._w(w_open if fill == o else w_bar))
                if fill == o:
                    u_open = self._held_after_open()
                if self.margin and self.capacity and self.qty != 0.0:  # the cap cut it
                    u_open = self._liquidate_rest(tv_path(o, h, l, c, bool(self.tick)), max(at - 1, 0), fill,
                                                  fill == o, h, out, w_open, w_bar, u_open)
        if self.scaling:
            if not brackets and self.qty != 0.0:
                u_open, walk = self._scaled_bar(_AcctBar(o, h, l, out, NAN, NAN), _Walk(path, max(seg, 0), start),
                                                self.fill_bar and seg >= 0, NAN, t_acct)
                if seg >= 0:
                    path, seg = walk.path, walk.seg
        elif self.acct:
            if not brackets and self.qty != 0.0:  # D2: the account level acts on the fill bar too
                # with `path="worst"` the walk may take the other order: the rest of the bar (the best price since
                # the fill) follows it
                u_open, walk = self._account_bar(_AcctBar(o, h, l, out, w_open, w_bar), _Walk(path, max(seg, 0), start),
                                                 u_open, False, self.fill_bar and seg >= 0)
                if seg >= 0:
                    path, seg = walk.path, walk.seg
        elif self.fill_bar and seg >= 0 and self.qty != 0.0:
            # design 0036, D6: the brackets act on the rest of the fill bar's path, from the fill on
            u_open = self._fill_bar_exits(path, seg, start, o, h, l, out, w_open, w_bar, u_open)
        elif self.margin and not brackets and self.qty != 0.0:
            # design 0022 (D4): the level is active on every bar, including the one the position filled on
            side = 1.0 if self.qty > 0.0 else -1.0
            liq, _ = self._with_level(side, NAN)
            # from the open, or from a limit's fill inside the bar: a level already passed there fills at that price
            fill, _ = tv_exit_fill(side, start, h, l, liq, NAN, bool(self.tick))
            if fill is not None:
                at_open = start == o and fill == o
                if at_open:
                    u_open = 0.0
                self._liquidate(fill, out, w_open if at_open else w_bar)
        self.pend_exit = False

        # 2. the close
        moc = not _isnan(on_close) and on_close != 0.0
        if moc and self.qty != 0.0:
            self.v_fill = self.v_close
            closed = self._close(c, CLOSE, out, *self._w(w_bar, delist))  # a delisting close is forced (D7)
            self.v_fill = self.v_bar
            if closed and self.acct:
                self._post_fill(c)
        if self.acct:  # design 0037, §3.2 step 3: the flat-by flatten at this close, at the close's costs
            if self.series:
                self.v_fill = self.v_close if self.moc else self._field_values(args, True)
            self._flat_close(c, t_acct, out)
            if self.series:
                self.v_fill = self.v_bar

        # design 0022, §3.2 step 4: financing, charged at the close
        if self.financing:
            fa = self.blocks[FLAG_FINANCING][1]
            self._financing(args[fa], u_open, c, args[fa + 1], args[fa + 2], out)
        if self.acct:  # design 0037, §3.2 steps 3 and 4: equity at the close, then the day's close
            equity_c = self._equity_at(c)
            self._close_check(equity_c)
            if (self._started() and not self.day_closed and not _isnan(t_acct)
                    and t_acct + self.a_bar >= self.day_end):
                self._close_day(equity_c)
            self.last_eq = equity_c
        # design 0036, §3.5: the best (and worst) price since the fill (on the fill bar, the path after the fill)
        bar_best = NAN
        if self.tracks and self.qty != 0.0:
            side = 1.0 if self.qty > 0.0 else -1.0
            bar_best = path_best(side, path, seg, start) if seg >= 0 else (h if side > 0.0 else l)
            self.best = self._tighter(side, self.best, bar_best)  # the more favourable of the two
        trade = ()
        if self.trade:
            if self.qty != 0.0:
                bar_worst = path_best(-side, path, seg, start) if seg >= 0 else (l if side > 0.0 else h)
                self.t_worst = self._tighter(-side, self.t_worst, bar_worst)
                self.t_bars = self.t_bars + 1.0
                self.t_stop, self.t_target = self.stop, self._shown_target()
            trade = self._trade_values(out, c)
        return out, True, moc, resting, bar_best, trade

    def _place(self, args, filled) -> list:
        """The second half of a bar (§3.1, steps 5 to 10): what the close decides for the next one, and the outputs."""
        out, priced, moc, resting, bar_best, _ = filled
        if not priced:
            return out
        if self.delay:
            args = self._late
        _, h, l, c, entry, exit_, stop_in, target_in, limit_in, _, be_in = args[:11]

        # 3. the rest (design 0021, D5): an exit due on this bar, or a rest that was pending, that left a
        # position carries it to the next open, with the brackets off and no new entry until flat
        if self.capacity:
            if self.qty != 0.0 and (self.due or resting):
                self.exiting = True
                self.stop = self.target = NAN
                self.pinned = False
                self.trail_on, self.floor = False, NAN
            elif self.qty == 0.0:
                self.exiting = False
        if self.trail and self.qty != 0.0 and not self.trail_on and not self.exiting:
            # design 0036, phase 2: the trail's activation by this bar
            side = 1.0 if self.qty > 0.0 else -1.0
            act = self._level(self.act_mode, args[self.blocks[FLAG_MANAGEMENT][1]], side, None,
                              self._target_up(side))
            if (bar_best > act) if side > 0.0 else (bar_best < act):  # False for a NaN level
                self.trail_on = True
        if self.exiting:
            self.pend_exit = True
        elif self.qty != 0.0 and self.frozen == 0.0:
            side = 1.0 if self.qty > 0.0 else -1.0
            s_on, t_on = self.stop_mode != 0.0, self.target_mode != 0.0
            # a leg that has filled has no level left to move (design 0036, D14)
            t1 = t_on and not (self.scaling and self.leg_done[0])
            any_nan = (s_on and _isnan(stop_in)) or (t1 and _isnan(target_in)) or (self.legs > 1 and self._legs_nan(args))
            if (s_on or t_on) and not any_nan:  # levels are replaced together
                if self.trail:  # the ratchet (D7): a trail level that is NaN keeps the stop, and blocks nothing
                    stop = self._trailed(side, stop_in)
                else:
                    stop = self._level(self.stop_mode, stop_in, side, None, self._stop_up(side))
                target = (self._level(self.target_mode, target_in, side, None, self._target_up(side))
                          if not self.pinned and t1 else self.target)
                levels, bad_leg = (), False
                if self.legs > 1:
                    levels = self._leg_targets(args, side)
                    bad_leg = any(_isnan(x) and not done for x, done in zip(levels, self.leg_done[1:]))
                if not self.tick or not (bad_leg or (s_on and not self.trail and _isnan(stop))
                                         or (t1 and not self.pinned and _isnan(target))):
                    if s_on:
                        self.stop = stop
                    if t_on and not self.pinned:
                        self.target = target
                    for i, x in enumerate(levels):
                        self.leg_levels[i] = x
        elif self.added and self.qty != 0.0 and not self.trail:
            self._replace_levels()
        elif self.qty != 0.0 and self.trail:  # a frozen trail: the distance decided with the entry
            if self.added:
                self._replace_levels()
            self.stop = self._trailed(1.0 if self.qty > 0.0 else -1.0, self.trail_d)
        if self.be_stop and self.qty != 0.0 and not self.exiting:
            # design 0036, D8: once a bar trades beyond the trigger in the trade's favour (on the fill bar, the path
            # after the fill), the stop is floored at the entry price plus the offset, for the rest of the trade
            side = 1.0 if self.qty > 0.0 else -1.0
            if _isnan(self.floor):
                trigger = self._level(self.be_mode, be_in, side, None, self._target_up(side))
                if (bar_best > trigger) if side > 0.0 else (bar_best < trigger):  # False for a NaN trigger
                    self.floor = self._floor_level(args[self.blocks[FLAG_MANAGEMENT][1] + 1], side)
            self.stop = self._floored(side)
        if self.qty != 0.0 and self.be_mode != 0.0 and not self.be_stop and not self.pinned and not self.exiting:
            side = 1.0 if self.qty > 0.0 else -1.0
            # reached by a fall for a long
            trigger = self._level(self.be_mode, be_in, side, None, self._stop_up(side))
            if (l < trigger) if side > 0.0 else (h > trigger):  # False for a NaN trigger
                self.target, self.pinned = self._avg_level(self._target_up(side)), True
        if self.entry_orders:
            # design 0036, §3.3: a resting entry placed at an earlier close ages by one at each close with prices,
            # and is cancelled when its age reaches `expire`; then `cancel` cancels it, before this close's request
            ea = self.blocks[FLAG_ENTRY_ORDERS][1]
            if self.expire != 0.0 and self._rests():
                self.age = self.age + 1.0
                if self.age >= self.expire:
                    self._drop_rest()
            cancel_in = args[ea + 1]
            if self._rests() and not _isnan(cancel_in) and cancel_in != 0.0:
                self._drop_rest()
        if self.series:  # design 0039, §3.3: after every fill of the bar, before this close's requests
            self._latch(args, out)
        resting_type = self.entry_type != 0.0 or self.stop_type != 0.0
        wants_exit = not _isnan(exit_) and exit_ != 0.0
        part = NAN
        if self.part and wants_exit:
            part, part_lot = self._part_units(exit_, args)
            wants_exit = part != 0.0
        if not _isnan(entry) and entry != 0.0 and not self.exiting:  # an exit in progress finishes first (D5)
            side = 1.0 if entry > 0.0 else -1.0
            held = 0.0 if self.qty == 0.0 else (1.0 if self.qty > 0.0 else -1.0)
            if self.scaling and self._adding(side) and not (wants_exit and not resting_type):
                held = 0.0  # design 0036, D13: an add is placed as an entry from flat is, but not over a market exit
            if side < 0.0 and self.financing and _isnan(args[self.blocks[FLAG_FINANCING][1] + 1]) and (
                    resting_type or held == 0.0 or (self.policy == 1.0 and held != side)):
                # design 0022 (D9): a NaN borrow rate at the decision close means the instrument can't be borrowed:
                # the short entry is refused (a reversal too: the long is kept), and counted
                out[self.o_funding + 3] = 1.0
            elif self.series and (resting_type or held == 0.0 or (self.policy == 1.0 and held != side)) \
                    and self._cost_refused(out):
                pass  # design 0039, D4: no entry without a valid cost, nor with one older than max_age
            elif resting_type:  # a limit, stop or stop-limit rests even while in a position, and fills once flat
                if self._placing(True):
                    self._place_rest(side, limit_in, args, out, stop_in, target_in, c)
            elif held == 0.0 or (self.policy == 1.0 and held != side):
                if self._placing(False):
                    sized = self._sized(side, c, stop_in, args, c, out) if self.sizing else ()
                    if sized is not None:  # design 0036, D4: an entry without a size is not placed (a reversal too)
                        self.pend, self.pend_stop, self.pend_target = side, stop_in, target_in
                        if sized:
                            self.pend_size, self.pend_lot, self.pend_qty = sized
                        if self.scaling:
                            self._decide_legs(args)
                elif held != 0.0 and self._armed():
                    # design 0037: a reversal whose new leg the account rules refuse still closes the position, as a
                    # market exit at the next open (the trade limit: a pause or the flat window has flattened it)
                    self.pend_exit = True
        if (self.financing and self.pend < 0.0 and self._rests()
                and _isnan(args[self.blocks[FLAG_FINANCING][1] + 1])):
            # a short limit resting from an earlier bar can't fill while the instrument isn't borrowable (D9): the
            # rate read at this close is the one its next fill would rely on, so it is cancelled here, and counted
            self._drop_rest()
            out[self.o_funding + 3] = 1.0
        market_entry = self.pend != 0.0 and not self._rests()
        if not market_entry and self.qty != 0.0 and wants_exit:
            self.pend_exit = True
            if self.part:
                self.part_qty, self.part_lot = part, part_lot

        equity = self.cash + (self._money_move(self.qty, c) if self.qty != 0.0 else 0.0)
        out[0], out[1], out[2], out[3] = self.qty, self.avg, self.cash, equity
        out[8], out[9], out[10], out[11] = self.pend, 1.0 if self.pend_exit else 0.0, self.stop, self.target
        out[13], out[14] = self.pend_limit, 1.0 if moc else 0.0
        if self.margin:
            ma = self.blocks[FLAG_MARGIN][1]
            self._rates(args[ma], args[ma + 1], out, c)  # read at this close: the next bar's entries and level
            out[self.o_liq] = self._liq_shown(c)
            m = self.m_l if self.qty > 0.0 else self.m_s
            held = abs(self.qty) * self.pv
            out[self.o_maint] = 0.0 if self.qty == 0.0 else -m * held if m < 0.0 else m * (held * abs(self._price(c)))
        if self.financing:
            o_f = self.o_funding
            out[o_f], out[o_f + 1], out[o_f + 2] = self.cum_funding, self.cum_borrow, self.cum_carry
        if self.entry_orders:
            out[self.o_entry_stop], out[self.o_entry_stop + 1] = self.pend_trigger, self._bars_left()
        if self.management:
            out[self.o_best], out[self.o_best + 1] = self.best, self.floor
        if self.acct:
            out[self.o_acct:self.o_acct + len(ACCOUNT_OUTPUT_NAMES)] = self._account_outputs(equity)
        if self.extended:
            if self.sizing:
                out[self.o_size] = self._entry_size()
            if self.scaling:
                self._show_scaling(out)
        return out

    def _fill_bar_exits(self, path, seg, start, o, h, l, out, w_open, w_bar, u_open):
        """Design 0036, D6 (§3.4): the brackets of the position just filled, on the path after its fill (from
        ``start`` on segment ``seg``). With margin, the liquidation level keeps design 0022's rule (from the fill,
        both extremes count): where that rule liquidates but the path never reaches the level after the fill,
        the liquidation wins; otherwise the earlier level on the path does, a stop at the level winning a tie.
        Returns the position held across the bar (0 when the exit filled at the open)."""
        fill, why, at = self._fill_bar_decide(path, seg, start, h, l)
        if fill is None:
            return u_open
        at_open = start == o and fill == o
        w = w_open if at_open else w_bar
        if why == LIQUIDATION:
            self._liquidate(fill, out, w)
        else:
            self._close(self._worst(-self.qty, fill, h, l) if why == STOP else fill, why, out, *self._w(w))
        if at_open:
            u_open = self._held_after_open()
        if self.margin and self.capacity and self.qty != 0.0:  # the cap cut it
            u_open = self._liquidate_rest(path, max(at - 1, seg), fill, at_open, h, out, w_open, w_bar, u_open)
        return u_open

    def _liquidate_rest(self, path, seg, start, at_open, h, out, w_open, w_bar, u_open):
        """What is left of a position whose stop or target the volume cap cut (or filled nothing of) keeps its
        liquidation level (design 0022, §3.6 and §13): checked on the rest of the bar's path, from that exit's price
        before costs ``start`` on segment ``seg``, and liquidated whole there, never capped, in the bar's second exit
        slot. ``at_open``: that exit filled at the open (a price equal to the open's can also be reached later). The level is the one of the units, average and cash left. One already passed at ``start`` fills
        there. Returns the position held across the bar (0 when it is liquidated at the open)."""
        side = 1.0 if self.qty > 0.0 else -1.0
        liq, _ = self._with_level(side, NAN)
        fill, _ = path_exit(side, path, seg, start, liq, NAN, 1 if path[1] == h else 2)
        if fill is None:
            return u_open
        at_open = at_open and fill == start
        self._liquidate(fill, out, w_open if at_open else w_bar)
        return 0.0 if at_open else u_open

    def _held_after_open(self) -> float:
        """The position held across the bar after a stop, target or liquidation filled at its open (design 0022,
        D10): what is left, since capacity can cut the fill (LUC-178). A program without flag bit 13, saved before
        IR 27, counts nothing, as it did."""
        return self.qty if self.rest_funding else 0.0

    def _fill_bar_decide(self, path, seg, start, h, l):
        """``_fill_bar_exits``' choice, ``(fill, reason, k)`` or ``(None, 0.0, None)``, without filling it (``k`` as
        ``path_exit_at`` gives it)."""
        side = 1.0 if self.qty > 0.0 else -1.0
        ticked = bool(self.tick)
        hi = 1 if path[1] == h else 2  # where the bar's high is on the path
        stop, is_liq = self.stop, False
        fill = at = None
        if self.margin:
            stop, is_liq = self._with_level(side, self.stop)
            liq = self._liq_check(self.m_l, self.m_s)
            if not _isnan(liq):
                f0, _ = tv_exit_fill(side, start, h, l, liq, NAN, ticked)
                if f0 is not None and path_exit(side, path, seg, start, liq, NAN, hi)[0] is None:
                    fill, why = f0, LIQUIDATION  # only an extreme from before the fill reached it: 0022's rule wins
        if fill is None:
            walk = worst_exit_at if self.worst_fill else path_exit_at
            fill, why, at = walk(side, path, seg, start, stop, self.target, hi)
            if fill is not None and why == STOP and is_liq:
                why = LIQUIDATION
        return fill, why, at

    # --- design 0036, phase 1: stop and stop-limit entries, expiry and cancel ----------
    def _rests(self) -> bool:
        """Whether the pending entry is a resting one (a limit, a stop or a stop-limit), not a market entry."""
        return self.pend != 0.0 and not (_isnan(self.pend_limit) and _isnan(self.pend_trigger))

    def _drop_rest(self) -> None:
        self.pend, self.pend_limit, self.pend_trigger = 0.0, NAN, NAN

    def _bars_left(self) -> float:
        """The bars a resting entry may still fill on (``expire - age``), NaN without one or without ``expire``."""
        return self.expire - self.age if self.expire != 0.0 and self._rests() else NAN

    def _rest_fill(self, o, h, l):
        """The raw fill price of the resting entry on this bar (§3.2), or NaN: a limit (0014 phase 5), a stop
        (at the open on a gap through it, else at the level), or a stop-limit, which an open beyond its limit
        triggers into a limit at that limit (it then fills there if the bar comes back to it). For a buy; a sell
        is the mirror image."""
        side, stop, lim = self.pend, self.pend_trigger, self.pend_limit
        buy = side > 0.0
        if not _isnan(stop) and not _isnan(lim) and (o > lim if buy else o < lim):
            self.pend_trigger = stop = NAN  # triggered: from here on a limit at `lim`
        if _isnan(stop):  # a limit
            if buy:
                return o if o <= lim else (lim if l <= lim else NAN)
            return o if o >= lim else (lim if h >= lim else NAN)
        if buy:  # a stop, or a stop-limit opening at or below its limit
            return o if o >= stop else (stop if h >= stop else NAN)
        return o if o <= stop else (stop if l <= stop else NAN)

    def _place_rest(self, side, limit_in, args, out, stop_in, target_in, c) -> None:
        """This close's resting entry request (§3.2): levels on the grid the way price must move to reach them
        (a buy stop up, a buy limit down; the stop first, then the limit), a NaN level places nothing, and a
        stop-limit whose limit is on the wrong side of its stop places nothing and is counted (W0955), unless
        only the rounding put it there: then the limit is the rounded stop. An infinite stop level places nothing
        too."""
        lim = stop = NAN
        if self.stop_type != 0.0:
            stop_raw = args[self.blocks[FLAG_ENTRY_ORDERS][1]]
            stop = stop_raw if self.stop_type == 2.0 else self._round_level(stop_raw, side > 0.0)
        if self.entry_type != 0.0:
            lim = limit_in if self.entry_type == 2.0 else self._round_level(limit_in, self._stop_up(side))
        if self.stop_type != 0.0 and self.entry_type != 0.0 and abs(stop) < math.inf and not _isnan(lim):
            s_px = self._price(stop_raw) if self.stop_type == 2.0 else stop_raw
            l_px = self._price(limit_in) if self.entry_type == 2.0 else limit_in
            if l_px < s_px if side > 0.0 else l_px > s_px:
                out[self.o_entry_stop + 2] = 1.0
                return
            if lim < stop if side > 0.0 else lim > stop:  # only the rounding crossed them
                lim = stop
        # a stop level that is NaN or infinite places nothing (an infinite one could never be reached); a limit keeps
        # 0014's rule (NaN places nothing), so a stop-limit with an infinite cap off a grid is a plain stop
        if (self.stop_type != 0.0 and not abs(stop) < math.inf) or (self.entry_type != 0.0 and _isnan(lim)):
            return
        if self.sizing:  # design 0036, §3.6: sized at its own level (a stop-limit at its stop)
            sized = self._sized(side, lim if self.stop_type == 0.0 else stop, stop_in, args, c, out)
            if sized is None:
                return
            self.pend_size, self.pend_lot, self.pend_qty = sized
        self.pend, self.pend_limit, self.pend_trigger = side, lim, stop
        self.pend_stop, self.pend_target, self.age = stop_in, target_in, 0.0
        if self.scaling:
            self._decide_legs(args)

    def _with_level(self, side, stop):
        """(the adverse level the path checks, whether it is the liquidation level ``L``): the bracket stop or
        ``L``, whichever the price reaches first; a stop exactly at ``L`` wins (the trader's own order, §3.2)."""
        liq = self._liq_check(self.m_l, self.m_s)
        if _isnan(liq):
            return stop, False
        if _isnan(stop):
            return liq, True
        nearer = liq > stop if side > 0.0 else liq < stop
        return (liq, True) if nearer else (stop, False)

    def _liquidate(self, px, out, W):
        """A liquidation (D6, D7): the whole position at ``px`` (``L`` or the open), forced (never capped by
        design 0021's budget, never carried), with the fee; the pending market exit dropped."""
        self._close(px, LIQUIDATION, out, *self._w(W, True))
        self.liquidated = True
        self.pend_exit = False

    # --- design 0036, phase 5: several entries, exits in parts (D13 to D15, §3.7, §3.8) ------------
    def _adding(self, side) -> bool:
        """Whether an entry on ``side`` placed now adds to the position held (D13)."""
        return self.scaling and self.qty * side > 0.0 and self.entries < self.pyramiding

    def _adds(self) -> bool:
        """Whether the pending entry adds to the position held."""
        return self.pend != 0.0 and self._adding(self.pend)

    def _at_limit(self, side) -> bool:
        """Whether an add has no room under the account's ``max_contracts``: refused, and counted as cut (W0960)."""
        return self.acct and self._adding(side) and abs(self.qty) >= self.max_contracts

    def _added(self, dq, fill, comm, adverse, out) -> None:
        """An add's fill (§3.7): the average price of what is held, in this order of operations. The levels in force
        stay until the close; the legs' quantities are those of the larger position."""
        q = self.qty + dq
        basis = (self.qty * self.pv) * self.avg + (dq * self.pv) * self._price(fill)
        self.avg = basis / (q * self.pv)
        self.qty = q
        self.entry_comm = self.entry_comm + comm
        self.entries = self.entries + 1.0
        self.added = True
        if self.acct:  # design 0037, §9: an add is an entry fill
            self.trades = self.trades + 1.0
            self._filled()
        self._size_legs(out)
        out[4], out[12] = fill, dq
        if self.costbits:
            out[self.o_adverse] = adverse

    def _size_legs(self, out) -> None:
        """The units each leg closes, fixed when the position opens or adds (D14): its fraction of the position,
        toward zero to the lot. A leg of 0 units, or whose fraction is NaN or not above 0, passes its fraction on to
        the next (W0956); the last closes what is left when it fills."""
        carry = 0.0
        self.leg_lot = self.pend_lot
        for i in range(self.legs - 1):
            if self.leg_done[i]:
                continue
            x = self.pend_x[i]
            carry = min(carry + (x if x > 0.0 else 0.0), 1.0)
            self.leg_qty[i] = self._lots_after(carry * abs(self.qty), self.leg_lot)
            if self.leg_qty[i] > 0.0:
                carry = 0.0
            else:
                out[self.o_scale + 3] = 1.0

    def _leg_level(self, i) -> float:
        return self.target if i == 0 else self.leg_levels[i - 1]

    def _leg_works(self, i) -> bool:
        """Whether leg ``i`` can still fill: the last while a position is held, an earlier one until it has filled,
        unless it was merged into the next."""
        return self.qty != 0.0 and (i == self.legs - 1 or (not self.leg_done[i] and self.leg_qty[i] > 0.0))

    def _next_leg(self, side):
        """(the nearest working leg's level, the leg), the earlier leg at a tie; (NaN, 0) for none."""
        level, leg = NAN, 0
        for i in range(self.legs):
            x = self._leg_level(i)
            if not self._leg_works(i) or _isnan(x) or math.isinf(x):
                continue
            if _isnan(level) or (x < level if side > 0.0 else x > level):
                level, leg = x, i
        return level, leg

    def _leg_units(self, i) -> float:
        return math.inf if i == self.legs - 1 else self.leg_qty[i]

    def _shown_target(self) -> float:
        """``trade.target``: the level of the first leg still working (the target itself without legs)."""
        for i in range(self.legs - 1):
            if self._leg_works(i):
                return self._leg_level(i)
        return self._leg_level(self.legs - 1)

    def _flattened(self, side) -> None:
        """The position on ``side`` is closed: nothing is left of its entries and legs, and a resting add is
        cancelled (§3.7)."""
        if self.pend != 0.0 and self._rests() and self.entries < self.pyramiding and self.pend == side:
            self._drop_rest()
        self.entries, self.added = 0.0, False
        self.leg_qty, self.leg_done, self.leg_levels = [0.0] * 3, [False] * 3, [NAN] * 2
        self.first = [NAN] * 4
        self.leg_lot = NAN

    def _decide_legs(self, args) -> None:
        """The legs' fractions and levels, read with the entry or add placed at this close."""
        a = self.g_arg
        for i in range(self.legs - 1):
            self.pend_x[i], self.pend_levels[i] = args[a + i], args[a + 2 + i]

    def _legs_nan(self, args) -> bool:
        """Whether a leg after the first that hasn't filled has no level at this close."""
        return any(not self.leg_done[i] and _isnan(args[self.g_arg + 1 + i]) for i in range(1, self.legs))

    def _leg_targets(self, args, side) -> list:
        """The second and third leg's levels from this close's args; a filled leg keeps none."""
        return [NAN if self.leg_done[i] else self._level(self.leg_modes[i], args[self.g_arg + 1 + i], side, None,
                                                         self._target_up(side)) for i in range(1, self.legs)]

    def _replace_levels(self) -> None:
        """§3.7: at the close after an add, the ``from_entry`` levels fixed with the first entry are priced again from
        the new average. Levels given as prices stay, and so does a breakeven's floor or pinned target."""
        side = 1.0 if self.qty > 0.0 else -1.0
        if self.stop_mode == 2.0 and not self.trail:
            stop = self._level(2.0, self.first[0], side, None, self._stop_up(side))
            self.stop = self.stop if _isnan(stop) else stop
        for i in range(self.legs):
            if self.leg_modes[i] != 2.0 or self.leg_done[i] or (i == 0 and self.pinned):
                continue
            x = self._level(2.0, self.first[i + 1], side, None, self._target_up(side))
            if _isnan(x):
                continue
            if i == 0:
                self.target = x
            else:
                self.leg_levels[i - 1] = x

    def _part_units(self, x, args):
        """(the units ``part(x)`` closes at the next open, their lot): the fraction of what is held at this close,
        toward zero to the lot; NaN for all of it (``x`` of 1 or more), 0 for nothing."""
        lot = args[self.z_arg + 1] if self.sizing else NAN
        if not x > 0.0 or self.qty == 0.0:
            return 0.0, lot
        if x >= 1.0:
            return NAN, lot
        q = self._whole_lots(x * abs(self.qty), lot)
        return (q if q > 0.0 else 0.0), lot

    def _exit_part(self, px, out) -> None:
        """The pending ``part()`` exit at the open, and the account's check after it."""
        if self.part_qty > 0.0 and self._close(px, EXIT, out, units=self.part_qty) and self.acct:
            self._post_part(px, out)

    def _post_part(self, raw, out) -> None:
        """Design 0037, §3.2, after an exit that may leave part of the position: a breach flattens the rest at the
        same price."""
        if self._post_fill(raw) and self.qty != 0.0:
            if self._close(raw, ACCOUNT_EXIT, out):
                self.a_fill = raw
                self._post_fill(raw)
            else:
                self.force_pend = True

    def _scaled_gap(self, old_open, out) -> bool:
        """Design 0038, §4.1 step 0: the old contract's open against the stop and the legs. Returns whether the
        position was closed; legs that leave a rest let it roll."""
        self._scaled_bar(_AcctBar(old_open, old_open, old_open, out, NAN, NAN),
                         _Walk((old_open,) * 4, 0, old_open), True, NAN, NAN, False)
        return self.qty == 0.0

    def _scaled_bar(self, bar, walk, brackets, add, t, level=True):
        """The rest of the bar for the position held on it: the brackets (with ``brackets``), the legs and the resting
        add that fills at ``add`` (NaN: none), in the order the path reaches them, with the account level (``level``)
        and §3.4 of design 0037's check of the bar's other order. Returns the position held across the bar and the
        walk taken."""
        alt = self._other_walk(bar, walk) if level and self.acct and self._armed() else None
        if alt is None:
            return self._scaled_walk(bar, walk, brackets, add, t, level)[0], walk
        before = self._scaling_state(bar.out)
        u_open, reached = self._scaled_walk(bar, walk, brackets, add, t, level)
        after = self._scaling_state(bar.out)
        self._restore_scaling(before, bar.out)
        u_other, other = self._scaled_walk(bar, alt, brackets, add, t, level)
        amb, use_other = self._ambiguity(reached, other)
        if use_other:
            u_open, walk = u_other, alt
        else:
            self._restore_scaling(after, bar.out)
        self.a_amb = amb
        return u_open, walk

    def _scaled_walk(self, bar, walk, brackets, add, t, level):
        """One order of the bar, event by event: at each point the first of the stop, the nearest leg, the account
        level and the add. At one price the stop comes before the account level, which comes before a leg only when
        reached first (design 0037, D7), and any exit before the add (§3.7). Returns (the position held after the
        open, whether an account rule was reached)."""
        path, seg, start = walk
        side = 1.0 if self.qty > 0.0 else -1.0
        hi = 1 if path[1] == bar.h else 2
        # a position held from the open is never closed by the bar's close alone (``tv_exit_fill``). That holds until an
        # add inside the bar: it can give units to a leg that had none, which the path has passed already
        held = (path[0], path[1], path[2], path[0]) if seg == 0 and start == path[0] else path
        add_seg = -1
        if not _isnan(add):
            add_seg = 0 if add == bar.o else path_segment(path, add)
        u_open = self.qty if start == bar.o and seg == 0 else 0.0
        reached = False
        while self.qty != 0.0:
            fill, why, k, leg, lv = None, 0.0, None, 0, NAN
            if brackets:
                target, leg = self._next_leg(side)
                fill, why, k = path_exit_at(side, held, seg, start, self.stop, target, hi)
                lv = target if why == TARGET else self.stop
            account, rule, updates = False, 0.0, ()
            armed = level and self.acct and self._armed()
            if armed:
                a_fill, ak, a_rule, a_level, updates = self._account_event(side, _Walk(path, seg, start), hi)
                if ak is not None:
                    if k is None or ak < k:
                        account = True
                    elif ak == k and why == STOP:
                        account = (a_level > lv) if side > 0.0 else (a_level < lv)
                    reached = reached or account or (ak == k and (ak == 0 or a_level == lv))
                    if account:
                        fill, why, k, rule = a_fill, ACCOUNT_EXIT, ak, a_rule
            adds = add_seg >= 0 and self._add_first(path, seg, start, add_seg, add, k, fill)
            if adds:
                k = 0 if add_seg <= seg and add == start else add_seg + 1
            if armed:
                self.a_low = min(self.a_low, self._equity_at(start))
                for j in range(seg + 1, 4 if k is None else k):
                    self.a_low = min(self.a_low, self._equity_at(path[j]))
                if self.a_trail == 2.0:
                    for j, e in updates:
                        if k is None or j < k:
                            self.peak = max(self.peak, e)
            if k is None:
                break
            at_open = seg == 0 and start == bar.o and (k == 0 or (add if adds else fill) == bar.o)
            if adds:
                add_seg = -1
                if not self.expired and not (self.acct and level and self._refuse_entry(t)):
                    self._open(self.pend, add, bar.out)
                fill = add
                if k > 0:
                    held = path
            elif account:
                if self._close(fill, ACCOUNT_EXIT, bar.out):
                    self.a_fill = fill
                    self._post_fill(fill)
                    self._breach(rule)
                else:  # its ticked price overflows: the breach stands, and the flatten is tried at the next open
                    self._breach(rule)
                    self.force_pend = True
                    break
            else:
                slot = self.exits
                done = self._close(fill, why, bar.out, units=self._leg_units(leg) if why == TARGET else math.inf)
                if done and why == TARGET and 1 < self.legs >= slot:
                    bar.out[self.o_scale + 4 + 2 * self.legs - 1 + slot] = leg + 1.0
                if done and why == TARGET and self.qty != 0.0:
                    self.leg_done[leg], self.leg_qty[leg] = True, 0.0
                    if leg == 0:
                        self.target = NAN
                    else:
                        self.leg_levels[leg - 1] = NAN
                if done and self.acct:
                    self._post_part(fill, bar.out)
                if not done:
                    break
            if at_open:
                u_open = self.qty
            if k > 0:
                seg, start = k - 1, fill
        return u_open, reached

    @staticmethod
    def _add_first(path, seg, start, add_seg, add, k, fill) -> bool:
        """Whether the path reaches the add at ``add`` on segment ``add_seg`` before the exit at ``fill``, point ``k``
        (None: no exit). An exit at the same place comes first."""
        if k is None:
            return True
        if k == 0:
            return False
        if add_seg != k - 1:
            return add_seg < k - 1
        a = start if add_seg == seg else path[add_seg]
        return (add < fill) if path[k] > a else (add > fill)

    def _stale_add(self, out) -> bool:
        """Design 0039, D4: a resting add waits, as a resting entry does, while a cost is older than ``max_age``."""
        if not self._stale():
            return False
        out[self.o_held + 2] = 1.0
        return True

    _WALK_STATE = ("cash", "qty", "avg", "entry_comm", "fin", "roll_cash", "rolls", "pend", "pend_limit",
                   "pend_trigger", "pend_exit", "stop", "target", "pinned", "best", "trail_on", "trail_d", "floor",
                   "exits", "closed_slot", "t_bars", "t_worst", "r_unit", "t_stop", "t_target", "t_reason", "entries",
                   "added", "leg_lot", "div")
    _WALK_ACCOUNT = ("ev_state", "peak", "trades", "tdays", "filled_today", "force_pend", "a_refused", "a_cut",
                     "a_event", "a_low", "a_fill")
    _WALK_LISTS = ("leg_qty", "leg_done", "leg_levels", "first")

    def _scaling_state(self, out) -> tuple:
        """Everything a walk changes, to take it back when the bar's other order is only looked at."""
        names = self._WALK_STATE + (self._WALK_ACCOUNT if self.acct else ())
        over = self.overflow.header() if self.overflow is not None else None
        return ([getattr(self, n) for n in names], [list(getattr(self, n)) for n in self._WALK_LISTS], list(out), over)

    def _restore_scaling(self, saved, out) -> None:
        values, lists, columns, over = saved
        for n, v in zip(self._WALK_STATE + (self._WALK_ACCOUNT if self.acct else ()), values):
            setattr(self, n, v)
        for n, v in zip(self._WALK_LISTS, lists):
            setattr(self, n, list(v))
        out[:] = columns
        if over is not None:
            self.overflow.restore(*over)

    def _split_scaling(self, q, side, ps) -> None:
        """Design 0020: the legs and a pending part in the shares after a split of ``q``, back to whole lots."""
        for i in range(self.legs - 1):
            self.leg_qty[i] = self._lots_after(self.leg_qty[i] * q, self.leg_lot)
            self.leg_levels[i] = self._split_level(self.leg_levels[i], q, self._target_up(side))
            self.pend_levels[i] = self._split_arg(self.pend_levels[i], self.leg_modes[i + 1], q, self._target_up(ps))
        if not _isnan(self.part_qty):
            self.part_qty = self._lots_after(self.part_qty * q, self.part_lot)

    def _lots_after(self, q, lot) -> float:
        q = self._whole_lots(q, lot)
        return q if q > 0.0 else 0.0

    def _scaling_outputs(self) -> list:
        """The scaling columns of a bar before its fills, in ``scaling_output_names``' order."""
        slot = [NAN, 0.0, NAN, NAN] + ([NAN] if self.costbits else [])
        out = [NAN, NAN] + slot * (self.legs - 1) + [self.entries, NAN, NAN, 0.0]
        if self.legs > 1:
            out += [NAN] * (2 * self.legs - 1) + [0.0] * (self.legs + 1)
        return out + ([NAN] if self.roll else [])

    def _legs_by_reach(self, side) -> list:
        """The working legs in the order the price reaches them, as ``_next_leg`` takes them; those without a level
        last."""
        def far(i):
            level = self._leg_level(i)
            return side * level if math.isfinite(level) else math.inf
        return sorted((i for i in range(self.legs) if self._leg_works(i)), key=far)

    def _show_scaling(self, out) -> None:
        """The scaling state after the bar: the entries, the pending part and the legs still working. Each leg's units
        are what it would sell when reached: the legs nearer to the price sell first, and none more than is left."""
        at = self.o_scale
        out[at] = self.entries
        out[at + 2] = self.part_qty if self.pend_exit else NAN
        n = self.legs
        if n == 1:
            return
        left, side = abs(self.qty), 1.0 if self.qty > 0.0 else -1.0
        for i in self._legs_by_reach(side):
            units = min(self.leg_qty[i], left) if i < n - 1 else left
            out[at + 4 + i] = units
            left = left - units
        for i in range(n):
            works = self._leg_works(i)
            if not works:
                out[at + 4 + i] = NAN
            level = self._leg_level(i) if works else NAN
            if i == 0:
                out[11] = level
            else:
                out[at + 4 + n + i - 1] = level

    _LEG_STATE = ("leg_qty", "leg_levels", "pend_x", "pend_levels")

    def _save_scaling(self, w) -> None:
        """Snapshots: the entries, the part and its lot, the legs' lot, the four values fixed with the first entry,
        then for each leg but the last whether it filled, its units, the next leg's level, and the fraction and
        level decided with the pending entry."""
        for x in (self.entries, self.part_qty, self.part_lot, self.leg_lot, *self.first):
            w.f64(x)
        for i in range(self.legs - 1):
            w.bool(self.leg_done[i])
            for name in self._LEG_STATE:
                w.f64(getattr(self, name)[i])

    def _load_scaling(self, r) -> None:
        self.entries, self.part_qty, self.part_lot, self.leg_lot = (r.f64() for _ in range(4))
        self.first = [r.f64() for _ in range(4)]
        for i in range(self.legs - 1):
            self.leg_done[i] = r.bool()
            for name in self._LEG_STATE:
                getattr(self, name)[i] = r.f64()
        n = self.entries
        r.check(n == 0.0 if self.qty == 0.0 else (1.0 <= n <= self.pyramiding and n == math.floor(n)),
                "a broker's entries out of range")
        r.check(all(0.0 <= q < math.inf for q in self.leg_qty), "a broker's leg out of range")
        r.check(_isnan(self.part_qty) or 0.0 <= self.part_qty < math.inf, "a broker's part out of range")

    # --- design 0037, phase 1: account rules (§3) --------------------------------------------
    def _init_account(self, p, capital):
        """The account block's params (``ACCOUNT_PARAMS``), checked, and the evaluation's state before its start."""
        (self.a_start, tid, self.flat_kind, self.flat_value, self.daily, basis, dfails, self.dd, trail, self.lock,
         path, self.a_target, self.min_days, self.max_share, self.max_trades, self.max_contracts, on_pass,
         self.a_bar) = p

        def amount(x):
            return _isnan(x) or (0.0 < x < math.inf)

        def whole(x, lo=0.0):
            return lo <= x < MAX_TICKS and x == math.floor(x)

        ok = ((self.a_start == -math.inf or abs(self.a_start) < math.inf) and whole(tid)
              and self.flat_kind in (0.0, 1.0, 2.0) and 0.0 <= self.flat_value < math.inf
              and (self.flat_kind != 1.0 or self.flat_value < DAY_US) and amount(self.daily) and basis in (0.0, 1.0)
              and dfails in (0.0, 1.0) and amount(self.dd) and trail in (0.0, 1.0, 2.0) and path in (0.0, 1.0)
              and amount(self.a_target) and whole(self.min_days)
              and (_isnan(self.max_share) or 0.0 < self.max_share <= 1.0) and whole(self.max_trades)
              and self.max_contracts > 0.0 and on_pass in (0.0, 1.0) and whole(self.a_bar, 1.0)
              and (self.lock == math.inf or (abs(self.lock) < math.inf
                                             and (_isnan(self.dd) or self.lock >= capital - self.dd))))
        if not ok:
            raise ValueError(f"broker: invalid account rules block {p}")
        if self.capacity:
            raise ValueError(f"{ACCOUNT_CAPACITY} ({ACCOUNT_CAPACITY_WHY})")
        from .calendars import get_table, zone
        self.a_table = get_table(int(tid))
        self.a_zone = zone(self.a_table.calendar.tz)
        self.realized, self.daily_fails, self.a_trail = basis == 1.0, dfails == 1.0, trail
        self.worst, self.cont = path == 1.0, on_pass == 1.0
        self.ev_state, self.ev_day = S_WAIT, 0.0
        self.day_end = self.day_start = self.day_cash = self.a_S = self.peak = self.last_eq = self.flat_at = NAN
        self.trades = self.tdays = 0.0
        self.best_day = -math.inf
        self.day_closed = self.filled_today = self.force_pend = self.passed_once = False
        self.a_cursor, self.cursor_t, self.last_t = None, NAN, NAN
        self.a_blocked = False
        self._acct_scratch()

    def _acct_scratch(self):
        """This bar's counts and marks (outputs, reset at each step)."""
        self.a_refused = self.a_cut = self.a_amb = self.a_gap = self.a_event = 0.0
        self.a_low, self.a_fill = math.inf, NAN

    def _started(self) -> bool:
        return self.ev_state != S_WAIT

    def _trading(self) -> bool:
        """Whether entries may be placed and filled: active (after a pass with ``on_pass="continue"`` too)."""
        return self.ev_state == S_ACTIVE

    def _armed(self) -> bool:
        """Whether the rules watch the account: from the start until a failure or a pass that stops it."""
        return self.ev_state == S_ACTIVE or self.ev_state == S_PAUSED

    def _equity_at(self, px) -> float:
        return self.cash + (self._money_move(self.qty, px) if self.qty != 0.0 else 0.0)

    def _T(self, peak=None) -> float:
        """The drawdown threshold (D4): ``S - D`` for ``trail="none"``, else ``min(peak - D, lock)``."""
        if _isnan(self.dd):
            return NAN
        if self.a_trail == 0.0:
            return self.a_S - self.dd
        return min((self.peak if peak is None else peak) - self.dd, self.lock)

    def _settled(self) -> float:
        """The realized balance: the cash less what futures rolls moved into it of the open trade's profit (design
        0038, §4.1) and the dividends it was paid (0020, phase 4), which count once the trade closes. The commissions
        and the rolls' costs paid are in it."""
        return self.cash - self.roll_cash - self.div

    def _F(self, shown=False) -> float:
        """The daily floor (D3): the day's starting equity less the limit, NaN without a daily rule. With
        ``basis="realized"`` the floor is on the cash (the realized balance at the day's start less the limit, and
        what rolls and dividends moved into the cash for the open trade) and has no level on the path: NaN, unless ``shown`` (the
        ``daily_floor`` output)."""
        if _isnan(self.daily) or (self.realized and not shown):
            return NAN
        return (self.day_cash + self.roll_cash + self.div if self.realized else self.day_start) - self.daily

    def _a_level(self, H) -> float:
        """§3.3: the price at which equity meets ``H`` with the position, average and cash now, ``avg + (H - cash) /
        (u * pv)``; on a tick grid rounded against the trader (up for a long, down for a short), a level beyond
        the grid always reached on the side the position fears and never on the other; NaN: no level."""
        if self.qty == 0.0 or _isnan(H):
            return NAN
        level = self._avg_price() + (H - self.cash) / (self.qty * self.pv)
        if not (level > -math.inf and level < math.inf):
            return NAN
        if not self.tick:
            return level
        up = self.qty > 0.0
        n = level_to_ticks(level, self.tick[0], self.tick[1], up)
        if _isnan(n):
            return NAN
        if n > MAX_TICKS:
            return float(MAX_TICKS) if up else NAN
        if n < -MAX_TICKS:
            return NAN if up else -float(MAX_TICKS)
        return n

    def _a_nearer(self, T, F=None):
        """(the account level, its rule): the nearer of ``A(F)`` and ``A(T)``, the drawdown at a tie (§3.3). ``F``: the
        daily floor, today's unless given."""
        a_f, a_t = self._a_level(self._F() if F is None else F), self._a_level(T)
        if _isnan(a_f):
            return a_t, EV_DRAWDOWN
        if _isnan(a_t):
            return a_f, EV_DAILY
        if (a_f > a_t) if self.qty > 0.0 else (a_f < a_t):
            return a_f, EV_DAILY
        return a_t, EV_DRAWDOWN

    def _reached(self, equity, exit_fill=False) -> float:
        """The rule ``equity`` reaches (``EV_DRAWDOWN`` first), 0 for none; with ``basis="realized"`` the daily rule
        is checked on the realized balance at exit fills and rolls only, and never again on a day it has paused."""
        if not _isnan(self.dd) and equity <= self._T():
            return EV_DRAWDOWN
        if not _isnan(self.daily) and self.ev_state != S_PAUSED:  # a paused day's limit has already acted
            if self.realized:
                if exit_fill and self._settled() - self.day_cash <= -self.daily:
                    return EV_DAILY
            elif equity <= self._F():
                return EV_DAILY
        return 0.0

    def _event(self, code) -> None:
        """Records the bar's decisive event: a failure over a pass over a daily pause."""
        def rank(c):
            if c == EV_DRAWDOWN or (c == EV_DAILY and self.daily_fails):
                return 3
            return 2 if c == EV_PASS else (1 if c == EV_DAILY else 0)
        if rank(code) > rank(self.a_event):
            self.a_event = code

    def _breach(self, rule) -> None:
        """D5: a drawdown (or a daily loss with ``fails=True``) fails the evaluation for good, a daily loss pauses
        it for the rest of the day; resting and pending entries are cancelled, and a pending exit dropped (the
        caller flattens)."""
        self._event(rule)
        if rule == EV_DRAWDOWN or self.daily_fails:
            self.ev_state = S_FAILED
        elif self.ev_state != S_FAILED:
            self.ev_state = S_PAUSED
        self._drop_rest()
        self.pend_exit = False

    def _post_fill(self, raw, exit_fill=True) -> float:
        """§3.2 step 2: after an exit fill, the equity (marked at the fill's price before costs) is checked against
        the thresholds; a breach is recorded (the account is flat after an exit, but a part's or a leg's: see
        ``_post_part``). Returns the rule reached, 0 for none."""
        if not self._armed():
            return 0.0
        equity = self._equity_at(raw)
        self.a_low = min(self.a_low, equity)
        if self.a_trail == 2.0:
            self.peak = max(self.peak, equity)
        rule = self._reached(equity, exit_fill)
        if rule:
            self._breach(rule)
        return rule

    def _day_over(self) -> bool:
        """Whether the next row starts a new day: this day was closed by its own row, or the last row, one without
        prices, reaches its end."""
        return self.day_closed or self.last_t + self.a_bar >= self.day_end

    def _entry_blocked(self) -> bool:
        """§3.2 step 5 (D6): whether no entry can fill on the next bar, decided at the last row (``last_t``: this
        close, or a later row without prices) from what it knows: the evaluation not running (before its start,
        failed, or passed with ``on_pass="stop"``), or, unless that row's bar reaches the day's end (the next row
        then starts a new day), the day paused, today's entries at ``max_trades_per_day``, or the next bar, which
        starts at that row's end at the earliest, ending after the day's flat-by instant. A function of the
        state, so the next step reads it again before its day roll (``a_blocked``)."""
        if not self._armed():
            return True
        if self._day_over():
            return False
        return (self.ev_state == S_PAUSED or (self.max_trades != 0.0 and self.trades >= self.max_trades)
                or self.last_t + 2.0 * self.a_bar > self.flat_at)

    def _placing(self, resting) -> bool:
        """§3.2 step 5: whether this close's entry request is placed: always without account rules. With them,
        nothing is placed before the start or once the evaluation is over (failed, or passed with
        ``on_pass="stop"``), and nothing is counted. A market entry is refused while ``_entry_blocked``, so the
        live intents never show an entry the next bar would refuse; a resting entry while the day is paused (a
        pause cancels resting entries), unless this bar closed the day: in the flat window or at the trade limit
        it rests, and fills only once entries are allowed again. A refusal is counted (W0959)."""
        if not self.acct:
            return True
        if not self._armed():
            return False
        refused = (self.ev_state == S_PAUSED and not self.day_closed) if resting else self._entry_blocked()
        if refused:
            self.a_refused = 1.0
        return not refused

    def _rule_level(self) -> float:
        """The price at which the account would hit the nearer of its limits on the next bar (``rule_level``); NaN: none.
        Once the day is over (``_day_over``) those are the next day's: its daily floor starts from the equity at the
        last close with prices, and an end-of-day trail has moved with it, as ``_account_roll`` does on the next
        row."""
        if not self._armed() or self.qty == 0.0:
            return NAN
        if not self._day_over():
            return self._a_nearer(self._T())[0]
        peak = max(self.peak, self.last_eq) if self.a_trail == 1.0 else self.peak
        return self._a_nearer(self._T(peak), NAN if self.realized else self.last_eq - self.daily)[0]

    def _account_outputs(self, equity) -> list:
        """The account block's outputs (``ACCOUNT_OUTPUT_NAMES``) with the state now and the bar's ``equity`` at the
        close (NaN on a bar without prices)."""
        started = self._started()
        pnl = equity - self.day_start if started else NAN
        low = min(self.a_low, equity) if started and not _isnan(equity) else NAN
        flat_at = self.flat_at if started and self.flat_kind != 0.0 else NAN
        left = max(self.max_trades - self.trades, 0.0) if started and self.max_trades != 0.0 else NAN
        return [self.ev_state, self.ev_day, pnl, self._F(True) if started else NAN, self._T() if started else NAN,
                self._rule_level(), self.a_refused, self.a_cut, self.a_amb, self.a_gap, self.a_event, low, self.a_fill,
                1.0 if self._entry_blocked() else 0.0, flat_at, left]

    def _contract_cut(self, q):
        """D6: an entry larger than ``max_contracts`` is cut to it, toward zero, and counted (W0960)."""
        if self._adding(q):  # an add: the position after it is at most the limit
            room = max(self.max_contracts - abs(self.qty), 0.0)
            if abs(q) > room:
                self.a_cut = 1.0
                return math.copysign(room, q)
            return q
        if abs(q) > self.max_contracts:
            self.a_cut = 1.0
            return math.copysign(self.max_contracts, q)
        return q

    def _filled(self) -> None:
        """A fill makes today a trading day (``min_days``)."""
        if self._started() and not self.filled_today:
            self.filled_today = True
            self.tdays = self.tdays + 1.0

    def _entry_allowed(self, t) -> bool:
        """Whether the account rules let an entry fill on the bar at ``t`` (``_refuse_entry``)."""
        return (not self.a_blocked and self._trading() and not (t + self.a_bar > self.flat_at)
                and not (self.max_trades != 0.0 and self.trades >= self.max_trades))

    def _refuse_entry(self, t) -> bool:
        """§3.2 step 1: an entry fill on the bar at ``t`` is refused (and counted, W0959) when the last close blocked
        entries (``_entry_blocked``: a resting entry placed earlier, which stays resting), and, as the backstop of
        that decision, when what the close couldn't know refuses it: the account no longer trades (a breach on
        a reversal's closing leg at this open), this bar ends after today's flat-by instant (a row later than the
        close expected, or the first row of a day already in its flat window), today's entries are at
        ``max_trades_per_day``, or this open closed a position held too long from an earlier day (a
        resting entry fills from the bar after the position closes)."""
        if self._entry_allowed(t):
            return False
        if self._armed():  # once the evaluation is over, nothing is counted (as at step 5)
            self.a_refused = 1.0
        return True

    def _day_of(self, t):
        """The row's day: the session of the calendar table holding ``t``, or the next one for a row between
        sessions (a break, a holiday): ``(start, end)``."""
        tab = self.a_table
        if not tab.contains(t):
            from .calendars import range_error
            raise range_error("t", None, t, tab)
        cur = tab.locate(t) if self.a_cursor is None else tab.advance(self.a_cursor, t)
        self.a_cursor, self.cursor_t = cur, t
        start, end, _, _ = tab.bucket(cur)
        return start, end

    def _flat_instant(self, start, end) -> float:
        """The day's flat-by instant (D6): ``before_close(d)``, the session's end less ``d``; ``"HH:MM"``, the first
        instant of the session at that local time in the calendar's zone, at most the session's end; +inf
        without ``flat_by``."""
        if self.flat_kind == 0.0:
            return math.inf
        if self.flat_kind == 2.0:
            return end - self.flat_value
        from .calendars import next_local_time
        return float(min(float(next_local_time(start, self.flat_value, self.a_zone)), end))

    def _new_day(self, start, end, equity) -> None:
        """§3.2 step 0: a new day starts from ``equity``, the equity at the last stepped close."""
        self.day_end, self.day_start, self.day_cash = end, equity, self._settled()
        self.trades = 0.0
        if self.ev_state == S_PAUSED:
            self.ev_state = S_ACTIVE
        self.ev_day = self.ev_day + 1.0
        self.filled_today = self.day_closed = False
        self.flat_at = self._flat_instant(start, end)

    def _close_day(self, equity) -> None:
        """§3.2 step 4 on the day's closing equity: the end-of-day peak, the best day, and the pass conditions (a
        paused account passes too, and with ``on_pass="continue"`` stays paused for the rest of the day)."""
        pnl = equity - self.day_start
        self.best_day = max(self.best_day, pnl)
        if self.a_trail == 1.0:
            self.peak = max(self.peak, equity)
        self.day_closed = True
        if _isnan(self.a_target) or not self._armed() or self.qty != 0.0:
            return
        profit = self.cash - self.a_S
        if not (profit >= self.a_target and self.tdays >= self.min_days):
            return
        if not _isnan(self.max_share) and not self.best_day <= self.max_share * profit:
            return
        if not self.passed_once:
            self.passed_once = True
            self._event(EV_PASS)
        if not self.cont:
            self.ev_state = S_PASSED
            self._drop_rest()
            self.pend_exit = False

    def _account_roll(self, t) -> bool:
        """§3.2 step 0 on a stepped row: the evaluation's start, or a new day (closing a day its own row didn't).
        First, the last close's decision on entries for this bar (``_entry_blocked``), from the state it left.
        Returns whether the position is late: still held from an earlier day, past that day's flat-by instant."""
        if _isnan(t):
            return False
        self.a_blocked = self._entry_blocked()
        self.last_t = t
        if self.ev_state == S_WAIT:
            if not t >= self.a_start:
                return False
            start, end = self._day_of(t)
            self.a_S = self.cash
            self.ev_state = S_ACTIVE
            self.peak = self.a_S
            self._new_day(start, end, self.a_S)
            return False
        start, end = self._day_of(t)
        if end == self.day_end:
            return False
        if not self.day_closed:
            self._close_day(self.last_eq)
        flat_at = self.flat_at
        self._new_day(start, end, self.last_eq)
        # no two days share an instant; without `flat_by` both are +inf
        return self.qty != 0.0 and self.flat_at != flat_at

    def _opened_today(self) -> None:
        """A reversal on a row without prices, where a roll fills. The day only changes on the next row with prices, so
        where this row starts a new one, the position it closed was late (``flat_gap``), and the new position isn't:
        the flat-by instant is this row's day's from here on."""
        if not self.a_table.contains(self.last_t):
            return
        start, end, _, _ = self.a_table.bucket(self.a_table.locate(self.last_t))
        flat_at = self._flat_instant(start, end)
        if end != self.day_end and flat_at != self.flat_at:
            self.flat_at, self.a_gap = flat_at, 1.0

    def _forced_open(self, o, t, out, late) -> bool:
        """§3.2 step 0 / D6: a forced flatten at the open, before any entry: a breach pending from the last close or
        from a flatten that couldn't fill (``account``), else a position held from an earlier day past that day's
        flat-by instant (``late``: its last rows are missing), or on a bar that ends after today's (``flat_time``, W0962). A
        reversal waiting for this open, which the rules allow, closes a position from an earlier day itself: only
        ``flat_gap`` says it was late. Returns whether one filled; an ``account`` flatten whose ticked price
        overflows is tried again at the next open."""
        if self.qty == 0.0 or _isnan(t):
            self.force_pend = False
            return False
        if late:
            if not self.force_pend and self.pend != 0.0 and not self._rests() and not self._adds() \
                    and self._entry_allowed(t):
                self.a_gap = 1.0
                return False
            self.a_blocked = True  # no entry on the bar that opens with this flatten
        if self.force_pend:
            reason = ACCOUNT_EXIT
        elif late or t + self.a_bar > self.flat_at:
            reason, self.a_gap = FLAT_TIME, 1.0
        else:
            return False
        self.force_pend = False
        if not self._close(o, reason, out):
            self.force_pend = reason == ACCOUNT_EXIT
            return False
        self.a_fill = o
        self.pend_exit = False
        self._post_fill(o)
        return True

    def _flat_close(self, c, t, out) -> None:
        """§3.2 step 3: the position is flattened at this close if the next bar would end after the flat-by instant
        (``flat_time``, forced)."""
        if self.qty == 0.0 or _isnan(t) or not (t + 2.0 * self.a_bar > self.flat_at):
            return
        if self._close(c, FLAT_TIME, out):
            self.a_fill = c
            self.pend_exit = False
            self._post_fill(c)

    def _close_check(self, equity) -> None:
        """§3.2 step 3: equity at the close (after financing) against the thresholds; a breach with a position open
        is flattened at the next open (forced)."""
        if not self._armed():
            return
        if self.a_trail == 2.0:
            self.peak = max(self.peak, equity)
        rule = self._reached(equity)
        if rule:
            self._breach(rule)
            self.force_pend = self.qty != 0.0

    # the intrabar walk: the bar's path with the account level among the exits (§3.3, §3.4, D7). A walk is
    # (path, seg, start): the bar's path, and the position's start on it (the open on segment 0, or an intrabar
    # fill's price on the segment where it filled)
    @staticmethod
    def _passed(side, x, level) -> bool:
        """Whether price ``x`` is at or beyond the adverse ``level`` (False for no level)."""
        return (x <= level) if side > 0.0 else (x >= level)

    def _account_event(self, side, walk, hi):
        """The account level's first reach on the walk: ``(fill, k, rule, level, updates)`` with ``k`` the point (0
        at the start), or ``(None, None, 0.0, NaN, updates)``; ``updates`` the equities at the favourable points
        passed before it (an intraday trail's peak). Unlike a bracket's, the level moves along the path: on each
        segment it is the threshold in force before the segment's favourable end (§3.4), and a level an intraday
        trail raised at or beyond a segment's start fills there."""
        path, seg, start = walk
        peak = self.peak
        updates = []
        level, rule = self._a_nearer(self._T(peak))
        if self._passed(side, start, level):
            return start, 0, rule, level, updates
        for k in range(seg + 1, 4):
            x = path[k]
            if path_favourable(k, hi, side):
                if self.a_trail == 2.0:
                    e = self._equity_at(x)
                    updates.append((k, e))
                    if e > peak:
                        peak = e
                        level, rule = self._a_nearer(self._T(peak))
                continue
            a = start if k == seg + 1 else path[k - 1]
            if self._passed(side, a, level):
                return a, k, rule, level, updates
            if self._passed(side, x, level):
                return level, k, rule, level, updates
        return None, None, 0.0, NAN, updates

    def _base_exit(self, side, bar, walk, hi, brackets, fill_bar):
        """The bar's exit by the broker's own rules, without the account level: ``(fill, reason, level, k)`` or
        ``(None, 0.0, NaN, None)``, ``level`` the stop, target or liquidation level that filled and ``k`` the point
        of the walk's path where it happens (0 at the start). ``brackets``: a position held from before, its
        stop and target from the open (``tv_exit_fill`` on the path's order), with design 0022's level;
        ``fill_bar``: an entry's fill-bar brackets (design 0036, D6); else design 0022's level alone, from the
        start against both extremes. 0022's level reached only by an extreme from before an intrabar fill (its
        rule: both extremes count) acts at the fill point, ``k`` 0 (§13)."""
        path, seg, start = walk
        if brackets:
            stop, is_liq = self.stop, False
            if self.margin:
                stop, is_liq = self._with_level(side, self.stop)
            walked = worst_exit_at if self.worst_fill else path_exit_at
            fill, why, k = walked(side, (bar.o, path[1], path[2], bar.o), 0, bar.o, stop, self.target, hi)
            if fill is not None and why == STOP and is_liq:
                why = LIQUIDATION
            return fill, why, (self.target if why == TARGET else stop), k
        if fill_bar:
            fill, why, _ = self._fill_bar_decide(path, seg, start, bar.h, bar.l)
            if why == TARGET:
                level = self.target
            elif why == LIQUIDATION:
                level = self._liq_check(self.m_l, self.m_s)
            else:
                level = self._with_level(side, self.stop)[0] if self.margin else self.stop
        elif self.margin:
            level, _ = self._with_level(side, NAN)
            fill, _ = tv_exit_fill(side, start, bar.h, bar.l, level, NAN, bool(self.tick))
            why = LIQUIDATION if fill is not None else 0.0
        else:
            return None, 0.0, NAN, None
        if fill is None:
            return None, 0.0, NAN, None
        if fill == start:
            return fill, why, level, 0
        _, _, k = path_exit_at(side, path, seg, start, NAN if why == TARGET else level,
                               level if why == TARGET else NAN, hi)
        return fill, why, level, (0 if k is None else k)

    def _account_decide(self, side, bar, walk, brackets, fill_bar):
        """One walk's decision: ``(account, fill, reason or rule, k, reached, updates)``. The first of the broker's
        exit and the account level along the path fills; at one point a stop wins a tie, the account level beats
        the liquidation level (D7); at one point (the open included: a gap passes the nearer level first) the
        nearer level wins. ``reached``: the account level is reached no later than the exit (§3.4's "a rule is
        reached")."""
        hi = 1 if walk.path[1] == bar.h else 2
        fill, why, b_level, bk = self._base_exit(side, bar, walk, hi, brackets, fill_bar)
        if self._armed():
            a_fill, ak, rule, level, updates = self._account_event(side, walk, hi)
        else:
            a_fill, ak, rule, level, updates = None, None, 0.0, NAN, []
        if ak is None:
            return False, fill, why, bk, False, updates
        if bk is None or ak < bk:
            account = True
        elif bk < ak:
            account = False
        elif why == LIQUIDATION:
            account = (level >= b_level) if side > 0.0 else (level <= b_level)
        elif why == STOP:
            account = (level > b_level) if side > 0.0 else (level < b_level)
        else:
            account = False
        reached = account or (ak == bk and (ak == 0 or level == b_level))
        if account:
            return True, a_fill, rule, ak, True, updates
        return False, fill, why, bk, reached, updates

    def _account_bar(self, bar, walk, u_open, brackets, fill_bar):
        """The rest of the bar for the position held on it (from the walk's start), with the account level on the
        path (§3.2 step 2): ambiguity against the other order of the high and low (§3.4, W0961) and
        ``path="worst"``, for a position held from the open or filled inside the bar by a resting entry (whose
        price depends on the open, high and low only, so it fills at the same price in either order), then the
        marks (the lowest equity, an intraday trail's peak), the first exit and the check after it. Returns the
        position held across the bar (0 when the exit filled at the open) and the walk taken."""
        side = 1.0 if self.qty > 0.0 else -1.0
        path, seg, start = walk
        decision = self._account_decide(side, bar, walk, brackets, fill_bar)
        alt = self._other_walk(bar, walk) if self._armed() else None
        if alt is not None:
            other = self._account_decide(side, bar, alt, brackets, fill_bar)
            self.a_amb, use_other = self._ambiguity(decision[4], other[4])
            if use_other:
                decision, walk = other, alt
                path, seg = alt.path, alt.seg
        account, fill, why, k, _, updates = decision
        if self._armed():
            self.a_low = min(self.a_low, self._equity_at(start))
            for j in range(seg + 1, 4 if k is None else k):
                self.a_low = min(self.a_low, self._equity_at(path[j]))
            if self.a_trail == 2.0:
                for j, e in updates:
                    if k is None or j < k:
                        self.peak = max(self.peak, e)
        if fill is None:
            return u_open, walk
        at_open = start == bar.o and fill == bar.o
        w = bar.w_open if at_open else bar.w_bar
        if account:
            filled = self._close(fill, ACCOUNT_EXIT, bar.out, *self._w(w, True))
            if filled:
                self.a_fill = fill
                self._post_fill(fill)
            self._breach(why)
            if not filled:  # its ticked price overflows: the breach stands, and the flatten is tried at the next open
                self.force_pend = True
                return u_open, walk
        else:
            if why == LIQUIDATION:
                self._liquidate(fill, bar.out, w)
            else:
                if why == STOP:  # design 0026: the worst fill moves the fill, and the check follows it (0037, §9)
                    fill = self._worst(-side, fill, bar.h, bar.l)
                self._close(fill, why, bar.out, *self._w(w))
            self._post_fill(fill)
        return (0.0 if at_open else u_open), walk

    @staticmethod
    def _other_walk(bar, walk):
        """The walk on the other order of the bar's high and low (§3.4), from the same start: the open, or an
        intrabar fill's price on the segment of the other path where it is reached; None on a bar whose high is
        its low."""
        path, seg, start = walk
        if path[1] == path[2]:
            return None
        alt = (path[0], path[2], path[1], path[3])
        return _Walk(alt, seg if start == bar.o else path_segment(alt, start), start)

    def _ambiguity(self, reached, reached_other):
        """§3.4: (the bar's ``rule_ambiguous``, whether to take the other order): 1 when the bar's path reaches a rule
        and the other order doesn't, 2 the other way round, where ``path="worst"`` takes the other order."""
        if reached and not reached_other:
            return 1.0, False
        if reached_other and not reached:
            return 2.0, self.worst
        return 0.0, False

    _ACCOUNT_STATE = ("ev_state", "ev_day", "day_end", "day_start", "day_cash", "a_S", "peak", "trades", "tdays",
                      "best_day", "last_eq", "flat_at", "cursor_t", "last_t")
    _ACCOUNT_FLAGS = ("day_closed", "filled_today", "force_pend", "passed_once")

    def _save_account(self, w) -> None:
        for name in self._ACCOUNT_STATE:
            w.f64(getattr(self, name))
        for name in self._ACCOUNT_FLAGS:
            w.bool(getattr(self, name))

    def _load_account(self, r) -> None:
        for name in self._ACCOUNT_STATE:
            setattr(self, name, r.f64())
        for name in self._ACCOUNT_FLAGS:
            setattr(self, name, r.bool())
        r.check(self.ev_state in ACCOUNT_STATES, "an account rules state out of range")
        r.check(self.ev_day >= 0.0 and self.ev_day == math.floor(self.ev_day), "an account rules day out of range")
        if _isnan(self.cursor_t):
            self.a_cursor = None
        else:
            r.check(self.a_table.contains(self.cursor_t), "an account rules cursor outside its calendar table")
            self.a_cursor = self.a_table.locate(self.cursor_t)

    _STATE = ("cash", "qty", "avg", "entry_comm", "pend", "pend_limit", "pend_stop", "pend_target", "stop", "target")

    def save(self, w) -> None:
        """Snapshots (Rust's `Broker::save`): the position, cash, pending order and brackets, then the two flags;
        a capacity broker then writes `exiting` (design 0021, §5.2)."""
        for name in self._STATE:
            w.f64(getattr(self, name))
        w.bool(self.pend_exit)
        w.bool(self.pinned)
        if self.capacity:
            w.bool(self.exiting)
        for name in self._extra_state():
            w.f64(getattr(self, name))
        if self.management:  # design 0036, phase 2: the best price, the trail flag, its decided distance, the floor
            w.f64(self.best)
            w.bool(self.trail_on)
            w.f64(self.trail_d)
            w.f64(self.floor)
        for j in self._series_fields():  # design 0039, §3.3: each series field's latch
            w.f64(self.latched[j])
            w.f64(self.ages[j])
            w.bool(self.seen[j])
        if self.acct:  # design 0037: the evaluation's state, after design 0039's latches
            self._save_account(w)
        if self.roll:  # design 0038, phase 3: the open trade's roll cash and count, the last close, the expiry flag
            w.f64(self.roll_cash)
            w.f64(self.rolls)
            w.f64(self.last_c)
            w.bool(self.expired)
        if self.sizing:  # design 0036, phase 3: the waiting entry's size, lot and decided quantity
            for x in (self.pend_size, self.pend_lot, self.pend_qty):
                w.f64(x)
        if self.trade:  # design 0036, phase 4: the trade's running values (`best` is saved once, by phase 2's block)
            for x in ((() if self.management else (self.best,))
                      + (self.t_bars, self.t_worst, self.r_unit, self.t_stop, self.t_target, self.t_pend)):
                w.f64(x)
        if self.scaling:
            self._save_scaling(w)
        if self.delay:  # design 0026: the delay's line, where its next row goes, then its rows as they are held
            w.f64(float(self.d_at))
            for row in self.line:
                for v in row:
                    w.f64(v)

    def _series_fields(self) -> list:
        return [j for j, k in enumerate(self.kinds) if k in (1.0, 2.0)]

    def load(self, r) -> None:
        for name in self._STATE:
            setattr(self, name, r.f64())
        self.pend_exit = r.bool()
        self.pinned = r.bool()
        if self.capacity:
            self.exiting = r.bool()
        for name in self._extra_state():
            setattr(self, name, r.f64())
        r.check(0.0 < self.ref_q < math.inf, "a broker's split factor out of range")  # design 0020 (1 when unsaved)
        if self.entry_orders:
            # design 0036: no state a stream can be in otherwise (Rust's `Broker::load` checks the same)
            r.check(0.0 <= self.age <= self.expire and self.age == math.floor(self.age),
                    "a broker's resting entry age out of range")
            r.check(self.stop_type != 0.0 or _isnan(self.pend_trigger), "a stop level on a broker without stops")
        if self.management:
            # design 0036, phase 2: the trail is on only for a broker with a trail (as Rust checks)
            self.best = r.f64()
            self.trail_on = r.bool()
            self.trail_d, self.floor = r.f64(), r.f64()
            r.check(self.trail or not self.trail_on, "a trail on a broker without one")
        for j in self._series_fields():
            self.latched[j], self.ages[j], self.seen[j] = r.f64(), r.f64(), r.bool()
            v, a = self.latched[j], self.ages[j]
            ok = (0.0 <= v < math.inf and (j < 2 or v < 100.0)) if self.seen[j] else (_isnan(v) and a == 0.0)
            r.check(ok and 0.0 <= a < 2.0 ** 53 and a == math.floor(a), "a broker's cost latch out of range")
        if self.acct:
            self._load_account(r)
        if self.roll:
            self.roll_cash, self.rolls, self.last_c = r.f64(), r.f64(), r.f64()
            self.expired = r.bool()
            r.check(self.rolls >= 0.0 and self.rolls == math.floor(self.rolls) and self.rolls < 2.0 ** 53,
                    "a broker's roll count out of range")
        if self.sizing:
            self.pend_size, self.pend_lot, self.pend_qty = r.f64(), r.f64(), r.f64()
            # a waiting entry's decided quantity is on its side and finite (0 only after a split), as Rust checks
            r.check(not self.at_decision or self.pend == 0.0
                    or (0.0 <= self.pend * self.pend_qty < math.inf), "a broker's decided size out of range")
        if self.trade:
            if not self.management:
                self.best = r.f64()
            self.t_bars, self.t_worst, self.r_unit, self.t_stop, self.t_target, self.t_pend = (r.f64() for _ in range(6))
            # in a position the bars since its fill are a whole number, flat there are none (as Rust checks)
            r.check(_isnan(self.t_bars) if self.qty == 0.0
                    else 0.0 <= self.t_bars < 2.0 ** 53 and self.t_bars == math.floor(self.t_bars),
                    "a broker's bars in the trade out of range")
            r.check(self.t_pend in (-1.0, 0.0, 1.0), "a broker's pending side out of range")
        if self.scaling:
            self._load_scaling(r)
        if self.delay:
            at = r.f64()
            r.check(0.0 <= at < self.delay and at == math.floor(at) and math.copysign(1.0, at) > 0.0,  # as Rust: not -0.0
                    "a broker's delay line out of range")
            self.d_at = int(at)
            self.line = [[r.f64() for _ in self.d_pos] for _ in range(self.delay)]

    _MARGIN_STATE = ("i_l", "i_s", "m_l", "m_s")  # the rates read at the last close
    _FINANCING_STATE = ("fin", "t_prev", "g_skip", "cum_funding", "cum_borrow", "cum_carry")
    _DIVIDEND_STATE = ("div",)  # design 0020, phase 4: the open trade's dividends
    _ENTRY_ORDER_STATE = ("pend_trigger", "age")  # design 0036: the resting stop level and the entry's age

    def _extra_state(self) -> tuple:
        """Designs 0020's, 0022's and 0036's float state, after design 0021's, in bit order: only for brokers with
        those blocks (design 0020's splits keep the open reference's pending factor only with capacity; design
        0039's percent costs keep none; design 0036 phase 2's, with its flag, is saved after)."""
        return ((("ref_q",) if self.split and self.capacity else ())
                + (self._MARGIN_STATE if self.margin else ()) + (self._FINANCING_STATE if self.financing else ())
                + (self._DIVIDEND_STATE if self.dividend else ())
                + (self._ENTRY_ORDER_STATE if self.entry_orders else ()))


# --- the portfolio broker (design 0015) ----------------------------------------
# One cross-lane node, `portfolio`: target weights per instrument, one shared
# cash account. Args per lane: open, close, weight, rebalance, delist, lot, t
# (an empty slot is a constant NaN). Params, in order: capital, fill model
# (0 next open, 1 the decision's close), adverse move per fill (slippage + half
# spread, price units), commission rate (of notional), commission per unit,
# commission per order, long only (0/1), max gross, cash buffer, borrow rate
# per year (a fraction), minimum notional, cost basis (0 solve, 1 pre-trade),
# absent lanes (0 hold, 1 trade at the last close); then, for open and close
# on a tick grid (phase 3, IR 11), the tick's numerator and denominator. With
# a tick, open and close arrive as tick counts, the adverse move is a whole
# number of ticks, and `mark`, `fill_price` and `delist_price` are tick counts
# (the program converts them at its outputs, as for the broker).
PORTFOLIO = "portfolio"
HOLD_WHOLE = 2.0  # `absent="hold"` since IR 27 (LUC-176): sized on the whole account; 0 before, less what is held aside
PORTFOLIO_FLAG_WORD = 15  # design 0020, phase 3: after the 13 params and the tick pair (0 0 off a grid)


def portfolio_flags(params) -> int:
    """A portfolio's flag word (design 0020, phase 3: design 0022's bits on the `portfolio` line), 0 without one."""
    return int(params[PORTFOLIO_FLAG_WORD]) if len(params) > PORTFOLIO_FLAG_WORD else 0


def portfolio_split(params) -> bool:
    """Whether a portfolio rescales its lanes across splits (flag bit 1: a per-lane arg, the bar's `_split`)."""
    return bool(portfolio_flags(params) & FLAG_SPLIT)


def portfolio_dividends(params) -> bool:
    """Whether a portfolio's lanes are paid cash dividends (phase 4, flag bit 4: a per-lane arg, the bar's `_cash`)."""
    return bool(portfolio_flags(params) & FLAG_DIVIDEND)


PORTFOLIO_LANE_OUTPUTS = ("units", "mark", "weight", "target", "order", "fill_qty", "fill_price", "fill_cost",
                          "fill_reason", "delist_qty", "delist_price", "delist_cost", "missed")
PORTFOLIO_ACCOUNT_OUTPUTS = ("equity", "cash", "gross", "net", "turnover", "costs", "borrow", "rebalanced",
                             "scaled", "clipped", "shortfalls", "stopped")
PORTFOLIO_OUTPUTS = PORTFOLIO_LANE_OUTPUTS + PORTFOLIO_ACCOUNT_OUTPUTS
PORTFOLIO_ARGS = ("open", "close", "weight", "rebalance", "delist", "lot", "t")
FILL_REBALANCE, FILL_LIQUIDATION, FILL_DELIST = 1.0, 2.0, 3.0  # fill_reason codes (a delisting is in delist_*)
FILL_REASONS = {FILL_REBALANCE: "rebalance", FILL_LIQUIDATION: "liquidation", FILL_DELIST: "delist"}
SOLVE_MAX_STEPS = 32
YEAR_US = 365.25 * 86_400_000_000.0  # borrow accrues per year of 365.25 days
SHORTFALL_TOL = 1e-12  # a cash shortfall smaller than this fraction of the buys is rounding, not a shortfall


# Lots (design 0015, D8). A lot is read as an exact decimal fraction p / q:
# the fewest decimal places k <= LOT_DECIMALS such that n / 10^k == lot for
# the nearest integer n <= 2^53 to lot * 10^k, in lowest terms (the way 0002
# reads a tick from its shortest spelling, D1 there). Rust: `portfolio::lot_scale`.
LOT_DECIMALS = 15
_POW10 = tuple(float(10 ** k) for k in range(LOT_DECIMALS + 1))


def lot_scale(lot):
    """The lot as ``(p, q)``, or None if it isn't a positive decimal with at
    most ``LOT_DECIMALS`` places and a numerator of at most 2^53."""
    if not (0.0 < lot < math.inf):
        return None
    for k in range(LOT_DECIMALS + 1):
        s = lot * _POW10[k]
        if s > MAX_TICKS:
            return None
        whole = math.floor(s)
        n = whole + (1.0 if s - whole >= 0.5 else 0.0)
        if n >= 1.0 and n / _POW10[k] == lot:
            p, q = int(n), 10 ** k
            g = math.gcd(p, q)
            return p // g, q // g
    return None


def lot_units(u, lot):
    """``u`` units rounded toward zero to a whole number of lots (D8), with
    0002 §4.4's float-noise snap: ``ticks.level_to_ticks`` with the lot as the
    tick, rounding up (toward zero) for a negative ``u``, down for a positive
    one, then ``(n * p) / q`` rounded once. A NaN or zero lot is fractional
    (``u`` as it is); a lot that isn't a readable positive decimal, or more
    than 2^53 lots, is NaN (no order). Rust: `portfolio::lot_units`."""
    if _isnan(lot) or lot == 0.0 or u == 0.0:
        return u
    scale = lot_scale(lot)
    if scale is None:
        return NAN
    n = level_to_ticks(u, scale[0], scale[1], u < 0.0)
    if not abs(n) <= MAX_TICKS:
        return NAN
    return ticks_to_price(n, scale[0], scale[1])


LOT_NOISE = 2.0 ** -20  # of a lot: a difference this small is the rounding of ``units + order``, never an order


def lot_noise(d, target, lot) -> bool:
    """Whether the order ``d``, a ``target`` in whole lots less the units held, is only float noise: the units already
    are that many lots. A fill leaves ``units + order`` at most half an ulp of the larger one off its lots: under
    ``LOT_NOISE`` of a lot for positions up to 2^32 lots, while a real order is a lot or more. A target of 0 always
    trades, so a close is exact. Rust: `portfolio::lot_noise`."""
    return target != 0.0 and d != 0.0 and lot > 0.0 and abs(d) <= lot * LOT_NOISE  # False for a NaN lot


ORDER_NOISE = 2.0 ** -40  # of an instrument's share of the account's size, or of that size in an instrument already
# held: money this small is the rounding of the account's sums, never an order. On random portfolios the rounding stays below 1e-14 and real orders start at 1e-11


def solve_equity(T, w, c, idx, k, cost, base=None) -> float:
    """The equity left after a rebalance's costs (design 0015, §5.3): the fixed
    point of ``f(x) = T - sum_i cost(i, w_i * x - c_i)`` over the lanes
    ``idx[:k]`` (``w_i * base(x)`` with ``base``, the size the weights apply to
    when a holding is held aside, LUC-176), summed in lane order with Neumaier
    compensation. Iterates
    ``x0 = T, x_{n+1} = f(x_n)`` and stops when ``x_{n+1} == x_n``; on a
    two-cycle of adjacent floats (``x_{n+1} == x_{n-1}``) it takes
    ``min(x_n, x_{n+1})``; after ``SOLVE_MAX_STEPS`` steps the minimum of the
    last two. The result depends on the inputs only, so every engine and
    schedule gets the same bits."""
    def f(x):
        acc = _Neumaier()
        b = x if base is None else base(x)
        for m in range(k):
            i = idx[m]
            acc.add(cost(i, w[i] * b - c[i]))
        return T - acc.value()

    prev, x = NAN, T
    for _ in range(SOLVE_MAX_STEPS):
        nxt = f(x)
        if nxt == x:
            return nxt
        if nxt == prev:
            return two_cycle(x, nxt)
        prev, x = x, nxt
    return two_cycle(prev, x)


def two_cycle(a, b) -> float:
    """The solve's tie-break between its last two iterates: the smaller, the
    more conservative equity (fewer units bought)."""
    return a if a <= b else b


class Portfolio:
    """Target weights and one shared cash account over N lanes (design 0015).

    The specification the Rust kernel mirrors (phase 2): every array below has
    one slot per lane and grows only in ``add_lanes``; ``row`` is the one row
    function both schedules run (``portfolio_row`` in §5.1), and nothing in it
    depends on how many lanes exist beyond those that hold units, have a mark
    or are present. Each row:

    At the open (``fills="tradingview"``):
      1. a liquidation flagged at the previous close closes every position;
         otherwise the pending orders fill, every sell (lane order), then
         every buy (lane order), at ``open +- adv``. A lane with an order that
         isn't tradable loses the order (``missed``). In a cash account
         (long only, ``max_gross <= 1``) the buys are scaled by one factor
         when the cash after the sells can't pay for them (W0906):
         ``k = (cash - F) / (needed - F)``, with ``F`` the buys' per-order
         commissions, which don't shrink with the quantity. Cash that is only
         rounding (``ORDER_NOISE``) buys nothing.
    At the close:
      2. a delisting lane holding units closes at the close (``delist_*``);
      3. each present lane with a non-NaN close marks to it; equity is cash
         plus the lanes' ``units * mark``, in lane order with compensation;
      4. borrow interest on short notional and negative cash, if any;
      5. with ``fills="close"``, a pending liquidation closes everything here;
         else, if ``rebalance`` is true in any present lane, the targets:
         weights (NaN is 0; clipped at 0 when long only, W0905), scaled down
         to ``max_gross`` (W0904), times ``1 - cash_buffer``; the absent
         lanes' holdings are kept, and the others share what ``max_gross``
         leaves (LUC-176); the equity after costs is solved for
         (``solve_equity``); orders are ``w * V' / close - units``. They wait
         for the next open, or fill now at the close with ``fills="close"``;
      6. equity at or below zero flags a liquidation and stops the portfolio.

    A lane is *tradable* on a row when it is present with a non-NaN open and
    close. With ``absent="last_close"`` a lane that isn't tradable but has a
    mark trades at its mark instead (weight 0 at a decision)."""

    def __init__(self, params, overflow=None):
        (capital, fills, self.adv, self.c_rate, self.c_unit, self.c_order, long_only, self.max_gross,
         self.buffer, self.borrow_rate, self.min_notional, cost_basis, absent) = params[:13]
        self.tick = tuple(int(v) for v in params[13:15])  # (p, q) on a tick grid (phase 3), else ()
        if self.tick == (0, 0):  # a flag word's line writes the pair off a grid too (design 0020)
            self.tick = ()
        flags = portfolio_flags(params)
        if flags & ~(FLAG_SPLIT | FLAG_DIVIDEND):
            raise ValueError(f"portfolio flag word {flags}: only bits 1 (splits) and 4 (cash dividends, design 0020) are "
                             "supported")
        if len(params) not in ((13, 15) if not flags else (16,)):
            raise ValueError(f"a portfolio has 13 params, 15 on a tick grid, or 16 with a flag word, not {len(params)}")
        self.split = bool(flags & FLAG_SPLIT)  # design 0020, phase 3: a per-lane arg, the bar's `_split`
        self.dividend = bool(flags & FLAG_DIVIDEND)  # phase 4: one more after it, the bar's `_cash`
        self.overflow = overflow if overflow is not None else _Overflow()
        # The batch schedule labels an overflow with the long row of the lane it happens in
        # (`row_of(j)`); the row schedule leaves the row alone, as Rust's does.
        self.row_of = None
        self.at_close = fills == 1.0
        self.long_only = long_only != 0.0
        self.pre_trade = cost_basis == 1.0
        self.last_close = absent == 1.0
        self.whole = absent == HOLD_WHOLE  # LUC-176: sized on the whole account (IR 27); 0: a program saved before
        self.cash_account = self.long_only and self.max_gross <= 1.0
        self.n = 0
        # per-lane state
        self.units: list = []
        self.mark: list = []      # the last non-NaN close; NaN before the first
        self.pending: list = []   # the order waiting for the next open (units, signed)
        self.pend_comm: list = []  # its commission, with cost_basis="pre_trade"
        self.pend_lot: list = []  # with absent="last_close", the lot it was sized with (0: none)
        self.missed: list = []
        # per-lane scratch, sized with the lanes
        self._w: list = []
        self._c: list = []
        self._px: list = []
        self._q: list = []
        self._comm: list = []
        self._idx: list = []
        self._lot: list = []
        self._dust = 0.0  # `ORDER_NOISE` of the account's size on this decision (times a weight: `_noise`)
        # account
        self.cash = float(capital)
        self.last_t = NAN
        self.stopped = False
        self.liquidating = False
        self.costs = 0.0
        self.borrowed = 0.0
        self.scaled = 0
        self.clipped = 0
        self.shortfalls = 0

    def add_lanes(self, n: int) -> None:
        """Grow to ``n`` lanes; each new lane holds nothing and has no mark."""
        while self.n < n:
            for arr, v in ((self.units, 0.0), (self.mark, NAN), (self.pending, 0.0), (self.pend_comm, 0.0),
                           (self.pend_lot, 0.0), (self.missed, 0.0), (self._w, 0.0), (self._c, 0.0),
                           (self._px, NAN), (self._q, 0.0),
                           (self._comm, 0.0), (self._idx, 0), (self._lot, NAN)):
                arr.append(v)
            self.n += 1

    # --- snapshots (design 0015 §12, 0006 D7): Rust's `Portfolio::save` --------------
    # The state: the lane count, then lane by lane its units, mark (NaN: no mark
    # yet), pending order, the pending order's commission and missed count, then
    # the account: cash, the last timestamp, the costs and borrow so far, the
    # stopped and liquidating flags, and the scaled, clipped and shortfall
    # counters. The scratch arrays (`_w` ... `_idx`) are rewritten before they
    # are read on every row, so they are not state. With absent="last_close" (never
    # live from Python) and an order waiting that was sized in lots, 2 is added to
    # the stopped flag and each lane's lot follows the counters.
    _LANE = ("units", "mark", "pending", "pend_comm", "missed")

    def save(self, w) -> None:
        w.u64(self.n)
        for j in range(self.n):
            for name in self._LANE:
                w.f64(getattr(self, name)[j])
        for v in (self.cash, self.last_t, self.costs, self.borrowed):
            w.f64(v)
        lots = [self.pend_lot[j] if self.pending[j] != 0.0 else 0.0 for j in range(self.n)]
        kept = any(v != 0.0 for v in lots)
        w.u8(int(self.stopped) + 2 * kept)
        w.bool(self.liquidating)
        for v in (self.scaled, self.clipped, self.shortfalls):
            w.u64(v)
        if kept:
            for v in lots:
                w.f64(v)

    def load(self, r, lanes: int) -> None:
        """Load into a fresh portfolio of ``lanes`` lanes (the stream's); another count is corrupt."""
        n = r.u64()
        r.check(n == lanes and n == self.n, "a portfolio's lane count differs from the stream's")
        for j in range(n):
            for name in self._LANE:
                getattr(self, name)[j] = r.f64()
        self.cash, self.last_t, self.costs, self.borrowed = r.f64(), r.f64(), r.f64(), r.f64()
        flags = r.u8()
        r.check(flags <= (3 if self.last_close else 1), "a flag that is neither 0 nor 1")
        self.stopped, self.liquidating = flags & 1 == 1, r.bool()
        self.scaled, self.clipped, self.shortfalls = r.u64(), r.u64(), r.u64()
        if flags & 2:
            self.pend_lot[:] = [r.f64() for _ in range(n)]

    # --- pieces --------------------------------------------------------------------
    def _p(self, x) -> float:
        """A raw price (a tick count on a tick grid; a mark after a split, a fraction of one) as a price."""
        return count_to_price(x, *self.tick) if self.tick else x

    def _money(self, u, x) -> float:
        """The notional of ``u`` units at raw price ``x``: ``u * x``, or on a
        tick grid 0002 §4.4's ``(u * (n * p)) / q``, the integer product
        rounded once (the broker's ``_money_move``; Rust's ``TickScale::money_move``)."""
        if not self.tick:
            return u * x
        if _isnan(x):
            return NAN
        p, q = self.tick
        if _fractional(x):  # design 0020: a mark after a split, a fraction of a tick
            return (u * (x * p)) / q
        return (u * (int(x) * p)) / q

    def _comm_at(self, q, px) -> float:
        """0014's commission on ``q`` units filled at ``px`` (the broker's ``_comm``, point value 1)."""
        a = abs(q)
        return ((a * 1.0) * abs(px)) * self.c_rate + a * self.c_unit + self.c_order

    def _cost(self, i, d) -> float:
        """The cost of trading notional ``d`` (signed) in lane ``i`` at ``_px[i]``: ``_commission`` plus the adverse
        move on every unit."""
        q, side = self._trade(i, d)
        return 0.0 if q == 0.0 else self._comm_at(q, self._p(self._px[i] + side * self.adv)) + self._money(q, self.adv)

    def _commission(self, i, d) -> float:
        """The commission part of ``_cost``, at the fill price (the pre-trade basis books it on each fill)."""
        q, side = self._trade(i, d)
        return 0.0 if q == 0.0 else self._comm_at(q, self._p(self._px[i] + side * self.adv))

    def _pre_cost(self, i, d) -> float:
        """What the order for a change of ``d`` of money in lane ``i`` is charged on the pre-trade basis: the
        commission estimated before the costs, in ``_comm``, or its own if there was none, plus the adverse move on
        its units."""
        q, side = self._trade(i, d)
        if q == 0.0:
            return 0.0
        comm = self._comm[i] if self._comm[i] != 0.0 else self._comm_at(q, self._p(self._px[i] + side * self.adv))
        return comm + self._money(q, self.adv)

    def _trade(self, i, d) -> tuple:
        """The units and the side that a change of ``d`` of money in lane ``i`` pays for: without a commission per
        order, ``d`` as it is; with one, the order that ``d`` makes (§14). At a price at or below 0 a notional gives no
        number of units, and the only order is the one that closes the lane (LUC-173)."""
        p = self._p(self._px[i])
        if not p > 0.0:
            return self._closing(i)
        if d == 0.0:
            return 0.0, 1.0
        q = self._order(i, d, p) if self.c_order != 0.0 else 0.0 if self._noise(i, d) else d / p
        return abs(q), 1.0 if q > 0.0 else -1.0

    def _order(self, i, d, p) -> float:
        """The order, in units, for a change of ``d`` of money in lane ``i`` at the price ``p``: with a lot, the target
        rounded to it less the units held. 0 for noise, and for an order that the minimum notional drops. ``_decide``
        does the same with its last targets."""
        u, lot, q = self.units[i], self._lot[i], d / p
        if not (_isnan(lot) or lot == 0.0):
            target = 0.0 if self._w[i] == 0.0 else lot_units(u + q, lot)
            q = target - u
            if _isnan(q) or lot_noise(q, target, lot):  # NaN: a lot that can't be applied makes no order
                return 0.0
        elif self._noise(i, d):
            return 0.0
        return 0.0 if self.min_notional > 0.0 and abs(self._money(q, self._px[i])) < self.min_notional else q

    def _noise(self, i, d) -> bool:
        """Whether an order for ``d`` of money in lane ``i`` is only float noise: the lane is at its target already, and
        the target, its weight's share of the account's sum, is rounded as that sum is. In a lane that holds units, so
        is what is worth no more than the rounding of the whole account: a small position keeps the rounding of a large
        one it was cut from. No order is sent for it and it costs nothing. A target of 0 always trades, so a close is
        exact, and so does an opening from 0 units. ``d`` is from the units held, so steps too small to trade add up.
        With a lot, an order is whole lots, however little they are worth: ``d`` is noise if it makes none."""
        w, u, lot = abs(self._w[i]), self.units[i], self._lot[i]
        if not (w != 0.0 and abs(d) <= self._dust * (1.0 if u != 0.0 and w < 1.0 else w)):
            return False
        if _isnan(lot) or lot == 0.0:
            return True
        target = lot_units(u + d / self._p(self._px[i]), lot)
        return target == u or lot_noise(target - u, target, lot)

    def _closing(self, i) -> tuple:
        """The units and the side of closing lane ``i``: the only order at a price at or below 0 (LUC-173), where a
        notional gives no number of units."""
        u = self.units[i]
        return abs(u), 1.0 if u < 0.0 else -1.0

    def _sizable(self, i, x, most) -> bool:
        """Whether weight ``x`` (not 0) can be turned into units of lane ``i`` at ``_px[i]`` (LUC-173): the price is
        above 0, and not so small that the units or their cost overflow, for at most ``max_gross`` of ``most``, which
        the equity to size with never exceeds."""
        p = self._p(self._px[i])
        if not p > 0.0:
            return False
        d = min(abs(x), self.max_gross) * most
        return not math.isfinite(d) or (math.isfinite(d / p) and math.isfinite(self._cost(i, d)))

    def _account(self) -> float:
        """cash + sum(units * mark) over lanes holding units, in lane order (Neumaier)."""
        acc = _Neumaier()
        acc.add(self.cash)
        for j in range(self.n):
            if self.units[j] != 0.0:
                acc.add(self._money(self.units[j], self.mark[j]))
        return acc.value()

    def _at(self, j) -> None:
        """Point the overflow counter at lane ``j``'s row (the batch schedule's label)."""
        if self.row_of is not None:
            self.overflow.row = self.row_of(j)

    def _lot_failed(self, j) -> None:
        """D8: lane ``j``'s lot can't be applied (it isn't a readable decimal, or
        the position is beyond 2^53 lots), so it gets no order; counted with the
        fixed-point overflows, so the run warns."""
        self._at(j)
        self.overflow.record()

    def _fill(self, j, q, raw, comm, reason, out, slot) -> None:
        """Fill ``q`` units of lane ``j`` at ``raw`` moved by ``adv`` against the
        trader; ``comm`` NaN means 0014's commission on this fill."""
        side = 1.0 if q > 0.0 else -1.0
        if self.tick:
            self._at(j)
        px = self.overflow.checked(int(raw) + int(side * self.adv)) if self.tick else raw + side * self.adv
        if _isnan(comm):
            comm = self._comm_at(q, self._p(px))
        self.cash = (self.cash - self._money(q, px)) - comm
        self.units[j] = self.units[j] + q
        self.costs += comm
        o = out[j]
        o[slot], o[slot + 1], o[slot + 2] = q, px, comm
        if slot == 5:
            o[8] = reason

    def _fill_orders(self, q, comm, reason, out, lot) -> None:
        """Fill ``q[j]`` units of each lane at ``_px[j]`` (``comm[j]`` NaN: 0014's
        commission): every sell, then every buy, each in lane order (§5.4). In a cash account, buys the
        cash after the sells can't pay for are scaled by one common factor, then rounded toward
        zero to the lane's lot (``lot[j]``, NaN for none) and dropped below ``min_notional``."""
        self._fill_sells(q, comm, reason, out)
        self._fill_buys(q, comm, reason, out, lot)

    def _fill_sells(self, q, comm, reason, out) -> None:
        for j in range(self.n):
            if q[j] < 0.0:
                self._fill(j, q[j], self._px[j], comm[j], reason, out, 5)

    def _fill_buys(self, q, comm, reason, out, lot) -> None:
        n = self.n
        k = 1.0
        if self.cash_account and reason == FILL_REBALANCE:
            needed = _Neumaier()
            fixed = _Neumaier()  # per-order commissions: they don't shrink with the quantity
            any_buy = False
            for j in range(n):
                if q[j] > 0.0:
                    any_buy = True
                    px = self._px[j] + self.adv
                    if _isnan(comm[j]):
                        c = self._comm_at(q[j], self._p(px))
                        fixed.add(self.c_order)
                    else:
                        c = comm[j]  # a pre-trade commission scales with the fill
                    needed.add(self._money(q[j], px) + c)
            need = needed.value()
            if any_buy and need - self.cash > SHORTFALL_TOL * need:
                f = fixed.value()
                size = _Neumaier()  # the account's size, which the cash was rounded on (not what the buys need)
                size.add(abs(self.cash))
                for j in range(n):
                    if self.units[j] != 0.0:
                        size.add(abs(self._money(self.units[j], self.mark[j])))
                spare = self.cash - f
                k = spare / (need - f) if spare > ORDER_NOISE * size.value() else 0.0  # noise: the cash has run out
                self.shortfalls += 1
        for j in range(n):
            if q[j] > 0.0:
                qj, cj = q[j], comm[j]
                if k != 1.0:
                    qj = qj * k
                    cj = cj * k  # NaN stays NaN: 0014's commission on the scaled fill
                    # D8: the position after a scaled buy is rounded toward zero to the lane's lot
                    # (the order is that position minus the units held), and the buy is dropped below the
                    # minimum notional at the close it was sized at (the lane's mark, before this row marks)
                    if not (_isnan(lot[j]) or lot[j] == 0.0):
                        target = lot_units(self.units[j] + qj, lot[j])
                        qj = target - self.units[j]
                        if lot_noise(qj, target, lot[j]):
                            qj = 0.0
                        if _isnan(qj):
                            self._lot_failed(j)
                    if qj > 0.0 and self.min_notional > 0.0 and abs(self._money(qj, self.mark[j])) < self.min_notional:
                        qj = 0.0
                if qj > 0.0:
                    self._fill(j, qj, self._px[j], cj, reason, out, 5)

    def _price(self, j, present, o, c) -> float:
        """The raw price lane ``j`` trades at on this row, or NaN if it can't trade. A mark after a split is a
        fraction of a tick on a grid (design 0020): a fill there is at its nearest tick."""
        if present[j] and not _isnan(o[j]) and not _isnan(c[j]):
            return c[j] if self.at_close else o[j]
        if self.last_close and not _isnan(self.mark[j]):
            if self.tick and _fractional(self.mark[j]):
                return self.overflow.checked(price_to_ticks(self._p(self.mark[j]), *self.tick, NEAREST_TIES_UP))
            return self.mark[j]
        return NAN

    def _split(self, j, q, o, lot) -> None:
        """Lane ``j``'s split of ``q`` new shares per old, before anything else on the row (design 0020, §6.3):
        its units and its pending order times ``q``, its mark divided by ``q``. With a lot (``Weights(lot=)``)
        the units and the order are rounded toward zero to whole lots, and the units' remainder is paid in cash at
        the row's raw open (cash in lieu; at the mark when the lane has no open), without costs."""
        u = self.units[j] * q
        self.mark[j] = self.mark[j] / q
        held = u
        if not (_isnan(lot) or lot == 0.0):
            r = lot_units(u, lot)
            if not _isnan(r):
                held = r
        if held != u:
            px = o if not _isnan(o) else self.mark[j]
            self.cash = self.cash + self._money(u - held, px)
        self.units[j] = held
        if self.pending[j] != 0.0:
            d = self.pending[j] * q
            if not (_isnan(lot) or lot == 0.0):
                r = lot_units(d, lot)
                d = d if _isnan(r) else r
            self.pending[j] = d

    def _liquidate(self, present, o, c, out) -> None:
        q, comm = self._q, self._comm
        for j in range(self.n):
            q[j], comm[j] = 0.0, NAN
            if self.units[j] != 0.0:
                px = self._price(j, present, o, c)
                self._px[j] = px
                if not _isnan(px):
                    q[j] = -self.units[j]
        self._fill_orders(q, comm, FILL_LIQUIDATION, out, None)
        if all(u == 0.0 for u in self.units):
            self.liquidating = False

    # --- the row ---------------------------------------------------------------------
    def row(self, present, o, c, w, reb, dl, lot, t, *more) -> None:
        """One row over the lanes: ``present`` and the args are per-lane lists
        (only present lanes' values are read; ``lot`` NaN or 0 is fractional
        units), then with flag bit 1 the split and with bit 4 the cash
        dividend per share (design 0020); the last of
        ``more``, ``out[j]``, is lane j's output list (``PORTFOLIO_OUTPUTS``),
        written for present lanes only."""
        out = more[-1]
        n = self.n
        if self.split or self.dividend:  # design 0020, §6.3: each present lane's split, then its cash dividend, before
            for j in range(n):           # anything else on the row
                if not present[j]:
                    continue
                q = split_ratio(more[0][j]) if self.split else 1.0
                if q != 1.0:
                    self._split(j, q, o[j], lot[j])
                d = dividend_cash(more[-2][j]) if self.dividend else 0.0
                if d != 0.0 and self.units[j] != 0.0:  # phase 4: on the units held into the bar; a short pays it
                    self.cash = self.cash + self.units[j] * d
        nl = len(PORTFOLIO_LANE_OUTPUTS)
        for j in range(n):
            if present[j]:
                oj = out[j]
                for m in range(nl):
                    oj[m] = NAN
                oj[8] = 0.0
        q, comm, px = self._q, self._comm, self._px

        # 1. the open
        if not self.at_close:
            if self.liquidating:
                self._liquidate(present, o, c, out)
            else:
                for j in range(n):
                    q[j], comm[j] = 0.0, NAN
                    if self.pending[j] != 0.0:
                        px[j] = self._price(j, present, o, c)
                        if _isnan(px[j]):
                            self.missed[j] += 1.0
                        else:
                            q[j] = self.pending[j]
                            if self.pre_trade:
                                comm[j] = self.pend_comm[j]
                        self.pending[j], self.pend_comm[j] = 0.0, 0.0
                self._fill_orders(q, comm, FILL_REBALANCE, out, self._lots(present, lot))

        # 2. delistings: close at the close
        for j in range(n):
            if present[j] and not _isnan(dl[j]) and dl[j] != 0.0 and self.units[j] != 0.0:
                if not _isnan(o[j]) and not _isnan(c[j]):
                    self._fill(j, -self.units[j], c[j], NAN, FILL_DELIST, out, 9)

        # 3. mark to market
        for j in range(n):
            if present[j] and not _isnan(c[j]):
                self.mark[j] = c[j]
        # 4. borrow
        if self.borrow_rate > 0.0:
            tt = next((t[j] for j in range(n) if present[j]), NAN)
            if not _isnan(tt) and not _isnan(self.last_t):
                short = _Neumaier()
                for j in range(n):
                    v = self._money(self.units[j], self.mark[j]) if self.units[j] != 0.0 else 0.0
                    if self.units[j] < 0.0:  # LUC-175: shorts only, on the size of their value
                        short.add(abs(v))
                if self.cash < 0.0:
                    short.add(-self.cash)
                interest = self.borrow_rate * ((tt - self.last_t) / YEAR_US) * short.value()
                self.cash -= interest
                self.borrowed += interest
            if not _isnan(tt):
                self.last_t = tt
        equity = self._account()

        # 5. a liquidation at the close, or the rebalance decision
        turnover, rebalanced = NAN, 0.0
        if self.at_close and self.liquidating:
            self._liquidate(present, o, c, out)
        elif not self.stopped and self._rebalancing(present, reb):
            rebalanced = 1.0
            lots = self._lots(present, lot)
            turnover = self._decide(present, o, c, w, dl, lots, equity, out)
            if self.at_close:
                self._fill_orders(q, comm, FILL_REBALANCE, out, lots)

        # 6. the account, and the bust check
        equity = self._account()
        if equity <= 0.0 and not self.stopped:
            self.stopped = True
            for j in range(n):
                self.pending[j], self.pend_comm[j] = 0.0, 0.0
            self.liquidating = any(u != 0.0 for u in self.units)
        gross, net = _Neumaier(), _Neumaier()
        for j in range(n):
            if self.units[j] != 0.0:
                v = self._money(self.units[j], self.mark[j])
                gross.add(abs(v))
                net.add(v)
        acct = (equity, self.cash, gross.value(), net.value(), turnover, self.costs, self.borrowed, rebalanced,
                float(self.scaled), float(self.clipped), float(self.shortfalls), 1.0 if self.stopped else 0.0)
        for j in range(n):
            if not present[j]:
                continue
            oj = out[j]
            u = self.units[j]
            oj[0], oj[1] = u, self.mark[j]
            oj[2] = 0.0 if u == 0.0 else _div(self._money(u, self.mark[j]), equity)  # equity 0: as IEEE (Rust)
            oj[4] = self.pending[j]
            oj[12] = self.missed[j]
            oj[nl:] = acct

    def _lots(self, present, lot) -> list:
        """Each lane's lot on this row: its ``lot`` arg if present. An absent lane's arg isn't read: with
        ``absent="last_close"``, where it can still trade, its lot is the one its order was sized with; else 0
        (fractional). Scratch, sized with the lanes."""
        lots = self._lot
        for j in range(self.n):
            lots[j] = lot[j] if present[j] else self.pend_lot[j]
        return lots

    def _rebalancing(self, present, reb) -> bool:
        """D2: the row rebalances when ``rebalance`` is true in any present lane."""
        return any(present[j] and not _isnan(reb[j]) and reb[j] != 0.0 for j in range(self.n))

    def _only_closes(self, k, equity) -> float:
        """The orders of a row with nothing to size with, and a price at or below 0 (LUC-173) or a holding held
        aside (LUC-176): the lanes of ``_idx[:k]`` whose target is 0 are closed, the others keep their units.
        Returns the turnover (NaN if no lane is closed)."""
        traded, closes = _Neumaier(), False
        for m in range(k):
            i = self._idx[m]
            if self._w[i] != 0.0:
                continue
            d = -self.units[i]
            closes = True
            traded.add(abs(self._c[i]))
            if self.min_notional > 0.0 and abs(self._money(d, self._px[i])) < self.min_notional:
                d = 0.0
            if self.pre_trade:
                self._comm[i] = self._commission(i, -self._c[i])
            if self.at_close:
                self._q[i] = d
            else:
                self.pending[i] = d
                self.pend_comm[i] = self._comm[i] if self.pre_trade else 0.0
        return traded.value() / equity if closes else NAN

    def _base(self, gross, aside):
        """What the weights apply to when holdings of size ``aside`` are held aside (LUC-176): the equity ``x``, but
        no more than leaves the exposure within ``max_gross``, ``gross * base + aside <= max_gross * x``, and at
        least 0. ``gross`` is the weights' size after ``max_gross``."""
        most = self.max_gross

        def base(x):
            if gross == 0.0:
                return x
            b = (most * x - aside) / gross
            return x if b >= x else (b if b > 0.0 else 0.0)
        return base

    def _decide(self, present, o, c, w, dl, lot, equity, out) -> float:
        """Step 5: set the orders (``_q`` and ``_comm``, or ``pending``), write
        each lane's ``target``, and return the turnover (NaN if no trade)."""
        n = self.n
        ww, cv, px, q, comm, idx = self._w, self._c, self._px, self._q, self._comm, self._idx
        part = 0  # participating lanes, in lane order, go to idx[:part]
        clipped = False
        self._dust = 0.0
        most = _Neumaier()  # LUC-173: the equity plus every holding's size, at least what the targets are sized on
        most.add(equity)
        for j in range(n):
            if self.units[j] != 0.0:
                most.add(abs(self._money(self.units[j], self.mark[j])))
        unpriced = False  # a price at or below 0, or too small to size at, on this row
        gross = _Neumaier()
        for j in range(n):
            q[j], comm[j], ww[j] = 0.0, NAN, 0.0
            if present[j] and not _isnan(o[j]) and not _isnan(c[j]):
                x = w[j]
                if _isnan(x) or (not _isnan(dl[j]) and dl[j] != 0.0):
                    x = 0.0
                if self.long_only and x < 0.0:
                    x, clipped = 0.0, True
                px[j] = c[j]
                if x != 0.0 and not self._sizable(j, x, most.value()):
                    unpriced = True
                    continue  # LUC-173: no size at this price, so no order: held aside, as an absent lane
            elif self.last_close and not _isnan(self.mark[j]):
                x, px[j] = 0.0, self.mark[j]
            else:
                unpriced = unpriced or (self.units[j] != 0.0 and self.mark[j] <= 0.0)
                continue
            unpriced = unpriced or px[j] <= 0.0
            ww[j] = x
            idx[part] = j
            part += 1
            if x != 0.0:
                gross.add(abs(x))
        if clipped:
            self.clipped += 1
        g = gross.value()
        scale = 1.0
        if g > self.max_gross:
            scale = self.max_gross / g
            self.scaled += 1
        keep = 1.0 - self.buffer
        held = _Neumaier()  # the value of lanes that don't take part (absent), held aside
        aside = _Neumaier()  # and its size (LUC-176)
        m = 0
        k = 0
        for j in range(n):
            if m < part and idx[m] == j:
                m += 1
                if scale != 1.0:
                    ww[j] = ww[j] * scale
                ww[j] = ww[j] * keep
                cv[j] = self._money(self.units[j], px[j])
                out[j][3] = ww[j]
                if ww[j] != 0.0 or self.units[j] != 0.0:
                    idx[k] = j  # the solve's lanes: idx[:k] (k <= m, so participants not yet read stay intact)
                    k += 1
            elif self.units[j] != 0.0:
                v = self._money(self.units[j], self.mark[j])
                aside.add(abs(v))
                if not (unpriced and v < 0.0):  # LUC-173: a holding worth less than 0 adds nothing to size with
                    held.add(v)
        if equity <= 0.0:
            return NAN  # a bust account doesn't rebalance (step 6 liquidates it)
        self._dust = ORDER_NOISE * most.value()
        T, base = equity - held.value(), None
        closes = unpriced  # with nothing to size with, the targets of 0 still close
        if self.whole and not unpriced:  # LUC-176; a row with a price at or below 0 keeps LUC-173's rule
            T = equity
            if aside.value() > 0.0:
                closes = True
                base = self._base(min(g, self.max_gross), aside.value())
        if T <= 0.0:
            return self._only_closes(k, equity) if closes else NAN
        if self.pre_trade:
            x_cost = T if base is None else base(T)
            if self.c_order != 0.0:  # set aside what the orders are charged: the costs can make or undo one (§14)
                for m in range(k):
                    i = idx[m]
                    comm[i] = self._commission(i, ww[i] * x_cost - cv[i])
                v_after = solve_equity(T, ww, cv, idx, k, self._pre_cost, base)
            else:
                acc = _Neumaier()
                for m in range(k):
                    i = idx[m]
                    acc.add(self._cost(i, ww[i] * x_cost - cv[i]))
                v_after = T - acc.value()
        else:
            v_after = (solve_equity(T, ww, cv, idx, k, self._cost) if base is None else
                       solve_equity(T, ww, cv, idx, k, self._cost, base))
            x_cost = v_after
        if not v_after > 0.0:
            return self._only_closes(k, equity) if closes else NAN
        if base is not None:  # what the weights apply to; each lane's `target` is its share of the account
            left, v_after = v_after, base(v_after)
            if not self.pre_trade:
                x_cost = v_after
            if v_after != left:
                for m in range(k):
                    out[idx[m]][3] = (ww[idx[m]] * v_after) / left
        traded = _Neumaier()
        for m in range(k):
            i = idx[m]
            traded.add(abs(ww[i] * x_cost - cv[i]))
            # D8: the target rounded toward zero to the lot; an order below the minimum notional
            # at this close is dropped (the lane keeps its units)
            # (a lane at a price at or below 0 is here only to be closed: its target is 0 units)
            p = self._p(px[i])
            target = lot_units((ww[i] * v_after) / p, lot[i]) if p > 0.0 else 0.0
            d = target - self.units[i]
            whole = not (_isnan(lot[i]) or lot[i] == 0.0)
            if lot_noise(d, target, lot[i]) if whole else self._noise(i, self._money(d, px[i])):
                d = 0.0
            # a lot in use that can't be applied: no order, counted; without a lot a NaN order stays NaN
            lot_nan = _isnan(d) and whole
            if lot_nan:
                self._lot_failed(i)
            if lot_nan or (d != 0.0 and self.min_notional > 0.0
                             and abs(self._money(d, px[i])) < self.min_notional):
                d = 0.0
            if self.pre_trade:
                if self.c_order == 0.0:
                    comm[i] = self._commission(i, ww[i] * x_cost - cv[i])
                elif comm[i] == 0.0 and d != 0.0:  # an order that only the costs make pays its own commission
                    comm[i] = self._comm_at(d, self._p(px[i] + (self.adv if d > 0.0 else -self.adv)))
            if self.at_close:
                q[i] = d
            else:
                self.pending[i] = d
                self.pend_comm[i] = comm[i] if self.pre_trade else 0.0
                self.pend_lot[i] = lot[i] if self.last_close and whole else 0.0
        return traded.value() / equity


class PortfolioOne:
    """The portfolio on one instrument, always present (a lane of one)."""

    def __init__(self, params, overflow=None):
        self.k = Portfolio(params, overflow)
        self.k.add_lanes(1)
        self.out = [[NAN] * len(PORTFOLIO_OUTPUTS)]

    def step(self, args) -> list:
        self.k.row([True], *([a] for a in args), self.out)
        return list(self.out[0])


# --- cross-sectional ops (design 0004, phase 2) -------------------------------
CS_OPS = {"cs_rank", "cs_mean", "cs_demean", "cs_zscore", "cs_count", "cs_top", "cs_bottom", "cs_sum", "cs_account",
          "cs_quantile", "cs_std", "cs_winsorize", "cs_bucket", "cs_reg"}
ACCOUNT = "cs_account"


def account_sum(held, n_sleeves, sleeve) -> float:
    """The account total of ``cs_account`` (design 0004, phase 5) over the
    lanes' held values (each lane's latest non-NaN value, NaN until it has
    one): the non-NaN ones summed in lane order with Neumaier compensation,
    then ``(n_sleeves - m) * sleeve`` for the sleeves no lane holds yet, when
    ``m`` lanes hold one and ``m < n_sleeves``. Only lanes holding a value are
    summed, so the total doesn't depend on how many not-yet-listed lanes the
    panel has: a backtest's grid and a live panel adding lanes as they list
    add the same numbers in the same order."""
    acc = _Neumaier()
    m = 0
    for v in held:
        if not _isnan(v):
            acc.add(v)
            m += 1
    n = int(n_sleeves)
    if n > m:
        acc.add(float(n - m) * sleeve)
    return acc.value()


def account_row(params, x, present, held) -> list:
    """One row of ``cs_account`` over N lanes: updates ``held`` (one value per
    lane) from the present lanes' non-NaN values, and returns the total for
    each present lane (NaN for absent ones)."""
    for j in range(len(x)):
        if present[j] and not _isnan(x[j]):
            held[j] = x[j]
    total = account_sum(held, params[0], params[1])
    return [total if p else NAN for p in present]


class AccountOne:
    """``cs_account`` on one instrument, always present (a lane of one)."""

    def __init__(self, params):
        self.params = params
        self.held = [NAN]

    def __call__(self, x, _by=NAN, _among=NAN):
        return account_row(self.params, [x], [True], self.held)[0]


def cs_slots(nodes, node) -> tuple[bool, bool]:
    """Whether a cs node has a ``by`` and an ``among`` series (an empty slot is a constant NaN)."""
    def given(a):
        n = nodes[a]
        return not (n.op == "const" and _isnan(n.params[0]))
    return given(node.args[1]), given(node.args[2])


def cs_node_row(nodes, node, col, present) -> list:
    """One timestamp of a cs node: ``col(a)`` gives the lanes' values of node ``a``."""
    has_by, has_among = cs_slots(nodes, node)
    y, by, among = node.args[:3]
    y, by, among = col(y), col(by) if has_by else None, col(among) if has_among else None
    if node.op != "cs_reg":
        return cs_row(node.op, node.params, y, by, among, present)
    absorb = nodes[node.args[3]]
    absorb = None if absorb.op == "const" and _isnan(absorb.params[0]) else col(node.args[3])
    return cs_reg_row(node.params, y, by, among, absorb, [col(a) for a in node.args[4:]], present)


def _lane_sum(x, lanes):
    """Neumaier sum of ``x`` over ``lanes``, in lane order (the windows' compensation)."""
    acc = _Neumaier()
    for j in lanes:
        acc.add(x[j])
    return acc.value()


SNAP_TOL = NEAREST_RANK_TOL  # 8 * 2^-52


def snap_floor(v) -> int:
    """``floor(v)``, but the whole number just above ``v`` when ``v`` is within a few ulps below it (design 0024,
    §3.2): ``0.29 * 100`` is 28.999999999999996 and gives 29. ``quantile_of``'s tolerance, with ``floor`` as the
    fallback instead of ``ceil``."""
    r = math.floor(v + 0.5)
    return r if abs(v - r) <= SNAP_TOL * max(v, 1.0) else math.floor(v)


def _cs_sorted(x, lanes) -> list:
    """The members in total order, ``(value, lane)``: -0.0 before +0.0 (design 0024, D9)."""
    return sorted(lanes, key=lambda j: (_tkey(x[j]), j))


def _cs_group(op, params, x, lanes, out) -> None:
    """One group of the cross-section: ``lanes`` (in lane order) are its members."""
    n = len(lanes)
    if op == "cs_count":
        for j in lanes:
            out[j] = float(n)
    elif op == "cs_quantile":
        v = quantile_of([x[j] for j in _cs_sorted(x, lanes)], params[0], int(params[1]))
        for j in lanes:
            out[j] = v
    elif op == "cs_winsorize":
        order = _cs_sorted(x, lanes)
        lo = x[order[snap_floor(params[0] * n)]]
        hi = x[order[n - 1 - snap_floor(params[1] * n)]]
        for j in lanes:
            out[j] = _min2(_max2(x[j], lo), hi)
    elif op == "cs_bucket":
        b = int(params[0])
        order = _cs_sorted(x, lanes)
        i = 0
        while i < n:
            k = i + 1
            while k < n and x[order[k]] == x[order[i]]:
                k += 1
            twice = i + 1 + k  # twice the average rank of positions i..k-1, a whole number
            v = float((b * twice + 2 * n - 1) // (2 * n))  # ceil(b * rank / n)
            for m in range(i, k):
                out[order[m]] = v
            i = k
    elif op in ("cs_sum", "cs_mean", "cs_demean", "cs_zscore", "cs_std"):
        total = _lane_sum(x, lanes)
        if op == "cs_sum":
            for j in lanes:
                out[j] = total
            return
        mean = total / n
        if op == "cs_mean":
            for j in lanes:
                out[j] = mean
        elif op == "cs_demean":
            for j in lanes:
                out[j] = x[j] - mean
        else:  # cs_zscore, cs_std: two-pass sample std, squares summed in lane order
            ddof = int(params[0])
            if n <= ddof or all(x[j] == x[lanes[0]] for j in lanes):
                # no spread is a spread of exactly 0, but infinities have none (inf - inf), as in pandas
                if op == "cs_std" and n > ddof and abs(x[lanes[0]]) != _INF:
                    for j in lanes:
                        out[j] = 0.0
                return  # too few values, or zero spread (exactly: a mean of equal values may round off them)
            acc = _Neumaier()
            for j in lanes:
                d = x[j] - mean
                acc.add(d * d)
            sd = _sqrt(acc.value() / (n - ddof))
            if op == "cs_std":
                for j in lanes:
                    out[j] = sd
                return
            if not (sd > 0.0):
                return  # the squares underflowed
            for j in lanes:
                out[j] = (x[j] - mean) / sd
    elif op == "cs_rank":
        order = sorted(lanes, key=lambda j: (x[j], j))  # (value, lane) pairs
        pct = params[0] != 0.0
        i = 0
        while i < n:
            k = i + 1
            while k < n and x[order[k]] == x[order[i]]:
                k += 1
            # positions i..k-1 (0-based) share the average of ranks i+1..k
            r = (i + 1 + k) / 2.0
            if pct:
                r = r / n
            for m in range(i, k):
                out[order[m]] = r
            i = k
    elif op in ("cs_top", "cs_bottom"):
        top = op == "cs_top"
        order = sorted(lanes, key=(lambda j: (-x[j], j)) if top else (lambda j: (x[j], j)))
        take = min(int(params[0]), n)
        for m, j in enumerate(order):
            out[j] = 1.0 if m < take else 0.0
    else:
        raise ValueError(f"unknown cross-sectional op {op!r}")


def cs_row(op, params, x, by, among, present) -> list:
    """One timestamp of a cross-sectional op over N lanes (lists of length N;
    ``by`` / ``among`` are None when not given). A lane is in the cross-section
    if it is present, its value is not NaN, its group is not NaN and ``among``
    is true; it is grouped by ``by``. Lanes outside get NaN. Members are always
    visited in lane order, so sums add the same numbers in the same order in
    every engine and schedule."""
    N = len(x)
    out = [NAN] * N
    groups: dict = {}
    for j in range(N):
        if not present[j] or _isnan(x[j]):
            continue
        if among is not None and (_isnan(among[j]) or among[j] == 0.0):
            continue
        g = None
        if by is not None:
            g = by[j]
            if _isnan(g):
                continue
            g = g + 0.0  # -0.0 and 0.0 are one group
        groups.setdefault(g, []).append(j)
    for lanes in groups.values():
        _cs_group(op, params, x, lanes, out)
    return out


# --- cross-sectional regression (design 0024, §3.4) -------------------------------
REG_SLOPE, REG_INTERCEPT, REG_FITTED, REG_RESIDUAL, REG_R2, REG_STATUS = range(6)
PIVOT_TOL = 2.0 ** -26  # a pivot at or below this share of its exposure's variation is collinear
# and so is an exposure whose variation is at or below this share of its own squares, about 1e-12 of its size: rounding
# around a constant, not a spread
LEVEL_TOL = 2.0 ** -80


def cs_reg_row(params, y, by, among, absorb, xs, present) -> list:
    """One timestamp of a cross-sectional regression of ``y`` on the exposures ``xs`` over N lanes. A lane is a
    member as in ``cs_row``, and also needs every exposure, and ``absorb`` if given, to be non-NaN. Lanes outside
    get NaN."""
    N = len(y)
    out = [NAN] * N
    groups: dict = {}
    for j in range(N):
        if not present[j] or _isnan(y[j]) or any(_isnan(x[j]) for x in xs):
            continue
        if among is not None and (_isnan(among[j]) or among[j] == 0.0):
            continue
        if absorb is not None and _isnan(absorb[j]):
            continue
        g = None
        if by is not None:
            g = by[j]
            if _isnan(g):
                continue
            g = g + 0.0  # -0.0 and 0.0 are one group
        groups.setdefault(g, []).append(j)
    for lanes in groups.values():
        _cs_reg_group(params, y, absorb, xs, lanes, out)
    return out


def _cs_reg_group(params, y, absorb, xs, lanes, out) -> None:
    """One group's fit, in design 0024's fixed order: ``lanes`` (in lane order) are its members."""
    kind, which, p, least = (int(v) for v in params)
    n = len(lanes)
    if absorb is None:
        parts = [lanes]
    else:  # each absorb group has its own intercept
        by_part: dict = {}
        for j in lanes:
            by_part.setdefault(absorb[j] + 0.0, []).append(j)
        parts = list(by_part.values())
    if n < max(least, len(parts) + p):
        return
    # 1. Shift by the part's first member, then centre: a constant exposure centres to exact zeros.
    yc, xc, ybar = {}, [{} for _ in range(p)], {}
    line = []  # each exposure's mean, for the intercept (one part only)
    for part in parts:
        py = y[part[0]]
        my = _shifted_mean(y, py, part)
        for j in part:
            yc[j] = (y[j] - py) - my
            ybar[j] = my + py
        for x, c in zip(xs, xc):
            px = x[part[0]]
            mx = _shifted_mean(x, px, part)
            for j in part:
                c[j] = (x[j] - px) - mx
            line.append(mx + px)
    # 2. The centred moments, each summed in lane order.
    C = [[_lane_dot(xc[a], xc[b], lanes) for b in range(a + 1)] for a in range(p)]
    c = [_lane_dot(xc[a], yc, lanes) for a in range(p)]
    # 3. LDL' without square roots.
    L, D = [[0.0] * p for _ in range(p)], [0.0] * p
    for j in range(p):
        s = 0.0
        for k in range(j):
            s += L[j][k] * L[j][k] * D[k]
        D[j] = C[j][j] - s
        # an absorbed group in which it is constant (one member, say) adds no variation, so none that is rounding
        live = lanes if absorb is None else [m for m in lanes if xc[j][m] != 0.0]
        level = LEVEL_TOL * _lane_dot(xs[j], xs[j], live)
        if not (D[j] > PIVOT_TOL * C[j][j] and C[j][j] > level):  # collinear, or constant, or infinite
            if kind == REG_STATUS:
                for m in lanes:
                    out[m] = 0.0
            return
        for i in range(j + 1, p):
            s = 0.0
            for k in range(j):
                s += L[i][k] * L[j][k] * D[k]
            L[i][j] = (C[i][j] - s) / D[j]
    # 4. Forward, diagonal, back.
    beta = [0.0] * p
    for i in range(p):
        s = 0.0
        for k in range(i):
            s += L[i][k] * beta[k]
        beta[i] = c[i] - s
    for i in range(p):
        beta[i] = beta[i] / D[i]
    for i in range(p - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, p):
            s += L[k][i] * beta[k]
        beta[i] -= s
    # 5. The outputs.
    if kind in (REG_FITTED, REG_RESIDUAL):
        for j in lanes:
            acc = _Neumaier()
            for b, x in zip(beta, xc):
                acc.add(b * x[j])
            fitted = ybar[j] + acc.value()
            out[j] = fitted if kind == REG_FITTED else y[j] - fitted
        return
    if kind == REG_SLOPE:
        v = beta[which]
    elif kind == REG_INTERCEPT:
        acc = _Neumaier()
        for b, m in zip(beta, line):
            acc.add(b * m)
        v = ybar[lanes[0]] - acc.value()
    elif kind == REG_R2:
        cyy = _lane_dot(yc, yc, lanes)
        if cyy <= 0.0:
            v = NAN
        elif p == 1:
            v = _div(c[0] * c[0], C[0][0] * cyy)
        else:
            acc = _Neumaier()
            for b, m in zip(beta, c):
                acc.add(b * m)
            v = acc.value() / cyy
        v = 0.0 if v < 0.0 else 1.0 if v > 1.0 else v
    else:
        v = 1.0
    for j in lanes:
        out[j] = v


def _shifted_mean(x, pivot, lanes):
    """The mean of ``x - pivot`` over ``lanes``, summed in lane order."""
    acc = _Neumaier()
    for j in lanes:
        acc.add(x[j] - pivot)
    return acc.value() / len(lanes)


def _lane_dot(a, b, lanes):
    """The sum of ``a * b`` over ``lanes``, in lane order."""
    acc = _Neumaier()
    for j in lanes:
        acc.add(a[j] * b[j])
    return acc.value()


# --- snapshots (design 0006, D7): which kernel's state follows each node --------
# The tags of `engine/src/kernels.rs` and `ir.rs` (0 for a node without state).
TAG_SCAN, TAG_BROKER, TAG_ACCOUNT, TAG_PORTFOLIO, TAG_TF = 40, 41, 42, 43, 44
TAG_EVENTS = 45  # an event input's live state (design 0023, D11): not a node, it follows the nodes
TAG_PERIODS = 46  # `evper`: the per-period ring of `first`, `latest` and `period_ago` (design 0023, §3.5)
TAG_ADJUST = 47  # the adjust kernel's state, after its event cursor's (design 0020, §6.4)
TAG_SPLITS = 48  # the splits memo of a program whose broker splits (design 0020, phase 3), after the event inputs
TAG_CHAIN = 49  # a futures program's chain stage (design 0038, phase 3), after the splits memo


def _save_splits_memo(memo, w) -> None:
    """Rust's ``ir::save_splits_memo``: the tag, the length, the bytes."""
    w.u8(TAG_SPLITS)
    w.u64(len(memo))
    w.bytes(memo)


def _load_splits_memo(r) -> bytes:
    r.check(r.u8() == TAG_SPLITS, "a splits memo's tag is missing")
    return r.bytes(r.len(1))
# its format, the byte after the tag: 2 since review added the step channel, the first row's start and the live
# checks' memory (the first build wrote a bool there, 0 or 1, so its snapshots are refused by name)
ADJUST_STATE_VERSION = 2
_TAGS = {
    "lag": 1, "rsum": 2, "rmean": 2, "rvar": 3, "rstd": 3, "rmin": 4, "rmax": 4, "ema": 5, "cumsum": 6,
    "cummax": 7, "cummin": 7, "expmean": 8, "expstd": 8, "ffill": 9, "barssince": 10, "rcount": 11,
    "icumsum": 20, "irsum": 21,
    "trsum": 30, "trmean": 30, "trvar": 31, "trstd": 31, "trmin": 32, "trmax": 32, "tema": 33,
    # design 0019: phase 2 kept phase 1's tags and the kernels' state layouts exactly (engine/src/rolling.rs),
    # so snapshots written by phase 1 restore in both engines
    "rord": 12, "rco": 13, "rmdev": 14, "rwsum": 15, "trord": 34, "trco": 35,
    "cumprod": 16, "rmom": 17, "rargext": 18, "valuewhen": 19,  # design 0040
    "scan": TAG_SCAN, "broker": TAG_BROKER, ACCOUNT: TAG_ACCOUNT, PORTFOLIO: TAG_PORTFOLIO, "tf": TAG_TF,
    "evper": TAG_PERIODS,
}


def node_tag(op: str) -> int:
    return _TAGS.get(op, 0)


def _kernel(fn):
    """The kernel object behind a node's function: a bound ``step`` method's object, or the object itself."""
    return getattr(fn, "__self__", fn)


class _FillHalf:
    """A ``trade`` node's kernel: the first half of its broker's step (design 0036, D10). The state is the
    broker's."""

    def __init__(self, broker):
        self.broker = broker

    def step(self, args) -> list:
        return self.broker.fill(args)


def link_trade(nodes, kernels) -> None:
    """Give a program's ``trade`` node its kernel, the first half of its broker's (``kernels``: one per node)."""
    for node, k in zip(nodes, kernels):
        if node.op == "broker" and k is not None and k.trade:
            kernels[node.args[broker_blocks(node.params)[FLAG_TRADE][1]]] = _FillHalf(k)


def trade_region(nodes):
    """The feedback region of a program with a ``trade`` node (design 0036, D11): ``(before, region, after)``, node
    indices in order, or None without one. The region is every node that reads the trade, by any path, and that the
    broker reads, with ``trade``, the broker and their slots. Its nodes run row by row, because the broker's orders on
    one bar decide the trade the rules read on the next; the others run as columns, before it or, when they read it,
    after."""
    trade = next((i for i, n in enumerate(nodes) if n.op == TRADE), None)
    if trade is None:
        return None
    broker = next(i for i, n in enumerate(nodes) if n.op == "broker" and broker_trade(n.params))
    reads = [False] * len(nodes)
    for i, n in enumerate(nodes):
        reads[i] = i == trade or any(reads[a] for a in n.args) or (n.gate is not None and reads[n.gate])
    needed = [False] * len(nodes)
    needed[broker] = True
    for i in range(broker, -1, -1):
        if needed[i]:
            for a in nodes[i].args if nodes[i].gate is None else (*nodes[i].args, nodes[i].gate):
                needed[a] = True
    region = [reads[i] and needed[i] for i in range(len(nodes))]
    for i, n in enumerate(nodes):
        if n.op == "slot":  # a multi-output node's outputs are written with it
            region[i] = region[n.args[0]]
    return ([i for i in range(len(nodes)) if not reads[i]],
            [i for i in range(len(nodes)) if region[i]],
            [i for i in range(len(nodes)) if reads[i] and not region[i]])


class _Rows:
    """Row schedule over a list of IR nodes: every node runs once per call. ``only`` (node indices, in order): the
    nodes of a feedback region, whose other values the caller writes into ``vals`` before each row."""

    def __init__(self, nodes, overflow=None, only=None):
        self.nodes = nodes
        self.only = only
        self.fns = []
        self.multi = [node.n_out > 1 or node.op == "scan" for node in nodes]
        for i, (node, multi) in enumerate(zip(nodes, self.multi)):
            if only is not None and i not in only:
                self.fns.append(None)
            elif node.op == ACCOUNT:
                self.fns.append(AccountOne(node.params))
            elif node.op in CS_OPS:  # one instrument: a cross-section of one lane
                self.fns.append(lambda *vals, node=node:
                                cs_node_row(nodes, node, dict(zip(node.args, ([v] for v in vals))).get, [True])[0])
            elif node.op in ("input", "const", "slot", "ev"):  # an `ev` read is bound to its cursor by the stream
                self.fns.append(None)
            elif multi:
                self.fns.append(make_multi(node, overflow))
            else:
                self.fns.append(_node_fn(node.op, node.params, overflow))
        link_trade(nodes, self.fns)
        self.vals = [NAN] * len(nodes)

    def run(self, inputs) -> list:
        vals = self.vals
        for i, node in enumerate(self.nodes) if self.only is None else [(i, self.nodes[i]) for i in self.only]:
            op = node.op
            if op == "input":
                vals[i] = float(inputs[int(node.params[0])])
            elif op == "const":
                vals[i] = node.params[0]
            elif op == "slot":
                pass  # written by the multi-output node just before it
            elif node.gate is not None and not gate_open(vals[node.gate]):
                pass  # a node on a higher timeframe holds its value between ticks (design 0018, D7)
            elif self.multi[i]:
                out = self.fns[i].step([vals[a] for a in node.args])
                vals[i:i + len(out)] = out
            else:
                vals[i] = self.fns[i](*[vals[a] for a in node.args])
        return vals

    def save(self, w) -> None:
        """Every node's state, in order: its tag, then its kernel's (Rust's `save_ops`); a gated node's held
        outputs follow its kernel's state (design 0018)."""
        for i, (node, fn) in enumerate(zip(self.nodes, self.fns)):
            tag = node_tag(node.op)
            w.u8(tag)
            if tag == TAG_ACCOUNT:
                w.f64(fn.held[0])
            elif tag == TAG_PORTFOLIO:
                fn.k.save(w)
            elif tag:
                _kernel(fn).save(w)
            if node.gate is not None:
                w.f64s(self.vals[i:i + node.n_out])

    def load(self, r) -> None:
        """Load what ``save`` wrote into these nodes, fresh ones of the same program."""
        for i, (node, fn) in enumerate(zip(self.nodes, self.fns)):
            tag = node_tag(node.op)
            r.check(r.u8() == tag, "a node's kernel differs from the program's")
            if tag == TAG_ACCOUNT:
                fn.held[0] = r.f64()
            elif tag == TAG_PORTFOLIO:
                fn.k.load(r, 1)
            elif tag:
                _kernel(fn).load(r)
            if node.gate is not None:
                self.vals[i:i + node.n_out] = r.f64s(node.n_out)


class Scan:
    """Recursive state. Each tick: if any capture is NaN, output NaN and keep
    the state (like ``ema``); otherwise run the body once on
    ``[previous state..., captures...]`` and take its outputs as the new state.
    Both schedules run this row by row, so they agree bit for bit."""

    def __init__(self, body, inits, overflow=None):
        self.k = body.n_state
        self.outputs = body.outputs
        self.rows = _Rows(body.nodes, overflow)
        self.state = [float(v) for v in inits]
        self._nan = [NAN] * self.k

    def step(self, caps) -> list:
        for c in caps:
            if _isnan(c):
                return self._nan
        vals = self.rows.run(self.state + caps)
        self.state = [vals[o] for o in self.outputs]
        return self.state

    def save(self, w) -> None:
        """Its state variables, then its body's nodes (Rust's `Scan::save`)."""
        w.f64s(self.state)
        self.rows.save(w)

    def load(self, r) -> None:
        self.state = r.f64s(self.k)
        self.rows.load(r)


def output_selection(outputs, k: int):
    """``batch_panel_long``'s ``outputs=`` (design 0017, phase 5), checked: an
    int array of output indices, or None for every output. The same check,
    and message, as the Rust engine's ``backtest_panel_long_outputs``."""
    if outputs is None:
        return None
    sel = np.asarray(outputs)
    if sel.ndim != 1 or (len(sel) and not np.issubdtype(sel.dtype, np.integer)):
        raise TypeError("outputs= must be a list of output indices")
    sel = sel.astype(np.intp)
    bad = sel[(sel < 0) | (sel >= k)]
    if len(bad):
        raise ValueError(f"output {int(bad[0])} was selected, but the program has {k} outputs (0 to {k - 1})")
    return sel


def lane_cells(lane, N: int) -> list:
    """The long layout's row-to-lane map (LUC-57): for each of the N lanes,
    the indices of its cells, in cell order (timestamp-major, so time order)."""
    lane = np.asarray(lane, dtype=np.intp)
    by_lane = np.argsort(lane, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(lane, minlength=N))]).astype(np.intp)
    return [by_lane[starts[j]:starts[j + 1]] for j in range(N)]


def row_cells(t, lane, present: list, T: int) -> list:
    """For each of the T grid rows, the ``(lane, position within the lane)``
    pairs of the cells at that row, in lane order: what a ``cs_*`` node or
    the portfolio reads there (a row with no cell gets an empty list)."""
    t = np.asarray(t, dtype=np.intp)
    lane = np.asarray(lane, dtype=np.intp)
    pos = np.empty(len(t), dtype=np.intp)
    for p in present:
        pos[p] = np.arange(len(p))
    at = np.lexsort((lane, t))  # grid row by grid row, lanes in lane order
    counts = np.bincount(t, minlength=T)
    ends = np.cumsum(counts)
    return [[(int(lane[k]), int(pos[k])) for k in at[e - c:e]] for e, c in zip(ends, counts)]


def _keep(kept, key, make):
    """What ``make()`` gives, fresh, or, for a backtest in chunks (design 0032), the one ``kept`` holds under
    ``key`` since the first call."""
    if kept is None:
        return make()
    if key not in kept:
        kept[key] = make()
    return kept[key]


class PyProgram:
    """Executes an IR program (see ``compiler.IR``). ``text`` is the program's
    text as the Rust engine loads it (a saved signal's IR 7 / 8, else
    ``ir.to_text()``), or a function that returns it, called only when a
    snapshot needs the fingerprint: its fingerprint identifies the program in
    snapshots. Running never needs it."""

    def __init__(self, ir, text=None):
        self.ir = ir
        self._text = text
        self._fingerprint = None

    @property
    def text(self) -> str | None:
        if callable(self._text):
            self._text = self._text()
        return self._text

    @property
    def fingerprint(self) -> int:
        """``Program::fingerprint()`` of the program's text (design 0006, §5.1)."""
        if self._fingerprint is None:
            self._fingerprint = _snap.fingerprint(self.text if self.text is not None else self.ir.to_text())
        return self._fingerprint

    def batch(self, columns: list[np.ndarray], events=None, actions=None) -> np.ndarray:
        """Column schedule: run each node over its full input column. A
        program with ``cs_*`` ops sees one instrument, always present.
        ``events``: per event input (design 0023), ``("global", EventTable)``;
        ``actions``: the adjust kernel's capacity (design 0020, 8 by default)."""
        overflow = _Overflow() if self.ir.counts_overflow else None
        T = len(columns[0]) if columns else 0
        tf_checks(self.ir, columns)
        cols = [[float(v) for v in c] for c in columns]
        row_lanes = [[(0, t)] for t in range(T)] if self.ir.lanes else None
        out = self._run([cols], [T], [None], overflow, row_lanes, events, actions)[0]
        if overflow is not None:
            warn_overflow(overflow.count, overflow.first, self.ir.lots)
        return out

    def batch_panel(self, columns: list[np.ndarray], presence: np.ndarray, rows: np.ndarray | None = None,
                    absent_fills: list | None = None):
        """Column schedule over a panel (design 0004).

        ``columns`` are (T, N) grids, one per input: a row per distinct
        timestamp, a *lane* per instrument. ``presence`` is the (T, N) mask of
        cells where the instrument has a row. Each lane has its own kernel
        state and steps only on its present rows (D2): for every per-lane
        node, each lane's present rows are run through the same column code as
        a single instrument. A ``cs_*`` node runs row by row over the grid,
        reading each present lane's value at that row (D3). An absent cell's
        output is NaN and the lane's state is untouched there. ``rows`` (T, N),
        if given, labels each cell for overflow warnings; ``absent_fills`` is
        as in ``batch_panel_long``. Returns (n_outputs, T, N)."""
        presence = np.asarray(presence, dtype=bool)
        T, N = presence.shape
        overflow = _Overflow() if self.ir.counts_overflow else None
        present = [np.flatnonzero(presence[:, lane]) for lane in range(N)]
        tf_panel_checks(self.ir, columns, presence, rows, present)
        lane_cols = [[[float(v) for v in np.asarray(c)[p, lane]] for c in columns] for lane, p in enumerate(present)]
        labels = [None if rows is None else [int(r) for r in np.asarray(rows)[p, lane]]
                  for lane, p in enumerate(present)]
        row_lanes = None
        if self.ir.lanes:
            pos = np.cumsum(presence, axis=0) - 1  # position of each present cell within its lane
            row_lanes = [[(int(j), int(pos[t, j])) for j in np.flatnonzero(presence[t])] for t in range(T)]
        outs = self._run(lane_cols, [len(p) for p in present], labels, overflow, row_lanes,
                         absent_fills=absent_fills)
        out = np.full((len(self.ir.outputs), T, N), OUTPUT_NAN)
        for lane, p in enumerate(present):
            out[:, p, lane] = outs[lane]
        if overflow is not None:
            warn_overflow(overflow.count, overflow.first, self.ir.lots)
        return out

    def batch_panel_long(self, columns: list[np.ndarray], t, lane, lanes: int, rows: int, cells=None,
                         outputs=None, events=None, actions=None, absent_fills=None):
        """Column schedule over a panel given as its present cells (LUC-57):
        ``columns`` (R,) each, one per input, ``t`` / ``lane`` (R,) each
        cell's grid row and lane, timestamp-major (``t`` never decreases);
        ``lanes`` and ``rows`` the grid's shape. The same run as
        ``batch_panel`` on the dense grid of these cells: each lane steps on
        its own cells, a ``cs_*`` node reads at each grid row the cells there
        (D3). ``cells`` (R,), if given, labels each cell with its long row for
        overflow warnings (else the cell's own index). Returns
        (n_outputs, R); with ``outputs`` (output indices, design 0017 phase
        5), (len(outputs), R), row m being output ``outputs[m]``: every
        output is computed, only those are returned. ``absent_fills``: a list
        that gets the fills a portfolio with ``absent="last_close"`` made in
        lanes without a cell on the row, which no output holds (LUC-172):
        ``(grid row, lane, qty, price, cost, reason)``, by row, then lane."""
        sel = output_selection(outputs, len(self.ir.outputs))
        t = np.asarray(t, dtype=np.intp)
        lane = np.asarray(lane, dtype=np.intp)
        R, N, T = len(t), lanes, rows
        overflow = _Overflow() if self.ir.counts_overflow else None
        present = lane_cells(lane, N)  # each lane's cells, in row (= time) order
        tf_long_checks(self.ir, columns, t, lane, N, cells, present)
        lane_cols = [[[float(v) for v in np.asarray(c)[p]] for c in columns] for p in present]
        label = np.arange(R) if cells is None else np.asarray(cells)
        labels = [[int(r) for r in label[p]] for p in present]
        row_lanes = row_cells(t, lane, present, T) if self.ir.lanes else None
        outs = self._run(lane_cols, [len(p) for p in present], labels, overflow, row_lanes, events, actions,
                         absent_fills)
        out = np.full((len(self.ir.outputs) if sel is None else len(sel), R), OUTPUT_NAN)
        for j, p in enumerate(present):
            out[:, p] = outs[j] if sel is None else outs[j][sel]
        if overflow is not None:
            warn_overflow(overflow.count, overflow.first, self.ir.lots)
        return out

    def batch_run(self) -> "PyBatchRun":
        """``batch`` in several calls (design 0032, D3): see ``PyBatchRun``."""
        return PyBatchRun(self)

    def panel_batch_run(self, lanes: int) -> "PyPanelBatchRun":
        """``batch_panel_long`` in several calls, over ``lanes`` instruments: see ``PyPanelBatchRun``."""
        return PyPanelBatchRun(self, lanes)

    def _run(self, lane_cols, Ts, labels, overflow, row_lanes, events=None, actions=None,
             absent_fills=None, kept=None) -> list:
        """The column schedule proper, node by node over every lane.
        ``lane_cols[l]`` are lane l's input columns (its present rows only),
        ``Ts[l]`` their length, ``labels[l]`` maps a position to the row
        reported in overflow warnings (identity when None). ``row_lanes[t]``
        lists the (lane, position) pairs present at grid row t, in lane order;
        only cs nodes read it. ``kept`` (a backtest in chunks, design 0032): one dict per lane and one for the
        panel, last, that hold the kernels between calls; None starts every node fresh. Returns one
        (n_outputs, T_l) array per lane."""
        ir = self.ir
        N = len(lane_cols)
        cols = [[None] * len(ir.nodes) for _ in range(N)]
        reads = None
        if ir.events:  # design 0023: each lane's reads of each event input, before the nodes run
            if events is None:
                raise ValueError("this program has event inputs: pass their tables")
            reads = _event_reads(ir, events, lane_cols, labels, actions)
        split = trade_region(ir.nodes)
        order = range(len(ir.nodes)) if split is None else [*split[0], split[1][0], *split[2]]
        for i in order:
            node = ir.nodes[i]
            if node.op == TRADE:  # design 0036, D11: the feedback region, row by row, each lane on its own rows
                for lane in range(N):
                    more = {} if kept is None else {"kept": kept[lane]}
                    self._region_columns(split[1], ir.nodes, cols[lane], Ts[lane], overflow, labels[lane], **more)
                continue
            if node.op == "ev":
                for lane in range(N):
                    cols[lane][i] = reads[lane][int(node.params[0])].column(node.params)
                continue
            if node.op in CS_OPS:
                self._cs_column(i, node, cols, Ts, row_lanes, None if kept is None else kept[-1])
                continue
            if node.op == PORTFOLIO:
                self._portfolio_column(i, node, cols, Ts, row_lanes, overflow, labels, absent_fills,
                                       None if kept is None else kept[-1])
                continue
            for lane in range(N):
                more = {} if kept is None else {"kept": kept[lane]}
                self._column(i, node, cols[lane], lane_cols[lane], Ts[lane], overflow, labels[lane], **more)
        return [_outputs(np.array([c[o] for o in ir.outputs], dtype=np.float64).reshape(len(ir.outputs), T))
                for c, T in zip(cols, Ts)]

    def _cs_column(self, i, node, cols, Ts, row_lanes, kept=None) -> None:
        """A cs node: each grid row gathers the present lanes, runs ``cs_row``
        and scatters one value back to each lane."""
        N = len(cols)
        nodes = self.ir.nodes
        res = [[NAN] * T for T in Ts]
        present = [False] * N
        args = {a: [NAN] * N for a in node.args}  # an empty slot is a constant, which `cs_node_row` doesn't read
        held = _keep(kept, i, list)  # cs_account: each lane's latest non-NaN value
        held += [NAN] * (N - len(held))
        for pairs in row_lanes:
            for j, p in pairs:
                c = cols[j]
                present[j] = True
                for a, vals in args.items():
                    vals[j] = c[a][p]
            if node.op == ACCOUNT:
                r = account_row(node.params, args[node.args[0]], present, held)
            else:
                r = cs_node_row(nodes, node, args.__getitem__, present)
            for j, p in pairs:
                res[j][p] = r[j]
                present[j] = False
        for lane in range(N):
            cols[lane][i] = res[lane]

    def _portfolio_column(self, i, node, cols, Ts, row_lanes, overflow, labels, absent_fills=None,
                          kept=None) -> None:
        """The portfolio node (design 0015): every grid row runs ``Portfolio.row``
        over all lanes, reading the present lanes' args, and scatters each
        present lane's outputs into the node and its slots; a fill in an
        absent lane goes to ``absent_fills``, if given."""
        N = len(cols)
        k = _keep(kept, i, lambda: Portfolio(node.params, overflow))
        k.add_lanes(N)
        n_out = node.n_out
        res = [[[NAN] * T for _ in range(n_out)] for T in Ts]
        args = [[NAN] * N for _ in node.args]
        present = [False] * N
        out = [[NAN] * n_out for _ in range(N)]
        # each lane's latest row, an overflow's label: of an absent lane it can be in an earlier call
        at_row = _keep(kept, ("row", i), list)
        at_row += [None] * (N - len(at_row))
        k.row_of = at_row.__getitem__
        for at, pairs in enumerate(row_lanes):
            for j, p in pairs:
                c = cols[j]
                present[j] = True
                at_row[j] = p if labels[j] is None else labels[j][p]
                for a, src in enumerate(node.args):
                    args[a][j] = c[src][p]
            k.row(present, *args, out)
            for j, p in pairs:
                r, oj = res[j], out[j]
                for m in range(n_out):
                    r[m][p] = oj[m]
            if absent_fills is not None:
                for j, oj in enumerate(out):
                    if not present[j] and not _isnan(oj[5]):
                        absent_fills.append((at, j, oj[5], k._p(oj[6]), oj[7], oj[8]))
                    oj[5] = NAN  # so that no later row reads it again
            for j, _ in pairs:
                present[j] = False
        for lane in range(N):
            cols[lane][i:i + n_out] = res[lane]

    @staticmethod
    def _column(i, node, cols, columns, T, overflow, rows, kept=None) -> None:
        """Node ``i`` over one lane's full column (the single-instrument column schedule)."""
        label = (lambda t: t) if rows is None else rows.__getitem__
        if node.op == "input":
            cols[i] = columns[int(node.params[0])]
            return
        if node.op == "const":
            cols[i] = [node.params[0]] * T
            return
        if node.gate is not None:
            PyProgram._gated_column(i, node, cols, T, overflow, label, kept)
            return
        n_out = node.n_out  # once: a broker counts its outputs from its params
        if n_out > 1 or node.op == "scan":
            # multi-output kernels (e.g. a scan's recurrence) step row by row
            k = _keep(kept, i, lambda: make_multi(node, overflow))
            args = [cols[a] for a in node.args]
            outs = [[NAN] * T for _ in range(n_out)]
            for t in range(T):
                if overflow is not None:
                    overflow.row = label(t)
                r = k.step([c[t] for c in args])
                for j in range(n_out):
                    outs[j][t] = r[j]
            cols[i:i + n_out] = outs
            return
        if node.op == "slot":
            return  # filled in by the multi-output node before it
        f = _keep(kept, i, lambda: _node_fn(node.op, node.params, overflow))
        args = [cols[a] for a in node.args]
        if node.op in CHECKED:
            cols[i] = [overflow.at(label(t), f, *values) for t, values in enumerate(zip(*args))]
            return
        if len(args) == 1:
            a0 = args[0]
            cols[i] = [f(a0[t]) for t in range(T)]
        elif len(args) == 2:
            a0, a1 = args
            cols[i] = [f(a0[t], a1[t]) for t in range(T)]
        else:
            a0, a1, a2 = args
            cols[i] = [f(a0[t], a1[t], a2[t]) for t in range(T)]

    @staticmethod
    def _region_columns(region, nodes, cols, T, overflow, rows, kept=None) -> None:
        """The feedback region over one lane's rows (design 0036, D11): the row schedule on the region's nodes, the
        columns they read from outside it already computed."""
        k = _keep(kept, ("region", region[0]), lambda: _Rows(nodes, overflow, region))
        inside = set(region)
        read = sorted({a for i in region for a in (*nodes[i].args, *(() if nodes[i].gate is None else (nodes[i].gate,)))
                       if a not in inside})
        out = [[NAN] * T for _ in region]
        for t in range(T):
            if overflow is not None:
                overflow.row = t if rows is None else rows[t]
            for a in read:
                k.vals[a] = cols[a][t]
            vals = k.run(())
            for o, i in zip(out, region):
                o[t] = vals[i]
        for o, i in zip(out, region):
            cols[i] = o

    @staticmethod
    def _gated_column(i, node, cols, T, overflow, label, kept=None) -> None:
        """A node on a higher timeframe (design 0018, D7): it steps only on the
        rows where its gate is true, with the same kernel as every other
        schedule, and holds its output (NaN before its first step) in between."""
        gate = cols[node.gate]
        args = [cols[a] for a in node.args]
        n_out = node.n_out
        multi = n_out > 1 or node.op == "scan"
        k = _keep(kept, i, lambda: make_multi(node, overflow) if multi else _node_fn(node.op, node.params, overflow))
        checked = node.op in CHECKED
        outs = [[NAN] * T for _ in range(n_out)]
        held = _keep(kept, ("held", i), lambda: [NAN] * n_out)
        for t in range(T):
            if gate_open(gate[t]):
                if overflow is not None:
                    overflow.row = label(t)
                values = [c[t] for c in args]
                if multi:
                    held = list(k.step(values))
                elif checked:
                    held = [overflow.at(label(t), k, *values)]
                else:
                    held = [k(*values)]
            for j in range(n_out):
                outs[j][t] = held[j]
        if kept is not None:
            kept[("held", i)] = held
        cols[i:i + n_out] = outs

    def feed_events(self, columns: list[np.ndarray], events) -> np.ndarray:
        """The row schedule of a one-instrument backtest with event inputs (design 0023): a fresh live stream fed
        every row, with each event pushed just before the first row whose end reaches it, exactly as ``warmup``
        feeds it. Returns (n_outputs, T), equal to ``batch`` bit for bit."""
        return self.stream().feed(columns, events)

    def stream(self) -> "PyStream":
        return PyStream(self.ir, self)

    def panel_stream(self) -> "PyPanelStream":
        return PyPanelStream(self.ir, self)

    def restore(self, data) -> "PyStream":
        """A stream with the state in ``data``, a snapshot of a stream of this program."""
        return PyStream.restore(self, data)

    def restore_panel(self, data) -> "PyPanelStream":
        """A live panel with the state in ``data``, a snapshot of a panel stream of this program."""
        return PyPanelStream.restore(self, data)


class PyBatchRun:
    """``PyProgram.batch`` in several calls (design 0032, D3), the reference for ``weir_signals::BatchRun``: each
    ``run`` takes the next rows and runs the same column code over them, from the kernels the call before left.
    However the rows are cut, the outputs have the bits of one call with all of them. ``rows`` counts the rows so
    far, and ``overflows`` is ``(count, first row)`` over all of them, for the caller to warn with at the end."""

    def __init__(self, program: PyProgram):
        self.program = program
        self.rows = 0
        self._overflow = _Overflow() if program.ir.counts_overflow else None
        self._last = {}  # each timestamp input's last value
        self._kept = [{}, {}]

    def run(self, columns) -> np.ndarray:
        ir = self.program.ir
        if ir.events:
            raise ValueError("this program has event inputs, which a backtest in chunks doesn't take yet")
        cols = [np.asarray(c, dtype=np.float64) for c in columns]
        T = len(cols[0]) if cols else 0
        for i in _time_inputs(ir):
            _check_continues(cols[i], ir.inputs[i][0], self._last.get(i), np.arange(self.rows, self.rows + T))
        self._last.update({i: float(cols[i][-1]) for i in _time_inputs(ir) if T})
        labels = [range(self.rows, self.rows + T)]
        row_lanes = [[(0, t)] for t in range(T)] if ir.lanes else None
        out = self.program._run([[c.tolist() for c in cols]], [T], labels, self._overflow, row_lanes,
                                kept=self._kept)[0]
        self.rows += T
        return out

    @property
    def overflows(self) -> tuple:
        return (0, None) if self._overflow is None else (self._overflow.count, self._overflow.first)


class PyPanelBatchRun:
    """``PyProgram.batch_panel_long`` in several calls (design 0032, D3 and D4), the reference for
    ``weir_signals::PanelBatchRun``. ``run`` takes the next ``rows`` grid rows, ``t`` counting from 0 at each call.
    A chunk never splits a timestamp, and a lane is the same instrument in every call: both are the caller's to
    keep. ``cells`` counts the cells so far; ``overflows`` is ``(count, the first one's cell)``."""

    def __init__(self, program: PyProgram, lanes: int):
        self.program = program
        self.lanes = lanes
        self.cells = 0
        self._overflow = _Overflow() if program.ir.counts_overflow else None
        self._last = [{} for _ in range(lanes)]
        self._kept = [{} for _ in range(lanes + 1)]

    def add_lanes(self, n: int) -> None:
        """``n`` lanes after the ones it has, each with fresh state."""
        self.lanes += n
        self._last += [{} for _ in range(n)]
        self._kept[-1:-1] = [{} for _ in range(n)]

    def run(self, columns, t, lane, rows: int, absent_fills=None) -> np.ndarray:
        ir = self.program.ir
        if ir.events:
            raise ValueError("this program has event inputs, which a backtest in chunks doesn't take yet")
        t, lane = np.asarray(t, dtype=np.intp), np.asarray(lane, dtype=np.intp)
        cols = [np.asarray(c, dtype=np.float64) for c in columns]
        present = lane_cells(lane, self.lanes)
        for i in _time_inputs(ir):
            for j, p in enumerate(present):
                _check_continues(cols[i][p], ir.inputs[i][0], self._last[j].get(i), self.cells + p, j)
        for i in _time_inputs(ir):
            for j, p in enumerate(present):
                if len(p):
                    self._last[j][i] = float(cols[i][p[-1]])
        lane_cols = [[c[p].tolist() for c in cols] for p in present]
        labels = [(self.cells + p).tolist() for p in present]
        row_lanes = row_cells(t, lane, present, rows) if ir.lanes else None
        outs = self.program._run(lane_cols, [len(p) for p in present], labels, self._overflow, row_lanes,
                                 absent_fills=absent_fills, kept=self._kept)
        out = np.full((len(ir.outputs), len(t)), OUTPUT_NAN)
        for j, p in enumerate(present):
            out[:, p] = outs[j]
        self.cells += len(t)
        return out

    overflows = PyBatchRun.overflows


def _time_inputs(ir) -> list:
    return [i for i, (_, ty) in enumerate(ir.inputs) if ty.is_time]


def _check_continues(us, name, last, rows, lane=None) -> None:
    """A chunk's timestamps, which must not go back, from ``last`` (the previous chunk's last one) on; ``rows``
    are their numbers in the whole run."""
    if lane is not None:
        name = f"{name}` of lane `{lane}"
    us = np.asarray(us, dtype=np.float64)
    if np.isnan(us).any():
        raise clock.time_nan_error(name, int(rows[np.argmax(np.isnan(us))]))
    prev = np.concatenate([[-np.inf if last is None else last], us[:-1]])
    back = np.flatnonzero(us < prev)
    if len(back):
        raise clock.time_error(name, int(rows[back[0]]), prev[back[0]], us[back[0]])


class PyStream:
    """Row schedule: every node runs once per tick.

    Like the Rust engine's stream, it rejects a tick whose timestamp is NaN or
    older than the last one, before any node runs, so the tick changes nothing."""

    def __init__(self, ir, program: PyProgram | None = None):
        self.ir = ir
        self.program = program if program is not None else PyProgram(ir)
        # Overflows are counted only in a ticked program; the count lives here
        # either way, so a snapshot's header round-trips. Live, the overflow
        # row stays 0, as in Rust's row schedule.
        self.overflow = _Overflow()
        self.rows = _Rows(ir.nodes, self.overflow if ir.counts_overflow else None)
        self._times = [(i, name) for i, (name, ty) in enumerate(ir.inputs) if ty.is_time]
        self._last = [-math.inf] * len(self._times)
        self._spacing = [(k, bar) for k, (i, _) in enumerate(self._times) for j, bar in tf_spacing(ir) if j == i]
        self._ranges = [(k, tab) for k, (i, _) in enumerate(self._times) for j, tab in tf_tables(ir) if j == i]
        self.ticks = 0
        self.split_memo = b""  # design 0020, phase 3: what live derives `_split` from, kept in snapshots
        self.events = EventInputs(ir, self.rows_overflow) if ir.events else None
        if self.events is not None:
            self.sources = [self.events.source(k) for k in range(len(ir.events))]
            bind_reads(self.rows, self.sources)
            pos = [i for i, _ in self._times]
            self._event_t = [pos.index(spec.decl.t_input) for spec in ir.events]

    @property
    def rows_overflow(self):
        return self.overflow if self.ir.counts_overflow else None

    def _ends(self, inputs) -> list:
        """Each event input's ``(t, end(t))`` for this row, checked against the last row (before anything changes)."""
        if self.events is None:
            return []
        out = []
        for spec, k in zip(self.ir.events, self._event_t):
            t = float(inputs[spec.decl.t_input])
            out.append((t, float(_ends_after(spec.decl, [t], self._last[k])[0])))
        return out

    def push_event(self, k, known_at, values, revisions=True) -> tuple:
        """Queue an event of input ``k`` (design 0023, D10): ``values`` its fields, then ``period``, ``revision``,
        the time the vendor gave and the live clock when pushed. Returns ``(seq, late)``; a rejected push changes
        nothing."""
        return self.events.push(self.sources[k], k, float(known_at), [float(v) for v in values], None, revisions)

    def drain_events(self) -> tuple:
        """``(taken, late)`` since the last call (see ``EventInputs``): what a live object logs and reports."""
        return self.events.drain()

    @property
    def event_end(self) -> float:
        """The latest row end of the last update (the live contract, W0919)."""
        return self.events.end

    def adjust_state(self):
        """Design 0020: the adjust kernel after the last update (the live checks, W0217 and W0218)."""
        return _adjust_of(self.sources)

    def _accept(self, inputs) -> list:
        for (i, name), last in zip(self._times, self._last):
            got = float(inputs[i])
            if math.isnan(got):
                raise clock.time_nan_error(name, None)
            if got < last:
                raise clock.time_error(name, None, last, got)
        for k, bar in self._spacing:  # design 0018, §3.6: live checks each update against the one before
            i, name = self._times[k]
            if float(inputs[i]) - self._last[k] < bar:
                raise spacing_error(name, None, bar, float(inputs[i]) - self._last[k])
        for k, tab in self._ranges:  # §3.7: a row outside the calendar's table, rejected before any state changes
            i, name = self._times[k]
            if not tab.contains(float(inputs[i])):
                from .calendars import range_error
                raise range_error(name, None, float(inputs[i]), tab)
        ends = self._ends(inputs)
        for k, (src, (t, h)) in enumerate(zip(getattr(self, "sources", ()), ends)):  # design 0020, §6.1
            src.check_actions(k, None, t, h)
        self._last = [float(inputs[i]) for i, _ in self._times]
        return ends

    def reserve_actions(self, n) -> None:
        """Design 0020, §6.1: room for ``n`` pending actions (8 until then); an update that would leave more is
        refused before anything changes (``ActionsFull``). At least 1, as in Rust."""
        _action_capacity(n)
        if self.events is not None:
            self.events.actions = int(n)
            for src in self.sources:
                if src.adjust is not None:
                    src.adjust.capacity = int(n)

    @property
    def overflowed(self):
        return self.overflow.count

    def _run(self, inputs, ends=()):
        self.ticks += 1
        ev = self.events
        if ev is None:
            return self.rows.run(inputs)
        for k, (src, (t, h)) in enumerate(zip(self.sources, ends)):
            ev.advance(src, k, None, t, h)
        ev.end = max(h for _, h in ends)
        vals = self.rows.run(inputs)
        for src in self.sources:
            src.done(0)
        return vals

    # --- snapshots (design 0006, D7) ---------------------------------------------
    def snapshot(self) -> bytes:
        """The stream's exact state, in the Rust engine's snapshot format (version 1)."""
        w = _snap.Writer()
        w.header(_snap.KIND_STREAM, self.program.fingerprint, [i for i, _ in self._times], self.ticks,
                 self.overflow.header())
        for t in self._last:
            w.f64(t)
        self.rows.save(w)
        if self.events is not None:  # design 0023, D11: after the nodes
            self.events.save_seqs(w)
            for src in self.sources:
                src.save(w)
        if self.ir.keeps_splits_memo:  # design 0020, phase 3: the splits memo, last (Rust's `save_splits_memo`)
            _save_splits_memo(self.split_memo, w)
        if getattr(self.ir, "futures", None) is not None:  # design 0038, phase 3: the chain stage, after it
            if getattr(self, "chain", None) is None:
                raise ValueError("a futures program's live state is its `LiveChain`'s: call its `state_bytes()`")
            self.chain.save_chain(w)
        return w.seal()

    @classmethod
    def restore(cls, program: PyProgram, data, chain=None) -> "PyStream":
        """A fresh stream of ``program`` loaded with ``data``; raises a
        ``weir.snapshot.SnapshotError`` (and builds nothing) if it is refused."""
        s = cls(program.ir, program)
        r, ticks, overflow = _snap.open_snapshot(data, _snap.KIND_STREAM, program.fingerprint,
                                                 [i for i, _ in s._times])
        s.ticks = ticks
        s.overflow.restore(*overflow)
        s._last = [_load_time(r) for _ in s._times]
        s.rows.load(r)
        if s.events is not None:
            s.events.load_seqs(r)
            for src in s.sources:
                src.load(r)
        if program.ir.keeps_splits_memo:
            s.split_memo = _load_splits_memo(r)
        if getattr(program.ir, "futures", None) is not None:  # design 0038, phase 3
            if chain is None:
                raise ValueError("a futures program's live state restores through `weir.load_state(program, state)`")
            chain.load_chain(r)
            s.chain = chain
        r.finish()
        return s

    @classmethod
    def kernels_in(cls, ir, data) -> list:
        """The kernels, one per node, in ``data``, a snapshot either engine just made of a stream of ``ir``. What comes
        after them (events, a chain's stage) isn't read, so a futures program needs no chain."""
        s = cls(ir)
        r, _, _ = _snap.open_snapshot(data, _snap.KIND_STREAM, _snap.header_of(data)["fingerprint"],
                                      [i for i, _ in s._times])
        for _ in s._times:
            _load_time(r)
        s.rows.load(r)
        return s.rows.fns

    def update(self, inputs) -> float:
        """One tick; the first output (the only one for most signals)."""
        inputs = [float(v) for v in inputs]  # what isn't a number is refused here, before any node runs
        return _output(self._run(inputs, self._accept(inputs))[self.ir.outputs[0]])

    def update_all(self, inputs) -> list:
        inputs = [float(v) for v in inputs]
        vals = self._run(inputs, self._accept(inputs))
        return [_output(vals[o]) for o in self.ir.outputs]

    def feed(self, columns: list[np.ndarray], events=None) -> np.ndarray:
        """Ticks through the row schedule; returns (n_outputs, T). The timestamps
        are all checked first, so a rejected history changes nothing.
        ``events`` (design 0023): per event input, ``(how, EventTable)``;
        each event is pushed just before the first row whose end reaches
        it, the rest after the last row; ``drain_events`` then has every event
        the rows took."""
        T = len(columns[0]) if columns else 0
        for (i, name), last in zip(self._times, self._last):
            us = np.asarray(columns[i], dtype=np.float64)
            if np.isnan(us).any():
                raise clock.time_nan_error(name, int(np.argmax(np.isnan(us))))
            clock.check_order(us, name, after=last if last > -math.inf else None)
        for k, bar in self._spacing:
            (i, name), last = self._times[k], self._last[k]
            check_spacing(columns[i], bar, name, after=last if last > -math.inf else None)
        for k, tab in self._ranges:
            i, name = self._times[k]
            tab.check(columns[i], name)
        ends = self._feed_ends(columns, events)
        out = np.empty((len(self.ir.outputs), T))
        pos = [0] * len(ends)
        adjust = self.adjust_state() if self.events is not None else None
        self.adjust_fed = np.empty((T, 4)) if adjust is not None else None  # design 0020: each row's (D, step, R, G)
        for t in range(T):
            for k, (_, h) in enumerate(ends):
                pos[k] = self._push_table(k, events[k][1], pos[k], h[t])
            for k, (tt, h) in enumerate(ends):  # as `update` does; a warmup it refuses is undone
                self.sources[k].check_actions(k, None, float(tt[t]), float(h[t]))
            vals = self._run([c[t] for c in columns], [(float(tt[t]), float(h[t])) for tt, h in ends])
            out[:, t] = [vals[o] for o in self.ir.outputs]
            if adjust is not None:
                self.adjust_fed[t] = (adjust.d, adjust.s, adjust.r, adjust.g)
        for k in range(len(ends)):
            self._push_table(k, events[k][1], pos[k], math.inf)
        if T:
            self._last = [float(columns[i][-1]) for i, _ in self._times]
        return _outputs(out)

    def _feed_ends(self, columns, events) -> list:
        """Each event input's row starts and ends over a history, after every check (none changes anything)."""
        if self.events is None:
            return []
        if events is None:
            raise ValueError("this program has event inputs: pass their tables")
        out = []
        for k, (spec, j) in enumerate(zip(self.ir.events, self._event_t)):
            t = np.asarray(columns[spec.decl.t_input], dtype=np.float64)
            out.append((t, _ends_after(spec.decl, t, self._last[j])))
            table = events[k][1]
            if len(table) and table.known_at[0] < self.sources[k].last_known:
                raise ValueError(f"event input `{spec.decl.name}`: the history's first `known_at` is before the "
                                 "last event pushed; within one input, events are pushed in order of `known_at`")
        return out

    def _push_table(self, k, table, pos, bound) -> int:
        """Push ``table``'s events from ``pos`` whose ``e`` is at most ``bound``; returns the next position."""
        while pos < len(table) and table.e[pos] <= bound:
            self.push_event(k, table.known_at[pos], table.values(pos), revisions=False)
            pos += 1
        return pos


def _load_time(r) -> float:
    t = r.f64()
    r.check(not _isnan(t), "a NaN timestamp")
    return t


class _Lane:
    """One instrument of a live panel: its kernels, node values, last timestamps and, for each per-instrument event
    input, its ``EventSource`` (None for a global one, which the panel shares)."""

    __slots__ = ("kernels", "vals", "last", "sources")

    def __init__(self, kernels, vals, last, sources):
        self.kernels, self.vals, self.last, self.sources = kernels, vals, last, sources


def _adjust_of(sources):
    """The adjust kernel among one lane's event sources (design 0020)."""
    for src in sources:
        cur = None if src is None else src.cursors[0]
        if cur is not None and cur.adjust is not None:
            return cur.adjust
    return None


class PyPanelStream:
    """Row schedule over a panel (design 0004, D6): one cross-section per call.

    The Python twin of Rust's ``PanelStream``. Each lane (instrument) has its
    own kernels and steps only when it is present (D2); a ``cs_*`` node reads
    every present lane, in lane order; ``cs_account`` keeps each lane's
    latest value. More lanes than before is a listing: each new lane gets
    fresh kernels, exactly the state a backtest gives an instrument before its
    first row. Fewer lanes, a NaN timestamp or a timestamp going back within a
    lane is rejected before anything changes."""

    def __init__(self, ir, program: PyProgram | None = None):
        self.ir = ir
        self.program = program if program is not None else PyProgram(ir)
        self.overflow = _Overflow()  # as PyStream's
        self._kov = self.overflow if ir.counts_overflow else None  # what the kernels count into
        self.ticks = 0
        self.split_memo = b""  # design 0020, phase 3: what live derives `_split` from, kept in snapshots
        self._times = [(i, name) for i, (name, ty) in enumerate(ir.inputs) if ty.is_time]
        self._spacing = [(k, bar) for k, (i, _) in enumerate(self._times) for j, bar in tf_spacing(ir) if j == i]
        self._ranges = [(k, tab) for k, (i, _) in enumerate(self._times) for j, tab in tf_tables(ir) if j == i]
        self._lanes: list = []
        nodes = ir.nodes
        self._kind = []  # per node: "input", "const", "slot", "cs", "account", "multi" or "fn"
        for i, node in enumerate(nodes):
            if node.op in ("input", "const", "slot"):
                self._kind.append(node.op)
            elif node.op == ACCOUNT:
                self._kind.append("account")
            elif node.op in CS_OPS:
                self._kind.append("cs")
            elif node.op == "ev":
                self._kind.append("ev")
            elif node.op == PORTFOLIO:
                self._kind.append("portfolio")
            elif node.n_out > 1 or node.op == "scan":
                self._kind.append("multi")
            else:
                self._kind.append("fn")
        self._held = {i: [] for i, k in enumerate(self._kind) if k == "account"}
        self._portfolios = {i: Portfolio(nodes[i].params, self._kov) for i, k in enumerate(self._kind)
                            if k == "portfolio"}
        self.events = EventInputs(ir, self._kov, panel=True) if ir.events else None
        self._listings: list = []  # per instrument with no lane yet: its sources (design 0023, D7)
        if self.events is not None:
            pos = [i for i, _ in self._times]
            self._event_t = [pos.index(spec.decl.t_input) for spec in ir.events]

    @property
    def lanes(self) -> int:
        return len(self._lanes)

    @property
    def overflowed(self) -> int:
        return self.overflow.count

    def reserve_lanes(self, lanes: int) -> None:
        """Nothing to reserve in Python (Rust's ``PanelStream::reserve_lanes``)."""

    def _fresh_lane(self) -> _Lane:
        """A lane with fresh kernels (a listing)."""
        kernels = []
        for node, kind in zip(self.ir.nodes, self._kind):
            if kind == "multi":
                kernels.append(make_multi(node, self._kov))
            elif kind == "portfolio":
                kernels.append(Portfolio(node.params))  # the lane's copy: never stepped, written as an empty state
            elif kind == "fn":
                kernels.append(_node_fn(node.op, node.params, self._kov))
            else:
                kernels.append(None)
        link_trade(self.ir.nodes, kernels)
        ev = self.events
        sources = ([None if g else ev.source(k) for k, g in enumerate(ev.global_)] if ev is not None else [])
        return _Lane(kernels, [NAN] * len(self.ir.nodes), [-math.inf] * len(self._times), sources)

    def _add_lanes(self, n: int, fresh=()) -> None:
        """Grow to ``n`` lanes, each with fresh state (a listing): ``fresh``'s first, then new ones."""
        fresh = list(fresh)
        while len(self._lanes) < n:
            self._lanes.append(fresh.pop(0) if fresh else self._fresh_lane())
            for held in self._held.values():
                held.append(NAN)
            for src in (self.events.shared if self.events is not None else []):
                if src is not None:
                    src.add_lane()
        for k in self._portfolios.values():
            k.add_lanes(n)  # fresh lanes, holding nothing

    # --- event inputs (design 0023, phase 2) ---------------------------------------
    def _source(self, k, lane):
        """Input ``k``'s source for ``lane``, and the lane's index in it."""
        shared = self.events.shared[k]
        return (shared, lane) if shared is not None else (self._lanes[lane].sources[k], 0)

    def push_event(self, k, lane, known_at, values, revisions=True) -> tuple:
        """Queue an event of input ``k`` for ``lane`` (None for a global input): see ``PyStream.push_event``."""
        ev = self.events
        if ev.global_[k]:
            if lane is not None:
                raise ValueError(f"event input {k} is global: push it without a lane")
            src = ev.shared[k]
        else:
            if lane is None or not 0 <= lane < len(self._lanes):
                raise ValueError(f"event input {k} is per instrument: push it to one of the {len(self._lanes)} "
                                 f"lanes, not {lane!r}")
            src = self._lanes[lane].sources[k]
        return ev.push(src, k, float(known_at), [float(v) for v in values], lane, revisions)

    def push_listing(self, j, k, known_at, values, revisions=True) -> tuple:
        """Queue an event of the per-instrument input ``k`` for an instrument with no lane yet: listing ``j``
        (``listings`` of them, numbered in order of their first push; ``j == listings`` starts a new one). Its
        events are state, in snapshots; the instrument's first cross-section moves them to its lane."""
        ev = self.events
        if ev.global_[k]:
            raise ValueError(f"event input {k} is global: push it without a listing")
        if not 0 <= j <= len(self.listings):
            raise ValueError(f"no listing {j}: there are {len(self.listings)}")
        fresh = j == len(self.listings)
        sources = [None if g else ev.source(i) for i, g in enumerate(ev.global_)] if fresh else self.listings[j]
        out = ev.push(sources[k], k, float(known_at), [float(v) for v in values], None, revisions)
        if fresh:
            self.listings.append(sources)
        return out

    def drop_listing(self, j) -> None:
        """Forget listing ``j``'s events (its instrument left the universe before it reported)."""
        del self.listings[j]

    @property
    def listings(self) -> list:
        return self._listings

    def drain_events(self) -> tuple:
        """``(taken, late)`` since the last call (see ``PyStream.drain_events``)."""
        return self.events.drain()

    @property
    def event_end(self) -> float:
        return self.events.end

    def adjust_state(self, lane):
        """Design 0020: lane ``lane``'s adjust kernel after the last update (the live checks, W0217 and W0218)."""
        return _adjust_of(self._lanes[lane].sources)

    def reserve_actions(self, n) -> None:
        """Design 0020, §6.1: room for ``n`` pending actions in every lane's adjust kernel, and in lanes and listings
        added later."""
        _action_capacity(n)
        if self.events is None:
            return
        self.events.actions = int(n)
        for sources in [lane.sources for lane in self._lanes] + list(self._listings):
            for src in sources:
                if src is not None and src.adjust is not None:
                    src.adjust.capacity = int(n)

    def _ends(self, rows, present) -> list:
        """``{lane: [(t, end(t)) per event input]}`` for the present lanes, checked (before anything changes). A
        global input is one state for every lane: the lanes of a cross-section must end their rows together (and
        start them together if the program reads its ``at_open``), each cross-section after the previous one."""
        if self.events is None:
            return {}
        out = {}
        for j in present:
            last = self._lanes[j].last if j < len(self._lanes) else [-math.inf] * len(self._times)
            out[j] = []
            for spec, p in zip(self.ir.events, self._event_t):
                t = rows[j][spec.decl.t_input]
                out[j].append((t, float(_ends_after(spec.decl, [t], last[p])[0])))
        for k, src in enumerate(self.events.shared):
            if src is None or not present:
                continue
            name = self.ir.events[k].decl.name
            ends = {out[j][k][1] for j in present}
            if len(ends) > 1:
                raise ValueError(f"engine rejected the cross-section: the global event input `{name}` is one state "
                                 "for every instrument, so the instruments of a cross-section must end their rows "
                                 "at the same time (design 0023, D7)")
            if src.cursors[1] is not None and len({out[j][k][0] for j in present}) > 1:
                raise ValueError(f"engine rejected the cross-section: the program reads `{name}.at_open`, one state "
                                 "for every instrument, so the instruments of a cross-section must start their rows "
                                 "at the same time")
            if ends.pop() <= src.h:
                raise ValueError(f"engine rejected the cross-section: the rows of the global event input `{name}` "
                                 "must end after the previous cross-section's: an event pushed between two "
                                 "cross-sections ending together would be visible to the first in a backtest")
        return out

    def _list(self, n, listings) -> list:
        """The lanes from ``self.lanes`` to ``n``, fresh; ``listings`` (``{lane: listing}``) gives a new lane the
        events queued for its instrument before it had one. Nothing is attached yet."""
        fresh = [self._fresh_lane() for _ in range(len(self._lanes), n)]
        listings = listings or {}
        if len(set(listings.values())) < len(listings):
            raise ValueError("engine rejected the cross-section: a listing given to two lanes")
        for lane, j in listings.items():
            if not len(self._lanes) <= lane < n or not 0 <= j < len(self.listings):
                raise ValueError(f"engine rejected the cross-section: listing {j} for lane {lane}, which isn't new")
            fresh[lane - len(self._lanes)].sources = self.listings[j]
        return fresh

    def _advance(self, ends, present) -> None:
        """Steps 1 to 3 of §3.3 on every present lane, a global input once for all of them."""
        ev = self.events
        for k, src in enumerate(ev.shared):
            if src is not None and present:
                ev.advance(src, k, None, *ends[present[0]][k])
        for j in present:
            for k, src in enumerate(self._lanes[j].sources):
                if src is not None:
                    ev.advance(src, k, j, *ends[j][k])
        ev.end = max((h for j in present for _, h in ends[j]), default=NAN)

    def _done(self, present) -> None:
        for j in present:
            for k in range(len(self.ir.events)):
                src, lane = self._source(k, j)
                src.done(lane)

    # --- snapshots (design 0006, D7 and §10's panel extension) -------------------
    def snapshot(self) -> bytes:
        """The panel's exact state in the snapshot format: every lane so far
        (present now or not), each with its last timestamps and its nodes; a
        ``cs_account`` lane's held value with its lane. A portfolio node is
        cross-lane: each lane's copy of it (never stepped) writes an empty
        state after its tag, as Rust's lanes do, and the portfolio's state
        (design 0015 §12) follows the last lane, one portfolio after another
        in node order."""
        w = _snap.Writer()
        w.header(_snap.KIND_PANEL, self.program.fingerprint, [i for i, _ in self._times], self.ticks,
                 self.overflow.header())
        w.u64(len(self._lanes))
        nodes = self.ir.nodes
        for j, lane in enumerate(self._lanes):
            for t in lane.last:
                w.f64(t)
            for i, (node, kind) in enumerate(zip(nodes, self._kind)):
                tag = node_tag(node.op)
                w.u8(tag)
                if kind == "account":
                    w.f64(self._held[i][j])
                elif tag:
                    _kernel(lane.kernels[i]).save(w)
                if node.gate is not None:
                    w.f64s(lane.vals[i:i + node.n_out])
            for src in lane.sources:  # design 0023, D11: a per-instrument event input's state, after the nodes
                if src is not None:
                    src.save(w)
        if self.events is not None:  # then the listings, each input's next sequence number, the global inputs
            w.u64(len(self._listings))
            for sources in self._listings:
                for src in sources:
                    if src is not None:
                        src.save(w)
            self.events.save_seqs(w)
            for src in self.events.shared:
                if src is not None:
                    src.save(w)
        if self.ir.keeps_splits_memo:  # design 0020, phase 3: the splits memo, before the portfolios
            _save_splits_memo(self.split_memo, w)
        for i in sorted(self._portfolios):  # the portfolios last: `portfolio.snapshot_state` reads them there
            self._portfolios[i].save(w)
        return w.seal()

    @classmethod
    def restore(cls, program: PyProgram, data) -> "PyPanelStream":
        """A fresh panel stream of ``program`` loaded with ``data``: its lanes
        are added first, then loaded. Raises a ``weir.snapshot.SnapshotError``."""
        s = cls(program.ir, program)
        r, ticks, overflow = _snap.open_snapshot(data, _snap.KIND_PANEL, program.fingerprint,
                                                 [i for i, _ in s._times])
        s.ticks = ticks
        s.overflow.restore(*overflow)
        nodes = program.ir.nodes
        lanes = r.len(len(nodes))  # each lane takes at least a tag per node
        s._add_lanes(lanes)
        for j, lane in enumerate(s._lanes):
            lane.last = [_load_time(r) for _ in s._times]
            for i, (node, kind) in enumerate(zip(nodes, s._kind)):
                tag = node_tag(node.op)
                r.check(r.u8() == tag, "a node's kernel differs from the program's")
                if kind == "account":
                    s._held[i][j] = r.f64()
                elif kind == "portfolio":
                    lane.kernels[i].load(r, 0)
                elif tag:
                    _kernel(lane.kernels[i]).load(r)
                if node.gate is not None:
                    lane.vals[i:i + node.n_out] = r.f64s(node.n_out)
            for src in lane.sources:
                if src is not None:
                    src.load(r)
        if s.events is not None:
            ev = s.events
            for _ in range(r.len(1)):
                sources = [None if g else ev.source(k) for k, g in enumerate(ev.global_)]
                for src in sources:
                    if src is not None:
                        src.load(r)
                s._listings.append(sources)
            ev.load_seqs(r)
            for src in ev.shared:
                if src is not None:
                    src.load(r)
        if program.ir.keeps_splits_memo:
            s.split_memo = _load_splits_memo(r)
        for i in sorted(s._portfolios):
            s._portfolios[i].load(r, lanes)
        r.finish()
        return s

    def update(self, values, presence, listings=None) -> np.ndarray:
        """``values`` (N, inputs), ``presence`` (N,) -> outputs (N, n_outputs), NaN where absent.
        ``listings`` (design 0023): ``{new lane: listing}``, the events pushed for an instrument before it had a
        lane (``push_listing``), which become its lane's before its first row."""
        presence = [bool(p) for p in presence]
        N = len(presence)
        if N < len(self._lanes):
            raise ValueError(f"engine rejected the cross-section: {N} lanes given, but the panel has "
                             f"{len(self._lanes)}")
        rows = [[float(v) for v in row] for row in np.asarray(values, dtype=np.float64).reshape(N, -1)] if N else []
        present = [j for j in range(N) if presence[j]]
        for j in present:  # timestamps, checked before anything changes
            for k, (i, name) in enumerate(self._times):
                got = rows[j][i]
                last = self._lanes[j].last[k] if j < len(self._lanes) else -math.inf
                if _isnan(got):
                    raise ValueError(f"engine rejected the cross-section: timestamp `{name}` of lane {j} is NaN")
                if got < last:
                    raise ValueError(f"engine rejected the cross-section: timestamp `{name}` of lane {j} went "
                                     f"backwards ({got:.0f} us after {last:.0f} us)")
            for k, bar in self._spacing:
                (i, name), last = self._times[k], (self._lanes[j].last[k] if j < len(self._lanes) else -math.inf)
                if rows[j][i] - last < bar:
                    err = spacing_error(name, None, bar, rows[j][i] - last)
                    raise ValueError(f"engine rejected the cross-section: {err}")
            for k, tab in self._ranges:
                i, name = self._times[k]
                if not tab.contains(rows[j][i]):
                    from .calendars import range_error
                    raise ValueError(f"engine rejected the cross-section: {range_error(name, None, rows[j][i], tab)}")
        ends = self._ends(rows, present)
        if self.events is not None:  # design 0020, §6.1: each present lane's adjust kernel (a new lane's listing's)
            for j in present:
                if j < len(self._lanes):
                    sources = self._lanes[j].sources
                else:
                    li = (listings or {}).get(j)
                    sources = self._listings[li] if li is not None and 0 <= li < len(self._listings) else ()
                for k, src in enumerate(sources):
                    if src is not None:
                        try:
                            src.check_actions(k, j, *ends[j][k])
                        except ActionsFull as e:
                            raise ValueError(f"engine rejected the cross-section: {e}") from None
        self._add_lanes(N, self._list(N, listings) if self.events is not None else ())
        for j in sorted((listings or {}).values(), reverse=True):
            del self._listings[j]
        lanes = self._lanes
        for j in present:
            lanes[j].last = [rows[j][i] for i, _ in self._times]
        if self.events is not None:
            self._advance(ends, present)
        nodes = self.ir.nodes
        for i, (node, kind) in enumerate(zip(nodes, self._kind)):
            if kind == "portfolio":
                args = [[lanes[j].vals[a] if presence[j] else NAN for j in range(N)] for a in node.args]
                out = [[NAN] * node.n_out for _ in range(N)]
                self._portfolios[i].row(presence, *args, out)
                for j in present:
                    lanes[j].vals[i:i + node.n_out] = out[j]
                continue
            if kind == "cs" or kind == "account":
                def col(a):
                    return [lanes[j].vals[a] if presence[j] else NAN for j in range(N)]

                r = (account_row(node.params, col(node.args[0]), presence, self._held[i]) if kind == "account" else
                     cs_node_row(self.ir.nodes, node, col, presence))
                for j in present:
                    lanes[j].vals[i] = r[j]
                continue
            gate = node.gate
            for j in present:
                v = lanes[j].vals
                if gate is not None and not gate_open(v[gate]):
                    continue  # a node on a higher timeframe holds its value (design 0018, D7)
                if kind == "ev":
                    k, ekind, ej, en, mode = node.params
                    src, lane = self._source(int(k), j)
                    v[i] = src.read(int(mode), lane, int(ekind), int(ej), en)
                elif kind == "input":
                    v[i] = rows[j][int(node.params[0])]
                elif kind == "const":
                    v[i] = node.params[0]
                elif kind == "slot":
                    pass  # written by the multi-output node just before it
                elif kind == "multi":
                    out = lanes[j].kernels[i].step([v[a] for a in node.args])
                    v[i:i + len(out)] = out
                else:
                    v[i] = lanes[j].kernels[i](*[v[a] for a in node.args])
        if self.events is not None:
            self._done(present)
        self.ticks += 1  # live, the overflow row stays 0, as in Rust's row schedule
        out = np.full((N, len(self.ir.outputs)), NAN)
        for j in present:
            out[j] = [lanes[j].vals[o] for o in self.ir.outputs]
        return _outputs(out)
