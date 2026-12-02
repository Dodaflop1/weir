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
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

NAN = float("nan")


def _isnan(x: float) -> bool:
    return x != x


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
    try:
        r = math.pow(x, k)
    except (ValueError, ZeroDivisionError):
        return NAN if not (x == 0.0 and k < 0) else math.inf
    except OverflowError:
        return math.inf
    return r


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
}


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


class RollSum:
    """Rolling sum of the last n values. NaN until n values seen or while a NaN
    is in the window. Compensated add/remove, with an exact recompute every n
    ticks so floating-point drift stays bounded (amortised O(1))."""

    def __init__(self, n, mean=False):
        self.n = n
        self.mean = mean
        self.buf = [0.0] * n
        self.head = 0
        self.count = 0
        self.nans = 0
        self.acc = _Neumaier()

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
        s = self.acc.value()
        return s / n if self.mean else s


class RollVar:
    """Rolling sample variance (ddof=1): Welford add/remove on values shifted by
    a pivot, with an exact two-pass recompute (and re-centring) every n ticks."""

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
        self.head += 1
        if self.head == n:
            self.head = 0
            if self.count == n:
                self._recompute()
        if self.count < n or self.nans > 0:
            return NAN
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


class CumSum:
    def __init__(self):
        self.acc = _Neumaier()

    def step(self, x):
        if _isnan(x):
            return NAN
        self.acc.add(x)
        return self.acc.value()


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


class FFill:
    def __init__(self):
        self.v = NAN

    def step(self, x):
        if not _isnan(x):
            self.v = x
        return self.v


def make_stateful(op, params):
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
    raise ValueError(f"unknown stateful op {op!r}")


def _node_fn(op, params):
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
    return make_stateful(op, params).step


def make_multi(node):
    """A kernel with several outputs: ``step(list_of_args) -> list of n_out values``.
    Outputs 1..k-1 land in the ``slot`` nodes that follow the node."""
    if node.op == "scan":
        return Scan(node.body, node.params)
    raise ValueError(f"unknown multi-output op {node.op!r}")


class _Rows:
    """Row schedule over a list of IR nodes: every node runs once per call."""

    def __init__(self, nodes):
        self.nodes = nodes
        self.fns = []
        self.multi = [node.n_out > 1 or node.op == "scan" for node in nodes]
        for node, multi in zip(nodes, self.multi):
            if node.op in ("input", "const", "slot"):
                self.fns.append(None)
            elif multi:
                self.fns.append(make_multi(node))
            else:
                self.fns.append(_node_fn(node.op, node.params))
        self.vals = [NAN] * len(nodes)

    def run(self, inputs) -> list:
        vals = self.vals
        for i, node in enumerate(self.nodes):
            op = node.op
            if op == "input":
                vals[i] = float(inputs[int(node.params[0])])
            elif op == "const":
                vals[i] = node.params[0]
            elif op == "slot":
                pass  # written by the multi-output node just before it
            elif self.multi[i]:
                out = self.fns[i].step([vals[a] for a in node.args])
                vals[i:i + len(out)] = out
            else:
                vals[i] = self.fns[i](*[vals[a] for a in node.args])
        return vals


class Scan:
    """Recursive state. Each tick: if any capture is NaN, output NaN and keep
    the state (like ``ema``); otherwise run the body once on
    ``[previous state..., captures...]`` and take its outputs as the new state.
    Both schedules run this row by row, so they agree bit for bit."""

    def __init__(self, body, inits):
        self.k = body.n_state
        self.outputs = body.outputs
        self.rows = _Rows(body.nodes)
        self.state = [float(v) for v in inits]
        self._nan = [NAN] * self.k

    def step(self, caps) -> list:
        for c in caps:
            if _isnan(c):
                return self._nan
        vals = self.rows.run(self.state + caps)
        self.state = [vals[o] for o in self.outputs]
        return self.state


class PyProgram:
    """Executes an IR program (see ``compiler.IR``)."""

    def __init__(self, ir):
        self.ir = ir

    def batch(self, columns: list[np.ndarray]) -> np.ndarray:
        """Column schedule: run each node over its full input column."""
        ir = self.ir
        T = len(columns[0]) if columns else 0
        cols: list = [None] * len(ir.nodes)
        for i, node in enumerate(ir.nodes):
            if node.op == "input":
                cols[i] = [float(v) for v in columns[int(node.params[0])]]
                continue
            if node.op == "const":
                cols[i] = [node.params[0]] * T
                continue
            if node.n_out > 1 or node.op == "scan":
                # multi-output kernels (e.g. a scan's recurrence) step row by row
                k = make_multi(node)
                args = [cols[a] for a in node.args]
                outs = [[NAN] * T for _ in range(node.n_out)]
                for t in range(T):
                    r = k.step([c[t] for c in args])
                    for j in range(node.n_out):
                        outs[j][t] = r[j]
                cols[i:i + node.n_out] = outs
                continue
            if node.op == "slot":
                continue  # filled in by the multi-output node before it
            f = _node_fn(node.op, node.params)
            args = [cols[a] for a in node.args]
            if len(args) == 1:
                a0 = args[0]
                cols[i] = [f(a0[t]) for t in range(T)]
            elif len(args) == 2:
                a0, a1 = args
                cols[i] = [f(a0[t], a1[t]) for t in range(T)]
            else:
                a0, a1, a2 = args
                cols[i] = [f(a0[t], a1[t], a2[t]) for t in range(T)]
        return np.array([cols[o] for o in ir.outputs], dtype=np.float64).reshape(len(ir.outputs), T)

    def stream(self) -> "PyStream":
        return PyStream(self.ir)


class PyStream:
    """Row schedule: every node runs once per tick."""

    def __init__(self, ir):
        self.ir = ir
        self.rows = _Rows(ir.nodes)

    def update(self, inputs) -> float:
        """One tick; the first output (the only one for most signals)."""
        return self.rows.run(inputs)[self.ir.outputs[0]]

    def update_all(self, inputs) -> list:
        vals = self.rows.run(inputs)
        return [vals[o] for o in self.ir.outputs]

    def feed(self, columns: list[np.ndarray]) -> np.ndarray:
        """Ticks through the row schedule; returns (n_outputs, T)."""
        T = len(columns[0]) if columns else 0
        out = np.empty((len(self.ir.outputs), T))
        for t in range(T):
            out[:, t] = self.update_all([c[t] for c in columns])
        return out
