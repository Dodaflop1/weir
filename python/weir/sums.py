"""Sums of products that depend on the numbers only, not on where they sit in memory.

``a @ b`` hands the work to the BLAS library numpy was built with, and some
of them (Apple's Accelerate on an Intel Mac, for one) group the additions by
the arrays' addresses. The same data then gives a last digit that changes
from one call to the next. Weir's statistics use these two functions instead.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import numpy as np

_ALIGN = 64  # bytes: a cache line, and the widest vector any BLAS loads


def dot(a, b) -> float:
    """``a @ b`` for two vectors: numpy's own pairwise sum, whose grouping depends on the length only."""
    return float(np.add.reduce(a * b))


def aligned(shape, dtype=np.float64) -> np.ndarray:
    """An uninitialised C-ordered array that starts at a multiple of 64 bytes."""
    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    raw = np.empty(size + _ALIGN, dtype=np.uint8)
    at = -raw.ctypes.data % _ALIGN
    return raw[at:at + size].view(dtype).reshape(shape)


def matmul(a, b) -> np.ndarray:
    """``a @ b`` for two matrices, by BLAS (a plain loop is many times slower) but always from and to arrays
    that start at a multiple of 64 bytes, so it groups the additions the same way every time. An input that
    already does (see ``aligned``) is not copied."""
    out = aligned((a.shape[0], b.shape[1]), np.result_type(a, b))
    return np.matmul(_at_64(a), _at_64(b), out=out)


def _at_64(x):
    if x.flags.c_contiguous and x.ctypes.data % _ALIGN == 0:
        return x
    y = aligned(x.shape, x.dtype)
    y[...] = x
    return y
