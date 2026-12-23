"""The same data gives the same bits wherever it sits in memory.

    python -m pytest -q tests/test_memory_layout.py

``a @ b`` groups its additions by the arrays' addresses on some BLAS
libraries (Apple's Accelerate on an Intel Mac), so a Sharpe interval changed
in its last digit from one call to the next. The statistics use ``weir.sums``
instead. On a machine whose BLAS doesn't do this, the source check at the end
is the test that catches a new ``@``.
"""

import ast
import glob
import os
import pickle
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import relative, sums  # noqa: E402
from weir.research import deflated_sharpe, effective_trials, pbo, stats, walk_forward  # noqa: E402

OFFSETS = range(24)  # in float64s: three cache lines


def at(x, k):
    """A copy of ``x`` that starts ``k`` items past a multiple of 64 bytes."""
    buf = sums.aligned((x.size + k,), x.dtype)
    out = buf[k:].reshape(x.shape)
    out[...] = x
    return out


def bits(x):
    """``x`` (a number, an array, a frame, or a dict of them) as bytes."""
    if isinstance(x, dict):
        return {k: bits(v) for k, v in x.items()}
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    x = np.asarray(x)
    return pickle.dumps(x.tolist()) if x.dtype == object else x.tobytes()


class Everywhere(unittest.TestCase):
    """Each function on the same data at every offset, while small arrays of many sizes are kept, so that its own
    temporary arrays land somewhere new each time. The series are short on purpose: macOS gives arrays below about
    1 kB any multiple of 16 bytes, and longer ones always a multiple of 512, where nothing varies."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.R = rng.normal(0.0004, 0.01, (331, 7)) + rng.normal(0, 0.004, (331, 1))

    def assert_same(self, fn, *arrays):
        first, held = None, []
        for k in OFFSETS:
            held.append([np.empty(n) for n in range(1 + k % 2, 130, 2)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = bits(fn(*(at(x, k + i) for i, x in enumerate(arrays))))
            first = got if first is None else first
            self.assertEqual(got, first, f"offset {k}")

    def test_dot(self):
        rng = np.random.default_rng(0)
        for n in [*range(1, 70), 100, 129, 331, 1000]:
            x, y = rng.normal(size=(2, n))
            self.assert_same(sums.dot, x, y)
            self.assertTrue(np.isclose(sums.dot(x, y), sum(a * b for a, b in zip(x, y)), rtol=1e-10, atol=1e-12))

    def test_matmul(self):
        rng = np.random.default_rng(0)
        for dtype in (np.float32, np.float64):
            for t, k, n in ((1, 1, 1), (3, 16, 1), (5, 16, 7), (70, 16, 33), (50, 331, 9), (130, 67, 130)):
                a, b = rng.normal(size=(t, k)).astype(dtype), rng.normal(size=(k, n)).astype(dtype)
                self.assert_same(sums.matmul, a, b)
                got = sums.matmul(a, b)
                self.assertEqual(got.dtype, dtype)
                np.testing.assert_allclose(got, np.einsum("ij,jk->ik", a, b), rtol=0,
                                           atol=1e-4 if dtype == np.float32 else 1e-12)

    def test_matmul_takes_any_layout(self):
        a, b = np.random.default_rng(1).normal(size=(2, 40, 40))
        want = sums.matmul(a, b).tobytes()
        self.assertEqual(sums.matmul(np.asfortranarray(a), np.asfortranarray(b)).tobytes(), want)
        self.assertEqual(sums.matmul(np.repeat(a, 2, axis=1)[:, ::2], b).tobytes(), want)

    def test_aligned(self):
        for shape in ((1,), (3, 5), (2, 3, 4)):
            for dtype in (np.float32, np.float64):
                x = sums.aligned(shape, dtype)
                self.assertEqual((x.shape, x.dtype, x.ctypes.data % 64), (shape, np.dtype(dtype), 0))
                self.assertTrue(x.flags.c_contiguous and x.flags.writeable)

    def test_deflated_sharpe(self):
        for block in (1, 5):
            self.assert_same(lambda R: deflated_sharpe(R, draws=700, block=block), self.R)

    def test_effective_trials(self):
        self.assert_same(lambda R: effective_trials(R, draws=700), self.R)

    def test_pbo(self):
        for metric in ("sharpe", "mean"):
            self.assert_same(lambda R: pbo(R, blocks=8, metric=metric), self.R)

    def test_walk_forward_interval(self):
        for periods in range(60, 140, 7):
            for score in (True, False):
                self.assert_same(lambda R: walk_forward(R, train=40, test=10, horizon=3, score=score)["stats"],
                                 self.R[:periods])

    def test_stats_against_a_benchmark(self):
        def run(p, b):
            days = pd.bdate_range("2022-01-03", periods=len(p))
            equity, bench = (pd.Series(at(v, k), index=days) for k, v in enumerate((p, b)))
            base = stats(equity, np.zeros(0), 1e4)  # what a result's stats(benchmark=) does
            return relative.extend(base, equity, bench, 252, "B", 0.02)
        for n in range(20, 120, 9):
            R = self.R[:n]
            self.assert_same(run, *(1e4 * np.cumprod(1 + R[:, j]) for j in (0, 1)))
            self.assert_same(lambda p, b: relative.measures(p, b, np.zeros(len(p)), 252), R[:, 0], R[:, 1])


class Source(unittest.TestCase):
    def test_no_other_blas_in_the_package(self):
        """Only ``sums.py`` may multiply with BLAS or LAPACK. ``research.py`` keeps one ``np.corrcoef``: the
        bull-flag shadow run pins that file."""
        blas = {"dot", "inner", "vdot", "matmul", "tensordot", "corrcoef", "cov", "polyfit", "lstsq", "linalg"}
        found = []
        root = os.path.dirname(weir.__file__)
        for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
            name = os.path.relpath(path, root)
            if name == "sums.py":
                continue
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
                    found.append((name, "@"))
                elif isinstance(node, ast.Attribute) and node.attr in blas:
                    if isinstance(node.value, ast.Name) and node.value.id == "np":
                        found.append((name, node.attr))
        self.assertEqual(found, [("research.py", "corrcoef")])


if __name__ == "__main__":
    unittest.main()
