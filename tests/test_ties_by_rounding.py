"""Settings that tie are told apart by nothing but rounding: the first one is picked, and ranks share the place.

A setting at three times the size has the same Sharpe ratio, and two settings that made their returns in another order
too; the last digits of their computed ratios differ. The picks of ``walk_forward``, ``pbo``, ``deflated_sharpe`` and a
sweep's ``best()``, and the ranks of the first two, went by those digits. ``exact_*`` below work in fractions.
"""

import itertools
import math
import os
import sys
import unittest
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import sweep_factories as SF  # noqa: E402
from test_sweep_composition import run  # noqa: E402
from weir.overfitting import deflated_sharpe, pbo, walk_forward  # noqa: E402


def key(rows, metric="sharpe"):
    """Orders settings as their exact metric does: the mean, or the signed square of the Sharpe ratio."""
    n = len(rows)
    mean = sum(rows) / n
    if metric == "mean":
        return mean
    var = sum((x - mean) ** 2 for x in rows) / (n - 1)
    return F(0) if var == 0 else (1 if mean > 0 else -1) * mean * mean / var


def whole(R, unit):
    """The returns as exact fractions: ``R`` holds whole numbers of ``unit``."""
    return [[F(int(x)) * F(unit) for x in col] for col in np.asarray(R).T]


def exact_pbo(R, unit, blocks, metric):
    cols, parts = whole(R, unit), np.array_split(np.arange(len(R)), blocks)
    out = []
    for c in itertools.combinations(range(blocks), blocks // 2):
        rows = [int(t) for k in c for t in parts[k]]
        rest = [int(t) for k in range(blocks) if k not in c for t in parts[k]]
        ins = [key([x[t] for t in rows], metric) for x in cols]
        oos = [key([x[t] for t in rest], metric) for x in cols]
        x = oos[ins.index(max(ins))]
        w = F(2 * sum(v < x for v in oos) + sum(v == x for v in oos) + 1, 2 * (len(cols) + 1))
        out.append(math.log(w / (1 - w)))
    return out


def drawn(seed, T=24, families=3):
    """Whole-number returns with many exact ties: each family of settings is one series in other sizes and orders within
    each block of four periods. ``(R, order)``."""
    r = np.random.default_rng(seed)
    cols = []
    for _ in range(families):
        base = r.integers(-9, 10, T)
        base[0], base[-1] = 7, -5
        for _ in range(int(r.integers(1, 4))):
            x = base.reshape(-1, 4)
            x = np.stack([row[r.permutation(4)] for row in x]).ravel()
            cols.append(x * int(r.choice([1, 2, 3, 5, 7])))
    R = np.stack(cols, axis=1)
    return R[:, r.permutation(R.shape[1])]


class Hand(unittest.TestCase):
    def test_the_reported_pick(self):
        R = np.array([[0.03, 0.01], [0.0, 0.0], [0.01, 0.02], [0.02, 0.01]])
        w = walk_forward(R, train=2, test=2)["windows"]
        self.assertEqual(w["pick"].tolist(), [0])

    def test_the_same_returns_in_another_size(self):
        """200 pairs, the second three times the first: the first is picked, and both share the first rank."""
        for seed in range(200):
            x = np.random.default_rng(seed).normal(0.001, 0.01, 60)
            R = np.stack([x, 3 * x], axis=1)
            w = walk_forward(R, train=30, test=10)["windows"]
            self.assertEqual((w["pick"].tolist(), w["test_rank"].tolist()), ([0] * 3, [1] * 3), seed)
            self.assertEqual(deflated_sharpe(R, draws=20)["best"], 0)
            self.assertEqual(set(np.round(pbo(R, blocks=4)["logits"], 12)), {0.0})

    def test_the_reported_ranks(self):
        R = np.array([[0.01, 0.02], [0.0, 0.0], [0.02, 0.05], [0.0, 0.0]])
        np.testing.assert_allclose(pbo(R, blocks=2)["logits"], [0.0, 0.0], atol=1e-15)

    def test_a_sweeps_best(self):
        data = SF.hand_data()
        sw = run(SF.hold_factory, data, settings=[{"n": 1.0}, {"n": 3.0}], workers=1, periods=365, freq="D")
        s = sw.table["sharpe"].astype(float)
        for a, b in ((1.0, 1.0 + 1e-14), (1.0 + 1e-14, 1.0)):
            sw.table["sharpe"] = [a, b]
            self.assertEqual(sw.best().name, 0)
        sw.table["sharpe"] = [1.0, 1.0 + 1e-6]                  # a real difference, however small it looks
        self.assertEqual(sw.best().name, 1)
        sw.table["sharpe"] = [math.nan, -3.0]
        self.assertEqual(sw.best().name, 1)
        self.assertFalse(s.isna().any())

    def test_nearly_equal_does_not_chain(self):
        """Three in a row, each within the margin of the next but the first not of the last: only what ties with the
        best counts, in any order."""
        from weir.overfitting import TIE, _first_best
        a, b, c = 1.0, 1.0 + 1.5 * TIE, 1.0 + 3.0 * TIE         # at 1 the margin is twice TIE
        for order in itertools.permutations((a, b, c)):
            first = next(i for i, x in enumerate(order) if x != a)
            self.assertEqual(_first_best(np.array(order)), first)


class Random(unittest.TestCase):
    def test_pbo(self):
        for seed in range(60):
            R = drawn(seed)
            for metric in ("sharpe", "mean"):
                for unit in (F(1, 1000), F(7, 9)):
                    X = R * float(unit)
                    dist = [j for j in range(R.shape[1]) if not any(np.array_equal(R[:, i], R[:, j]) for i in range(j))]
                    got = pbo(X, blocks=6, metric=metric)
                    np.testing.assert_allclose(got["logits"], exact_pbo(R[:, dist], unit, 6, metric), atol=1e-12,
                                               err_msg=f"{seed} {metric}")

    def test_walk_forward(self):
        ties = 0
        for seed in range(150):
            R = drawn(seed)
            cols = whole(R, F(1, 1000))
            for anchored in (True, False):
                w = walk_forward(R * 0.001, train=8, test=4, anchored=anchored)["windows"]
                for k in range(len(w)):
                    b = 8 + 4 * k
                    a = 0 if anchored else b - 8
                    ins = [key(x[a:b]) for x in cols]
                    flat = [len(set(x[a:b])) == 1 for x in cols]
                    ins = [None if f else v for v, f in zip(ins, flat)]
                    pick = ins.index(max(v for v in ins if v is not None))
                    self.assertEqual(w.at[k, "pick"], pick, (seed, k))
                    ties += sum(v == ins[pick] for v in ins) > 1
                    dist = [j for j in range(len(cols)) if not any(cols[i] == cols[j] for i in range(j))]
                    oos = [key(cols[j][b:b + 4]) for j in dist if len(set(cols[j][b:b + 4])) > 1]
                    own = key(cols[pick][b:b + 4])
                    if len(set(cols[pick][b:b + 4])) > 1:
                        self.assertEqual(w.at[k, "test_rank"], 1 + sum(v > own for v in oos), (seed, k))
        self.assertGreater(ties, 100)

    def test_real_differences_decide(self):
        """Without ties, nothing changes: the plain best and the plain ranks."""
        for seed in range(40):
            X = np.random.default_rng(seed).normal(0.0, 0.01, (64, 30))
            w = walk_forward(X, train=32, test=16)["windows"]
            for k, b in enumerate((32, 48)):
                sr = X[:b].mean(axis=0) / X[:b].std(axis=0, ddof=1)
                self.assertEqual(w.at[k, "pick"], int(np.argmax(sr)))
            sr = X.mean(axis=0) / X.std(axis=0, ddof=1)
            self.assertEqual(deflated_sharpe(X, draws=20)["best"], int(np.argmax(sr)))


if __name__ == "__main__":
    unittest.main()
