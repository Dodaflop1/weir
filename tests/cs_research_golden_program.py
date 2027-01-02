"""The program and data of ``tests/golden/v32_panel_cs_research`` (design 0024,
phase 3). Imported by ``tests/test_cs_research.py`` (``Goldens``), which checks
that the golden files still describe them; the files themselves were written
once by the Python engine (``write``) and are never regenerated.

One panel program with every op of IR 32: ``cs_quantile`` with each
interpolation and as the median, ``cs_std``, ``cs_winsorize`` on both tails and
on one, ``cs_bucket`` (also as a group, ``by=``), and ``cs_reg`` with every
output, on one and on three exposures, per group, with absorbed groups and
with a filter; ``min_count=`` on them and on ``cs_rank``.

The data, 70 rows of 12 instruments, four listing late and two delisting, with
gaps: ``a`` rounded to quarters on every other row (ties, -0.0), an outlier, and
in lane order on some rows the values whose compensated sums depend on the
order; exposures near 1 and near 20, one a multiple of another on some rows,
one constant within each group on others; a group of one; NaN in each input
and an infinity in the first two. ``.golden`` is the same program on the first
instrument alone, a cross-section of one.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Bool, Category, Ratio, cs_bucket, cs_median, cs_quantile, cs_rank, cs_regression,  # noqa: E402
                  cs_residual, cs_std, cs_winsorize, signal, where)
from weir.expr import INTERPOLATIONS  # noqa: E402

LANES, ROWS = 12, 70
# Values whose compensated sums change with the order they are added in: of the squares in `cs_std` and of the
# moments in `cs_reg` (`a` on the exposure `x`).
SQUARES = (1.5, 1.5 * 2.0 ** 53, -1.5, -1.5 * 2.0 ** 53, 2.0 ** 27, -2.0 ** 27)
ORDERED = ((1.5, 201326592.0, -0.75, 1.5, 2.0 ** 53), (-0.75, 0.5, 1.5 * 2.0 ** 53, -1.5 * 2.0 ** 53, 1.5))


@signal
def v32_panel_cs_research(a: Ratio, x: Ratio, size: Ratio, z: Ratio, s: Category, f: Bool):
    q = {f"q_{m}": cs_quantile(a, 0.3, m) for m in INTERPOLATIONS}
    third = cs_bucket(a, 3, among=f, min_count=2)
    one = cs_regression(a, x)
    many = cs_regression(a, [x, size, z], absorb=s, min_count=5)
    each = cs_regression(a, [x, z], by=s, among=f)
    return {**q, "median": cs_median(a, by=s), "std": cs_std(a), "std_in": cs_std(a, by=s, among=f),
            "tails": cs_winsorize(a, 0.29), "tail": cs_winsorize(a, lower=0.0, upper=0.4, by=s),
            "fifth": where(cs_bucket(a, 5) >= 4, 1.0, 0.0), "third": where(third == 1, 1.0, 0.0),
            "in_third": cs_std(size, by=third), "rank": cs_rank(a, by=s, pct=True, min_count=3),
            "slope": one.slope, "intercept": one.intercept, "fitted": one.fitted, "residual": one.residual,
            "r2": one.r2, "absorbed": many.residual, "absorbed_fit": many.fitted, "absorbed_r2": many.r2,
            "b1": many.slopes[0], "b2": many.slopes[1], "b3": many.slopes[2],
            "each": each.residual, "each_b": each.slopes[1], "each_a": each.intercept, "each_r2": each.r2,
            "sized": cs_residual(where(a > 0.0, 1.0, 0.0), [size, a > 1.0], by=cs_bucket(size, 2))}


def normal(rng, loc, scale, shape):
    """``rng.normal(loc, scale, shape)``, bit for bit as numpy gives it on x86-64 (``loc + scale * z``, two roundings),
    on every platform, as ``adjusted_golden_program.uniform`` does for its draws: numpy's macOS arm64 build fuses the
    multiply and add (one rounding), which changed the last bit of some inputs, and so the outputs."""
    return loc + scale * rng.standard_normal(shape)


def panel():
    """``(cols, presence)``: each input as (LANES, ROWS), and the cells present."""
    rng = np.random.default_rng(2800)
    shape = (LANES, ROWS)
    a = normal(rng, 0, 2, shape)
    a[:, ::2] = np.round(a[:, ::2] * 4) / 4
    a[(a == 0.0) & (rng.random(shape) < 0.5)] = -0.0
    x, size, z = normal(rng, 1, 0.3, shape), normal(rng, 20, 2, shape), np.round(normal(rng, 0, 1, shape) * 2) / 2
    # the one draw from the distribution's tail, which numpy makes with the C library's `log1p`: as recorded
    size[9, 18] = float.fromhex("0x1.8d73977ae00dap+3")
    s = np.minimum(np.arange(LANES) // 4, 2)[:, None] * np.ones(shape)
    s[11] = 3.0                                # a group of one
    s[:, 40:] = rng.integers(0, 3, (LANES, 30))
    f = (rng.random(shape) < 0.75).astype(float)
    a[3, 10] = 1e6                             # an outlier
    size[:, 15:18] = 2.0 * x[:, 15:18]         # collinear with x
    z[:, 20:23] = np.where(s[:, 20:23] == 1, 0.1, 0.7)  # constant within every group
    a[:, 30:32] = 0.1                          # no spread
    for c in (a, x, size, z, s, f):
        c[rng.random(shape) < 0.03] = np.nan
    presence = rng.random(shape) < 0.93
    presence[8:, :12] = False                  # lanes 8 to 11 list late
    presence[2, 50:] = presence[9, 60:] = False
    presence[0, :] = True
    a[5, 45], x[6, 47] = np.inf, -np.inf
    for r in (5, 35):
        presence[:6, r], presence[6:, r], a[:6, r] = True, False, SQUARES
    for r in (6, 36):
        presence[:5, r], presence[5:, r] = True, False
        a[:5, r], x[:5, r] = ORDERED
    return [a, x, size, z, s, f], presence


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


def run(engine_program):
    """The outputs as (outputs, ROWS, LANES)."""
    cols, presence = panel()
    return np.asarray(engine_program.batch_panel([c.T.copy() for c in cols], presence.T.copy()))


def single():
    """The first instrument's columns: it is present on every row."""
    return [c[0].copy() for c in panel()[0]]


def write(golden_dir):  # pragma: no cover - run once, by hand
    from weir import engine_py
    sig = v32_panel_cs_research
    path = os.path.join(golden_dir, sig.name)
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0024's cross-sectional research ops (IR 32): cs_quantile, cs_std, cs_winsorize, cs_bucket and "
                "cs_reg\n" + sig.saved_ir())
    cols, presence = panel()
    prog = engine_py.PyProgram(sig.ir, sig.program_text)
    out = np.asarray(prog.batch(single()))
    with open(path + ".golden", "w") as f:
        f.write(f"# Expected output of {sig.name}.weir-ir on one instrument, written once by Weir's Python reference "
                "engine (the Rust engine agreed).\n"
                "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(ROWS):
            f.write(" ".join(_hex(c[i]) for c in single()) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    cube = run(prog)
    with open(path + ".panel-golden", "w") as f:
        f.write(f"# Expected output of {sig.name}.weir-ir, written once by Weir's Python reference engine (the Rust "
                "engine agreed).\n# Twelve instruments, four listing late and two delisting, with gaps.\n"
                "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for "
                f"bit, NaNs included.\nlanes {LANES} rows {ROWS}\n")
        for r in range(ROWS):
            for lane in range(LANES):
                if presence[lane, r]:
                    f.write(f"{r} {lane}: " + " ".join(_hex(c[lane, r]) for c in cols) + " -> "
                            + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
