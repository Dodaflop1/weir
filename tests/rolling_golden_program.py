"""The program and data of ``tests/golden/v14_rolling`` (design 0019, phase 2)
and of the phase-1 snapshot ``tests/golden/snapshots/rolling_phase1``.
Imported by the tests, which check that the golden files still describe them;
the files themselves were written once by the Python engine (see ``write`` and
``write_phase1_snapshot``) and are never regenerated.

One program with every operator of design 0019 (IR 14): order statistics
(the median of an odd and an even window, a quantile in each interpolation,
ranks with each method, ascending or not, ``pct``), on count and time windows;
covariance, correlation and every output of the regression, with and without
``x=``, on count and time windows (a time window without ``x=`` regresses on
the timestamp, about 1.7e15 us); ``rolling_meandev``; ``rolling_weighted``;
a median, a correlation and a regression on a one-minute timeframe
(``on=``); and a cross-sectional rank of each lane's correlation, which makes
it a panel program.

The data, 400 rows one to seven seconds apart: ``a`` and ``b`` on a quarter
grid (ties, runs, -0.0 and +0.0, NaN in one of the two and in both, an
infinity in each, a stretch where ``a`` holds still for longer than the
windows, a stretch where ``b == 3 a + 1`` exactly), and ``p`` and ``q``,
prices near 1e6 moving by 1e-3 (the accuracy that the recompute and the
pivots protect). The panel golden runs three lanes of such data, each present
on its own rows, the third listing late.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Ratio, Time, cs_rank, rolling_corr, rolling_cov, rolling_meandev, rolling_median,  # noqa: E402
                  rolling_quantile, rolling_rank, rolling_regression, rolling_weighted, seconds, signal, timeframe)

SEC = 1_000_000.0
T0 = 1_700_000_000_000_000.0
ROWS = 400
LANES, PANEL_ROWS = 3, 100
SPLIT = 230  # where the phase-1 snapshot was taken


@signal
def v14_rolling(t: Time, a: Ratio, b: Ratio, p: Ratio, q: Ratio):
    m = timeframe("1min", bar="1s")
    reg = rolling_regression(q, 20, x=p)
    row = rolling_regression(q, 12)
    tim = rolling_regression(q, "30s", t=t)
    tx = rolling_regression(b, "20s", x=a, t=t)
    gated = rolling_regression(m.last(q), 4, on=m)
    return {
        "med5": rolling_median(a, 5),
        "med4": rolling_median(a, 4),
        "q_linear": rolling_quantile(a, 7, 0.3),
        "q_lower": rolling_quantile(a, 6, 0.0, interpolation="lower"),
        "q_higher": rolling_quantile(a, 6, 0.55, interpolation="higher"),
        "q_nearest": rolling_quantile(a, 5, 0.375, interpolation="nearest"),
        "q_midpoint": rolling_quantile(a, 8, 0.9, interpolation="midpoint"),
        "q_nrank": rolling_quantile(a, 10, 0.07, interpolation="nearest_rank"),
        "rank_avg": rolling_rank(a, 6),
        "rank_min_desc": rolling_rank(a, 6, method="min", ascending=False),
        "rank_max_pct": rolling_rank(b, 9, method="max", pct=True),
        "t_med": rolling_median(a, "5s", t=t),
        "t_linear": rolling_quantile(a, "8s", 0.9, t=t),
        "t_nrank": rolling_quantile(b, "8s", 0.19, interpolation="nearest_rank", t=t),
        "t_rank_pct": rolling_rank(a, "6s", pct=True, t=t),
        "t_rank_max": rolling_rank(b, "10s", method="max", ascending=False, t=t),
        "cov_ab": rolling_cov(a, b, 6),
        "corr_ab": rolling_corr(a, b, 6),
        "cov_pq": rolling_cov(p, q, 20),
        "corr_pq": rolling_corr(p, q, 20),
        "slope": reg.slope, "intercept": reg.intercept, "fitted": reg.fitted, "residual": reg.residual, "r2": reg.r2,
        "row_slope": row.slope, "row_fitted": row.fitted, "row_residual": row.residual, "row_r2": row.r2,
        "t_corr": rolling_corr(p, q, "30s", t=t),
        "t_cov_ab": rolling_cov(a, b, "12s", t=t),
        "tim_slope": tim.slope * seconds(1), "tim_fitted": tim.fitted, "tim_r2": tim.r2,
        "tx_slope": tx.slope, "tx_intercept": tx.intercept, "tx_r2": tx.r2,
        "mdev_p": rolling_meandev(p, 14),
        "mdev_a": rolling_meandev(a, 5),
        "wsum_p": rolling_weighted(p, [0.1, 0.2, 0.3, 0.4]),
        "wsum_a": rolling_weighted(a, [0.5, -1.0, 2.0]),
        "on_med": rolling_median(m.last(p), 3, on=m),
        "on_corr": rolling_corr(m.last(a), m.last(b), 3, on=m),
        "on_slope": gated.slope,
        "xs_rank": cs_rank(rolling_corr(p, q, 20), pct=True),   # a panel program: lanes ranked by their correlation
    }


def columns(seed, rows):
    """``[t, a, b, p, q]``, each ``rows`` long."""
    rng = np.random.default_rng(seed)
    t = T0 + np.cumsum(rng.choice([1, 2, 3, 7], rows)) * SEC
    a = np.round(rng.normal(0, 2, rows) * 4) / 4
    b = np.round(rng.normal(0, 2, rows) * 4) / 4
    for x in (a, b):
        x[rng.random(rows) < 0.05] = 0.0
        x[rng.random(rows) < 0.05] = -0.0
        for _ in range(rows // 40):  # runs of equal values
            i = int(rng.integers(0, rows - 6))
            x[i:i + int(rng.integers(2, 6))] = x[i]
    a[rows // 4:rows // 4 + 14] = 1.25          # a holds still for longer than the windows
    lin = slice(rows // 2, rows // 2 + 12)       # b == 3 a + 1, exactly
    a[lin] = np.round(rng.normal(0, 2, 12) * 4) / 4
    b[lin] = 3.0 * a[lin] + 1.0
    a[rng.random(rows) < 0.04] = np.nan          # NaN in a only, in b only, in both
    b[rng.random(rows) < 0.04] = np.nan
    both = rng.random(rows) < 0.02
    a[both] = b[both] = np.nan
    a[int(rows * 0.7)] = np.inf
    b[int(rows * 0.8)] = -np.inf
    p = 1e6 + np.cumsum(rng.normal(0, 1e-3, rows))
    q = 2.0 * p - 1e6 + rng.normal(0, 1e-4, rows)
    return [t, a, b, p, q]


def data():
    return columns(19, ROWS)


def panel():
    """``(cols, presence)``: (LANES * PANEL_ROWS) columns lane after lane, and the cells present."""
    rng = np.random.default_rng(1919)
    t = T0 + np.cumsum(rng.choice([1, 2, 5], PANEL_ROWS)) * SEC
    lanes = [columns(100 + lane, PANEL_ROWS) for lane in range(LANES)]
    presence = rng.random((LANES, PANEL_ROWS)) < 0.7
    presence[0, :] = True
    presence[2, :PANEL_ROWS // 3] = False      # lane 2 lists late
    cols = [np.concatenate([t] * LANES)] + [np.concatenate([lanes[l][c] for l in range(LANES)]) for c in range(1, 5)]
    return cols, presence.reshape(-1)


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = ("# Never regenerate it: a change to these bits is a change to what saved programs compute.\n")


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the three files with the Python engine."""
    from weir import engine_py
    prog = engine_py.PyProgram(v14_rolling.ir, v14_rolling.program_text)
    path = os.path.join(golden_dir, "v14_rolling")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0019's rolling operators (IR 14): order statistics, co-moments and regression, "
                "mean deviation, weighted sums, count and time windows, on a timeframe\n")
        f.write(v14_rolling.saved_ir())
    cols = data()
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v14_rolling.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(ROWS):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    pcols, presence = panel()
    cube = prog.batch_panel([c.reshape(LANES, PANEL_ROWS).T.copy() for c in pcols],
                            presence.reshape(LANES, PANEL_ROWS).T.copy())   # (outputs, T, N)
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v14_rolling.weir-ir on a panel, written once by Weir's Python reference "
                "engine (the Rust engine agreed).\n# Three instruments, each present on its own rows, the third "
                "listing late.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for bit, "
                "NaNs included.\n")
        f.write(f"lanes {LANES} rows {PANEL_ROWS}\n")
        for r in range(PANEL_ROWS):
            for lane in range(LANES):
                if presence[lane * PANEL_ROWS + r]:
                    ins = " ".join(_hex(c[lane * PANEL_ROWS + r]) for c in pcols)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


def write_phase1_snapshot(snap_dir):  # pragma: no cover - run once, by hand, on main before LUC-103
    """The Python engine of phase 1 (main at fbc3fd9) runs ``data()`` tick by tick, snapshots after
    ``SPLIT`` rows and records every row's outputs: phase 2 must restore that snapshot in both engines."""
    import weir
    cols = data()
    live = v14_rolling.live(engine="python")
    names = ["t", "a", "b", "p", "q"]
    rows = []
    state = None
    for i in range(ROWS):
        if i == SPLIT:
            state = live.state_bytes()
        out = live.update(**{n: c[i] for n, c in zip(names, cols)})
        rows.append(list(out.values()))
    with open(os.path.join(snap_dir, "rolling_phase1.weir-state"), "wb") as f:
        f.write(state)
    with open(os.path.join(snap_dir, "rolling_phase1.ticks"), "w") as f:
        f.write(f"# rolling_golden_program.v14_rolling run tick by tick by the Python engine of design 0019's "
                f"phase 1 ({weir.__version__}, main before LUC-103), on `data()`: rolling_phase1.weir-state was "
                f"taken after its first {SPLIT} rows; these are the rows after it,\n# each the inputs' bits -> "
                "the outputs' bits.\n" + HEADER)
        for i in range(SPLIT, ROWS):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in rows[i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    if sys.argv[1:] == ["phase1"]:
        write_phase1_snapshot(os.path.join(HERE, "golden", "snapshots"))
    else:
        write(os.path.join(HERE, "golden"))
