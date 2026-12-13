"""The program and data of ``tests/golden/v20_operators`` (design 0040).
Imported by the tests (``tests/test_operators.py``, ``Goldens``), which check
that the golden files still describe them; the files themselves were written
once by the Python engine (``write``) and are never regenerated.

One program with every operator of design 0040 that has a kernel (IR 20):
``%`` of two series, by a negative literal, of a literal by a series and of a
ticked price; ``floor``, ``ceil`` and ``round`` with 0, 2 and -1 decimals
(halves included), of a ticked price too; ``cumprod``; ``rolling_skew`` and
``rolling_kurt``, of a ticked price too; bars since the high and the low;
``valuewhen`` of a ratio (0th and 2nd occurrence), of a ticked price and of a
duration. And the sugar (``crossover``, ``crossunder``, ``either``, ``both``,
``highest``), skew, ``valuewhen`` and bars since the high on a one-minute
timeframe (``on=``), and a cross-sectional rank of each lane's skew, which
makes it a panel program.

The data, 400 rows one to seven seconds apart: ``a`` and ``b`` on a quarter
grid (ties, runs, halves, -0.0, NaN in one of the two and in both, an infinity
in each, a stretch where ``a`` holds still for longer than the windows, zeros
in ``b`` for ``%``), and ``p``, a price on a quarter tick. The panel golden
runs three lanes of such data, each present on its own rows, the third listing
late.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Price, Ratio, Time, bars_since_highest, bars_since_lowest, both, ceil, crossover,  # noqa: E402
                  crossunder, cs_rank, cumprod, either, floor, highest, isnan, lag, rolling_kurt, rolling_skew,
                  seconds, signal, timeframe, valuewhen, where)

SEC = 1_000_000.0
T0 = 1_700_000_000_000_000.0
ROWS = 400
LANES, PANEL_ROWS = 3, 100
QUARTER = Price(tick=0.25)


def _num(c):
    """A condition as a ratio that keeps its NaN visible: 1, 0, or -1 for NaN."""
    return where(isnan(c), -1.0, where(c, 1.0, 0.0))


@signal
def v20_operators(t: Time, a: Ratio, b: Ratio, p: QUARTER):
    m = timeframe("1min", bar="1s")
    return {
        "mod_ab": a % b,
        "mod_lit": a % -0.75,
        "mod_rlit": 5.0 % b,
        "mod_p": p % 1.5,
        "floor_a": floor(a),
        "ceil_a": ceil(a / 4.0),
        "round_a": round(a / 2.0),
        "round_2": round(a / 7.0, 2),
        "round_m1": round(a * 13.0, -1),
        "floor_p": floor(p),
        "cumprod": cumprod(1.0 + a / 16.0),
        "skew5": rolling_skew(a, 5),
        "kurt6": rolling_kurt(a, 6),
        "skew_p": rolling_skew(p, 8),
        "hb": bars_since_highest(a, 5),
        "lb": bars_since_lowest(b, 4),
        "hb_p": bars_since_highest(p, 6),
        "vw0": valuewhen(b > 0.0, a),
        "vw2": valuewhen(b > 0.0, a, 2),
        "vw_p": valuewhen(a > b, p),
        "vw_dt": valuewhen(a > 1.0, t - lag(t, 1)) / seconds(1),
        "cross": _num(crossover(a, b)),
        "cross_lit": _num(crossunder(a, 0.5)),
        "either": _num(either(a > 0.0, b > 0.0, a > b)),
        "both": _num(both(a > 0.0, b > 0.0)),
        "hi": highest(a, 4),
        "on_skew": rolling_skew(m.last(a), 3, on=m),
        "on_vw": valuewhen(m.last(b) > 0.0, m.last(a), 1, on=m),
        "on_hb": bars_since_highest(m.last(p), 3, on=m),
        "xs_rank": cs_rank(rolling_skew(a, 5), pct=True),   # a panel program: lanes ranked by their skew
    }


def columns(seed, rows):
    """``[t, a, b, p]``, each ``rows`` long (``p`` in quarter ticks' prices)."""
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
    a[rng.random(rows) < 0.04] = np.nan          # NaN in a only, in b only, in both
    b[rng.random(rows) < 0.04] = np.nan
    both_nan = rng.random(rows) < 0.02
    a[both_nan] = b[both_nan] = np.nan
    a[int(rows * 0.7)] = np.inf
    b[int(rows * 0.8)] = -np.inf
    p = 100.0 + np.cumsum(rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5], rows))
    p[rng.random(rows) < 0.03] = np.nan
    return [t, a, b, p]


def data():
    return columns(40, ROWS)


def engine_columns(cols):
    """The columns as the engine receives them: the ticked price in quarter ticks."""
    t, a, b, p = cols
    return [t, a, b, p * 4.0]


def panel():
    """``(cols, presence)``: (LANES * PANEL_ROWS) columns lane after lane, and the cells present."""
    rng = np.random.default_rng(4040)
    t = T0 + np.cumsum(rng.choice([1, 2, 5], PANEL_ROWS)) * SEC
    lanes = [columns(100 + lane, PANEL_ROWS) for lane in range(LANES)]
    presence = rng.random((LANES, PANEL_ROWS)) < 0.7
    presence[0, :] = True
    presence[2, :PANEL_ROWS // 3] = False      # lane 2 lists late
    cols = [np.concatenate([t] * LANES)] + [np.concatenate([lanes[ln][c] for ln in range(LANES)]) for c in range(1, 4)]
    return engine_columns(cols), presence.reshape(-1)


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the three files with the Python engine."""
    from weir import engine_py
    prog = engine_py.PyProgram(v20_operators.ir, v20_operators.program_text)
    path = os.path.join(golden_dir, "v20_operators")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0040's everyday operators (IR 20): %, floor, ceil, round, cumprod, skew, kurtosis, bars "
                "since the high or low, valuewhen, with the sugar, on a timeframe and a quarter tick\n")
        f.write(v20_operators.saved_ir())
    cols = engine_columns(data())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v20_operators.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(ROWS):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    pcols, presence = panel()
    cube = prog.batch_panel([c.reshape(LANES, PANEL_ROWS).T.copy() for c in pcols],
                            presence.reshape(LANES, PANEL_ROWS).T.copy())   # (outputs, T, N)
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v20_operators.weir-ir on a panel, written once by Weir's Python reference "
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


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
