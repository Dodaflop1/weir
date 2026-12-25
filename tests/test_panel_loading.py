"""Loading a long frame into a panel fast (LUC-40, design 0004 D1).

``panel.from_long`` and ``panel.grid`` work from the MultiIndex's codes and
check duplicate pairs and each instrument's time order on the grid; only when
a check fails does the reference path (every check row by row) run, and it
raises the precise error. Checked here:

* **Fast == reference** on random long frames: duplicates, out-of-order rows,
  NaT timestamps, missing instruments, unused index levels, categorical,
  string, integer and mixed instrument labels, naive, time-zone-aware,
  nanosecond and integer-microsecond timestamps, sorted and unsorted rows.
  Either both raise the same error, or the grids, the results (bit for bit)
  and the warnings are the same; for a panel strategy, the bars, trades and
  open trades too.
* **Planted bugs**, each caught and reverted: a duplicate pair not rejected,
  one instrument's out-of-order row not rejected, results gathered to the
  wrong rows after an unsorted input.
"""

import datetime as dt
import copy
import os
import subprocess
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from weir import Orders, Price, Ratio, Time, cs_zscore, hour, lag, panel, strategy, units, where  # noqa: E402
from weir.orders import PanelResult  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
N_FRAMES = int(os.environ.get("WEIR_PANEL_LOADING", "300"))


def reference_from_long(df, cols):
    """``panel.from_long`` before LUC-40: every per-row array built and converted eagerly."""
    idx = df.index
    times = idx.get_level_values(0)
    insts = idx.get_level_values(1)
    if insts.hasnans:
        raise ValueError(f"the instrument level of the index has a missing value at row "
                         f"{int(np.argmax(np.asarray(insts.isna())))}")
    src = {c: df[c] for c in df.columns}
    for name, v in cols.items():
        if isinstance(v, pd.Series) and not v.index.equals(idx):
            v = v.reindex(idx)
        if len(v) != len(idx):
            raise ValueError(f"input `{name}` has {len(v)} rows, but the panel has {len(idx)}")
        src[name] = v
    us = panel.clock.to_us(times, "the timestamp level of the index")
    return panel.Long(us, np.asarray(times), np.asarray(insts, dtype=object), src, idx, times)


def reference_check_time_input(g, values, instruments, labels, name):
    panel.check_per_instrument(values, g.lane, instruments(), labels(), name)


def reference_gather(g, out):
    return out[:, g.t, g.lane]


def reference():
    """The whole pre-LUC-40 loading path, patched in."""
    return mock.patch.multiple(panel, from_long=reference_from_long, grid=panel._grid_reference,
                               check_time_input=reference_check_time_input, gather=reference_gather)


@weir.signal
def xs(close: Price, t: Time):
    z = cs_zscore(close / lag(close, 2) - 1.0)
    return {"z": z, "h": where(hour(t, "America/New_York") >= 12, z, -z)}


@weir.signal
def with_time_column(close: Price, ts: Time) -> Ratio:
    return weir.rolling_mean(close, "3h", t=ts) / close


@strategy(size=units(10), capital=30_000.0, sleeves=8)
def xs_strategy(open: Price, high: Price, low: Price, close: Price) -> Orders:
    z = cs_zscore(close / lag(close, 1) - 1.0)
    return Orders(entry=where(z > 0.5, 1.0, where(z < -0.5, -1.0, 0.0)), exit=close < lag(close, 2))


def random_long(seed: int) -> pd.DataFrame:
    """A random long frame, sometimes broken on purpose (see the module docstring)."""
    rng = np.random.default_rng(seed)
    n, T = int(rng.integers(1, 8)), int(rng.integers(1, 30))
    cells = [(t, i) for t in range(T) for i in range(n) if rng.random() < 0.75] or [(0, 0)]
    t_idx = np.array([c[0] for c in cells])
    i_idx = np.array([c[1] for c in cells])
    # row order
    layout = rng.choice(["time", "instrument", "interleaved", "shuffled", "reversed"])
    if layout == "instrument":
        order = np.lexsort((t_idx, i_idx))
    elif layout == "interleaved":  # instruments interleaved at random, each still in time order
        order = np.lexsort((t_idx, i_idx))
        keys = rng.random(len(order))
        by_inst = {}
        for r in order:
            by_inst.setdefault(i_idx[r], []).append(r)
        for rows in by_inst.values():
            keys[rows] = np.sort(keys[rows])
        order = np.argsort(keys, kind="stable")
    elif layout == "shuffled":
        order = rng.permutation(len(cells))
    elif layout == "reversed":
        order = np.arange(len(cells))[::-1]
    else:
        order = np.arange(len(cells))
    t_idx, i_idx = t_idx[order], i_idx[order]
    # duplicates
    if rng.random() < 0.15 and len(t_idx):
        r = int(rng.integers(len(t_idx)))
        at = int(rng.integers(len(t_idx) + 1))
        t_idx, i_idx = np.insert(t_idx, at, t_idx[r]), np.insert(i_idx, at, i_idx[r])
    R = len(t_idx)
    # timestamps
    step = rng.choice(["1h", "1D", "7s"])
    base = pd.date_range("2024-03-08 09:00", periods=T, freq=step)
    tkind = rng.choice(["naive", "tz", "utc", "ns", "us_int", "object"])
    if tkind == "tz":
        tv = base.tz_localize("America/New_York")[t_idx]
    elif tkind == "utc":
        tv = base.tz_localize("UTC")[t_idx]
    elif tkind == "ns":  # sub-microsecond offsets: distinct labels, but some are one microsecond on the grid
        offs = rng.integers(0, 2, T) * 1_000 + rng.integers(0, 1_000, T)
        tv = (base + pd.to_timedelta(offs, unit="ns"))[t_idx]
    elif tkind == "us_int":
        tv = pd.Index(base.as_unit("us").asi8[t_idx])
    elif tkind == "object":
        tv = pd.Index([dt.datetime(2024, 1, 1) + dt.timedelta(hours=int(k)) for k in t_idx], dtype=object)
    else:
        tv = base[t_idx]
    tv = pd.Index(tv)
    if rng.random() < 0.08 and R:
        k = int(rng.integers(R))
        if tkind == "us_int":
            tv = pd.Index(tv.to_numpy(dtype=float))
            vals = tv.to_numpy().copy()
            vals[k] = np.nan if rng.random() < 0.5 else vals[k] + 0.5
            tv = pd.Index(vals)
        elif tkind == "object":
            vals = list(tv)
            vals[k] = None
            tv = pd.Index(vals, dtype=object)
        else:
            vals = tv.to_series().reset_index(drop=True)
            vals.iloc[k] = pd.NaT
            tv = pd.Index(vals)
    # instruments
    ikind = rng.choice(["str", "int", "category", "string", "mixed", "object_str"])
    names = {"str": [f"S{j}" for j in rng.permutation(n)], "int": [int(j) * 7 for j in rng.permutation(n)],
             "mixed": [f"S{j}" if j % 2 else int(j) for j in range(n)]}.get(ikind, [f"I{j:02d}" for j in range(n)])
    iv = [names[j] for j in i_idx]
    if ikind == "category":
        iv = pd.Categorical(iv, categories=[f"I{j:02d}" for j in rng.permutation(n + 2)])  # two unused
    elif ikind == "string":
        iv = pd.array(iv, dtype="string")
    elif ikind == "object_str":
        iv = pd.Index(iv, dtype=object)
    if rng.random() < 0.05 and R:
        iv = pd.Index(list(iv), dtype=object)
        iv = pd.Index([None if k == int(rng.integers(R)) else v for k, v in enumerate(iv)], dtype=object)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, R)))
    close[rng.random(R) < 0.05] = np.nan
    df = pd.DataFrame({"open": close * (1 + rng.normal(0, 0.003, R)), "high": close * 1.01,
                       "low": close * 0.99, "close": close},
                      index=pd.MultiIndex.from_arrays([tv, iv], names=["time", "sym"]))
    try:
        df["ts"] = df.index.get_level_values(0)
        if rng.random() < 0.1 and R > 1:  # a time column out of order within an instrument
            df["ts"] = df["ts"].to_numpy()[rng.permutation(R)]
    except (TypeError, ValueError):
        pass
    if rng.random() < 0.3 and R > 2:  # unused index levels
        df = df.iloc[np.sort(rng.choice(R, int(rng.integers(1, R)), replace=False))]
    return df


def outcome(fn):
    """("error", type, message) or ("ok", value, warning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = fn()
        except Exception as e:  # noqa: BLE001 (the exception itself is compared)
            return ("error", type(e), str(e))
    return ("ok", value, [str(w.message) for w in caught])


def show(v) -> str:
    """A value as a mismatch reports it: a float with its bits in hex, so a one-ulp or NaN-payload difference shows."""
    if isinstance(v, (float, np.floating)):
        return f"{float(v)!r} (0x{int(np.float64(v).view(np.uint64)):016x})"
    return repr(v)


def same_value(p, q) -> bool:
    try:
        return bool(p == q) or (p != p and q != q)  # NaN / NaT on both sides
    except (TypeError, ValueError):
        return False


def index_diff(a, b) -> str:
    if len(a) != len(b):
        return f"{len(a)} vs {len(b)} rows"
    for i in range(len(a)):
        if not a[i:i + 1].equals(b[i:i + 1]):
            return f"row {i}: {a[i]!r} vs {b[i]!r}"
    return f"{a.dtype} / {a.names} vs {b.dtype} / {b.names}"


def frame_diff(a, b, part="result") -> str | None:
    """Where ``same_frame`` fails (None if it doesn't): the first differing column and row, and both values."""
    if isinstance(a, pd.Series):
        a, b = a.to_frame(), b.to_frame()
    if list(a.columns) != list(b.columns):
        return f"{part}: columns differ: {list(a.columns)} vs {list(b.columns)}"
    if not a.index.equals(b.index):
        return f"{part}: index differs at {index_diff(a.index, b.index)}"
    for c in a.columns:
        if a[c].dtype != b[c].dtype:
            return f"{part}: column `{c}` is {a[c].dtype} vs {b[c].dtype}"
        if a[c].dtype == np.float64:
            rows = np.flatnonzero(a[c].to_numpy().view(np.uint64) != b[c].to_numpy().view(np.uint64))
            if len(rows):
                i = int(rows[0])
                return (f"{part}: column `{c}`, row {i} {a.index[i]!r} ({len(rows)} row(s) differ): "
                        f"{show(a[c].iat[i])} vs {show(b[c].iat[i])}")
    return None


def same_frame(a, b) -> bool:
    """The same columns, index, dtypes and float bits."""
    return frame_diff(a, b) is None


def value_diff(part, a, b) -> str | None:
    """The first differing column and row of two frames of the same shape (None if none differs by value)."""
    if isinstance(a, pd.Series):
        a, b = a.to_frame(), b.to_frame()
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return None
    for j, c in enumerate(a.columns):
        u, v = a.iloc[:, j].to_numpy(), b.iloc[:, j].to_numpy()
        for i in range(len(u)):
            if not same_value(u[i], v[i]):
                return f"{part}: column `{c}`, row {i} {a.index[i]!r}: {show(u[i])} vs {show(v[i])}"
    return None


def panel_result_diff(a: PanelResult, b: PanelResult) -> str | None:
    """Where ``same_panel_result`` fails (None if it doesn't): bars, instruments, trades, equity or open trades."""
    d = frame_diff(a.bars, b.bars, "bars")
    if d:
        return d
    if a.instruments != b.instruments:
        return f"instruments: {a.instruments} vs {b.instruments}"
    for part, x, y, check in (("trades", a.trades, b.trades, pd.testing.assert_frame_equal),
                              ("equity", a.equity, b.equity, pd.testing.assert_series_equal)):
        try:
            check(x, y, check_exact=True)
        except AssertionError as e:
            return value_diff(part, x, y) or f"{part}: {' '.join(str(e).split())[:400]}"
    if a.open_trades != b.open_trades:
        x, y = a.open_trades, b.open_trades
        if x.keys() != y.keys():
            return f"open trades: instruments {sorted(map(repr, x.keys() ^ y.keys()))} on one side only"
        for k in x:
            if x[k] != y[k]:
                fields = [f for f in {**x[k], **y[k]} if not same_value(x[k].get(f), y[k].get(f))]
                if not fields:
                    return f"open trades: {k!r}: {x[k]} vs {y[k]}"
                f = fields[0]
                return f"open trades: {k!r}, `{f}`: {show(x[k].get(f))} vs {show(y[k].get(f))}"
        return f"open trades: {x} vs {y}"  # unequal, though no single instrument explains it: still a mismatch
    return None


def same_panel_result(a: PanelResult, b: PanelResult) -> bool:
    return panel_result_diff(a, b) is None


def grid_mismatch(df) -> str | None:
    """The fast grid against the reference grid on one frame (None if both are equal or both fail alike)."""
    fast = outcome(lambda: panel.grid(panel.from_long(df, {})))
    ref = outcome(lambda: panel._grid_reference(reference_from_long(df, {})))
    if fast[0] != ref[0] or fast[0] == "error":
        return None if fast == ref else f"fast {fast[:3]} vs reference {ref[:3]}"
    g, h = fast[1], ref[1]
    for what in ("presence", "rows", "t", "lane", "times"):
        if not np.array_equal(getattr(g, what), getattr(h, what)):
            return f"grids differ in `{what}`"
    if g.lanes != h.lanes or [type(x) for x in g.lanes] != [type(x) for x in h.lanes]:
        return f"lanes differ: {g.lanes} vs {h.lanes}"
    return None


def run_mismatch(df, fn, diff) -> str | None:
    """The fast path against the reference path on one frame; ``diff(fast, ref)`` says where results differ."""
    fast = outcome(lambda: fn(df))
    with reference():
        ref = outcome(lambda: fn(df))
    if fast[0] != ref[0]:
        return f"fast {fast[:3]} vs reference {ref[:3]}"
    if fast[0] == "error":
        return None if fast == ref else f"errors differ: {fast[2]!r} vs {ref[2]!r}"
    if fast[2] != ref[2]:
        return f"warnings differ: {fast[2]} vs {ref[2]}"
    d = diff(fast[1], ref[1])
    return None if d is None else f"results differ: {d}"


def checks(df, engines) -> list:
    """``(name, check)`` for one frame; a check returns None, or how the fast and reference paths differ."""
    out = [("grid", lambda: grid_mismatch(df))]
    for e in engines:
        if e not in ENGINES:
            continue
        out += [
            (f"xs/{e}", lambda e=e: run_mismatch(df, lambda d: xs.backtest(d, engine=e), frame_diff)),
            (f"ts/{e}", lambda e=e: run_mismatch(df, lambda d: with_time_column.backtest(d, engine=e), frame_diff)),
            (f"strategy/{e}", lambda e=e: run_mismatch(df, lambda d: xs_strategy.backtest(d, engine=e),
                                                       panel_result_diff)),
        ]
    return out


RECHECKS = 3  # runs of a failing check again in this process
RECHECKED = 3  # mismatches rechecked: a regression on every frame must not start a process per frame


def recheck_note(seed: int, what: str, check, first: str) -> str:
    """Whether a mismatch repeats: ``check`` again ``RECHECKS`` times here, and once in a fresh process.
    A rerun that differs somewhere else than ``first`` is quoted too."""
    again = [check() for _ in range(RECHECKS)]
    note = f"; again in this process: {sum(m is not None for m in again)}/{RECHECKS} differ"
    other = next((m for m in again if m is not None and m != first), None)
    if other is not None:
        note += f" (one of them elsewhere: {other})"
    return note + f"; in a fresh process: {fresh_process_check(seed, what)}"


def mismatches(seeds, engines=("rust",), recheck=False) -> list:
    """``(seed, check, how)`` for every check that fails. With ``recheck``, ``how`` also says whether the
    first ``RECHECKED`` mismatches repeat (``recheck_note``; LUC-73: a mismatch seen once, on one CI
    runner, and nowhere else), and the last of those how many more weren't rechecked."""
    out, skipped = [], 0
    for seed in seeds:
        for what, check in checks(random_long(seed), engines):
            m = check()
            if m:
                if recheck and len(out) < RECHECKED:
                    m += recheck_note(seed, what, check, m)
                elif recheck:
                    skipped += 1
                out.append((seed, what, m))
    if skipped:
        seed, what, m = out[RECHECKED - 1]
        out[RECHECKED - 1] = (seed, what, f"{m}; {skipped} more mismatches not rechecked")
    return out


def check_one(seed: int, what: str) -> str | None:
    """Check ``what`` (e.g. ``"strategy/rust"``) on frame ``seed``, as ``mismatches`` does."""
    for name, check in checks(random_long(seed), ENGINES):
        if name == what:
            return check()
    raise KeyError(f"no check {what!r} (engines: {ENGINES})")


def fresh_process_check(seed: int, what: str) -> str:
    """``check_one`` in a new Python process: "agrees", "differs too: ...", or why it couldn't run."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = ("import sys, warnings\nwarnings.simplefilter('ignore')\nsys.path.insert(0, sys.argv[1])\n"
            "import test_panel_loading as m\nr = m.check_one(int(sys.argv[2]), sys.argv[3])\n"
            "print('agrees' if r is None else 'differs too: ' + r)\n")
    try:
        run = subprocess.run([sys.executable, "-c", code, here, str(seed), what], cwd=here, capture_output=True,
                             text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "timed out"
    lines = run.stdout.strip().splitlines()
    if run.returncode or not lines:
        return f"could not run (exit {run.returncode}): {run.stderr.strip()[-400:]}"
    return lines[-1]


class FastEqualsReference(unittest.TestCase):
    def test_random_long_frames(self):
        self.assertEqual(mismatches(range(N_FRAMES), recheck=True), [])

    def test_python_engine(self):
        self.assertEqual(mismatches(range(40), engines=("python",), recheck=True), [])

    def test_frames_cover_the_cases(self):
        """The generator reaches every kind of frame the fast path must hand to the reference path."""
        errors, fast, ok = set(), 0, 0
        for seed in range(N_FRAMES):
            df = random_long(seed)
            res = outcome(lambda: panel.grid(panel.from_long(df, {})))
            if res[0] == "error":
                errors.add(res[2])
            else:
                ok += 1
                fast += res[1].fast
        text = " | ".join(sorted(errors))
        for needle in ("duplicate", "go backwards", "missing value", "NaT", "whole microseconds"):
            self.assertIn(needle, text)
        self.assertGreater(fast, N_FRAMES // 3)
        self.assertGreater(ok, fast)  # and some valid frames take the reference path (e.g. mixed labels)

    def test_row_order_does_not_change_a_rows_result(self):
        """The same rows sorted by instrument, then time: each row's result is unchanged."""
        checked = 0
        for seed in range(60):
            df = random_long(seed)
            a = outcome(lambda: xs.backtest(df))
            try:
                by_inst = df.sort_index(level=[1, 0], sort_remaining=False)
            except TypeError:
                continue
            if a[0] == "error":
                continue
            b = outcome(lambda: xs.backtest(by_inst))[1]
            self.assertTrue(same_frame(b.reindex(a[1].index), a[1]), seed)
            self.assertFalse(same_frame(b, a[1]) and not by_inst.index.equals(df.index))
            checked += 1
        self.assertGreater(checked, 10)


def _unsorted_frames():
    """Valid frames whose rows are not in time order (instruments interleaved, each in time order)."""
    out = []
    for seed in range(400):
        df = random_long(seed)
        if outcome(lambda: xs.backtest(df))[0] == "ok":
            t = df.index.get_level_values(0)
            if not t.is_monotonic_increasing:
                out.append(df)
    return out


class PlantedBugs(unittest.TestCase):
    """Each planted bug is caught by the agreement check, and the check passes once it is reverted."""

    def assert_caught(self, patch, seeds=range(120)):
        self.assertEqual(mismatches(seeds), [], "fails before planting")
        with patch:
            caught = mismatches(seeds)
        self.assertNotEqual(caught, [], "the planted bug went unnoticed")
        self.assertEqual(mismatches(seeds), [], "still failing after reverting")
        return caught

    def test_duplicate_pair_not_rejected(self):
        caught = self.assert_caught(mock.patch.object(panel, "_no_duplicates", lambda present, R: True))
        self.assertTrue(any("duplicate" in m for _, _, m in caught), caught)

    def test_out_of_order_row_not_rejected(self):
        caught = self.assert_caught(mock.patch.object(panel, "_lanes_in_order", lambda g: True))
        self.assertTrue(any("go backwards" in m for _, _, m in caught), caught)

    def test_results_gathered_to_the_wrong_rows_after_unsorted_input(self):
        def time_major_results(out, cells):  # assumes the rows came sorted by time: no reordering back
            return out

        frames = _unsorted_frames()
        self.assertTrue(frames)

        def order_mismatches(_seeds=None):
            # the fast and reference grids share the long layout, so the oracle is the same rows sorted by time
            out = []
            for k, df in enumerate(frames):
                by_time = df.iloc[np.argsort(df.index.get_level_values(0), kind="stable")]
                for name, fn, compare in (("xs", xs.backtest, same_frame), ("strategy", xs_strategy.backtest,
                                                                            same_panel_result)):
                    a, b = outcome(lambda: fn(df)), outcome(lambda: fn(by_time))
                    if a[0] != "ok" or b[0] != "ok":
                        out.append((k, name, "failed"))
                    elif name == "xs" and not same_frame(a[1].reindex(b[1].index), b[1]):
                        out.append((k, name, "results differ"))
                    elif name == "strategy" and not same_frame(a[1].bars.reindex(b[1].bars.index), b[1].bars):
                        out.append((k, name, "results differ"))
            return out

        with mock.patch.object(sys.modules[__name__], "mismatches", order_mismatches):
            caught = self.assert_caught(mock.patch.object(panel, "from_engine", time_major_results))
        self.assertTrue(any(m == "results differ" for _, _, m in caught), caught)


def nudged(v: float) -> float:
    """``v`` one ulp up: the smallest difference a bit-for-bit check must catch."""
    return float(np.nextafter(v, np.inf))


class Diagnostics(unittest.TestCase):
    """A mismatch says which part of the result differs, where, with both values' bits, and whether it
    repeats (LUC-73)."""

    def test_a_one_off_difference_is_located_and_does_not_repeat(self):
        """One engine output nudged one ulp, once: as a flake would. The report names the output, the row
        and both bit patterns; the check passes when run again, here and in a fresh process."""
        e = ENGINES[-1]
        seed = next(s for s in range(50) if grid_mismatch(random_long(s)) is None
                    and outcome(lambda: xs.backtest(random_long(s), engine=e))[0] == "ok"
                    and np.isfinite(xs.backtest(random_long(s), engine=e)["z"].to_numpy()).any())
        real, calls, nudge = panel.from_engine, [], {}

        def nudge_the_first_run(out, cells):
            res = real(out, cells)
            calls.append(1)
            if len(calls) == 1:  # the fast path's xs: the reference path and every recheck get the true bits
                k = int(np.flatnonzero(np.isfinite(res[0]))[0])
                nudge.update(row=k, was=res[0, k], now=nudged(res[0, k]))
                res[0, k] = nudge["now"]
            return res

        with mock.patch.object(panel, "from_engine", nudge_the_first_run):
            found = mismatches([seed], engines=(e,), recheck=True)
        self.assertEqual([(s, w) for s, w, _ in found], [(seed, f"xs/{e}")], found)
        msg = found[0][2]
        self.assertIn(f"results differ: result: column `z`, row {nudge['row']} ", msg)
        self.assertIn(f"{show(nudge['now'])} vs {show(nudge['was'])}", msg)
        self.assertIn("0x", msg)
        self.assertIn(f"again in this process: 0/{RECHECKS} differ", msg)
        self.assertIn("in a fresh process: agrees", msg)

    def test_a_repeating_difference_repeats(self):
        """The same nudge on every run of the fast path: every recheck in this process differs too."""
        e = ENGINES[-1]
        real = panel.from_engine

        def nudge_unless_reference(out, cells):
            res = real(out, cells)
            if panel.from_long is not reference_from_long:  # the fast path only
                res[0] = [nudged(v) if np.isfinite(v) else v for v in res[0]]
            return res

        fresh = []
        with mock.patch.object(panel, "from_engine", nudge_unless_reference), \
                mock.patch.object(sys.modules[__name__], "fresh_process_check",
                                  lambda seed, what: fresh.append((seed, what)) or "(skipped)"):
            found = mismatches(range(10), engines=(e,), recheck=True)
        self.assertGreater(len(found), RECHECKED, found)
        rechecked, rest = found[:RECHECKED], found[RECHECKED:]
        self.assertTrue(all(f"again in this process: {RECHECKS}/{RECHECKS} differ" in m for _, _, m in rechecked),
                        rechecked)
        self.assertTrue(rechecked[-1][2].endswith(f"; {len(rest)} more mismatches not rechecked"), rechecked[-1])
        self.assertFalse(any("again in this process" in m for _, _, m in rest), rest)
        self.assertEqual(fresh, [(s, w) for s, w, _ in rechecked])  # one fresh process per rechecked mismatch

    def test_a_rerun_that_differs_elsewhere_is_quoted(self):
        runs = iter(["results differ: bars: column `b`", None, "results differ: bars: column `a`"])
        with mock.patch.object(sys.modules[__name__], "fresh_process_check", lambda seed, what: "agrees"):
            note = recheck_note(0, "x", lambda: next(runs), "results differ: bars: column `a`")
        self.assertEqual(note, f"; again in this process: 2/{RECHECKS} differ (one of them elsewhere: results "
                               "differ: bars: column `b`); in a fresh process: agrees")

    def test_differences_only_bits_show_are_caught(self):
        """-0.0 against 0.0, and NaNs with different payloads, compare equal with ``==``: a bit-for-bit check
        must still catch them, and say so in hex."""
        index = pd.Index(["a", "b", "c"], name="k")
        base = pd.DataFrame({"x": [1.0, 0.0, np.nan]}, index=index)
        for row, v, bits in ((1, -0.0, "0x8000000000000000"),
                             (2, np.uint64(0x7ff8000000000001).view(np.float64), "0x7ff8000000000001")):
            x = base["x"].to_numpy().copy()
            x[row] = v  # through numpy: pandas' own assignment would make the NaN canonical again
            other = pd.DataFrame({"x": x}, index=index)
            self.assertEqual(hex(int(other["x"].to_numpy().view(np.uint64)[row])), bits)
            pd.testing.assert_frame_equal(other, base, check_exact=True)  # equal by value
            self.assertFalse(same_frame(other, base))
            self.assertRegex(frame_diff(other, base), rf"^result: column `x`, row {row} .*\({bits}\) vs ")
            self.assertFalse(same_frame(other["x"], base["x"]))

    def test_open_trades_unequal_without_a_differing_field(self):
        """Open trades that differ although no field does by value (a NaN object on each side) still differ."""
        res = next(r for r in (outcome(lambda: xs_strategy.backtest(random_long(s), engine=ENGINES[-1]))
                               for s in range(300)) if r[0] == "ok" and r[1].open_trades)[1]
        name = next(iter(res.open_trades))
        a, b = copy.copy(res), copy.copy(res)
        a.open_trades = {**res.open_trades, name: {**res.open_trades[name], "extra": float("nan")}}
        b.open_trades = {**res.open_trades, name: {**res.open_trades[name], "extra": float("nan")}}
        self.assertNotEqual(a.open_trades, b.open_trades)  # two NaN objects: unequal, yet no field differs by value
        self.assertRegex(panel_result_diff(a, b), rf"^open trades: {name!r}: ")

        class Neither:  # neither equal nor unequal: no instrument explains why the dicts differ
            def __eq__(self, other):
                return False

            def __ne__(self, other):
                return False

        a.open_trades, b.open_trades = {name: Neither()}, {name: Neither()}
        self.assertNotEqual(a.open_trades, b.open_trades)
        self.assertRegex(panel_result_diff(a, b), r"^open trades: \{.* vs \{")
        self.assertFalse(same_panel_result(a, b))

    def test_each_part_of_a_panel_result_is_named(self):
        """Bars, trades, equity and open trades: each changed alone is found and named, with its bits."""
        res = next(r for r in (outcome(lambda: xs_strategy.backtest(random_long(s), engine=ENGINES[-1]))
                               for s in range(300))
                   if r[0] == "ok" and len(r[1].trades) and r[1].open_trades)[1]
        self.assertIsNone(panel_result_diff(res, res))

        def changed(**parts):
            other = copy.copy(res)
            for k, v in parts.items():
                setattr(other, k, v)
            return panel_result_diff(res, other)

        bars = res.bars.copy()
        bars.iloc[3, bars.columns.get_loc("account_equity")] = nudged(bars["account_equity"].iat[3])
        self.assertRegex(changed(bars=bars), r"^bars: column `account_equity`, row 3 .*0x[0-9a-f]{16}\) vs ")
        trades = res.trades.copy()
        trades.loc[0, "pnl"] = nudged(trades["pnl"].iat[0])
        self.assertRegex(changed(trades=trades), r"^trades: column `pnl`, row 0 .*0x[0-9a-f]{16}\) vs ")
        equity = res.equity.copy()
        k = int(np.flatnonzero(np.isfinite(equity.to_numpy()))[-1])
        equity.iloc[k] = nudged(equity.iat[k])
        self.assertRegex(changed(equity=equity), rf"^equity: column `equity`, row {k} .*0x")
        name = next(iter(res.open_trades))
        open_trades = {**res.open_trades, name: {**res.open_trades[name],
                                                 "entry_price": nudged(res.open_trades[name]["entry_price"])}}
        self.assertRegex(changed(open_trades=open_trades), rf"^open trades: {name!r}, `entry_price`: .*0x")
        self.assertRegex(changed(instruments=res.instruments[::-1] + ["X"]), r"^instruments: ")


if __name__ == "__main__":
    unittest.main()
