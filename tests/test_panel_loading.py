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
import os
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
        tv = pd.Index((base.asi8 // 1_000)[t_idx])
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


def same_frame(a, b) -> bool:
    if isinstance(a, pd.Series):
        a, b = a.to_frame(), b.to_frame()
    if list(a.columns) != list(b.columns) or not a.index.equals(b.index):
        return False
    return all(np.array_equal(a[c].to_numpy().view(np.uint64), b[c].to_numpy().view(np.uint64)) for c in a.columns
               if a[c].dtype == np.float64) and all(a[c].dtype == b[c].dtype for c in a.columns)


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


def run_mismatch(df, fn, compare) -> str | None:
    fast = outcome(lambda: fn(df))
    with reference():
        ref = outcome(lambda: fn(df))
    if fast[0] != ref[0]:
        return f"fast {fast[:3]} vs reference {ref[:3]}"
    if fast[0] == "error":
        return None if fast == ref else f"errors differ: {fast[2]!r} vs {ref[2]!r}"
    if fast[2] != ref[2]:
        return f"warnings differ: {fast[2]} vs {ref[2]}"
    return None if compare(fast[1], ref[1]) else "results differ"


def same_panel_result(a: PanelResult, b: PanelResult) -> bool:
    if not same_frame(a.bars, b.bars) or a.instruments != b.instruments:
        return False
    try:
        pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)
        pd.testing.assert_series_equal(a.equity, b.equity, check_exact=True)
    except AssertionError:
        return False
    return {k: v for k, v in a.open_trades.items()} == {k: v for k, v in b.open_trades.items()}


def mismatches(seeds, engines=("rust",)) -> list:
    out = []
    for seed in seeds:
        df = random_long(seed)
        checks = [("grid", lambda: grid_mismatch(df))]
        for e in engines:
            if e not in ENGINES:
                continue
            checks += [
                (f"xs/{e}", lambda e=e: run_mismatch(df, lambda d: xs.backtest(d, engine=e), same_frame)),
                (f"ts/{e}", lambda e=e: run_mismatch(df, lambda d: with_time_column.backtest(d, engine=e),
                                                     same_frame)),
                (f"strategy/{e}", lambda e=e: run_mismatch(df, lambda d: xs_strategy.backtest(d, engine=e),
                                                           same_panel_result)),
            ]
        for what, check in checks:
            m = check()
            if m:
                out.append((seed, what, m))
    return out


class FastEqualsReference(unittest.TestCase):
    def test_random_long_frames(self):
        self.assertEqual(mismatches(range(N_FRAMES)), [])

    def test_python_engine(self):
        self.assertEqual(mismatches(range(40), engines=("python",)), [])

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


if __name__ == "__main__":
    unittest.main()
