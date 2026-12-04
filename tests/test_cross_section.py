"""Cross-sectional operators (design 0004, phase 2: D3, D4, D5) on the Python reference engine.

* **pandas parity** for every op, with and without ``by=`` and ``among=``, on
  random panels with NaNs, ties, listings, delistings and missing bars. Ranks,
  counts and top/bottom selections match pandas bit for bit; sums, means,
  demeaned values and z-scores match to the tolerance documented per op
  (``TOLERANCE``), because pandas sums in another order. Those four are also
  checked bit for bit against a small oracle that sums in lane order with
  Neumaier compensation, the order design 0004 fixes for both engines.
* **Two schedules.** The engine's column schedule (per-lane kernels run over
  each lane's rows, cs nodes row by row) equals a row-at-a-time reference
  schedule bit for bit on random panel programs.
* **Causality along both axes**, and single-instrument behaviour.
* **Diagnostics**: W0107, W0209, W0306, W0901, W0902 and the static universe list.
* **Planted bugs**, each caught by the checks above and reverted.
"""

import math
import os
import random
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_guarantees import N_PROGRAMS, gen_bool, gen_num, same  # noqa: E402
from test_panel import random_panel  # noqa: E402
from weir import (Bool, Category, Price, Ratio, WeirError, WeirWarning, cs_bottom, cs_count, cs_demean,  # noqa: E402
                  cs_mean, cs_rank, cs_sum, cs_top, cs_zscore, engine_py, panel)
from weir.compiler import Signal  # noqa: E402

N_PANELS = max(8, N_PROGRAMS // 6)
N_RANDOM = max(10, N_PROGRAMS // 4)
HAS_RUST = weir.engine() == "rust"

TOP, BOTTOM = 3, 2
EXACT = ("rank", "pct", "count", "top", "bottom")
# |weir - pandas| <= TOLERANCE[op] * scale, where scale is the group's largest |x|
# (1 for z-scores, which have no unit). pandas sums groups with its own
# compensation in another order, so the last bits can differ.
TOLERANCE = {"sum": 1e-12, "mean": 1e-12, "demean": 1e-12, "z": 1e-12}


# A cross-section whose compensated sum depends on the order of the terms:
# in this (lane) order it is 2**106, smallest first it is 2**106 + 2**54.
# Neumaier summation is order-independent on almost all random data, so the
# panels below plant it at some timestamps to make the lane order observable.
ORDER_SENSITIVE = [2.0 ** 106, 2.0 ** 53, 2.0 ** -55, 2.0 ** -60, 0.5, 1.0]


def cs_panel(seed: int) -> pd.DataFrame:
    """A random long panel for the cs ops: `a` with NaNs and either coarse
    rounding (many ties) or a wide spread of magnitudes, a sector code `s`
    with NaNs, and a 0/1 filter `f` with NaNs. At up to two timestamps with
    six or more instruments, the first six (in lane order) hold
    ``ORDER_SENSITIVE`` in one group that passes the filter."""
    df = random_panel(seed)
    rng = np.random.default_rng(seed + 1)
    R = len(df)
    if seed % 2:
        a = np.round(rng.normal(0, 3, R)) * rng.choice([1.0, 0.25, 1e3])
    else:
        a = rng.normal(0, 1, R) * 10.0 ** rng.uniform(-3, 9, R)
    a[rng.random(R) < 0.08] = np.nan
    s = rng.integers(0, 4, R).astype(float)
    s[rng.random(R) < 0.05] = np.nan
    f = (rng.random(R) < 0.7).astype(float)
    f[rng.random(R) < 0.05] = np.nan
    out = pd.DataFrame({"a": a, "s": s, "f": f}, index=df.index)
    if R:
        r = lane_order(out)
        pos = pd.Series(np.arange(R), index=out.index)
        big = [t for t, n in r.groupby("t_").size().items() if n >= len(ORDER_SENSITIVE)][:2]
        for t in big:
            rows = pos[r.index[r["t_"] == t][:len(ORDER_SENSITIVE)]].to_numpy()
            out.iloc[rows, :] = np.column_stack([ORDER_SENSITIVE, np.zeros(6), np.ones(6)])
    return out


def all_ops(by: bool, among: bool) -> Signal:
    """One signal with every cs op as an output, sharing `by=` and `among=`."""
    def prog(a: Ratio, s: Category, f: Bool):
        kw = {}
        if by:
            kw["by"] = s
        if among:
            kw["among"] = f
        return {"rank": cs_rank(a, **kw), "pct": cs_rank(a, pct=True, **kw), "mean": cs_mean(a, **kw),
                "demean": cs_demean(a, **kw), "z": cs_zscore(a, **kw), "count": cs_count(a, **kw),
                "sum": cs_sum(a, **kw), "top": cs_top(a, TOP, **kw), "bottom": cs_bottom(a, BOTTOM, **kw)}

    return Signal(prog, name=f"all_ops_by{int(by)}_among{int(among)}")


SIGNALS = {(by, among): all_ops(by, among) for by in (False, True) for among in (False, True)}


def lane_order(df: pd.DataFrame) -> pd.DataFrame:
    """`df` with its grid row and lane, sorted by (timestamp, lane): each
    cross-section's members in lane order, as `rank(method="first")` needs."""
    g = panel.grid(panel.from_long(df, {}))
    lane = {name: j for j, name in enumerate(g.lanes)}
    r = df.copy()
    r["t_"] = df.index.get_level_values(0)
    r["lane"] = [lane[i] for i in df.index.get_level_values(1)]
    return r.sort_values(["t_", "lane"], kind="stable")


def neumaier(values) -> float:
    s = c = 0.0
    for v in values:
        t = s + v
        c += (s - t) + v if abs(s) >= abs(v) else (v - t) + s
        s = t
    return s + c


def oracle(v: pd.Series) -> pd.DataFrame:
    """Sum, mean, demeaned values and z-score of one cross-section group,
    summed in lane order (`v` is already in lane order)."""
    x = v.to_numpy()
    n = len(x)
    total = neumaier(x)
    mean = total / n
    z = np.full(n, np.nan)
    if n >= 2 and x.min() != x.max():
        sd = math.sqrt(neumaier([(xi - mean) * (xi - mean) for xi in x]) / (n - 1))
        z = (x - mean) / sd
    return pd.DataFrame({"sum": total, "mean": mean, "demean": x - mean, "z": z}, index=v.index)


def reference(df: pd.DataFrame, by: bool, among: bool):
    """pandas results and the lane-order oracle, aligned to `df`'s rows (NaN outside the cross-section)."""
    r = lane_order(df)
    mask = r["a"].notna()
    if by:
        mask &= r["s"].notna()
    if among:
        mask &= r["f"] == 1.0
    m = r[mask]
    keys = ["t_", "s"] if by else ["t_"]
    grp = m.groupby(keys, sort=False)["a"]
    count = grp.transform("count")
    mean = grp.transform("mean")
    flat = grp.transform("min") == grp.transform("max")
    z = ((m["a"] - mean) / grp.transform("std")).where((count >= 2) & ~flat)
    pd_out = pd.DataFrame({
        "rank": grp.rank(method="average"), "pct": grp.rank(method="average", pct=True),
        "count": count.astype(float), "sum": grp.transform("sum"), "mean": mean, "demean": m["a"] - mean, "z": z,
        "top": (grp.rank(method="first", ascending=False) <= TOP).astype(float),
        "bottom": (grp.rank(method="first") <= BOTTOM).astype(float)})
    scale = grp.transform(lambda v: v.abs().max())
    if len(m):
        orc = pd.concat([oracle(v) for _, v in grp])
    else:
        orc = pd.DataFrame(columns=["sum", "mean", "demean", "z"], dtype=float)
    align = (lambda x: x.reindex(df.index))
    return align(pd_out), align(orc), align(scale)


def check_parity(seeds=range(N_PANELS)) -> list:
    """Every op, with and without by= / among=, against pandas and the lane-order oracle. Returns the failures."""
    failures = []
    for seed in seeds:
        df = cs_panel(seed)
        for (by, among), sig in SIGNALS.items():
            got = quiet(sig.backtest, df)
            pd_out, orc, scale = reference(df, by, among)
            for op in sig.output_names:
                g = got[op].to_numpy()
                e = pd_out[op].to_numpy()
                if op in EXACT:
                    ok = same(g, e)
                else:
                    limit = TOLERANCE[op] * (np.maximum(1.0, np.abs(e)) if op == "z" else scale.to_numpy())
                    with np.errstate(invalid="ignore"):
                        close = np.where(np.isnan(e), True, np.abs(g - e) <= limit)
                    ok = np.array_equal(np.isnan(g), np.isnan(e)) and bool(close.all())
                    ok = ok and same(g, orc[op].to_numpy())  # bit for bit, in lane order
                if not ok:
                    failures.append((seed, by, among, op))
    return failures


# --- random panel programs ---------------------------------------------------
CS_FUNCS = ["rank", "pct", "mean", "demean", "z", "count", "sum", "top", "bottom"]


def gen_cs(rng, leaves, s, f, d):
    """A random cs op over a random per-lane program, with random by= and among=."""
    x = gen_num(rng, leaves, d)
    kw = {}
    if rng.random() < 0.4:
        kw["by"] = s
    k = rng.random()
    if k < 0.3:
        kw["among"] = f
    elif k < 0.5:
        kw["among"] = gen_bool(rng, leaves, 2)
    op = rng.choice(CS_FUNCS)
    if op == "rank":
        return cs_rank(x, **kw)
    if op == "pct":
        return cs_rank(x, pct=True, **kw)
    if op in ("top", "bottom"):
        sel = (cs_top if op == "top" else cs_bottom)(x, rng.randint(1, 4), **kw)
        return weir.where(sel, x, -x)
    return {"mean": cs_mean, "demean": cs_demean, "z": cs_zscore, "count": cs_count, "sum": cs_sum}[op](x, **kw)


def random_panel_signal(seed: int) -> Signal:
    """Per-lane ops, then a cs op, then more per-lane ops (stateful ones too)
    over its result, sometimes a second cs op on top."""
    def prog(a: Ratio, b: Ratio, c: Ratio, s: Category, f: Bool):
        rng = random.Random(seed)
        inner = gen_cs(rng, [a, b, c], s, f, rng.randint(1, 4))
        outer = gen_num(rng, [a, b, inner], rng.randint(1, 4))
        if rng.random() < 0.4:
            outer = gen_cs(rng, [outer, inner, c], s, f, 2)
        return {"x": outer, "y": inner}

    return Signal(prog, name=f"random_panel_{seed}")


def program_panel(seed: int) -> pd.DataFrame:
    df = random_panel(seed + 90_000)
    rng = np.random.default_rng(seed)
    R = len(df)
    if seed % 3 == 0:  # ties
        for col in "abc":
            df[col] = np.round(df[col].to_numpy() * 2) / 2
    s = rng.integers(0, 3, R).astype(float)
    s[rng.random(R) < 0.05] = np.nan
    f = (rng.random(R) < 0.7).astype(float)
    f[rng.random(R) < 0.05] = np.nan
    return df.assign(s=s, f=f)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def mat(out) -> np.ndarray:
    return out.to_numpy().T if isinstance(out, pd.DataFrame) else np.asarray(out, dtype=float).reshape(1, -1)


def row_schedule(sig: Signal, df: pd.DataFrame) -> np.ndarray:
    """A second schedule, written independently of the engine's: grid row by
    grid row, every node in order; per-lane kernels step only for present
    lanes, a cs node reads every present lane at that row. (Live panels, phase
    4, run this way.) Returns (k, R) in `df`'s row order."""
    long = panel.from_long(df, {})
    g = panel.grid(long)
    T, N = g.presence.shape
    grids = [panel.lay_out(g, np.asarray(long.src[name], dtype=float)) for name, _ in sig.inputs]
    nodes = sig.ir.nodes
    kernels = [[None] * len(nodes) for _ in range(N)]
    for lane in range(N):
        for i, node in enumerate(nodes):
            if node.op in ("input", "const", "slot") or node.op in engine_py.CS_OPS:
                continue
            multi = node.n_out > 1 or node.op == "scan"
            kernels[lane][i] = (engine_py.make_multi(node) if multi else engine_py._node_fn(node.op, node.params))
    vals = [[math.nan] * len(nodes) for _ in range(N)]
    out = np.full((len(sig.ir.outputs), T, N), np.nan)
    for t in range(T):
        lanes = [j for j in range(N) if g.presence[t, j]]
        for i, node in enumerate(nodes):
            if node.op in engine_py.CS_OPS:
                has_by, has_among = engine_py.cs_slots(nodes, node)
                col = lambda a: [vals[j][a] if g.presence[t, j] else math.nan for j in range(N)]  # noqa: E731
                r = engine_py.cs_row(node.op, node.params, col(node.args[0]), col(node.args[1]) if has_by else None,
                                     col(node.args[2]) if has_among else None, list(g.presence[t]))
                for j in lanes:
                    vals[j][i] = r[j]
                continue
            for j in lanes:
                v = vals[j]
                if node.op == "input":
                    v[i] = grids[int(node.params[0])][t, j]
                elif node.op == "const":
                    v[i] = node.params[0]
                elif node.op == "slot":
                    pass
                elif node.n_out > 1 or node.op == "scan":
                    res = kernels[j][i].step([v[a] for a in node.args])
                    v[i:i + len(res)] = res
                else:
                    v[i] = kernels[j][i](*[v[a] for a in node.args])
        for j in lanes:
            out[:, t, j] = [vals[j][o] for o in sig.ir.outputs]
    res = np.empty((out.shape[0], len(long.us)))
    res[:, g.rows[g.presence]] = out[:, g.presence]
    return res


def check_schedules(seeds=range(N_RANDOM)) -> list:
    failures = []
    for seed in seeds:
        sig = random_panel_signal(seed)
        df = program_panel(seed)
        if not same(mat(quiet(sig.backtest, df)), quiet(row_schedule, sig, df)):
            failures.append(seed)
    return failures


# --- tests ---------------------------------------------------------------------
class PandasParity(unittest.TestCase):
    def test_every_op_matches_pandas(self):
        """The acceptance criterion of #4, on the reference engine."""
        self.assertEqual(check_parity(), [])

    def test_panels_cover_ties_nans_and_groups(self):
        ties = nans = groups = 0
        for seed in range(N_PANELS):
            df = cs_panel(seed)
            if df.empty:
                continue
            per_t = df.groupby(level=0)["a"]
            ties += int((per_t.transform(lambda v: v.duplicated(keep=False) & v.notna())).sum())
            nans += int(df["a"].isna().sum())
            groups += int(df.groupby([df.index.get_level_values(0), "s"])["a"].count().gt(1).sum())
        self.assertGreater(ties, 50)
        self.assertGreater(nans, 20)
        self.assertGreater(groups, 50)

    def test_lane_order_matters_on_these_panels(self):
        """The bitwise lane-order check only means something if another order
        would give other bits on this data."""
        self.assertNotEqual(neumaier(ORDER_SENSITIVE), neumaier(sorted(ORDER_SENSITIVE)))
        differ = 0
        for seed in range(N_PANELS):
            df = cs_panel(seed)
            m = lane_order(df).dropna(subset=["a"])
            for _, v in m.groupby("t_")["a"]:
                x = v.to_numpy()
                differ += neumaier(x) != neumaier(np.sort(x))
        self.assertGreater(differ, 0)

    def test_hand_example(self):
        """Ties, NaN, an absent instrument and groups, worked by hand."""
        t = pd.to_datetime(["2024-01-01"] * 5 + ["2024-01-02"] * 2)
        idx = pd.MultiIndex.from_arrays([t, ["A", "B", "C", "D", "E", "A", "C"]])
        df = pd.DataFrame({"a": [1.0, 3.0, 3.0, np.nan, 5.0, 2.0, 1.0], "s": [0, 0, 1, 1, 1, 0, 0.0],
                           "f": [1.0] * 7}, index=idx)
        got = SIGNALS[(False, False)].backtest(df)
        np.testing.assert_array_equal(got["rank"], [1.0, 2.5, 2.5, np.nan, 4.0, 2.0, 1.0])
        np.testing.assert_array_equal(got["count"], [4.0, 4.0, 4.0, np.nan, 4.0, 2.0, 2.0])
        np.testing.assert_array_equal(got["top"], [0.0, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(got["bottom"], [1.0, 1.0, 0.0, np.nan, 0.0, 1.0, 1.0])
        np.testing.assert_array_equal(got["mean"], [3.0, 3.0, 3.0, np.nan, 3.0, 1.5, 1.5])
        by = SIGNALS[(True, False)].backtest(df)
        np.testing.assert_array_equal(by["rank"], [1.0, 2.0, 1.0, np.nan, 2.0, 2.0, 1.0])
        np.testing.assert_array_equal(by["z"][:2], [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])

    def test_cs_top_breaks_ties_by_lane_order(self):
        """Lanes are ordered by first timestamp, then by name: Z listed first wins the tie."""
        t = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-02"])
        df = pd.DataFrame({"a": [1.0, 7.0, 7.0, 7.0], "s": 0.0, "f": 1.0},
                          index=pd.MultiIndex.from_arrays([t, ["Z", "Z", "B", "A"]]))
        got = SIGNALS[(False, False)].backtest(df)
        np.testing.assert_array_equal(got["top"], [1.0, 1.0, 1.0, 1.0])

        @weir.signal
        def top1(a: Ratio) -> Bool:
            return cs_top(a, 1)

        np.testing.assert_array_equal(top1.backtest(df), [1.0, 1.0, 0.0, 0.0])

    def test_zero_spread_and_single_member_give_nan(self):
        @weir.signal
        def z(a: Ratio) -> Ratio:
            return cs_zscore(a)

        t = pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"])
        df = pd.DataFrame({"a": [0.1, 0.1, 0.1, 4.0]}, index=pd.MultiIndex.from_arrays([t, ["A", "B", "C", "A"]]))
        self.assertTrue(np.isnan(z.backtest(df)).all())


class Schedules(unittest.TestCase):
    def test_column_schedule_equals_row_schedule(self):
        """Per-lane kernels before and after cs ops, scans and windows: bit for bit."""
        self.assertEqual(check_schedules(), [])

    def test_generator_covers_by_among_and_stateful_after_cs(self):
        by = among = after = 0
        for seed in range(N_RANDOM):
            ir = random_panel_signal(seed).ir
            cs = [n for n in ir.nodes if n.op in engine_py.CS_OPS]
            self.assertTrue(cs)
            by += any(engine_py.cs_slots(ir.nodes, n)[0] for n in cs)
            among += any(engine_py.cs_slots(ir.nodes, n)[1] for n in cs)
            first = min(i for i, n in enumerate(ir.nodes) if n.op in engine_py.CS_OPS)
            after += any(n.op not in engine_py.UNARY and n.op not in engine_py.BINARY and n.op != "where"
                         and n.op not in ("input", "const", "slot") and n.op not in engine_py.CS_OPS
                         for n in ir.nodes[first:])
        self.assertGreater(by, N_RANDOM // 5)
        self.assertGreater(among, N_RANDOM // 5)
        self.assertGreater(after, N_RANDOM // 5)


class Causality(unittest.TestCase):
    def test_time_axis(self):
        """Changing any instrument's values after t leaves every output at or before t unchanged."""
        for seed in range(N_RANDOM):
            sig = random_panel_signal(seed)
            df = program_panel(seed)
            times = df.index.get_level_values(0)
            if df.empty:
                continue
            cut = np.unique(times)[len(np.unique(times)) // 2]
            later = np.asarray(times > cut)
            noisy = df.copy()
            rng = np.random.default_rng(seed)
            for col in "abc":
                noisy.loc[later, col] = rng.normal(0, 5, later.sum())
            noisy.loc[later, "s"] = rng.integers(0, 3, later.sum())
            noisy.loc[later, "f"] = rng.integers(0, 2, later.sum())
            before = mat(quiet(sig.backtest, df))[:, ~later]
            after = mat(quiet(sig.backtest, noisy))[:, ~later]
            with self.subTest(seed=seed):
                self.assertTrue(same(before, after), f"\n{sig.explain()}")

    def test_instrument_axis(self):
        """Adding an instrument whose rows all lie after t leaves every output at or before t unchanged."""
        for seed in range(N_RANDOM):
            sig = random_panel_signal(seed)
            df = program_panel(seed)
            if df.empty:
                continue
            times = np.unique(df.index.get_level_values(0))
            cut = times[len(times) // 2]
            late = times[times > cut]
            if not len(late):
                continue
            rng = np.random.default_rng(seed)
            extra = pd.DataFrame({"a": rng.normal(0, 1, len(late)), "b": rng.normal(0, 1, len(late)),
                                  "c": rng.normal(0, 1, len(late)), "s": 1.0, "f": 1.0},
                                 index=pd.MultiIndex.from_arrays([pd.DatetimeIndex(late), ["NEW"] * len(late)],
                                                                 names=df.index.names))
            more = pd.concat([df, extra])
            keep = np.asarray(df.index.get_level_values(0) <= cut)
            before = mat(quiet(sig.backtest, df))[:, keep]
            after = mat(quiet(sig.backtest, more))[:, :len(df)][:, keep]
            with self.subTest(seed=seed):
                self.assertTrue(same(before, after))

    def test_compile_time_lookahead_still_applies(self):
        def bad(a: Ratio):
            return cs_rank(weir.lag(a, -1))

        with self.assertRaises(WeirError) as e:
            Signal(bad)
        self.assertEqual([d.code for d in e.exception.diagnostics], ["W0101"])


class SingleInstrument(unittest.TestCase):
    def test_one_lane_backtest_live_and_panel_agree(self):
        """A cs program on one instrument is a panel with one lane always present."""
        for seed in range(N_RANDOM):
            sig = random_panel_signal(seed)
            df = program_panel(seed)
            one = df.xs(df.index.get_level_values(1)[0], level=1) if len(df) else df.droplevel(1)
            cols = {c: one[c].to_numpy() for c in "abcsf"}
            batch = mat(quiet(sig.backtest, **cols))
            live = sig.live(engine="python")
            rows = np.array([list(live.update(**{c: cols[c][t] for c in cols}).values()) for t in range(len(one))]).T
            as_panel = one.set_index(pd.MultiIndex.from_arrays([one.index, ["X"] * len(one)]))
            with self.subTest(seed=seed):
                self.assertTrue(same(batch, rows.reshape(batch.shape)))
                self.assertTrue(same(batch, mat(quiet(sig.backtest, as_panel))))

    def test_one_instrument_values(self):
        out = SIGNALS[(False, False)].backtest(a=np.array([2.0, np.nan, -1.0]), s=np.zeros(3), f=np.ones(3))
        np.testing.assert_array_equal(out["rank"], [1.0, np.nan, 1.0])
        np.testing.assert_array_equal(out["count"], [1.0, np.nan, 1.0])
        np.testing.assert_array_equal(out["demean"], [0.0, np.nan, 0.0])
        np.testing.assert_array_equal(out["z"], [np.nan] * 3)
        np.testing.assert_array_equal(out["top"], [1.0, np.nan, 1.0])


class UnitsAndTicks(unittest.TestCase):
    def test_units(self):
        @weir.signal
        def f(close: Price, s: Category, ok: Bool):
            return {"rank": cs_rank(close), "z": cs_zscore(close), "demean": cs_demean(close, by=s),
                    "mean": cs_mean(close, among=ok), "sum": cs_sum(close), "count": cs_count(close),
                    "top": cs_top(close, 2), "bottom": cs_bottom(close, 2), "flag": cs_count(ok)}

        self.assertEqual({k: v.name for k, v in f.output_type.items()},
                         {"rank": "ratio", "z": "ratio", "demean": "price", "mean": "price", "sum": "price",
                          "count": "ratio", "top": "bool", "bottom": "bool", "flag": "ratio"})

    def test_ticked_prices(self):
        """Arithmetic cs ops of a ticked price give a plain Price; order-only ones read the tick counts."""
        tick = Price(tick=0.25)

        @weir.signal
        def f(close: tick):
            return {"mean": cs_mean(close), "demean": cs_demean(close), "z": cs_zscore(close),
                    "sum": cs_sum(close), "rank": cs_rank(close), "top": cs_top(close, 1)}

        @weir.signal
        def g(close: Price):
            return {"mean": cs_mean(close), "demean": cs_demean(close), "z": cs_zscore(close),
                    "sum": cs_sum(close), "rank": cs_rank(close), "top": cs_top(close, 1)}

        self.assertEqual(f.output_type["mean"], Price)
        self.assertEqual(f.output_type["demean"], Price)
        self.assertEqual(f.output_type["sum"], Price)
        rank_node = f.ir.nodes[f.ir.outputs[4]]
        self.assertEqual(f.ir.nodes[rank_node.args[0]].op, "input")  # ranks read tick counts, no conversion
        df = cs_panel(3)[["a"]].rename(columns={"a": "close"})
        df["close"] = np.round(df["close"] * 4) / 4
        self.assertTrue(same(mat(f.backtest(df)), mat(g.backtest(df))))

    def test_category_labels(self):
        @weir.signal
        def f(a: Ratio, sector: Category) -> Ratio:
            return cs_demean(a, by=sector)

        t = pd.to_datetime(["2024-01-01"] * 3)
        df = pd.DataFrame({"a": [1.0, 2.0, 5.0], "sector": ["tech", "oil", "tech"]},
                          index=pd.MultiIndex.from_arrays([t, ["A", "B", "C"]]))
        np.testing.assert_array_equal(f.backtest(df), [-2.0, 0.0, 2.0])
        wide = f.backtest(a=df["a"].unstack(), sector=pd.Series({"A": "tech", "B": "oil", "C": "tech"}))
        np.testing.assert_array_equal(wide, [-2.0, 0.0, 2.0])
        with self.assertRaisesRegex(ValueError, "whole-number codes"):
            f.backtest(df.assign(sector=[1.5, 2.0, 1.0]))

    def test_category_equality(self):
        @weir.signal
        def f(a: Ratio, sector: Category) -> Ratio:
            return cs_rank(a, among=(sector == 1) | (sector != sector))

        t = pd.to_datetime(["2024-01-01"] * 3)
        df = pd.DataFrame({"a": [1.0, 2.0, 5.0], "sector": [1.0, 0.0, 1.0]},
                          index=pd.MultiIndex.from_arrays([t, ["A", "B", "C"]]))
        np.testing.assert_array_equal(f.backtest(df), [1.0, np.nan, 2.0])


def codes(fn) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            Signal(fn)
        except WeirError as e:
            return [d.code for d in e.diagnostics]
    return []


class Diagnostics(unittest.TestCase):
    def test_w0107_survivorship(self):
        for fn in (weir.has_next, weir.is_last_bar, weir.will_delist):
            def make(fn):
                def bad(a: Ratio):
                    return cs_rank(a, among=fn(a))
                return bad

            with self.subTest(fn=fn.__name__):
                self.assertEqual(codes(make(fn)), ["W0107"])
        self.assertIn("survivorship", weir.explain_error("W0107"))

    def test_w0102_full_sample_selection(self):
        def count(a: Ratio):
            return cs_rank(a, among=a.count() > 100)

        def complete(a: Ratio):
            return cs_rank(a, among=a.notna().all())

        self.assertEqual(codes(count), ["W0102"])
        self.assertEqual(codes(complete), ["W0102"])

    def test_w0209_category_arithmetic(self):
        cases = {
            "add": lambda a, s: a + s, "mul": lambda a, s: s * 2, "neg": lambda a, s: -s,
            "lag": lambda a, s: weir.lag(s, 1), "mean": lambda a, s: weir.rolling_mean(s, 3),
            "gt": lambda a, s: weir.where(s > 1, a, a), "where": lambda a, s: weir.where(a > 0, s, s),
            "frac": lambda a, s: weir.where(s == 1.5, a, a), "vs_ratio": lambda a, s: weir.where(s == a, a, a),
            "by_ratio": lambda a, s: cs_demean(a, by=a), "cs_of_category": lambda a, s: cs_rank(s),
        }
        for name, body in cases.items():
            def make(body):
                def bad(a: Ratio, s: Category):
                    return body(a, s)
                return bad

            with self.subTest(name):
                self.assertEqual(codes(make(body)), ["W0209"])
        self.assertIn("group codes", weir.explain_error("W0209"))

        def ok(a: Ratio, s: Category):
            return cs_demean(weir.where(s == 2, a, -a), by=s)

        self.assertEqual(codes(ok), [])

    def test_among_must_be_a_condition(self):
        def bad(a: Ratio):
            return cs_rank(a, among=a)

        self.assertEqual(codes(bad), ["W0302"])

    def test_w0306_cs_inside_scan(self):
        def bad(a: Ratio):
            return weir.scan(0.0, lambda prev: cs_rank(prev + a))

        self.assertEqual(codes(bad), ["W0306"])

        def ok(a: Ratio):  # a cs value computed outside the state is fine inside the step
            return weir.scan(0.0, lambda prev: prev + cs_rank(a))

        self.assertEqual(codes(ok), [])

    def test_constant_among(self):
        @weir.signal
        def everyone(a: Ratio) -> Ratio:
            return cs_rank(a, among=True)

        @weir.signal
        def no_one(a: Ratio) -> Ratio:
            return cs_rank(a, among=False)

        df = cs_panel(5)
        self.assertTrue(same(everyone.backtest(df).to_numpy(), SIGNALS[(False, False)].backtest(df)["rank"].to_numpy()))
        self.assertTrue(np.isnan(no_one.backtest(df)).all())

    def test_bad_parameters(self):
        def bad_n(a: Ratio):
            return cs_top(a, 0)

        def bad_pct(a: Ratio):
            return cs_rank(a, pct="yes")

        self.assertEqual(codes(bad_n), ["W0301"])
        self.assertEqual(codes(bad_pct), ["W0301"])

    def test_static_universe_is_rejected(self):
        df = cs_panel(4)
        with self.assertRaisesRegex(ValueError, "survivorship.*among="):
            SIGNALS[(False, False)].backtest(df, universe=["I01", "I02"])

    def test_w0902_cross_sections_of_one(self):
        t1 = pd.date_range("2024-01-01 09:30", periods=20, freq="1min")
        t2 = t1 + pd.Timedelta("17s")
        idx = pd.MultiIndex.from_arrays([t1.append(t2), ["A"] * 20 + ["B"] * 20])
        df = pd.DataFrame({"a": np.arange(40.0), "s": 0.0, "f": 1.0}, index=idx)
        with self.assertWarnsRegex(WeirWarning, "W0902"):
            SIGNALS[(False, False)].backtest(df)


def survivor_panel(drop_delisted: bool) -> pd.DataFrame:
    """60 instruments, weekly over 4 years; 10 of them delist part-way."""
    times = pd.date_range("2018-01-05", periods=4 * 52, freq="7D")
    rows = []
    for j in range(60):
        end = len(times) if j >= 10 else 40 + 10 * j
        if drop_delisted and end < len(times):
            continue
        rows += [(times[i], f"S{j:02d}") for i in range(end)]
    idx = pd.MultiIndex.from_tuples(rows)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(0, 1, len(idx)), "s": 0.0, "f": 1.0}, index=idx)


class SurvivorshipWarning(unittest.TestCase):
    def test_w0901_fires_on_survivor_only_data(self):
        with self.assertWarnsRegex(WeirWarning, "W0901: probably survivor-only data: none of the 50 instruments"):
            SIGNALS[(False, False)].backtest(survivor_panel(drop_delisted=True))

    def test_w0901_quiet_on_the_full_panel(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            SIGNALS[(False, False)].backtest(survivor_panel(drop_delisted=False))

    def test_w0901_quiet_on_short_or_small_panels(self):
        df = survivor_panel(drop_delisted=True)
        short = df[df.index.get_level_values(0) < pd.Timestamp("2020-06-01")]
        small = df[df.index.get_level_values(1) < "S20"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            SIGNALS[(False, False)].backtest(short)
            SIGNALS[(False, False)].backtest(small)


class Engines(unittest.TestCase):
    def test_ir(self):
        text = SIGNALS[(True, True)].ir.to_text()
        self.assertTrue(text.startswith("weir-ir 6\ninputs 3\nlanes 1\nnodes "))
        self.assertIn("\ncs_rank 3 ", text)
        self.assertTrue(random_panel_signal(0).ir.lanes)

        @weir.signal
        def plain(a: Ratio) -> Ratio:
            return weir.lag(a, 1)

        self.assertFalse(plain.ir.lanes)
        self.assertTrue(plain.ir.to_text().startswith("weir-ir 4\ninputs 1\nnodes "))

    def test_auto_routes_to_python_and_rust_is_refused(self):
        sig = SIGNALS[(False, False)]
        out = sig.backtest(a=np.array([1.0, 2.0]), s=np.zeros(2), f=np.ones(2))  # auto: the Python engine
        np.testing.assert_array_equal(out["rank"], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "`cs_rank` runs on the Python engine"):
            sig.backtest(a=np.array([1.0]), s=np.zeros(1), f=np.ones(1), engine="rust")
        with self.assertRaisesRegex(ValueError, "Python engine"):
            sig.live(engine="rust")

    @unittest.skipUnless(HAS_RUST, "Rust engine not built")
    def test_rust_refuses_cs_ops_by_name(self):
        from weir import engine_rust
        with self.assertRaisesRegex(RuntimeError, r"engine rejected IR: line \d+: `cs_rank` is a cross-sectional"):
            engine_rust.RustProgram(SIGNALS[(False, False)].ir)


# --- planted bugs ----------------------------------------------------------------
_real_lane_sum = engine_py._lane_sum
_real_group = engine_py._cs_group
_real_row = engine_py.cs_row


def _value_order_sum(x, lanes):
    """Adds the members smallest first instead of in lane order."""
    return _real_lane_sum(x, sorted(lanes, key=lambda j: x[j]))


def _ties_by_value_rank(op, params, x, lanes, out):
    """Ranks ties one after another (pandas method="first") instead of averaging them."""
    if op != "cs_rank":
        return _real_group(op, params, x, lanes, out)
    n = len(lanes)
    for m, j in enumerate(sorted(lanes, key=lambda j: x[j])):
        out[j] = (m + 1.0) / n if params[0] else m + 1.0


def _ties_reversed_top(op, params, x, lanes, out):
    """Breaks cs_top ties by the highest lane: an ascending (value, lane) sort read backwards."""
    if op != "cs_top":
        return _real_group(op, params, x, lanes, out)
    order = sorted(lanes, key=lambda j: (x[j], j))[::-1]
    for m, j in enumerate(order):
        out[j] = 1.0 if m < min(int(params[0]), len(lanes)) else 0.0


def _ddof_zero(op, params, x, lanes, out):
    """Population std (ddof=0) in cs_zscore."""
    return _real_group(op, (0.0,) if op == "cs_zscore" else params, x, lanes, out)


def _absent_counted(op, params, x, by, among, present):
    """cs_count counts every lane, present or not."""
    return _real_row(op, params, x, by, among, [True] * len(x) if op == "cs_count" else present)


class PlantedBugs(unittest.TestCase):
    def assert_caught(self, patch, ops):
        with patch:
            failures = check_parity()
        self.assertNotEqual(failures, [], "the planted bug went unnoticed")
        self.assertTrue({f[3] for f in failures} <= set(ops), failures)
        self.assertEqual(check_parity(range(3)), [])  # reverted

    def test_reduction_in_value_order(self):
        self.assert_caught(mock.patch.object(engine_py, "_lane_sum", _value_order_sum),
                           {"sum", "mean", "demean", "z"})

    def test_rank_ties_broken_by_value(self):
        self.assert_caught(mock.patch.object(engine_py, "_cs_group", _ties_by_value_rank), {"rank", "pct"})

    def test_top_ties_not_in_lane_order(self):
        self.assert_caught(mock.patch.object(engine_py, "_cs_group", _ties_reversed_top), {"top"})

    def test_absent_lanes_counted(self):
        self.assert_caught(mock.patch.object(engine_py, "cs_row", _absent_counted), {"count"})

    def test_ddof_zero(self):
        self.assert_caught(mock.patch.object(engine_py, "_cs_group", _ddof_zero), {"z"})


if __name__ == "__main__":
    unittest.main()
