"""Adjusted prices, design 0020 phase 1: the types, the diagnostics, `weir.actions` and the adjust kernel in the
Python engine, on design 0023's event input.

- Compatibility: programs that don't adjust keep their IR version, text,
  fingerprint, outputs, trades, snapshots and error messages on both engines
  (``adjusted_compat.py``, a fixture written on main before LUC-141).
- The compile errors of §7, one test per refused use, with its span, message
  and help, and no cascade: W0214, W0215 and W0216; every row of §4.4 that
  compiles does, and `weir.ta` compiles on adjusted inputs.
- An independent oracle of §4.2's kernel (the factors on every row, built from
  the table with no engine code), on random tables: splits from 1-for-200 to
  10-for-1, dividends, rolls, several actions on one row, actions on missing
  rows, before the first row and after the last, announced before, at and
  after their effective time.
- Invariance (§2): degree-0 outputs don't depend on the scale of the prices or
  on the date the factors are anchored to.
- A planted split: the naive join leaks (it fails the causality test) and
  Weir's version doesn't.
- Causality on the action axis: adding an action, moving one later, or
  announcing one later, after a row never changes that row's outputs.
- Batch == live: actions pushed live, on time and late (W0917), equal the
  backtest of the live log and event log bit for bit, on one instrument, on
  panels and for a strategy; snapshots taken with actions pending restore and
  continue bit for bit.
- `weir.actions`: `events`, W0911, `unadjust` against the bull-flag study's
  `Splits.factor`, `from_factor`.
- The review's fixes: W0217 for a position held across a split or roll and
  W0218 for a dividend that can't be applied (backtest == live), a dividend's
  share basis on a split's row, actions effective before the data and announced
  later absorbed, event-form tables validated (with W0911) as live pushes are,
  equal dividends on one date both paid, and `unadjust`'s dividend round trips.
- Planted bugs, each caught.
"""

import contextlib
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (AdjustedPrice, AdjustedVolume, Bool, Breakeven, Capacity, Orders, Price, Ratio, Time,  # noqa: E402
                  Volume, WeirError, WeirWarning, adjusted, as_traded, clip, cs_demean, cs_rank, cs_top, cs_zscore,
                  ema, engine_py, from_entry, isnan, lag, limit, load_state, log, maximum, minimum, retick, rolling_max,
                  rolling_mean, rolling_min, rolling_std, rolling_var, scan, signal, stop, stop_limit, strategy, ta,
                  trail, units, valuewhen, where)
from weir import actions as wa  # noqa: E402
from weir import events as wev  # noqa: E402
from weir import expr as wexpr  # noqa: E402
from test_guarantees import same  # noqa: E402

N_RANDOM = int(os.environ.get("WEIR_ADJUSTED_N", "40"))
ENGINES = ("python", "rust") if weir.engine() == "rust" else ("python",)
T0 = 1_791_000_000_000_000.0  # 2026-10-03 (µs)
D = 86_400_000_000.0
H = 3_600_000_000.0
NAN = float("nan")


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        yield


def ts(us) -> pd.Timestamp:
    return pd.Timestamp(int(us), unit="us", tz="UTC")


def us_of(index) -> np.ndarray:
    """The µs of a (tz-aware) DatetimeIndex, as floats."""
    return pd.DatetimeIndex(index).as_unit("us").asi8.astype(np.float64)


# --- data ---------------------------------------------------------------------------------------------------------
def rows(n, rng, gap_p=0.15) -> np.ndarray:
    """Row starts: daily at 14:30 UTC, with days missing."""
    days = np.flatnonzero(rng.random(int(n * 1.4) + 5) >= gap_p)[:n]
    return T0 + days * D + 14.5 * H


def bars(t, rng, scale=1.0) -> pd.DataFrame:
    n = len(t)
    close = scale * 20.0 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    high = close * (1 + rng.random(n) * 0.02)
    low = close * (1 - rng.random(n) * 0.02)
    volume = rng.integers(1_000, 100_000, n).astype(np.float64)
    return pd.DataFrame({"close": close, "high": high, "low": low, "volume": volume},
                        index=pd.DatetimeIndex([ts(u) for u in t], name="t"))


def uniform(rng, lo, hi) -> float:
    """``rng.uniform(lo, hi)``, bit for bit as numpy gives it on x86-64 (``lo + (hi - lo) * u``, two roundings), on
    every platform: numpy's arm64 build may fuse the multiply and add (one rounding), which changed the last bit of
    some actions on macOS and so the outputs the cross-platform fixtures record. Draws one double, as ``uniform``
    does."""
    return float(lo) + (float(hi) - float(lo)) * float(rng.random())


SPLITS = [1 / 200, 0.01, 0.05, 0.1, 0.5, 2.0, 3.0, 10.0]


def random_actions(t, rng, n=None, scale=1.0, instruments=None) -> pd.DataFrame:
    """A user-facing actions table over rows ``t``: random kinds and values, effective times on row starts, between
    rows, in gaps, before the first row and after the last, some sharing a time, and announcements before, at and
    after the effective time (W0911)."""
    n = int(rng.integers(0, 9)) if n is None else n
    lo, hi = t[0] - 3 * D, t[-1] + 3 * D
    out = []
    for _ in range(n):
        u = rng.random()
        if u < 0.3:
            eff = float(rng.choice(t))
        elif u < 0.4 and out:
            eff = out[-1][1]  # two actions taking effect together
        else:
            eff = float(np.floor(uniform(rng, lo, hi)))
        kind = rng.choice(["split", "split", "dividend", "roll"])
        value = (float(rng.choice(SPLITS)) if kind == "split" else uniform(rng, 0.01, 0.4) * scale
                 if kind == "dividend" else uniform(rng, 0.95, 1.05))
        v = rng.random()
        ann = None if v < 0.45 else eff - float(np.floor(uniform(rng, 0, 10 * D))) if v < 0.8 else \
            eff + float(np.floor(uniform(rng, H, 3 * D)))
        inst = None if instruments is None else str(rng.choice(instruments))
        out.append((inst, eff, kind, value, ann))
    df = pd.DataFrame(out, columns=["instrument", "effective", "kind", "value", "announced"])
    df["effective"] = [ts(e) for e in df["effective"]]
    df["announced"] = [None if a is None or a != a else ts(a) for a in df["announced"]]
    if instruments is None:
        df = df.drop(columns="instrument")
    return df


def table(acts) -> pd.DataFrame:
    with quiet():
        return wa.events(acts)


# --- programs -------------------------------------------------------------------------------------------------------
def menu(close, high, low, volume, a, n):
    """Degree-0 outputs built from adjusted values: every one is the same whatever the prices' scale and whatever
    date the factors are anchored to. ``windowed`` ones depend on a fixed window only (for the anchor test)."""
    div = adjusted(close, dividends=True)
    return {
        "ret": (a / lag(a, n) - 1.0, True),
        "logret": (log(a / lag(a, 1)), True),
        "z": ((a - rolling_mean(a, n)) / rolling_std(a, n), True),
        "trend": (where(a > rolling_mean(a, n), 1.0, 0.0), True),
        "ema": (ema(a, n) / a, False),
        "stop": (as_traded(rolling_min(adjusted(low), n)) / close, True),
        "var": (as_traded(rolling_var(a, n)) / (close * close), True),
        "range": ((rolling_max(adjusted(high), n) - rolling_min(adjusted(low), n)) / a, True),
        "rvol": (adjusted(volume) / rolling_mean(adjusted(volume), n), True),
        "dvol": (adjusted(close) * adjusted(volume) / lag(adjusted(close) * adjusted(volume), n), True),
        "tr": (div / lag(div, n), True),
        "trlvl": (as_traded(rolling_mean(div, n)) / close, True),
        "macd": (where(ta.macd(a, 5, 9, 3).hist > 0, 1.0, 0.0), False),
        "raw": (where(close > 18.0, 1.0, 0.0), True),
    }


# each output of `menu`: "exact" if its bits depend on a fixed window only; "running" if it reads a fixed window
# through a running sum (`rolling_mean`, `rolling_std`, `rolling_var`), whose rounding carries the rows before the
# window; "memory" if it reads the whole history (`ema`)
MENU = {"ret": "exact", "logret": "exact", "z": "running", "trend": "running", "ema": "memory", "stop": "exact",
        "var": "running", "range": "exact", "rvol": "running", "dvol": "exact", "tr": "exact", "trlvl": "running",
        "macd": "memory", "raw": "exact"}
# how close two runs must be: exactly windowed outputs within 1e-12, as §7 says; a running sum keeps the rounding
# of rows before its window, which a different anchor or scale changes (after a 1-for-200 split the anchored
# levels shrink 200-fold, so the earlier rows' rounding is large next to the later window's spread)
TOL = {"exact": 1e-12, "running": 1e-6}


def program(seed, windowed=False):
    """A random signal over `menu`: two to four outputs, windows of 2 to 5 rows."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    names = [k for k, kind in MENU.items() if kind != "memory" or not windowed]
    pick = sorted(rng.choice(names, size=int(rng.integers(2, 5)), replace=False).tolist())

    def body(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> dict:
        m = menu(close, high, low, volume, adjusted(close), n)
        return {k: m[k][0] for k in pick}

    body.__name__ = f"adj{seed}"
    return signal(body)


def run(sig, df, acts, engine=None) -> np.ndarray:
    with quiet():
        out = sig.backtest(df, actions=acts, engine=engine)
    return out.to_numpy(dtype=np.float64)


# --- the oracle: §4.2's factors from the table, with no engine code -----------------------------------------------
def oracle(t, acts) -> tuple:
    """``(Q, R, D, S)`` on every row of one lane (row starts ``t``): an action is due on the first row with ``t >=
    effective`` and ``t >= known_at`` (visible from the row's start: the `actions` input's `bar` is 0); effective at
    or before the first row's start, it is absorbed, whenever it is due; otherwise q and roll multiply in, the cash
    adds and the row's step S multiplies by q / roll, folded in order of ``effective``, then ``known_at``, then the
    table's order. The cash is per share trading on the row: each amount over the q of the splits due on the row that
    take effect after it."""
    tb = table(acts)
    eff = np.asarray(tb["effective"], dtype=np.float64)
    known = np.asarray(tb["known_at"], dtype=np.float64)
    due = np.searchsorted(t, np.maximum(eff, known), side="left")
    order = sorted(range(len(tb)), key=lambda i: (due[i], eff[i], known[i], i))
    Q, R, Dc, S = np.ones(len(t)), np.ones(len(t)), np.zeros(len(t)), np.ones(len(t))
    q = r = 1.0
    j = 0
    for row in range(len(t)):
        d, s = 0.0, 1.0
        while j < len(order) and due[order[j]] <= row:
            i = order[j]
            if eff[i] > t[0]:
                q *= float(tb["split"].iloc[i])
                after = 1.0
                for k in reversed(order):
                    if due[k] == due[i] and eff[k] > eff[i]:
                        after *= float(tb["split"].iloc[k])
                d += float(tb["cash"].iloc[i]) / after
                r *= float(tb["roll"].iloc[i])
                s = s * float(tb["split"].iloc[i]) / float(tb["roll"].iloc[i])
            j += 1
        Q[row], R[row], Dc[row], S[row] = q, r, d, s
    return Q, R, Dc, S


def kernel_mismatches(n) -> list:
    """The seeds whose kernel factors (both schedules step `AdjustState`) differ from the oracle's."""
    bad = []
    decl = Routing.sig().event_inputs[0][1]
    for seed in range(n):
        rng = np.random.default_rng(1000 + seed)
        t = rows(int(rng.integers(5, 60)), rng)
        acts = random_actions(t, rng)
        tb = wev.prepare(decl, table(acts), single=True)
        got = engine_py.EventReads(tb.e, [], t, t, tb.columns)._adjust_columns()
        if not all(same(g, w) for g, w in zip(got, oracle(t, acts))):
            bad.append(seed)
    return bad


def lowering_mismatches(n) -> list:
    """The seeds where `adjusted` and `as_traded` (prices, volumes, dividends) differ from a pandas reconstruction
    from the oracle's factors, with the same operations in the same order."""
    @signal
    def f(t: Time, close: Price, volume: Volume) -> {"a": Ratio, "v": Ratio, "d": Ratio, "lvl": Price}:
        a = adjusted(close)
        dv = adjusted(close, dividends=True)
        return {"a": a / lag(a, 1), "v": adjusted(volume) / lag(adjusted(volume), 1), "d": dv / lag(dv, 1),
                "lvl": as_traded(lag(a, 2))}

    def lag_(x, k):
        return np.concatenate(([NAN] * k, x[:-k]))
    bad = []
    for seed in range(n):
        rng = np.random.default_rng(2000 + seed)
        t = rows(int(rng.integers(5, 60)), rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, n=int(rng.integers(2, 9)))
        out = run(f, df, acts)
        Q, R, Dc, S = oracle(t, acts)
        c, v = df["close"].to_numpy(), df["volume"].to_numpy()
        a = c * Q / R
        with np.errstate(all="ignore"):
            fd = 1.0 - Dc / (lag_(c, 1) / S)  # D per share trading on the row: the previous close in its shares
        fd = np.where(np.isnan(fd), 1.0, fd)
        mc = np.cumprod(np.where((fd > 0.0) & (fd < np.inf), fd, 1.0))
        dv = c * Q / R / mc
        av = v / Q
        want = np.column_stack([a / lag_(a, 1), av / lag_(av, 1), dv / lag_(dv, 1), lag_(a, 2) / Q * R])
        if not same(out, want):
            bad.append(seed)
    return bad


# =====================================================================================================================
class Compatibility(unittest.TestCase):
    def test_programs_without_adjusted_prices_are_unchanged(self):
        """Every digest recorded on main before LUC-141 (``adjusted_compat.py``): IR versions, saved texts,
        ``to_text()``, fingerprints, both engines' outputs, trades and snapshots, compile errors and the text of
        every ``weir explain`` entry."""
        import adjusted_compat
        with open(os.path.join(HERE, "fixtures", "adjusted_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(adjusted_compat.digests(), default=lambda v: None if v != v else v))
        if weir.engine() != "rust":  # without the Rust library only the Python digests can be compared
            before = {k: {f: v for f, v in d.items() if "rust" not in f} if isinstance(d, dict) else d
                      for k, d in before.items()}
            now = {k: {f: v for f, v in d.items() if "rust" not in f} if isinstance(d, dict) else d
                   for k, d in now.items()}
        # the new codes' explanations are the only new entries (design 0037's account rules add theirs too)
        account = [f"explain_W0{c}" for c in (236, 237, 238, 239, 958, 959, 960, 961, 962, 963)]
        # design 0038's futures chains and rolls (phases 1 and 2), merged since, add their codes' explanations
        account += [f"explain_W0{c}" for c in (240, 241, 242, 964, 965, 966, 967, 968, 969)]
        account += ["explain_W0977"]  # design 0030's phase 2, merged since: a score's interval assumes independence
        account += ["explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")]  # design 0030: training sets
        account += [f"explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)]  # design 0024: cross-sectional research
        account += ["explain_W0923", "explain_W0924"]  # design 0026's fragility report (phase 1)
        account += ["explain_W0243"]  # design 0038's phase 3: a chain that disagrees with the program's table
        account += ["explain_W0980"]  # LUC-165: an old exchange_calendars closes the CME day late
        account += ["explain_W0948"]  # LUC-179: a paper run's bars that never came
        account += ["explain_W0945", "explain_W0946"]  # design 0031: real fills against the model's
        account += [f"explain_W0{c}" for c in (925, 926, 927, 928, 929)]  # design 0027's dataset ledger
        account += [f"explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")]  # design 0036's phase 3: sizing
        account += [f"explain_{c}" for c in ("W0230", "W0231")]  # design 0036's phase 4: trade state
        account += [f"explain_{c}" for c in ("W0956",)]  # design 0036's phase 5: scaling
        account += [f"explain_{c}" for c in ("W0949", "W0957")]  # design 0036, §18: a trade without its stop, a dead entry
        account += ["explain_W0947"]  # design 0034, phase 3: a run that was halted
        account += ["explain_W0985"]  # design 0034, phase 3: a position without its stop
        account += ["explain_W0986"]  # design 0034, phase 3: the broker's position isn't the record's
        account += ["explain_W0917", "explain_W0919"]  # the documentation check before 0.9.0: two live warnings had no explanation
        account += [f"explain_W0{c}" for c in (937, 938, 939, 983, 984)]  # how a table is laid out
        account += ["explain_W0935", "explain_W0936"]  # design 0028's calendar checks (phase 2)
        self.assertEqual(sorted(set(now) - set(before)),
                         sorted(["explain_W0214", "explain_W0215", "explain_W0216", "explain_W0217", "explain_W0218",
                                 "explain_W0219", "explain_W0911"] + account))  # W0219: phase 3
        self.assertEqual(sorted(set(before) - set(now)), [])
        import calendar_fields_compat
        for k, d in before.items():  # LUC-119: a strategy with calendar fields saves as IR 24
            if isinstance(d, dict):
                for f in ("saved", "version"):
                    if f in now[k] and calendar_fields_compat.newly_saved(self, k, f, d.get(f), now[k]):
                        now[k][f] = d.get(f)
        # the documentation check before 0.9.0 corrects these explanations
        reworded = {f"explain_W{c:04}" for c in (105, 212, 301, 401, 402, 934)}
        self.assertTrue(all(now[k] != before[k] for k in reworded))
        changed = [k for k in before if now[k] != before[k]
                   and k not in reworded
                   and k != "explain_W0501"  # LUC-119 and LUC-142 reword W0501's explanation
                   and k != "explain_W0913"  # W0913 names liquidations too (0022 §13)
                   and k not in ("explain_W0220", "explain_W0221",  # LUC-150: they name the real `restated=`
                                 "explain_W0903",  # W0903: a tick the live panel already had
                                 "explain_W0209")  # W0209 says when a Category column must hold codes
                   # design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
                   and k not in ("explain_W0232", "explain_W0405")
                   and k not in [f"explain_W0{c}" for c in (930, 931, 932, 933)]]  # and the data checks' say that a signal skips them
        self.assertEqual(changed, [])

    def test_a_program_without_adjusted_has_no_actions_input(self):
        @signal
        def plain(t: Time, close: Price) -> Ratio:
            return close / lag(close, 1)
        self.assertEqual(plain.event_inputs, [])
        self.assertFalse(plain.ir.adjusted)
        self.assertTrue(plain.saved_ir().startswith("weir-ir 7\n"))


# =====================================================================================================================
def compile_error(test, build, code, *, message=None, help=None, line=None):
    """``build()`` must raise exactly one diagnostic, with ``code``; returns it."""
    with test.assertRaises(WeirError) as cm:
        with quiet():
            build()
    diags = cm.exception.diagnostics
    test.assertEqual([d.code for d in diags], [code], str(cm.exception))
    d = diags[0]
    if message is not None:
        test.assertIn(message, d.message)
    if help is not None:
        test.assertTrue(any(help in h for h in d.help), d.help)
    if line is not None:
        test.assertIsNotNone(d.loc)
        test.assertEqual(d.loc.lineno, line)
    return d


def lineno_of(fn, needle) -> int:
    import inspect
    src, start = inspect.getsourcelines(fn)
    return start + next(i for i, s in enumerate(src) if needle in s)


class W0214(unittest.TestCase):
    """An adjusted quantity meets a fixed level."""

    def literal(self, make, value, ops=("gt", "ge", "lt", "le", "eq", "ne", "add", "sub", "min2", "max2")):
        """``make(a, op, value)`` must be W0214 for every op and both sides, and compile for 0, NaN and ±inf."""
        for op in ops:
            for left in (True, False):
                with self.subTest(op=op, left=left, value=value):
                    def build():
                        @signal
                        def f(t: Time, close: Price) -> Ratio:
                            a = adjusted(close)
                            x = make(a, op, value, left)
                            return where(x, 1.0, 0.0) if x.ty == Bool else x / a
                    compile_error(self, build, "W0214", message="the fixed level",
                                  help="as_traded(x)" if value != 7 else None)
                for ok in (0, 0.0, NAN, math.inf, -math.inf):
                    with self.subTest(op=op, left=left, scale_free=ok):
                        @signal
                        def g(t: Time, close: Price) -> Ratio:
                            a = adjusted(close)
                            x = make(a, op, ok, left)
                            return where(x, 1.0, 0.0) if x.ty == Bool else x / a
                        self.assertTrue(g.ir.adjusted)

    @staticmethod
    def _op(a, op, v, left):
        fn = {"gt": lambda x, y: x > y, "ge": lambda x, y: x >= y, "lt": lambda x, y: x < y,
              "le": lambda x, y: x <= y, "eq": lambda x, y: x == y, "ne": lambda x, y: x != y,
              "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "min2": minimum, "max2": maximum}[op]
        return fn(a, v) if left else fn(v, a)

    def test_a_literal_on_each_side_of_each_comparison_and_combination(self):
        self.literal(self._op, 5)
        self.literal(self._op, 7)

    def test_clip_and_where_branches(self):
        def build_clip():
            @signal
            def f(t: Time, close: Price) -> Ratio:
                a = adjusted(close)
                return clip(a, 1, 50) / a
        compile_error(self, build_clip, "W0214")

        def build_where():
            @signal
            def f(t: Time, close: Price) -> Ratio:
                a = adjusted(close)
                return where(close > 10, a, 5.0) / a
        d = compile_error(self, build_where, "W0214", message="chosen against the fixed level `5`")
        self.assertIn("traded", d.message)

        @signal
        def ok(t: Time, close: Price) -> Ratio:  # NaN is scale-free: `where`'s default branch
            a = adjusted(close)
            return where(close > 10, a) / a
        self.assertTrue(ok.ir.adjusted)

    def test_the_span_and_the_message(self):
        def build():
            @signal
            def f(t: Time, close: Price) -> Bool:
                cheap = adjusted(close) > 5
                return cheap
        d = compile_error(self, build, "W0214", line=lineno_of(build, "cheap = adjusted"),
                          message="`adjusted price` compared with the fixed level `5`: an adjusted level is not a "
                                  "price that traded", help="compare the price that traded: `close > 5`")
        self.assertEqual(d.label, "its scale depends on where the data starts")
        self.assertIsNotNone(d.loc.col)

    def test_a_vendor_series_says_lookahead(self):
        def build():
            @signal
            def f(close: AdjustedPrice) -> Bool:
                return close >= 2.0
        d = compile_error(self, build, "W0214", message="lookahead bias: `adjusted price (as supplied)` compared "
                          "with the fixed level `2.0`: its scale depends on later splits",
                          help="weir.actions.unadjust")
        self.assertIn("never traded", d.label)

    def test_a_raw_price_or_volume(self):
        for expr, why in ((lambda c, v, a, av: a - c, "the `price` traded"),
                          (lambda c, v, a, av: a > c, "the `price` traded"),
                          (lambda c, v, a, av: where(c > 1, a, c), "the `price` traded"),
                          (lambda c, v, a, av: av + v, "the `volume` traded"),
                          (lambda c, v, a, av: a / c, "adjustment factor"),
                          (lambda c, v, a, av: av / v, "adjustment factor")):
            with self.subTest(why=why):
                def build():
                    @signal
                    def f(t: Time, close: Price, volume: Volume) -> Ratio:
                        x = expr(close, volume, adjusted(close), adjusted(volume))
                        return where(x, 1.0, 0.0) if x.ty == Bool else x / x
                compile_error(self, build, "W0214", message=why)

    def test_a_ticked_raw_price(self):
        def build():
            @signal
            def f(t: Time, close: Price(tick=0.01)) -> Bool:
                return adjusted(close) > close
        compile_error(self, build, "W0214")

    def test_a_mixed_adjustment(self):
        for expr in (lambda c, a: adjusted(c, dividends=True) - a,
                     lambda c, a: adjusted(c, dividends=True) / a,
                     lambda c, a: a > adjusted(c, dividends=True)):
            def build():
                @signal
                def f(t: Time, close: Price) -> Ratio:
                    x = expr(close, adjusted(close))
                    return where(x, 1.0, 0.0) if x.ty == Bool else x / x
            compile_error(self, build, "W0214")

        def vendor():
            @signal
            def f(t: Time, close: Price, vc: AdjustedPrice) -> Bool:
                return adjusted(close) > vc
        compile_error(self, vendor, "W0214", message="lookahead bias")

    def test_cross_sectional_operators_on_a_level(self):
        for op in (cs_rank, cs_zscore, cs_demean, lambda x: cs_top(x, 2)):
            with self.subTest(op=op):
                def build():
                    @signal
                    def f(t: Time, close: Price) -> Ratio:
                        x = op(adjusted(close))
                        return where(x, 1.0, 0.0) if x.ty == Bool else x / x
                compile_error(self, build, "W0214", message="compares instruments with different adjustments",
                              help="lag(adjusted(close), 252)")

        @signal
        def ok(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return cs_rank(a / lag(a, 252))
        self.assertTrue(ok.ir.adjusted)

    def test_scan_with_a_fixed_start(self):
        def build():
            @signal
            def f(close: AdjustedPrice) -> Ratio:
                s = scan(5.0, lambda p: maximum(p, close), unit=AdjustedPrice)
                return s / close
        compile_error(self, build, "W0214")

        @signal
        def ok(close: AdjustedPrice) -> Ratio:
            s = scan(NAN, lambda p: where(p != p, close, maximum(p, close)), unit=AdjustedPrice)
            return s / close
        self.assertEqual(ok.output_type, Ratio)

    def test_one_error_does_not_cascade(self):
        def build():
            @signal
            def f(t: Time, close: Price) -> Ratio:
                bad = adjusted(close) + 1.5
                worse = ema(bad, 5) / bad - close / lag(close, 1)
                return worse * 2
        compile_error(self, build, "W0214")


class W0215(unittest.TestCase):
    """An adjusted quantity where a price that traded is needed."""

    def strat(self, orders, **kw):
        @strategy(size=units(1), **kw)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return orders(adjusted(close), adjusted(low), adjusted(high), close, adjusted(volume))
        return s

    def test_every_order_field_in_price_or_volume(self):
        cases = {
            "`stop`": lambda a, lo, hi, c, v: Orders(entry=1.0, stop=lag(lo, 5)),
            "`target`": lambda a, lo, hi, c, v: Orders(entry=1.0, target=hi),
            "`breakeven`": lambda a, lo, hi, c, v: Orders(entry=1.0, stop=from_entry(-0.02), breakeven=a),
            "`limit()`": lambda a, lo, hi, c, v: Orders(entry=1.0, entry_type=limit(a)),
            "`stop()`": lambda a, lo, hi, c, v: Orders(entry=1.0, entry_type=stop(hi)),
            "`stop_limit()`": lambda a, lo, hi, c, v: Orders(entry=1.0, entry_type=stop_limit(as_traded(hi), hi * 1.01)),
            "`trail()`": lambda a, lo, hi, c, v: Orders(entry=1.0, stop=trail(hi - lo)),
            "`trail(activate=)`": lambda a, lo, hi, c, v: Orders(entry=1.0, stop=trail(from_entry(0.02), activate=hi)),
            "`Breakeven(offset=)`": lambda a, lo, hi, c, v: Orders(
                entry=1.0, stop=from_entry(-0.02), breakeven=Breakeven(from_entry(0.01), offset=hi - lo)),
            "`open_volume`": lambda a, lo, hi, c, v: Orders(entry=1.0, open_volume=v),
            "`funding`": lambda a, lo, hi, c, v: Orders(entry=1.0, funding=a * 0.0001),
        }
        for what, orders in cases.items():
            with self.subTest(what=what):
                kw = {"capacity": Capacity(0.1)} if what == "`open_volume`" else {}
                if what == "`funding`":
                    kw = {"bar": "1D"}
                d = compile_error(self, lambda: self.strat(orders, **kw), "W0215",
                                  message=f"{what} is an `adjusted", help="as_traded(x)")
                self.assertIn("that traded", d.message)

    def test_risk_sizing_needs_a_traded_stop(self):
        def build():
            @strategy(size=weir.risk(100.0))
            def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, stop=rolling_min(adjusted(low), 3))
        compile_error(self, build, "W0215", message="`stop`")

    def test_ratios_from_adjusted_values_are_allowed(self):
        s = self.strat(lambda a, lo, hi, c, v: Orders(
            entry=where(a > ema(a, 5), 1.0, 0.0), stop=from_entry(rolling_min(lo, 5) / a - 1.0),
            target=as_traded(rolling_max(hi, 5))))
        self.assertTrue(s.ir.adjusted)
        s2 = self.strat(lambda a, lo, hi, c, v: Orders(entry=1.0, stop=trail(from_entry(rolling_std(a, 5) / a))))
        self.assertTrue(s2.ir.adjusted)

    def test_each_strategy_input(self):
        for n in ("open", "high", "low", "close"):
            with self.subTest(input=n):
                ann = {k: (AdjustedPrice if k == n else Price) for k in ("open", "high", "low", "close")}

                def rules(open, high, low, close) -> Orders:
                    return Orders(entry=1.0)
                rules.__annotations__ = {**ann, "return": Orders}
                d = compile_error(self, lambda: strategy(size=units(1))(rules), "W0215",
                                  message=f"input `{n}` is an `adjusted price (as supplied)`",
                                  help="weir.actions.unadjust")
                self.assertIsNotNone(d.loc)

        def capacity():
            @strategy(size=units(1), capacity=Capacity(0.1))
            def s(open: Price, high: Price, low: Price, close: Price, volume: AdjustedVolume) -> Orders:
                return Orders(entry=1.0)
        compile_error(self, capacity, "W0215", message="input `volume`")

    def test_retick_and_a_ticked_annotation(self):
        def build():
            @signal
            def f(t: Time, close: Price) -> Price:
                return retick(adjusted(close), 0.01, rounding="nearest")
        compile_error(self, build, "W0215", message="`retick`")

        def annotation():
            @signal
            def f(close: AdjustedPrice(tick=0.01)) -> Ratio:
                return close / lag(close, 1)
        compile_error(self, annotation, "W0215", message="can't have a tick")

    def test_a_signal_return_value(self):
        def single():
            @signal
            def f(t: Time, close: Price) -> Price:
                return ema(adjusted(close), 20)
        compile_error(self, single, "W0215", message="a signal's output is an `adjusted price`",
                      help="as_traded(x)")

        def declared():
            @signal
            def f(close: AdjustedPrice) -> AdjustedPrice:
                return close
        compile_error(self, declared, "W0215", message="a signal's output is an `adjusted price (as supplied)`")

        def mismatched():  # W0215 comes before W0403
            @signal
            def f(t: Time, close: Price) -> Ratio:
                return adjusted(close)
        compile_error(self, mismatched, "W0215")

        def several():
            @signal
            def f(t: Time, close: Price) -> {"r": Ratio, "lvl": Price}:
                a = adjusted(close)
                return {"r": a / lag(a, 1), "lvl": a}
        compile_error(self, several, "W0215", message="output `lvl`")

        def annotated():
            @signal
            def f(t: Time, close: Price) -> AdjustedPrice:
                return close
        compile_error(self, annotated, "W0215", message="declared to return")

    def test_as_traded_of_a_vendor_series(self):
        def build():
            @signal
            def f(t: Time, close: AdjustedPrice) -> Price:
                return as_traded(close)
        compile_error(self, build, "W0215", message="Weir doesn't know the factors", help="actions=")


class W0216(unittest.TestCase):
    def test_misuses(self):
        cases = {
            "already adjusted": lambda t, c, v, r: adjusted(adjusted(c)),
            "takes a raw price or volume": lambda t, c, v, r: adjusted(r),
            "a vendor": lambda t, c, v, r: adjusted(r),
            "doesn't change the share count": lambda t, c, v, r: adjusted(v, dividends=True),
            "True or False": lambda t, c, v, r: adjusted(c, dividends="yes"),
            "nothing to convert": lambda t, c, v, r: as_traded(c),
        }
        for what, make in cases.items():
            if what == "a vendor":
                continue
            with self.subTest(what=what):
                def build():
                    @signal
                    def f(t: Time, close: Price, volume: Volume, r: Ratio) -> Ratio:
                        x = make(t, close, volume, r)
                        return x / x
                compile_error(self, build, "W0216", message=what)

        def vendor():
            @signal
            def f(t: Time, close: AdjustedPrice) -> Ratio:
                a = adjusted(close)
                return a / a
        compile_error(self, vendor, "W0216", message="already adjusted")

    def test_dividends_need_the_close(self):
        def build():
            @signal
            def f(t: Time, px: Price) -> Ratio:
                a = adjusted(px, dividends=True)
                return a / lag(a, 1)
        compile_error(self, build, "W0216", message="needs the signal's raw `close: Price` input")

    def test_time_input_and_name(self):
        def none():
            @signal
            def f(close: Price) -> Ratio:
                a = adjusted(close)
                return a / lag(a, 1)
        compile_error(self, none, "W0216", message="has no `Time` input")

        def two():
            @signal
            def f(t: Time, u: Time, close: Price) -> Ratio:
                a = adjusted(close)
                return a / lag(a, 1)
        compile_error(self, two, "W0216", message="has 2 `Time` inputs")

        def named():
            @signal
            def f(t: Time, close: Price, actions: Ratio) -> Ratio:
                a = adjusted(close)
                return a / lag(a, 1) * actions
        compile_error(self, named, "W0216", message="an input named `actions`")


class Compiles(unittest.TestCase):
    """§4.4's rows that compile, and `weir.ta` on adjusted inputs."""

    def test_the_rows_of_4_4(self):
        rows_ = [
            lambda t, o, h, lo, c, v: adjusted(c) / lag(adjusted(c), 20) - 1,
            lambda t, o, h, lo, c, v: where(adjusted(c) > ema(adjusted(c), 50), 1.0, 0.0),
            lambda t, o, h, lo, c, v: ta.atr(adjusted(h), adjusted(lo), adjusted(c), 14) / adjusted(c),
            lambda t, o, h, lo, c, v: where(ta.macd(adjusted(c), 12, 26, 9).hist > 0, 1.0, 0.0),
            lambda t, o, h, lo, c, v: cs_rank(adjusted(c) / lag(adjusted(c), 252)),
            lambda t, o, h, lo, c, v: as_traded(ema(adjusted(c), 20)) / c,
            lambda t, o, h, lo, c, v: weir.timeframe("1D", bar="1h").last(adjusted(c)) / adjusted(c),
            lambda t, o, h, lo, c, v: adjusted(c) * adjusted(v) / lag(adjusted(c) * adjusted(v), 1),
        ]
        for i, make in enumerate(rows_):
            with self.subTest(row=i):
                def body(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Ratio:
                    return make(t, open, high, low, close, volume)
                with quiet():
                    s = signal(body)
                self.assertTrue(s.ir.adjusted)
                self.assertEqual([n for n, _ in s.event_inputs], ["actions"])

        @strategy(size=units(1))
        def st(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, stop=as_traded(ema(adjusted(close), 20)))
        self.assertTrue(st.ir.adjusted)

    def test_types_and_names(self):
        from weir.units import CASH_ADJ, SPLIT_ADJ, Type
        self.assertEqual((Price * SPLIT_ADJ).name, "adjusted price")
        self.assertEqual((Price * CASH_ADJ).name, "adjusted price (with dividends)")
        self.assertEqual(AdjustedPrice.name, "adjusted price (as supplied)")
        self.assertEqual(AdjustedVolume.name, "adjusted volume (as supplied)")
        a, v = Price * SPLIT_ADJ, Volume / Type.unit(adj_split=1)
        self.assertEqual(v.name, "adjusted volume")
        self.assertEqual((a * v).name, "adjusted notional")
        self.assertEqual((a / a), Ratio)
        self.assertEqual((a * a).name, "price^2[adjusted^2]")
        self.assertNotEqual(a, Price)
        self.assertEqual(a.unadjusted(), Price)

    def test_ta_on_adjusted_inputs(self):
        """Every `weir.ta` function compiles on adjusted inputs (all of a multi-input function's inputs adjusted),
        and each output is an adjusted price or a ratio: a level comes out as a level of the same adjustment. The
        exceptions are `ta.stdev` and `ta.bb`, which snap deviations within 1e-10 to 0 as Pine does: a fixed level,
        so W0214, reported once, its span the user's call, not a line inside `weir.ta`."""
        calls = {
            "sma": lambda a, h, lo: ta.sma(a, 10), "ema": lambda a, h, lo: ta.ema(a, 10),
            "rma": lambda a, h, lo: ta.rma(a, 10), "wma": lambda a, h, lo: ta.wma(a, 10),
            "tr": lambda a, h, lo: ta.tr(h, lo, a), "atr": lambda a, h, lo: ta.atr(h, lo, a, 14),
            "stdev": lambda a, h, lo: ta.stdev(a, 20), "bb": lambda a, h, lo: ta.bb(a, 20, 2.0),
            "kc": lambda a, h, lo: ta.kc(h, lo, a, 20, 2.0), "rsi": lambda a, h, lo: ta.rsi(a, 14),
            "macd": lambda a, h, lo: ta.macd(a, 12, 26, 9), "stoch": lambda a, h, lo: ta.stoch(a, h, lo, 14),
            "stoch_kd": lambda a, h, lo: ta.stoch_kd(a, h, lo, 14, 1, 3), "cci": lambda a, h, lo: ta.cci(a, 20),
            "dmi": lambda a, h, lo: ta.dmi(h, lo, a, 14, 14),
            "percentile_nearest_rank": lambda a, h, lo: ta.percentile_nearest_rank(a, 20, 50),
        }
        fns = [n for n in ta.__all__ if callable(getattr(ta, n)) and n[0].islower()]
        self.assertEqual(sorted(calls), sorted(fns))  # a new `weir.ta` function needs a case here
        for name, make in calls.items():
            with self.subTest(fn=name):
                def body(t: Time, high: Price, low: Price, close: Price) -> dict:
                    a = adjusted(close)
                    out = make(a, adjusted(high), adjusted(low))
                    parts = out._asdict() if hasattr(out, "_asdict") else {"value": out}
                    for v in parts.values():
                        self.assertTrue(v.ty in (Ratio, a.ty) or v.ty.is_error, (name, v.ty))
                    return {k: (v / a if v.ty == a.ty else v) for k, v in parts.items()}
                if name in ("stdev", "bb"):
                    d = compile_error(self, lambda: signal(body), "W0214", message="the fixed level `1e-10`")
                    self.assertEqual(os.path.abspath(d.loc.filename), os.path.abspath(__file__))
                    continue
                with quiet():
                    s = signal(body)
                self.assertTrue(s.ir.adjusted)


# =====================================================================================================================
class Routing(unittest.TestCase):
    @staticmethod
    def sig():
        @signal
        def mom(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)
        return mom

    def test_both_engines_and_ir_18_since_phase_2(self):
        """Phase 1 ran adjusting programs on the Python engine only; phase 2 (LUC-142) runs them on both, saves
        them as IR 18, and reads the kernel through the `adjust` op (tests/test_adjusted_rust.py has the rest)."""
        s = self.sig()
        rng = np.random.default_rng(1)
        t = rows(30, rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, 3)
        self.assertTrue(same(run(s, df, acts, engine="rust"), run(s, df, acts, engine="python")))
        self.assertTrue(s.saved_ir().startswith("weir-ir 18\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 18\n"))
        self.assertIn("\nadjust 0 2 0.0 0.0\n", s.saved_ir())
        self.assertEqual(s.program_text(), s.saved_ir())
        self.assertIn("ev[actions].adjust(split)", s.explain())

    def test_actions_are_required(self):
        s = self.sig()
        rng = np.random.default_rng(2)
        df = bars(rows(10, rng), rng)
        with self.assertRaises(KeyError) as cm:
            s.backtest(df)
        self.assertIn("an empty table if there are no events", str(cm.exception))
        empty = pd.DataFrame({"effective": [], "kind": [], "value": []})
        out = run(s, df, empty)
        ref = (df["close"] / df["close"].shift(1)).to_numpy()
        self.assertTrue(same(out, ref))


# =====================================================================================================================
class Kernel(unittest.TestCase):
    """§4.2's kernel against the oracle, and the lowering of `adjusted` against a pandas reconstruction."""

    def test_the_kernel_matches_the_oracle(self):
        self.assertEqual(kernel_mismatches(N_RANDOM * 3), [])

    def test_the_lowering_matches_pandas(self):
        self.assertEqual(lowering_mismatches(N_RANDOM), [])

    def test_hand_cases(self):
        """A 2-for-1 split on a row, one in a gap (applied on the next row), one announced late (applied at its
        announcement, W0911), one before the first row (absorbed) and one after the last (never applied)."""
        t = T0 + np.array([0, 1, 2, 4, 5, 6]) * D
        df = pd.DataFrame({"close": [10.0, 10.0, 5.0, 5.0, 2.5, 1.25]}, index=pd.DatetimeIndex([ts(u) for u in t]))
        acts = pd.DataFrame({
            "effective": [ts(t[0] - D), ts(t[2]), ts(t[2] + 1.5 * D), ts(t[4]), ts(t[5] + D)],
            "kind": ["split"] * 5, "value": [3.0, 2.0, 1.0, 2.0, 7.0],
            "announced": [None, None, None, ts(t[5] - H), None]})
        with self.assertWarns(WeirWarning) as cm:
            ev = wa.events(acts)
        self.assertIn("W0911", str(cm.warning))

        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)
        out = run(f, df, ev)
        # row 2: the split (5 * 2 / 10 = 1); row 4: the late split isn't known yet (2.5 / 5); row 5: it is
        self.assertTrue(same(out, [NAN, 1.0, 1.0, 1.0, 0.5, 1.0]), out)


# =====================================================================================================================
class Invariance(unittest.TestCase):
    """§2: degree-0 outputs are the same, within 1e-12, whatever the scale of the prices and whatever date the
    factors are anchored to."""

    def close(self, a, b, tol=1e-12):
        ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
        return bool(ok.all())

    def test_the_price_scale(self):
        for seed in range(N_RANDOM):
            rng = np.random.default_rng(3000 + seed)
            t = rows(int(rng.integers(20, 80)), rng)
            df = bars(t, rng)
            acts = random_actions(t, rng)
            sig = program(seed)
            k = float(rng.uniform(0.01, 100.0))
            scaled = df.copy()
            for c in ("close", "high", "low"):
                scaled[c] = df[c] * k
            acts2 = acts.copy()
            acts2.loc[acts2["kind"] == "dividend", "value"] *= k
            a, b = run(sig, df, acts), run(sig, scaled, acts2)
            names = sig.output_names
            for j, n in enumerate(names):
                if n in ("raw", "trend"):
                    continue  # a raw price against a fixed level is not scale-free, by design; a comparison may tie
                self.assertTrue(self.close(a[:, j], b[:, j], TOL.get(MENU[n], 1e-9)), (seed, n))

    def test_the_anchor(self):
        """Starting the data later anchors every factor at another row: windowed degree-0 outputs don't move."""
        for seed in range(N_RANDOM):
            rng = np.random.default_rng(4000 + seed)
            t = rows(int(rng.integers(30, 80)), rng)
            df = bars(t, rng)
            acts = random_actions(t, rng, n=int(rng.integers(3, 9)))
            sig = program(seed, windowed=True)
            j = int(rng.integers(1, len(t) // 3))
            a, b = run(sig, df, acts), run(sig, df.iloc[j:], acts)
            warm = 8  # every window is under 6 rows, and `lag` reaches back at most 5
            for col, n in enumerate(sig.output_names):
                if n != "trend":
                    self.assertTrue(self.close(a[j + warm:, col], b[warm:, col], TOL[MENU[n]]), (seed, n))

    def test_a_dropped_exponent_is_caught(self):
        """Planted bug (§7): `as_traded` multiplying by `M` once instead of squared for a variance."""
        def once(x, f, k, loc, real=wexpr._times_power):
            return real(x, f, k / abs(k) if k.denominator == 1 else k, loc)

        @signal
        def var(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return as_traded(rolling_var(a, 4)) / (close * close)
        caught = 0
        for seed in range(20):
            rng = np.random.default_rng(5000 + seed)
            t = rows(40, rng)
            df = bars(t, rng)
            acts = random_actions(t, rng, n=4)
            acts = pd.concat([acts, pd.DataFrame({"effective": [ts(t[25])], "kind": ["split"], "value": [4.0],
                                                  "announced": [None]})], ignore_index=True)
            with mock.patch.object(wexpr, "_times_power", once):
                with quiet():
                    bad = signal(var.fn)
            a, b = run(bad, df, acts), run(bad, df.iloc[10:], acts)
            caught += not self.close(a[18:], b[8:], TOL["running"])
            good_a, good_b = run(var, df, acts), run(var, df.iloc[10:], acts)
            self.assertTrue(self.close(good_a[18:], good_b[8:], TOL["running"]))
        self.assertGreater(caught, 0)


# =====================================================================================================================
def causal_cut(sig, df, acts, cut, changed) -> bool:
    """Whether every output at a row starting before ``cut`` is the same with ``changed`` as with ``acts``."""
    a, b = run(sig, df, acts), run(sig, df, changed)
    k = int(np.searchsorted(us_of(df.index), cut, side="left"))
    return same(a[:k], b[:k])


class Causality(unittest.TestCase):
    """On the action axis: an action added after a row, moved later, or announced later, never changes that
    row's outputs (design 0020, §7)."""

    def test_the_action_axis(self):
        for seed in range(N_RANDOM):
            rng = np.random.default_rng(6000 + seed)
            t = rows(int(rng.integers(20, 60)), rng)
            df = bars(t, rng)
            acts = random_actions(t, rng, n=int(rng.integers(2, 8)))
            sig = program(seed)
            r = int(rng.integers(2, len(t) - 2))
            cut = float(t[r])  # rows before r start before the cut
            # an added action known and effective at or after the cut
            add = pd.DataFrame({"effective": [ts(cut + float(rng.uniform(0, 3 * D)))], "kind": ["split"],
                                "value": [float(rng.choice(SPLITS))], "announced": [None]})
            self.assertTrue(causal_cut(sig, df, acts, cut, pd.concat([acts, add], ignore_index=True)), seed)
            # an action moved later, and one announced later, past the cut
            for i in range(len(acts)):
                moved = acts.copy()
                eff = moved["effective"].iloc[i].value / 1000.0
                if eff >= cut:
                    moved.loc[i, "effective"] = ts(eff + float(rng.uniform(H, 5 * D)))
                    self.assertTrue(causal_cut(sig, df, acts, cut, moved), (seed, i, "moved"))
                ann = acts.copy()
                ann.loc[i, "announced"] = ts(cut + float(rng.uniform(0, 5 * D)))
                with quiet():
                    old_known = float(wa.events(acts.iloc[[i]])["known_at"].iloc[0])
                if old_known >= cut or eff >= cut:
                    self.assertTrue(causal_cut(sig, df, acts, cut, ann), (seed, i, "announced"))

    def test_applying_at_the_effective_time_leaks(self):
        """Planted bug: an action applied at its effective time even when it was announced later (D6 (a)) moves
        outputs before its announcement: the announced axis catches it."""
        sig = Routing.sig()
        rng = np.random.default_rng(7)
        t = rows(40, rng)
        df = bars(t, rng)
        acts = pd.DataFrame({"effective": [ts(t[10])], "kind": ["split"], "value": [0.1],
                             "announced": [ts(t[30])]})
        cut = float(t[30])
        changed = acts.assign(announced=[ts(t[35])])
        self.assertTrue(causal_cut(sig, df, acts, cut, changed))
        # the bug: every action visible from the first row (known_at ignored)
        with mock.patch.object(wa, "events", lambda tb, tz=None, real=wa.events: _known_now(real(tb, tz=tz))):
            caught = not causal_cut(sig, df, acts, cut, pd.DataFrame({"effective": [ts(t[10])], "kind": ["split"],
                                                                       "value": [0.5], "announced": [ts(t[35])]}))
        self.assertTrue(caught)


def _known_now(ev):
    ev = ev.copy()
    ev["known_at"] = np.minimum(ev["known_at"].to_numpy(), int(T0 - 100 * D))
    return ev


# =====================================================================================================================
class PlantedSplit(unittest.TestCase):
    """A synthetic stock with a 1-for-10 reverse split planted at bar k: the naive program (a vendor's adjusted
    data typed as `Price`, `close > 5`) fails the causality test; typed honestly it doesn't compile; Weir's version
    (raw prices and actions) passes bit for bit."""

    def setUp(self):
        rng = np.random.default_rng(81)
        n, self.k = 500, 250
        self.t = T0 + np.arange(n) * D + 14.5 * H
        walk = 4.0 * np.exp(np.cumsum(rng.normal(-0.002, 0.03, n)))
        raw = walk.copy()
        raw[self.k:] *= 10.0  # the reverse split: one new share for ten old ones
        self.raw = raw
        self.split = pd.DataFrame({"effective": [ts(self.t[self.k])], "kind": ["split"], "value": [0.1]})

    def frame(self, close):
        return pd.DataFrame({"close": close}, index=pd.DatetimeIndex([ts(u) for u in self.t]))

    def test_the_naive_join_leaks(self):
        @signal
        def naive(close: Price) -> Bool:
            return close > 5.0
        vendor_after = self.raw * np.where(np.arange(len(self.t)) < self.k, 10.0, 1.0)  # adjusted after the split
        vendor_before = self.raw.copy()  # as fetched before the split: nothing to adjust yet
        a = naive.backtest(self.frame(vendor_after)).to_numpy()[:self.k]
        b = naive.backtest(self.frame(vendor_before)).to_numpy()[:self.k]
        differ = int(np.sum(a != b))
        self.assertGreater(differ, 0)  # the same day's answer depends on an event after it

        def honest():
            @signal
            def f(close: AdjustedPrice) -> Bool:
                return close > 5.0
        compile_error(self, honest, "W0214", message="lookahead bias")

    def test_weir_does_not(self):
        @signal
        def correct(t: Time, close: Price) -> {"cheap": Bool, "trend": Bool}:
            a = adjusted(close)
            return {"cheap": close > 5.0, "trend": a > rolling_mean(a, 20)}
        with_split = run(correct, self.frame(self.raw), self.split)
        # the data after k replaced by data without the split, and the action dropped
        no_split = self.raw.copy()
        no_split[self.k:] /= 10.0
        without = run(correct, self.frame(no_split), self.split.iloc[:0])
        self.assertTrue(same(with_split[:self.k], without[:self.k]))
        # and the adjusted trend is continuous across the split
        self.assertTrue(same(with_split[self.k:, 1], without[self.k:, 1]))

    def test_unadjust_recovers_the_raw_prices(self):
        vendor = self.raw * np.where(np.arange(len(self.t)) < self.k, 10.0, 1.0)
        back = wa.unadjust(self.frame(vendor), self.split, as_of=ts(self.t[-1]), prices=("close",))
        self.assertTrue(np.allclose(back["close"].to_numpy(), self.raw, rtol=1e-15, atol=0))
        before = wa.unadjust(self.frame(vendor), self.split, as_of=ts(self.t[self.k - 1]), prices=("close",))
        self.assertTrue(same(before["close"].to_numpy(), vendor))  # the split wasn't in the vendor's data yet


# =====================================================================================================================
def drive(sig, df, ev, rng, late_p=0.0, split_at=None, engine="python"):
    """Run ``sig`` live over the single-instrument frame ``df``, pushing each action of the event table ``ev`` before
    the first row that can see it, or with probability ``late_p`` one or two rows later (late, W0917); restarting
    from a snapshot before row ``split_at`` if given. Returns (outputs (T, k), [(log, event log)], pending at the
    split)."""
    t = us_of(df.index)
    known = np.asarray(ev["known_at"], dtype=np.float64)
    order = np.argsort(known, kind="stable")
    slot = np.searchsorted(t, known[order], side="left")
    late = rng.random(len(slot)) < late_p
    slot[late] += rng.integers(1, 3, int(late.sum()))
    slot = np.maximum.accumulate(np.minimum(slot, len(t))) if len(slot) else slot
    live = sig.live(clock=lambda: 1e10, engine=engine)  # phase 1's reference; LUC-142's tests drive Rust too
    logs, outs, i, pending = [], [], 0, None
    names = sig.output_names
    for r in range(len(t) + 1):
        if r == split_at:
            snap = live.state_bytes()
            pending = _pending(live)
            logs.append((live.log, live.event_log["actions"]))
            live = load_state(sig, snap, clock=lambda: 1e10, engine=engine)
        while i < len(order) and slot[i] <= r:
            j = int(order[i])
            live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                       split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                       roll=float(ev["roll"].iloc[j]))
            i += 1
        if r < len(t):
            row = df.iloc[r]
            out = live.update(t=ts(t[r]), **{c: float(row[c]) for c in df.columns})
            outs.append([float(out[n]) for n in names] if names else [float(out)])
    logs.append((live.log, live.event_log["actions"]))
    return np.array(outs), logs, pending


def _pending(live) -> int:
    """How many actions the stream holds that no row has applied yet: queued, or visible but not yet effective."""
    st = live._stream
    if hasattr(st, "sources"):
        return sum(len(src.queue) + len(src.cursors[0].adjust.pending) for src in st.sources)
    return st.adjust_state().pending_count  # the Rust engine: visible and not yet effective (the queue's isn't read)


def replay(sig, logs) -> np.ndarray:
    log = pd.concat([lg for lg, _ in logs])
    ev = pd.concat([el for _, el in logs], ignore_index=True)
    with quiet():
        return sig.backtest(log, actions=ev).to_numpy(dtype=np.float64)


class Live(unittest.TestCase):
    """Batch == live with actions arriving live, late actions replayed from the event log, and snapshots taken
    with actions pending."""

    def case(self, seed):
        rng = np.random.default_rng(8000 + seed)
        t = rows(int(rng.integers(15, 50)), rng)
        df = bars(t, rng)
        acts = random_actions(t, rng, n=int(rng.integers(1, 9)))
        return rng, df, table(acts), program(seed)

    def test_on_time_actions_equal_the_backtest(self):
        for seed in range(N_RANDOM):
            rng, df, ev, sig = self.case(seed)
            with quiet():
                got, logs, _ = drive(sig, df, ev, rng)
            self.assertTrue(same(got, run(sig, df, ev)), seed)
            self.assertTrue(same(got, replay(sig, logs)), seed)

    def test_late_actions_replay_from_the_logs(self):
        lates = 0
        for seed in range(N_RANDOM):
            rng, df, ev, sig = self.case(seed)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", WeirWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                got, logs, _ = drive(sig, df, ev, rng, late_p=0.4)
            lates += sum("W0917" in str(x.message) for x in w)
            self.assertTrue(same(got, replay(sig, logs)), seed)
        self.assertGreater(lates, 10)

    def test_snapshots_with_pending_actions(self):
        pending = 0
        for seed in range(N_RANDOM):
            rng, df, ev, sig = self.case(seed)
            k = int(rng.integers(1, len(df)))
            with quiet():
                whole, _, _ = drive(sig, df, ev, np.random.default_rng(seed))
                split, logs, held = drive(sig, df, ev, np.random.default_rng(seed), split_at=k)
            pending += bool(held)
            self.assertTrue(same(whole, split), seed)
            self.assertTrue(same(split, replay(sig, logs)), seed)
        self.assertGreater(pending, 5)

    def test_the_pending_list_left_out_of_a_snapshot_is_caught(self):
        """Planted bug: the adjust kernel's pending actions not saved."""
        def save(self, w):
            w.u8(engine_py.TAG_ADJUST)
            w.u8(engine_py.ADJUST_STATE_VERSION)
            w.f64(self.first)
            w.f64(self.q)
            w.f64(self.r)
            w.f64(self.d)
            w.f64(self.s)
            w.u64(0)
            w.f64(self.prev)
            w.f64(self.exposed)
        caught = 0
        for seed in range(N_RANDOM):
            rng, df, ev, sig = self.case(seed)
            k = int(rng.integers(1, len(df)))
            with quiet():
                whole, _, _ = drive(sig, df, ev, np.random.default_rng(seed))
                with mock.patch.object(engine_py.AdjustState, "save", save):
                    split, _, held = drive(sig, df, ev, np.random.default_rng(seed), split_at=k)
            caught += not same(whole, split)
        self.assertGreater(caught, 0)

    def test_a_strategy_live(self):
        @strategy(size=weir.percent_of_equity(50), capital=10_000.0)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > ema(a, 5), 1.0, 0.0), exit=a < ema(a, 10),
                          stop=as_traded(rolling_min(adjusted(low), 5)))
        for seed in range(10):
            rng = np.random.default_rng(9000 + seed)
            t = rows(60, rng)
            df = bars(t, rng)
            df["open"] = df["close"].shift(1).fillna(df["close"])
            ev = table(random_actions(t, rng, n=5))
            with quiet():
                res = s.backtest(df, actions=ev)
                split_q = weir.actions.split_column(df, ev)
                live = s.live(clock=lambda: 1e10)
                known = np.asarray(ev["known_at"], dtype=np.float64)
                order = np.argsort(known, kind="stable")
                tt = us_of(df.index)
                slot = np.searchsorted(tt, known[order], side="left")
                i = 0
                for r in range(len(df)):
                    while i < len(order) and slot[i] <= r:
                        j = int(order[i])
                        live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                                   split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                                   roll=float(ev["roll"].iloc[j]))
                        i += 1
                    row = df.iloc[r]
                    # design 0020, phase 3: the broker splits on the split's own bar, as the exchange does; the
                    # caller passes it (a late announcement is pushed after that bar)
                    live.update(t=df.index[r], open=row["open"], high=row["high"], low=row["low"],
                                close=row["close"], _split=float(split_q.iloc[r]))
                back = s.backtest(live.log, actions=live.event_log["actions"])
            self.assertTrue(same(res.bars[list(s.output_names)].to_numpy(),
                                 back.bars[list(s.output_names)].to_numpy()), seed)


# =====================================================================================================================
def panel(seed, n_inst=3):
    rng = np.random.default_rng(seed)
    names = [f"S{i}" for i in range(n_inst)]
    frames = []
    for name in names:
        t = rows(int(rng.integers(15, 40)), rng, gap_p=0.3)
        df = bars(t, rng)
        df.index = pd.MultiIndex.from_arrays([df.index, [name] * len(df)], names=["t", "instrument"])
        frames.append(df)
    long = pd.concat(frames).sort_index()
    t_all = np.unique(us_of(long.index.get_level_values(0)))
    acts = random_actions(t_all, rng, n=int(rng.integers(2, 10)), instruments=names)
    return long, names, acts


class Panels(unittest.TestCase):
    def test_each_instrument_has_its_own_factors(self):
        """A panel equals each instrument run alone, with its own actions; an action on a row where the instrument
        is absent applies on its next present row."""
        for seed in range(N_RANDOM // 2):
            long, names, acts = panel(10_000 + seed)
            sig = program(seed)
            with quiet():
                res = sig.backtest(long, actions=acts)
            for name in names:
                one = long.xs(name, level=1)
                mine = acts[acts["instrument"] == name].drop(columns="instrument")
                alone = run(sig, one, mine)
                got = res.xs(name, level=1).to_numpy(dtype=np.float64)
                self.assertTrue(same(got, alone), (seed, name))

    def test_live_panel_equals_the_replay(self):
        for seed in range(N_RANDOM // 2):
            long, names, acts = panel(11_000 + seed)
            sig = program(seed)
            ev = table(acts)
            rng = np.random.default_rng(seed)
            grid = np.unique(us_of(long.index.get_level_values(0)))
            known = np.asarray(ev["known_at"], dtype=np.float64)
            order = np.argsort(known, kind="stable")
            slot = np.searchsorted(grid, known[order], side="left")
            late = rng.random(len(slot)) < 0.3
            slot[late] += 1
            slot = np.maximum.accumulate(np.minimum(slot, len(grid))) if len(slot) else slot
            with quiet():
                live = sig.live(universe=names, clock=lambda: 1e10)
                i = 0
                got = {}
                for r, g in enumerate(grid):
                    while i < len(order) and slot[i] <= r:
                        j = int(order[i])
                        live.event("actions", ev["instrument"].iloc[j], known_at=int(known[j]),
                                   effective=ts(ev["effective"].iloc[j]), split=float(ev["split"].iloc[j]),
                                   cash=float(ev["cash"].iloc[j]), roll=float(ev["roll"].iloc[j]))
                        i += 1
                    cs = long.xs(ts(g), level=0)
                    out = live.update(ts(g), {n: {c: float(cs.loc[n, c]) for c in cs.columns} for n in cs.index})
                    for n, v in out.items():
                        got[(g, n)] = [float(v[k]) for k in sig.output_names]
                back = sig.backtest(live.log, actions=live.event_log["actions"])
            us = us_of(back.index.get_level_values(0))
            want = {(float(u), n): list(v) for u, n, v in zip(us, back.index.get_level_values(1),
                                                               back.to_numpy(dtype=np.float64))}
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(all(same(got[k], want[k]) for k in got), seed)


# =====================================================================================================================
class PlantedBugs(unittest.TestCase):
    """Each bug planted in the reference engine or the compiler, and caught by the tests above (the dropped
    exponent, a late announcement applied at the effective time, and the pending list left out of a snapshot are
    planted in `Invariance`, `Causality` and `Live`)."""

    def test_an_action_applied_when_it_becomes_visible(self):
        """Applied as soon as it is known, before its effective time: the oracle."""
        def take(self, fields, real=engine_py.AdjustState.take):
            real(self, fields)
            self.pending[-1][0] = -math.inf
        with mock.patch.object(engine_py.AdjustState, "take", take):
            self.assertNotEqual(kernel_mismatches(N_RANDOM), [])

    def test_the_anchor_dropped(self):
        """Actions effective before the first row applied instead of absorbed: the oracle."""
        def init(self, capacity=None, gaps=False, real=engine_py.AdjustState.__init__):
            real(self, capacity, gaps)
            self.first = -math.inf
        with mock.patch.object(engine_py.AdjustState, "__init__", init):
            self.assertNotEqual(kernel_mismatches(N_RANDOM), [])

    def test_actions_folded_in_the_order_taken(self):
        """Due actions folded in the order taken instead of by effective time: the oracle, on rows where two
        actions with different effective times fall due together."""
        def settle(self, t):
            if self.first != self.first:
                self.first = t
            due = [a for a in self.pending if a[0] <= t]
            self.pending = [a for a in self.pending if not a[0] <= t]
            self.d, self.s = 0.0, 1.0
            for a in due:
                if a[0] <= self.first:
                    continue
                self.q *= a[1]
                self.d += a[2]
                self.r *= a[3]
                self.s = self.s * a[1] / a[3]
        decl = Routing.sig().event_inputs[0][1]
        t = T0 + np.array([0, 1, 2, 5, 6]) * D

        def caught(seed) -> bool:
            rng = np.random.default_rng(seed)
            r = rng.uniform(0.9, 1.1, 3)
            # a roll on row 1, then two in the gap before row 3: announced in the opposite order to their effects
            acts = pd.DataFrame({"effective": [ts(t[1]), ts(t[2] + 2 * D), ts(t[2] + D)], "kind": "roll",
                                 "value": r, "announced": [None, ts(T0 - 9 * D), ts(T0 - 5 * D)]})
            tb = wev.prepare(decl, table(acts), single=True)
            got = engine_py.EventReads(tb.e, [], t, t, tb.columns)._adjust_columns()
            return not same(got[1], oracle(t, acts)[1])
        self.assertFalse(any(caught(seed) for seed in range(50)))
        with mock.patch.object(engine_py.AdjustState, "settle", settle):
            self.assertTrue(any(caught(seed) for seed in range(50)))

    def test_a_dividend_against_the_current_close(self):
        """`1 - D / close` instead of the previous close: the pandas reconstruction."""
        def m_cash(ctx, loc):
            if "m_cash" not in ctx["cache"]:
                close = ctx["close"]
                d = wexpr._adjust_read(ctx, wev.CASH, Price, loc)
                one = wexpr.Expr("const", (), (1.0,), Ratio, loc)
                none = wexpr.Expr("eq", (d, wexpr.Expr("const", (), (0.0,), Price, loc)), (), Bool, loc)
                step = wexpr.Expr("sub", (one, wexpr.Expr("div", (d, close), (), Ratio, loc)), (), Ratio, loc)
                ctx["cache"]["m_cash"] = wexpr.Expr("cumprod", (wexpr.Expr("where", (none, one, step), (), Ratio,
                                                                            loc),), (), Ratio, loc)
            return ctx["cache"]["m_cash"]
        with mock.patch.object(wexpr, "_m_cash", m_cash):
            self.assertNotEqual(lowering_mismatches(N_RANDOM), [])

    def test_the_fixed_level_check_removed(self):
        """W0214 for a literal gone: the compile-error tests."""
        with mock.patch.object(wexpr, "_scale_free", lambda v: True):
            result = unittest.TestResult()
            W0214("test_the_span_and_the_message").run(result)
            self.assertEqual(len(result.failures) + len(result.errors), 1)

    def test_the_broker_check_removed(self):
        """W0215 for an order field not reported: the order-field tests."""
        from weir import orders
        with mock.patch.object(orders, "report", lambda d, real=orders.report: None if d.code == "W0215" else real(d)):
            result = unittest.TestResult()
            W0215("test_every_order_field_in_price_or_volume").run(result)
            self.assertGreater(len(result.failures) + len(result.errors), 0)


# =====================================================================================================================
def session_dates(stamps, tz="America/New_York", cutoff="16:00"):
    """The local date a vendor's split stamp takes effect on: its date in ``tz``, or the next day for a stamp at or
    after ``cutoff`` (Yahoo stamps a split at the open, 13:30 or 14:30 UTC; a stamp at midnight UTC is 19:00 or
    20:00 in New York the evening before, and means the next day), as ``datetime.date`` objects for
    ``events(..., tz=tz)``."""
    h, m = (int(x) for x in cutoff.split(":"))
    shift = pd.Timedelta(hours=24 - h, minutes=-m)
    return list((pd.to_datetime(pd.Series(list(stamps)), utc=True).dt.tz_convert(tz) + shift).dt.date)


class Actions(unittest.TestCase):
    def test_events(self):
        acts = pd.DataFrame({"instrument": ["SXTC", "SOS", "SOS", "AAPL", "SOS"],
                             "effective": ["2026-10-26", "2026-11-19", "2026-11-20", "2026-11-10", "2026-11-19"],
                             "kind": ["split", "split", "split", "dividend", "split"],
                             "value": [0.01, 0.05, 0.05, 0.26, 0.05],
                             "announced": [None, None, None, "2026-10-30", None]})
        ev = wa.events(acts, tz="America/New_York")
        self.assertEqual(len(ev), 5)  # each row is one action, a repeated one too
        ny_midnight = pd.Timestamp("2026-10-26", tz="America/New_York").value / 1000
        self.assertEqual(ev["effective"].iloc[0], ny_midnight)
        self.assertEqual(ev["known_at"].iloc[0], ny_midnight)
        end_of_day = pd.Timestamp("2026-10-31", tz="America/New_York").value / 1000
        self.assertEqual(ev["known_at"].iloc[3], end_of_day)
        self.assertEqual(list(ev["split"]), [0.01, 0.05, 0.05, 1.0, 0.05])
        self.assertEqual(list(ev["cash"]), [0.0, 0.0, 0.0, 0.26, 0.0])
        with self.assertRaises(ValueError):  # dates need a time zone
            wa.events(acts)
        with self.assertRaises(ValueError):
            wa.events(acts.assign(value=[0.01, -1, 0.05, 0.26, 0.05]), tz="UTC")
        with self.assertRaises(ValueError):
            wa.events(acts.assign(kind="merger"), tz="UTC")
        with self.assertRaises(ValueError):  # a difference is a roll's (phase 5: tests/test_back_adjusted.py)
            wa.events(acts.assign(method="difference"), tz="UTC")
        self.assertEqual(list(wa.events(acts.assign(kind="roll", method="difference"), tz="UTC")["gap"]),
                         [0.01, 0.05, 0.05, 0.26, 0.05])
        self.assertIs(wa.events(ev), ev)

    def test_w0911(self):
        late = pd.DataFrame({"effective": [ts(T0)], "kind": ["split"], "value": [2.0], "announced": [ts(T0 + D)]})
        with self.assertWarns(WeirWarning) as cm:
            wa.events(late)
        self.assertIn("W0911", str(cm.warning))
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeirWarning)
            wa.events(late.assign(announced=[ts(T0 - D)]))
            wa.events(late.drop(columns="announced"))

        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)
        live = f.live(clock=lambda: 1e10)
        with self.assertWarns(WeirWarning) as cm:
            live.event("actions", known_at=int(T0 + D), effective=ts(T0), split=2.0)
        self.assertIn("W0911", str(cm.warning))
        live.update(t=ts(T0 + 2 * D), close=10.0)
        with warnings.catch_warnings(record=True) as w:  # a late push is W0917, not W0911
            warnings.simplefilter("always", WeirWarning)
            live.event("actions", known_at=int(T0 + 2 * D), effective=ts(T0 + 2 * D), split=2.0)
        self.assertEqual([str(x.message)[:5] for x in w], ["W0917"])
        with self.assertRaises(ValueError):
            live.event("actions", known_at=int(T0 + 3 * D), effective=ts(T0 + 3 * D), split=-2.0)

    def test_unadjust_matches_the_study(self):
        """`unadjust` against the bull-flag study's `Splits.factor`, on its recorded splits (SOS's double split
        included), with the study's date rule for midnight-UTC stamps (`session_dates`)."""
        import importlib.util
        path = os.path.join(HERE, "..", "case-studies", "bull-flag", "study.py")
        spec = importlib.util.spec_from_file_location("bull_flag_study_for_0020", path)  # read only, by path:
        study = importlib.util.module_from_spec(spec)  # other case studies have a `study` module too
        spec.loader.exec_module(study)
        splits = pd.DataFrame({"symbol": ["SXTC", "SOS", "SOS", "XYZ"],
                               "date": ["2026-10-26 13:30:00+00:00", "2026-11-19 00:00:00+00:00",
                                        "2026-11-20 14:30:00+00:00", "2026-11-03 21:00:00+00:00"],
                               "ratio": ["1:100", "1:20", "1:20", "3:1"]})
        sp = study.Splits(splits)
        days = session_dates(splits["date"])
        acts = pd.DataFrame({"instrument": splits["symbol"], "effective": days, "kind": "split",
                             "value": [n / d for n, d in (r.split(":") for r in splits["ratio"]) for n, d in
                                       [(float(n), float(d))]]})
        idx = pd.date_range("2026-10-20 08:00", "2026-11-25 20:00", freq="5h", tz="America/New_York")
        frames = []
        for sym in ("SXTC", "SOS", "XYZ"):
            frames.append(pd.DataFrame({"close": 100.0 + np.arange(len(idx)), "volume": 1000.0},
                                       index=pd.MultiIndex.from_arrays([idx.tz_convert("UTC"), [sym] * len(idx)])))
        adj = pd.concat(frames)
        raw = wa.unadjust(adj, acts, as_of="2026-12-06", tz="America/New_York", prices=("close",))
        for (t, sym), c, a in zip(raw.index, raw["close"], adj["close"]):
            day = t.tz_convert("America/New_York").date()
            self.assertAlmostEqual(c, a * sp.factor(sym, day), delta=1e-12 * a)

    def test_from_factor(self):
        idx = pd.date_range("2026-10-01", periods=8, freq="D", tz="UTC")
        f = pd.Series([0.1, 0.1, 0.1, 1.0, 1.0, 0.5 * 2, 2.0, 2.0], index=idx)  # adjclose / close
        acts = wa.from_factor(f)
        self.assertEqual(list(acts["effective"]), [idx[3], idx[6]])
        self.assertEqual(list(acts["value"]), [10.0, 2.0])
        self.assertEqual(wa.from_factor(f * 7.3)["value"].round(12).tolist(), [10.0, 2.0])  # only ratios count
        close = pd.Series(10.0, index=idx)
        div = wa.from_factor(pd.Series([0.9] * 4 + [1.0] * 4, index=idx), kind="dividend", close=close)
        self.assertAlmostEqual(float(div["value"].iloc[0]), 1.0)  # D = 10 x (1 - 0.9 / 1.0)
        with self.assertRaises(ValueError):
            wa.from_factor(f, kind="dividend")


# =====================================================================================================================
def caught(code, fn):
    """``(fn()'s result, the messages of the warnings with ``code`` it gave)``."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        out = fn()
    return out, [str(x.message) for x in w if str(x.message).startswith(code)]


def flat_bars(t, px) -> pd.DataFrame:
    px = np.asarray(px, dtype=np.float64)
    return pd.DataFrame({"open": px, "high": px, "low": px, "close": px}, index=pd.DatetimeIndex([ts(u) for u in t]))


def feed_live(live, df, ev):
    """Push each action of the event table ``ev`` before the first row that sees it, then feed ``df``'s rows."""
    t = us_of(df.index)
    known = np.asarray(ev["known_at"], dtype=np.float64)
    slot = np.searchsorted(t, known, side="left")
    order = np.argsort(known, kind="stable")  # pushed in order of `known_at`
    for r in range(len(t)):
        for j in order[slot[order] == r]:
            live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                       split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                       roll=float(ev["roll"].iloc[j]))
        live.update(t=df.index[r], **{c: float(df[c].iloc[r]) for c in df.columns})


class HeldAcrossASplit(unittest.TestCase):
    """W0217: a roll, or a split the broker doesn't rescale across, taking effect on an open position warns, the
    same in a backtest and live. Since design 0020's phase 3 a strategy that adjusts prices rescales across splits
    (flag bit 1), so only rolls warn for it."""

    @staticmethod
    def strat():
        @strategy(size=units(100), capital=10_000.0)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, stop=as_traded(lag(adjusted(close), 1)) * 0.9)
        return s

    def case(self, kind="split", value=2.0, px=(10, 10, 10, 10, 5, 5, 5, 5)):
        t = T0 + np.arange(len(px)) * D + 14.5 * H
        acts = pd.DataFrame({"effective": [ts(t[4])], "kind": [kind], "value": [value]})
        return flat_bars(t, px), table(acts)

    def test_the_repro_no_longer_loses_or_warns(self):
        """Phase 1's repro (a stop computed in the old shares filled at the new price, P&L -500, W0217): since
        phase 3 the broker holds 200 shares at $5 with the stop at $4.50 across the split, and nothing warns."""
        s = self.strat()
        df, ev = self.case()
        res, got = caught("W0217", lambda: s.backtest(df, actions=ev))
        self.assertEqual(got, [])
        self.assertEqual(len(res.trades), 0)
        self.assertEqual(res.bars["position"].tolist()[3:5], [100.0, 200.0])
        self.assertEqual(float(res.bars["stop"].iloc[4]), 4.5)
        _, live = caught("W0217", lambda: feed_live(s.live(clock=lambda: 1e18), df, ev))
        self.assertEqual(live, [])

    def test_the_repro_warns_for_a_roll(self):
        s = self.strat()
        df, ev = self.case("roll", 1.1, px=(10, 10, 10, 10, 11, 11, 11, 11))
        _, got = caught("W0217", lambda: s.backtest(df, actions=ev))
        self.assertEqual(len(got), 1, got)
        self.assertIn("row 4", got[0])
        _, live = caught("W0217", lambda: feed_live(s.live(clock=lambda: 1e18), df, ev))
        self.assertEqual(len(live), 1, live)
        self.assertIn(str(ts(us_of(df.index)[4]).date()), live[0])

    def test_rolls_warn_dividends_and_flat_positions_do_not(self):
        s = self.strat()
        df, ev = self.case("roll", 1.1, px=(10, 10, 10, 10, 11, 11, 11, 11))
        self.assertEqual(len(caught("W0217", lambda: s.backtest(df, actions=ev))[1]), 1)
        df, ev = self.case("dividend", 0.5, px=(10, 10, 10, 10, 9.5, 9.5, 9.5, 9.5))
        self.assertEqual(caught("W0217", lambda: s.backtest(df, actions=ev))[1], [])

        @strategy(size=units(100), capital=10_000.0)
        def later(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > lag(a, 1) * 2.0, 1.0, 0.0))  # never: flat across the split
        df, ev = self.case()
        self.assertEqual(caught("W0217", lambda: later.backtest(df, actions=ev))[1], [])
        self.assertEqual(caught("W0217", lambda: feed_live(later.live(clock=lambda: 1e18), df, ev))[1], [])

    def test_backtest_and_live_agree_on_random_strategies(self):
        """The rows W0217 names live are the ones the backtest counts, on random data and actions."""
        @strategy(size=weir.percent_of_equity(50), capital=10_000.0)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > ema(a, 3), 1.0, 0.0), exit=a < ema(a, 6))
        seen = 0
        for seed in range(10):
            rng = np.random.default_rng(12_000 + seed)
            t = rows(40, rng)
            df = bars(t, rng)
            df["open"] = df["close"].shift(1).fillna(df["close"])
            ev = table(random_actions(t, rng, n=6))
            _, back = caught("W0217", lambda: s.backtest(df, actions=ev))
            _, live = caught("W0217", lambda: feed_live(s.live(clock=lambda: 1e18), df, ev))
            n = int(back[0].split(" splits or rolls")[0].rsplit(" ", 1)[1]) if back and "splits or rolls" in back[0] \
                else len(back)
            self.assertEqual(n, len(live), seed)
            seen += n
        self.assertGreater(seen, 0)

    def test_a_panel_strategy(self):
        s = self.strat()
        df, ev = self.case()
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        acts = pd.DataFrame({"instrument": ["B"], "effective": [ts(us_of(df.index)[4])], "kind": ["split"],
                             "value": [2.0]})
        sl = strategy(size=units(100), capital=10_000.0, sleeves=2)(s.fn)
        _, got = caught("W0217", lambda: sl.backtest(long, actions=acts))
        self.assertEqual(got, [])  # phase 3: the broker rescales across the split
        _, got = caught("W0217", lambda: sl.backtest(long, actions=acts.assign(kind="roll", value=1.1)))
        self.assertEqual(len(got), 1, got)


    def test_an_order_waiting_across_the_action(self):
        """An entry decided before a roll's bar and filled on it (a market entry at its open, or a resting limit)
        is sized and priced in the old units: W0217, in a backtest and live, though nothing was held. A split there
        doesn't warn: the broker rescales a resting limit, and a market entry fills in the shares trading."""
        t = T0 + np.arange(8) * D + 14.5 * H

        @strategy(size=units(100), capital=10_000.0)
        def once(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a < lag(a, 1), 1.0, 0.0))  # decided at bar 3's close, filled at bar 4's open

        @strategy(size=units(100), capital=10_000.0)
        def resting(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a < lag(a, 1), 1.0, 0.0), entry_type=limit(close * 0.5))
        px = [10, 10, 10, 9.9, 5, 5, 5, 5]
        df = flat_bars(t, px)
        split = table(pd.DataFrame({"effective": [ts(t[4])], "kind": ["split"], "value": [2.0]}))
        ev = table(pd.DataFrame({"effective": [ts(t[4])], "kind": ["roll"], "value": [0.5]}))
        for s in (once, resting):
            self.assertEqual(caught("W0217", lambda: s.backtest(df, actions=split))[1], [])
            with self.subTest(strategy=s.name):
                res, got = caught("W0217", lambda: s.backtest(df, actions=ev))
                self.assertEqual(float(res.bars["position"].iloc[3]), 0.0)  # flat into the split's bar
                self.assertEqual(len(got), 1, got)
                self.assertIn("order waiting", got[0])
                _, live = caught("W0217", lambda: feed_live(s.live(clock=lambda: 1e18), df, ev))
                self.assertEqual(len(live), 1, live)
        none = table(pd.DataFrame({"effective": [ts(t[6])], "kind": ["split"], "value": [2.0]}))
        self.assertEqual(len(caught("W0217", lambda: once.backtest(flat_bars(t, [10] * 8), actions=none))[1]), 0)

    def test_a_portfolio_order_waiting_across_the_action(self):
        @weir.portfolio(capital=10_000.0)
        def p(t: Time, open: Price, close: Price) -> weir.Weights:
            a = adjusted(close)
            return weir.Weights(where(a < lag(a, 1), 0.5, 0.0))
        t = T0 + np.arange(8) * D + 14.5 * H
        px = np.array([10, 10, 10, 9.9, 5, 5, 5, 5.0])
        long = pd.DataFrame({"open": px, "close": px}, index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex([ts(u) for u in t]), ["A"] * 8], names=["t", "instrument"]))
        acts = pd.DataFrame({"instrument": ["A"], "effective": [ts(t[4])], "kind": ["split"], "value": [2.0]})
        self.assertTrue(p.splits)  # phase 3: a portfolio that adjusts rescales across splits; a roll still warns
        self.assertEqual(caught("W0217", lambda: p.backtest(long, actions=acts))[1], [])
        res, got = caught("W0217", lambda: p.backtest(long, actions=acts.assign(kind="roll", value=0.5)))
        self.assertEqual(len(got), 1, got)


class SnapshotsKeepTheChecks(unittest.TestCase):
    """The live checks' memory (the previous close, the exposure held into the next row) is in the snapshot, so a
    restored live object warns as the backtest does."""

    @staticmethod
    def restored(sig, df, ev, k):
        """Live over ``df`` with a restart from a snapshot before row ``k``; the W0217 and W0218 messages."""
        t = us_of(df.index)
        known = np.asarray(ev["known_at"], dtype=np.float64)
        order = np.argsort(known, kind="stable")
        slot = np.searchsorted(t, known, side="left")
        live = sig.live(clock=lambda: 1e18)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            for r in range(len(t)):
                if r == k:
                    live = load_state(sig, live.state_bytes(), clock=lambda: 1e18)
                for j in order[slot[order] == r]:
                    live.event("actions", known_at=int(known[j]), effective=ts(ev["effective"].iloc[j]),
                               split=float(ev["split"].iloc[j]), cash=float(ev["cash"].iloc[j]),
                               roll=float(ev["roll"].iloc[j]))
                live.update(t=df.index[r], **{c: float(df[c].iloc[r]) for c in df.columns})
        return [str(x.message)[:5] for x in w if str(x.message)[:5] in ("W0217", "W0218")]

    def test_a_dividend_on_the_first_row_after_a_restore(self):
        t = T0 + np.arange(8) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(8, 10.0)}, index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[4])], "kind": ["dividend"], "value": [0.5]}))
        f = BadDividend.sig()
        self.assertEqual(caught("W0218", lambda: f.backtest(df, actions=ev))[1], [])
        self.assertEqual(self.restored(f, df, ev, 4), [])
        bad = table(pd.DataFrame({"effective": [ts(t[4])], "kind": ["dividend"], "value": [12.0]}))
        self.assertEqual(self.restored(f, df, bad, 4), ["W0218"])

    def test_a_roll_on_the_first_row_after_a_restore(self):
        s = HeldAcrossASplit.strat()
        df, ev = HeldAcrossASplit().case("roll", 1.1, px=(10, 10, 10, 10, 11, 11, 11, 11))
        self.assertEqual(len(caught("W0217", lambda: s.backtest(df, actions=ev))[1]), 1)
        self.assertEqual(self.restored(s, df, ev, 4), ["W0217"])

    def test_random_restarts_warn_as_the_backtest(self):
        @strategy(size=weir.percent_of_equity(50), capital=10_000.0)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close, dividends=True)
            return Orders(entry=where(a > ema(a, 3), 1.0, 0.0), exit=a < ema(a, 6))
        for seed in range(10):
            rng = np.random.default_rng(15_000 + seed)
            t = rows(30, rng)
            df = bars(t, rng)
            df["open"] = df["close"].shift(1).fillna(df["close"])
            acts = random_actions(t, rng, n=6)
            acts.loc[acts["kind"] == "dividend", "value"] *= float(rng.choice([1.0, 100.0]))  # some too large
            ev = table(acts)
            _, back = caught("W02", lambda: s.backtest(df, actions=ev))
            want = {c: sum(int(m.split(" splits or rolls")[0].rsplit(" ", 1)[1]) if "splits or rolls" in m
                           else int(m.split(" dividends")[0].rsplit(" ", 1)[1]) if " dividends (" in m else 1
                           for m in back if m.startswith(c)) for c in ("W0217", "W0218")}
            got = self.restored(s, df, ev, int(rng.integers(1, len(t))))
            self.assertEqual({c: got.count(c) for c in want}, want, seed)

    def test_a_panel_restart(self):
        s = strategy(size=units(100), capital=10_000.0, sleeves=2)(HeldAcrossASplit.strat().fn)
        df, _ = HeldAcrossASplit().case()
        t = us_of(df.index)
        live = s.live(universe=["A", "B"], clock=lambda: 1e18)
        live.event("actions", "B", known_at=int(t[4]), effective=ts(t[4]), roll=1.1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            for r in range(len(t)):
                if r == 4:
                    live = load_state(s, live.state_bytes(), universe=["A", "B"], instruments=live.instruments,
                                      t=df.index[3], clock=lambda: 1e18)
                row = {c: float(df[c].iloc[r]) for c in df.columns}
                live.update(df.index[r], {"A": row, "B": row})
        got = [str(x.message) for x in w if str(x.message).startswith("W0217")]
        self.assertEqual(len(got), 1, got)
        self.assertIn("`B`", got[0])

    def test_a_snapshot_of_the_first_format_is_refused_by_name(self):
        from weir.snapshot import WrongProgramError
        f = BadDividend.sig()
        live = f.live(clock=lambda: 1e18, engine="python")  # the Python engine's own refusal (Rust's: LUC-142's tests)
        live.update(t=ts(T0), close=10.0)

        def save(self, w):  # the first build: a bool after the tag, no version
            w.u8(engine_py.TAG_ADJUST)
            w.bool(True)
            w.f64(self.q)
            w.f64(self.r)
            w.f64(self.d)
            w.u64(0)
        with mock.patch.object(engine_py.AdjustState, "save", save):
            snap = live.state_bytes()
        with self.assertRaises(WrongProgramError) as cm:
            load_state(f, snap, clock=lambda: 1e18, engine="python")
        self.assertIn("format 1", str(cm.exception))


class OnlyProgramsThatApplyDividends(unittest.TestCase):
    """W0218 is about `adjusted(..., dividends=True)`: a program that never applies dividends doesn't warn."""

    def test_plain_adjusted_prices_and_volumes(self):
        t = T0 + np.arange(6) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(6, 10.0), "volume": np.full(6, 1e4)},
                          index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[3])], "kind": ["dividend"], "value": [50.0]}))

        @signal
        def price(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)

        @signal
        def volume(t: Time, close: Price, volume: Volume) -> Ratio:
            v = adjusted(volume)
            return v / lag(v, 1)
        for f in (price, volume):
            with self.subTest(signal=f.name):
                self.assertEqual(caught("W0218", lambda: f.backtest(df[[n for n, _ in f.inputs if n != "t"]],
                                                                     actions=ev))[1], [])
                live = f.live(clock=lambda: 1e18)
                self.assertEqual(caught("W0218", lambda: feed_live(live, df[[n for n, _ in f.inputs if n != "t"]],
                                                                     ev))[1], [])
        self.assertEqual(len(caught("W0218", lambda: BadDividend.sig().backtest(df[["close"]], actions=ev))[1]), 1)


class BadDividend(unittest.TestCase):
    """W0218: a dividend at or above the previous close can't be applied; it is left out, warned, and damages only
    its own row, the same in a backtest and live."""

    @staticmethod
    def sig():
        @signal
        def f(t: Time, close: Price) -> {"r": Ratio, "lvl": Price}:
            a = adjusted(close, dividends=True)
            return {"r": a / lag(a, 1), "lvl": as_traded(rolling_mean(a, 3))}
        return f

    def test_left_out_and_warned(self):
        rng = np.random.default_rng(5)
        t = rows(30, rng)
        df = bars(t, rng)[["close"]]
        c = df["close"].to_numpy()
        good = pd.DataFrame({"effective": [ts(t[5]), ts(t[20])], "kind": "dividend", "value": [0.3, 0.2]})
        bad = pd.concat([good, pd.DataFrame({"effective": [ts(t[12])], "kind": ["dividend"],
                                             "value": [c[11] * 1.5]})], ignore_index=True)
        f = self.sig()
        want = run(f, df, good)
        got, w = caught("W0218", lambda: f.backtest(df, actions=bad).to_numpy(dtype=np.float64))
        self.assertEqual(len(w), 1, w)
        self.assertIn("row 12", w[0])
        self.assertTrue(np.isfinite(got[13:]).all())  # not poisoned
        self.assertTrue(same(got, want))  # the dividend is left out: exactly the run without it
        live = f.live(clock=lambda: 1e18)
        _, lw = caught("W0218", lambda: feed_live(live, df, table(bad)))
        self.assertEqual(len(lw), 1, lw)
        equal = pd.DataFrame({"effective": [ts(t[12])], "kind": ["dividend"], "value": [c[11]]})  # D = close: 0
        self.assertEqual(len(caught("W0218", lambda: f.backtest(df, actions=equal))[1]), 1)
        self.assertEqual(caught("W0218", lambda: f.backtest(df, actions=good))[1], [])

    def test_the_check_is_the_programs_factor(self):
        """Random dividends, some too large: the rows W0218 counts are exactly those whose factor the program
        leaves out (a run without them equals the run with them), and live names the same number."""
        f = self.sig()
        for seed in range(10):
            rng = np.random.default_rng(13_000 + seed)
            t = rows(30, rng)
            df = bars(t, rng)[["close"]]
            c = df["close"].to_numpy()
            rows_ = np.sort(rng.choice(np.arange(2, 30), size=5, replace=False))
            vals = [c[r - 1] * float(rng.choice([0.01, 1.0, 1.4])) for r in rows_]
            acts = pd.DataFrame({"effective": [ts(t[r]) for r in rows_], "kind": "dividend", "value": vals})
            got, w = caught("W0218", lambda: f.backtest(df, actions=acts).to_numpy(dtype=np.float64))
            too_big = np.array([v >= c[r - 1] for r, v in zip(rows_, vals)])
            self.assertEqual(bool(w), bool(too_big.any()), seed)
            self.assertTrue(same(got, run(f, df, acts[~too_big])), seed)
            _, lw = caught("W0218", lambda: feed_live(f.live(clock=lambda: 1e18), df, table(acts)))
            self.assertEqual(len(lw), int(too_big.sum()), seed)


class SameRowSplitAndDividend(unittest.TestCase):
    """A dividend's cash is per share trading on its row: with a split on the same row, the factor reads the
    previous close in the new shares, `1 - D / (previous close / q)`."""

    def test_hand_case(self):
        t = T0 + np.arange(6) * D + 14.5 * H
        df = pd.DataFrame({"close": [10.0, 10.0, 10.0, 4.0, 4.0, 4.0]}, index=pd.DatetimeIndex([ts(u) for u in t]))
        acts = pd.DataFrame({"effective": [ts(t[3])] * 2, "kind": ["split", "dividend"], "value": [2.0, 1.0]})

        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close, dividends=True)
            return a / lag(a, 1)
        out = run(f, df, acts)
        # 10 in old shares is 5 in new; 1 paid, 4 left: no gain and no loss
        self.assertAlmostEqual(out[3], 1.0, delta=1e-15)
        old_basis = 4.0 * 2.0 / (1.0 - 1.0 / 10.0) / 10.0  # D against the old shares' close: a fake 11% loss
        self.assertNotAlmostEqual(out[3], old_basis, delta=1e-3)


class DividendBeforeASplitOnOneRow(unittest.TestCase):
    """A dividend whose own day has no row folds into the next one. A split that took effect in between leaves more (or
    fewer) shares there, so the dividend per share is divided by it: it counts on the shares of its own day."""

    t = T0 + np.arange(7) * D + 14.5 * H

    @staticmethod
    def ret():
        @signal
        def f(t: Time, close: Price) -> {"ret": Ratio, "factor": Ratio}:
            a = adjusted(close, dividends=True)
            return {"ret": a / lag(a, 1) - 1, "factor": (adjusted(close) / lag(adjusted(close), 1)) / (a / lag(a, 1))}
        return f

    def frame(self, close, keep=None):
        df = pd.DataFrame({"close": close}, index=pd.DatetimeIndex([ts(u) for u in self.t]))
        return df if keep is None else df[np.asarray(keep)]

    def acts(self, *rows, **cols):
        """``(row, kind, value)``"""
        return pd.DataFrame({"effective": [ts(self.t[i]) for i, _, _ in rows], "kind": [k for _, k, _ in rows],
                             "value": [v for _, _, v in rows], **cols})

    def outs(self, df, acts):
        out = [run(self.ret(), df, acts, engine=e) for e in ENGINES]
        for o in out[1:]:
            self.assertTrue(same(o, out[0]))
        return out[0]

    def test_the_repro(self):
        # $10; ex $1 on row 3 (which has no bar): $9; 2-for-1 on row 4: $4.50. Nothing gained or lost
        close, acts = [10.0, 10, 10, 9, 4.5, 4.5, 4.5], self.acts((3, "dividend", 1.0), (4, "split", 2.0))
        np.testing.assert_allclose(self.outs(self.frame(close), acts)[1:, 0], 0.0, atol=1e-15)
        missing = self.outs(self.frame(close, np.array([1, 1, 1, 0, 1, 1, 1], dtype=bool)), acts)
        np.testing.assert_allclose(missing[1:, 0], 0.0, atol=1e-15)  # +12.5% on the split's row before the fix

    def test_hand_cases(self):
        gap = np.array([1, 1, 1, 0, 0, 0, 1], dtype=bool)  # rows 3 to 5 have no bar: everything folds into row 6
        for rows_, d in (
                (((3, "dividend", 1.0), (4, "split", 2.0)), 1.0 / 2),
                (((4, "split", 2.0), (3, "dividend", 1.0)), 1.0 / 2),  # the table's order doesn't matter
                (((3, "dividend", 0.5), (4, "split", 0.1)), 0.5 / 0.1),  # a reverse split
                (((3, "dividend", 1.0), (4, "split", 2.0), (5, "split", 4.0)), 1.0 / 8),
                (((3, "dividend", 1.0), (4, "split", 2.0), (5, "dividend", 0.25)), 1.0 / 2 + 0.25),
                (((3, "split", 2.0), (4, "dividend", 0.25)), 0.25),  # after the split: in its shares already
                (((4, "dividend", 0.25), (4, "split", 2.0)), 0.25),  # with it: per new share (§11)
                (((4, "split", 2.0), (4, "dividend", 0.25)), 0.25),
                (((3, "dividend", 1.0), (4, "roll", 1.25)), 1.0),  # a roll leaves it alone
                (((3, "dividend", 1.0), (3, "dividend", 0.5), (4, "split", 2.0)), 1.0 / 2 + 0.5 / 2)):
            with self.subTest(rows=rows_):
                q = np.prod([v for _, k, v in rows_ if k == "split"])
                roll = np.prod([v for _, k, v in rows_ if k == "roll"])
                out = self.outs(self.frame([20.0] * 7, gap), self.acts(*rows_))
                self.assertAlmostEqual(out[-1, 1], 1.0 - d / (20.0 * roll / q), delta=1e-14)

    def test_w0218_reads_the_same_cash(self):
        # $6 on a $10 share is a real dividend; the 2-for-1 after it makes the previous close $5, below $6
        df = self.frame([10.0, 10, 10, 4, 2, 2, 2], np.array([1, 1, 1, 0, 1, 1, 1], dtype=bool))
        acts = self.acts((3, "dividend", 6.0), (4, "split", 2.0))
        for e in ENGINES:
            out, w = caught("W0218", lambda: self.ret().backtest(df, actions=acts, engine=e))
            self.assertEqual(w, [])
            self.assertAlmostEqual(float(out["ret"].iloc[3]), 0.0, delta=1e-15)
            _, w = caught("W0218", lambda: self.ret().backtest(df, engine=e, actions=self.acts(
                (3, "dividend", 11.0), (4, "split", 2.0))))
            self.assertEqual(len(w), 1)

    def random_case(self, seed):
        """Daily raw closes with every day present, dividends and splits on days of their own, and the same with days
        dropped so that each gap holds one dividend, its first action: with the rows and without, each dividend's
        previous close is then the same."""
        rng = np.random.default_rng(15_000 + seed)
        n = 60
        t = T0 + np.arange(n) * D
        kinds, keep = {}, np.ones(n, dtype=bool)
        i = 3
        while i < n - 8:
            size = int(rng.integers(1, 4))
            kinds[i] = ("dividend", float(rng.uniform(0.05, 0.5)))
            for j in range(i + 1, i + 1 + size):
                kinds[j] = ("split", float(rng.choice(SPLITS[2:])))
            keep[i:i + int(rng.integers(0, size + 1))] = False
            i += size + int(rng.integers(2, 5))
        raw, q = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.03, n))), 1.0
        for j in range(n):
            q *= kinds[j][1] if j in kinds and kinds[j][0] == "split" else 1.0
            raw[j] /= q
        when = list(kinds)
        rng.shuffle(when)
        acts = pd.DataFrame({"effective": [ts(t[j]) for j in when], "kind": [kinds[j][0] for j in when],
                             "value": [kinds[j][1] * (raw[j - 1] / 20.0 if kinds[j][0] == "dividend" else 1.0)
                                       for j in when]})
        return pd.DataFrame({"close": raw}, index=pd.DatetimeIndex([ts(u) for u in t])), keep, acts

    def test_missing_rows_change_nothing(self):
        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close, dividends=True)
            return a / valuewhen(isnan(lag(close, 1)), a)  # since the first row
        folded = 0
        for seed in range(N_RANDOM):
            df, keep, acts = self.random_case(seed)
            whole, less = run(f, df, acts, engine="python"), run(f, df[keep], acts, engine="python")
            np.testing.assert_allclose(less, whole[keep], rtol=1e-12, err_msg=str(seed))
            for e in ENGINES:
                self.assertTrue(same(run(f, df[keep], acts, engine=e), less), seed)
            folded += int((~keep).sum())
            # and `unadjust` stays its inverse: the vendor's series is the adjusted one, scaled to end at the raw close
            vendor = whole * df["close"].iloc[-1] / whole[-1]
            back = wa.unadjust(pd.DataFrame({"close": vendor[keep]}, index=df.index[keep]), acts, as_of=df.index[-1])
            np.testing.assert_allclose(back["close"], df["close"][keep], rtol=1e-11, err_msg=str(seed))
        self.assertGreater(folded, 50)

    def test_live_in_any_order_and_across_snapshots(self):
        sig = self.ret()
        for seed in range(N_RANDOM // 4):
            df, keep, acts = self.random_case(seed)
            df, ev = df[keep], table(acts.assign(announced=df.index[0] - pd.Timedelta("1D")))
            want = run(sig, df, acts)
            with quiet():
                early = sig.backtest(df, actions=ev, reserve_actions=100).to_numpy(dtype=np.float64)
            self.assertTrue(same(early, want), seed)
            for first in ENGINES:
                for second in ENGINES:
                    rng = np.random.default_rng(seed)
                    with quiet():
                        live = sig.live(clock=lambda: 1e18, engine=first)
                        live.reserve_actions(100)
                        for j in rng.permutation(len(ev)):  # all announced before the data
                            live.event("actions", known_at=int(ev["known_at"].iloc[j]),
                                       effective=ts(ev["effective"].iloc[j]), split=float(ev["split"].iloc[j]),
                                       cash=float(ev["cash"].iloc[j]))
                        got = []
                        for r in range(len(df)):
                            if r == len(df) // 2:
                                live = load_state(sig, live.state_bytes(), clock=lambda: 1e18, engine=second)
                                live.reserve_actions(100)
                            got.append(list(live.update(t=df.index[r], close=float(df["close"].iloc[r])).values()))
                    self.assertTrue(same(np.array(got, dtype=float), want), (seed, first, second))


class AbsorbedBeforeTheData(unittest.TestCase):
    """An action effective before the data starts is absorbed even when it is announced after the first row."""

    def test_the_repro(self):
        t = T0 + np.arange(8) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(8, 10.0)}, index=pd.DatetimeIndex([ts(u) for u in t]))
        acts = pd.DataFrame({"effective": [ts(t[0] - 30 * D)], "kind": ["split"], "value": [2.0],
                             "announced": [ts(t[3])]})

        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1) - 1.0
        out = run(f, df, acts)
        self.assertTrue(same(out, [NAN] + [0.0] * 7), out)
        with quiet():
            got, logs, _ = drive(f, df, table(acts), np.random.default_rng(0))
        self.assertTrue(same(got[:, 0], out))
        self.assertTrue(same(got[:, 0], replay(f, logs)[:]))


class EventFormTables(unittest.TestCase):
    """A table already in the event input's form passes the checks a live push passes, through one validator, and
    warns W0911 for a late announcement."""

    @staticmethod
    def sig():
        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close)
            return a / lag(a, 1)
        return f

    def test_the_same_checks_as_live(self):
        t = T0 + np.arange(5) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(5, 10.0)}, index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[2])], "kind": ["split"], "value": [2.0]}))
        f = self.sig()
        for field, value in (("split", 0.0), ("split", NAN), ("roll", -1.0), ("cash", -0.5), ("cash", math.inf),
                             ("effective", NAN)):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError) as cm:
                    with quiet():
                        f.backtest(df, actions=ev.assign(**{field: [value]}))
                self.assertIn(f"`{field}`", str(cm.exception))
                live = f.live(clock=lambda: 1e18)
                fields = {"effective": ts(t[2]), "split": 2.0, "cash": 0.0, "roll": 1.0}
                fields[field] = NAN if field == "effective" else value
                with self.assertRaises(ValueError) as lc:
                    with quiet():
                        live.event("actions", known_at=int(t[2]), **fields)
                self.assertIn(f"`{field}`", str(lc.exception))
        # cash 0 is no dividend: accepted by both
        run(f, df, ev.assign(cash=[0.0]))
        f.live(clock=lambda: 1e18).event("actions", known_at=int(t[2]), effective=ts(t[2]), split=2.0, cash=0.0)

    def test_a_missing_field_is_refused_by_events_and_backtest_alike(self):
        t = T0 + np.arange(5) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(5, 10.0)}, index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[2])], "kind": ["split"], "value": [2.0]}))
        for field in ("split", "cash", "roll"):
            with self.subTest(field=field):
                with self.assertRaises(KeyError) as a:
                    wa.events(ev.drop(columns=field))
                with self.assertRaises(KeyError) as b:
                    self.sig().backtest(df, actions=ev.drop(columns=field))
                self.assertIn(f"missing `{field}`", str(a.exception))
                self.assertEqual(str(a.exception), str(b.exception))

    def test_w0911(self):
        t = T0 + np.arange(5) * D + 14.5 * H
        df = pd.DataFrame({"close": np.full(5, 10.0)}, index=pd.DatetimeIndex([ts(u) for u in t]))
        ev = table(pd.DataFrame({"effective": [ts(t[2])], "kind": ["split"], "value": [2.0]}))
        late = ev.assign(known_at=[int(t[3])])
        _, w = caught("W0911", lambda: self.sig().backtest(df, actions=late))
        self.assertEqual(len(w), 1, w)
        self.assertEqual(caught("W0911", lambda: self.sig().backtest(df, actions=ev))[1], [])
        self.assertIs(wa.events(ev), ev)

    def test_equal_dividends_on_one_date_are_both_paid(self):
        t = T0 + np.arange(5) * D + 14.5 * H
        acts = pd.DataFrame({"effective": [ts(t[2])] * 2, "kind": "dividend", "value": [0.5, 0.5]})
        self.assertEqual(list(table(acts)["cash"]), [0.5, 0.5])
        df = pd.DataFrame({"close": [10.0, 10.0, 9.0, 9.0, 9.0]}, index=pd.DatetimeIndex([ts(u) for u in t]))

        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close, dividends=True)
            return a / lag(a, 1)
        self.assertAlmostEqual(run(f, df, acts)[2], 1.0, delta=1e-15)  # 10 - 0.5 - 0.5 = 9


class UnadjustDividends(unittest.TestCase):
    """`unadjust` undoes dividends exactly, alone and with a split or roll on the same date."""

    @staticmethod
    def vendor(raw, t, acts):
        """Adjust raw closes as a vendor would, as of the end: each action multiplies the rows before it by its
        factor, ``(roll / q) * (1 - D / (previous raw close / step))`` with step q / roll, the convention of
        `adjusted(close, dividends=True)`."""
        ev = table(acts)
        k = np.ones(len(raw))
        eff = np.asarray(ev["effective"], dtype=np.float64)
        for e in sorted(set(eff.tolist())):
            g = ev[eff == e]
            q, roll, d = float(np.prod(g["split"])), float(np.prod(g["roll"])), float(np.sum(g["cash"]))
            before = t < e
            p = int(np.flatnonzero(before)[-1])
            step = q / roll
            k[before] *= (1.0 / q) * roll * (1.0 - d / (raw[p] / step))
        return raw * k

    def test_the_repro(self):
        t = T0 + np.arange(5) * D + 14.5 * H
        idx = pd.DatetimeIndex([ts(u) for u in t])
        adj = np.array([100.0, 101.0, 102.0, 99.0, 98.0])
        adj[:3] *= 1.0 - 2.0 / 102.0
        acts = pd.DataFrame({"effective": [ts(t[3])], "kind": ["dividend"], "value": [2.0]})
        raw = wa.unadjust(pd.DataFrame({"close": adj}, index=idx), acts, as_of=ts(t[-1]))["close"].to_numpy()
        np.testing.assert_allclose(raw, [100.0, 101.0, 102.0, 99.0, 98.0], rtol=1e-14)

    def test_round_trips(self):
        """Random raw closes and actions (several on one date, a split with a dividend among them): vendor-adjust,
        unadjust, and get the raw closes back; the vendor series' returns are `adjusted(close, dividends=True)`'s."""
        @signal
        def f(t: Time, close: Price) -> Ratio:
            a = adjusted(close, dividends=True)
            return a / lag(a, 1)
        same_day = 0
        for seed in range(30):
            rng = np.random.default_rng(14_000 + seed)
            t = rows(40, rng)
            raw = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.03, len(t))))
            when = rng.choice(t[1:], size=6)
            kinds = rng.choice(["split", "dividend", "dividend", "roll"], size=6)
            vals = [float(rng.choice(SPLITS)) if k == "split" else float(rng.uniform(0.95, 1.05)) if k == "roll"
                    else float(rng.uniform(0.05, 0.5)) for k in kinds]
            acts = pd.DataFrame({"effective": [ts(u) for u in when], "kind": kinds, "value": vals})
            same_day += any(len(set(kinds[when == u])) > 1 for u in set(when.tolist()))
            adj = self.vendor(raw, t, acts)
            idx = pd.DatetimeIndex([ts(u) for u in t])
            back = wa.unadjust(pd.DataFrame({"close": adj}, index=idx), acts, as_of=ts(t[-1]))["close"].to_numpy()
            np.testing.assert_allclose(back, raw, rtol=1e-12, err_msg=str(seed))
            # Weir's own adjustment (each action applied on its row, all known in advance) gives the same returns
            ours = run(f, pd.DataFrame({"close": raw}, index=idx), acts.assign(announced=ts(t[0] - D)))
            np.testing.assert_allclose(ours[1:], adj[1:] / adj[:-1], rtol=1e-12, err_msg=str(seed))
        self.assertGreater(same_day, 0)


if __name__ == "__main__":
    unittest.main()
