"""Design 0020, phase 3: the broker across splits (§6.3, §7).

A split of ``q`` new shares per old, given on its bar as ``_split``, rescales
the broker before anything else on the row: the quantity times ``q``, every
price-valued field divided by it (levels on a tick grid back on it by
direction), cash and equity unchanged.
"""

import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Bool, Orders, Price, Ratio, WeirWarning, engine_py  # noqa: E402
from weir.orders import MissingActionsError, Strategy, from_entry, limit  # noqa: E402

RUST = weir.engine() == "rust"
# Without the Rust engine every test runs on Python alone, and `RustParity` skips, saying so (as the other Rust
# parity tests do): Rust == Python is checked only where the engine is built, which CI always does.
ENGINES = ["python", "rust"] if RUST else ["python"]


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def frame(o, h=None, l=None, c=None, **cols):
    """Bars from lists (high/low/close default to the open)."""
    o = np.asarray(o, dtype=float)
    h = o if h is None else np.asarray(h, dtype=float)
    l = o if l is None else np.asarray(l, dtype=float)
    c = o if c is None else np.asarray(c, dtype=float)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c,
                         **{k: np.asarray(v, dtype=float) for k, v in cols.items()}})


def run(s, df):
    """The backtest on every engine, checked equal bit for bit; the Python one's result."""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        for e in ENGINES:
            out.append(s.backtest(df, engine=e))
    cols = list(s.output_names)
    for r in out[1:]:
        assert same(r.bars[cols].to_numpy(), out[0].bars[cols].to_numpy()), "Rust != Python"
        assert same(r.trades.select_dtypes("number").to_numpy(), out[0].trades.select_dtypes("number").to_numpy())
    return out[0]


def brackets(size=1000, frozen=True, tick=None, **kw):
    """A strategy whose entry, stop, target and limit are data columns ``go``, ``sl``, ``tp``, ``lim``."""
    P = Price(tick=tick) if tick else Price

    def rules(open: P, high: P, low: P, close: P, go: Ratio, sl: P, tp: P) -> Orders:
        return Orders(entry=go, stop=sl, target=tp, frozen=frozen)

    return Strategy(rules, "brackets", size=weir.units(size), splits=True, **kw)


class Compatibility(unittest.TestCase):
    # The digests that change on purpose (design 0020, phase 3): phase 2's adjusting strategies now rescale across
    # splits (flag bit 1), so their bars and live outputs change where they held a position across one, their trades
    # gain `split_ratio`, W0217 no longer warns for their splits (only rolls), and its explanation says so.
    CHANGED = {**{f"p2_adj_strategy_{i}": {"bars", "live", "trades", "warned", "live_warned"} for i in range(8)},
               "p2_p1_explain_W0217": None}
    # LUC-150, merged since: W0220's and W0221's explanations name where `restated=` really is
    CHANGED |= {"p2_p1_explain_W0220": None, "p2_p1_explain_W0221": None}
    # design 0020's phase 5: W0214 to W0216 say what a back-adjusted price may do
    CHANGED |= {f"p2_p1_explain_W021{c}": None for c in (4, 5, 6)}
    # design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
    CHANGED |= {"p2_p1_explain_W0232": None, "p2_p1_explain_W0405": None}
    CHANGED |= {"p2_p1_explain_W0913": None}  # W0913 names liquidations too (0022 §13)
    # the documentation check before 0.9.0 corrects these explanations
    CHANGED |= {f"p2_p1_explain_W{c:04}": None for c in (105, 212, 301, 401, 402, 501, 934)}
    CHANGED["p2_p1_explain_W0903"] = None  # W0903: a tick the live panel already had
    CHANGED["p2_p1_explain_W0209"] = None  # W0209 says when a Category column must hold codes
    CHANGED |= {f"p2_p1_explain_W0{c}": None for c in (930, 931, 932, 933)}  # and the data checks' say that a signal skips them
    NEW = {"p2_p1_explain_W0219"}  # the one new digest: W0219's explanation (a split pushed twice)
    # design 0038's futures chains and rolls (phases 1 and 2), merged since, add their codes' explanations
    NEW |= {f"p2_p1_explain_W0{c}" for c in (240, 241, 242, 964, 965, 966, 967, 968, 969)}
    NEW.add("p2_p1_explain_W0977")  # design 0030's phase 2, merged since: a score's interval assumes independence
    NEW |= {"p2_p1_explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")}  # design 0030: training sets
    NEW |= {f"p2_p1_explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
    NEW |= {"p2_p1_explain_W0923", "p2_p1_explain_W0924"}  # design 0026's fragility report (phase 1)
    NEW.add("p2_p1_explain_W0243")  # design 0038's phase 3: a chain that disagrees with the program's table
    NEW.add("p2_p1_explain_W0980")  # LUC-165: an old exchange_calendars closes the CME day late
    NEW.add("p2_p1_explain_W0948")  # LUC-179: a paper run's bars that never came
    NEW |= {"p2_p1_explain_W0945", "p2_p1_explain_W0946"}  # design 0031: real fills against the model's
    NEW |= {f"p2_p1_explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
    NEW |= {f"p2_p1_explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
    NEW |= {f"p2_p1_explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
    NEW |= {f"p2_p1_explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
    NEW |= {f"p2_p1_explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
    NEW.add("p2_p1_explain_W0947")  # design 0034, phase 3: a run that was halted
    NEW.add("p2_p1_explain_W0985")  # design 0034, phase 3: a position without its stop
    NEW.add("p2_p1_explain_W0986")  # design 0034, phase 3: the broker's position isn't the record's
    NEW |= {"p2_p1_explain_W0917", "p2_p1_explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
    NEW |= {f"p2_p1_explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
    NEW |= {"p2_p1_explain_W0935", "p2_p1_explain_W0936"}  # design 0028's calendar checks (phase 2)

    def test_programs_without_the_bit_are_unchanged(self):
        """Every digest recorded on main before phase 3 (``broker_splits_compat.py``): IR versions, saved texts,
        fingerprints, both engines' outputs, trades and snapshots of programs whose broker doesn't split."""
        import json
        import broker_splits_compat
        with open(os.path.join(HERE, "fixtures", "broker_splits_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(broker_splits_compat.digests(), default=lambda v: None if v != v else v))
        # fresh_compat's calendar draws depend on whether exchange_calendars is installed (the installed-wheel job
        # has none): the fixture holds both sets, each recorded on main, and the environment's is compared
        import test_calendars
        other = "acct_signal_cal_noxc" if test_calendars.xc is not None else "acct_signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        self.assertEqual(sorted(set(now) - set(before)), sorted(self.NEW))
        self.assertEqual(sorted(set(before) - set(now)), [])
        # LUC-176: a portfolio with `absent="hold"` compiles to IR 27 since; what it was saved as before must still
        # give every digest, so those are compared as they were compiled then
        from before_ir27 import before_ir27
        with before_ir27(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            saved = json.loads(json.dumps(broker_splits_compat._portfolio_digests()))
        marked = {k for k in saved if now[k] != saved[k]}
        for k in marked:
            self.assertIn(now[k]["version"], ("weir-ir 27", None), k)
            now[k] = saved[k]
        self.assertGreater(len(marked), 8)
        for k, d in before.items():
            if now[k] == d:
                continue
            self.assertIn(k, self.CHANGED, moved(k, d, now[k]))
            fields = self.CHANGED[k]
            if fields is not None:
                self.assertLessEqual({f for f in d if d[f] != now[k].get(f)}, fields, moved(k, d, now[k]))


def moved(key, before, now) -> str:
    """What changed in digest ``key``, for a failure message: each field that differs, with the fixture's value
    and this run's (``field: before -> now``); a digest that isn't a dict (an explanation's hash) whole."""
    if not (isinstance(before, dict) and isinstance(now, dict)):
        return f"{key} moved: {before!r} -> {now!r}"
    fields = sorted(set(before) | set(now))
    lines = [f"  {f}: {before.get(f, '<absent>')!r} -> {now.get(f, '<absent>')!r}"
             for f in fields if before.get(f, "<absent>") != now.get(f, "<absent>")]
    return f"{key} moved ({len(lines)} of {len(fields)} fields; fixture -> this run):\n" + "\n".join(lines)


class FailureMessage(unittest.TestCase):
    """``Compatibility``'s message names what moved (LUC-157: a macOS x86_64 run said only the digest's name)."""

    def test_names_each_field_that_moved_with_both_values(self):
        msg = moved("p2_x", {"bars_rust": "aa", "text": "t", "trades_rust": "bb"},
                    {"bars_rust": "cc", "text": "t", "snapshot_rust": "dd", "trades_rust": "bb"})
        self.assertEqual(msg, "p2_x moved (2 of 4 fields; fixture -> this run):\n"
                              "  bars_rust: 'aa' -> 'cc'\n  snapshot_rust: '<absent>' -> 'dd'")

    def test_a_digest_that_is_not_a_dict_is_shown_whole(self):
        self.assertEqual(moved("p2_p1_explain_W0217", "ab", "cd"), "p2_p1_explain_W0217 moved: 'ab' -> 'cd'")


@unittest.skipUnless(RUST, "the Rust engine is not built: Rust == Python across splits is not checked")
class RustParity(unittest.TestCase):
    def test_both_engines_run_and_agree(self):
        self.assertEqual(ENGINES, ["python", "rust"])
        s, df, rng = random_case(1)
        df = planted(df, 10, 3.0)
        a, b = (s.backtest(df, engine=e).bars[list(s.output_names)].to_numpy() for e in ENGINES)
        self.assertTrue(same(a, b))


class HandCases(unittest.TestCase):
    """The design's hand cases (§6.3, §7), each on both engines."""

    def test_the_two_for_one_of_section_1(self):
        # long 1,000 at $10 with a stop at $9.50; a 2-for-1 opens at $5.02: 2,000 shares worth $10,040
        nan = math.nan
        df = frame([10, 10, 10, 5.02, 5.1], go=[1, 0, 0, 0, 0], sl=[9.5, nan, nan, nan, nan],
                   tp=[nan] * 5, _split=[1, 1, 1, 2, 1])
        r = run(brackets(), df)
        b = r.bars
        self.assertEqual(b["position"].tolist(), [0, 1000, 1000, 2000, 2000])
        self.assertEqual(b["avg_price"].iloc[3], 5.0)
        self.assertEqual(b["stop"].iloc[3], 4.75)
        self.assertEqual(b["cash"].iloc[3], 10_000.0)
        self.assertAlmostEqual(b["equity"].iloc[3], 10_040.0, places=9)
        self.assertTrue(np.isnan(b["exit_price"]).all(), "no fake stop-out at the split")

    def test_without_the_bit_the_split_is_a_fake_loss(self):
        # the same data on today's broker: the open at $5.02 gaps through the $9.50 stop
        nan = math.nan
        df = frame([10, 10, 10, 5.02, 5.1], go=[1, 0, 0, 0, 0], sl=[9.5, nan, nan, nan, nan], tp=[nan] * 5)

        def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio, sl: Price, tp: Price) -> Orders:
            return Orders(entry=go, stop=sl, target=tp, frozen=True)
        r = Strategy(rules, "old", size=weir.units(1000)).backtest(df)
        self.assertAlmostEqual(r.trades["pnl"].iloc[0], -4_980.0, places=6)

    def test_a_split_on_the_entry_bar(self):
        # the entry decided before the split fills at its open in the new shares; its frozen stop is rescaled
        nan = math.nan
        df = frame([10, 10, 5, 5.1, 4.0], go=[0, 1, 0, 0, 0], sl=[nan, 9.0, nan, nan, nan], tp=[nan] * 5,
                   _split=[1, 1, 2, 1, 1])
        r = run(brackets(), df)
        b = r.bars
        self.assertEqual(b["entry_price"].iloc[2], 5.0)
        self.assertEqual(b["position"].iloc[2], 1000.0)  # units(1000): a count, in the shares now trading
        self.assertEqual(b["stop"].iloc[2], 4.5)
        self.assertEqual(r.trades["exit_price"].iloc[0], 4.0)  # the gap through 4.5 fills at the open
        self.assertEqual(r.trades["split_ratio"].iloc[0], 1.0)  # the split came before the entry's fill

    def test_a_split_on_the_exit_bar(self):
        # a market exit pending across the split fills twice the shares at the new open; P&L from cash
        def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool) -> Orders:
            return Orders(entry=go, exit=out)
        s = Strategy(rules, "exit", size=weir.units(100), splits=True)
        df = frame([10, 10, 12, 6.5], go=[1, 0, 0, 0], out=[0, 0, 1, 0], _split=[1, 1, 1, 2])
        r = run(s, df)
        t = r.trades.iloc[0]
        self.assertEqual((t["qty"], t["entry_price"], t["exit_price"], t["split_ratio"]), (100, 10.0, 6.5, 2.0))
        self.assertAlmostEqual(t["pnl"], 200 * 6.5 - 100 * 10.0, places=9)
        self.assertAlmostEqual(r.bars["equity"].iloc[-1], 10_000.0 + 300.0, places=9)

    def test_a_stop_hit_on_the_split_bar(self):
        # the rescaled stop (4.75) is reached inside the split bar: it fills there, not at a fake gap
        nan = math.nan
        df = frame([10, 10, 5.0], h=[10, 10, 5.1], l=[10, 10, 4.6], c=[10, 10, 4.8], go=[1, 0, 0],
                   sl=[9.5, nan, nan], tp=[nan] * 3, _split=[1, 1, 2])
        r = run(brackets(), df)
        t = r.trades.iloc[0]
        self.assertEqual((t["exit_price"], t["reason"], t["split_ratio"]), (4.75, "stop", 2.0))
        self.assertAlmostEqual(t["pnl"], 2000 * 4.75 - 1000 * 10.0, places=9)

    def test_a_reverse_split_with_ticked_levels_on_both_sides(self):
        # a 2-for-1 halves 9.51 to 4.755, between two ticks: a long's stop rounds down, its target up; a short's
        # stop up, its target down (0002 D7, the way price must move to reach each level)
        nan = math.nan
        for side, stop, target, want in ((1, 9.51, 12.03, (4.75, 6.02)), (-1, 12.03, 9.51, (6.02, 4.75))):
            df = frame([10, 10, 10, 10], go=[side, 0, 0, 0], sl=[stop, nan, nan, nan], tp=[target, nan, nan, nan],
                       _split=[1, 1, 1, 2])
            df.loc[3, ["open", "high", "low", "close"]] = 5.0
            r = run(brackets(tick=0.01), df)
            self.assertEqual((r.bars["stop"].iloc[3], r.bars["target"].iloc[3]), want, side)
        # and a reverse split (1-for-4): q = 0.25 multiplies levels by 4, back on the grid exactly
        df = frame([2, 2, 2, 8], go=[1, 0, 0, 0], sl=[1.51, nan, nan, nan], tp=[2.37, nan, nan, nan],
                   _split=[1, 1, 1, 0.25])
        r = run(brackets(tick=0.01), df)
        self.assertEqual((r.bars["position"].iloc[3], r.bars["stop"].iloc[3], r.bars["target"].iloc[3]),
                         (250.0, 6.04, 9.48))

    def test_a_three_for_one_on_a_tick_grid(self):
        # the average is no level: after a 3-for-1 it is a third of a cent off the grid, exact, and the P&L of the
        # trade comes out of it as from cash; its stop goes back on the grid by direction
        nan = math.nan
        df = frame([10.01, 10.01, 3.34, 3.40], go=[1, 0, 0, 0], sl=[9.01, nan, nan, nan], tp=[nan] * 4,
                   _split=[1, 1, 3, 1])
        r = run(brackets(size=300, tick=0.01), df)
        b = r.bars
        self.assertEqual(b["position"].iloc[2], 900.0)
        self.assertEqual(b["avg_price"].iloc[2], ((1001 / 3) * 1) / 100)  # 1001 ticks / 3, then to cents
        self.assertEqual(b["stop"].iloc[2], 3.0)  # 9.01 / 3 = 3.00333..: a long's stop rounds down
        self.assertAlmostEqual(b["equity"].iloc[2], 10_000.0 + 900 * 3.34 - 300 * 10.01, places=9)
        self.assertEqual(b["cash"].iloc[2], 10_000.0)

    def test_random_ticked_strategies_rust_equals_python(self):
        # splits on a cent grid: levels re-rounded, fractional averages, both engines and live bit for bit
        for seed in range(16):
            s, df, rng = random_case(500 + seed, tick=0.01)
            df = df.copy()
            for col in ("open", "high", "low", "close", "sl", "tp", "lim"):
                df[col] = np.round(df[col] * 100.0) / 100.0
            df["_split"] = 1.0
            for k in sorted(rng.choice(np.arange(2, len(df)), 2, replace=False)):
                q = [2.0, 3.0, 0.25, 1.0 / 3.0][int(rng.integers(4))]
                for col in ("open", "high", "low", "close", "sl", "tp", "lim"):
                    df.loc[k:, col] = np.round(df.loc[k:, col] / q * 100.0) / 100.0
                df.loc[k, "_split"] = df.loc[k, "_split"] * q
            r = run(s, df)
            for engine in ENGINES:
                live = s.live(engine=engine)
                rows = [live.update(**{n: float(df[n].iloc[i]) for n, _ in s.inputs}).values for i in range(len(df))]
                got = np.array([[v[n] for n in s.output_names] for v in rows])
                self.assertTrue(same(got, r.bars[list(s.output_names)].to_numpy()), (seed, engine))

    def test_a_split_while_a_limit_rests(self):
        # a buy limit at 9 rests from bar 0; a 2-for-1 at bar 2 moves it to 4.5, where the bar's low fills it
        def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio, lim: Price) -> Orders:
            return Orders(entry=go, entry_type=limit(lim))
        s = Strategy(rules, "lim", size=weir.units(10), splits=True)
        df = frame([10, 10, 5, 5], h=[10, 10, 5, 5], l=[9.5, 9.5, 4.5, 4.9], go=[1, 0, 0, 0],
                   lim=[9.0, math.nan, math.nan, math.nan], _split=[1, 1, 2, 1])
        r = run(s, df)
        self.assertEqual(r.bars["entry_price"].iloc[2], 4.5)

    def test_a_from_entry_stop_keeps_its_ratio(self):
        # mode 2 holds a ratio: a 2% stop stays 2% of the fill price in the new shares
        def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, stop=from_entry(-0.02), frozen=True)
        s = Strategy(rules, "fe", size=weir.units(10), splits=True)
        df = frame([10, 10, 5, 5], go=[1, 0, 0, 0], _split=[1, 1, 2, 1])
        r = run(s, df)
        self.assertEqual(r.bars["stop"].iloc[1], 9.8)
        self.assertEqual(r.bars["stop"].iloc[2], 4.9)  # the active level halves; the pending ratio was not touched
        df = frame([10, 5, 5, 5], go=[1, 0, 0, 0], _split=[1, 2, 1, 1])  # the split on the entry's fill bar
        r = run(s, df)
        self.assertEqual(r.bars["stop"].iloc[1], 4.9)

    def test_a_bar_without_prices_still_splits(self):
        nan = math.nan
        df = frame([10, 10, nan, 5], go=[1, 0, 0, 0], sl=[nan] * 4, tp=[nan] * 4, _split=[1, 1, 2, 1])
        r = run(brackets(size=10), df)
        self.assertEqual(r.bars["position"].tolist(), [0, 10, 20, 20])

    def test_q_of_one_changes_nothing(self):
        # with `_split` all 1 the bit changes no bit of the run (the same broker without it)
        rng = np.random.default_rng(5)
        c = np.round(10 + np.cumsum(rng.integers(-8, 9, 60)) / 16.0, 4)
        go = np.where(rng.random(60) < 0.2, rng.choice([-1.0, 1.0], 60), 0.0)
        df = frame(c, h=c + 0.25, l=c - 0.25, c=c, go=go, sl=c - 0.5, tp=c + 0.5)
        with_bit = run(brackets(frozen=False), df.assign(_split=1.0))

        def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio, sl: Price, tp: Price) -> Orders:
            return Orders(entry=go, stop=sl, target=tp)
        without = Strategy(rules, "plain", size=weir.units(1000)).backtest(df)
        cols = list(engine_py.BROKER_OUTPUTS[:15])
        self.assertTrue(same(with_bit.bars[cols].to_numpy(), without.bars[cols].to_numpy()))


# --- invariance (§7): a planted split leaves value unchanged ------------------------------------------------------
def uniform(rng, lo, hi):
    """``lo + (hi - lo) * rng.random()``: numpy's ``rng.uniform`` may fuse the multiply and add on arm64."""
    return lo + (hi - lo) * rng.random()


def random_case(seed, tick=None):
    """A strategy whose decisions come from data columns (so they are the same with and without a split) and whose
    levels and sizes scale with the price, and its bars on a 1/64 grid from integer steps."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 90))
    steps = rng.integers(-40, 41, n) / 1024.0
    c = np.empty(n)
    px = float(rng.integers(20, 80))
    for i in range(n):
        px = max(np.round(px * (1.0 + steps[i]) * 64.0) / 64.0, 1.0)
        c[i] = px
    o = np.round(np.r_[c[:1], c[:-1]] * (1.0 + rng.integers(-6, 7, n) / 1024.0) * 64.0) / 64.0
    h = np.maximum(o, c) + rng.integers(0, 33, n) / 64.0
    l = np.minimum(o, c) - rng.integers(0, 33, n) / 64.0
    go = np.where(rng.random(n) < 0.25, rng.choice([-1.0, 1.0], n), 0.0)
    out = (rng.random(n) < 0.1).astype(float)
    sl = c * (1.0 - rng.integers(1, 6, n) / 64.0)  # absolute levels for a long; a short's mirror below
    tp = c * (1.0 + rng.integers(1, 9, n) / 64.0)
    sl, tp = np.where(go < 0, tp, sl), np.where(go < 0, sl, tp)
    lim = c * (1.0 - go * rng.integers(0, 3, n) / 64.0)
    kind = ["abs", "from_entry", "limit", "none"][seed % 4]
    frozen = bool(seed % 3 == 0)
    policy = "reverse" if kind != "limit" and seed % 5 == 1 else "ignore"
    size = [weir.percent_of_equity(50), weir.notional(2_000.0), weir.percent_of_equity(150)][seed % 3]
    costs = weir.Costs(commission_pct=float(rng.choice([0.0, 0.1])), commission_per_order=float(rng.choice([0, 1])))
    r_stop, r_tp = -float(rng.integers(1, 6)) / 64.0, float(rng.integers(1, 9)) / 64.0

    P = Price(tick=tick) if tick else Price

    def rules(open: P, high: P, low: P, close: P, go: Ratio, out: Bool, sl: P, tp: P, lim: P) -> Orders:
        if kind == "abs":
            return Orders(entry=go, exit=out, stop=sl, target=tp, frozen=frozen, when_in_position=policy)
        if kind == "from_entry":
            return Orders(entry=go, exit=out, stop=from_entry(r_stop), target=from_entry(r_tp), frozen=frozen,
                          when_in_position=policy)
        if kind == "limit":
            return Orders(entry=go, exit=out, entry_type=limit(lim), stop=sl, frozen=frozen)
        return Orders(entry=go, exit=out, when_in_position=policy)

    s = Strategy(rules, f"inv{seed}", size=size, costs=costs, splits=True)
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "go": go, "out": out, "sl": sl, "tp": tp,
                       "lim": lim})
    return s, df, rng


def planted(df, k, q):
    """``df`` with a split of ``q`` at row ``k``: every price from ``k`` on divided by ``q``, and ``_split``."""
    out = df.copy()
    for col in ("open", "high", "low", "close", "sl", "tp", "lim"):
        out.loc[k:, col] = out.loc[k:, col] / q
    out["_split"] = 1.0
    out.loc[k, "_split"] = q
    return out


class Invariance(unittest.TestCase):
    def test_a_planted_split_leaves_value_unchanged(self):
        # with q a power of two every price scales exactly, so the account is the same bits; other q within rounding
        checked = 0
        for seed in range(60):
            s, df, rng = random_case(seed)
            k = int(rng.integers(2, len(df) - 2))
            q = [2.0, 0.5, 4.0, 0.25, 3.0, 1.0 / 3.0, 10.0, 0.05][seed % 8]
            base = run(s, df.assign(_split=1.0))
            split = run(s, planted(df, k, q))
            a, b = base.bars, split.bars
            exact = math.log2(q) == round(math.log2(q))
            for col in ("cash", "equity"):
                if exact:
                    self.assertTrue(same(a[col], b[col]), (seed, col))
                else:
                    np.testing.assert_allclose(b[col], a[col], rtol=1e-9, atol=1e-7, err_msg=f"{seed} {col}")
            pos = a["position"].to_numpy().copy()
            pos[k:] *= q
            np.testing.assert_allclose(b["position"], pos, rtol=1e-12, err_msg=str(seed))
            self.assertEqual(len(a.trades if hasattr(a, "trades") else base.trades), len(split.trades), seed)
            np.testing.assert_allclose(split.trades["pnl"], base.trades["pnl"], rtol=1e-9, atol=1e-7)
            held = (split.trades["entry_bar"] < k) & (split.trades["exit_bar"] >= k)
            self.assertTrue((split.trades["split_ratio"][held] == q).all())
            self.assertTrue((split.trades["split_ratio"][~held] == 1.0).all())
            checked += int(held.any())
        self.assertGreater(checked, 10)  # enough trades held across their split

    def test_batch_equals_live(self):
        for seed in range(12):
            s, df, rng = random_case(100 + seed)
            df = planted(df, int(rng.integers(2, len(df) - 2)), [2.0, 3.0, 0.25][seed % 3])
            for engine in ENGINES:
                back = s.backtest(df, engine=engine).bars[list(s.output_names)].to_numpy()
                live = s.live(engine=engine)
                rows = [list(live.update(**{n: float(df[n].iloc[i]) for n, _ in s.inputs}).values.values())
                        for i in range(len(df))]
                self.assertTrue(same(np.asarray(rows)[:, :back.shape[1]], back), (seed, engine))


# --- snapshots, causality and live's derived `_split` -------------------------------------------------------------
class Snapshots(unittest.TestCase):
    def test_a_restore_across_a_split_continues_bit_for_bit(self):
        # a snapshot taken before or after a split, restored in either engine, continues as the uninterrupted run;
        # a capacity broker's pending factor of the open reference is in it too
        def capped(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, go: Ratio) -> Orders:
            return Orders(entry=go, stop=from_entry(-0.03))
        cap = Strategy(capped, "capped", size=weir.percent_of_equity(80), splits=True,
                       capacity=weir.Capacity(max_participation=0.05))
        for seed in range(12):
            s, df, rng = random_case(300 + seed)
            df = planted(df, int(rng.integers(3, len(df) - 3)), [2.0, 3.0, 0.25][seed % 3])
            if seed % 3 == 0:
                s, df = cap, df.assign(volume=rng.integers(1_000, 20_000, len(df)).astype(float))
            names = [n for n, _ in s.inputs]
            rows = [{n: float(df[n].iloc[i]) for n in names} for i in range(len(df))]
            want = s.backtest(df).bars[list(s.output_names)].to_numpy()
            k = int(rng.integers(1, len(df) - 1))
            for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
                live = s.live(engine=a)
                got = [list(live.update(**r).values.values()) for r in rows[:k]]
                live = weir.load_state(s, live.state_bytes(), engine=b)
                got += [list(live.update(**r).values.values()) for r in rows[k:]]
                got = np.asarray(got)[:, [s.bar_columns.index(n) for n in s.output_names]]
                self.assertTrue(same(got, want), (seed, a, b, k))


class Causality(unittest.TestCase):
    def test_a_later_split_changes_nothing_before_it(self):
        for seed in range(20):
            s, df, rng = random_case(400 + seed)
            k = int(rng.integers(3, len(df) - 3))
            base = run(s, df.assign(_split=1.0)).bars[list(s.output_names)].to_numpy()
            later = run(s, planted(df, k, [2.0, 3.0, 0.5][seed % 3])).bars[list(s.output_names)].to_numpy()
            self.assertTrue(same(base[:k], later[:k]), seed)

    def test_an_action_after_a_row_changes_nothing_up_to_it(self):
        # derived from the actions table: adding a split effective after row k, announced at any time, even before
        # k, leaves rows up to k unchanged (the broker reads `_split` on its own bar only)
        @weir.strategy(size=weir.units(100), splits=True)
        def s(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, stop=close * 0.9)
        idx = pd.date_range("2026-01-05", periods=30, freq="1D", tz="UTC")
        rng = np.random.default_rng(1)
        c = np.round(20 + np.cumsum(rng.integers(-8, 9, 30)) / 16.0, 4)
        df = pd.DataFrame({"open": c, "high": c + 0.25, "low": c - 0.25, "close": c,
                           "go": (rng.random(30) < 0.3).astype(float)}, index=idx)
        none = pd.DataFrame({"effective": [], "kind": [], "value": []})
        base = s.backtest(df, actions=none).bars[list(s.output_names)].to_numpy()
        for k in (5, 12, 20):
            acts = pd.DataFrame({"effective": [idx[k + 1]], "kind": ["split"], "value": [2.0],
                                 "announced": [idx[0]]})
            got = s.backtest(df, actions=acts).bars[list(s.output_names)].to_numpy()
            self.assertTrue(same(got[:k + 1], base[:k + 1]), k)
            self.assertFalse(same(got, base), k)


class LiveDerivation(unittest.TestCase):
    """Live derives `_split` from the actions pushed when an update leaves it out (D7), and logs what it used."""

    @staticmethod
    def case(stop=True):
        @weir.strategy(size=weir.units(100), splits=True)
        def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, stop=close * 0.9 if stop else None)
        idx = pd.date_range("2026-01-05", periods=12, freq="1D", tz="UTC")
        c = np.array([10.0] * 6 + [5.0] * 6)
        df = pd.DataFrame({"t": idx, "open": c, "high": c, "low": c, "close": c, "go": [1.0] + [0.0] * 11},
                          index=idx)
        acts = pd.DataFrame({"effective": [idx[6]], "kind": ["split"], "value": [2.0]})
        return s, df, idx, acts

    def test_pushed_before_its_bar(self):
        s, df, idx, acts = self.case()
        want = s.backtest(df, actions=acts).bars
        for engine in ENGINES:
            live = s.live(engine=engine)
            out = []
            for i in range(len(df)):
                if i == 2:
                    live.event("actions", known_at=idx[2], effective=idx[6], split=2.0)
                r = df.iloc[i]
                out.append(live.update(t=idx[i], open=r.open, high=r.high, low=r.low, close=r.close,
                                       go=r.go).values["position"])
            self.assertEqual(out, want["position"].tolist(), engine)
            self.assertEqual(out[5:7], [100.0, 200.0])

    def test_pushed_late_splits_on_the_next_row(self):
        # pushed after its bar, the split comes a row late (W0917); without a stop, as the stop at $9 would fill at
        # the split's $5 open in the old shares, which is what passing `_split` on its bar avoids
        s, df, idx, acts = self.case(stop=False)
        live = s.live()
        out = []
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", WeirWarning)
            for i in range(len(df)):
                if i == 8:
                    live.event("actions", known_at=idx[8], effective=idx[6], split=2.0)
                r = df.iloc[i]
                out.append(live.update(t=idx[i], open=r.open, high=r.high, low=r.low, close=r.close,
                                       go=r.go).values["position"])
        self.assertEqual(out[7:10], [100.0, 200.0, 200.0])  # the next update after the push
        self.assertTrue(any("W0917" in str(x.message) for x in w))

    def test_a_panel_and_a_portfolio(self):
        s, df, idx, acts = self.case()
        sl = weir.strategy(size=weir.units(100), splits=True, sleeves=2)(s.fn)
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        acts_b = acts.assign(instrument="B")
        want = sl.backtest(long, actions=acts_b).bars
        live = sl.live(universe=["A", "B"])
        live.event("actions", "B", known_at=idx[1], effective=idx[6], split=2.0)
        for i in range(len(df)):
            r = {c: float(df[c].iloc[i]) for c in ("open", "high", "low", "close", "go")}
            live.update(idx[i], {"A": {**r, "t": idx[i]}, "B": {**r, "t": idx[i]}})
        got = live.log
        self.assertEqual(got["_split"].tolist().count(2.0), 1)
        self.assertTrue(same(sl.backtest(got).bars[list(sl.output_names)].to_numpy(),
                             want[list(sl.output_names)].to_numpy()))

        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, splits=True)
        def pf(open: Price, close: Price) -> weir.Weights:
            return weir.Weights(0.5)
        pwant = pf.backtest(long[["open", "close"]], actions=acts_b).bars
        plive = pf.live(universe=["A", "B"])
        plive.event("actions", "B", known_at=idx[1], effective=idx[6], split=2.0)
        for i in range(len(df)):
            r = {"open": float(df["open"].iloc[i]), "close": float(df["close"].iloc[i])}
            plive.update(idx[i], {"A": r, "B": r})
        self.assertTrue(same(pf.backtest(plive.log).bars.to_numpy(dtype=float), pwant.to_numpy(dtype=float)))


class LiveWarmupsAndRestores(unittest.TestCase):
    """Review of #171: warmups with an actions table, live after a warmup, and restores before a split bar, each
    against the backtest (the 2-for-1 on bar 6 of ``LiveDerivation.case``)."""

    @staticmethod
    def adjusting():
        @weir.strategy(size=weir.units(100))
        def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, stop=weir.as_traded(weir.lag(weir.adjusted(close), 1)) * 0.9)
        return s

    @staticmethod
    def feed(live, df, idx, rows, events=()):
        """Update ``live`` over ``rows`` of ``df``, pushing ``events`` (row, effective, split) just before."""
        out = []
        for i in rows:
            for at, eff, q in events:
                if at == i:
                    live.event("actions", known_at=idx[at], effective=idx[eff], split=q)
            r = df.iloc[i]
            out.append(live.update(t=idx[i], open=r.open, high=r.high, low=r.low, close=r.close,
                                   go=r.go).values["position"])
        return out

    def test_an_adjusting_strategy_warms_up_with_actions(self):
        _, df, idx, acts = LiveDerivation.case()
        s = self.adjusting()
        want = s.backtest(df.drop(columns="t"), actions=acts).bars
        for engine in ENGINES:
            got = s.live(engine=engine).warmup(df.drop(columns="t"), actions=acts).bars
            self.assertTrue(same(got[list(s.output_names)].to_numpy(), want[list(s.output_names)].to_numpy()))
            self.assertEqual(got["position"].tolist()[5:7], [100.0, 200.0])

    def test_live_after_a_warmup(self):
        s, df, idx, acts = LiveDerivation.case()
        want = s.backtest(df, actions=acts).bars["position"].tolist()
        none = acts.iloc[:0]
        for engine in ENGINES:
            # case C: warmed up on bars 0-5 with no actions, the split pushed before bar 6
            live = s.live(engine=engine)
            got = live.warmup(df.iloc[:6], actions=none).bars["position"].tolist()
            got += self.feed(live, df, idx, range(6, 12), events=[(6, 6, 2.0)])
            self.assertEqual(got, want, engine)
            # case A: warmed up on bars 0-4 with the table, whose split (bar 6) comes after them
            live = s.live(engine=engine)
            got = live.warmup(df.iloc[:5], actions=acts).bars["position"].tolist()
            got += self.feed(live, df, idx, range(5, 12))
            self.assertEqual(got, want, engine)
            self.assertTrue(same(s.backtest(live.log).bars["position"], want))

    def test_panels_and_portfolios_warm_up_with_actions(self):
        _, df, idx, acts = LiveDerivation.case()
        s = self.adjusting()
        sl = weir.strategy(size=weir.units(100), sleeves=2)(s.fn)
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        acts_b = acts.assign(instrument="B")
        want = sl.backtest(long, actions=acts_b).bars
        for engine in ENGINES:
            got = sl.live(universe=["A", "B"], engine=engine).warmup(long, actions=weir.actions.events(acts_b)).bars
            self.assertTrue(same(got[list(sl.output_names)].to_numpy(), want[list(sl.output_names)].to_numpy()))
            self.assertEqual(got.xs("B", level=1)["position"].tolist()[5:7], [100.0, 200.0])

        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, splits=True)
        def pf(open: Price, close: Price) -> weir.Weights:
            return weir.Weights(0.5)
        p_long = long[["open", "close"]]
        pwant = pf.backtest(p_long, actions=acts_b).bars
        for engine in ENGINES:
            pgot = pf.live(universe=["A", "B"], engine=engine).warmup(p_long, actions=acts_b).bars
            self.assertTrue(same(pgot.to_numpy(dtype=float), pwant.to_numpy(dtype=float)), engine)

    def test_a_restore_before_a_split_bar(self):
        # the split announced before the snapshot (pending in it) or after; restored in either engine
        s, df, idx, acts = LiveDerivation.case()
        want = s.backtest(df, actions=acts).bars["position"].tolist()
        for pushed in (2, 5):
            for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
                live = s.live(engine=a)
                got = self.feed(live, df, idx, range(0, 5), events=[(pushed, 6, 2.0)] if pushed < 5 else [])
                live = weir.load_state(s, live.state_bytes(), engine=b)
                got += self.feed(live, df, idx, range(5, 12), events=[(5, 6, 2.0)] if pushed == 5 else [])
                self.assertEqual(got, want, (pushed, a, b))

    def test_a_panel_and_a_portfolio_restore_before_a_split_bar(self):
        s, df, idx, acts = LiveDerivation.case()
        sl = weir.strategy(size=weir.units(100), splits=True, sleeves=2)(s.fn)
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        acts_b = acts.assign(instrument="B")
        want = sl.backtest(long.sort_index(), actions=acts_b).bars

        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, splits=True)
        def pf(open: Price, close: Price) -> weir.Weights:
            return weir.Weights(0.5)
        pwant = pf.backtest(long.sort_index()[["open", "close"]], actions=acts_b).bars
        for prog, cols, col, wanted in ((sl, ["open", "high", "low", "close", "go", "t"], "position", want),
                                        (pf, ["open", "close"], "units", pwant)):
            target = wanted.xs("B", level=1)[col].tolist()
            for pushed in (2, 5):
                for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
                    live = prog.live(universe=["A", "B"], engine=a)
                    got = []
                    for i in range(12):
                        if i == 5:
                            live = weir.load_state(prog, live.state_bytes(), universe=["A", "B"],
                                                   instruments=live.instruments, t=idx[4], engine=b)
                        if i == pushed:
                            live.event("actions", "B", known_at=idx[i], effective=idx[6], split=2.0)
                        r = {c: (idx[i] if c == "t" else float(df[c].iloc[i])) for c in cols}
                        step = live.update(idx[i], {"A": r, "B": r})
                        got.append(step["B"][col] if prog is pf else step["B"].values[col])
                    self.assertEqual(got, target, (prog.name, pushed, a, b))

    def test_chunked_warmups_apply_each_split_once(self):
        # review 2: the table fed again with each chunk; a chunk boundary before the split (bar 6) and after it
        s, df, idx, acts = LiveDerivation.case()
        want = s.backtest(df, actions=acts).bars["position"].tolist()
        for engine in ENGINES:
            for cut in (3, 8):
                live = s.live(engine=engine)
                got = live.warmup(df.iloc[:cut], actions=acts).bars["position"].tolist()
                got += live.warmup(df.iloc[cut:], actions=acts).bars["position"].tolist()
                self.assertEqual(got, want, (engine, cut))
        # a table that gives a split twice applies it twice, in a backtest and in a chunked warmup
        twice = pd.concat([acts, acts], ignore_index=True)
        want2 = s.backtest(df, actions=twice).bars["position"].tolist()
        self.assertEqual(want2[6], 400.0)
        live = s.live()
        got = live.warmup(df.iloc[:3], actions=twice).bars["position"].tolist()
        got += live.warmup(df.iloc[3:], actions=twice).bars["position"].tolist()
        self.assertEqual(got, want2)

    def test_chunked_panel_and_portfolio_warmups(self):
        s, df, idx, acts = LiveDerivation.case()
        sl = weir.strategy(size=weir.units(100), splits=True, sleeves=2)(s.fn)
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True)
        long = long.sort_index()
        acts_b = acts.assign(instrument="B")

        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, splits=True)
        def pf(open: Price, close: Price) -> weir.Weights:
            return weir.Weights(0.5)
        times = long.index.get_level_values(0)
        for prog, data, col in ((sl, long, "position"), (pf, long[["open", "close"]], "units")):
            want = prog.backtest(data, actions=acts_b).bars[col].to_numpy()
            for engine in ENGINES:
                for cut in (3, 8):
                    live = prog.live(universe=["A", "B"], engine=engine)
                    a = live.warmup(data[times < idx[cut]], actions=acts_b).bars[col].to_numpy()
                    b = live.warmup(data[times >= idx[cut]], actions=acts_b).bars[col].to_numpy()
                    self.assertTrue(same(np.r_[a, b], want), (prog.name, engine, cut))

    def test_a_split_pushed_again_is_ignored(self):
        # review 2: after a warmup whose table has it, and again after a restore: W0219, applied once
        s, df, idx, acts = LiveDerivation.case()
        want = s.backtest(df, actions=acts).bars["position"].tolist()
        for engine in ENGINES:
            live = s.live(engine=engine)
            got = live.warmup(df.iloc[:5], actions=acts).bars["position"].tolist()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", WeirWarning)
                got += self.feed(live, df, idx, range(5, 12), events=[(5, 6, 2.0)])
            self.assertEqual(got, want, engine)
            self.assertEqual(sum("W0219" in str(x.message) for x in w), 1)
            for a in ENGINES:
                live = s.live(engine=a)
                got = self.feed(live, df, idx, range(0, 4), events=[(2, 6, 2.0)])
                live = weir.load_state(s, live.state_bytes(), engine=engine)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", WeirWarning)
                    got += self.feed(live, df, idx, range(4, 12), events=[(4, 6, 2.0)])
                self.assertEqual(got, want, (a, engine))
                self.assertEqual(sum("W0219" in str(x.message) for x in w), 1)
                # and once applied: pushed again after its bar, it is ignored too (not split late)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", WeirWarning)
                    live.event("actions", known_at=idx[11], effective=idx[6], split=2.0)
                self.assertEqual(sum("W0219" in str(x.message) for x in w), 1)
        self.assertIn("W0219", weir.diagnostics.EXPLANATIONS)

    def test_a_malformed_memo_is_a_corrupt_snapshot(self):
        from weir.live import LiveSplits
        from weir.snapshot import CorruptSnapshotError

        class Holder:
            def __init__(self, memo):
                self.split_memo = memo
        for memo in (b'{"n":1e999,"pending":[],"applied":[],"prev":[]}', b"[" * 100_000 + b"]" * 100_000,
                     b"\xff\xfe", b'{"n":0}', b'{"n":0,"pending":[[null,1e999,0,2]],"applied":[],"prev":[]}',
                     b'{"n":0,"pending":[["A",1,0]],"applied":[],"prev":[]}', b"null"):
            with self.assertRaises(CorruptSnapshotError, msg=memo[:40]):
                LiveSplits(Holder(memo))

    def test_the_log_of_a_strategy_that_does_not_adjust(self):
        s, df, idx, acts = LiveDerivation.case()
        live = s.live()
        self.feed(live, df, idx, range(12), events=[(1, 6, 2.0)])
        log = live.log
        self.assertEqual(log["_split"].tolist(), [1.0] * 6 + [2.0] + [1.0] * 5)
        self.assertTrue(same(s.backtest(log).bars["position"], s.backtest(df, actions=acts).bars["position"]))

    def test_clear_errors(self):
        s, df, idx, acts = LiveDerivation.case()
        with self.assertRaises(MissingActionsError) as cm:
            s.backtest(df)
        self.assertNotIn("'", str(cm.exception)[:1])
        with self.assertRaises(ValueError) as cm:
            s.backtest(df.assign(_split=0.0))
        self.assertIn("is 0.0:", str(cm.exception))


# --- the replay matcher (0014 §6) learns splits --------------------------------------------------------------------
def naive_replay_splits(df, steps, adv, split):
    """``test_orders.naive_replay`` with splits, written from §6.3 alone: on a split bar, before the bar, every
    working order's price is divided by its ``q`` (the position's side doesn't change, and a trade's entry stays in
    its own prices)."""
    from test_orders import tv_polyline
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    working, side, cur, trades = [], 0, None, []

    def close(t, px, why):
        nonlocal side, cur
        trades.append((*cur, t, px - side * adv, why))
        side, cur = 0, None

    def reached(x, at):
        sells_low = (x["type"] == "stop") == (x["side"] < 0)
        return at <= x["price"] if sells_low else at >= x["price"]

    def first_hit(path, orders):
        hit = next(((path[0], x) for x in orders if reached(x, path[0])), None)
        for a, b in zip(path, path[1:]):
            if hit:
                break
            crossing = [(abs(x["price"] - a), x) for x in orders if min(a, b) <= x["price"] <= max(a, b) and reached(x, b)]
            if crossing:
                x = min(crossing, key=lambda d: d[0])[1]
                hit = (x["price"], x)
        return hit

    for t in range(len(o)):
        if split[t] != 1.0:
            working = [{**x, "price": x["price"] / split[t]} if x["type"] != "market" else x for x in working]
        if np.isnan([o[t], h[t], l[t], c[t]]).any():
            continue
        path = tv_polyline(o[t], h[t], l[t], c[t])
        market = [x for x in working if x["type"] == "market"]
        if market and market[0]["reason"] == "entry":
            if side:
                close(t, o[t], "reverse")
            side = market[0]["side"]
            cur = (t, side, o[t] + side * adv)
        elif market:
            close(t, o[t], "exit")
        elif working and not side:
            hit = first_hit(path, [x for x in working if x["reason"] == "entry"])
            if hit:
                side = hit[1]["side"]
                cur = (t, side, hit[0] + side * adv)
        elif working and side:
            hit = first_hit(path, [x for x in working if x["reason"] != "entry"])
            if hit:
                close(t, hit[0], hit[1]["reason"])
        if steps[t].on_close and side:
            close(t, c[t], "close")
        working = steps[t].intents
    return trades


class Replay(unittest.TestCase):
    def test_live_intents_replay_the_backtest_trades_across_splits(self):
        from test_orders import ohlc, random_strategy
        n = held = 0
        for seed in range(16):
            s0 = random_strategy(seed)
            if s0.size.mode == 3.0:  # risk sizing can refuse an entry (zero distance); not modelled there either
                continue
            s = Strategy(s0.fn, s0.name + "_splits", size=s0.size, costs=s0.costs, capital=s0.capital, splits=True)
            df = ohlc(T=800, seed=900 + seed).iloc[:, :4].copy()
            rng = np.random.default_rng(seed)
            df["_split"] = 1.0
            for k in sorted(rng.choice(np.arange(50, len(df)), 4, replace=False)):
                q = float(rng.choice([2.0, 0.5, 4.0]))  # exact: the matcher divides as the broker does
                df.iloc[k:, :4] = df.iloc[k:, :4] / q
                df.iloc[k, 4] = q
            for engine in ENGINES:
                live = s.live(engine=engine)
                steps = [live.update(**{c: float(df[c].iloc[i]) for c in df.columns}) for i in range(len(df))]
                got = naive_replay_splits(df, steps, s.costs.slippage + s.costs.half_spread, df["_split"].to_numpy())
                t = s.backtest(df, engine=engine).trades
                want = list(zip(t.entry_bar, t.side, t.entry_price, t.exit_bar, t.exit_price, t.reason))
                with self.subTest(seed=seed, engine=engine):
                    self.assertEqual(got, want)
                n += len(want)
                held += int((t.split_ratio != 1.0).sum())
        self.assertGreater(n, 100)
        self.assertGreater(held, 10)


# --- the portfolio broker (design 0015) across splits ---------------------------------------------------------------
def pf_panel(seed, ticked=False):
    """Two to four instruments on a daily panel, prices on a 1/64 grid from integer steps, a lot column."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-05", periods=int(rng.integers(20, 50)), freq="1D", tz="UTC")
    rows = []
    for j in range(int(rng.integers(2, 5))):
        c = float(rng.integers(20, 120))
        lot = float(rng.choice([0.0, 1.0, 5.0]))
        for t in times:
            c = max(np.round(c * (1.0 + int(rng.integers(-40, 41)) / 1024.0) * 64.0) / 64.0, 1.0)
            if rng.random() < 0.08 and t != times[-1]:  # missing bars, never the last (no delisting)
                continue
            o = max(np.round(c * (1.0 + int(rng.integers(-6, 7)) / 1024.0) * 64.0) / 64.0, 1.0)
            rows.append((t, f"I{j}", o, c, float(rng.integers(-50, 51)) / 64.0, lot))
    df = pd.DataFrame(rows, columns=["t", "instrument", "open", "close", "x", "lot"]).set_index(["t", "instrument"])
    if ticked:
        df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
    return df.sort_index(), rng


def pf_split(df, rng, n=2, qs=(2.0, 0.5, 4.0, 0.25)):
    """``df`` with ``n`` splits planted on random instruments' rows: prices from there divided by ``q``."""
    df = df.copy()
    df["_split"] = 1.0
    insts = df.index.get_level_values(1)
    for _ in range(n):
        name = rng.choice(sorted(set(insts)))
        rows = np.flatnonzero(insts == name)
        k = int(rows[int(rng.integers(1, len(rows)))])
        q = float(rng.choice(qs))
        after = np.zeros(len(df), dtype=bool)
        after[rows[rows >= k]] = True
        for col in ("open", "close"):
            df.loc[after, col] = df.loc[after, col] / q
        df.iloc[k, df.columns.get_loc("_split")] *= q
    return df


def random_pf(seed, lots=False, tick=None):
    rng = np.random.default_rng(seed)
    P = Price(tick=tick) if tick else Price
    kw = dict(capital=float(rng.choice([10_000.0, 100_000.0])), cash_buffer=0.0, long_only=bool(seed % 3 != 0),
              max_gross=float(rng.choice([1.0, 1.5])),
              costs=weir.Costs(commission_pct=float(rng.choice([0.0, 0.1])),
                               commission_per_order=float(rng.choice([0.0, 1.0]))))

    def pf(open: P, close: P, x: Ratio, lot: weir.Volume) -> weir.Weights:
        return weir.Weights(weir.cs_rank(x, pct=True) - 0.4, lot=lot if lots else None)
    return weir.portfolio(name=f"pf{seed}", splits=True, **kw)(pf)


class Portfolios(unittest.TestCase):
    def test_a_planted_split_leaves_value_unchanged(self):
        # without lots, a power-of-two split scales every lane exactly: the account is the same bits
        for seed in range(20):
            df, rng = pf_panel(700 + seed)
            df["lot"] = 0.0
            pf = random_pf(seed)
            base = pf.backtest(df.assign(_split=1.0))
            split = pf.backtest(pf_split(df, rng))
            self.assertTrue(same(base.bars["equity"], split.bars["equity"]), seed)
            self.assertTrue(same(base.bars["cash"], split.bars["cash"]), seed)

    def test_rust_equals_python_and_live(self):
        # lots (cash in lieu), tick grids (fractional marks), any q, both engines, and live through the panel
        for seed in range(16):
            ticked = seed % 2 == 1
            df, rng = pf_panel(800 + seed, ticked)
            df = pf_split(df, rng, n=3, qs=(2.0, 3.0, 0.25, 1.0 / 3.0, 10.0))
            if ticked:
                df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
            pf = random_pf(seed, lots=seed % 3 != 2, tick=0.01 if ticked else None)
            out = [pf.backtest(df, engine=e).bars.to_numpy(dtype=np.float64) for e in ENGINES]
            for o in out[1:]:
                self.assertTrue(same(o, out[0]), seed)
            universe = sorted(set(df.index.get_level_values(1)))
            for e in ENGINES:
                live = pf.live(universe=universe, engine=e)
                res = live.warmup(df)
                self.assertTrue(same(res.bars.to_numpy(dtype=np.float64), out[0]), (seed, e))

    def test_cash_in_lieu(self):
        # 500 units on a lot of 1, a 1-for-3 reverse split: 166 units, the 2/3 of a unit paid at the open
        times = pd.date_range("2026-10-20", periods=5, freq="1D", tz="UTC")
        px = [10.0, 10.0, 10.0, 30.6, 30.6]
        df = pd.DataFrame({"open": px, "close": px, "x": 0.0, "lot": 1.0, "_split": [1, 1, 1, 1 / 3, 1]},
                          index=pd.MultiIndex.from_arrays([times, ["A"] * 5], names=["t", "instrument"]))

        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, splits=True)
        def half(open: Price, close: Price, x: Ratio, lot: weir.Volume) -> weir.Weights:
            return weir.Weights(0.5, rebalance=x != 0.0, lot=lot)
        df.iloc[0, df.columns.get_loc("x")] = 1.0
        for e in ENGINES:
            b = half.backtest(df, engine=e).bars
            self.assertEqual(b["units"].tolist()[1:4], [500.0, 500.0, 166.0])
            self.assertEqual(b["cash"].iloc[3], 5_000.0 + (500.0 / 3 - 166.0) * 30.6)
            self.assertEqual(b["equity"].iloc[3], b["cash"].iloc[3] + 166.0 * 30.6)


# --- the goldens -----------------------------------------------------------------------------------------------
def _unhex(v) -> float:
    return float(np.uint64(int(v, 16)).view(np.float64))


class Goldens(unittest.TestCase):
    """``tests/golden/v18_splits*`` and ``v18_portfolio_splits*`` were written once from ``splits_golden_program``
    by the Python engine: its programs and data still match them, and they hold splits of every kind. (``cargo
    test`` checks that Rust reproduces them; the C smoke test streams ``v18_splits`` through a snapshot.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def check_one(self, name, prog, cols):
        with open(os.path.join(HERE, "golden", name + ".weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(prog.saved_ir()))
        out = np.asarray(prog._program(None).batch(cols))
        golden = self.lines(name + ".golden")
        self.assertEqual(len(golden), len(cols[0]))
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)

    def check_panel(self, name, prog, grids, presence):
        cube = np.asarray(prog._program(None).batch_panel(grids, presence))
        golden = self.lines(name + ".panel-golden")
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(same(np.array([_unhex(x) for x in ins.split()]), np.array([c[r, lane] for c in grids])))
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))

    def test_the_goldens(self):
        from before_ir27 import module_before_ir27
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = module_before_ir27("splits_golden_program")  # IR 18, as it was saved (LUC-176)
            s, cols = g.columns()
            self.assertEqual(s.ir.to_text().split("\n", 1)[0], "weir-ir 18")
            self.check_one("v18_splits", s, cols)
            split = cols[[n for n, _ in s.inputs].index("_split")]
            self.assertEqual(sorted(set(split[split != 1.0].tolist())), sorted(g.SPLITS))
            res = s.backtest(g.frame(), engine="python")
            self.assertGreaterEqual(int((res.trades["split_ratio"] != 1.0).sum()), 2)  # trades held across splits
            p = g.panel_strategy()
            _, grids, presence = g.panel_columns(p, g.panel_frame())
            self.check_panel("v18_splits_panel", p, grids, presence)
            _, cols = g.portfolio_one()
            self.check_one("v18_portfolio_splits", g.pf, cols)
            _, grids, presence = g.panel_columns(g.pf, g.portfolio_frame())
            self.check_panel("v18_portfolio_splits", g.pf, grids, presence)


# --- the field list (§6.3, §7): a new state field must say what a split does to it -------------------------------
# Every attribute a broker holds after construction, by what a split does to it. A field added to the broker
# without a line here fails `test_every_field_is_listed`: the author must decide whether it is price-valued.
RESCALED = {
    "qty": "times q", "avg": "divided by q", "stop": "a level", "target": "a level",
    "pend_stop": "modes 1 and 3", "pend_target": "modes 1 and 3", "pend_limit": "a level",
    "pend_trigger": "a level (design 0036)", "best": "a price (design 0036)", "floor": "a level (design 0036)",
    "trail_d": "a distance in modes 1 and 3 (design 0036)", "latched": "per-unit costs (design 0039)",
    "g_skip": "funding per unit (design 0022)", "ref_q": "the open reference's pending factor (design 0021)",
    "pend_size": "times q for units and contracts, unchanged for money and percents (design 0036, phase 3)",
    "pend_qty": "times q, toward zero to the lot (design 0036, phase 3)",
    "t_worst": "a price (design 0036, phase 4)", "r_unit": "a distance, divided by q (design 0036, phase 4)",
    "t_stop": "a level (design 0036, phase 4)", "t_target": "a level (design 0036, phase 4)",
    "leg_qty": "units, back to whole lots (design 0036, phase 5)", "leg_levels": "levels (design 0036, phase 5)",
    "pend_levels": "raw levels, by their modes (design 0036, phase 5)",
    "part_qty": "units, back to whole lots (design 0036, phase 5)",
    "line": "each waiting row's prices, as the pending ones (design 0026's delay)",
}
UNCHANGED = {
    # money and counts: a split changes the share count and the price, not the value
    "cash", "entry_comm", "fin", "cum_funding", "cum_borrow", "cum_carry", "age", "exits", "u", "due", "closed_slot",
    "liquidated", "t_prev", "seen", "ages",
    "div", "dividend", "d_arg",  # design 0020, phase 4: dividends paid (money), the flag and its arg
    # flags and sides
    "pend", "pend_exit", "pinned", "exiting", "trail_on",
    # ratios (margin rates) and params
    "i_l", "i_s", "m_l", "m_s", "c_i", "c_m", "c_is", "c_ms", "own_is", "own_ms", "liq_fee", "forgive",
    "policy", "size_mode", "size_value", "pv", "adv", "c_rate", "c_unit", "c_order", "stop_mode", "target_mode",
    "frozen", "entry_type", "be_mode", "moc", "capacity", "management", "margin", "financing", "entry_orders", "pct",
    "series", "costbits", "split", "blocks", "tick", "cap", "k", "open_from", "q_arg", "b_rate", "k_rate", "f_rate",
    "f_every", "bar_us", "stop_type", "expire", "fsum", "off", "fill_bar", "trail", "be_stop", "act_mode",
    "off_mode", "kinds", "k_scale", "max_age", "tables", "s_arg", "t_arg", "overflow", "n_out", "two_exits",
    "o_liq", "o_maint", "o_capped", "o_clamped", "o_forgiven", "o_funding", "o_entry_stop", "o_adverse", "o_impact",
    "o_cost", "o_held", "o_best", "acct", "o_acct", "rest_funding",
    # per step: the values each bar's fills read, rewritten before they are read
    "v_bar", "v_close", "v_fill",
    # design 0037's account rules (bit 11): money, times, counts and flags; its levels are recomputed each bar
    "a_arg", "a_start", "flat_kind", "flat_value", "daily", "dd", "lock", "a_target", "min_days", "max_share",
    "max_trades", "max_contracts", "a_bar", "a_table", "a_zone", "realized", "daily_fails", "a_trail", "worst",
    "cont", "ev_state", "ev_day", "day_end", "day_start", "day_cash", "a_S", "peak", "last_eq", "flat_at", "trades",
    "tdays", "best_day", "day_closed", "filled_today", "force_pend", "passed_once", "a_cursor", "cursor_t",
    "last_t", "a_blocked", "a_refused", "a_cut", "a_amb", "a_gap", "a_event", "a_low", "a_fill",
    # design 0038's roll block (bit 12): money, counts, flags and params; a futures chain has no splits (q = 1)
    "roll", "o_roll", "roll_cash", "rolls", "expired", "last_c", "_fill_bar_roll", "rc_given", "rc_spread", "rc",
    "r_arg", "rc_per_contract", "points",
    # set once from the flags (design 0036, phases 3 to 5)
    "extended", "walks", "tracks",
    # design 0036's sizing (bit 14): params, and the lot, which is the venue's (100 shares stay 100 shares)
    "sizing", "size_series", "at_decision", "o_size", "z_arg", "pend_lot",
    # design 0036's trade state (bit 15): a count, a side, a reason code, and what one bar's fills hand to its orders
    "trade", "t_bars", "t_pend", "t_reason", "fill_args", "_carry",
    # design 0036's scaling (bit 16): params, counts, flags, fractions, `from_entry` ratios and lots (a lot is the venue's)
    "scaling", "pyramiding", "legs", "part", "leg_modes", "entries", "added", "leg_done", "pend_x", "first", "leg_lot",
    "part_lot", "g_arg", "o_scale", "o_slot", "slot_step",
    # design 0026's stresses (bits 5 and 6): the flag, the delay in bars, where its args and its next row are
    "worst_fill", "delay", "d_pos", "d_at", "_late",
}


def broker_fields() -> set:
    """Every attribute of the brokers of design 0037's compatibility strategies (every block but splits and account
    rules), of an account-rules broker and of this module's splitting one, after construction."""
    import account_rules_compat
    from test_account_rules import bar, hand, utc
    from weir.account_rules import DailyLoss
    progs = [s for _, s, _ in account_rules_compat.cases()]
    progs.append(hand([bar(100.0)] * 3, utc(daily_loss=DailyLoss(1000)), margin=weir.Margin(0.5, 0.25, liquidation_fee_pct=0.0), stop=True)[0])

    def capped(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, go: Ratio) -> Orders:
        return Orders(entry=go)
    progs.append(Strategy(capped, "capped", capacity=weir.Capacity(max_participation=0.1), splits=True))
    fields = set()
    for s in progs:
        for n in s.ir.walk():
            if n.op == "broker":
                fields |= set(vars(engine_py.Broker(n.params, engine_py._Overflow())))
    return fields


# The Rust broker's fields that Python's doesn't have under the same name (layout, packing, its block structs).
RUST_UNCHANGED = {"args", "n_args", "arg_pos", "out", "packed", "out_pos", "in_place", "comm", "percent", "mgmt",
                  # design 0037: the evaluation's state (Python's `ev_state` to `a_fill`, above): money, times,
                  # counts and flags; its levels are recomputed each bar
                  "ev",
                  # design 0038, phase 3: the roll block (Python's `roll`, `rc_*`, `roll_cash` to `last_c`, above); a
                  # chain has no splits
                  "roll", "roll_cash", "rolls", "expired", "last_c", "fill_bar_roll",
                  # design 0036, phase 4: where the fills' args are, and what they hand to the bar's orders
                  "fill_pos", "n_fill", "carry",
                  # design 0036, phase 5: scaling, whose own state `split_scaling` rescales
                  "scaling", "scale", "sc"}

# The portfolio broker (design 0015): its lanes' units and pending orders, and their marks, by what a split does.
PF_RESCALED = {"units": "times q, rounded toward zero to the lot (cash in lieu)",
               "pending": "times q, rounded toward zero to the lot", "mark": "divided by q"}
PF_UNCHANGED = {
    "cash", "costs", "borrowed", "pend_comm", "pend_lot", "missed", "scaled", "clipped", "shortfalls", "stopped", "liquidating",
    "last_t", "n", "adv", "at_close", "borrow_rate", "buffer", "c_order", "c_rate", "c_unit", "cash_account",
    "last_close", "whole", "long_only", "max_gross", "min_notional", "pre_trade", "tick", "split", "dividend", "overflow", "row_of",
    # per-row scratch, rewritten before it is read
    "_c", "_comm", "_dust", "_idx", "_lot", "_px", "_q", "_w",
}
PF_RUST_UNCHANGED = {"args", "n_args", "comm", "w", "c", "px", "q", "q_comm", "idx", "lot", "dust", "ov_lane"}


RUST_SRC = os.path.join(HERE, "..", "engine", "src", "broker.rs")


def rust_fields(path, name) -> list:
    """The fields of ``struct name`` in ``engine/src/<path>``, parsed from the source."""
    import re
    with open(os.path.join(HERE, "..", "engine", "src", path), encoding="utf-8") as f:
        src = f.read()
    body = re.search(r"pub(?:\((?:crate|super)\))? struct %s \{(.*?)\n\}" % name, src, re.S).group(1)
    return re.findall(r"^\s+(?:pub(?:\(crate\))? )?(\w+):", body, re.M)


class FieldList(unittest.TestCase):
    def test_every_broker_field_is_listed(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            fields = broker_fields()
        self.assertEqual(sorted(fields - set(RESCALED) - UNCHANGED), [],
                         "a broker field with no decision about splits: add it to RESCALED (and to "
                         "Broker._split, in both engines) or UNCHANGED")
        self.assertEqual(set(RESCALED) & UNCHANGED, set())
        self.assertEqual(sorted(set(RESCALED) - fields), [], "stale names in RESCALED")

    def test_every_portfolio_field_is_listed(self):
        pf = engine_py.Portfolio((1e5, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, engine_py.FLAG_SPLIT),
                                 engine_py._Overflow())
        pf.add_lanes(2)
        fields = set(vars(pf))
        self.assertEqual(sorted(fields - set(PF_RESCALED) - PF_UNCHANGED), [],
                         "a portfolio field with no decision about splits: add it to PF_RESCALED (and to "
                         "Portfolio._split, in both engines) or PF_UNCHANGED")
        self.assertEqual(sorted(set(PF_RESCALED) - fields), [], "stale names in PF_RESCALED")

    @unittest.skipUnless(os.path.exists(RUST_SRC), "the engine's Rust source is not here (an installed wheel's run)")
    def test_every_rust_field_is_listed(self):
        """The Rust structs, parsed from their source: every field is classified, and every rescaled one exists."""
        # the scaling block's state is a struct of its own there (design 0036, phase 5)
        broker = set(rust_fields("broker.rs", "Broker")) | set(rust_fields("broker/scaling.rs", "ScaleState"))
        self.assertEqual(sorted(broker - set(RESCALED) - UNCHANGED - RUST_UNCHANGED), [],
                         "a Rust broker field with no decision about splits")
        self.assertEqual(sorted(set(RESCALED) - broker), [], "a rescaled field the Rust broker doesn't have")
        portfolio = set(rust_fields("portfolio.rs", "Portfolio"))
        self.assertEqual(sorted(portfolio - set(PF_RESCALED) - PF_UNCHANGED - PF_RUST_UNCHANGED), [],
                         "a Rust portfolio field with no decision about splits")
        self.assertEqual(sorted(set(PF_RESCALED) - portfolio), [])


if __name__ == "__main__":
    unittest.main()
