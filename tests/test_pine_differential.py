"""Translated Pine strategies against the reference interpreter (design 0033, §9.2, §9.6, §9.7).

``pine_interp`` runs a script once per bar, as Pine does, and fills its orders with its own broker; it shares only the
parser with the importer. The translation must make the same trades, bar for bar and price for price, on both engines,
and hold the same value in every variable on every bar, the warm-up and bars with missing data included."""

import os
import re
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_interp  # noqa: E402
import pine_random  # noqa: E402
import pine_tools as tools  # noqa: E402
from weir import load_state, pine  # noqa: E402
from weir.pine import analysis, emit, importer, ssa, tables  # noqa: E402

N = int(os.environ.get("WEIR_PROPTEST_N", 300)) // 3
CORPUS = {n: s for n, s in tools.corpus().items() if n not in tools.NO_ORACLE}
# a script may be refused for these, and only these: a unit, history inside its own state, a loop over state, state that
# changes in a block guarded by the position
ALLOWED = {"P0102", "P0103", "P0108", "P0109", "P0301"}


def gaps_allowed():
    """The importer without its refusal of an average over a value that can be na (P0109). The oracle computes each
    average as ``weir.ta`` does, na inside the window included, so the rest can still be compared on such scripts;
    ``test_pine_review.py`` tests the refusal."""
    return mock.patch.object(ssa.Program, "gaps", lambda self: [])


def quiet(test):
    def run(*args, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with gaps_allowed():
                return test(*args, **kw)
    return run


def opposite_entries(run) -> bool:
    """Whether a buy and a sell came on one bar: P0905's case, where Weir takes the later one."""
    return any({1, -1} <= {args.get("direction") for kind, args in orders if kind == "entry"} for orders in run.orders)


def differs(source, make, seed, engines=tools.ENGINES, n=250) -> str | None:
    """The first difference in trades between a script and a strategy, on data with and without gaps."""
    for rate in (0.0, 0.03):
        df = tools.bars(n, seed, rate)
        want = pine_interp.run(source, df)
        for engine in engines:
            got = tools.weir_trades(make(), df, engine)
            if got != (want.trades, want.open):
                pairs = [*zip(got[0], want.trades), (got[1], want.open)]
                first = next((p for p in pairs if p[0] != p[1]), (len(got[0]), len(want.trades)))
                return f"{engine}, gaps {rate}: Weir {first[0]}, Pine {first[1]}"
    return None


class Trades(unittest.TestCase):
    @quiet
    def test_the_corpus(self):
        trades = 0
        for name, source in CORPUS.items():
            t = pine.translate(source, name=name)
            free = re.sub(r"(commission_value|slippage)\s*=\s*[\d.]+", r"\1 = 0", source)   # the oracle has no costs
            for seed in range(4):
                with self.subTest(name, seed=seed):
                    self.assertIsNone(differs(free, pine.translate(free).make, seed, n=400))
            trades += len(t.make().backtest(tools.bars(2000, 9)).trades)
        self.assertGreater(trades, 2000)

    @quiet
    def test_random_scripts(self):
        translated = 0
        for seed in range(N):
            source = pine_random.script(seed)
            t = pine.translate(source)
            if not t.ok:
                self.assertLessEqual({d.code for d in t.errors}, ALLOWED, f"seed {seed}\n{t.report()}")
                self.assertNotIn(importer.BROKEN, t.report())
                continue
            translated += 1
            found = differs(source, t.make, seed)
            self.assertIsNone(found, f"seed {seed}: {found}\n{source}\n{t.source}")
        self.assertGreater(translated, 0.7 * N)

    @quiet
    def test_changed_scripts(self):
        """The corpus with operators, names, numbers and lines swapped: scripts nobody designed the importer for."""
        translated = 0
        for seed in range(4 * N):
            source = pine_random.changed(seed, list(CORPUS.values()))
            t = pine.translate(source)
            self.assertNotIn(importer.BROKEN, t.report(), f"seed {seed}\n{source}")
            if not t.ok:
                continue
            try:
                run = pine_interp.run(source, tools.bars(200, seed))
            except NotImplementedError:      # a name that isn't declared, say, in display code
                continue
            if opposite_entries(run):
                self.assertIn("P0905", {d.code for d in t.warnings}, f"seed {seed}")
                continue
            translated += 1
            got = tools.weir_trades(t.make(), tools.bars(200, seed), tools.ENGINES[-1])
            self.assertEqual(got, (run.trades, run.open), f"seed {seed}\n{source}\n{t.source}")
        self.assertGreater(translated, N / 4)


class Values(unittest.TestCase):
    """No skipped bars (§9.2): every variable equals Pine's on every bar, na where Pine has na."""

    def check(self, name, source, seed) -> int:
        t = pine.translate(source)
        if not t.ok:
            return 0
        count = 0
        for rate in (0.0, 0.05):
            df = tools.bars(120, seed, rate)
            want, got = pine_interp.run(source, df).values, tools.weir_values(t, df, tools.ENGINES[-1])
            for k in set(got) & set(want):
                x, y = got[k], np.asarray(want[k], dtype=float)
                same = (x == y) | (np.isnan(x) & np.isnan(y))
                if set(np.unique(y[~np.isnan(y)])) <= {0.0, 1.0}:       # a condition's na reads as false
                    same |= (np.isnan(x) & (y == 0)) | (np.isnan(y) & (x == 0))
                self.assertTrue(same.all(), f"{name}: `{k}` at bar {np.flatnonzero(~same)[:1]}\n{source}\n{t.source}")
                count += 1
        return count

    @quiet
    def test_the_corpus(self):
        self.assertGreater(sum(self.check(n, s, 3) for n, s in CORPUS.items()), 150)

    @quiet
    def test_random_scripts(self):
        self.assertGreater(sum(self.check(i, pine_random.script(i), i) for i in range(1000, 1000 + N)), 5 * N)


class SkippedBars(unittest.TestCase):
    """§3.2.1: a call with history that Pine runs only on some bars is refused, and rightly."""

    @quiet
    def test_a_translated_script_has_none(self):
        refused = stricter = 0
        for seed in range(2 * N):
            source = pine_random.script(seed, conditional=True)
            run = importer._Import(source, "s", analysis.Options(), False)
            t = run.run()
            skipped = {at for d in range(2) for at in pine_interp.run(source, tools.bars(150, seed + d)).skipped}
            if t.ok:
                read = {x.span for s in run.needed.needed for e in ([s.expr] if isinstance(s, analysis.Set) else
                        s.args.values() if isinstance(s, analysis.Order) else []) for x in analysis.walk(e) if x.span}
                self.assertFalse(skipped & {(s.line, s.col) for s in read}, f"seed {seed}\n{source}")
            elif found := {(d.span.line, d.span.col) for d in t.errors if d.code == "P0110"}:
                refused += 1
                stricter += not found <= skipped       # the branch happened to run on every bar of this data
        self.assertGreater(refused, N / 10)
        self.assertLess(stricter, refused / 2)

    @quiet
    def test_reading_every_bar_would_give_other_trades(self):
        """The reason for the refusal: without it, scripts translate to strategies that trade differently."""
        wrong = right = 0
        for call in ("ta.sma(close, 5)", "ta.ema(close, 5)", "ta.highest(high, 4) - 1", "ta.valuewhen(close > open, low, 0)",
                     "close - ta.change(close, 2)"):
            for body in (f"level = open\nif low > low[1]\n    level := {call}",
                         f"level = open\nif low > low[1]\n    level := high\nelse\n    level := {call}",
                         f"level = low > low[1] ? {call} : open", f"level = low > low[1] ? open : {call}",
                         f"level = low > low[1] and close > {call} ? low : high",
                         f"level = low > low[1] or close > {call} ? low : high"):
                source = (f'//@version=6\nstrategy("T")\n{body}\nif close > level\n    strategy.entry("L", strategy.long)\n'
                          'if close < level - 1\n    strategy.close("L")')
                self.assertEqual({d.code for d in pine.translate(source).errors}, {"P0110"}, source)
                with unchecked():
                    t = pine.translate(source)
                self.assertTrue(t.ok, source)
                if any(differs(source, t.make, seed) for seed in range(3)):
                    wrong += 1
                else:
                    right += 1
        self.assertGreater(wrong, 5 * right)


def unchecked():
    """The importer without P0110."""
    def table(self, *args):
        before, self.reason, loops, self.loops = self.reason, None, self.loops, 0
        try:
            return real(self, *args)
        finally:
            self.reason, self.loops = before, loops

    real = analysis.Analyzer.table
    return mock.patch.object(analysis.Analyzer, "table", table)


class PlantedBugs(unittest.TestCase):
    """§9.7: each mistake a translator could make is caught by the comparison above."""

    def sources(self):
        return [*CORPUS.values(), *(pine_random.script(i) for i in range(120))]

    def caught(self, change=None, patches=()) -> None:
        """``change`` edits the output's text; ``patches`` change the importer. Some script must then trade differently."""
        applied = 0
        for i, source in enumerate(self.sources()):
            source = re.sub(r"(commission_value|slippage)\s*=\s*[\d.]+", r"\1 = 0", source)
            good = pine.translate(source)
            if not good.ok:
                continue
            for p in patches:
                p.start()
            try:
                bad = pine.translate(source)
            finally:
                for p in patches:
                    p.stop()
            text = change(bad.source) if change and bad.ok else bad.source
            if text is None or text.split("# Body")[1] == good.source.split("# Body")[1]:
                continue
            applied += 1
            module = {}
            try:
                exec(compile(text, "<planted>", "exec"), module)
                module["make"]()
            except Exception:
                continue
            if differs(source, module["make"], i, tools.ENGINES[-1:]):
                return
        self.fail(f"not caught ({applied} scripts changed)")

    @quiet
    def test_text(self):
        def swapped(s):
            return re.sub(r"entry=where\((.*), -1\.0, where\((.*), 1\.0, 0\.0\)\)", r"entry=where(\2, 1.0, where(\1, -1.0, 0.0))", s)

        policy = {"ignore": "reverse", "reverse": "ignore"}
        for name, change in {
                "a condition read raw inside a step": lambda s: re.sub(r"(when(?:_\d+)?) = known\((.*)\)(  #.*)?$", r"\1 = \2",
                                                                       s, flags=re.M),
                "the mask left off a number that was na": lambda s: re.sub(r"where\(\w+ & on, (\w+), NAN\)", r"\1", s),
                "a `var` set again on each bar": lambda s: re.sub(r"^(\s+)(\w+) = \2_prev\b(.*)$", r"\1\2 = 0.0\3", s,
                                                                  flags=re.M),
                "`known` left off under a `not`": lambda s: s.replace("~known(", "~("),
                "an earlier entry wins the bar": swapped,
                "ignore and reverse swapped": lambda s: re.sub('when_in_position="(.*?)"', lambda m: 'when_in_position="'
                                                               + policy[m.group(1)] + '"', s),
                "from_entry with the other sign": lambda s: re.sub(r"from_entry\((.*)\)", r"from_entry(-(\1))", s),
                "frozen dropped": lambda s: s.replace("frozen=True", "frozen=False"),
                "brackets off on the fill bar": lambda s: s.replace("exits_on_fill_bar=True", "exits_on_fill_bar=False"),
                "history one bar off": lambda s: re.sub(r"lag\((\w+), 1\)", r"lag(\1, 2)", s)}.items():
            with self.subTest(name):
                self.caught(change)

    @quiet
    def test_importer(self):
        def not_negated(self, s, local=frozenset()):
            return [(c, False) for c, _ in real(self, s, local)]

        def now(self, e):
            text = history(self, e)
            x = e.args[0]
            return x.data.name if self.group is not None and x.op == "var" and self.program.depends(x, self.group) else text

        real, history = ssa.Program.conditions, emit.Writer.history
        row = tables.FUNCTIONS["ta.valuewhen"][0]
        latch = tables.Row(row.args, "ffill(where({condition}, {source}, NAN))", row.unit, True, ("ffill", "where"))
        for name, patch in {
                "an else that isn't negated": mock.patch.object(ssa.Program, "conditions", not_negated),
                "a condition read after its variable changed": mock.patch.object(ssa.Program, "unchanged",
                                                                                 lambda *a: True),
                "x[1] of a state variable read as its value now": mock.patch.object(emit.Writer, "history", now),
                "valuewhen that skips na": mock.patch.dict(tables.FUNCTIONS, {"ta.valuewhen": (latch,)}),
                "a call with history taken out of its branch": unchecked()}.items():
            with self.subTest(name):
                if "valuewhen" in name:
                    self.assertIsNone(differs(LATCH, pine.translate(LATCH).make, 1))
                    with patch:
                        text = pine.translate(LATCH).source.replace("SIZE =", 'NAN = float("nan")\nSIZE =', 1)
                    module = {}
                    exec(compile(text, "<planted>", "exec"), module)
                    self.assertIsNotNone(differs(LATCH, module["make"], 1))
                elif "branch" in name:
                    with patch:
                        self.assertTrue(pine.translate(BRANCH).ok)
                        self.assertIsNotNone(differs(BRANCH, pine.translate(BRANCH).make, 1))
                    self.assertEqual({d.code for d in pine.translate(BRANCH).errors}, {"P0110"})
                else:
                    self.caught(None, [patch])

    def test_display_state_is_dropped(self):
        source = CORPUS["trailing_state.pine"]          # `pos` only colours the bars
        good = pine.translate(source).source
        self.assertNotRegex(good.split("# Body")[1], r"\bpos\b")


BRANCH = """//@version=6
strategy("T")
level = open
if close > open
    level := ta.sma(close, 5)
if close > level
    strategy.entry("L", strategy.long)
else
    strategy.close("L")
"""


HOLDS_NA = """//@version=6
strategy("T")
var float held = na
level = close > open ? close : na
if close > high[1] or close < low[1]
    held := close > nz(held[1], open) or close < open ? level : held[1]
if na(held) and not na(held[1])
    strategy.entry("L", strategy.long)
if not na(held)
    strategy.close("L")
"""

LATCH = """//@version=6
strategy("T")
level = ta.valuewhen(close > close[1], close > open ? close : na, 0)
if close > level
    strategy.entry("L", strategy.long)
if close < level or na(level)
    strategy.close("L")
"""


class Guarantees(unittest.TestCase):
    """§9.6: an imported strategy is an ordinary one."""

    @quiet
    def test_live_prefixes_and_snapshots(self):
        df = tools.bars(260, 11, 0.02)
        for name, source in CORPUS.items():
            s = pine.translate(source, name=name).make()
            columns = [c for c in ("open", "high", "low", "close", "volume") if c in dict(s.inputs)]
            runs = {e: s.backtest(df, engine=e).bars for e in tools.ENGINES}
            for engine, whole in runs.items():
                with self.subTest(name, engine=engine):
                    pd.testing.assert_frame_equal(whole, runs["python"], check_exact=True)
                    pd.testing.assert_frame_equal(s.backtest(df.iloc[:150], engine=engine).bars, whole.iloc[:150],
                                                  check_exact=True)
                    noisy = df.copy()
                    noisy.iloc[150:] = noisy.iloc[150:] * 1.7
                    pd.testing.assert_frame_equal(s.backtest(noisy, engine=engine).bars.iloc[:150], whole.iloc[:150],
                                                  check_exact=True)
                    live, rows = s.live(engine=engine), []
                    for i, row in enumerate(df[columns].to_numpy()):
                        if i == 100:
                            live = load_state(s, live.state_bytes(), engine=engine)
                        rows.append(live.update(*row).values)
                    got = pd.DataFrame(rows)[list(whole.columns)]
                    np.testing.assert_array_equal(got.to_numpy(dtype=float), whole.to_numpy(dtype=float))


    @quiet
    def test_na_kept_in_state(self):
        """A variable that is set back to na holds na exactly (§4.3, §14): in a backtest, live, and when the state is
        saved and moved to the other engine after every bar, those on which it holds na included."""
        t = pine.translate(HOLDS_NA)
        self.assertTrue(t.ok, t.report())
        self.assertIn("& on", t.source)
        s, df = t.make(), tools.bars(260, 5, 0.02)
        run = pine_interp.run(HOLDS_NA, df)
        empty = np.isnan(np.asarray(run.values["held"], dtype=float))
        self.assertTrue(30 < empty[20:].sum() < 210, empty.sum())
        self.assertGreater(len(run.trades), 5)
        whole = {e: s.backtest(df, engine=e).bars for e in tools.ENGINES}
        for engine in tools.ENGINES:
            np.testing.assert_array_equal(tools.weir_values(t, df, engine)["held"], run.values["held"])
            self.assertEqual(tools.weir_trades(s, df, engine), (run.trades, run.open))
            pd.testing.assert_frame_equal(whole[engine], whole["python"], check_exact=True)
        columns = [c for c in ("open", "high", "low", "close", "volume") if c in dict(s.inputs)]
        live, rows = s.live(engine=tools.ENGINES[0]), []
        for i, row in enumerate(df[columns].to_numpy()):
            rows.append(live.update(*row).values)
            live = load_state(s, live.state_bytes(), engine=tools.ENGINES[(i + 1) % len(tools.ENGINES)])
        got = pd.DataFrame(rows)[list(whole["python"].columns)]
        np.testing.assert_array_equal(got.to_numpy(dtype=float), whole["python"].to_numpy(dtype=float))


class Clock(unittest.TestCase):
    """The calendar's fields count as Pine's do: Sunday is 1."""

    @quiet
    def test_fields(self):
        times = pd.date_range("2024-03-07 22:00", periods=400, freq="45min", tz="UTC")
        local = times.tz_convert("America/New_York")
        want = {"dayofweek": (local.day_of_week + 1) % 7 + 1, "hour": local.hour, "minute": local.minute,
                "dayofmonth": local.day, "month": local.month, "year": local.year}
        self.assertEqual({1, 7}, {1, 7} & set(want["dayofweek"]))
        df = tools.bars(400, 1).set_index(times)
        for field, values in want.items():
            for v in sorted(set(values))[:7]:
                t = pine.translate(f'//@version=6\nstrategy("T")\nif {field} == {v}\n    strategy.entry("L", strategy.long)\n'
                                   'else\n    strategy.close("L")', tz="America/New_York")
                for engine in tools.ENGINES:
                    held = \
                        t.make().backtest(df, t=times, engine=engine).bars["position"].to_numpy()
                    np.testing.assert_array_equal(held[1:] != 0, (np.asarray(values) == v)[:-1], f"{field} {v}")


if __name__ == "__main__":
    unittest.main()
