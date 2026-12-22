"""The lookahead replay-check case study (case-studies/lookahead-replay/), on its own synthetic data.

- replay_check.py, the general check, on small pipelines with known answers: an honest one passes; reading the
  next row, a whole-history average and a centred window are caught, at the rows they should be; a pipeline that
  doesn't repeat itself is reported as such and nothing else is run; a leak that never moves the decision shows in
  the input; and shuffling the future instead of redrawing it misses the whole-history average, as its docstring
  says.
- pipeline.py: the clock bug leaks exactly 5 hours at 19:00-23:00 local and the fix none; the check catches the
  bug only for late-evening cutoffs and passes the fix; the ready-made leaky column passes the check (the case it
  can't see); and Weir refuses the three leaks written inside a rule.
- study.py's report equals results.txt and its website data equals site/data.js, so the committed numbers are the
  ones the code prints.
- The README's python blocks run, and print what the README says they print.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "lookahead-replay")
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, STUDY)

import lookahead_replay_compat  # noqa: E402
import pipeline as P  # noqa: E402
import replay_check as R  # noqa: E402

lookahead_replay_compat.install(P)  # pandas before 3 only: see there


def walk(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"price": 100 + np.cumsum(rng.normal(0, 1, n))})


class TheCheck(unittest.TestCase):
    def setUp(self):
        self.data = walk()
        self.cuts = R.random_cutoffs(len(self.data), 20, seed=1)

    def test_an_honest_pipeline_passes(self):
        rep = R.check(lambda d: d.price - d.price.rolling(10).mean(), self.data, self.cuts)
        self.assertTrue(rep.deterministic)
        self.assertTrue(rep.passed)
        self.assertEqual(len(rep.results), 20)
        self.assertIn("evidence, not proof", rep.summary())

    def test_reading_the_next_row_is_caught_at_the_cutoff(self):
        rep = R.check(lambda d: d.price.shift(-1) - d.price, self.data, self.cuts)
        self.assertEqual(len(rep.failures), 20)
        for r in rep.results:
            self.assertEqual(r.first, r.cutoff)  # only the cutoff's own row saw the next one
            self.assertEqual(r.changes[0].rows, 1)

    def test_a_whole_history_average_reaches_back_to_the_start(self):
        rep = R.check(lambda d: d.price - d.price.mean(), self.data, self.cuts)
        self.assertEqual(len(rep.failures), 20)
        self.assertTrue(all(r.first == 0 for r in rep.results))

    def test_shuffling_the_future_misses_most_whole_history_averages(self):
        rep = R.check(lambda d: d.price - d.price.mean(), self.data, self.cuts, change_future=R.shuffle_future)
        self.assertLess(len(rep.failures), 20)  # only float rounding differences, if any

    def test_a_centred_window_reaches_back_half_its_width(self):
        rep = R.check(lambda d: d.price.rolling(11, center=True).mean(), self.data, self.cuts)
        self.assertEqual(len(rep.failures), 20)
        self.assertTrue(all(r.cutoff - r.first == 4 for r in rep.results))  # rows up to 5 ahead: cutoff-4 onward

    def test_a_pipeline_that_does_not_repeat_stops_the_check(self):
        calls = []

        def drifting(d):
            calls.append(1)
            return d.price * (1 + 1e-12 * len(calls))

        rep = R.check(drifting, self.data, self.cuts)
        self.assertFalse(rep.deterministic)
        self.assertFalse(rep.passed)
        self.assertEqual(rep.results, ())
        self.assertEqual(len(calls), 2)
        self.assertIn("NOT repeatable", rep.summary())

    def test_a_leak_that_never_moves_the_decision_shows_in_the_input(self):
        def capped(d):
            leak = d.price.shift(-1) - d.price
            return pd.DataFrame({"input": leak, "decision": np.clip(leak * 0 + 5, -1, 1)})

        self.assertTrue(R.check(capped, self.data, self.cuts, columns=["decision"]).passed)
        rep = R.check(capped, self.data, self.cuts)
        self.assertEqual({c.column for r in rep.failures for c in r.changes}, {"input"})

    def test_reports_are_reproducible(self):
        run = lambda d: d.price - d.price.mean()  # noqa: E731
        self.assertEqual(R.check(run, self.data, self.cuts, seed=3), R.check(run, self.data, self.cuts, seed=3))

    def test_same_counts_missing_values_as_equal(self):
        self.assertEqual(list(R.same([1.0, np.nan, 2.0], [1.0, np.nan, 3.0])), [True, True, False])
        nat = np.array(["2024-01-01", "NaT"], dtype="datetime64[ns]")
        self.assertEqual(list(R.same(nat, nat)), [True, True])

    def test_bad_cutoffs_and_seeds_are_refused(self):
        run = lambda d: d.price  # noqa: E731
        with self.assertRaises(ValueError):
            R.check(run, self.data, [len(self.data) - 1])
        with self.assertRaises(ValueError):
            R.check(run, self.data, [10, 20], seeds=[1])


class ThePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = P.make_prices(P.DESIGN_SEED)
        cls.flawed = P.run_pipeline(cls.prices, P.known_at_flawed)
        cls.fixed = P.run_pipeline(cls.prices, P.known_at_fixed)

    def check(self, run, cutoffs, data=None, change=P.change_the_future):
        return R.check(run, self.prices if data is None else data, cutoffs, change_future=change,
                       seeds=[9 + i for i in range(len(cutoffs))])

    def cutoffs_at(self, hours, day=100):
        return [i for i in range(day * 24, day * 24 + 24) if self.prices.index[i].hour in hours]

    def test_the_clock_bug_leaks_five_hours_every_evening(self):
        ahead = P.hours_ahead(self.flawed)
        leaky = ahead > 0
        self.assertEqual(int(ahead.max()), 5)
        self.assertEqual(sorted(set(self.prices.index.hour[leaky])), [19, 20, 21, 22, 23])
        self.assertEqual(int(leaky.sum()), 5 * 730)
        self.assertEqual(int((P.hours_ahead(self.fixed) > 0).sum()), 0)

    def test_the_check_catches_the_bug_only_in_the_evening(self):
        run = lambda p: P.run_pipeline(p, P.known_at_flawed)  # noqa: E731
        evening = self.check(run, self.cutoffs_at([19, 20, 21, 22, 23]))
        morning = self.check(run, self.cutoffs_at([3, 9, 14]))
        self.assertEqual(len(evening.failures), 5)
        self.assertTrue(all({c.column for c in r.changes} >= {"daily_trend"} for r in evening.failures))
        self.assertTrue(morning.passed)

    def test_the_fix_passes(self):
        run = lambda p: P.run_pipeline(p, P.known_at_fixed)  # noqa: E731
        self.assertTrue(self.check(run, self.cutoffs_at(range(24))).passed)

    def test_the_two_planted_input_bugs_are_caught(self):
        for bug in ("whole_history", "centred"):
            run = lambda p, bug=bug: P.run_pipeline(p, P.known_at_fixed, bug)  # noqa: E731
            with self.subTest(bug=bug):
                self.assertEqual(len(self.check(run, self.cutoffs_at([3, 15])).failures), 2)

    def test_a_leaky_column_delivered_ready_made_passes_the_check(self):
        data = P.deliver(self.prices)

        def change(d, cutoff, rng):
            out = d.copy()
            out["price"] = P.change_the_future(d["price"], cutoff, rng)
            out["daily_trend"] = R.resample_future(d["daily_trend"], cutoff, rng).to_numpy()
            return out

        rep = self.check(P.run_delivered, self.cutoffs_at([19, 20, 21, 22, 23]), data=data, change=change)
        self.assertTrue(rep.passed)  # the check can't see it ...
        self.assertGreater(P.backtest(P.run_delivered(data))[0], 1.5)  # ... though it leaks as much as the clock bug

    def test_weir_refuses_the_leaks_written_inside_a_rule(self):
        found = {k: re.search(r"error\[(W\d+)\]", v).group(1) for k, v in P.compile_attempts().items()}
        self.assertEqual(found, {"peeks": "W0101", "whole_history": "W0102", "centred": "W0104"})


class TheCommittedResults(unittest.TestCase):
    def test_the_report_and_the_website_data_are_what_the_code_prints(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = os.path.join(tmp, "data.js")
            res = subprocess.run([sys.executable, lookahead_replay_compat.__file__, "study.py", "--no-figure", "--site", site],
                                 cwd=STUDY,
                                 capture_output=True, text=True, encoding="utf-8", timeout=900)
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(os.path.join(STUDY, "results.txt"), encoding="utf-8") as f:
                self.assertEqual(res.stdout, f.read(), "results.txt is stale: run `python study.py` again")
            with open(site, encoding="utf-8") as a, open(os.path.join(STUDY, "site", "data.js"), encoding="utf-8") as b:
                self.assertEqual(a.read(), b.read(), "site/data.js is stale: run `python study.py` again")


def readme_blocks():
    """(language, text) for each fenced block of the case study's README."""
    with open(os.path.join(STUDY, "README.md"), encoding="utf-8") as f:
        text = f.read()
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^```(\w*)\n(.*?)^```", text, re.M | re.S)]


class TheReadme(unittest.TestCase):
    def test_its_python_blocks_run_and_print_what_it_shows(self):
        blocks = readme_blocks()
        ran = 0
        for i, (lang, text) in enumerate(blocks):
            if lang != "python":
                continue
            res = subprocess.run([sys.executable, "-c", text], cwd=STUDY, capture_output=True, text=True,
                                 encoding="utf-8", timeout=300,
                                 env=dict(os.environ, PYTHONPATH=os.pathsep.join([STUDY, os.path.join(STUDY, "..", "..", "python")])))
            with self.subTest(block=i):
                self.assertEqual(res.returncode, 0, res.stderr)
                if i + 1 < len(blocks) and blocks[i + 1][0] == "text":
                    self.assertEqual(res.stdout.strip(), blocks[i + 1][1].strip())
            ran += 1
        self.assertGreater(ran, 0)

    def test_its_example_is_example_py(self):
        with open(os.path.join(STUDY, "example.py"), encoding="utf-8") as f:
            example = f.read().split('"""', 2)[2].strip()
        self.assertIn(example, [text.strip() for lang, text in readme_blocks() if lang == "python"])


if __name__ == "__main__":
    unittest.main()
