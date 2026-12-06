"""The examples and the getting-started guide still run.

Every script in ``examples/`` runs in a subprocess and must succeed (except
``mistakes.py``, which must fail to compile with 5 errors). Every ```python
block in ``docs/getting-started.md`` is joined, in order, into one script that
must run, and every ```text block in the guide (the output it shows) must
appear in that script's output, ignoring file names and line numbers.

``save_and_run.py`` builds ``weir-run`` with cargo when cargo is available and
checks Rust's output against Python's; without cargo it prints the commands and
skips that part, which is also tested.

The tests skip when ``examples/`` and ``docs/`` aren't present, e.g. when
``scripts/run_installed_tests.py`` runs the suite against an installed wheel.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXAMPLES = os.path.join(ROOT, "examples")
GUIDE = os.path.join(ROOT, "docs", "getting-started.md")
TIMEOUT = 300  # seconds; each script takes about one, plus a cargo build on first use

# Scripts that only support the others (no output of their own to check).
HELPERS = {"svgplot.py"}


def env(**extra):
    e = dict(os.environ, **extra)
    e["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(ROOT, "python"), os.environ.get("PYTHONPATH")]))
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def run(args, cwd, **extra_env):
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env(**extra_env), capture_output=True,
                          text=True, encoding="utf-8", timeout=TIMEOUT)


def has_cargo() -> bool:
    return bool(shutil.which("cargo") or shutil.which("cargo", path=os.path.expanduser("~/.cargo/bin")))


def fenced_blocks(markdown: str):
    """(language, first line number, code) for each fenced block, in order."""
    blocks, lang, start, lines = [], None, 0, []
    for n, line in enumerate(markdown.splitlines(), 1):
        if lang is None and line.startswith("```"):
            lang, start, lines = line[3:].strip(), n + 1, []
        elif lang is not None and line.strip() == "```":
            blocks.append((lang, start, "\n".join(lines) + "\n"))
            lang = None
        elif lang is not None:
            lines.append(line)
    if lang is not None:
        raise ValueError(f"unclosed ``` block starting at line {start - 1}")
    return blocks


# An error report's location lines depend on the file and line it was run from.
LOCATION = re.compile(r"^(-->|\d+ \|)")


@unittest.skipUnless(os.path.isdir(EXAMPLES) and os.path.exists(GUIDE), "examples/ and docs/ are not here")
class Examples(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="weir-examples-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def check(self, res, name):
        self.assertEqual(res.returncode, 0, f"{name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")

    def test_every_example_is_tested(self):
        scripts = {f for f in os.listdir(EXAMPLES) if f.endswith(".py")} - HELPERS
        tested = {"quickstart.py", "demo.py", "mistakes.py", "cross_sectional.py", "save_and_run.py",
                  "panel_momentum.py", "daily_filter.py", "daily_portfolio.py"}
        self.assertEqual(scripts, tested, "add a test for each new example")

    def test_quickstart(self):
        res = run([os.path.join(EXAMPLES, "quickstart.py")], self.tmp)
        self.check(res, "quickstart.py")
        self.assertIn("identical: True", res.stdout)

    def test_demo(self):
        # --out keeps the charts away from docs/, so the repository's charts stay as committed.
        out = os.path.join(self.tmp, "charts")
        res = run([os.path.join(EXAMPLES, "demo.py"), "--out", out], self.tmp)
        self.check(res, "demo.py")
        self.assertEqual(sorted(os.listdir(out)), ["demo_lookahead.svg", "demo_parity.svg", "demo_speed.svg"])
        self.assertIn(f"to {out}", res.stdout)

    def test_mistakes_fails_to_compile(self):
        res = run([os.path.join(EXAMPLES, "mistakes.py")], self.tmp)
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("weir: signal failed to compile (5 errors)", res.stderr)
        for code in ("W0101", "W0102", "W0201", "W0202", "W0203"):
            self.assertIn(f"error[{code}]", res.stderr)

    def test_cross_sectional(self):
        res = run([os.path.join(EXAMPLES, "cross_sectional.py")], self.tmp)
        self.check(res, "cross_sectional.py")
        self.assertRegex(res.stdout, r"panel: [\d,]+ rows, 40 instruments, [1-9]\d* delisted")
        self.assertIn("last day's picks:", res.stdout)

    def test_cross_sectional_on_the_reference_engine(self):
        res = run([os.path.join(EXAMPLES, "cross_sectional.py")], self.tmp, WEIR_ENGINE="python")
        self.check(res, "cross_sectional.py (WEIR_ENGINE=python)")
        self.assertEqual(res.stdout, run([os.path.join(EXAMPLES, "cross_sectional.py")], self.tmp).stdout)

    def test_panel_momentum(self):
        res = run([os.path.join(EXAMPLES, "panel_momentum.py")], self.tmp)
        self.check(res, "panel_momentum.py")
        self.assertRegex(res.stdout, r"<weir panel result top_momentum: 12 instruments, \d+ trades")
        self.assertRegex(res.stdout, r"closed at a delisting: \['COIN\d\d'")
        # the reference engine prints the same thing
        ref = run([os.path.join(EXAMPLES, "panel_momentum.py")], self.tmp, WEIR_ENGINE="python")
        self.check(ref, "panel_momentum.py (WEIR_ENGINE=python)")
        self.assertEqual(ref.stdout, res.stdout)

    def test_daily_filter(self):
        # design 0018, phase 4: a daily momentum filter on hourly bars, ranked among the coins that are `fresh`
        res = run([os.path.join(EXAMPLES, "daily_filter.py")], self.tmp)
        self.check(res, "daily_filter.py")
        self.assertRegex(res.stdout, r"<weir panel result daily_leaders: 6 instruments, \d+ trades")
        stale = re.search(r"with a stale daily value: (\d+), left out by among=day.fresh", res.stdout)
        self.assertIsNotNone(stale, res.stdout)
        self.assertGreater(int(stale.group(1)), 0)     # the outage leaves one coin stale for a day
        ref = run([os.path.join(EXAMPLES, "daily_filter.py")], self.tmp, WEIR_ENGINE="python")
        self.check(ref, "daily_filter.py (WEIR_ENGINE=python)")
        self.assertEqual(ref.stdout, res.stdout)

    def test_daily_portfolio(self):
        res = run([os.path.join(EXAMPLES, "daily_portfolio.py")], self.tmp)
        self.check(res, "daily_portfolio.py")
        self.assertRegex(res.stdout, r"<weir portfolio result daily_rotation: 6 instruments, \d+ fills")
        late = re.search(r"fills: \d+ on \d+ days, (\d+) of them after a late coin's day", res.stdout)
        self.assertIsNotNone(late, res.stdout)
        self.assertGreater(int(late.group(1)), 0)       # a 00:00 bar that completes a late coin's day rebalances
        ref = run([os.path.join(EXAMPLES, "daily_portfolio.py")], self.tmp, WEIR_ENGINE="python")
        self.check(ref, "daily_portfolio.py (WEIR_ENGINE=python)")
        self.assertEqual(ref.stdout, res.stdout)

    def test_save_and_run(self):
        res = run([os.path.join(EXAMPLES, "save_and_run.py")], self.tmp)
        self.check(res, "save_and_run.py")
        self.assertIn("weir-ir 7", res.stdout)
        if not has_cargo():
            self.assertIn("the Rust part is skipped", res.stdout)
            self.skipTest("cargo is not available, so weir-run was not built")
        self.assertIn("identical bits: True", res.stdout)
        self.assertIn("input 1 t Time time", res.stdout)

    def test_save_and_run_without_cargo(self):
        python_dir = os.path.dirname(sys.executable)
        res = run([os.path.join(EXAMPLES, "save_and_run.py")], self.tmp, PATH=python_dir, HOME=self.tmp,
                  USERPROFILE=self.tmp)
        self.check(res, "save_and_run.py without cargo")
        self.assertIn("the Rust part is skipped", res.stdout)
        self.assertIn("weir-run DIR/mean_rev.weir-ir DIR/data.cols".replace("/", os.sep), res.stdout)

    def test_getting_started_guide(self):
        with open(GUIDE, encoding="utf-8") as f:
            blocks = fenced_blocks(f.read())
        code = [(line, text) for lang, line, text in blocks if lang == "python"]
        outputs = [(line, text) for lang, line, text in blocks if lang == "text"]
        self.assertGreater(len(code), 5)
        script = "".join(f"# --- docs/getting-started.md, block at line {line}\n{text}\n" for line, text in code)
        for line, text in code:
            compile(text, f"getting-started.md:{line}", "exec")  # each block is valid Python on its own
        path = os.path.join(self.tmp, "getting_started.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        res = run([path], self.tmp)
        self.check(res, "the getting-started guide")

        printed = {line.strip() for line in res.stdout.splitlines()}
        for line, text in outputs:
            for shown in text.splitlines():
                shown = shown.strip()
                if shown and not LOCATION.match(shown):
                    self.assertTrue(shown in printed, f"docs/getting-started.md:{line} shows {shown!r}, "
                                                      f"which the code no longer prints")


if __name__ == "__main__":
    unittest.main()
