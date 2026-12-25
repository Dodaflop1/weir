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

import numpy as np
import pandas as pd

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


OPEN_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


def fenced_blocks(markdown: str):
    """(language, first line number, code) for each fenced block, in order.

    A fence may be indented (a block inside a list item): the block's lines
    lose that indent. A block closes at a fence of the same character, at
    least as long, with nothing after it; anything inside, other fences
    included, is the block's text.
    """
    blocks, fence, start, lines, indent = [], None, 0, [], ""
    for n, line in enumerate(markdown.splitlines(), 1):
        if fence is None:
            m = OPEN_FENCE.match(line)
            if m and not (m[2][0] == "`" and "`" in m[3]):
                indent, fence, start, lines = m[1], m[2], n + 1, []
                lang = m[3].strip()
        elif line.strip().startswith(fence[0] * len(fence)) and line.strip().strip(fence[0]) == "":
            blocks.append((lang, start, "\n".join(lines) + "\n"))
            fence = None
        else:
            lines.append(line[len(indent):] if line.startswith(indent) else line.lstrip())
    if fence is not None:
        raise ValueError(f"unclosed {fence} block starting at line {start - 1}")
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
                  "panel_momentum.py", "daily_filter.py", "daily_portfolio.py", "funding_filter.py",
                  "earnings_drift.py", "vix_regime.py"}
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

    def test_cross_sectional_on_a_slow_machine(self):
        """Its 2-second deadline is on the feed's clock. A machine on which a minute passes between two readings of
        its own clock prints the same: every day complete, no late tick."""
        slow = ("import runpy, sys, time\n"
                "real, reads = time.monotonic, [0]\n"
                "def monotonic():\n"
                "    reads[0] += 1\n"
                "    return real() + 60.0 * reads[0]\n"
                "time.monotonic = monotonic\n"
                "runpy.run_path(sys.argv[1], run_name='__main__')\n")
        path = os.path.join(EXAMPLES, "cross_sectional.py")
        res = run(["-c", slow, path], self.tmp)
        self.check(res, "cross_sectional.py (slow clock)")
        self.assertIn("500 days closed {'complete': 500}, 0 late ticks", res.stdout)
        self.assertEqual(res.stdout, run([path], self.tmp).stdout)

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

    # design 0023, phase 4 (§7): each validation shows the naive join beside Weir's, with the numbers
    @staticmethod
    def sharpes(stdout):
        """{label: Sharpe} from an example's table rows ("  label   +1.23 (+0.1 to +2.3) ...")."""
        return {m.group(1).strip(): float(m.group(2))
                for m in re.finditer(r"^  (\S.*?)\s+([+-]\d+\.\d\d) \([+-]", stdout, re.M)}

    def test_funding_filter(self):
        res = run([os.path.join(EXAMPLES, "funding_filter.py")], self.tmp)
        self.check(res, "funding_filter.py")
        sr = self.sharpes(res.stdout)
        self.assertGreater(sr["naive: labelled by the period it covers"],
                           sr["Weir: visible from its known_at"] + 1.0, res.stdout)
        self.assertIn("equals weir.margin.funding_per_bar on every bar: True", res.stdout)
        self.assertRegex(res.stdout, r"known \S+ 08:00:00\.000: visible on the 07:00 bar, decided at its end, 08:00")
        self.assertRegex(res.stdout, r"known \S+ \d\d:00:00\.0\d\d: visible on the (\d\d):00 bar, decided at its end")

    def test_funding_filter_reads_binance_files(self):
        """--data reads Binance's monthly archive format (written here from the synthetic data, no network) and
        gives the synthetic run's numbers."""
        import importlib.util
        import zipfile
        spec = importlib.util.spec_from_file_location("funding_filter_example", os.path.join(EXAMPLES, "funding_filter.py"))
        ex = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex)
        bars, st = ex.synthetic()
        ms = lambda idx: (idx.as_unit("us").asi8 // 1000)  # noqa: E731
        data = os.path.join(self.tmp, "um")
        os.makedirs(data)
        for month, b in bars.groupby(bars.index.strftime("%Y-%m")):
            k = b.reset_index(drop=True).assign(open_time=ms(b.index))[["open_time", "open", "high", "low", "close"]]
            for kind, frame in (("1h", k), ("markPrice-1h", None)):
                if frame is None:
                    s = st[st["known_at"].dt.strftime("%Y-%m") == month]
                    frame = pd.DataFrame({"open_time": ms(pd.DatetimeIndex(s["known_at"]).floor("h")), "open": s["mark"]})
                with zipfile.ZipFile(os.path.join(data, f"BTCUSDT-{kind}-{month}.zip"), "w") as z:
                    z.writestr("x.csv", frame.to_csv(index=False))
            s = st[st["known_at"].dt.strftime("%Y-%m") == month]
            f = pd.DataFrame({"calc_time": ms(pd.DatetimeIndex(s["known_at"])), "funding_interval_hours": 8,
                              "last_funding_rate": s["rate"]})
            with zipfile.ZipFile(os.path.join(data, f"BTCUSDT-fundingRate-{month}.zip"), "w") as z:
                z.writestr("x.csv", f.to_csv(index=False))
        real = run([os.path.join(EXAMPLES, "funding_filter.py"), "--data", data], self.tmp)
        self.check(real, "funding_filter.py --data")
        synth = run([os.path.join(EXAMPLES, "funding_filter.py")], self.tmp)
        self.assertEqual(real.stdout.replace("BTCUSDT", "synthetic perpetual"), synth.stdout)

    def test_earnings_drift(self):
        res = run([os.path.join(EXAMPLES, "earnings_drift.py")], self.tmp)
        self.check(res, "earnings_drift.py")
        sr = self.sharpes(res.stdout)
        weir = sr["Weir: visible from its known_at"]
        self.assertGreater(sr["naive: joined on the period's end"], weir + 0.5, res.stdout)
        self.assertGreater(sr["naive: a date read as 00:00"], weir, res.stdout)
        self.assertIn("equals the pandas join on each row's 16:00 close, bit for bit: True", res.stdout)
        self.assertRegex(res.stdout, r"after the close \((\w{3}) [\d-]+ 16:05\) is visible on the \w{3} [\d-]+ row")
        self.assertRegex(res.stdout, r"before the open \(\w{3} ([\d-]+) 08:00\) is visible on the \w{3} \1 row")
        self.assertIn("the same table with its dates as pandas midnights: refused (every one of its", res.stdout)

    def test_vix_regime(self):
        res = run([os.path.join(EXAMPLES, "vix_regime.py")], self.tmp)
        self.check(res, "vix_regime.py")
        sr = self.sharpes(res.stdout)
        right = sr['Weir, dates="end", tz="America/New_York"']
        self.assertEqual(right, sr["Weir, stamped 16:15 New York"])
        self.assertIn('dates="end" and 16:15 stamps give the same bars: True', res.stdout)
        self.assertGreater(sr["Weir, stamped 16:00 (a wrong stamp)"], right + 0.2, res.stdout)
        self.assertEqual(sr["Weir, midnights forced (real_midnights=True)"], sr["Weir, stamped 16:00 (a wrong stamp)"])
        self.assertIn("dates left as pandas midnights are refused: every one of its 2520 times is at midnight",
                      res.stdout)
        self.assertGreater(sr["pandas, the same day's VIX from its open"], 3.0, res.stdout)
        self.assertGreater(sr["pandas, close to close with signal.shift(1)"], right + 0.2, res.stdout)
        self.assertIn("the VIX of Wed 2015-01-14 is visible on the Thu 2015-01-15 row (it ends 16:00); a trade on it "
                      "fills at the open of Fri 2015-01-16", res.stdout)
        self.assertIn("the VIX of Fri 2015-01-09 is visible on the Mon 2015-01-12 row (it ends 16:00); a trade on it "
                      "fills at the open of Tue 2015-01-13", res.stdout)

    def test_vix_regime_reads_a_cboe_file(self):
        try:
            import exchange_calendars as xc
        except ImportError:
            self.skipTest("--csv uses calendar=\"XNYS\", which needs exchange_calendars")
        days = xc.get_calendar("XNYS").sessions_in_range("2023-11-01", "2023-12-29")  # Thanksgiving, a half day
        rng = np.random.default_rng(0)
        c = 400.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(days))))
        pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Open": c, "High": c * 1.01, "Low": c * 0.99,
                      "Close": c * 1.001}).to_csv(os.path.join(self.tmp, "spy.csv"), index=False)
        v = (20.0 * np.exp(np.cumsum(0.05 * rng.standard_normal(len(days))))).round(2)
        pd.DataFrame({"DATE": days.strftime("%m/%d/%Y"), "OPEN": v, "HIGH": v, "LOW": v, "CLOSE": v}).to_csv(
            os.path.join(self.tmp, "VIX_History.csv"), index=False)
        res = run([os.path.join(EXAMPLES, "vix_regime.py"), "--csv", "VIX_History.csv", "--bars", "spy.csv"], self.tmp)
        self.check(res, "vix_regime.py --csv")
        self.assertIn(f"Cboe VIX: {len(days)} sessions", res.stdout)
        self.assertIn('dates="end" and 16:15 stamps give the same bars: True', res.stdout)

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
