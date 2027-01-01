"""The docs site (design 0035, phases 1 and 2).

The site shows the README by sections and the case studies' READMEs whole,
without copying them, and rewrites their links (``docs/_ext/repo_links.py``).
These tests check the text functions without Sphinx, check that the site's
pages show every line of the README exactly once, and, when Sphinx, MyST and
the theme are installed (the docs workflow installs ``docs/requirements.txt``),
build a small site to check the extension inside Sphinx.

Phase 2 adds three things. **Every page's examples run** (§3.4, D6): each
document's ```python blocks, joined in order after the document's setup
prelude (``PRELUDE``), make one script that must run, on the Python engine and
on the Rust engine; each ```text block directly after a python block must
appear in its output. Blocks that can't run are in ``SKIP``, by file and a hash
of the block, with the reason; blocks that need an optional package are in
``NEEDS`` and are left out when it isn't installed. Running the scripts takes a
while, so it happens only with ``WEIR_DOC_EXAMPLES=1`` (the docs workflow's
"Doc examples" job); the lists are checked against the documents every time.
**The generated reference** (``docs/_ext/weir_reference.py``): its groups, its
examples, and every diagnostic example producing exactly its code on both
engines. **The tutorial** is ``docs/getting-started.md`` shown by chapters,
every line on exactly one page.

The tests skip when ``docs/`` isn't present, e.g. when
``scripts/run_installed_tests.py`` runs the suite against an installed wheel.
"""

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SITE = os.path.join(ROOT, "docs")
EXT = os.path.join(SITE, "_ext")

if os.path.exists(os.path.join(EXT, "repo_links.py")):
    sys.path.insert(0, EXT)
    import repo_links as rl
else:
    rl = None

if os.path.exists(os.path.join(EXT, "weir_reference.py")):
    import weir_reference as wr
else:
    wr = None

try:
    from test_examples import LOCATION, fenced_blocks
except ImportError:  # run as a file from elsewhere
    sys.path.insert(0, HERE)
    from test_examples import LOCATION, fenced_blocks

HAVE_SPHINX = all(importlib.util.find_spec(m) for m in ("sphinx", "myst_parser", "pydata_sphinx_theme"))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(text).lstrip("\n"))


DOC = """\
# Title

intro

## One

```python
# not a heading
x = 1
```

### One, sub

## Two
~~~text
```
## still code
~~~
end
"""


@unittest.skipIf(rl is None, "docs/ is not here")
class Text(unittest.TestCase):
    def test_code_blocks_are_not_headings(self):
        lines = DOC.split("\n")
        self.assertEqual([(lvl, t) for _, lvl, t in rl.headings(lines)],
                         [(1, "Title"), (2, "One"), (3, "One, sub"), (2, "Two")])
        # a ``` line inside a ~~~ block does not close it
        self.assertTrue(rl.code_mask(lines)[lines.index("## still code")])

    def test_fences(self):
        lines = ["````markdown", "```{include} x.md", "```", "````", "text", "```", "unclosed"]
        self.assertEqual(rl.fences(lines), [(0, 3), (5, 6)])   # the inner ``` neither opens nor closes

    def test_slugs_are_githubs(self):
        cases = [
            ("Recursive state: `scan`", "recursive-state-scan"),
            ("9. Many instruments", "9-many-instruments"),
            ("See [the docs](docs/rust.md) and _this_", "see-the-docs-and-this"),
            ("Using `rolling_mean` and *more*", "using-rolling_mean-and-more"),
            ("A ![logo](x.svg) <em>title</em>", "a--title"),
        ]
        for heading, slug in cases:
            with self.subTest(heading=heading):
                self.assertEqual(rl.github_slug(rl.heading_text(heading)), slug)

    def test_repeated_headings_are_numbered(self):
        lines = ["# A", "## Notes", "## B", "### Notes", "```", "## Notes", "```", "#### Notes"]
        self.assertEqual(rl.heading_slugs(lines), {0: "a", 1: "notes", 2: "b", 3: "notes-1", 7: "notes-2"})

    def test_repeated_headings_skip_taken_anchors(self):
        cases = [
            (["# Usage", "# Usage 1", "# Usage"], ["usage", "usage-1", "usage-2"]),
            (["# Usage-1", "# Usage", "# Usage"], ["usage-1", "usage", "usage-2"]),
            (["# Usage", "# Usage", "# Usage-1"], ["usage", "usage-1", "usage-1-1"]),
            (["# Usage", "# Usage", "# Usage"], ["usage", "usage-1", "usage-2"]),
        ]
        for lines, slugs in cases:
            with self.subTest(lines=lines):
                self.assertEqual(rl.heading_slugs(lines), dict(enumerate(slugs)))

    def test_section_runs_to_the_next_heading_at_its_level(self):
        start, part = rl.readme_section(DOC.split("\n"), "One")
        self.assertEqual(start, 4)
        self.assertEqual(part[0], "# One")
        self.assertIn("## One, sub", part)        # moved up with it
        self.assertIn("# not a heading", part)    # code is not touched
        self.assertNotIn("## Two", part)
        self.assertNotIn("# Two", part)

    def test_section_end_before_and_level(self):
        start, part = rl.readme_section(DOC.split("\n"), "Title", end_before="Two", level=2)
        self.assertEqual((start, part[0]), (0, "## Title"))
        self.assertIn("### One", part)
        self.assertIn("#### One, sub", part)
        self.assertNotIn("Two", "\n".join(part))

    def test_a_missing_heading_is_named(self):
        with self.assertRaisesRegex(ValueError, "0 headings 'Three'"):
            rl.readme_section(DOC.split("\n"), "Three")
        with self.assertRaisesRegex(ValueError, "no heading 'Gone' after 'One'"):
            rl.readme_section(DOC.split("\n"), "One", end_before="Gone")
        with self.assertRaisesRegex(ValueError, "would move to level 7"):
            rl.readme_section(DOC.split("\n"), "One", level=6)
        with self.assertRaisesRegex(ValueError, "^other.md has 0 headings"):
            rl.readme_section(DOC.split("\n"), "Three", name="other.md")


@unittest.skipIf(rl is None, "docs/ is not here")
class Links(unittest.TestCase):
    """Links.target and Links.rewrite against a small repository in a temporary directory."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="weir-docs-")
        for path in ("README.md", "case/README.md", "case/study.py", "docs/guide.md", "docs/chart.svg",
                     "docs/design/a.md", "docs/_ext/ext.py", "src/lib.py", "other/x.txt"):
            write(os.path.join(self.root, path), "x\n")
        self.links = rl.Links(self.root, "docs", {"README.md", "case/README.md"}, "abc123")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_targets(self):
        t = self.links.target
        cases = [
            # (target, written in, rewritten to)
            ("https://example.com/a", "README.md", "https://example.com/a"),
            ("/guide.md", "README.md", "/guide.md"),
            ("#two", "README.md", "#repo:README.md:two"),            # a shown file's own heading
            ("#two", "docs/guide.md", "#two"),                          # a page's own heading: MyST's
            ("case/", "README.md", "#repo:case/README.md"),             # a directory whose README is shown
            ("case/README.md#data", "README.md", "#repo:case/README.md:data"),
            ("../README.md#install", "case/README.md", "#repo:README.md:install"),
            ("docs/guide.md#a", "README.md", "/guide.md#a"),            # stays on the site
            ("../guide.md", "docs/design/a.md", "/guide.md"),
            ("docs/design/", "README.md", "https://github.com/Dodaflop1/weir/tree/abc123/docs/design"),
            # a file under docs/ that is no page: GitHub, not a download
            ("docs/_ext/ext.py", "README.md", "https://github.com/Dodaflop1/weir/blob/abc123/docs/_ext/ext.py"),
            ("docs/chart.svg", "README.md", "https://github.com/Dodaflop1/weir/blob/abc123/docs/chart.svg"),
            ("study.py", "case/README.md", "https://github.com/Dodaflop1/weir/blob/abc123/case/study.py"),
            ("../../src/lib.py#L3", "docs/design/a.md",
             "https://github.com/Dodaflop1/weir/blob/abc123/src/lib.py#L3"),
            ("other", "README.md", "https://github.com/Dodaflop1/weir/tree/abc123/other"),
            ("missing.py", "README.md", "missing.py"),                  # broken: left for Sphinx to report
            ("../../outside.md", "README.md", "../../outside.md"),
        ]
        for target, path, want in cases:
            with self.subTest(target=target, path=path):
                self.assertEqual(t(target, path), want)
        self.assertEqual(t("src/lib.py", "README.md", image=True),
                         "https://github.com/Dodaflop1/weir/raw/abc123/src/lib.py")
        self.assertEqual(t("docs/chart.svg", "README.md", image=True), "/chart.svg")   # Sphinx copies it

    def test_rewrite(self):
        lines = [
            "# Weir",
            "See [the case](case/) and [`f[0]`](src/lib.py \"title\") and ![chart](docs/chart.svg).",
            '<img src="docs/chart.svg" alt="a chart" width="780">',
            "```python",
            "x = [a](src/lib.py)  # code is not touched",
            "```",
            "## Two",
            "Not in code: `[a](src/lib.py)` or ``<img src=\"docs/chart.svg\">``; [b](#two).",
        ]
        out = self.links.rewrite(lines, "README.md")
        self.assertEqual(out, [
            "(repo:README.md)=", "",
            "(repo:README.md:weir)=", "# Weir",
            "See [the case](#repo:case/README.md) and "
            "[`f[0]`](https://github.com/Dodaflop1/weir/blob/abc123/src/lib.py \"title\") and ![chart](/chart.svg).",
            '<img src="/chart.svg" alt="a chart" width="780">',
            "```python", "x = [a](src/lib.py)  # code is not touched", "```",
            "(repo:README.md:two)=", "## Two",
            "Not in code: `[a](src/lib.py)` or ``<img src=\"docs/chart.svg\">``; [b](#repo:README.md:two).",
        ])
        # a page built in place gets no labels
        self.assertEqual(self.links.rewrite(["## Two"], "docs/guide.md"), ["## Two"])

    def test_repeated_headings_in_a_whole_file(self):
        out = self.links.rewrite(["# Case", "## Notes", "## Data", "### Notes", "See [notes](#notes-1)."],
                                 "case/README.md")
        self.assertIn("(repo:case/README.md:notes)=", out)
        self.assertIn("(repo:case/README.md:notes-1)=", out)
        self.assertIn("See [notes](#repo:case/README.md:notes-1).", out)

    def test_repeated_headings_in_a_readme_part(self):
        # the part is numbered as in the whole file: its "Notes" is the README's second
        readme = ["# Weir", "## A", "### Notes", "## B", "### Notes"]
        start, part = rl.readme_section(readme, "B")
        self.assertEqual(self.links.rewrite(part, "README.md", start, rl.heading_slugs(readme)),
                         ["(repo:README.md:b)=", "# B", "(repo:README.md:notes-1)=", "## Notes"])

    def test_shown_files(self):
        write(os.path.join(self.root, "docs", "a.md"), """
            ```{readme-section} Two
            :heading-level: 2
            ```
            """)
        write(os.path.join(self.root, "docs", "cases", "b.md"), "```{include} ../../case/README.md\n```\n")
        write(os.path.join(self.root, "docs", "_skip", "c.md"), "```{include} ../../other/x.txt\n```\n")
        # an example of the directive, inside a block, is not a directive
        write(os.path.join(self.root, "docs", "d.md"),
              "````markdown\n```{include} ../other/x.txt\n```\n```{readme-section} Nowhere\n```\n````\n")
        self.assertEqual(rl.shown_files(os.path.join(self.root, "docs")), {"README.md", "case/README.md"})
        self.assertEqual(rl.directives_in(os.path.join(self.root, "docs")),
                         [("a.md", "readme-section", "Two", {"heading-level": "2"}),
                          ("cases/b.md", "include", "../../case/README.md", {})])


@unittest.skipIf(rl is None, "docs/ is not here")
class Site(unittest.TestCase):
    """The real site's pages."""

    def tiles(self, path):
        """Every line of ``path`` is on exactly one page of the site."""
        with open(os.path.join(ROOT, path), encoding="utf-8") as f:
            lines = f.read().split("\n")
        parts = []
        for page, name, arg, opts in rl.directives_in(SITE):
            if name in rl.SECTIONS and rl.section_file(name, opts) == path:
                start, part = rl.readme_section(lines, arg, opts.get("end-before"),
                                                int(opts.get("heading-level", 1)), to_end="to-end" in opts)
                parts.append((start, start + len(part), page))
        self.assertTrue(parts, f"no page shows {path}")
        parts.sort()
        end = 0
        for start, stop, page in parts:
            self.assertEqual(start, end, f"{path} lines {end + 1}–{start} are on no page"
                             if start > end else f"{page} repeats {path} lines {start + 1}–{end}")
            end = stop
        self.assertEqual(end, len(lines))

    def test_every_line_of_the_readme_is_on_exactly_one_page(self):
        self.tiles("README.md")

    def test_every_line_of_the_guide_is_on_exactly_one_tutorial_page(self):
        self.tiles("docs/getting-started.md")
        pages = {page for page, name, _, opts in rl.directives_in(SITE)
                 if rl.section_file(name, opts) == "docs/getting-started.md"}
        self.assertEqual(len(pages), 6)   # the tutorial's index and its five chapters
        self.assertTrue(all(p.startswith("tutorial/") for p in pages), pages)

    def test_included_files_exist(self):
        for path in rl.shown_files(SITE):
            self.assertTrue(os.path.isfile(os.path.join(ROOT, path)), path)

    def test_versions_are_pinned(self):
        def pins(name):
            with open(os.path.join(SITE, name), encoding="utf-8") as f:
                lines = [r for r in (line.split("#")[0].strip() for line in f) if r]
            for r in lines:
                self.assertRegex(r, r"^[\w.-]+==[\w.]+$", f"{name}: {r}")
            return {r.split("==")[0].lower().replace("_", "-"): r.split("==")[1] for r in lines}
        requirements, constraints = pins("requirements.txt"), pins("constraints.txt")
        for name, version in requirements.items():   # the two files agree
            self.assertEqual(constraints.get(name), version, name)


@unittest.skipUnless(rl is not None and HAVE_SPHINX, "needs docs/ and docs/requirements.txt installed")
class Build(unittest.TestCase):
    """The extension inside a real Sphinx build of a small site."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="weir-docs-build-")
        write(os.path.join(self.root, "README.md"), """
            # Project

            Read the [case](case/) or the [section below](#second).

            ## First

            Code is in [lib.py](src/lib.py).

            ### Notes

            ## Second

            Back to [first](#first), and to [these notes](#notes-1) and [those](#notes).

            ### Notes
            """)
        write(os.path.join(self.root, "case", "README.md"),
              "# A case\n\nSee [the project](../README.md#first) and [the second notes](#notes-1).\n\n"
              "## Notes\n\n## Data\n\n### Notes\n")
        write(os.path.join(self.root, "src", "lib.py"), "x = 1\n")
        write(os.path.join(self.root, "docs", "conf.py"), f"""
            import sys
            sys.path.insert(0, {EXT!r})
            extensions = ["myst_parser", "repo_links"]
            myst_heading_anchors = 6
            myst_heading_slug_func = "github"
            """)
        write(os.path.join(self.root, "docs", "index.md"), """
            ```{readme-section} Project
            :end-before: Second
            ```

            ```{toctree}
            second
            case
            ```
            """)
        write(os.path.join(self.root, "docs", "second.md"), "```{readme-section} Second\n```\n")
        write(os.path.join(self.root, "docs", "case.md"), "```{include} ../case/README.md\n```\n")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self):
        out = os.path.join(self.root, "_build")
        res = subprocess.run([sys.executable, "-m", "sphinx", "-W", "-q", "-b", "html",
                              os.path.join(self.root, "docs"), out],
                             capture_output=True, text=True, env=dict(os.environ, WEIR_DOCS_REF="abc123"))
        return res, out

    def read(self, out, page):
        with open(os.path.join(out, page), encoding="utf-8") as f:
            return f.read()

    def test_sections_and_links(self):
        res, out = self.build()
        self.assertEqual(res.returncode, 0, res.stderr)
        index = self.read(out, "index.html")
        self.assertIn("<h1>Project", index)
        self.assertIn("<h2>First", index)
        self.assertNotIn("Back to", index)                                    # on the other page
        self.assertIn('href="case.html#repo-case-readme-md"', index)
        self.assertIn('href="second.html#repo-readme-md-second"', index)      # a heading on another page
        self.assertIn('href="https://github.com/Dodaflop1/weir/blob/abc123/src/lib.py"', index)
        second, case = self.read(out, "second.html"), self.read(out, "case.html")
        self.assertIn('href="index.html#repo-readme-md-first"', second)
        self.assertIn('href="index.html#repo-readme-md-first"', case)
        # a repeated heading is numbered across the whole README, and in a case study
        self.assertIn('href="#repo-readme-md-notes-1"', second)
        self.assertIn('href="index.html#repo-readme-md-notes"', second)
        self.assertIn('href="#repo-case-readme-md-notes-1"', case)

    def test_a_reworded_heading_fails_the_build_and_is_named(self):
        write(os.path.join(self.root, "docs", "second.md"), "```{readme-section} Secnd\n```\n")
        res, _ = self.build()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("README.md has 0 headings 'Secnd', not 1", res.stderr)


# ---------------------------------------------------------------- every page's examples (§3.4, D6)

RUN_EXAMPLES = os.environ.get("WEIR_DOC_EXAMPLES") == "1"
TIMEOUT = 600

# Generated pages (not committed; they may be in a checkout that built the site) and history.
NOT_RUN = ("docs/design/", "docs/_build/", "docs/reference/diagnostics/", "docs/reference/operators.md",
           "docs/reference/submodules.md", "docs/reference/command-line.md")

# Blocks that can't run, by (file, the first 12 hex digits of the SHA-256 of the block's text): the reason.
# An entry that matches no block fails, so an edited block is looked at again. Phase 5 empties the README's.
SKIP = {
    ("README.md", "bc540bab4234"): "lines from inside a @signal (`# inside a @signal:`), not a program",
    ("README.md", "13f6a5c4a262"): "a live feed with its values elided (`open=...`)",
    ("README.md", "9e5217c914ed"): "one line of an annotation, not a program",
    ("README.md", "31c759b1d285"): "a sketch: its RSI is elided (`rsi = ...`)",
    ("README.md", "2a8aa41c990c"): "a live feed: reads the reader's `feed`, `act` and `recorded`",
    ("README.md", "4087a42cd18d"): "restarts a live panel (`panel`, `momentum`) defined elsewhere",
    ("README.md", "64f2015869bb"): "a live feed with its values elided (`open=...`, `{...}`)",
    ("README.md", "5dfc65a8ed18"): "a live update with its values elided (`open=...`)",
    ("README.md", "88bf9feac656"): "a sketch: the strategy's body is elided (`-> Orders: ...`)",
    ("README.md", "a2887cc10ef2"): "a sketch: reads the reader's `ut_bot` and data, and runs 2,000 backtests",
    ("README.md", "ca36f3c11784"): "continues the sweep above, which is skipped",
    ("README.md", "058392d2b782"): "a sketch: reads the reader's `strategy`, `bars` and `minute_bars`",
    ("case-studies/lookahead-replay/README.md", "97941a8babc7"):
        "imports the case study's replay_check.py; tests/test_lookahead_replay.py runs it and checks its output",
}

# Blocks that need an optional package, left out (with a message) when it isn't installed.
NEEDS = {
    ("README.md", "7093492b3785"): "exchange_calendars",   # the monthly portfolio
}

# Each document's setup: seeded synthetic data under the names its blocks assume are the reader's.
PRELUDE = {
    "README.md": """
        import numpy as np
        import pandas as pd
        import weir

        rng = np.random.default_rng(0)

        def ohlcv(n, index, scale=100.0, sigma=0.01):
            close = scale * np.exp(np.cumsum(rng.normal(0, sigma, n)))
            open_ = np.r_[close[0], close[:-1]]
            return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.002,
                                 "low": np.minimum(open_, close) * 0.998, "close": close,
                                 "vol": rng.lognormal(6, 0.5, n), "volume": rng.lognormal(6, 0.5, n)}, index=index)

        df = ohlcv(600, pd.date_range("2025-01-06 00:00", periods=600, freq="1h"))   # hourly bars
        bars = history = df
        ts = df.index[-1] + pd.Timedelta("1h")
        payments = pd.DataFrame({"known_at": pd.date_range("2025-01-06 08:00", periods=70, freq="8h"),
                                 "rate": rng.normal(0.0001, 0.00005, 70), "mark": 100.0})
        days = pd.bdate_range("2024-01-01", periods=300)
        sector_by_ticker = pd.Series({"BTC": 1, "ETH": 1, "SOL": 1, "AAPL": 2, "MSFT": 2, "XOM": 3})
        df_long = pd.concat({name: ohlcv(300, days).assign(sector=sector) for name, sector in
                             sector_by_ticker.items()}, names=["instrument", "timestamp"])
        df_long = df_long.reorder_levels(["timestamp", "instrument"]).sort_index()
        wide_close, wide_vol = df_long["close"].unstack(), df_long["volume"].unstack()
        stock_days = pd.bdate_range("2024-01-02", "2024-06-28", freq="C", holidays=[
            "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19"])   # New York's trading days
        daily = pd.concat({name: ohlcv(len(stock_days), stock_days) for name in ("AAPL", "MSFT", "XOM")},
                          names=["stock", "date"]).reorder_levels(["date", "stock"]).sort_index()
        prices = pd.DataFrame({"SPY": 400 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))}, index=days)
        daily_returns = prices["SPY"].pct_change()

        @weir.strategy(size=weir.percent_of_equity(100))
        def buy_and_hold(open: weir.Price, high: weir.Price, low: weir.Price, close: weir.Price) -> weir.Orders:
            return weir.Orders(entry=weir.where(close > 0, 1.0, 0.0))

        hold_result = buy_and_hold.backtest(ohlcv(300, days))
        returns = pd.DataFrame(rng.normal(0.0002, 0.01, (1000, 40)),
                               index=pd.date_range("2021-01-01", periods=1000, freq="D"))   # 40 settings' returns

        import os
        os.makedirs("data", exist_ok=True)
        ohlcv(12_000, pd.date_range("2025-01-01", periods=12_000, freq="15min")).to_csv("data/btc_15m.csv")
    """,
    "docs/rust.md": """
        import numpy as np
        import pandas as pd

        timestamps = pd.date_range("2025-01-02 09:30", periods=500, freq="1min").to_numpy()
        close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.05, 500))
    """,
    "case-studies/crypto-momentum/README.md": """
        from weir import *          # study.py's imports
        NAN = float("nan")
    """,
}


def block_hash(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def documents():
    """Every document whose examples run, as repository paths: the pages under docs/ and the files the site shows."""
    found = {"README.md", "CONTRIBUTING.md"} | (rl.shown_files(SITE) if rl else set())
    for dirpath, dirnames, filenames in os.walk(SITE):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "_")))
        for name in filenames:
            if name.endswith(".md"):
                found.add(os.path.relpath(os.path.join(dirpath, name), ROOT).replace(os.sep, "/"))
    return sorted(p for p in found if not p.startswith(NOT_RUN))


def doc_blocks(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return fenced_blocks(f.read())


MARK = "<<weir doc block at line {}>>"


def doc_script(path, missing=(), root=ROOT):
    """(script, the text blocks to find in its output, the blocks left out) for one document.

    ``path`` is the document's path in the repository at ``root``. A ```text
    block is a python block's output when it is the next block after it, in
    the same section (no heading between them). Each python block prints a
    marker first, so a text block is compared only with what its own block
    printed (``block_output``). The expected entries are (line of the python
    block, line of the text block, text).
    """
    with open(os.path.join(root, path), encoding="utf-8") as f:
        lines = f.read().splitlines()
    blocks = fenced_blocks("\n".join(lines))
    code = rl.code_mask(lines) if rl else [False] * len(lines)
    heading_at = {i + 1 for i, line in enumerate(lines) if not code[i] and rl.HEADING.match(line)} if rl else set()
    parts = ["import os as _os, weir as _weir\n"
             "if _os.environ.get('WEIR_REQUIRE_RUST') == '1':\n"
             "    assert _weir.engine() == 'rust', 'the Rust engine is required: ' + _weir.engine()\n"]
    if path in PRELUDE:
        parts.append(f"# --- the test's setup for {path}\n{textwrap.dedent(PRELUDE[path]).strip()}\n")
    expected, left_out, ran = [], [], None   # ran: (first line, last line) of the python block before
    for lang, line, text in blocks:
        key = (path, block_hash(text))
        if lang == "text" and ran is not None and not any(ran[1] < h < line for h in heading_at):
            expected.append((ran[0], line, text))
        ran = None
        if lang == "python":
            if key in SKIP or NEEDS.get(key) in missing:
                left_out.append((line, SKIP.get(key) or f"needs {NEEDS[key]}"))
                continue
            parts.append(f"# --- {path}, block at line {line}\nprint({MARK.format(line)!r}, flush=True)\n{text}")
            ran = (line, line + text.count("\n"))
    return "\n".join(parts), expected, left_out


def block_output(stdout, line):
    """The lines the python block at ``line`` printed: from its marker to the next block's."""
    out, inside = [], False
    for printed in stdout.splitlines():
        if printed.startswith("<<weir doc block at line "):
            inside = printed == MARK.format(line)
            continue
        if inside:
            out.append(printed.strip())
    return out


def missing_packages():
    return tuple(sorted({m for m in NEEDS.values() if importlib.util.find_spec(m) is None}))


@unittest.skipIf(rl is None, "docs/ is not here")
class DocExampleLists(unittest.TestCase):
    """The skip list, NEEDS and the preludes name real blocks and documents. Cheap: runs everywhere."""

    def test_every_entry_names_a_block(self):
        hashes = {(p, block_hash(t)) for p in documents() for lang, _, t in doc_blocks(p) if lang == "python"}
        for key in list(SKIP) + list(NEEDS):
            self.assertIn(key, hashes, f"{key} matches no python block: was the block edited? look at it again")
        self.assertFalse(set(SKIP) & set(NEEDS))
        for path in PRELUDE:
            self.assertIn(path, documents())

    def test_the_documents(self):
        docs = documents()
        for path in ("README.md", "docs/getting-started.md", "docs/rust.md",
                     "case-studies/crypto-momentum/README.md"):
            self.assertIn(path, docs)
        self.assertFalse([p for p in docs if p.startswith("docs/design/")])
        n = sum(1 for p in docs for lang, _, _ in doc_blocks(p) if lang == "python")
        print(f"\ndoc examples: {n} python blocks in {len(docs)} documents, {len(SKIP)} skipped")

    def test_indented_fences_count(self):
        doc = "1. A step:\n\n   ```python\n   x = 1\n   if x:\n       y = 2\n   ```\n\n```text\nout\n```\n"
        self.assertEqual(fenced_blocks(doc), [("python", 4, "x = 1\nif x:\n    y = 2\n"), ("text", 10, "out\n")])
        # a longer fence holds a shorter one
        self.assertEqual(fenced_blocks("````markdown\n```python\nx\n```\n````\n"),
                         [("markdown", 2, "```python\nx\n```\n")])
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        flush = sum(1 for line in readme.splitlines() if line.startswith("```python"))
        indented = sum(1 for line in readme.splitlines() if line.lstrip().startswith("```python")
                       and not line.startswith("```"))
        self.assertGreater(indented, 0)
        self.assertEqual(sum(1 for lang, _, _ in fenced_blocks(readme) if lang == "python"), flush + indented)

    def test_a_text_block_belongs_to_the_python_block_before_it(self):
        root = tempfile.mkdtemp(prefix="weir-doc-script-")   # never inside docs/: other tests list it
        try:
            write(os.path.join(root, "doc.md"), """
                ```python
                print(1)
                ```

                ```text
                1
                ```

                ```text
                not checked: not right after a python block
                ```

                ```python
                print("timestamp")
                ```

                ## A heading

                ```text
                not checked: another section
                ```
                """)
            script, expected, left = doc_script("doc.md", root=root)
            self.assertIn("print(1)", script)
            self.assertEqual(expected, [(2, 6, "1\n")])
            self.assertEqual(left, [])
            # each block's output is only what it printed, after its marker
            res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=dict(os.environ, WEIR_ENGINE="python",
                                                         PYTHONPATH=os.path.join(ROOT, "python")))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(block_output(res.stdout, 2), ["1"])
            self.assertEqual(block_output(res.stdout, 14), ["timestamp"])
        finally:
            shutil.rmtree(root, ignore_errors=True)


def run_script(path, script, tmp, engine):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(ROOT, "python"), env.get("PYTHONPATH")]))
    env.pop("WEIR_ENGINE", None)
    env.pop("WEIR_REQUIRE_RUST", None)
    env.update({"WEIR_ENGINE": "python"} if engine == "python" else {"WEIR_REQUIRE_RUST": "1"})
    name = os.path.join(tmp, path.replace("/", "__").replace(".md", ".py"))
    with open(name, "w", encoding="utf-8") as f:
        f.write(script)
    return subprocess.run([sys.executable, name], cwd=tmp, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=TIMEOUT)


def rust_available():
    try:
        sys.path.insert(0, os.path.join(ROOT, "python"))
        import weir
        return weir.engine() == "rust"
    except Exception:
        return False


@unittest.skipUnless(rl is not None and RUN_EXAMPLES, "set WEIR_DOC_EXAMPLES=1 to run every page's examples")
class DocExamples(unittest.TestCase):
    """Each document's script runs, and shows what its text blocks say, on each engine."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="weir-doc-examples-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_all(self, engine):
        missing = missing_packages()
        ran = 0
        for path in documents():
            if not any(lang == "python" for lang, _, _ in doc_blocks(path)):
                continue
            script, expected, left_out = doc_script(path, missing)
            for line, why in left_out:
                print(f"{path}:{line}: left out: {why}")
            with self.subTest(document=path, engine=engine):
                res = run_script(path, script, self.tmp, engine)
                self.assertEqual(res.returncode, 0, f"{path} on the {engine} engine:\n"
                                                    f"{res.stdout[-3000:]}\n{res.stderr[-5000:]}")
                for code_line, line, text in expected:
                    printed = set(block_output(res.stdout, code_line))
                    for shown in text.splitlines():
                        shown = shown.strip()
                        if shown and not LOCATION.match(shown):
                            self.assertIn(shown, printed, f"{path}:{line} shows {shown!r}, which the block at "
                                                          f"line {code_line} no longer prints ({engine} engine)")
                ran += 1
        self.assertGreater(ran, 2)

    def test_python_engine(self):
        self.run_all("python")

    def test_rust_engine(self):
        if not rust_available():
            if os.environ.get("CI"):
                self.fail("the Rust engine isn't built: run `python scripts/build_engine.py`")
            self.skipTest("the Rust engine isn't built (no cargo?): `python scripts/build_engine.py`")
        self.run_all("rust")


# ---------------------------------------------------------------- the generated reference (§3.3, D4)

@unittest.skipIf(wr is None, "docs/ is not here")
class Reference(unittest.TestCase):
    def setUp(self):
        self.weir = wr.import_weir()
        self.explanations = wr.all_explanations()

    def test_every_export_is_in_one_group(self):
        wr.check_groups(list(self.weir.__all__))

    def test_a_new_export_or_a_stale_name_fails(self):
        with self.assertRaisesRegex(ValueError, "in no group.*made_up_operator"):
            wr.check_groups(list(self.weir.__all__) + ["made_up_operator"])
        with self.assertRaisesRegex(ValueError, "not in weir.__all__: ema"):
            wr.check_groups([n for n in self.weir.__all__ if n != "ema"])
        groups = wr.GROUPS + [("Ema", "", [])]
        with self.assertRaisesRegex(ValueError, "anchor is also a name's: ema"):
            wr.check_groups(list(self.weir.__all__), groups)

    def test_the_public_submodules_and_what_is_private(self):
        wr.check_submodules(self.weir)
        page = wr.submodules_page(self.weir)
        # each design that adds a submodule adds its name here, so none is lost in a merge: a count can't tell
        self.assertEqual({m for m, _, _ in wr.SUBMODULES},
                         {"research", "ta", "margin", "actions", "account_rules", "calendars", "futures", "run", "run.testing", "ledger",
                          "labels", "ml", "reconcile", "reconcile_adapters", "lint", "factor", "pine"})
        for anchor in ("research.stats", "ta.rsi", "margin.funding_per_bar", "futures.NQ", "calendars.restamp_daily",
                       "actions.split_column", "ledger.recognise", "run.Runner", "reconcile.reconcile",
                       "reconcile_adapters.ibkr_flex", "lint.lint_paths"):
            self.assertIn(f'<span id="{anchor}"></span>', page)
        self.assertIn("NQ = Spec('NQ'", page)
        self.assertIn("| `IR` | everything but `to_text` |", page)
        self.assertIn("| `res.futures` | `names`, `oi_column`, ", page)
        self.assertLessEqual(set(wr.SHOWN_AS), set(wr.PRIVATE_ATTRIBUTES))
        self.assertEqual(page.count(wr.PROVISIONAL), 5)   # futures, run, reconcile and its adapters, lint

    def test_a_stale_submodule_list_fails(self):
        def changed(mod, names):
            return [(m, i, names if m == mod else n) for m, i, n in wr.SUBMODULES]
        for submodules, attributes, message in (
                (changed("actions", ["events", "unadjust", "split_column", "cash_column"]), None,
                 "weir.actions.__all__ and SUBMODULES differ: from_f"),
                (changed("research", ["stats", "gone"]), None, "weir.research.gone doesn't exist"),
                ([s for s in wr.SUBMODULES if s[0] != "margin"], None, "weir.margin is not in SUBMODULES"),
                (wr.SUBMODULES, dict(wr.PRIVATE_ATTRIBUTES, Expr=("gone",)), "Expr.gone doesn't exist"),
                (wr.SUBMODULES, {**wr.PRIVATE_ATTRIBUTES, "run.Runner": ("gone",)}, "run.Runner.gone doesn't exist"),
                (wr.SUBMODULES, dict(wr.PRIVATE_ATTRIBUTES, Portfolio=("TIME_INPUT",)), "CASH_INPUT, DELIST_INPUT, SPLIT_INPUT")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                wr.check_submodules(self.weir, submodules, attributes)

    def test_names_left_out_of_the_public_lists_still_import(self):
        """Marking a name private doesn't move it: what 0.8 could import from these modules still imports."""
        for mod, names in {
                "futures": "ChainStage LiveChain StageRun run",
                "calendars": "Calendar CalendarError Table table fx continuous resolve TimeTable by_time",
                "actions": "validate split_rows", "orders": "BROKER_OUTPUTS Strategy Costs",
                "diagnostics": "WeirWarning WeirError EXPLANATIONS"}.items():
            module = importlib.import_module(f"weir.{mod}")
            for n in names.split():
                self.assertTrue(hasattr(module, n), f"weir.{mod}.{n}")

    def test_every_live_code_has_an_example(self):
        wr.check_examples(self.explanations)

    def test_a_new_code_without_an_example_fails(self):
        fake = dict(self.explanations, W0999="A made-up code.\n\nFor the test.")
        with self.assertRaisesRegex(ValueError, "W0999 has no example"):
            wr.check_examples(fake)
        retired = dict(self.explanations, W0999=wr.RETIRED + ": a made-up code.")
        wr.check_examples(retired)
        with self.assertRaisesRegex(ValueError, "W0101 has an example and a NO_EXAMPLE reason"):
            wr.check_examples(self.explanations, no_example={"W0101": "a reason"})

    def test_a_page_holds_the_explanation_verbatim(self):
        text = self.explanations["W0101"]
        page = wr.diagnostic_page("W0101", text, ("x = 1\n", "error", "error[W0101]: ..."))
        self.assertIn(text.split("\n")[0].strip(), page.split("\n")[0])
        self.assertIn(wr.explanation_markdown(text), page)
        self.assertIn("weir explain W0101", page)
        index = wr.diagnostics_index(self.explanations)
        for code in self.explanations:
            self.assertIn(f"[{code}]({code}.md)", index)

    def test_an_example_must_produce_its_code(self):
        tmp = tempfile.mkdtemp(prefix="weir-diag-")
        try:
            path = os.path.join(tmp, "W0201.py")
            shutil.copy(wr.example_path("W0101"), path)
            with self.assertRaisesRegex(wr.ExampleError, "raised W0101, not W0201"):
                wr.run_example(path, "W0201")
            with open(path, "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            with self.assertRaisesRegex(wr.ExampleError, "without raising or warning W0201"):
                wr.run_example(path, "W0201")
            shutil.copy(wr.example_path("W0935"), path)  # `strict=True` raises a ValueError naming its codes
            with self.assertRaisesRegex(wr.ExampleError, "raised ValueError, not WeirError W0201"):
                wr.run_example(path, "W0201")
            kind, report = wr.run_example(wr.example_path("W0935"), "W0935")
            self.assertEqual(kind, "check")
            self.assertIn("W0935: 13 expected bars are missing", report)
            self.assertIn("raises:", wr.diagnostic_page("W0935", self.explanations["W0935"], ("x", kind, report)))
            path = os.path.join(tmp, "L0103.py")
            shutil.copy(wr.example_path("L0101"), path)
            with self.assertRaisesRegex(wr.ExampleError, "gives L0101, not L0103"):
                wr.run_example(path, "L0103")
            with open(path, "w", encoding="utf-8") as f:
                f.write("raise SystemExit\nx.bfill()\n")    # linted, never run
            self.assertEqual(wr.run_example(path, "L0103")[0], "lint")
            kind, report = wr.run_example(wr.example_path("W0101"), "W0101")
            self.assertEqual(kind, "error")
            self.assertIn("--> W0101.py:7:12", report)
            self.assertIn("^^^^", report)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_docstrings_become_safe_markdown(self):
        doc = "Title line.\n\nParameters\n----------\nx : ``Expr``\n    a <series>; see :func:`ema`.\n# not a heading"
        md = wr.docstring_markdown(doc)
        self.assertIn("**Parameters**", md)
        self.assertNotIn("----", md)
        self.assertIn("`Expr`", md)
        self.assertIn("\\# not a heading", md)
        self.assertIn("    a <series>; see `ema`.", md)   # indented: shown as code, unescaped
        self.assertIn("*Not documented yet.*", wr.operator_entry("f", lambda x: x))
        self.assertIn('<span id="ema"></span>', wr.operator_entry("ema", self.weir.ema))

    def test_the_command_line_page(self):
        page = wr.cli_page()
        self.assertIn("usage: weir [-h]", page)
        self.assertIn("## weir explain", page)
        self.assertIn("## weir check", page)
        self.assertIn("## weir lint", page)


@unittest.skipUnless(wr is not None and RUN_EXAMPLES, "set WEIR_DOC_EXAMPLES=1 to run the diagnostic examples")
class DiagnosticExamples(unittest.TestCase):
    """Every example produces exactly its code on each engine (the build runs them on one)."""

    def run_examples(self, **env):
        e = dict(os.environ, NO_COLOR="1")
        e.pop("WEIR_ENGINE", None)
        e.pop("WEIR_REQUIRE_RUST", None)
        e.update(env)
        res = subprocess.run([sys.executable, os.path.join(EXT, "weir_reference.py")], env=e,
                             capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT)
        self.assertEqual(res.returncode, 0, res.stdout[-6000:] + res.stderr[-3000:])
        return res.stdout

    def test_python_engine(self):
        self.run_examples(WEIR_ENGINE="python")

    def test_rust_engine(self):
        if not rust_available():
            if os.environ.get("CI"):
                self.fail("the Rust engine isn't built: run `python scripts/build_engine.py`")
            self.skipTest("the Rust engine isn't built")
        self.assertEqual(self.run_examples(WEIR_REQUIRE_RUST="1"), self.run_examples(WEIR_ENGINE="python"))

    def test_the_rust_run_fails_without_rust(self):
        e = dict(os.environ, NO_COLOR="1", WEIR_ENGINE="python", WEIR_REQUIRE_RUST="1")
        res = subprocess.run([sys.executable, os.path.join(EXT, "weir_reference.py"), "W0101"], env=e,
                             capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("the Rust engine is required", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
