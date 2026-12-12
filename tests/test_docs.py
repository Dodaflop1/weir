"""The docs site (design 0035, phase 1).

The site shows the README by sections and the case studies' READMEs whole,
without copying them, and rewrites their links (``docs/_ext/repo_links.py``).
These tests check the text functions without Sphinx, check that the site's
pages show every line of the README exactly once, and, when Sphinx, MyST and
the theme are installed (the docs workflow installs ``docs/requirements.txt``),
build a small site to check the extension inside Sphinx.

The tests skip when ``docs/`` isn't present, e.g. when
``scripts/run_installed_tests.py`` runs the suite against an installed wheel.
"""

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

    def test_every_line_of_the_readme_is_on_exactly_one_page(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            lines = f.read().split("\n")
        parts = []
        for page, name, arg, opts in rl.directives_in(SITE):
            if name == "readme-section":
                start, part = rl.readme_section(lines, arg, opts.get("end-before"),
                                                int(opts.get("heading-level", 1)))
                parts.append((start, start + len(part), page))
        parts.sort()
        end = 0
        for start, stop, page in parts:
            self.assertEqual(start, end, f"README lines {end + 1}–{start} are on no page"
                             if start > end else f"{page} repeats README lines {start + 1}–{end}")
            end = stop
        self.assertEqual(end, len(lines))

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


if __name__ == "__main__":
    unittest.main()
