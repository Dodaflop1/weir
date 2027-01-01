"""``weir lint`` (design 0029): the rules, notebooks, output, settings and the command.

``tests/lint_fixtures/`` holds code written for these tests, which is read and never run. A line marked
``# expect: L0102`` must give exactly that finding (``L0101 note`` for a note), and every other line none. The precision on
real code needs the network, so it isn't a test: the design's "as built" sections record it.
"""

import ast
import contextlib
import dataclasses
import gc
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import lint  # noqa: E402
from weir.__main__ import main  # noqa: E402
from weir.diagnostics import EXPLANATIONS, Diagnostic, Loc, WeirError, render  # noqa: E402
from weir.lint import Finding, lint_paths, lint_source  # noqa: E402

FIXTURES = os.path.join(HERE, "lint_fixtures")
TWINNED = ("L0101", "L0102", "L0103", "L0104", "L0105")


def said(*args):
    """(exit status, stdout, stderr) of ``weir *args``, without colour."""
    out, err = io.StringIO(), io.StringIO()
    old = os.environ.get("NO_COLOR")
    os.environ["NO_COLOR"] = "1"
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(args))
            except SystemExit as e:
                code = e.code
    finally:
        os.environ.pop("NO_COLOR") if old is None else os.environ.update(NO_COLOR=old)
    return code, out.getvalue(), err.getvalue()


def shown(findings) -> list:
    return [f.code + (" note" if f.severity == "note" else "") for f in findings]


def codes(source: str) -> list:
    return shown(lint_source(textwrap.dedent(source)))


def notebook(*cells, **meta) -> str:
    """A notebook's text, as Jupyter writes it: a list of lines per cell."""
    made = [c if isinstance(c, dict) else {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                                           "source": c.splitlines(True)} for c in cells]
    return json.dumps({"cells": made, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1,
                      ensure_ascii=False)


@contextlib.contextmanager
def folder(**files):
    """A temporary working directory with these files, by path; ``a_py`` names ``a.py``."""
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            path = os.path.join(tmp, *re.sub(r"_(py|ipynb|toml)$", r".\1", name).split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        os.chdir(tmp)
        try:
            yield tmp
        finally:
            os.chdir(old)


class Fixtures(unittest.TestCase):
    def test_every_marked_line_and_no_other(self):
        seen = set()
        for name in sorted(os.listdir(FIXTURES)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(FIXTURES, name)
            with open(path, encoding="utf-8") as f:
                lines = f.read().split("\n")
            want, marked = {}, 0
            for n, line in enumerate(lines, 1):
                mark = re.search(r"# expect: (none|(?:L\d{4}(?: note)?\s*)+)$", line)
                self.assertEqual("# expect:" in line, bool(mark), f"{name}:{n}: a mark this test can't read")
                marked += bool(mark)
                if mark and mark[1] != "none":
                    want[n] = re.findall(r"L\d{4}(?: note)?", mark[1])
            self.assertGreater(marked, 5, name)
            got = {}
            for f in lint_paths([path]):
                got.setdefault(f.line, []).extend(shown([f]))
            for n in sorted(set(want) | set(got)):
                with self.subTest(at=f"{name}:{n}", line=lines[n - 1].strip()):
                    self.assertEqual(got.get(n, []), want.get(n, []))
            seen |= {c for found in want.values() for c in found}
        self.assertEqual({c.split()[0] for c in seen}, set(lint.RULES))     # every code has a positive

    def test_every_finding_is_complete(self):
        for f in lint_paths([FIXTURES]):
            with self.subTest(at=f"{f.path}:{f.line}"):
                self.assertIn(f.severity, ("warning", "note"))
                self.assertIn(f"`# weir: ignore[{f.code}]`", f.help[-1])    # every one says how to silence it
                self.assertTrue(any("in Weir: " in h for h in f.help))      # and the Weir form, or that there is none
                self.assertTrue(f.label and f.message)
                self.assertGreaterEqual((f.end_line, f.end_col), (f.line, f.col + 1))

    def test_nothing_in_weirs_own_functions(self):
        self.assertEqual(codes("""
            from weir import signal, lag, zscore, rolling_mean, ffill, bfill
            s = lag(x, -1) + zscore(x, 20) + rolling_mean(x, 20) + ffill(x) + bfill(x)
        """), [])
        # a Weir expression in its pandas spelling is flagged, as the compiler flags it
        self.assertEqual(codes("s = close.shift(-1) + x.rolling(5, center=True).mean()"), ["L0101", "L0104 note"])


class Names(unittest.TestCase):
    """How a name is read, where one fixture line can't show it."""

    def test_the_last_value_before_the_use(self):
        self.assertEqual(codes("""
            w = close.rolling(20)
            w = close
            z = (w - w.mean()) / w.std()
        """), ["L0102 note"])
        self.assertEqual(codes("""
            w = close
            w = w[i - 20:i]
            z = (w - w.mean()) / w.std()
            w = close
        """), [])

    def test_a_function_given_windows_only(self):
        rule = "def f(price):\n    return (price - price.mean()) / price.std()\n"
        self.assertEqual(codes(rule + "a = close.rolling(5).apply(f)\nb = f(close[i - 5:i])"), [])
        self.assertEqual(codes(rule + "a = close.rolling(5).apply(f)\nb = f(close)"), ["L0102 note"])
        self.assertEqual(codes(rule), ["L0102 note"])
        self.assertEqual(codes(rule + "a = close.groupby('ticker').transform(f)"), ["L0102 note"])
        self.assertEqual(codes(rule + "a = close.groupby('date').transform(f)"), [])

    def test_a_name_that_refers_to_itself(self):
        self.assertEqual(codes("close = close\ny = close\nx = y\nz = (close - close.mean()) / close.std()"), ["L0102 note"])

    def test_how_far_a_chain_reaches(self):
        for chain, reach in ((".shift(-5).shift(2)", "3 rows"), (".shift(1).shift(-2)", "1 row"),
                             (".shift(lag).shift(-20)", "20 - lag rows"), (".shift(-h).shift(1)", "h - 1 rows"),
                             (".shift(-h).shift(-1)", "h + 1 rows"), (".shift(a).shift(-b)", "b - a rows")):
            f, = lint_source("s = close" + chain)
            self.assertEqual(f.label, f"value from {reach} in the future")

    def test_modules_are_not_frames(self):
        self.assertEqual(codes("import scipy.ndimage as nd\na = nd.shift(x, -1)\nfrom data import prices\n"
                               "b = prices.shift(-1)"), ["L0101"])

    def test_words(self):
        for name, label in (("fwd_ret", True), ("ret_fwd5", True), ("FwdRet", True), ("targetReturn", True),
                            ("y", True), ("y1", True), ("future_ret", True), ("futures", False), ("futures_close", False),
                            ("target_position", False), ("target_weights", False), ("leading", False), ("leader", False), ("yield", False),
                            ("family", False), ("signal", False)):
            self.assertEqual(lint._is_label_name(name), label, name)
        for name, train in (("X_train", True), ("train", True), ("in_sample", True), ("xtrain", True), ("trend", False),
                            ("strain_gauge", False), ("X_test", False), ("sample", False)):
            self.assertEqual(lint._is_train_name(name), train, name)


class WordsOfTheCompiler(unittest.TestCase):
    """L0101 to L0105 say what W0101 to W0105 say, with "rows" for "ticks"."""

    PANDAS = {
        "L0101": "s = x.shift(-1)",
        "L0102": "s = (close - close.mean()) / close.std()",
        "L0103": "s = x.bfill()",
        "L0104": "s = x.rolling(5, center=True).mean()",
        "L0105": "s = t.dt.date.shift(-1)",
    }

    @staticmethod
    def compiler(body) -> Diagnostic:
        def fn(t: weir.Time, x: weir.Ratio) -> weir.Ratio:
            return body(t, x)
        try:
            weir.signal(fn)
        except WeirError as e:
            return e.diagnostics[0]
        raise AssertionError("it compiled")

    def test_the_same_message(self):
        mistakes = {
            "L0101": lambda t, x: x.shift(-1),
            "L0102": lambda t, x: x - x.mean(),
            "L0103": lambda t, x: weir.bfill(x),
            "L0104": lambda t, x: x.rolling(5, center=True).mean(),
            "L0105": lambda t, x: weir.local_date(t).shift(-1) + x,
        }
        for code in TWINNED:
            with self.subTest(code=code):
                w = self.compiler(mistakes[code])
                self.assertEqual(w.code, "W" + code[1:])
                found, = lint_source(self.PANDAS[code])
                self.assertEqual((found.code, found.message), (code, w.message.replace("ticks", "rows")))

    def test_each_twin_is_a_code_of_the_compiler(self):
        self.assertEqual(lint.TWINS, {"W" + c[1:]: c for c in TWINNED})
        self.assertLessEqual(set(lint.TWINS), set(EXPLANATIONS))
        self.assertFalse(set(lint.EXPLANATIONS) & set(EXPLANATIONS))

    def test_the_layout_is_the_compilers(self):
        text = 'import y\nz = (ret - ret.mean()) / ret.std()  # scaled'
        f, = lint_source(text, "a.py")
        d = Diagnostic(f.code, f.message, Loc("a.py", f.line, f.end_line, f.col - 1, f.end_col - 1), f.label,
                       list(f.help))
        with folder(a_py=text):
            want = render(d, color=False).replace("error[", "note[").split("\n")
        got = lint._render(f, text.split("\n")[1], color=False).split("\n")
        self.assertEqual(got[0], want[0])
        # one more column for the line numbers, as the design draws it
        self.assertEqual([line[1:] for line in got[1:]], want[1:])


class WeirForms(unittest.TestCase):
    """What a help line names exists, with those arguments."""

    def test_every_form_compiles(self):
        frame = {name: getattr(weir, name) for name in weir.__all__}
        for name, form in lint.WEIR_FORMS.items():
            if name in ("forward_returns", "walk_forward"):     # outside a signal: below
                continue
            with self.subTest(form=form):
                text = form.format(x="x", k="3")
                source = textwrap.dedent(f"""
                    @signal
                    def s(t: Time, x: Ratio){' -> Bool' if name.startswith('session') else ' -> Ratio'}:
                        n, q, tz, value = 20, 0.5, "America/New_York", 0.0
                        return {text}
                """)
                scope = dict(frame)
                exec(source, scope)
                self.assertIsInstance(scope["s"], weir.Signal)

    def test_forward_returns(self):
        call = ast.parse(lint.WEIR_FORMS["forward_returns"].format(k="3"), mode="eval").body
        self.assertEqual(ast.unparse(call.func), "weir.research.forward_returns")
        inspect.signature(weir.research.forward_returns).bind(*call.args)

    def test_walk_forward(self):
        call = ast.parse(lint.WEIR_FORMS["walk_forward"], mode="eval").body
        made = call.func.value
        self.assertEqual((ast.unparse(made.func), call.func.attr), ("weir.sweep", "walk_forward"))
        inspect.signature(weir.sweep).bind(*made.args, **{k.arg: k.value for k in made.keywords})
        inspect.signature(weir.SweepResult.walk_forward).bind(None, **{k.arg: k.value for k in call.keywords})

    def test_help_lines_name_nothing_else(self):
        """Every ``f(`` after "in Weir:" is a form of the table."""
        known = {n for form in lint.WEIR_FORMS.values() for n in re.findall(r"\b([a-z_]+)\(", form)}
        for f in lint_paths([FIXTURES]):
            for line in f.help:
                if line.startswith("in Weir: ") and "no equivalent" not in line:
                    names = set(re.findall(r"\b([a-z_]+)\(", line))
                    self.assertTrue(names)
                    self.assertLessEqual(names, known, line)


PYTHON_2 = '%matplotlib inline\nprint "before", x\nprint [1, 2]\nz = x.shift(-1); print "%s" % (z,\n    1)'
BROKEN = "y = x.bfill(\nprint('no bracket')"
LATE = "!pip install pandas\nif x:\n    %time run()\n    a = 1; s = x.rolling(5, center=True)"


class OneBadFile(unittest.TestCase):
    """One file that can't be read, or that the linter fails on, costs its own findings only."""

    WARN = "s = x.shift(-1)\n"

    def others_are_reported(self, status, stderr=""):
        code, out, err = said("lint", ".")
        self.assertEqual(code, status, err)
        self.assertIn("--> w.py:1:5", out)
        self.assertRegex(err, stderr) if stderr else self.assertEqual(err, "")
        return out

    def test_an_encoding_that_refuses(self):
        for name in ("undefined", "no-such-codec", "rot13"):
            with self.subTest(name=name), folder(a_py=f"# coding: {name}\ns = 1\n", w_py=self.WARN):
                self.others_are_reported(2, r"^weir lint: a\.py: .+\n$")

    def test_a_number_with_too_many_digits(self):
        big = "0x" + "f" * 6000
        with folder(a_py=f"s = x.shift(-{big})\nz = (close - close.mean()) / {big}\nf = x[{big}].bfill()\n"
                         f"q = x[{big}].shift(-h)\n", w_py=self.WARN):
            self.assertIn("value from very many rows in the future", self.others_are_reported(1))

    def test_an_odd_notebook(self):
        for text in ('{"worksheets": [{"cells": null}]}', '{"worksheets": [null]}', '{"cells": [null, 3]}',
                     '{"cells": [{"cell_type": "code", "source": null}], "metadata": null}'):
            with self.subTest(text=text), folder(a_ipynb=text, w_py=self.WARN):
                self.others_are_reported(1)
                self.assertEqual(json.loads(said("lint", ".", "--format", "sarif")[1])["version"], "2.1.0")

    def test_a_fault_of_the_linters(self):
        real = lint._Rules.run

        def run(rules):
            if rules.file.path == "a.py":
                raise KeyError("planted")
            return real(rules)
        with folder(a_py=self.WARN, w_py=self.WARN), mock.patch.object(lint._Rules, "run", run):
            self.others_are_reported(2, r"^weir lint: a\.py: not checked, by a fault in weir lint: KeyError: 'planted'\n$")

    @unittest.skipUnless(sys.platform == "linux", "a name that isn't text needs a Linux file system")
    def test_a_name_that_is_not_text(self):
        with folder(w_py=self.WARN) as tmp:
            with open(os.path.join(os.fsencode(tmp), b"\xff.py"), "w") as f:
                f.write(self.WARN)
            for form, name in (("text", r"\udcff.py:1:5"), ("sarif", '"uri": "%FF.py"')):
                code, out, err = said("lint", ".", "--format", form, "--output", "report")
                self.assertEqual((code, out, err), (1, "", ""))
                with open("report", encoding="utf-8") as f:
                    self.assertIn(name, f.read())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "pipes with a name are POSIX's")
    def test_a_pipe_and_a_link_to_nothing(self):
        with folder(w_py=self.WARN):
            os.mkfifo("a.py")
            os.symlink("nowhere", "l.py")
            env = {**os.environ, "NO_COLOR": "1",
                   "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(weir.__file__)))}
            res = subprocess.run([sys.executable, "-m", "weir", "lint", "."], capture_output=True, text=True, env=env,
                                 timeout=120)            # it used to wait for the pipe for ever
            self.assertEqual((res.returncode, res.stderr), (1, ""))
            self.assertIn("(1 file checked;", res.stdout)
            self.assertEqual(said("lint", "a.py")[::2], (2, "weir lint: a.py: not a regular file\n"))

    def test_a_directory_that_cannot_be_read(self):
        real = os.scandir

        def scandir(path):
            if os.path.basename(path) == "shut":
                raise PermissionError(13, "Permission denied", path)
            return real(path)
        with folder(**{"w.py": self.WARN, "shut/a.py": self.WARN}), mock.patch.object(os, "scandir", scandir):
            self.others_are_reported(2, r"^weir lint: .*shut: Permission denied\n$")
            with self.assertRaisesRegex(ValueError, "shut: Permission denied"):
                lint_paths(["."])
            for name in ("shut", "./shut/", "sh*"):             # not to be read, so nothing is wrong
                with open("pyproject.toml", "w") as f:
                    f.write(f'[tool.weir.lint]\nexclude = ["{name.removeprefix("./")}"]')
                self.others_are_reported(1)

    def test_escape_codes_stay_text(self):
        source = "s = x.shift(-1)  # \x1b[31mred \u202e\x9b\n"
        with folder(a_py=source):
            _, out, _ = said("lint", "a.py")
        self.assertIn(r"1 | s = x.shift(-1)  # \x1b[31mred \u202e\x9b", out)
        self.assertNotRegex(out, "[\x1b\u202e\x9b]")
        f, = lint_source("q = '\x1b'; s = x.shift(-1)")
        lines = lint._render(f, "q = '\x1b'; s = x.shift(-1)", False).split("\n")
        self.assertEqual(lines[4].index("^"), lines[3].index("x.shift"))     # the carets moved with the text


class Time(unittest.TestCase):
    """Work that once doubled with every line."""

    STEP = "df = df[(df.close > 0) & (df.volume > df.open) & (df.high > df.low)]\n"
    SOURCES = {
        "a frame filtered 2,000 times": ("df = pd.read_csv('a')\n" + STEP * 2000 + "d = df.close.resample('D').last()\n"
                                         "s = d.reindex(df.index)", ["L0151 note"]),
        "made from itself": ("x = pd.read_csv('a')\n" + "x = f(x, x, x, x, x)\n" * 500 +
                             "m.fit(x)\nX_test = x[9:]\nm.predict(X_test)", ["L0153 note"]),
        "sums of itself": ("x = pd.read_csv('a')\n" + "x = x + x * x - x\n" * 500 + "d = x.resample('D').last()\n"
                           "y = d.reindex(x.index)", ["L0151 note"]),
        "functions that call each other": (
            "def f(a, b):\n    return g(b, a)\ndef g(a, b):\n    return f(b, a)\n" + "z = f(q, q) + g(q, q)\n" * 500 +
            "def h(price):\n    return (price - price.mean()) / price.std()\n" + "h(f(q, q))\n" * 500, ["L0102 note"]),
    }

    def test_it_ends(self):
        for name, (source, want) in self.SOURCES.items():
            with self.subTest(name):
                start = time.process_time()
                self.assertEqual(shown(lint_source(source)), want)
                self.assertLess(time.process_time() - start, 20)         # it takes well under a second


class Severity(unittest.TestCase):
    """Only the rules whose measured precision reaches the design's bound fail a run (D8)."""

    ONE_EACH = {"L0101": "s = x.shift(-1)", "L0102": "s = (close - close.mean()) / close.std()", "L0103": "s = x.bfill()",
                "L0104": "s = x.rolling(5, center=True).mean()", "L0105": "s = date.shift(-1)",
                "L0151": "x = pd.read_csv('b.csv')\ns = x.resample('D').last().reindex(x.index)",
                "L0152": "s = pd.merge_asof(a, b, on='time', direction='forward')",
                "L0153": "s = StandardScaler().fit_transform(x)\ntrain = s[:9]"}

    def test_warnings_and_notes(self):
        self.assertEqual(set(self.ONE_EACH), set(lint.RULES))
        for code, source in self.ONE_EACH.items():
            with self.subTest(code=code), folder(a_py=source):
                warns = code in ("L0101", "L0105")
                self.assertEqual(shown(lint_paths(["a.py"])), [code + ("" if warns else " note")])
                self.assertEqual(said("lint", "a.py")[0], int(warns))
                self.assertEqual(said("lint", "a.py", "--strict")[0], 1)
                run = json.loads(said("lint", "a.py", "--format", "sarif")[1])["runs"][0]
                level = "warning" if warns else "note"
                self.assertEqual(run["results"][0]["level"], level)
                rule, = [r for r in run["tool"]["driver"]["rules"] if r["id"] == code]
                self.assertEqual(rule["defaultConfiguration"], {"level": level})
                self.assertEqual("This rule gives notes" in lint.EXPLANATIONS[code], not warns)


class Notebooks(unittest.TestCase):
    TEXT = notebook("import pandas as pd", {"cell_type": "markdown", "metadata": {}, "source": ["x.shift(-1)"]},
                    PYTHON_2, BROKEN, LATE)

    def test_cells_lines_and_columns(self):
        found = lint_source(self.TEXT, "a.ipynb")
        self.assertEqual([(f.code, f.cell, f.line, f.col, f.end_col) for f in found],
                         [("L0101", 2, 4, 5, 16), (None, 3, 1, 1, 1), ("L0104", 4, 4, 16, 41)])
        self.assertRegex(found[1].message, r"^cell 3 not checked: ")
        for f in found:
            if f.code:
                line = (PYTHON_2 if f.cell == 2 else LATE).split("\n")[f.line - 1]
                self.assertIn(line[f.col - 1:f.end_col - 1], ("x.shift(-1)", "x.rolling(5, center=True)"))

    def test_the_command_says_which_cell(self):
        with folder(a_ipynb=self.TEXT):
            code, out, err = said("lint", "a.ipynb")
            self.assertEqual((code, err), (1, ""))
            self.assertIn("a.ipynb:cell 2:4:5\n", out)
            self.assertIn("note: cell 3 not checked: ", out)
            self.assertIn("weir lint: 1 warning, 1 note in 1 file (1 file checked; 1 cell not parsed).", out)

    def test_names_reach_later_cells(self):
        text = notebook("w = x.rolling(20)", "s = x > w.mean()", "w = x", "s = x > w.mean()\nt = w > w.mean()")
        self.assertEqual([(f.code, f.cell, f.line) for f in lint_source(text, "a.ipynb")], [("L0102", 4, 2)])

    def test_cells_in_other_languages(self):
        text = notebook("%%bash\nx.shift(-1)", "%%time\ny = x.shift(-1)\nz = x.bfill()", "%%html\n<b>it's</b>")
        self.assertEqual([(f.code, f.cell, f.line) for f in lint_source(text, "a.ipynb")],
                         [("L0101", 2, 2), ("L0103", 2, 3)])
        found, = lint_source(notebook("x.shift(-1)", language_info={"name": "R"}), "a.ipynb")
        self.assertEqual((found.code, found.message), (None, "file not checked: a notebook in r, not Python"))

    def test_an_old_notebook(self):
        text = json.dumps({"nbformat": 3, "metadata": {}, "worksheets": [
            {"cells": [{"cell_type": "code", "input": ["a = 1\n", "b = x.shift(-1)"], "language": "python"}]}]},
            indent=1)
        f, = lint_source(text, "a.ipynb")
        self.assertEqual((f.code, f.cell, f.line), ("L0101", 1, 2))

    def test_print_statements_keep_their_columns(self):
        for before, after in (("print x", "print(x)"), ("print x, y; a = 1", "print(x, y); a = 1"),
                              ("if a: print 'b'  # c", "if a: print('b')  # c"),
                              ("print 'a' % (b,\n  c)", "print('a' % (b,\n  c))"), ("print", "print"),
                              ("print(x)", "print(x)"), ("print (x), y", "print (x), y"),
                              ("x.print = 1", "x.print = 1")):
            self.assertEqual(lint._rewrite_prints(before), after)

    def test_a_percent_that_is_not_a_magic(self):
        text = notebook('a = ("%s"\n     % b)\nc = x.shift(-1)')
        f, = lint_source(text, "a.ipynb")
        self.assertEqual(f.line, 3)


class Unparsed(unittest.TestCase):
    def test_a_script(self):
        f, = lint_source("x = (", "a.py")
        self.assertEqual((f.code, f.severity, f.cell), (None, "note", None))
        self.assertRegex(f.message, "^file not checked: ")

    def test_a_very_long_chain_costs_its_own_file_only(self):
        with folder(a_py="s = x" + ".a()" * 1500 + ".shift(-1)", b_py="s = x.shift(-1)"):
            code, out, _ = said("lint", ".")
        self.assertEqual(code, 1)
        self.assertIn("note: file not checked: ", out)
        self.assertIn("--> b.py:1:5", out)

    def test_odd_text(self):
        for text in ("", "\n", "#", "\ufeffx = 1", "x = 1\r\ny = x.shift(-1)\r\n", "x = '\\d'", "(" * 500, "\x00", "x\x0c"):
            with self.subTest(text=text[:20]):
                lint_source(text)
        f, = lint_source("é = 'é'; q = x.shift(-1)")      # `ast` counts bytes
        self.assertEqual((f.col, f.end_col), (14, 25))


class Sarif(unittest.TestCase):
    def report(self, *args) -> dict:
        code, out, err = said("lint", *args, "--format", "sarif")
        self.assertEqual(err, "")
        return json.loads(out)["runs"][0]

    def line_of(self, text, needle):
        return next(n for n, line in enumerate(text.split("\n"), 1) if needle in line)

    def test_the_keys_and_types(self):
        with folder(a_py="x = 1\ns = x.shift(-1)\nr = x.shift(-1) / x - 1\n", b_py="x = ("):
            _, out, _ = said("lint", ".", "--format", "sarif")
            log = json.loads(out)
        self.assertEqual(log["version"], "2.1.0")
        self.assertTrue(log["$schema"].endswith("sarif-2.1.0.json"))
        run, = log["runs"]
        driver = run["tool"]["driver"]
        self.assertEqual((driver["name"], driver["version"]), ("weir lint", weir.__version__))
        self.assertEqual([r["id"] for r in driver["rules"]], list(lint.RULES))
        for r in driver["rules"]:
            self.assertEqual(r["fullDescription"]["text"], lint.EXPLANATIONS[r["id"]])
            self.assertTrue(r["shortDescription"]["text"].startswith("lookahead bias: "))
        self.assertEqual(run["columnKind"], "unicodeCodePoints")
        self.assertEqual([r["level"] for r in run["results"]], ["warning", "note"])
        for r in run["results"]:
            self.assertEqual(driver["rules"][r["ruleIndex"]]["id"], r["ruleId"])
        self.assertEqual(run["results"][0]["locations"], [{"physicalLocation": {
            "artifactLocation": {"uri": "a.py"},
            "region": {"startLine": 2, "startColumn": 5, "endLine": 2, "endColumn": 16}}}])
        told, = run["invocations"][0]["toolExecutionNotifications"]
        self.assertIn("file not checked", told["message"]["text"])

    def test_a_notebooks_lines(self):
        text = notebook("import pandas\n# \"é\\n\"\n", 'a = "\\"";\\\n  \ts = x.shift(-1)\n\nb = (x\n  .bfill())')
        with folder(a_ipynb=text):
            first, second = self.report("a.ipynb")["results"]
        for r, start, end, place in ((first, "s = x.shift", "s = x.shift", "cell 2, line 2, column 8: "),
                                     (second, "b = (x", ".bfill()", "cell 2, line 4, column 6: ")):
            region = r["locations"][0]["physicalLocation"]["region"]
            self.assertEqual(region, {"startLine": self.line_of(text, start), "endLine": self.line_of(text, end)})
            self.assertTrue(r["message"]["text"].startswith(place), r["message"]["text"])

    def test_a_source_that_is_one_string(self):
        cell = {"cell_type": "code", "metadata": {}, "outputs": [], "source": "a = 1\nb = x.shift(-1)"}
        text = notebook("import pandas", cell)
        with folder(a_ipynb=text):
            r, = self.report("a.ipynb")["results"]
        line = self.line_of(text, "x.shift")
        self.assertEqual(r["locations"][0]["physicalLocation"]["region"], {"startLine": line, "endLine": line})

    def test_a_minified_notebook(self):
        text = json.dumps(json.loads(notebook("a = 1", "a = 1\nb = x.shift(-1)")), separators=(",", ":"))
        with folder(a_ipynb=text):
            r, = self.report("a.ipynb")["results"]
        self.assertEqual(r["locations"][0]["physicalLocation"]["region"], {"startLine": 1, "endLine": 1})

    def test_a_text_that_cant_be_followed_has_no_region(self):
        file = lint._File("a.ipynb", notebook("b = x.shift(-1)"), True)
        findings = lint._check(file, lint._Options())
        file.text = "{"
        r, = json.loads(lint._sarif(findings, [file]))["runs"][0]["results"]
        self.assertEqual(r["locations"], [{"physicalLocation": {"artifactLocation": {"uri": "a.ipynb"}}}])

    def test_any_encoding_of_the_output(self):
        env = {**os.environ, "PYTHONIOENCODING": "ascii",
               "PYTHONPATH": os.path.dirname(os.path.dirname(os.path.abspath(weir.__file__)))}
        with folder(a_py="é = close.shift(-1)\nz = (é - é.mean()) / é.std()\n"):
            res = subprocess.run([sys.executable, "-m", "weir", "lint", ".", "--format", "sarif"], capture_output=True,
                                 env=env)
            text = json.dumps(json.loads(res.stdout.decode("ascii")), ensure_ascii=False)
        self.assertEqual((res.returncode, res.stderr), (1, b""))
        self.assertIn("`é.rolling(n).mean()`", text)

    def test_an_odd_file_name(self):
        with folder():
            with open("a b%.py", "w") as f:
                f.write("s = x.shift(-1)")
            r, = self.report(".")["results"]
        self.assertEqual(r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"], "a%20b%25.py")


class NeverRuns(unittest.TestCase):
    CODE = ("import weir_no_such_module\nopen('ran', 'w').write('x')\ns = x.shift(-1)\nraise SystemExit(7)\n")

    def test_the_file_is_not_run(self):
        with folder(a_py=self.CODE, b_ipynb=notebook(self.CODE, "!touch ran\ns = x.bfill()")) as tmp:
            code, out, _ = said("lint", ".")
            self.assertEqual(code, 1)
            self.assertEqual(re.findall(r"^\w+\[(\w+)\]", out, re.M), ["L0101", "L0101", "L0103"])
            self.assertEqual(sorted(os.listdir(tmp)), ["a.py", "b.ipynb"])
            self.assertNotIn("weir_no_such_module", sys.modules)

    def test_the_module_can_only_read_and_parse(self):
        """The source has nothing that could run or import what it reads."""
        with open(lint.__file__, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertFalse(called & {"exec", "eval", "compile", "__import__"})
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
            {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and not n.level}
        self.assertLessEqual(imported, set(sys.stdlib_module_names))
        self.assertFalse(imported & {"importlib", "subprocess", "runpy", "pickle", "ctypes"})


class Ignoring(unittest.TestCase):
    def test_a_notebooks_first_code_cell(self):
        mark = "x = 1  # weir: ignore-file[L0101]"
        title = {"cell_type": "markdown", "metadata": {}, "source": ["# Title"]}
        self.assertEqual(lint_source(notebook(title, mark, "s = x.shift(-1)"), "a.ipynb"), [])
        self.assertEqual(shown(lint_source(notebook("x = 1", mark, "s = x.shift(-1)"), "a.ipynb")), ["L0101"])

    def test_a_file_mark_comes_before_the_code(self):
        self.assertEqual(codes('"""Doc."""\n# weir: ignore-file[L0101, L0103]\ns = x.shift(-1).bfill()'), [])
        self.assertEqual(codes("a = 1\n# weir: ignore-file[L0101]\ns = x.shift(-1)"), ["L0101"])

    def test_a_mark_in_a_string_is_not_a_comment(self):
        self.assertEqual(codes("s = x.shift(-1), '# weir: ignore[L0101]'"), ["L0101"])

    def test_a_blocks_mark_covers_its_first_lines_only(self):
        self.assertEqual(codes("def f(a=x.shift(-1)):  # weir: ignore[L0101]\n    return x.shift(-1)"), ["L0101"])


class Command(unittest.TestCase):
    WARN, NOTE, CLEAN = "s = x.shift(-1)\n", "fwd = x.shift(-1)\n", "s = x.shift(1)\n"

    def test_the_exit_status(self):
        with folder(warn_py=self.WARN, note_py=self.NOTE, clean_py=self.CLEAN, broken_py="x = (", bad_ipynb="{",
                    **{"c.txt": ""}):
            for args, status in (
                    (["clean.py"], 0), (["note.py"], 0), (["warn.py"], 1), (["broken.py"], 0),
                    (["note.py", "--strict"], 1), (["broken.py", "--strict"], 1), (["clean.py", "--strict"], 0),
                    (["note.py", "--strict", "--no-notes"], 0), (["warn.py", "--ignore", "L0101"], 0),
                    (["warn.py", "--select", "L0102,l0103"], 0), (["warn.py", "--select", "L0101"], 1),
                    (["warn.py", "--select", ""], 2), (["missing.py"], 2), (["c.txt"], 2), (["bad.ipynb"], 2), (["bad.ipynb", "warn.py"], 2),
                    (["warn.py", "--select", "W0101"], 2), (["warn.py", "--format", "xml"], 2), ([], 2),
                    (["warn.py", "--output", os.path.join("no", "such", "folder")], 2)):
                with self.subTest(args=args):
                    code, out, err = said("lint", *args)
                    self.assertEqual(code, status, out + err)
                    self.assertEqual(bool(err), status == 2)

    def test_an_unreadable_file_does_not_hide_the_others(self):
        with folder(bad_ipynb="{", warn_py=self.WARN):
            with open("latin.py", "wb") as f:
                f.write(b"s = '\xe9'")
            code, out, err = said("lint", ".")
        self.assertEqual(code, 2)
        self.assertIn("warning[L0101]", out)
        self.assertRegex(err, r"weir lint: bad\.ipynb: not a notebook: .*\nweir lint: latin\.py: ")

    def test_the_summary(self):
        with folder(warn_py=self.WARN, note_py=self.NOTE, broken_py="x = ("):
            _, out, _ = said("lint", ".")
        self.assertTrue(out.endswith(
            "weir lint: 1 warning, 1 note in 2 files (3 files checked; 0 cells not parsed, 1 script not parsed).\n"
            f"weir lint looks for {len(lint.RULES)} common patterns ({', '.join(lint.RULES)}). A clean run does not "
            "mean the code has no lookahead (`weir explain L0100`).\n"), out)

    def test_directories(self):
        with folder(**{"b.py": self.WARN, "a/c.ipynb": notebook(self.WARN), "a/b.py": self.WARN,
                       "__pycache__/x.py": self.WARN, ".hidden/x.py": self.WARN, "lib/site-packages/x.py": self.WARN,
                       "a/.ipynb_checkpoints/x.ipynb": notebook(self.WARN)}):
            want = [os.path.join("a", "b.py"), os.path.join("a", "c.ipynb"), "b.py"]
            self.assertEqual([f.path for f in lint_paths(["."])], want)
            self.assertEqual([f.path for f in lint_paths(["b.py", "a", ".", "b.py"])], want)   # each once, sorted
            self.assertEqual(said("lint", "."), said("lint", "b.py", "a"))
            self.assertEqual(len(lint_paths(os.path.join(".hidden", "x.py"))), 1)              # named, so read

    def test_pyproject(self):
        table = '[tool.weir.lint]\nignore = ["L0105"]\nexclude = ["old", "gen_*.py"]\nnotes = false\n'
        code = "s = x.shift(-1)\ny = x.shift(-1)\nz = date.shift(-1)\nw = x.bfill()\n"
        with folder(**{"pyproject.toml": table, "src/a.py": code, "src/gen_b.py": code, "old/c.py": code}):
            def found(*args):
                return re.findall(r"^\w+\[(\w+)\].*\n +--> (.*?):", said("lint", *args)[1], re.M)
            a = os.path.join("src", "a.py")
            self.assertEqual(found("."), [("L0101", a)])
            self.assertEqual(found("src"), [("L0101", a)])                      # found upwards from the path
            self.assertEqual(found(a, "--ignore", "L0101"), [("L0105", a)])     # a flag replaces the setting
            self.assertEqual(len(found(os.path.join("old", "c.py"))), 1)        # named, so read
        for bad, why in (('[tool.weir.lint]\nselct = []', "no setting 'selct'"), ("[tool.weir", "pyproject.toml"),
                         ('[tool.weir.lint]\nselect = "L0101"', "must be a list of strings"),
                         ('[tool.weir.lint]\nignore = ["L9"]', "no such code: L9"),
                         ("[tool.weir.lint]\nselect = []", "select names no code"),
                         ("[tool.weir.lint]\nnotes = 1", "must be true or false")):
            with self.subTest(bad=bad), folder(pyproject_toml=bad, a_py=code):
                status, _, err = said("lint", "a.py")
                self.assertEqual(status, 2)
                self.assertIn(why, err)

    def test_output_to_a_file(self):
        with folder(a_py=self.WARN):
            code, out, err = said("lint", "a.py", "--output", "report.txt")
            self.assertEqual((code, out, err), (1, "", ""))
            with open("report.txt", encoding="utf-8") as f:
                self.assertEqual(f.read(), said("lint", "a.py")[1])

    def test_colour_only_where_the_compiler_uses_it(self):
        with folder(a_py=self.WARN) as tmp:
            for extra, coloured in (({}, False), ({"WEIR_COLOR": "1"}, True), ({"FORCE_COLOR": "1"}, True),
                                    ({"FORCE_COLOR": "1", "NO_COLOR": "1"}, False)):
                env = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "WEIR_COLOR", "FORCE_COLOR")}
                env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(weir.__file__)))
                res = subprocess.run([sys.executable, "-m", "weir", "lint", "a.py"], capture_output=True, text=True,
                                     cwd=tmp, env={**env, **extra})
                self.assertEqual((res.returncode, "\x1b[" in res.stdout), (1, coloured), (extra, res.stderr))

    def test_explain(self):
        for code in ("L0100", *lint.RULES):
            with self.subTest(code=code):
                self.assertEqual(said("explain", code.lower()), (0, lint.EXPLANATIONS[code] + "\n", ""))
                self.assertRegex(lint.EXPLANATIONS[code], r"\A[A-Z`][^\n]+\.\n\n")
        self.assertEqual(set(lint.EXPLANATIONS), {"L0100", *lint.RULES})
        for w, twin in lint.TWINS.items():
            self.assertIn(f"`weir explain {w}`", lint.EXPLANATIONS[twin])
            # stdout is what it was before the linter; the pointer goes to stderr
            self.assertEqual(said("explain", w), (0, EXPLANATIONS[w] + "\n", f"see also: {twin}\n"))
        self.assertEqual(said("explain", "W0106")[2], "")


class Library(unittest.TestCase):
    def test_a_finding(self):
        f, = lint_source("s = x.shift(-1)", filename="x.py")
        self.assertIsInstance(f, Finding)
        self.assertEqual([x.name for x in dataclasses.fields(f)],
                         ["code", "severity", "message", "label", "help", "path", "cell", "line", "col", "end_line",
                          "end_col"])
        self.assertEqual((f.path, f.cell, f.line, f.col, f.end_line, f.end_col), ("x.py", None, 1, 5, 1, 16))

    def test_what_cant_be_read_raises(self):
        with folder(bad_ipynb="[]"):
            for path in ("bad.ipynb", "missing.py"):
                with self.assertRaisesRegex(ValueError, re.escape(path)):
                    lint_paths([path])
        with self.assertRaisesRegex(ValueError, "x.ipynb: not a notebook"):
            lint_source("{", "x.ipynb")

    def test_ten_thousand_lines_in_a_second(self):
        block = ("def f{i}(df, n):\n    a = df['close'].rolling(n).mean()\n    b = (a - a.mean()) / a.std()\n"
                 "    c = df['close'].shift(-n) / df['close'] - 1\n    if (df['v'] > df['v'].quantile(0.9)).any():\n"
                 "        a = a.fillna(0.0) + b * 2.0\n    for i in range(n):\n        c = c + a[i] * b[i]\n"
                 "    return f{i}(a, b, c)\n\n")
        source = "".join(block.replace("{i}", str(i)) for i in range(1000))
        self.assertEqual(source.count("\n"), 10_000)
        # in an interpreter of its own: the coverage workflow's tracing would be timed too
        timed = ("import sys, time\nfrom weir.lint import lint_source\nsource = sys.stdin.read()\n"
                 "for _ in range(3):\n    start = time.process_time()\n    found = lint_source(source)\n"
                 "    print(time.process_time() - start, len(found))\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("COV")}
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(weir.__file__)))
        res = subprocess.run([sys.executable, "-c", timed], input=source, capture_output=True, text=True, env=env)
        runs = [line.split() for line in res.stdout.splitlines()]
        self.assertEqual([n for _, n in runs], ["2000"] * 3, res.stderr)
        best = min(float(seconds) for seconds, _ in runs)
        self.assertLess(best, 1.0)

    def test_the_quick_ways_give_what_ast_gives(self):
        source = ("class A(B, k=1):\n    x: int = df.a['b'].c[u'd'][\"it's\"][0][-1:].T\n    y = {**a, 'k': f'{b!r:>{w}}'}\n"
                  "async def f(p, *q, r=1, **s) -> t:\n    global g\n    with a as b, c: del b[0]\n"
                  "    try: assert not x, (yield)\n    except* E as e: raise e from None\n    return 1 < x.y(k=2) <= z\n"
                  "match m:\n    case {'a': [1, *_], **rest} | P(q=None) if n: x += (lambda v: v)(3).real\n"
                  "z = [i for i in (1).imag['a'] if i], (a + b).c, (a := 2), df['\\n'], df['\\\\'], df[('a')]\n")
        operators = (ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
        for text in (source, inspect.getsource(lint)):
            tree = ast.parse(text)
            self.assertEqual(lint._walk(tree), [n for n in ast.walk(tree) if not isinstance(n, operators)])
            plain = [n for n in ast.walk(tree) if isinstance(n, ast.expr) and lint._plain(n) is not None]
            self.assertEqual([lint._plain(n) for n in plain], [ast.unparse(n) for n in plain])
            self.assertGreater(len(plain), 20)

    def test_the_garbage_collector_is_as_it_was(self):
        self.addCleanup(gc.enable)
        for on in (True, False):
            (gc.enable if on else gc.disable)()
            lint_source("x.shift(-1)\n")
            self.assertEqual(gc.isenabled(), on)
            with self.assertRaises(Exception):
                lint._File("a.ipynb", "not a notebook", True)
            self.assertEqual(gc.isenabled(), on)


if __name__ == "__main__":
    unittest.main()
