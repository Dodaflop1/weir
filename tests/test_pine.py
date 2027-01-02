"""The Pine Script importer (design 0033): reading a script, refusing what can't be translated, the output file and
the command line. What a translation computes is checked in ``test_pine_differential.py``."""

import contextlib
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_tools as tools  # noqa: E402
from weir import Bool, Price, Strategy, explain_error, pine, signal  # noqa: E402
from weir.__main__ import main  # noqa: E402
from weir.pine import analysis, parser, tables  # noqa: E402
from weir.pine.importer import BROKEN  # noqa: E402
from weir.pine.diagnostics import EXPLANATIONS  # noqa: E402
from weir.pine.lexer import PineSyntaxError, source_lines, tokenize  # noqa: E402

GOLDEN = os.path.join(tools.CORPUS, "golden")
EXAMPLES = os.path.join(HERE, "..", "docs", "reference", "diagnostics")
HEAD = '//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\n'
BUY = '    strategy.entry("L", strategy.long)\n'


def translate(body, version=6, **kw):
    return pine.translate(f'//@version={version}\nstrategy("T", margin_long = 0, margin_short = 0)\n{body}\n', **kw)


def codes(t) -> list:
    return [d.code for d in t.errors]


def weir(*args, stdin=None) -> tuple:
    """(exit code, standard output, standard error) of ``weir ...``."""
    out, err = io.StringIO(), io.StringIO()
    source = mock.Mock(buffer=io.BytesIO(stdin)) if stdin is not None else sys.stdin
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(sys, "stdin", source), \
            mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
        code = main(["import-pine", *map(str, args)])
    return code, out.getvalue(), err.getvalue()


def options(source) -> dict:
    """The options an example names: ``// options: --bar 1h --calendar 24/7``."""
    line = re.search(r"^// options: (.*)$", source, re.MULTILINE)
    words = line.group(1).split() if line else []
    return {k.removeprefix("--"): v for k, v in zip(words[::2], words[1::2])}


def examples() -> dict:
    """code -> the script that shows it, from the docs (absent when the tests run against an installed package)."""
    if not os.path.isdir(EXAMPLES):
        return {}
    out = {}
    for f in sorted(os.listdir(EXAMPLES)):
        if f.endswith(".pine"):
            with open(os.path.join(EXAMPLES, f), encoding="utf-8") as fh:
                out[f[:-5]] = fh.read()
    return out


class Layout(unittest.TestCase):
    def kinds(self, text):
        return [t.kind if not t.text else t.text for t in tokenize(source_lines(text))]

    def test_wrapped_lines_at_every_indent(self):
        """A line continues the one before it unless its indent is a multiple of four."""
        for n in range(0, 13):
            with self.subTest(indent=n):
                text = "x = close +\n" + " " * n + "open\n"
                if n % 4:
                    self.assertEqual(len(parser.parse(text).body), 1)
                else:
                    with self.assertRaises(PineSyntaxError):
                        parser.parse(text)

    def test_brackets_take_any_indent(self):
        for n in range(0, 9):
            self.assertEqual(len(parser.parse("x = f(close,\n" + " " * n + "open)\ny = 1").body), 2)

    def test_tabs_line_endings_and_a_byte_order_mark(self):
        plain = "if a\n    b := 1\n    if c\n        d := 2\nelse\n    e := 3\n"
        want = self.kinds(plain)
        self.assertEqual(self.kinds(plain.replace("    ", "\t")), want)
        self.assertEqual(self.kinds(plain.replace("\n", "\r\n")), want)
        self.assertEqual(self.kinds(plain.replace("\n", "\r")), want)
        self.assertEqual(self.kinds("\ufeff" + plain.rstrip("\n")), want)

    def test_comments_anywhere(self):
        text = "// one\nif a // two\n// three\n        // four\n    b := 1 // five\n  // six\n\n    c := 2\n// seven"
        self.assertEqual(self.kinds(text), self.kinds("if a\n    b := 1\n    c := 2"))
        self.assertEqual(parser.parse('x = "// not a comment"').body[0].value.value, "// not a comment")

    def test_words_that_start_statements_are_names_elsewhere(self):
        body = parser.parse('ma(source, length, type) =>\n    type == "SMA" ? 1 : 2\nmethod = 3\nexport = 4').body
        self.assertEqual([type(s).__name__ for s in body], ["FuncDef", "Decl", "Decl"])

    def test_errors_say_where(self):
        for text, line, col, words in (
                ("x = (1 + 2", 1, 4, "never closed"), ("x = 1)", 1, 5, "closes nothing"), ('x = "abc', 1, 4, "not closed"),
                ("x = 1 $ 2", 1, 6, "unexpected character"), ("x = 1 +", 1, 7, "expected a value"),
                ("if a\nb := 1", 2, 0, "indented block"), ("x = 1\n        y = 2", 2, 8, "further"),
                ("x = 1\n    y = 2", 2, 4, "belongs to no statement"), ("for i = 0\n    x := 1", 1, 9, "`to`"),
                ("f(a = 1, 2)", 1, 9, "positional ones come first"), ("  x = 1", 1, 2, "starts with an indented"),
                ("f(a = 1, a = 2)", 1, 9, "given twice")):
            with self.subTest(text), self.assertRaises(PineSyntaxError) as caught:
                parser.parse(text)
            e = caught.exception
            self.assertIn(words, e.message)
            self.assertEqual((e.span.line, e.span.col), (line, col))

    def test_precedence(self):
        def shown(n):
            if isinstance(n, parser.Binary):
                return f"({shown(n.left)} {n.op} {shown(n.right)})"
            if isinstance(n, parser.Unary):
                return f"({n.op} {shown(n.value)})"
            if isinstance(n, parser.Ternary):
                return f"({shown(n.cond)} ? {shown(n.then)} : {shown(n.other)})"
            if isinstance(n, parser.Hist):
                return f"{shown(n.value)}[{shown(n.offset)}]"
            return getattr(n, "id", None) or n.text
        for text, want in (("a or b and c", "(a or (b and c))"), ("not a and b", "((not a) and b)"),
                           ("a - b - c * d", "((a - b) - (c * d))"), ("-a[1] + b", "((- a[1]) + b)"),
                           ("a ? b : c ? d : e", "(a ? b : (c ? d : e))"), ("a == b > c", "(a == (b > c))"),
                           ("a > b and c != d or e", "(((a > b) and (c != d)) or e)")):
            self.assertEqual(shown(parser.parse(text).body[0].value), want)


class Goldens(unittest.TestCase):
    """The exact text of every translation and refusal, written once (``WEIR_PINE_GOLDENS=add`` writes new ones only).
    A later importer may translate more; it must not change the file for a script it already translated."""

    maxDiff = None

    def check(self, name, text):
        path = os.path.join(GOLDEN, name)
        if not os.path.exists(path) and os.environ.get("WEIR_PINE_GOLDENS") == "add":
            os.makedirs(GOLDEN, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        with open(path, encoding="utf-8", newline="") as f:
            self.assertEqual(text, f.read(), name)

    def test_translations(self):
        for name, source in tools.corpus().items():
            with self.subTest(name):
                t = pine.translate(source, name=name, **tools.OPTIONS.get(name, {}))
                self.assertTrue(t.ok, t.report())
                self.check(name[:-5] + ".py.txt", t.source)
                self.check(name[:-5] + ".report.txt", t.report() + "\n")

    def test_refusals(self):
        found = examples()
        if not found:
            self.skipTest("docs/ is not here")
        for code, source in found.items():
            with self.subTest(code):
                self.check(code + ".txt", pine.translate(source, name=code + ".pine", **options(source)).report() + "\n")

    def test_every_golden_is_used(self):
        have = {f for f in os.listdir(GOLDEN)}
        want = {n[:-5] + x for n in tools.corpus() for x in (".py.txt", ".report.txt")}
        self.assertEqual({f for f in have if not re.fullmatch(r"P\d{4}\.txt", f)}, want)


class Codes(unittest.TestCase):
    def test_every_code_is_explained_and_shown(self):
        found = examples()
        if not found:
            self.skipTest("docs/ is not here")
        live = {c for c, text in EXPLANATIONS.items() if not text.startswith("No longer raised")}
        self.assertEqual(set(found), live)
        for code, source in found.items():
            with self.subTest(code):
                t = pine.translate(source, **options(source))
                self.assertEqual({d.code for d in t.diagnostics}, {code})
                self.assertEqual(t.ok, code.startswith("P09"))
                self.assertIn(f"[{code}]", t.report())

    def test_every_code_in_the_source_is_explained(self):
        used = set()
        folder = os.path.dirname(pine.__file__)
        for f in os.listdir(folder):
            if f.endswith(".py"):
                with open(os.path.join(folder, f), encoding="utf-8") as fh:
                    used |= set(re.findall(r'"(P0\d{3})"', fh.read()))
        self.assertLessEqual(used, set(EXPLANATIONS))

    def test_explain(self):
        self.assertEqual(explain_error("p0301"), EXPLANATIONS["P0301"])
        self.assertIn("no explanation", explain_error("P9999"))
        for code, want in (("P0301", 0), ("P9999", 1), ("W0101", 0)):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["explain", code]), want)


class Refusals(unittest.TestCase):
    """Each construct §3 refuses, in the places it can stand."""

    def refused(self, code, body, version=6, **kw):
        t = translate(body, version, **kw)
        self.assertFalse(t.ok, f"translated:\n{t.source}")
        self.assertIn(code, codes(t), t.report())
        self.assertIsNone(t.make)
        return t

    def test_versions(self):
        for head, code in (("", "P0001"), ("//@version=4\n", "P0001"), ("//@version=3\n", "P0001"),
                           ("//@version=7\n", "P0001"), ("//@version=5\n", None), ("// @version = 6\n", None)):
            t = pine.translate(f'{head}strategy("T", margin_long = 0, margin_short = 0)\nif close > open\n{BUY}')
            self.assertEqual(codes(t), [code] if code else [], head)

    def test_a_call_with_history_that_skips_bars(self):
        """§3.2.1: in every place where Pine runs it only on some bars."""
        call = "ta.sma(close, 5)"
        for body in (f"x = 0.0\nif close > open\n    x := {call}", f"x = 0.0\nif close > open\n    x := 1\nelse\n    x := {call}",
                     f"x = close > open ? {call} : open", f"x = close > open ? open : {call}",
                     f"x = 0.0\nif close > open\n    x := 1\nelse if close > {call}\n    x := 2",
                     f"f(a) => {call} + a\nx = close > open ? f(1) : 2",
                     f"x = 0.0\nif close > open\n    y = {call}\n    x := y",
                     "x = close > open ? (close + open)[1] : open", "x = close > open ? fixnan(close) : open",
                     "x = 0.0\nif close > open\n    y = close - open\n    x := y[1]",
                     f"x = 0.0\nfor i = 1 to 3\n    x += {call}", "x = 0.0\nif close > open\n    x := ta.tr(true)",
                     f"x = if close > open\n    {call}\nelse\n    open", f"x = 0.0\nif close > open\n    x += {call}"):
            with self.subTest(body):
                self.refused("P0110", f"{body}\nif close > x\n{BUY}")
        lazy = f"if close > open and close > {call}\n{BUY}"
        self.refused("P0110", lazy, 6)
        self.refused("P0110", lazy.replace(" and ", " or "), 6)
        self.assertTrue(translate(lazy, 5).ok)            # v5 evaluates both sides
        self.assertTrue(translate(f"if close > {call} and close > open\n{BUY}", 6).ok)
        self.refused("P0110", "if close > open\n    if ta.rising(close, 2)\n        strategy.entry('L', strategy.long)"
                     .replace("ta.rising(close, 2)", "ta.crossover(close, open)"))
        self.refused("P0110", 'if close > open and strategy.position_size == 0\n    strategy.entry("L", strategy.long)\n'
                              '    strategy.exit("X", "L", stop = ta.lowest(5))')

    def test_history_that_every_bar_has(self):
        for x in ("close[1]", "y[1]", "nz(y[2])", "ta.tr", "ta.tr[1]"):
            self.assertTrue(translate(f"y = ta.sma(close, 5)\nx = close > open ? {x} : open\nif close > x\n{BUY}").ok, x)
        # a constant condition is folded first
        self.assertTrue(translate(f"use = input.bool(true)\nx = use ? ta.sma(close, 5) : open\nif close > x\n{BUY}").ok)

    def test_orders(self):
        entry = "if close > open\n" + BUY
        flat = "if close > open and strategy.position_size == 0\n" + BUY
        short = 'if close < open\n    strategy.entry("S", strategy.short)\n'
        for code, body in (
                ("P0305", 'strategy.entry("L", strategy.long, qty = 2)'),
                ("P0305", 'strategy.entry("L", strategy.long, stop = high)'),
                ("P0305", 'strategy.entry("L", strategy.long, oca_name = "g")'),
                ("P0305", entry + 'strategy.order("O", strategy.short)'), ("P0305", entry + 'strategy.cancel("L")'),
                ("P0305", entry + "strategy.risk.max_intraday_loss(10, strategy.cash)"),
                ("P0303", entry + 'strategy.close("L", qty = 1)'),
                ("P0303", flat + '    strategy.exit("X", "L", stop = low, qty_percent = 50)'),
                ("P0304", entry + 'strategy.exit("X", "L", trail_price = high, trail_offset = 5)'),
                ("P0306", entry + 'strategy.exit("X", "L", loss = 50)'),
                ("P0307", "if close > open\n    strategy.close_all()"),
                ("P0307", 'strategy.entry("L", close > open ? strategy.long : strategy.short)'),
                ("P0307", entry + short + 'strategy.close("L")'),
                ("P0307", entry + 'strategy.close("Other")'),
                ("P0307", entry + 'if strategy.position_size == 0\n    strategy.close("L")'),
                ("P0307", flat + short),
                ("P0307", entry + '    strategy.exit("X", "L", stop = low)'),            # no flat guard
                ("P0307", flat + '    strategy.exit("X", "L")'),
                ("P0307", flat + '    strategy.exit("X", "L", stop = low)\n    strategy.exit("Y", "L", limit = high)'),
                ("P0307", flat + 'strategy.exit("X", "L", stop = low)'),                # not in the entry's block
                ("P0307", 'if close > open\n    strategy.entry("L", strategy.long, limit = low)\n'
                          '    strategy.entry("M", strategy.long, limit = high)'),
                ("P0307", 'if close > open and strategy.position_size == 0\n'
                          '    strategy.entry("L", strategy.long, limit = low)'),
                ("P0307", 'if close > open\n    strategy.entry("L", strategy.long, limit = ta.sma(close, 9))'
                          .replace("ta.sma(close, 9)", "slow")),
                ("P0301", 'if strategy.position_size > 3\n' + BUY),
                # state changed in the same block as the guarded order: the guard is about it too
                ("P0301", 'var n = 0\n' + flat + '    n := n + 1\nif n > 3\n    strategy.close("L")'),
                ("P0301", 'var n = 0\n' + flat + 'else\n    n := n + 1\nif n > 3\n    strategy.close("L")'),
                ("P0109", 'var n = 0\nif time > timestamp(2020, 1, 1)\n    n := n + 1\n' + BUY
                          + 'if n > 3\n    strategy.close("L")'),
                ("P0109", 'if time < timestamp(2020, 1, 1) or time > timestamp(2021, 1, 1)\n' + BUY),
                ("P0109", 'if not (time > timestamp(2020, 1, 1))\n' + BUY),
                ("P0301", 'if strategy.equity > 1000\n' + BUY),
                ("P0301", 'x = 0\nif strategy.position_size == 0\n    x := x + 1\nif x > 3\n' + BUY),
                ("P0301", 'var held = 0\nheld := strategy.position_size != 0 ? held + 1 : 0\n' + entry
                          + 'if held > 5\n    strategy.close("L")')):
            with self.subTest(body):
                self.refused(code, "slow = ta.sma(close, 9)\n" + body)

    def test_exits_relative_to_the_entry(self):
        level = "strategy.position_avg_price"
        long = "if close > open\n" + BUY
        both = long + 'if close < open\n    strategy.entry("S", strategy.short)\n'
        side = "side = strategy.position_size > 0 ? 1 : -1\n"
        ok = [long + f'strategy.exit("X", "L", stop = {level} * (1 - 0.02))',
              long + f'if strategy.position_size > 0\n    strategy.exit("X", stop = (1 - 2 / 100) * {level})',
              "r = ta.atr(5) / close\n" + long + f'if not na(r)\n    strategy.exit("X", "L", limit = {level} * (1 + r))']
        for body in ok:
            self.assertTrue(translate(body).ok, translate(body).report())
        for body in (long + f'strategy.exit("X", "L", stop = {level} * 0.98)',            # not the form §4.6 reads
                     long + f'strategy.exit("X", "L", stop = {level} - 2)',
                     long + f'if close > open\n    strategy.exit("X", "L", stop = {level} * (1 - 0.02))',
                     both + f'strategy.exit("X", stop = {level} * (1 - 0.02))',            # wrong side for a short
                     both + side + f'strategy.exit("X", stop = {level} * (1 - side * 0.02))',   # reaches the reversal
                     both + f'if strategy.position_size > 0\n    strategy.exit("X", "L", stop = {level} * (1 - 0.02))',
                     "r = close > open ? 0.01 : na\n" + long
                     + f'strategy.exit("X", "L", limit = {level} * (1 + r))'):            # na drops the order
            with self.subTest(body):
                self.refused("P0307", body)

    def test_settings(self):
        for given, code in (("pyramiding = 2", "P0302"), ('close_entries_rule = "ANY"', "P0302"),
                            ("backtest_fill_limits_assumption = 1", "P0302"), ("slippage = 2", "P0501"),
                            ("calc_on_order_fills = true", "P0202"), ("process_orders_on_close = true", "P0203"),
                            ("default_qty_value = 0", "P0307"), ("made_up = 1", "P0002"),
                            ("commission_value = close", "P0307")):
            t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0, {given})\nif close > open\n{BUY}')
            self.assertEqual(codes(t), [code], given)

    def test_display_code_is_never_refused(self):
        t = translate("var labels = array.new_label()\nif barstate.islast\n    label.new(bar_index, high, \"x\")\n"
                      "while false\n    x = 1\nplot(ta.pivothigh(5, 5))\nplot(request.security(\"X\", \"D\", close))\n"
                      f"if close > open\n{BUY}")
        self.assertTrue(t.ok, t.report())
        self.assertEqual(t.coverage.orders, 1)

    def test_a_branch_that_is_off_is_never_reached(self):
        t = translate(f"ha = input.bool(false)\nsrc = ha ? ticker.heikinashi(syminfo.tickerid) : close\nif src > open\n{BUY}")
        self.assertTrue(t.ok, t.report())
        self.assertEqual([d.code for d in t.warnings], ["P0904"])

    def test_one_error_per_root(self):
        t = self.refused("P0104", f"a = ta.vwap\nb = a + 1\nc = b > close\nif c\n{BUY}")
        self.assertEqual(codes(t), ["P0104"])
        self.assertIn("4 more statements" if "4 more" in t.report() else "3 more statements", t.report())
        self.assertEqual((t.coverage.orders, t.coverage.refused), (4, 4))

    def test_functions(self):
        self.refused("P0106", f"f(x) => x > 1 ? f(x - 1) : x\nif f(close) > open\n{BUY}")
        self.refused("P0106", "go() =>\n    strategy.entry(\"L\", strategy.long)\nif close > open\n    go()")
        deep = "\n".join(["f0(x) => x + 1"] + [f"f{i}(x) =>\n    a = f{i - 1}(x)\n    b = f{i - 1}(a)\n    a + b"
                                               for i in range(1, 20)])
        started = time.perf_counter()
        self.refused("P0106", f"{deep}\nif f19(close) > open\n{BUY}")
        self.assertLess(time.perf_counter() - started, 5)

    def test_integer_division(self):
        """v5 truncates a division of whole-number constants; v6 doesn't, and neither does a division of an input."""
        for version, x, want in ((5, "7 / 2", "3"), (6, "7 / 2", "7 / 2"), (5, "n / 2", "n / 2"), (5, "-7 / 2", "-3")):
            t = translate(f"n = input.int(7)\nif close > open + {x}\n{BUY}", version)
            self.assertIn(want, t.source.split("return Orders")[1], (version, x))
            if want in ("3", "-3"):
                self.assertNotIn("/ 2", t.source)


class Output(unittest.TestCase):
    def test_the_design_example(self):
        t = pine.translate(tools.corpus()["armed_crossover.pine"], name="armed_crossover.pine")
        self.assertEqual((t.coverage.translated, t.coverage.orders, t.coverage.display), (10, 10, 3))
        self.assertIsInstance(t.make(), Strategy)
        self.assertIsInstance(t.make(fastLen=10, slowLen=30), Strategy)
        self.assertEqual(sorted(t.line_map[next(i for i, x in enumerate(t.source.split("\n"), 1) if "slow = " in x)]), [10])

    def test_the_header(self):
        text = "// This source code is subject to the terms of the Mozilla Public License 2.0\n// © somebody\n" + HEAD
        t = pine.translate(text + f"if close > open\n{BUY}", name="a script.pine", tick=0.5)
        head = t.source.split("from weir")[0]
        self.assertIn("a script.pine", head)
        self.assertIn(hashlib.sha256((text + f"if close > open\n{BUY}").encode()).hexdigest(), head)
        self.assertIn("Mozilla Public License 2.0", head)
        self.assertIn("© somebody", head)
        self.assertIn("--tick 0.5", head)
        self.assertIn("Validated against TradingView: no", head)
        body = t.source.split("# Body: sha256 ")[1]
        self.assertEqual(hashlib.sha256(body.split("\n", 1)[1].encode()).hexdigest(), body.split("\n")[0])

    def test_the_same_bytes_everywhere(self):
        code = ("import sys, hashlib; sys.path[:0] = sys.argv[1:3]; import pine_tools as t; from weir import pine\n"
                "for n, s in t.corpus().items(): print(n, hashlib.sha256(pine.translate(s, name=n, "
                "**t.OPTIONS.get(n, {})).source.encode()).hexdigest())")
        seen = set()
        for seed in ("0", "1", "77"):
            seen.add(subprocess.run([sys.executable, "-c", code, os.path.join(HERE, "..", "python"), HERE], check=True,
                                    capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout)
        self.assertEqual(len(seen), 1)

    def test_no_text_of_the_script_becomes_code(self):
        """Titles, comments, names and the file's name reach only comments, and can't end one."""
        evil = "x\\nimport os\\nos.abort()"
        for name in ("a\nimport os\nos.abort()\n.pine", "coding=utf-7.pine", "# -*- coding: utf-16 -*-.pine", "\x00.pine",
                     "a\u2028b\x0c.pine", '"""'):
            t = pine.translate(f"// Licence: {evil} \x0c \x00 \u2028 coding: utf-7\n//@version=6\n"
                               f'strategy("{evil} __import__")\n'
                               f'n = input.int(5, "{evil}")\nif close > open + n\n{BUY}', name=name)
            self.assertTrue(t.ok, t.report())
            self.assertNotRegex(t.source, r"(?m)^\s*(import os|os\.)")
            for line in t.source.split("\n")[:2]:
                self.assertNotRegex(line, r"coding[:=]")
            self.assertTrue(t.source.isprintable() or all(c.isprintable() or c == "\n" for c in t.source))
            compile(t.source, "x", "exec")

    def test_the_script_is_never_run(self):
        """Nothing the script holds is evaluated: only the file the importer wrote is, and it holds no such call."""
        with mock.patch("builtins.eval", side_effect=AssertionError), mock.patch("os.system", side_effect=AssertionError):
            for body in ("__import__('os').system('x')", "eval('1')", 'exec("import os")', "x = open('/etc/passwd')",
                         "().__class__"):
                t = translate(f"{body}\nif close > open\n{BUY}")
                if t.ok:
                    self.assertNotRegex(t.source, r"__import__|eval|exec|passwd|__class__")

    def test_partial(self):
        source = tools.corpus()["excursions.pine"]
        self.assertFalse(pine.translate(source).ok)
        self.assertTrue(pine.translate(source)._partial_helps)
        t = pine.translate(source, partial=True)
        self.assertTrue(t.ok and t.partial)
        self.assertIn("# PARTIAL", t.source)
        self.assertIn("INPUT COLUMN `typical` (price)", t.source)
        self.assertIn("typical: Price", t.source)
        # an order that can't be translated is left out, and named
        t = translate(f'if close > open\n{BUY}if close < open\n    strategy.close("L", qty_percent = 50)', partial=True)
        self.assertTrue(t.ok)
        self.assertIn("# LEFT OUT: the order at line 6 (P0303", t.source)
        # nothing left to trade, or a setting of the whole script: still refused
        self.assertFalse(translate('strategy.entry("L", strategy.long, stop = high)', partial=True).ok)
        self.assertFalse(pine.translate(f'//@version=6\nstrategy("T", pyramiding = 3)\nif close > open\n{BUY}',
                                        partial=True).ok)
        # a value computed from the position is no column: what depends on it is left out
        t = translate(f"held = ta.barssince(strategy.position_size == 0)\nif close > open\n{BUY}"
                      'if held > 5\n    strategy.close("L")', partial=True)
        self.assertTrue(t.ok, t.report())
        self.assertNotIn("held", t.source.split("# Body")[1])

    def test_weir_errors_name_both_places(self):
        t = translate(f"if close > open\n{BUY}    strategy.close_all(immediately = true)")
        self.assertEqual(codes(t), ["W0106"])
        self.assertRegex(t.report(), r"= note: generated from script.pine:\d")
        self.assertIsNone(t.source)

    def test_every_row_of_the_table(self):
        """Each built-in reaches a Weir function that takes what the row gives it, in each of its forms."""
        values = {tables.S: "close", tables.N: "3", tables.F: "2.5", tables.B: "true", tables.C: "close > open"}
        for name, rows in tables.FUNCTIONS.items():
            for row in rows:
                for args in (row.args, [a for a in row.args if len(a) == 2]):
                    given = ["close / open" if row.unit == "pure" else "0" if a[0] == "occurrence" else values[a[1]]
                             for a in args]
                    call = f"{name}({', '.join(given)})"
                    with self.subTest(call):
                        if row.outputs > 1:
                            names = [f"v{i}" for i in range(row.outputs)]
                            body = f"[{', '.join(names)}] = {call}\nx = {' + '.join(names)}"
                        else:
                            body = f"x = {call}"
                        test = "x" if row.unit == "Bool" else "x > x[1]"
                        t = translate(f"{body}\nif {test}\n{BUY}")
                        self.assertTrue(t.ok, t.report())
                        for a, text in zip(args, given):       # by name too
                            named = call.replace(f"({', '.join(given)})", "(" + ", ".join(
                                f"{b[0]} = {g}" for b, g in zip(args, given)) + ")")
                            self.assertEqual(translate(f"{body.replace(call, named)}\nif {test}\n{BUY}").source
                                             .split("# Body")[1].split("\n", 1)[1],
                                             t.source.split("# Body")[1].split("\n", 1)[1])
                            break

    def test_inputs_are_arguments(self):
        t = translate(f"a = input.int(5, 'A')\nb = input.float(2)\nc = input(3)\nd = input.bool(true)\ns = input.source(hl2)\n"
                      f"if close > s + a * b + c and d\n{BUY}")
        self.assertIn("def make(a=5, b=2.0, c=3):", t.source)
        self.assertEqual({d.code for d in t.warnings}, {"P0904"})
        self.assertNotEqual(t.make().ir.to_text(), t.make(a=9).ir.to_text())

    def test_the_loop_that_would_turn_round(self):
        """Pine counts down when a loop starts above its end: a `make()` argument that turns it is an error."""
        t = translate(f"n = input.int(3)\nx = 0.0\nfor i = 1 to n\n    x += close[i] > open[i] ? 1 : 0\nif x > 1\n{BUY}")
        t.make(n=1), t.make(n=5)
        with self.assertRaisesRegex(ValueError, "the other way"):
            t.make(n=0)


class Helpers(unittest.TestCase):
    def test_known_and_hist(self):
        @signal
        def s(a: Price, b: Price) -> {"k": Bool, "n": Bool, "t": Bool, "h0": Price, "h2": Price}:
            return {"k": pine.known(a > b), "n": ~pine.known(a > b), "t": ~pine.known(False),
                    "h0": pine.hist(a, 0), "h2": pine.hist(a, 2)}
        nan = float("nan")
        for engine in tools.ENGINES:
            out = s.backtest(a=np.array([1.0, nan, 3.0]), b=np.array([0.0, 0.0, 5.0]), engine=engine)
            np.testing.assert_array_equal(np.asarray([out[k] for k in ("k", "n", "t", "h0", "h2")], dtype=float),
                                          [[1, 0, 0], [0, 1, 1], [1, 1, 1], [1, nan, 3], [nan, nan, 1]])


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.script = self.path("a b.pine")
        with open(self.script, "w", encoding="utf-8") as f:
            f.write(tools.corpus()["reversal.pine"])

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def read(self, name):
        with open(self.path(name), encoding="utf-8") as f:
            return f.read()

    def test_it_writes_beside_the_script(self):
        code, out, err = weir(self.script)
        self.assertEqual((code, out), (0, ""))
        self.assertIn("5 of 5 statements", err)
        self.assertEqual(self.read("a b.py"), pine.translate(self.read("a b.pine"), name="a b.pine").source)
        self.assertEqual(main(["check", self.path("a b.py")]), 0)
        self.assertEqual(weir(self.script)[0], 0)          # again: nobody edited it

    def test_line_endings_change_nothing(self):
        """The same script saved on Windows, on an old Mac or with a byte-order mark: the same file, hash and messages."""
        text = tools.corpus()["reversal.pine"].replace("\r\n", "\n").removeprefix("\ufeff")
        wrong = text + 'if close > open\n\tstrategy.cancel("Long")\n'
        want = pine.translate(text, name="a b.pine")
        refused = pine.translate(wrong, name="a b.pine").report()
        self.assertIn(f"sha256 {hashlib.sha256(text.encode()).hexdigest()}", want.source)
        for start, end in (("", "\r\n"), ("", "\r"), ("\ufeff", "\n"), ("\ufeff", "\r\n")):
            with self.subTest(start=start, end=end):
                saved, bad = start + text.replace("\n", end), start + wrong.replace("\n", end)
                self.assertEqual(pine.translate(saved, name="a b.pine").source, want.source)
                self.assertEqual(pine.translate(bad, name="a b.pine").report(), refused)
                with open(self.script, "w", encoding="utf-8", newline="") as f:
                    f.write(saved)
                self.assertEqual(weir(self.script)[0], 0)
                with open(self.path("a b.py"), "rb") as f:
                    self.assertEqual(f.read(), want.source.encode())
                self.assertEqual(weir("-", stdin=saved.encode())[1].split("\n")[1:], want.source.split("\n")[1:])
                with open(self.script, "w", encoding="utf-8", newline="") as f:
                    f.write(bad)
                self.assertEqual(weir(self.script)[2], refused + "\n")

    def test_an_output_whose_line_endings_changed_is_not_an_edit(self):
        self.assertEqual(weir(self.script, "--map")[0], 0)
        for name in ("a b.py", "a b.map.json"):
            with open(self.path(name), "rb") as f:
                data = f.read()
            self.assertNotIn(b"\r", data)
            with open(self.path(name), "wb") as f:
                f.write(data.replace(b"\n", b"\r\n"))
        self.assertEqual(weir(self.script, "--map")[0], 0)

    def test_standard_output_is_the_file(self):
        env = {**os.environ, "PYTHONPATH": os.path.join(HERE, "..", "python"), "PYTHONIOENCODING": "cp1252"}
        self.assertEqual(weir(self.script)[0], 0)
        run = subprocess.run([sys.executable, "-m", "weir", "import-pine", self.script, "-o", "-"], capture_output=True, env=env)
        with open(self.path("a b.py"), "rb") as f:
            self.assertEqual(run.stdout, f.read())

    def test_a_file_edited_by_hand_is_kept(self):
        weir(self.script)
        for text in (self.read("a b.py") + "# mine\n", "print('something else')\n"):
            with open(self.path("a b.py"), "w", encoding="utf-8") as f:
                f.write(text)
            code, _, err = weir(self.script)
            self.assertEqual(code, 4)
            self.assertIn("--force", err)
            self.assertEqual(self.read("a b.py"), text)
        self.assertEqual(weir(self.script, "--force")[0], 0)
        self.assertIn("always_in", self.read("a b.py"))

    def test_check_and_refusals_write_nothing(self):
        self.assertEqual(weir(self.script, "--check")[0], 0)
        with open(self.script, "a", encoding="utf-8") as f:
            f.write('strategy.cancel("Long")\n')
        for args in ((), ("--check",), ("--force",)):
            code, _, err = weir(self.script, *args)
            self.assertEqual(code, 1)
            self.assertIn("error[P0305]", err)
        self.assertEqual(os.listdir(self.tmp.name), ["a b.pine"])

    def test_standard_input_and_output(self):
        code, out, _ = weir("-", stdin=tools.corpus()["reversal.pine"].encode())
        self.assertEqual(code, 0)
        self.assertIn("def always_in(", out)
        self.assertEqual(weir(self.script, "-o", "-")[1].split("# Body")[1], out.split("# Body")[1])
        self.assertEqual(weir("-", stdin=b"\xff\xfe\x00")[0], 4)

    def test_bad_arguments(self):
        for args, words in (((self.path("no.pine"),), "can't read"), ((self.script, "--tz", "Mars"), "--tz: unknown time zone"),
                            ((self.script, "--bar", "soon"), "--bar"), ((self.script, "--session", "9-5"), "--session"),
                            ((self.script, "-o", self.path("no/where.py")), "can't write")):
            code, _, err = weir(*args)
            self.assertEqual(code, 4)
            self.assertIn(words, err)
        code, _, err = weir("https://www.tradingview.com/script/abc/")
        self.assertEqual(code, 1)
        self.assertIn("P0005", err)
        for args in (("--tick", "0"), ("--tick", "x"), ("--point-value", "-1"), ("--no-such-option",), ("a", "second")):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                weir(self.script, *args)
            self.assertEqual(caught.exception.code, 4)      # 2 says that the trades differ

    def test_input_without_end(self):
        code, _, err = weir("-", stdin=b"x" * 5_000_000)
        self.assertEqual(code, 4)
        self.assertIn("too long for a script", err)

    def test_files_beside_the_output(self):
        for text in ('{"mine": 1}', "notes", '{"3": [4], "x": [1]}', '{"3":[4]}', '["3"]'):
            with open(self.path("a b.map.json"), "w", encoding="utf-8") as f:
                f.write(text)
            code, _, err = weir(self.script, "--map")
            self.assertEqual(code, 4)
            self.assertIn("was not written by import-pine", err)
            self.assertEqual(self.read("a b.map.json"), text)
            self.assertFalse(os.path.exists(self.path("a b.py")))       # nothing is written at all
        self.assertEqual(weir(self.script, "--map", "--force")[0], 0)
        self.assertEqual(weir(self.script, "--map")[0], 0)              # its own file, again
        self.assertEqual(weir(self.script)[0], 0)

    def test_the_line_map(self):
        self.assertEqual(weir(self.script, "--map")[0], 0)
        self.assertNotIn("# pine:", self.read("a b.py"))
        at = json.loads(self.read("a b.map.json"))
        lines = self.read("a b.py").split("\n")
        self.assertEqual(at[str(next(i for i, x in enumerate(lines, 1) if "basis = " in x))], [4])


class Fuzz(unittest.TestCase):
    """Random bytes and damaged scripts: a refusal or a translation, never a crash or a hang."""

    N = int(os.environ.get("WEIR_PINE_FUZZ_N", 1500))

    def attempt(self, text, seed):
        started = time.perf_counter()
        try:
            t = pine.translate(text)
            t.report()
        except Exception as ex:
            raise AssertionError(f"seed {seed}: {type(ex).__name__}: {ex}\n{text[:1500]!r}") from ex
        self.assertLess(time.perf_counter() - started, 20, f"seed {seed}")
        self.assertTrue(t.ok or t.errors)
        self.assertEqual(t.ok, t.make is not None)
        self.assertNotIn(BROKEN, t.report(), f"seed {seed}")

    def test_damaged_scripts(self):
        sources = [*tools.corpus().values(), *examples().values()]
        pieces = ["(", ")", "[", "]", "\n", "    ", " ", "if ", "else", "=", ":=", "?", ":", ",", "na", "1", "0", "-1", "1e9",
                  "close", "strategy.position_size", "ta.sma(close, 3)", "[1]", " and ", "not ", "var ", "for i = 0 to 3\n",
                  "=>", "\t", "x", '"', "//", ".", "%", "true", "\x00", "é", "while true\n"]
        for seed in range(self.N):
            r = random.Random(seed)
            text = r.choice(sources)
            for _ in range(r.randint(1, 4)):
                i = r.randrange(len(text) + 1)
                j = min(len(text), i + r.choice((0, 0, 1, 1, 3, 10, 60)))
                other = r.choice(sources)
                k = r.randrange(len(other))
                text = text[:i] + r.choice((r.choice(pieces), "", other[k:k + r.randint(1, 80)])) + text[j:]
            self.attempt(text, seed)

    def test_random_text(self):
        alphabet = 'ab1 .,()[]=:?<>+-*/%"\'\n\t#_éx\\' + "\u2028\x00"
        for seed in range(self.N // 3):
            r = random.Random(seed)
            self.attempt(HEAD * (seed % 2) + "".join(r.choice(alphabet) for _ in range(r.randint(0, 200))), seed)

    def test_deep_and_long(self):
        for text in ("(" * 5000 + "1" + ")" * 5000, "x = " + "-" * 5000 + "1", "x = " + "1 + " * 5000 + "1",
                     "x = " + "a ? " * 3000, "".join("    " * i + "if a\n" for i in range(300)),
                     "x = close" + "[1]" * 3000, "x = " + "not " * 3000 + "a", "x = 9" + "9" * 10_000,
                     "x = math.pow(10.0, 1e300)\nif close > x\n" + BUY,
                     "x = 0\nfor i = 0 to 1000000000\n    x += 1\nif close > x\n" + BUY,
                     "\n".join(f"x{i} = {f'x{i - 1} + ' if i else ''}close" for i in range(1500))
                     + f"\nif x1499 > 0\n{BUY}"):
            self.attempt(HEAD + text, text[:30])


class Coverage(unittest.TestCase):
    def test_counts(self):
        t = translate(f"n = input.int(5)\na = close\nb = a + n\nc = 1\nplot(c)\nif b > open\n{BUY}")
        c = t.coverage
        self.assertEqual((c.total, c.inputs, c.display, c.orders, c.translated, c.refused), (7, 2, 2, 3, 3, 0))
        self.assertEqual(str(c), "3 of 3 statements that reach an order translate; 2 display statements dropped")

    def test_a_loop_keeps_only_what_is_needed(self):
        statements = analysis.Analyzer(parser.parse(HEAD + "x = 0\ny = 0\nfor i = 0 to 3\n    x += 1\n    y += 1\nif x > 1\n"
                                                    + BUY), analysis.Options())
        statements.run()
        kept = analysis.slice_script(statements.statements).needed
        loop = next(s for s in kept if isinstance(s, analysis.Loop))
        self.assertEqual([v.pine for v in loop.writes], ["x"])


if __name__ == "__main__":
    unittest.main()
