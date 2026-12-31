"""Scripts an independent review of the importer found accepted and wrong, or crashing (design 0033, §9.2). Each is now
either refused or trades as the reference interpreter does; the variants beside them are the same fault in another
place."""

import os
import random
import re
import sys
import time
import unittest
import warnings
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pine_interp  # noqa: E402
import pine_tools as tools  # noqa: E402
from weir import pine  # noqa: E402
from weir.pine import analysis, ssa  # noqa: E402
from weir.pine import tables as T  # noqa: E402
from weir.pine.importer import BROKEN  # noqa: E402

BUY = '\n    strategy.entry("L", strategy.long)\n'
SELL = 'over = ta.crossunder(close, ta.sma(close, 9))\nif over\n    strategy.close("L")\n'
FLIP = 'else\n    strategy.close("L")\n'
NESTED = """x = if close > open
    if close > close[1]
        1.0
    else
        2.0
else
    3.0
"""


def script(body, version=6) -> str:
    return f'//@version={version}\nstrategy("T", margin_long = 0, margin_short = 0)\n{body}'


# name -> (script, the code it is refused with, or None: it translates and makes Pine's trades)
CASES = {
    "a guard's variable that changes later": (script(
        "x = close > open\ngo = x and strategy.position_size == 0\nx := close < open\nif go" + BUY + SELL), "P0301"),
    "a guard's variable that doesn't": (script(
        "x = close > open\nx := x and high > high[1]\ngo = x and strategy.position_size == 0\nif go" + BUY + SELL), None),
    "a level's variable that changes later": (script(
        "r = 0.02\nsl = strategy.position_avg_price * (1 - r)\nr := 0.05\nif close > open" + BUY
        + 'if strategy.position_size > 0\n    strategy.exit("X", "L", stop = sl)'), "P0307"),
    "a guard changed in a loop": (script(
        "go = strategy.position_size == 0\nfor i = 0 to 1\n    if close[i] > open[i]\n        go := false\nif go" + BUY
        + SELL), "P0301"),
    "a limit changed in a loop": (script(
        "s = ta.sma(close, 30)\np = close\nfor i = 0 to 1\n    p := s\nif close > open\n"
        '    strategy.entry("L", strategy.long, limit = p)\n' + SELL), "P0307"),
    "a name assigned above its declaration": (script(
        "var bool up = false\nif close > open\n    up := close > close[1]\n    step := step + 1\nvar int step = 0\nif up"
        + BUY + "if step == 3\n    strategy.close(\"L\")"), "P0002"),
    "a name assigned and never declared": (script("other := close\nif close > open" + BUY + SELL), "P0002"),
    "a name declared twice in one block": (script("other = close\nother = open\nif close > open" + BUY + SELL), "P0002"),
    "an average of what is na on its first bars only": (script(
        "rise = ta.change(close)\nup = math.sum(na(rise) ? na : rise > 0 ? close : 0, 5)\nif up > close * 3" + BUY
        + SELL), None),
    "an average of what is na now and then": (script(
        "up = math.sum(close > open ? na : close, 5)\nif up > close * 3" + BUY + SELL), "P0109"),
    "a variable named on": (script(
        "var bool on = false\nvar float lv = 0\nif close > open\n    on := lv < close\n    lv := on ? close : open\n"
        "if on and lv > close[1]" + BUY + SELL), None),
    "a condition named on": (script(
        "on = close > open\nvar float lv = close\nif on\n    lv := close\nif close > lv - 1 and on" + BUY + SELL), None),
    "a variable named started": (script(
        "started = not (close < open)\nvar float lv = close\nif started\n    lv := (lv + close) / 2\nif close > lv" + BUY
        + SELL), None),
    "a variable named x_prev": (script(
        "var float x = 100.0\nfloat x_prev = nz(x[1], 100.0) * 1.01\n"
        "x := close > x_prev ? high : nz(x[1], 100.0) * 0.99\nif x > x_prev" + BUY + FLIP), None),
    "a variable named x_prev2": (script(
        "x = 0.0\nx_prev2 = nz(x[3], 1.0)\nx := close > open ? nz(x[2]) + 1 : x_prev2 * 0.5\nif x > 1" + BUY + FLIP), None),
    "a state named x_prev": (script(
        "var float x = 1.0\nvar float x_prev = 2.0\nif close > open\n    x := x_prev + 0.5\n    x_prev := x[1] * 0.7\n"
        "if x > 2" + BUY + FLIP), None),
    "a name with an underscore before it": (script(
        "_x = close > open ? 1 : 0\nvar x = 0\nx := _x == 1 ? x + 1 : 0\n_y = x > 1\nif _y" + BUY + FLIP), None),
    "assignments read after later ones": (script(
        "var s = 0.0\nx = close\nr = x - s\nx := s * 2\na = x + 1\nx := open\nz = high - low + x\ns := s * 0.5 + z * 0.5\n"
        "b = a - x\nif r > b * 0.01" + BUY + FLIP), None),
    "a loop between assignments": (script(
        "var s = close\nx = close\nfor i = 1 to 3\n    x := x + close[i]\nr = x - s\nx := open\nz = high - low\n"
        "s := s * 0.9 + close * 0.1 + z\nif r > s * 2" + BUY + FLIP), None),
    "x[0] in a loop, reassigned below": (script(
        "x = close\ns = 0.0\nfor i = 0 to 2\n    s := s + x[i]\nx := open\nif s / 3 > x" + BUY + FLIP), "P0102"),
    "x[n] with n = 0, reassigned below": (script(
        "n = input.int(0)\nx = close\ny = x[n]\nx := open\nif y > x" + BUY + FLIP), "P0102"),
    "x[i] in a loop, never reassigned": (script(
        "x = close * 2\ns = 0.0\nfor i = 0 to 2\n    s := s + x[i]\nif s / 6 > open" + BUY + FLIP), None),
    "a loop that reads the last bar's result": (script(
        "a = close\nfor i = 1 to 2\n    a := a[1] * 0.5 + close[i] * 0.5\nif a > close" + BUY + FLIP), "P0103"),
    "a block inside a block's value": (script(NESTED + "if x == 1" + BUY + FLIP), None),
    "a block inside a function's value": (script(
        "f(a) =>\n    if a > open\n        if a > high[1]\n            3\n        else\n            2\n    else\n        1\n"
        "if f(close) == 2" + BUY + FLIP), None),
    "a loop as a block's value": (script(
        "x = if close > open\n    s = 0.0\n    for i = 0 to 1\n        s := s + 1\nelse\n    3.0\nif x == 2" + BUY + FLIP),
        "P0103"),
    "orders in a function whose value is unused": (script(
        'enter(c) =>\n    if c\n        strategy.entry("S", strategy.short)\n    close\ny = enter(close < open)\nplot(y)\n'
        "if close > open" + BUY), "P0106"),
    "orders in a plot": (script(
        'enter(c) =>\n    if c\n        strategy.entry("S", strategy.short)\n    close\nplot(enter(close < open))\n'
        "if close > open" + BUY), "P0106"),
    "orders in a method": (script(
        'method go(float c) =>\n    if c > open\n        strategy.entry("S", strategy.short)\n    c\nclose.go()\n'
        "if close > open" + BUY), "P0106"),
    "orders in a statement's branch": (script(
        'enter() =>\n    strategy.entry("S", strategy.short)\n    close\nclose < open ? enter() : close\nif close > open'
        + BUY), "P0106"),
    "a function defined twice": (script(
        "f(x) => x + 1\nf(x, y) => x - y\nif f(close) > open + 1" + BUY + FLIP), "P0106"),
    "the chart's timeframe as text": (script(
        'x = timeframe.period == "60" ? 3 : 1\nif close > open + x' + BUY + FLIP), "P0105"),
    "the chart's symbol in a condition": (script(
        'x = close\nif syminfo.ticker != "AAPL"\n    x := open\nif x > close[1]' + BUY + FLIP), "P0105"),
    "v5 division of a float": (script("float n = 5\nif close > open + n / 2" + BUY + FLIP, 5), "P0109"),
    "v5 division in a function": (script("f(float n) => n / 2\nif close > open + f(5)" + BUY + FLIP, 5), "P0109"),
    "v5 division of numbers": (script("if close > open + 5 / 2" + BUY + FLIP, 5), None),
    "v5 division of an input": (script("h = input.int(5) / 2\nif close > open + h" + BUY + FLIP, 5), None),
    "v5 division without a remainder": (script("n = 6\nif close > open + n / 2" + BUY + FLIP, 5), None),
    "v5 division of a chosen number": (script(
        "use = input.bool(true)\nn = use ? 5 : 3\nif close > open + n / 2" + BUY + FLIP, 5), "P0109"),
    "an exit before its entry": (script(
        'if close > open and strategy.position_size == 0\n    strategy.exit("X", "L", stop = low - 1), '
        'strategy.entry("L", strategy.long)'), "P0307"),
    "a direction in a calculation": (script("d = strategy.long\nif close * d > open" + BUY), "P0307"),
    "a loop that does nothing": (script(
        "k = 1.0\nfor i = 0 to 2\n    k := k\nif close > open * k" + BUY + FLIP), None),
    "a loop inside a loop, bounded by it": (script(
        "s = 0\nfor i = 0 to 3\n    for j = i to 2\n        s := s + 1\nif close > open + s" + BUY), "P0103"),
    "a loop that moves its own end": (script(
        "n = 3\ns = 0\nfor i = 0 to n\n    n := 6\n    s := s + 1\nif close > open + s" + BUY), "P0103"),
    "nested loops": (script(
        "s = 0.0\nfor i = 0 to 1\n    for j = 0 to 2\n        s := s + (close[i] > open[j] ? 1 : 0)\nx = s\ns := x - 1\n"
        "if x > 3 and s < 5" + BUY + FLIP), None),
    "an average that Pine skips bars in": (script(
        "up = close > open ? close - open : na\nif ta.sma(up, 5) > 1" + BUY), "P0109"),
    "an average over a state that can be na": (script(
        "x = close\nif close > open\n    x := na\nif ta.ema(x, 5) > open" + BUY), "P0109"),
    "an average over na made into a number": (script(
        "up = close > open ? close - open : na\nif ta.sma(nz(up), 5) > 1" + BUY + FLIP), None),
    "an average over a level not yet set": (script(
        "var float level = na\nif close > high[1]\n    level := close\nif ta.sma(level, 3) > close" + BUY + FLIP), None),
    "a script that stops itself": (script(
        'if close > open * 2\n    runtime.error("no")\nif close > open' + BUY), "P0109"),
    "date limits on one side only": (script(
        "if close > open and time > timestamp(2020, 1, 1)" + BUY + 'if close < open\n'
        '    strategy.entry("S", strategy.short)'), "P0109"),
}


class Review(unittest.TestCase):
    def test_every_case(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, (source, code) in CASES.items():
                with self.subTest(name):
                    t = pine.translate(source)
                    self.assertNotIn(BROKEN, t.report())
                    if code is not None:
                        self.assertEqual({d.code for d in t.errors}, {code}, t.report())
                        continue
                    self.assertTrue(t.ok, t.report())
                    count = 0
                    for seed in range(4):
                        for gaps in (0.0, 0.04):
                            df = tools.bars(250, seed, gaps)
                            want = pine_interp.run(source, df)
                            for engine in tools.ENGINES:
                                got = tools.weir_trades(t.make(), df, engine)
                                self.assertEqual(got, (want.trades, want.open), f"{source}\n{t.source}")
                            count += len(want.trades)
                    self.assertGreater(count, 3, source)

    def test_an_input_that_chooses_a_block(self):
        t = pine.translate(script("n = input.int(9)\nx = if n > 5\n    ta.sma(close, 3)\nelse\n    open\nif close > x" + BUY))
        self.assertEqual([d.code for d in t.warnings], ["P0904"])
        self.assertIn("def make():", t.source)
        t = pine.translate('//@version=6\nq = input.int(3)\nstrategy("T", margin_long = 0, margin_short = 0, default_qty_value = q)\nif close > open + q' + BUY)
        self.assertEqual([d.code for d in t.warnings], ["P0904"])
        self.assertIn("def make():", t.source)

    def test_margin_in_v6(self):
        text = '//@version={}\nstrategy("T"{})\nif close > open' + BUY
        percent = ", default_qty_type = strategy.percent_of_equity, default_qty_value = "
        for version, settings, want in (
                (6, "", 1), (6, ", default_qty_value = 5", 1), (6, percent + "100", 1), (6, percent + "50", 1),
                (6, ", margin_long = 0", 1), (6, ", margin_long = 0, margin_short = 0", 0),
                (6, ", margin_long = 50, margin_short = 0", 1), (5, "", 0), (5, percent + "100", 0)):
            t = pine.translate(text.format(version, settings))
            self.assertEqual([d.code for d in t.warnings], ["P0903"] * want, settings)


class Partial(unittest.TestCase):
    def translate(self, body):
        t = pine.translate(script(body), partial=True)
        self.assertNotIn(BROKEN, t.report())
        self.assertTrue(t.ok, t.report())
        return t.source.split("# Body")[1]

    def test_one_refused_value_of_a_loop(self):
        text = self.translate("arr = array.new_float(5, 1.0)\ntot = 0.0\ncnt = 0.0\nfor i = 0 to 3\n"
                              "    tot := tot + array.get(arr, i)\n    cnt := cnt + close[i]\nif close > tot + cnt / 4" + BUY)
        self.assertIn("cnt = cnt + hist(close, i)", text)
        self.assertRegex(text, r"tot: \w+\)")

    def test_a_column_shares_its_name_with_nobody(self):
        text = self.translate("f(k) =>\n    y = k + 1\n    y * 1.0\nz = f(close)\ny = ta.linreg(open, 5, 0)\nif y > z" + BUY)
        self.assertRegex(text, r"\by: Price\)")
        self.assertNotRegex(text, r"(?m)^ +y = ")

    def test_a_function_called_twice(self):
        text = self.translate("f(k) =>\n    y = ta.linreg(k, 5, 0)\n    y + 1\nif f(close) > f(open)" + BUY)
        names = re.search(r"close: Price, (\w+): \w+, (\w+): \w+\)", text).groups()
        self.assertEqual(len(set(names)), 2)


class Hostile(unittest.TestCase):
    """Input made to hurt: it fails with a message, fast, and nothing of it reaches the terminal or the code."""

    def twice(self, first, line, last) -> str:
        lines = "\n".join(line.format(i=i, j=i + 1) for i in range(60))
        return script(f"{first}\n{lines}\nif {last}{BUY}{SELL}")

    def test_it_fails_fast(self):
        many = "\n".join(f"var v{i} = 0.0\nv{i} := v{i} + close" for i in range(1500))
        cases = {
            "a guard that doubles": (self.twice("b0 = strategy.position_size == 0", "b{j} = b{i} and b{i}",
                                                "b60 and close > open"), "P0106"),
            "a function that doubles": (self.twice("f0(x) => x + 1", "f{j}(x) => f{i}(x) + f{i}(x)", "close > f60(1)"),
                                        "P0106"),
            "a number that squares": (self.twice("a0 = 99", "a{j} = a{i} * a{i}", "close > a60"), "P0109"),
            "a text that doubles": (self.twice('a0 = "xx"', "a{j} = a{i} + a{i}", 'a60 == "x"'), "P0105"),
            "a level that doubles": (script(
                "b0 = strategy.position_avg_price\n" + "\n".join(f"b{i + 1} = b{i} + b{i}" for i in range(60))
                + "\nif close > open" + BUY + 'if strategy.position_size > 0\n    strategy.exit("X", "L", stop = b60)'), "P0106"),
            "many variables": (script(many + "\ns = 0.0\n" + "\n".join(f"s := s + v{i}" for i in range(1500))
                                      + "\nif s > 1" + BUY + SELL), "P0106"),
            "a chain of lines": (script("v0 = close\n" + "\n".join(f"v{i + 1} = v{i} * 0.5" for i in range(3000))
                                        + "\nif v3000 > 1" + BUY + SELL), "P0106"),
            "brackets": (script("if " + "(" * 100_000 + "close > 1" + ")" * 100_000 + BUY), "P0002"),
            "operators": (script("if close > 1" + " and close > 1" * 50_000 + BUY), "P0002"),
            "a line of errors": (script("a = 1" + ", a = 1" * 20_000 + "\nif close > open" + BUY), "P0002"),
            "a huge number": (script("if close > " + "9" * 5000 + BUY), "P0002"),
            "a loop without end": (script("s = 0.0\nfor i = 1 to 999999999999\n    s := s + 1\nif s > 1" + BUY), "P0103"),
            "too long": (script("//" + "a" * 1_000_000 + "\nif close > open" + BUY), "P0002")}
        for name, (source, code) in cases.items():
            for partial in (False, True):
                with self.subTest(name, partial=partial):
                    started = time.perf_counter()
                    t = pine.translate(source, partial=partial)
                    text = t.report()
                    self.assertLess(time.perf_counter() - started, 20)      # exponential time would never end
                    self.assertNotIn(BROKEN, text)
                    self.assertLess(len(text), 100_000)
                    if not partial:
                        self.assertFalse(t.ok)
                        self.assertIn(code, {d.code for d in t.errors}, text)

    def test_what_doubles_without_growing_translates(self):
        t = pine.translate(self.twice("a0 = close", "a{j} = a{i} + a{i}", "a60 > 1"))
        self.assertTrue(t.ok, t.report())

    def test_nothing_reaches_the_terminal_or_the_code(self):
        bad = "\x1b[2J\x00\u202e\u2028\x0c"
        source = (f"// {bad} Copyright import os\n//@version=6\nstrategy(\"T{bad}\")\nx = input.int(3, \"{bad}\\nimport os\")\n"
                  f"if close > close[x]{BUY}{SELL}")
        t = pine.translate(source, name=f"{bad}.pine")
        self.assertTrue(t.ok, t.report())
        report = pine.translate(source + f"y = \"{bad}\" ? {bad}").report()
        self.assertIn("P0002", report)
        for text in (t.source, report):
            self.assertTrue(all(c == "\n" or c.isprintable() for c in text), ascii(text))
        self.assertFalse([x for x in t.source.split("\n") if "import os" in x and not x.lstrip().startswith("#")])

    def test_a_long_line_is_cut_around_the_error(self):
        report = pine.translate(script("x = " + "close + " * 100 + "$ + " + "close + " * 100 + "1")).report()
        line, marks = [x for x in report.split("\n") if "$" in x and "|" in x or "^" in x]
        self.assertLess(len(line), 200)
        self.assertEqual(line.index("$"), marks.index("^"))


class Settings(unittest.TestCase):
    def codes(self, settings, version=6):
        t = pine.translate(f'//@version={version}\nstrategy("T", margin_long = 0, margin_short = 0, {settings})\nif close > open{BUY}{SELL}')
        self.assertTrue(t.ok, t.report())
        return [d.code for d in t.warnings]

    def test_what_changes_results_on_tradingview_is_said(self):
        self.assertEqual(self.codes("calc_bars_count = 500"), ["P0902"])
        self.assertEqual(self.codes("default_qty_type = strategy.cash, default_qty_value = 1000"), [])

    def test_the_machines_own_time_zone(self):
        t = pine.translate(script('if hour(time, "localtime") == 9' + BUY + SELL))
        self.assertEqual({d.code for d in t.errors}, {"P0002"}, t.report())


class StandingPrice(unittest.TestCase):
    def test_a_price_equal_to_its_average_is_not_above_it(self):
        """0.9.0's exact average of equal values: on 28.35 and 14 bars it was one last digit off before."""
        t = pine.translate(script(
            "a = ta.sma(close, 14)\nif close > a or close < a or ta.stdev(close, 14) > 0 or ta.cci(close, 14) > 50" + BUY
            + SELL, 5))
        self.assertTrue(t.ok, t.report())
        for price in (28.35, 0.1, 1.1, 4321.07, 19.99):
            df = pd.DataFrame({k: [price] * 60 for k in ("open", "high", "low", "close")})
            for engine in tools.ENGINES:
                with self.subTest(price=price, engine=engine):
                    self.assertEqual(len(t.make().backtest(df, engine=engine).trades), 0)


class Gaps(unittest.TestCase):
    """What is na again after it has begun, though every bar has prices (second review, finding 1)."""

    def test_a_window_over_it(self):
        ranges = "(close - open) / (high - low)"
        cases = {
            f"ta.highest({ranges}, 5)": "refused", f"ta.sma({ranges}, 5)": "refused",
            "ta.sma(math.sqrt(close - open), 3)": "refused", "ta.sma(math.log(close / open - 1), 3)": "refused",
            "ta.sma(math.pow(close / open - 1, 0.5), 3)": "refused", "ta.sma(math.pow(close - open, -1), 3)": "refused",
            "ta.ema(ta.roc(close - open, 2), 3)": "refused", "ta.stdev(close / ta.atr(3), 5)": "refused",
            "ta.sma(volume / ta.sma(volume, 5), 3)": "refused",
            "ta.sma(ta.stoch(close, high, low, 14), 3)": "warned", "ta.ema(ta.cci(close, 14), 3)": "warned",
            "ta.sma(ta.sma(ta.stoch(close, high, low, 14), 3), 3)": "warned", "ta.rsi(ta.stoch(close, high, low, 5), 3)": "warned",
            "ta.sma(nz(ta.stoch(close, high, low, 14)), 3)": "fine", f"ta.sma(nz({ranges}), 3)": "refused",
            f"ta.sma(high == low ? 0 : {ranges}, 3)": "fine", f"ta.sma(high > low ? {ranges} : 0, 3)": "fine",
            f"ta.sma(not (high - low != 0) ? 0 : {ranges}, 3)": "fine", f"ta.sma(high < low ? {ranges} : 0, 3)": "fine",
            f"ta.sma(high >= low ? {ranges} : 0, 3)": "refused", f"ta.sma(high == low ? {ranges} : 0, 3)": "refused",
            "ta.sma((close - open) / math.max(high - low, 0.01), 3)": "fine", "ta.sma(close / ta.sma(close, 5), 3)": "fine",
            "ta.sma(math.sqrt(math.abs(close - open)), 3)": "fine", "ta.sma(math.log(close / close[1]), 3)": "fine",
            "ta.sma(close / (high - low + 0.01), 3)": "fine", "ta.sma(close / (close - open + 0.01), 3)": "refused",
            "ta.sma((close - ta.lowest(9)) / (ta.highest(9) - ta.lowest(9) + 0.01), 3)": "fine",
            "ta.sma(nz(ta.stoch(close, high, low, 14), 50), 3)": "fine",
            "ta.sma(ta.roc(close, 2), 3)": "fine", "ta.sma(ta.rsi(close, 5), 3)": "fine", "ta.sma(ta.change(close), 3)": "fine"}
        for text, want in cases.items():
            with self.subTest(text):
                t = pine.translate(script(f"x = {text}\nif x > 0.2" + BUY + SELL))
                found = {d.severity for d in t.diagnostics if d.code == "P0109"}
                self.assertEqual(found, {"refused": {"error"}, "warned": {"warning"}, "fine": set()}[want], t.report())
                self.assertEqual(t.ok, want != "refused")

    def test_through_variables_and_branches(self):
        for body, ok in (("r = high - low\nx = r == 0 ? 0 : (close - open) / r", True),
                         ("r = high - low\nx = 0.0\nif r > 0\n    x := (close - open) / r", True),
                         ("r = high - low\nx = 0.0\nif r > 0\n    x := 1\nelse\n    x := (close - open) / r", False),
                         ("r = high - low\nflat = r == 0\nx = flat ? 0 : (close - open) / r", True),
                         ("r = high - low\nflat = r == 0\nr := close - open\nx = flat ? 0 : (close - open) / r", False),
                         ("up = ta.rma(math.max(ta.change(close), 0), 5)\ndn = ta.rma(-math.min(ta.change(close), 0), 5)\n"
                          "x = dn == 0 ? 100 : up == 0 ? 0 : 100 - 100 / (1 + up / dn)", True),
                         ("[m, u, l] = ta.bb(close, 20, 2)\nw = (u - l) / m\nx = w - ta.lowest(w, 50)", True),
                         ("[m, u, l] = ta.kc(close, 20, 2)\nw = (u - l) / m\nx = w - ta.lowest(w, 50)", True),
                         ("x = if high == low\n    0\nelse\n    (close - open) / (high - low)", True),
                         ("x = if high == low\n    (close - open) / (high - low)\nelse\n    0", False),
                         ("x = if high != low\n    (close - open) / (high - low)", False),
                         ("var float x = na\nx := close > open ? close : x", True),
                         ("var float x = na\nx := close > open ? close / (high - low) : x", False),
                         ("v = math.sign(volume)\nq = math.pow(ta.atr(3) / close / v, 2)\nif v == 0\n    q := 1 / v\n"
                          "x = math.sqrt(ta.atr(3) / close)\nif q > 0\n    x := 1 / q", False),       # `q` can come first
                         ("x = 0.0\nx := nz(x[1]) + (close - open) / (high - low)", False)):
            with self.subTest(body):
                t = pine.translate(script(body + "\nif ta.sma(x, 3) > 0.2" + BUY + SELL, 5))
                self.assertEqual(t.ok, ok, t.report())

    def test_only_the_last_value_is_kept(self):
        for k, ok in ((1, True), (2, False), (3, False)):
            t = pine.translate(script(f"float x = na\nx := close > open ? close : x[{k}]\nif ta.sma(x, 3) > close" + BUY + SELL))
            self.assertEqual({d.code for d in t.errors}, set() if ok else {"P0109"}, t.report())

    def test_bounds_that_rest_on_rounding(self):
        for text, ok in (("high - low", True), ("high - hl2", True), ("hl2 - low", True), ("hlc3 - low", False),
                         ("high - hlc3", False), ("ohlc4 - low", False), ("high - hlcc4", False),
                         ("ta.highest(hlc3, 5) - hlc3", True), ("ta.highest(high, 5) - hlc3", False),
                         ("math.max(high, hlc3) - hlc3", True), ("ta.sma(volume, 5)", True), ("math.sum(volume, 5)", False),
                         ("math.sum(close, 5)", True), ("nz(ta.stoch(close, high, low, 5), 0)", True),
                         ("nz(ta.stoch(open - 5, high, low, 5), 0)", False), ("nz(ta.stoch(hlc3, high, low, 5), 0)", False)):
            with self.subTest(text):
                t = pine.translate(script(f"x = ta.sma(math.sqrt({text}), 2)\nif x > 1" + BUY + SELL))
                self.assertEqual({d.code for d in t.errors}, set() if ok else {"P0109"}, t.report())
                if ok:
                    for seed in range(4):
                        x = tools.weir_values(t, standing(seed), "python")["x"]
                        self.assertFalse(np.isnan(x[20:]).any())

    def test_an_input_counts_for_all_its_values(self):
        for given, how in (("0.01", "fixed"), ("0.01, minval = 0", "fixed"), ("0.01, minval = 0.001", "free"),
                           ("0.01, options = [0.01, 0.5]", "free"), ("0.01, options = [0.0, 0.01]", "fixed"),
                           ("0.01, maxval = 1", "fixed"), ("0.0, minval = 0", "refused"), ("-0.01", "refused")):
            for divisor in ("high - low + e", "high - low + 2 * e / 3"):
                with self.subTest(given, divisor=divisor):
                    t = pine.translate(script(f"e = input.float({given})\nn = input.int(3)\nx = ta.sma(close / ({divisor}), n)\n"
                                              "if x > 9" + BUY + SELL))
                    self.assertEqual(t.ok, how != "refused", t.report())
                    self.assertEqual([d.code for d in t.warnings if d.code == "P0904"], ["P0904"] * (how == "fixed"))
                    if t.ok:
                        self.assertIn("def make(e=0.01, n=3)" if how == "free" else "def make(n=3)", t.source)
        for body, inputs in (("t = input.float(0.0)\nr = high - low\nx = r > t ? close / r : 0", ""),
                             ("t = input.float(0.0, minval = 0)\nr = high - low\nx = r > t ? close / r : 0", "t_=0.0"),
                             ("p = input.int(2)\nx = math.pow(close / open - 1, p)", ""), ("d = input.int(14)\nx = close / d", ""),
                             ("d = input.int(14, minval = 1)\nx = close / (2 / (d + 1))", "d=14")):
            t = pine.translate(script(body + "\nif ta.sma(x, 3) > 0" + BUY + SELL, 5))
            self.assertTrue(t.ok, t.report())
            self.assertIn(f"def make({inputs})", t.source)
        t = pine.translate(script("d = input.int(14)\nif close / d > open" + BUY + SELL))
        self.assertIn("def make(d=14)", t.source)       # nothing rests on it

    def test_the_hints_translate(self):
        body = "a = {}\nb = {}\nx = close > open ? {} : {}\nif ta.sma(x, 3) > 1" + BUY + SELL
        for a, b, y in (("ta.sma(close, 9)", "ta.sma(close, 20)", "close"), ("ta.rsi(close, 5)", "ta.sma(close, 20) / close", "1")):
            t = pine.translate(script(body.format(a, b, "a", "b")))
            self.assertIn("of the same kind", t.report())
            t = pine.translate(script(body.format(a, b, f"nz(a, {y})", f"nz(b, {y})")))
            self.assertTrue(t.ok, t.report())

    def test_requests_that_begin_on_different_days(self):
        ask = "request.security(syminfo.tickerid, 'D', {})"
        for other, ok in (("ta.sma(close, 10)", False), ("open", True)):
            text = script(f"a = {ask.format('close')}\nb = {ask.format(other)}\nx = close > open ? a : b\nif ta.highest(x, 50) > 0"
                          + BUY + SELL)
            t = pine.translate(text, bar="1h", calendar="24/7", tz="UTC")
            self.assertEqual(t.ok, ok, t.report())
        self.assertTrue(pine.translate(text.replace("open ? a : b", "open ? nz(a, close) : nz(b, close)"),
                                       bar="1h", calendar="24/7", tz="UTC").ok)

    def test_what_counts_as_certain_is(self):
        """Random formulas on prices that stand still now and then: a value the importer holds for certain never goes
        back to na, and one it holds for above or at least 0 is."""
        checked, sure = 0, 0
        for seed in range(int(os.environ.get("WEIR_PROPTEST_N", 300))):
            source = script(Formula(seed).text(4) + "\nif x > 0" + BUY + SELL, 5)
            seen = {}

            def gaps(program):
                facts = ssa.Facts(program)
                facts.solve()
                for vs in program.versions.values():
                    if vs[-1].var.pine == "x" and vs[-1].node.kind == "set":
                        seen["x"] = facts.levels.get(id(vs[-1]), ssa.BEST)[0], facts.sign(vs[-1].node.expr)
                return []

            with mock.patch.object(ssa.Program, "gaps", gaps):
                t = pine.translate(source)
            if not t.ok or "x" not in seen:
                continue
            values = tools.weir_values(t, standing(seed), "python").get("x")
            if values is None:
                continue
            checked += 1
            begun = np.flatnonzero(~np.isnan(values))
            level, sign = seen["x"]
            if level == ssa.SURE and len(begun):
                sure += 1
                self.assertFalse(np.isnan(values[begun[0]:]).any(), f"seed {seed}: {source}")
            real = values[np.isfinite(values)]
            if sign:
                self.assertTrue((real > 0).all() if sign == ssa.POSITIVE else (real >= -1e-12).all(), f"seed {seed}: {source}")
        self.assertGreater(checked, 0.5 * int(os.environ.get("WEIR_PROPTEST_N", 300)))
        self.assertGreater(sure, 0.2 * checked)


def standing(seed):
    """Prices that stand still for one bar, or for a dozen, now and then."""
    r = np.random.default_rng(seed)
    rows, last = [(100.0,) * 4] * int(r.choice((0, 0, 9))), 100.0
    while len(rows) < 240:
        if r.random() < 0.12:
            rows += [(last,) * 4] * int(r.choice((1, 2, 14)))
            continue
        o, c = last + r.integers(-4, 5) / 4, last + r.integers(-8, 9) / 4
        rows.append((o, max(o, c) + r.integers(0, 3) / 4, min(o, c) - r.integers(0, 3) / 4, c))
        last = max(c, 5.0)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    return df.assign(volume=r.choice((0.0, 10.0, 25.0), len(df)))


class Formula:
    """Random formulas, each step a variable of its own, all without a unit."""

    ATOMS = ("close / high[1]", "(high - low) / close", "(close - open) / close", "2.0", "0.5", "ta.change(close) / close",
             "ta.atr(3) / close", "math.sign(volume)", "math.sign(close - open)", "close / close[1] - 1", "(hlc3 - low) / close", "(high - hl2) / close",
             "ta.stoch(open - 1, high, low, 3) / 100", "math.sum(volume, 3) / 100 / ta.highest(volume + 1, 3)")

    def __init__(self, seed):
        self.r, self.lines = random.Random(seed), []

    def text(self, steps) -> str:
        r, names = self.r, []
        for i in range(steps + 3):
            a, b, n = (r.choice(names) if names else "", r.choice(names) if names else "", r.randint(2, 6))
            e = r.choice(self.ATOMS) if i < 3 else r.choice((
                f"{a} + {b}", f"{a} - {b}", f"{a} * {b}", f"{a} / {b}", f"{a} / {b}", f"{a} == 0 ? 0 : {b} / {a}",
                f"{a} > 0 ? {b} / {a} : 1", f"{a} > {b} ? 1 / ({a} - {b}) : 0", f"{a} < 1 ? {b} : {b} / {a}",
                f"{a} != 0 and {b} > 0 ? {a} / {b} + {b} / {a} : {b}", f"{a} == 0 or {b} == 0 ? 0 : 1 / ({a} * {b})",
                f"math.abs({a})", f"math.sqrt({a})", f"math.sqrt(math.abs({a}))", f"math.max({a}, {b})", f"math.min({a}, {b})",
                f"-math.min({a}, 0)", f"math.log({a} / {b})", f"math.pow({a} / {b}, {r.choice(('2', '0.5', '-1', '3'))})",
                f"nz({a})", f"nz({a}, {b})", f"ta.roc({a}, {n})", f"ta.valuewhen({a} > {b}, {b}, 0)", f"fixnan({a} / {b})",
                f"math.abs({a}) + 0.01", f"{b} / (math.abs({a}) + 0.01)", f"({b}) / (close / open + (high - low) / close)",
                f"if {a} == 0\n    0\nelse\n    {b} / {a}", f"if {a} > 0\n    {b} / {a}\nelse if {b} > 0\n    {a} / {b}\nelse\n    0",
                f"if {a} > 0\n    {b}\nelse if {b} > 0\n    {a}", f"if {a} != 0\n    {b}\nelse\n    1 / {a}",
                f"-{a}", f"na({a}) ? na : {a} + 1", f"{a}[{n}]", f"math.sum({a}, {n})", f"math.sqrt({a} + {b})", f"ta.sma({a}, {n})", f"ta.highest({a}, {n})"))
            names.append(f"v{i}")
            self.lines.append(f"v{i} = {e}")
            if i > 3 and r.random() < 0.3:
                self.lines.append(f"if {b} {r.choice(('> 0', '== 0', '!= 0'))}\n    v{i} := 1 / {b}")
            if r.random() < 0.25:            # one that keeps its last value, or its own past
                first = r.choice(("na", "0.0", "1.0"))
                self.lines.append(r.choice((
                    f"var float k{i} = {first}\nif {b} {r.choice(('> 0', '< 0.1'))}\n    k{i} := v{i}",
                    f"float k{i} = na\nk{i} := {b} > 0 ? v{i} : k{i}[1]", f"float k{i} = na\nk{i} := {b} > 0 ? v{i} : nz(k{i}[1], {a})",
                    f"float k{i} = 0.0\nk{i} := nz(k{i}[1]) * 0.5 + v{i}",
                    f"var float k{i} = {first}\nk{i} := {b} > 0 ? v{i} : k{i}",
                    f"float k{i} = na\nk{i} := {b} > 0 ? v{i} : k{i}[2]",
                    f"[k{i}, m{i}, l{i}] = ta.dmi({n}, 3)", f"[m{i}, l{i}, k{i}] = ta.dmi({n}, 3)")))
                names.append(f"k{i}")
        return "\n".join([*self.lines, f"x = {names[-1]} + 0"])


class Unread(unittest.TestCase):
    """No argument is accepted and then ignored, unless `tables.NO_EFFECT` says that it changes nothing (finding 2)."""

    OF = {"strategy": ("strategy", T.STRATEGY_ARGS), **{k: (k, v) for k, v in T.ORDER_ARGS.items()},
          **{"input" + (f".{k}" if k else ""): ("input", v) for k, v in T.INPUT_ARGS.items() if k != "color"}}
    GIVEN = {"strategy": 'title = "T"', "strategy.entry": 'id = "L", direction = strategy.long', "strategy.exit":
             'id = "X", from_entry = "L", stop = low', "strategy.close": 'id = "L"', "strategy.close_all": "",
             "input": "defval = 3", "input.int": "defval = 3", "input.float": "defval = 3.0", "input.bool": "defval = true",
             "input.string": 'defval = "a"', "input.source": "defval = close", "input.timeframe": 'defval = "D"',
             "input.session": 'defval = "a"', "input.time": 'defval = timestamp("2020-01-01")', "input.price": "defval = 3.0",
             "input.text_area": 'defval = "a"'}

    def source(self, name, given) -> str:
        lines = {"strategy": f"strategy({given})", "strategy.entry": f"    strategy.entry({given})",
                 "strategy.exit": f"    strategy.exit({given})", "strategy.close": f"    strategy.close({given})",
                 "strategy.close_all": f"    strategy.close_all({given})"}
        used = ""
        if name.startswith("input"):
            how = {"input.bool": "x", "input.string": 'x == "a"', "input.text_area": 'x == "a"', "input.session": 'x == "a"',
                   "input.time": "time >= x",
                   "input.timeframe": "close > request.security(syminfo.tickerid, x, close)"}.get(name, "close > x")
            used = f"x = {name}({given})\nok = {how}\n"
        go = "open < close and strategy.position_size == 0" + (" and ok" if used else "")
        return "\n".join(["//@version=6", lines["strategy"] if name == "strategy" else 'strategy("T")', used + f"if {go}",
                          lines["strategy.entry"] if name == "strategy.entry" else '    strategy.entry("L", strategy.long)',
                          *([lines[name]] if name == "strategy.exit" else []), "if close < open",
                          lines[name] if name.startswith("strategy.close") else '    strategy.close("L")'])

    def refused(self, source) -> set:
        t = pine.translate(source, bar="1h", calendar="24/7", tz="UTC", tick=0.25)
        return {d.code for d in t.errors}

    def test_the_tables(self):
        for name, (table, arguments) in self.OF.items():
            given = self.GIVEN[name]
            self.assertEqual(self.refused(self.source(name, given)), set(), name)
            for a in arguments:
                with self.subTest(name, argument=a):
                    rest = ", ".join(x for x in given.split(", ") if x and not x.startswith(f"{a} ="))
                    unknown = self.source(name, f"{rest}{', ' if rest else ''}{a} = no_such_name")
                    found = self.refused(unknown)
                    self.assertEqual(not found, a in T.NO_EFFECT[table], f"{unknown}\n{found}")
            with self.subTest(name, argument="one that isn't Pine's"):
                self.assertTrue(self.refused(self.source(name, f"{given}{', ' if given else ''}foo = 3")))

    def test_every_function(self):
        for name, rows in T.FUNCTIONS.items():
            for row in rows:
                for i, (a, kind, *_) in enumerate(row.args):
                    with self.subTest(name, argument=a):
                        values = {T.S: "close", T.C: "close > open", T.N: "3", T.F: "2.0", T.B: "true"}
                        given = ["0" if b == "occurrence" else values[k] for b, k, *_ in row.args]
                        given[i] = "no_such_name"
                        call = f"{name}({', '.join(given)})"
                        used = call if row.outputs == 1 else "one"
                        before = f"[one{', _' * (row.outputs - 1)}] = {call}\n" if row.outputs > 1 else ""
                        test = used if row.unit == "Bool" else f"{used} > 1"
                        self.assertTrue(self.refused(script(f"{before}ok = {test}\nif ok" + BUY + SELL)), call)
        for name in T.VARIADIC:
            self.assertTrue(self.refused(script(f"ok = {name}(close, open, no_such_name) > 1\nif ok" + BUY + SELL)), name)

    def test_requests(self):
        def x(more, first='syminfo.tickerid, "D", close'):
            return script(f"x = request.security({first}{more})\nif close > x" + BUY + SELL)

        self.assertEqual(self.refused(x("")), set())
        for a in ("gaps", "lookahead", "ignore_invalid_symbol", "currency", "calc_bars_count", "foo"):
            self.assertTrue(self.refused(x(f", {a} = no_such_name")), a)
        for i in range(3):
            first = ["syminfo.tickerid", '"D"', "close"]
            first[i] = "no_such_name"
            self.assertTrue(self.refused(x("", ", ".join(first))), first)
        for given, want in (('currency = "EUR"', {"P0403"}), ("currency = currency.USD", {"P0403"}), ("currency = na", set()),
                            ("currency = syminfo.currency", set()), ("currency = currency.NONE", set()),
                            ("ignore_invalid_symbol = true", set()), ("ignore_invalid_symbol = close > open", {"P0403"}),
                            ("calc_bars_count = 100", set()), ("calc_bars_count = bar_index", {"P0403"})):
            with self.subTest(given):
                self.assertEqual(self.refused(x(", " + given)), want)
        t = pine.translate(x(", calc_bars_count = 100"), bar="1h", calendar="24/7", tz="UTC")
        self.assertIn("P0902", {d.code for d in t.warnings})

    def test_an_inputs_own_limits(self):
        for given, ok in (("5, minval = 1, maxval = 9", True), ("5, minval = 10", False), ("5, maxval = 3", False),
                          ("5, options = [1, 5]", True), ("5, options = [1, 2]", False), ('5, "n", 1, 9, 2, "tip"', True),
                          ('5, "n", 6', False), ('5, "n", [1, 5]', True), ('5, "n", [1, 2]', False), ("5, step = 0", False),
                          ('5, "n", 1, 9, 1, "a", "b", "c", true, true, true, 8', False), ("5, defval = 6", False),
                          ("5, minval = close", False), ("5, type = 3", False)):
            with self.subTest(given):
                found = self.refused(script(f"n = input.int({given})\nif close > close[n]" + BUY + SELL))
                self.assertEqual(found, set() if ok else {"P0002"})


class Sizes(unittest.TestCase):
    def test_a_point_value_with_a_size_in_money(self):
        for kind, value in (("strategy.percent_of_equity", 10), ("strategy.cash", 1000), ("strategy.fixed", 2)):
            source = f'//@version=6\nstrategy("T", default_qty_type = {kind}, default_qty_value = {value})\nif close > open{BUY}{SELL}'
            for point in (None, 1, 20):
                with self.subTest(kind, point=point):
                    t = pine.translate(source, point_value=point)
                    self.assertEqual({d.code for d in t.errors}, {"P0302"} if point == 20 and kind != "strategy.fixed" else set())


class Chains:
    """Random `else if` chains over `x` and `y`: on their own, in loops, inside each other and as values."""

    def __init__(self, r):
        self.r, self.lines, self.counters = r, [], []

    def put(self, indent, text) -> None:
        self.lines.append("    " * indent + text)

    def condition(self) -> str:
        r, i = self.r, self.r.choice(self.counters) if self.counters else None
        level = r.randint(-6, 6) / 4
        if i and r.random() < 0.3:
            return f"{i} {r.choice(('==', '>', '<', '!='))} {r.randint(0, 3)}"
        at = f"[{i}]" if i and r.random() < 0.8 else r.choice(("", "[1]"))
        text = f"close{at} > open{at} + {level}" if r.random() < 0.7 else f"high{at} - low{at} < {abs(level) + 0.5}"
        return f"{text} and {i} > 0" if i and r.random() < 0.15 else text

    def chain(self, indent, depth) -> None:
        r = self.r
        for k in range(r.choice((2, 3, 9, 10, 13))):
            self.put(indent, f"{'else ' if k else ''}if {self.condition()}")
            if depth and r.random() < 0.12:
                self.chain(indent + 1, depth - 1)
            else:
                self.put(indent + 1, r.choice((f"x := x + {k}", f"y := y + {k + 1}", f"x := {k}", "y := x + 1")))
        if r.random() < 0.6:
            self.put(indent, "else")
            self.put(indent + 1, r.choice(("x := x - 1", "y := 2")))

    def loop(self, indent, depth) -> None:
        i = f"i{len(self.counters)}"
        self.put(indent, f"for {i} = 0 to {self.r.randint(1, 2)}")
        self.counters.append(i)
        self.chain(indent + 1, 1)
        if depth and self.r.random() < 0.4:
            self.loop(indent + 1, depth - 1)
        self.counters.pop()

    def text(self) -> str:
        self.put(0, "x = 0.0")
        self.put(0, "y = 0.0")
        for _ in range(self.r.randint(1, 2)):
            kind = self.r.random()
            if kind < 0.55:
                self.loop(0, 1)
            elif kind < 0.8:
                self.chain(0, 1)
            else:
                name = f"v{len(self.lines)}"
                for k in range(self.r.choice((3, 9, 11))):
                    self.put(0, f"{f'{name} = ' if not k else 'else '}if {self.condition()}")
                    self.put(1, f"{k}.0")
                self.put(0, "else")
                self.put(1, "1.0")
                self.put(0, f"x := x + {name}")
        return "\n".join([*self.lines, "if x > y + 1" + BUY + "if y > x\n    strategy.close(\"L\")\n"])


class Chain(unittest.TestCase):
    def test_a_long_else_if(self):
        def source(n, guard=""):
            return script("x = close\nif close > 200\n    x := 1.0\n" + "".join(
                f"else if close > {200 - i}\n    x := {i % 7}.0\n" for i in range(1, n)) + "else\n    x := 9.0\n"
                + f"if x > 3{guard}" + BUY + SELL)

        started = time.perf_counter()
        t = pine.translate(source(250))
        self.assertLess(time.perf_counter() - started, 20)      # 116 s for 200 branches before
        self.assertTrue(t.ok, t.report())
        for n in (7, 8, 9, 10, 17, 40, 180):
            text = source(n)
            t = pine.translate(text)
            for seed, rate in ((1, 0), (2, 0.03)):
                df = tools.bars(200, seed, rate)
                run = pine_interp.run(text, df)
                for engine in tools.ENGINES:
                    self.assertEqual(tools.weir_trades(t.make(), df, engine), (run.trades, run.open), f"{n} branches")

    def test_a_window_over_a_long_one(self):
        for last, ok in (("close", True), ("close / (close - open)", False)):
            for n in (20, 60, 260):
                rows = "".join(f"else if close > {300 - k}\n    x := {k}.0\n" for k in range(n))
                t = pine.translate(script(f"x = close\nif close > 400\n    x := 1.0\n{rows}else\n    x := {last}\n"
                                          f"y = ta.sma(x, 3)\nif y > 5" + BUY + SELL))
                self.assertEqual(t.ok, ok, f"{n}: {t.report()}")

    def test_every_length_says_the_same(self):
        """Chains in loops, inside each other and as values: the short forms, the long one and the interpreter agree."""
        before, longest = analysis.CHAIN, 0
        self.addCleanup(setattr, analysis, "CHAIN", before)
        checked = 0
        for seed in range(int(os.environ.get("WEIR_PROPTEST_N", 300)) // 14):
            r = random.Random(seed)
            text = script(Chains(r).text(), r.choice((5, 6)))
            df = tools.bars(90, seed, r.choice((0, 0.03)))
            run, outputs = pine_interp.run(text, df), {}
            for length in (2, before, 10 ** 6):
                analysis.CHAIN = length
                t = pine.translate(text)
                if not t.ok:
                    self.assertLessEqual({d.code for d in t.errors}, {"P0109"}, f"{text}\n{t.report()}")
                    break
                outputs[length] = t.source
                with self.subTest(seed=seed, length=length):
                    values = tools.weir_values(t, df, "python")
                    for name in ("x", "y"):
                        if name in values:
                            np.testing.assert_array_equal(values[name], np.asarray(run.values[name], dtype=float), text)
                    self.assertEqual(tools.weir_trades(t.make(), df, tools.ENGINES[-1]), (run.trades, run.open), text)
            else:
                checked += 1
                longest += outputs[before] != outputs[10 ** 6]
        n = int(os.environ.get("WEIR_PROPTEST_N", 300)) // 14
        self.assertGreater(checked, 0.6 * n)
        self.assertGreater(longest, 0.4 * n)        # those that the short form changes

    def test_a_first_condition_on_the_counter(self):
        """Third review: it was taken for the conditions before it, and the later branches ran only where it held."""
        for first in ("i == 0", "i > 2", "close[i] > open[i] + 3"):
            for n in (7, 8, 9, 12, 20):
                rows = "".join(f"    else if close[i] > open[i] + {(n - k) / 4}\n        x := x + {k}\n" for k in range(n))
                text = script(f"x = 0.0\nfor i = 0 to 4\n    if {first}\n        x := x + 1\n{rows}if x > {n}" + BUY + FLIP)
                t, df = pine.translate(text), tools.bars(299, 3)
                run = pine_interp.run(text, df)
                np.testing.assert_array_equal(tools.weir_values(t, df, "python")["x"], run.values["x"], f"{first}, {n}")

    def test_break_and_continue_are_still_refused(self):
        for word in ("break", "continue"):
            rows = "".join(f"    else if close[i] > {k}\n        {word if k == 9 else f'x := {k}.0'}\n" for k in range(1, 12))
            t = pine.translate(script(f"x = 0.0\nfor i = 0 to 4\n    if i == 0\n        x := 1.0\n{rows}if x > 2" + BUY + SELL))
            self.assertEqual({d.code for d in t.errors}, {"P0103"}, t.report())

    def test_a_long_one_on_a_loops_variable(self):
        for n, code in ((40, None), (200, "P0106")):
            t = pine.translate(script("x = 0.0\nfor i = 0 to 5\n    if i > 1000\n        x := 1.0\n" + "".join(
                f"    else if i > {999 - k}\n        x := x + close[i] * {k}.0\n" for k in range(n)) + "if x > 5" + BUY + SELL))
            self.assertEqual({d.code for d in t.errors}, {code} - {None}, t.report())

    def test_a_guard_and_history_in_it(self):
        rows = "".join(f"else if close > {150 - i}\n    y := y[1] + {i}\n    if y > 40\n        z = close * {i}\n        y := z > 900 ? 0 : y\n"
                       for i in range(1, 30))
        text = script("var y = 0.0\nif close > 150\n    y := 1.0\n" + rows + "if y > 20 and strategy.position_size == 0" + BUY
                      + "if y < 9\n    strategy.close(\"L\")\n", 5)
        t, df = pine.translate(text), tools.bars(250, 4, 0.02)
        self.assertTrue(t.ok, t.report())
        run = pine_interp.run(text, df)
        self.assertGreater(len(run.trades), 3)
        for engine in tools.ENGINES:
            self.assertEqual(tools.weir_trades(t.make(), df, engine), (run.trades, run.open))


if __name__ == "__main__":
    unittest.main()
