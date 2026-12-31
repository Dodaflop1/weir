"""Scripts an independent review of the importer found accepted and wrong, or crashing (design 0033, §9.2). Each is now
either refused or trades as the reference interpreter does; the variants beside them are the same fault in another
place."""

import os
import re
import sys
import time
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

import pine_interp  # noqa: E402
import pine_tools as tools  # noqa: E402
from weir import pine  # noqa: E402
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
    return f'//@version={version}\nstrategy("T")\n{body}'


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
        t = pine.translate('//@version=6\nq = input.int(3)\nstrategy("T", default_qty_value = q)\nif close > open + q' + BUY)
        self.assertEqual([d.code for d in t.warnings], ["P0904"])
        self.assertIn("def make():", t.source)

    def test_margin_in_v6(self):
        text = '//@version={}\nstrategy("T", default_qty_type = strategy.percent_of_equity, default_qty_value = {})\n' \
               "if close > open" + BUY
        for version, size, want in ((6, 100, ["P0903"]), (6, 50, []), (5, 100, [])):
            self.assertEqual([d.code for d in pine.translate(text.format(version, size)).warnings], want)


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
        t = pine.translate(f'//@version={version}\nstrategy("T", {settings})\nif close > open{BUY}{SELL}')
        self.assertTrue(t.ok, t.report())
        return [d.code for d in t.warnings]

    def test_what_changes_results_on_tradingview_is_said(self):
        self.assertEqual(self.codes("calc_bars_count = 500"), ["P0902"])
        cash = "default_qty_type = strategy.cash, default_qty_value = "
        self.assertEqual(self.codes(cash + "1000000"), ["P0903"])
        self.assertEqual(self.codes(cash + "1000"), [])
        self.assertEqual(self.codes(cash + "1000000", 5), [])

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


if __name__ == "__main__":
    unittest.main()
