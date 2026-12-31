"""Hand cases for the Pine interpreter of ``pine_interp.py``: every expected number is worked out from Pine's rules."""

import math
import os
import sys
import unittest

import numpy as np

os.environ["NO_COLOR"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pine_interp import run  # noqa: E402

nan = math.nan


def closes(*c):
    """Bars that open at their close, one point above and below it."""
    c = np.array(c, dtype=float)
    return {"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": np.ones(len(c))}


def bars(*rows):
    o, h, l, c = np.array(rows, dtype=float).T
    return {"open": o, "high": h, "low": l, "close": c}


def pine(text, version=6):
    """A script from its body, with the margin of the first line removed."""
    lines = text.strip("\n").split("\n")
    margin = len(lines[0]) - len(lines[0].lstrip())
    return "\n".join([f"//@version={version}", 'strategy("t")', *(x[margin:] for x in lines)])


class Case(unittest.TestCase):
    def values(self, text, data, version=6, **kw):
        return run(pine(text, version), data, **kw).values

    def same(self, got, want):
        np.testing.assert_array_equal(got, np.array(want, dtype=float))


class Language(Case):
    def test_history_of_a_variable_by_bar(self):
        v = self.values("x = close * 2\np = x[1]\nq = x[2]\nz = x[0]\nb = close[1]", closes(1, 2, 3))
        self.same(v["p"], [nan, 2, 4])
        self.same(v["q"], [nan, nan, 2])
        self.same(v["z"], [2, 4, 6])
        self.same(v["b"], [nan, 1, 2])

    def test_var_keeps_its_value_and_others_start_again(self):
        v = self.values("""
            var n = 10
            m = 10
            before = n[1]
            n += 1
            m += 1
        """, closes(1, 2, 3))
        self.same(v["n"], [11, 12, 13])
        self.same(v["m"], [11, 11, 11])
        self.same(v["before"], [nan, 11, 12])

    def test_var_latch(self):
        v = self.values("""
            var armed = false
            if close > 5
                armed := true
            else if close < 2
                armed := false
        """, closes(3, 6, 3, 1, 3))
        self.same(v["armed"], [0, 1, 1, 0, 0])

    def test_self_reference(self):
        self.same(self.values("x = 0.0\nx := nz(x[1], 5) + close", closes(1, 2, 3))["x"], [6, 8, 11])

    def test_na(self):
        v = self.values("""
            p = close[1]
            sum = p + 1
            gt = p > 0
            ne = p != 0
            neg = not (p > 0)
            filled = nz(p)
            other = nz(p, 7)
            isna = na(p)
            pick = p > 0 ? 1 : 2
            kept = fixnan(close)
            top = math.max(p, 0)
        """, closes(3, nan, 4))
        self.same(v["sum"], [nan, 4, nan])
        self.same(v["gt"], [0, 1, 0])
        self.same(v["ne"], [0, 1, 0])
        self.same(v["neg"], [1, 0, 1])
        self.same(v["filled"], [0, 3, 0])
        self.same(v["other"], [7, 3, 7])
        self.same(v["isna"], [1, 0, 1])
        self.same(v["pick"], [2, 1, 2])
        self.same(v["kept"], [3, 3, 4])
        self.same(v["top"], [nan, 3, nan])

    def test_division(self):
        text = "a = 5 / 2\nb = -5 / 2\nn = 7\nc = n / 2\nd = 5.0 / 2\nl = input.int(5)\ne = l / 2\nf = close / 0"
        five, six = (self.values(text, closes(1, 0, -1), v) for v in (5, 6))
        self.assertEqual([five[k][0] for k in "abcde"], [2, -2, 3, 2.5, 2.5])
        self.assertEqual([six[k][0] for k in "abcde"], [2.5, -2.5, 3.5, 2.5, 2.5])
        self.same(six["f"], [math.inf, nan, -math.inf])

    def test_math(self):
        v = self.values("a = math.round(2.5)\nb = math.round(-2.5)\nc = math.round(1.26, 1)\nd = int(-1.7)\n"
                        "e = math.floor(-1.5)\nf = math.avg(1, 2, 6)\ng = -7 % 3\nh = math.sign(-3)\ni = math.log(0)\n"
                        "j = hlc3\nk = hlcc4\nl = syminfo.mintick", bars([1, 9, 3, 6]), mintick=0.25)
        self.assertEqual([v[k][0] for k in "abcdefghijkl"],
                         [3, -2, 1.3, -1, -2, 3, -1, -1, -math.inf, 6, 6, 0.25])

    def test_loops(self):
        v = self.values("""
            up = 0
            for i = 1 to 3
                up := up * 10 + i
            down = 0
            for i = 3 to 1
                down := down * 10 + i
            by2 = 0
            for i = 1 to 6 by 2
                by2 := by2 * 10 + i
            some = 0
            for i = 1 to 9
                if i == 2
                    continue
                if i == 5
                    break
                some := some * 10 + i
            w = 0
            while w < 4
                w += 1
            back = 0.0
            for i = 0 to 1
                back += close[i]
        """, closes(1, 2, 4))
        self.assertEqual([v[k][0] for k in ("up", "down", "by2", "some", "w")], [123, 321, 135, 134, 4])
        self.same(v["back"], [nan, 3, 6])

    def test_structures_as_values(self):
        v = self.values("""
            a = if close > 2
                10
            else
                20
            b = if close > 2
                10
            c = switch
                close == 1 => 100
                close == 2 => 200
                => 300
        """, closes(1, 2, 3))
        self.same(v["a"], [20, 20, 10])
        self.same(v["b"], [nan, nan, 10])
        self.same(v["c"], [100, 200, 300])

    def test_inputs(self):
        text = "n = input.int(2, 'N')\nsrc = input.source(close)\nm = n * 10\ns = src + 0"
        self.assertEqual(self.values(text, closes(5))["m"][0], 20)
        v = self.values(text, closes(5), inputs={"n": 3, "src": "high"})
        self.assertEqual((v["m"][0], v["s"][0]), (30, 6))
        with self.assertRaises(ValueError):
            self.values(text, closes(5), inputs={"nope": 1})

    def test_display_is_ignored_and_the_unknown_is_refused(self):
        r = run(pine("c = close > 1 ? color.red : color.new(color.blue, 50)\nplot(ta.sma(close, 2), color=c)\n"
                     "label.new(bar_index, high, 'x' + str.tostring(close))"), closes(1, 2))
        self.assertEqual((r.values, r.skipped, r.trades), ({}, set(), []))
        for text in ("x = ta.supertrend(3, 10)", "x = time", "x = request.security('A', 'D', close)",
                     "strategy.entry('L', strategy.long, stop=5)", "strategy.entry('L', strategy.long, when=true)"):
            with self.subTest(text), self.assertRaises(NotImplementedError):
                self.values(text, closes(1, 2))


class CallHistory(Case):
    def test_a_call_inside_an_if_sees_only_the_bars_it_ran_on(self):
        r = run(pine("""
            x = 0.0
            if close > 2
                x := ta.sma(close, 2)
            y = ta.sma(close, 2)
        """), closes(4, 1, 8, 2, 10))
        self.same(r.values["x"], [nan, 0, 6, 0, 9])
        self.same(r.values["y"], [nan, 2.5, 4.5, 5, 6])
        self.assertEqual(r.skipped, {(5, 9)})  # the first two lines are the header

    def test_in_place_and_local_history_inside_an_if(self):
        r = run(pine("""
            x = 0.0
            y = 0.0
            if close > 2
                d = close * 2
                x := (close + 1)[1]
                y := d[1]
            z = (close + 1)[1]
        """), closes(4, 1, 8, 9))
        self.same(r.values["x"], [nan, 0, 5, 9])
        self.same(r.values["y"], [nan, 0, 8, 16])
        self.same(r.values["z"], [nan, 5, 2, 9])
        self.assertEqual({line for line, _ in r.skipped}, {7, 8})

    def test_and_is_lazy_in_v6_only(self):
        # The right side is a crossing of 5: over bars 0-3 close goes 4, 6, 4, 6.
        text = "a = bar_index != 2 and ta.crossover(close, 5)"
        data = closes(4, 6, 4, 6)
        five, six = run(pine(text, 5), data), run(pine(text, 6), data)
        self.same(five.values["a"], [0, 1, 0, 1])
        self.same(six.values["a"], [0, 1, 0, 0])  # bar 3 compares with bar 1, already above
        self.assertEqual((five.skipped, six.skipped), (set(), {(3, 23)}))

    def test_or_and_the_branches_of_a_ternary(self):
        r = run(pine("a = close > 3 or ta.cum(close) > 2\nb = close > 3 ? ta.cum(1) : 0"), closes(1, 4, 1, 1))
        self.same(r.values["a"], [0, 1, 0, 1])  # the sum runs on bars 0, 2 and 3: 1, 2, 3
        self.same(r.values["b"], [0, 1, 0, 0])
        self.assertEqual(len(r.skipped), 2)

    def test_else_if_is_tried_only_after_the_first(self):
        r = run(pine("""
            x = 0
            if close > 3
                x := 1
            else if ta.barssince(close == 1) == 1
                x := 2
        """), closes(1, 4, 2, 2))
        self.same(r.values["x"], [0, 1, 2, 0])  # the count runs on bars 0, 2 and 3: 0, 1, 2
        self.assertEqual(r.skipped, {(6, 8)})

    def test_each_call_of_a_function_has_its_own_state(self):
        r = run(pine("""
            count(step) =>
                var n = 0
                n += step
                n
            prev(x) => x[1]
            both(x) => prev(x) + prev(x * 10)
            a = count(1)
            b = count(5)
            c = close > 1 ? count(1) : 0
            d = both(close)
            acc(x) =>
                s = 0.0
                s := nz(s[1]) + x
            e = acc(close)
        """), closes(1, 2, 3))
        self.same(r.values["a"], [1, 2, 3])
        self.same(r.values["b"], [5, 10, 15])
        self.same(r.values["c"], [0, 1, 2])
        self.same(r.values["d"], [nan, 11, 22])
        self.same(r.values["e"], [1, 3, 6])
        self.assertEqual(r.skipped, set())  # `count` reads no history

    def test_a_skipped_function_call_reports_the_call_and_the_site_inside(self):
        r = run(pine("f(x) => ta.sma(x, 2)\na = f(close)\nb = close > 2 ? f(close) : 0.0"), closes(1, 3, 5))
        self.same(r.values["a"], [nan, 2, 4])
        self.same(r.values["b"], [0, nan, 4])
        self.assertEqual(r.skipped, {(3, 8), (5, 16)})

    def test_crossings(self):
        v = self.values("o = ta.crossover(close, 5)\nu = ta.crossunder(close, 5)\nc = ta.cross(close, 5)",
                        closes(4, 5, 6, 5, 4, nan, 6))
        self.same(v["o"], [0, 0, 1, 0, 0, 0, 0])
        self.same(v["u"], [0, 0, 0, 0, 1, 0, 0])
        self.same(v["c"], [0, 0, 1, 0, 1, 0, 0])

    def test_barssince_and_valuewhen(self):
        v = self.values("""
            n = ta.barssince(close > 5)
            last = ta.valuewhen(close > 5, close[1], 0)
            older = ta.valuewhen(close > 5, close, 1)
        """, closes(6, 1, 2, 7, 3))
        self.same(v["n"], [0, 1, 2, 0, 1])
        self.same(v["last"], [nan, nan, nan, 2, 2])  # the na of bar 0 is a stored value
        self.same(v["older"], [nan, nan, nan, 6, 6])
        self.same(self.values("n = ta.barssince(close > 5)", closes(1, 6, 1))["n"], [nan, 0, 1])

    def test_indicators(self):
        v = self.values("""
            hi = ta.highest(2)
            lo = ta.lowest(close, 2)
            ch = ta.change(close)
            roc = ta.roc(close, 1)
            tot = math.sum(close, 2)
            ema = ta.ema(close, 3)
            tr = ta.tr
            tr1 = ta.tr(true)
            tr2 = ta.tr[1]
            [mid, up, dn] = ta.bb(close, 2, 2)
            dev = ta.dev(close, 2)
            atr = ta.atr(2)
        """, closes(2, 4, 8))
        self.same(v["hi"], [nan, 5, 9])
        self.same(v["lo"], [nan, 2, 4])
        self.same(v["ch"], [nan, 2, 4])
        self.same(v["roc"], [nan, 100, 100])
        self.same(v["tot"], [nan, 6, 12])
        self.same(v["ema"], [2, 3, 5.5])
        self.same(v["tr"], [nan, 3, 5])
        self.same(v["tr1"], [2, 3, 5])
        self.same(v["tr2"], [nan, nan, 3])
        self.same(v["mid"], [nan, 3, 6])
        np.testing.assert_allclose(v["up"], [nan, 5, 10])
        np.testing.assert_allclose(v["dn"], [nan, 1, 2])
        self.same(v["dev"], [nan, 1, 2])
        self.same(v["atr"], [nan, 2.5, 3.75])


FLAT = [10, 11, 9, 10]
BRACKET = """
    if bar_index == 0
        strategy.entry("L", strategy.long)
        strategy.exit("X", "L", stop=8, limit=12)
"""


class Fills(Case):
    def trades(self, text, data, version=6, still_open=None):
        r = run(pine(text, version), data)
        self.assertEqual(r.open, still_open)
        return r.trades

    def test_market_entry_and_close(self):
        r = run(pine("""
            if bar_index == 0
                strategy.entry("L", strategy.long)
            if bar_index == 2
                strategy.close("L")
            if bar_index == 4
                strategy.close_all()
            size = strategy.position_size
            avg = strategy.position_avg_price
            was = strategy.position_size[1]
            count = strategy.opentrades
        """), bars(FLAT, [11, 12, 10, 11], FLAT, [13, 14, 12, 13], FLAT, FLAT))
        self.assertEqual(r.trades, [(1, 1, 11.0, 3, 13.0, "exit")])
        self.same(r.values["size"], [0, 1, 1, 0, 0, 0])
        self.same(r.values["avg"], [nan, 11, 11, nan, nan, nan])
        self.same(r.values["was"], [nan, 0, 1, 1, 0, 0])
        self.same(r.values["count"], [0, 1, 1, 0, 0, 0])
        self.assertEqual([len(x) for x in r.orders], [1, 0, 1, 0, 1, 0])

    def test_close_names_its_entry(self):
        text = "if bar_index == 0\n    strategy.entry('L', strategy.long)\nstrategy.close('S')"
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, FLAT), still_open=(1, 1, 10.0)), [])

    def test_bracket_acts_on_the_fill_bar_along_the_path(self):
        # Both levels are inside bar 1. The open is nearer the high, so the target comes first, then the reverse.
        self.assertEqual(self.trades(BRACKET, bars(FLAT, [10, 12.5, 7, 10])), [(1, 1, 10.0, 1, 12.0, "target")])
        self.assertEqual(self.trades(BRACKET, bars(FLAT, [10, 13, 7.5, 10])), [(1, 1, 10.0, 1, 8.0, "stop")])
        # Equal distances: the low first.
        self.assertEqual(self.trades(BRACKET, bars(FLAT, [10, 13, 7, 10])), [(1, 1, 10.0, 1, 8.0, "stop")])

    def test_gap_through_a_level_fills_at_the_open(self):
        self.assertEqual(self.trades(BRACKET, bars(FLAT, FLAT, [7, 7.5, 6, 7])), [(1, 1, 10.0, 2, 7.0, "stop")])
        self.assertEqual(self.trades(BRACKET, bars(FLAT, FLAT, [14, 15, 13, 14])), [(1, 1, 10.0, 2, 14.0, "target")])
        # The entry itself gaps below its stop: out at once.
        self.assertEqual(self.trades(BRACKET, bars(FLAT, [7, 9, 6, 8])), [(1, 1, 7.0, 1, 7.0, "stop")])

    def test_short_bracket(self):
        text = BRACKET.replace("long", "short").replace("stop=8, limit=12", "stop=12, limit=8")
        self.assertEqual(self.trades(text, bars(FLAT, [10, 12.5, 7, 10])), [(1, -1, 10.0, 1, 12.0, "stop")])
        self.assertEqual(self.trades(text, bars(FLAT, [10, 11, 7, 10])), [(1, -1, 10.0, 1, 8.0, "target")])

    def test_an_exit_with_nothing_pending_is_ignored(self):
        text = """
            strategy.exit("X", stop=9.5)
            if bar_index == 0
                strategy.entry("L", strategy.long)
        """
        # On bar 0 the exit comes before the entry exists; the one of bar 1's close acts on bar 2.
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, FLAT)), [(1, 1, 10.0, 2, 9.5, "stop")])

    def test_exit_from_the_entry_price_acts_after_the_fill_bar(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
            a = strategy.position_avg_price
            strategy.exit("X", "L", stop=a - 1, limit=a + 3)
        """
        data = bars(FLAT, [10, 11, 8, 9.5], [9.5, 10, 9.2, 9.5], [9.5, 9.6, 8, 9])
        self.assertEqual(self.trades(text, data), [(1, 1, 10.0, 3, 9.0, "stop")])

    def test_exits_are_replaced_and_na_levels_are_not_placed(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
            if bar_index == 1
                strategy.exit("X", stop=8.5, limit=na)
            if bar_index == 2
                strategy.exit("X", stop=9.5)
            if bar_index >= 3
                strategy.exit("X", stop=na, limit=na)
        """
        high = [10.5, 11, 10, 10.5]
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, FLAT, high, high, FLAT)), [(1, 1, 10.0, 5, 9.5, "stop")])

    def test_reversal(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
                strategy.exit("XL", "L", stop=5)
            if bar_index == 1
                strategy.entry("L", strategy.long)
            if bar_index == 2
                strategy.close("L")
                strategy.entry("S", strategy.short)
                strategy.exit("XS", "S", stop=13)
        """
        data = bars(FLAT, FLAT, FLAT, [11, 12, 10, 11], [11, 14, 10, 11], [5, 6, 4, 5])
        self.assertEqual(self.trades(text, data), [(1, 1, 10.0, 3, 11.0, "reverse"), (3, -1, 11.0, 4, 13.0, "stop")])

    def test_the_later_entry_of_a_bar_wins(self):
        text = "if bar_index == 0\n    strategy.entry('L', strategy.long)\n    strategy.entry('S', strategy.short)"
        self.assertEqual(self.trades(text, bars(FLAT, FLAT), still_open=(1, -1, 10.0)), [])

    def test_a_same_side_entry_does_not_save_a_closing_position(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
            if bar_index == 1
                strategy.close("L")
                strategy.entry("L", strategy.long)
        """
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, FLAT, FLAT)), [(1, 1, 10.0, 2, 10.0, "exit")])

    def test_close_immediately(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
            if bar_index == 1
                strategy.close_all(immediately=true)
        """
        self.assertEqual(self.trades(text, bars(FLAT, [10, 11, 9, 10.5], FLAT)), [(1, 1, 10.0, 1, 10.5, "close")])

    def test_limit_entry_rests_and_its_exit_acts_on_the_rest_of_the_path(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long, limit=8)
                strategy.exit("X", "L", stop=7, limit=10.5)
        """
        # Bar 2 goes 10, 11, 7.5, 9.5: the target was passed before the fill, and is not reached after it.
        data = bars(FLAT, FLAT, [10, 11, 7.5, 9.5], [9.5, 10, 6, 7])
        self.assertEqual(self.trades(text, data), [(2, 1, 8.0, 3, 7.0, "stop")])
        # Low first: 10, 7.5, 12.6, 9. The fill at 8 comes before the target.
        self.assertEqual(self.trades(text, bars(FLAT, [10, 12.6, 7.5, 9])), [(1, 1, 8.0, 1, 10.5, "target")])
        # A gap below the limit fills at the open.
        self.assertEqual(self.trades(text, bars(FLAT, [7.5, 8, 7.2, 8]), still_open=(1, 1, 7.5)), [])

    def test_a_new_limit_replaces_the_resting_one(self):
        text = "if bar_index < 2\n    strategy.entry('L', strategy.long, limit=8 - bar_index)"
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, [10, 11, 7.5, 9], [9, 10, 6, 9]),
                                     still_open=(3, 1, 7.0)), [])

    def test_a_limit_on_the_open_side_waits_until_flat(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
            if bar_index == 1
                strategy.entry("L2", strategy.long, limit=9.5)
            if bar_index == 2
                strategy.close("L")
        """
        self.assertEqual(self.trades(text, bars(*[FLAT] * 5), still_open=(4, 1, 9.5)), [(1, 1, 10.0, 3, 10.0, "exit")])

    def test_an_opposite_limit_reached_in_a_position_is_refused(self):
        text = """
            if bar_index == 0
                strategy.entry("L", strategy.long)
                strategy.entry("S", strategy.short, limit=12)
        """
        self.trades(text, bars(FLAT, FLAT), still_open=(1, 1, 10.0))
        with self.assertRaises(NotImplementedError):
            self.trades(text, bars(FLAT, [10, 12, 9, 10]))

    def test_bars_without_prices(self):
        hole = [nan, 20, 1, 10]
        self.assertEqual(self.trades(BRACKET, bars(FLAT, hole, [11, 11.5, 10, 11], hole, [11, 11.5, 7, 9])),
                         [(2, 1, 11.0, 4, 8.0, "stop")])
        text = "if bar_index == 1\n    strategy.close_all()\nif bar_index == 0\n    strategy.entry('L', strategy.long)"
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, hole, [12, 13, 11, 12])), [(1, 1, 10.0, 3, 12.0, "exit")])
        self.same(self.values("n = ta.cum(1)", bars(FLAT, hole, FLAT))["n"], [1, 2, 3])  # the script still runs

    def test_when_in_v5(self):
        text = "strategy.entry('L', strategy.long, when=close[1] > 0)"
        self.assertEqual(self.trades(text, bars(FLAT, FLAT, [12, 13, 11, 12]), 5, still_open=(2, 1, 12.0)), [])


if __name__ == "__main__":
    unittest.main()
