"""LUC-150: diagnostics that named an option that doesn't exist, or pointed at the wrong place.

- W0220 tells a signal to opt in with ``Signal(fn, restated="allow")``: the
  ``@signal`` decorator has no ``restated=``. A strategy's and a portfolio's
  help is unchanged. ``weir explain W0220`` and ``W0221`` name the three
  places ``restated=`` is.
- W0221 underlines the event input (``eps: Events(...)``) declared ``vintage="restated"``.
- W0501 underlines ``capacity=`` for ``Capacity(open_from="fill_bar")``, and,
  for a sweep of a program with an event input, that input.
- W0245 and W0247 underline the ``costs=`` that gave the costs: the
  decorator's keyword, the call that made the program, or the rules'
  ``Orders(costs=...)``. They no longer point at ``open``.

Each location is checked by the source text it underlines. A call that makes
a program with a decorated function's ``fn`` is the location, not the
decorator's valid argument; with no source (``exec``, the REPL) there is no
location; and a program made by a call pickles as before, under spawn too.
"""

import linecache
import multiprocessing
import os
import pickle
import sys
import unittest

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Capacity, Costs, Orders, Price, Ratio, Signal, Strategy, Time, Volume, Weights,  # noqa: E402
                  portfolio, signal, strategy, units, where)
from weir.diagnostics import EXPLANATIONS, WeirError  # noqa: E402
from weir.events import Events  # noqa: E402


def underlined(loc) -> str:
    """The source text a location underlines."""
    lines = [linecache.getline(loc.filename, n).rstrip("\n") for n in range(loc.lineno, loc.end_lineno + 1)]
    if len(lines) == 1:
        return lines[0][loc.col:loc.end_col]
    return "\n".join([lines[0][loc.col:], *lines[1:-1], lines[-1][:loc.end_col]])


def error(thunk):
    try:
        thunk()
    except WeirError as e:
        assert len(e.diagnostics) == 1, e.codes
        return e.diagnostics[0]
    raise AssertionError("no WeirError")


def restated_sig(t: Time, x: Ratio, eps: Events(a=Ratio, bar="1h", period=True, vintage="restated")) -> Ratio:
    return eps.a + x


def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > 0.0, 1.0, 0.0))


def weights(open: Price, close: Price) -> Weights:
    return Weights(where(close > 0.0, 0.5, 0.0))


def _run_in_child(prog):
    return prog.name, type(prog).__name__, prog.saved_ir()


class Restated(unittest.TestCase):
    def test_w0220_names_signal_for_a_signal(self):
        d = error(lambda: signal(restated_sig))
        self.assertEqual(d.code, "W0220")
        self.assertEqual(d.help[1], 'use a point-in-time table (`vintage="pit"`), or, for research only, opt in '
                                    'with `Signal(fn, restated="allow")` (the `@signal` decorator has no '
                                    '`restated=`): the results are marked and `save()` refuses it (W0221)')
        self.assertEqual(underlined(d.loc), "eps.a + x")
        self.assertTrue(Signal(restated_sig, restated="allow").restated)  # the opt-in it names exists

    def test_w0220_for_a_strategy_and_a_portfolio_is_unchanged(self):
        def r(t: Time, open: Price, high: Price, low: Price, close: Price,
              eps: Events(v=Ratio, bar="1h", vintage="restated")):
            return Orders(entry=where(eps.v > 0.0, 1.0, 0.0))

        def w(t: Time, open: Price, close: Price, eps: Events(v=Ratio, bar="1h", vintage="restated")):
            return Weights(where(eps.v > 0.0, 1.0, 0.0))
        for thunk, deco in ((lambda: Strategy(r, "r"), "@strategy"), (lambda: portfolio(w), "@portfolio")):
            with self.subTest(deco=deco):
                d = error(thunk)
                self.assertEqual(d.help[1], 'use a point-in-time table (`vintage="pit"`), or, for research only, '
                                            f'opt in with `{deco}(..., restated="allow")`: the results are marked '
                                            'and `save()` refuses it (W0221)')

    def test_explanations_name_where_restated_is(self):
        for code in ("W0220", "W0221"):
            with self.subTest(code=code):
                self.assertNotIn("@signal(", EXPLANATIONS[code])
                self.assertIn("Signal(", EXPLANATIONS[code])
                self.assertIn("@portfolio", EXPLANATIONS[code])
        self.assertIn('opt in with `Signal(fn, restated="allow")`,\n`@strategy(..., restated="allow")` or '
                      '`@portfolio(..., restated="allow")`', EXPLANATIONS["W0220"])
        self.assertTrue(EXPLANATIONS["W0221"].startswith(
            'A signal built on a restated event table can\'t be saved.\n\n`restated="allow"` (on `Signal(...)`, '
            '`@strategy` or `@portfolio`) lets a\nbacktest read a `vintage="restated"` table (design 0023, D6).'))

    def test_w0221_underlines_the_restated_input(self):
        d = error(lambda: Signal(restated_sig, restated="allow").saved_ir())
        self.assertEqual(d.code, "W0221")
        self.assertEqual(d.message, "`restated_sig` can't be saved: its results come from a "
                                    "`vintage=\"restated\"` event table (`restated=\"allow\"`)")
        self.assertEqual(underlined(d.loc), 'eps: Events(a=Ratio, bar="1h", period=True, vintage="restated")')

    def test_w0221_of_a_strategy(self):
        @strategy(size=units(1), restated="allow")
        def r(t: Time, open: Price, high: Price, low: Price, close: Price,
              pit: Events(u=Ratio, bar="1h", vintage="pit"),
              eps: Events(v=Ratio, bar="1h", vintage="restated")) -> Orders:
            return Orders(entry=where(eps.v + pit.u > 0.0, 1.0, 0.0))
        d = error(r.saved_ir)
        self.assertEqual(d.code, "W0221")
        self.assertEqual(underlined(d.loc), 'eps: Events(v=Ratio, bar="1h", vintage="restated")')


class Saving(unittest.TestCase):
    def test_w0501_fill_bar_underlines_capacity(self):
        @strategy(size=units(1),
                  capacity=Capacity(0.1, open_from="fill_bar"))
        def r(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(close > 0.0, 1.0, 0.0))
        d = error(r.saved_ir)
        self.assertEqual(d.code, "W0501")
        self.assertEqual(d.message, "`r` can't be saved: it has `Capacity(open_from=\"fill_bar\")`")
        self.assertEqual(underlined(d.loc), 'capacity=Capacity(0.1, open_from="fill_bar")')

    def test_w0501_fill_bar_made_by_a_call(self):
        def r(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
            return Orders(entry=where(close > 0.0, 1.0, 0.0))
        s = Strategy(r, "r", capacity=Capacity(0.1, open_from="fill_bar"))
        d = error(s.saved_ir)
        self.assertEqual(underlined(d.loc), 'Strategy(r, "r", capacity=Capacity(0.1, open_from="fill_bar"))')

    def test_w0501_sweep_underlines_the_event_input(self):
        def ev(t: Time, x: Ratio, eps: Events(a=Ratio, bar="1h")) -> Ratio:
            return eps.a + x
        d = error(lambda: weir.sweep(lambda k: Signal(ev), pd.DataFrame({"x": [1.0]}), grid={"k": [1]},
                                     errors="raise"))
        self.assertEqual(d.code, "W0501")
        self.assertEqual(underlined(d.loc), 'eps: Events(a=Ratio, bar="1h")')


class Costs_(unittest.TestCase):
    def test_w0245_underlines_the_decorators_costs(self):
        def make():
            @strategy(size=units(1), costs=Costs(slippage_pct=-1))
            def r(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(close > 0.0, 1.0, 0.0))
        d = error(make)
        self.assertEqual(d.code, "W0245")
        self.assertEqual(d.message, "`Costs(slippage_pct=-1)` is out of range")
        self.assertEqual(underlined(d.loc), "costs=Costs(slippage_pct=-1)")

    def test_w0245_made_by_a_call(self):
        d = error(lambda: Strategy(rules, "c", costs=Costs(half_spread_pct=100.0)))
        self.assertEqual(d.code, "W0245")
        self.assertEqual(underlined(d.loc), 'Strategy(rules, "c", costs=Costs(half_spread_pct=100.0))')
        d = error(lambda: strategy(rules, costs=Costs(slippage_pct=float("nan"))))
        self.assertEqual(underlined(d.loc), 'strategy(rules, costs=Costs(slippage_pct=float("nan")))')

    def test_w0245_underlines_the_rules_costs(self):
        def make():
            @strategy(size=units(1))
            def r(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=where(close > 0.0, 1.0, 0.0), costs=Costs(half_spread_pct=200.0))
        d = error(make)
        self.assertEqual(d.code, "W0245")
        self.assertEqual(underlined(d.loc), "costs=Costs(half_spread_pct=200.0)")

    def test_w0245_of_a_series_underlines_the_rules_costs(self):
        def make():
            @strategy(size=units(1))
            def r(open: Price, high: Price, low: Price, close: Price, spread: Price) -> Orders:
                return Orders(entry=where(close > 0.0, 1.0, 0.0), costs=Costs(slippage_pct=spread / 2))
        d = error(make)
        self.assertEqual(d.code, "W0245")
        self.assertEqual(d.message, "`slippage_pct` must be a Ratio series (a percent), but is price")
        self.assertEqual(underlined(d.loc), "costs=Costs(slippage_pct=spread / 2)")

    def test_w0247_underlines_the_portfolios_costs(self):
        def make():
            @portfolio(costs=Costs(commission_pct=0.1, slippage_pct=0.05))
            def w(open: Price, close: Price) -> Weights:
                return Weights(where(close > 0.0, 0.5, 0.0))
        d = error(make)
        self.assertEqual(d.code, "W0247")
        self.assertEqual(d.message, "`slippage_pct=` and `half_spread_pct=` aren't supported on a `@portfolio` yet")
        self.assertEqual(underlined(d.loc), "costs=Costs(commission_pct=0.1, slippage_pct=0.05)")
        d = error(lambda: portfolio(weights, costs=Costs(slippage=0.01, max_age=3)))
        self.assertEqual(d.code, "W0247")
        self.assertEqual(underlined(d.loc), "portfolio(weights, costs=Costs(slippage=0.01, max_age=3))")

    def test_w0245_of_a_portfolio(self):
        d = error(lambda: portfolio(weights, costs=Costs(slippage_pct=-0.1)))
        self.assertEqual(d.code, "W0245")
        self.assertEqual(underlined(d.loc), "portfolio(weights, costs=Costs(slippage_pct=-0.1))")



@strategy(size=units(1), costs=Costs(slippage_pct=0.1), capacity=Capacity(0.1))
def decorated(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(entry=where(close > 0.0, 1.0, 0.0))


class Review(unittest.TestCase):
    def test_a_call_reusing_a_decorated_function_is_the_location(self):
        d = error(lambda: Strategy(decorated.fn, "x", costs=Costs(slippage_pct=-1)))
        self.assertEqual(d.code, "W0245")
        self.assertEqual(underlined(d.loc), 'Strategy(decorated.fn, "x", costs=Costs(slippage_pct=-1))')
        s = Strategy(decorated.fn, "y", capacity=Capacity(0.1, open_from="fill_bar"))
        d = error(s.saved_ir)
        self.assertEqual(d.code, "W0501")
        self.assertEqual(underlined(d.loc), 'Strategy(decorated.fn, "y", capacity=Capacity(0.1, open_from="fill_bar"))')

    def test_no_source_gives_no_location(self):
        found = {}
        src = (
            "def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:\n"
            "    return Orders(entry=where(close > 0.0, 1.0, 0.0))\n"
            "def w(open: Price, close: Price) -> Weights:\n"
            "    return Weights(where(close > 0.0, 0.5, 0.0))\n"
            "found['W0245'] = error(lambda: Strategy(rules, 'x', costs=Costs(slippage_pct=-1)))\n"
            "found['W0247'] = error(lambda: portfolio(w, costs=Costs(slippage_pct=0.1)))\n"
            "found['W0501'] = error(Strategy(rules, 'y', capacity=Capacity(0.1, open_from='fill_bar')).saved_ir)\n")
        exec(compile(src, "<string>", "exec"), {**globals(), "found": found})
        for code, d in found.items():
            with self.subTest(code=code):
                self.assertEqual(d.code, code)
                self.assertIsNone(d.loc)

    def test_a_program_made_by_a_call_pickles(self):
        progs = [Signal(restated_sig, restated="allow"), Signal(rules_signal),
                 Strategy(rules, "s", costs=Costs(slippage=0.01))]  # `portfolio(fn, ...)` doesn't pickle on main either
        for prog in progs:
            with self.subTest(prog=prog.name):
                back = pickle.loads(pickle.dumps(prog))
                self.assertNotIn("_made_at", back.__dict__)
                self.assertEqual(list(back.__dict__), [k for k in prog.__dict__ if k != "_made_at"])
                self.assertEqual(back.ir.node_lines(), prog.ir.node_lines())

    def test_a_program_made_by_a_call_pickles_under_spawn(self):
        prog = Strategy(rules, "s", costs=Costs(slippage=0.01))
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            self.assertEqual(pool.apply(_run_in_child, (prog,)), ("s", "Strategy", prog.saved_ir()))


def rules_signal(t: Time, x: Ratio) -> Ratio:
    return x * 2.0


if __name__ == "__main__":
    unittest.main()
