"""Eight places in the engine where a planted mistake changed a result and no test noticed (the first mutation run on
GitHub). Each case here is worked out by hand in the comments, and runs on both engines, long and short where both exist.

A tick of 2.5 is 5/2: prices are ``ticks * 5 / 2``. With a tick such as 0.25, 1/4, the numerator is 1, and a product
with it can be swapped for a quotient unseen."""

import ctypes
import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import Events, engine_rust  # noqa: E402
from test_futures import US_H, grid, nq, table, us  # noqa: E402
from weir import (Breakeven, Margin, Orders, Price, Ratio, Time, Weights, WeirWarning, contracts, hour, portfolio,  # noqa: E402
                  rolling_sum, signal, strategy, timeframe, trail, units, where)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
CHI = "America/Chicago"
nan = math.nan


def results(program, data):
    """The program's backtest on each engine."""
    for engine in ENGINES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            yield engine, program.backtest(data, engine=engine)


def daily(rows, columns):
    return pd.DataFrame(rows, columns=columns, index=pd.date_range("2024-01-01", periods=len(rows), tz="UTC"), dtype=float)


class Broker(unittest.TestCase):
    OHLC = ["open", "high", "low", "close", "sig"]

    def test_1_a_trail_in_ticks(self):
        """``trail(d)`` with ``d`` on the prices' own grid: the stop is the best price less 2 (plus 2 for a short)."""
        P = Price(tick=1.0)

        @strategy(size=units(1), capital=10_000)
        def s(open: P, high: P, low: P, close: P, sig: Ratio, behind: P) -> Orders:
            return Orders(entry=sig, stop=trail(behind))

        # long: bought at 100, best 105, so the stop is 105 - 2 = 103; the next bar falls to 102 and sells there
        # short: sold at 100, best 95, so the stop is 95 + 2 = 97; the next bar rises to 98 and buys there
        for side, bar, after, stop in ((1, [100, 105, 100, 104], [104, 104, 102, 102], 103.0),
                                       (-1, [100, 100, 95, 96], [96, 98, 96, 98], 97.0)):
            data = daily([[100, 100, 100, 100, side], [*bar, 0], [*after, 0]], self.OHLC).assign(behind=2.0)
            for engine, res in results(s, data):
                with self.subTest(side=side, engine=engine):
                    self.assertEqual(res.bars["stop"].iat[1], stop)
                    self.assertEqual((res.trades["exit_price"].iat[0], res.trades["reason"].iat[0]), (stop, "stop"))

    def test_2_a_breakeven_offset_in_ticks(self):
        """``Breakeven(offset=)`` on the prices' own grid, 1.75 or 7 ticks of 0.25: the stop goes to the entry price plus
        1.75 (less 1.75 for a short)."""
        P = Price(tick=0.25)
        for side in (1, -1):
            @strategy(size=units(1), capital=10_000)
            def s(open: P, high: P, low: P, close: P, sig: Ratio, trigger: P, offset: P) -> Orders:
                return Orders(entry=sig, breakeven=Breakeven(trigger, offset=offset))

            # long: bought at 100; the bar's high of 103 passes the trigger, 102: the stop is 101.75. The next bar falls
            # to 101. Short: sold at 100; the low of 97 passes 98: the stop is 98.25. The next bar rises to 99
            bar, after = ([100, 103, 100, 103], [103, 103, 101, 101]) if side > 0 else ([100, 100, 97, 97], [97, 99, 97, 99])
            data = daily([[100, 100, 100, 100, side], [*bar, 0], [*after, 0]], self.OHLC)
            data["trigger"], data["offset"] = 100.0 + 2 * side, 1.75
            stop = 100.0 + 1.75 * side
            for engine, res in results(s, data):
                with self.subTest(side=side, engine=engine):
                    self.assertEqual((res.bars["stop_floor"].iat[1], res.bars["stop"].iat[1]), (stop, stop))
                    self.assertEqual((res.trades["exit_price"].iat[0], res.trades["reason"].iat[0]), (stop, "stop"))

    def test_6_an_average_price_after_a_split(self):
        """A tick of 2.5. Ten shares at 1,002.5 (401 ticks) are twenty at 501.25 after a 2-for-1 split: 200.5 ticks,
        ``200.5 * 5 / 2``. At a close of 505 (202 ticks) twenty have made ``20 * (1.5 ticks * 5 / 2) = 75``."""
        P = Price(tick=2.5)

        @strategy(size=units(10), capital=100_000, splits=True)
        def s(open: P, high: P, low: P, close: P, sig: Ratio) -> Orders:
            return Orders(entry=sig)
        data = daily([[1002.5] * 4, [1002.5] * 4, [502.5, 505, 502.5, 505], [505, 507.5, 505, 507.5]],
                     ["open", "high", "low", "close"])
        data["_split"] = [1.0, 1.0, 2.0, 1.0]
        for side in (1, -1):
            data["sig"] = [float(side), 0.0, 0.0, 0.0]
            for engine, res in results(s, data):
                with self.subTest(side=side, engine=engine):
                    self.assertEqual(res.bars["position"].tolist(), [0.0, 10.0 * side, 20.0 * side, 20.0 * side])
                    self.assertEqual(res.bars["avg_price"].tolist()[1:], [1002.5, 501.25, 501.25])
                    # 507.5 is 203 ticks: 20 * (2.5 ticks * 5 / 2) = 125
                    self.assertEqual(res.equity.tolist(), [100_000.0, 100_000.0, 100_000.0 + 75 * side,
                                                           100_000.0 + 125 * side])


class Futures(unittest.TestCase):
    def test_3_equal_open_interest_does_not_roll(self):
        """``Roll.open_interest`` rolls when the next contract has more. At 100 and 100 it doesn't; at 100 and 101 it
        does, at the first open after the session in which the value is known."""
        tb, P = table(), Price(tick=0.25)
        times = grid("2026-12-01 17:00", "2026-12-04 16:00", US_H)

        @strategy(futures=nq(wf.Roll.open_interest()), size=contracts(1), capital=1_000_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        for interest, rolls in ((100.0, 0), (101.0, 1)):
            rows = [(pd.Timestamp(int(t), unit="us", tz="UTC"), name, *[price] * 4, 10.0, oi) for t in times
                    for name, price, oi in (("NQZ26", 20_000.0, 100.0), ("NQH27", 20_200.0, interest))]
            chain = wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume",
                                                         "open_interest"]), tb)
            for engine, res in results(s, chain):
                with self.subTest(interest=interest, engine=engine):
                    self.assertEqual(int(res.bars["roll_new_price"].notna().sum()), rolls)
                    self.assertEqual(res.bars["position"].iat[-1], 1.0)

    def test_7_per_contract_margin_at_a_reversal_on_the_roll(self):
        """12,000 dollars of margin a contract, on 24,100. Two contracts at 21,000 take 24,000. The rate read there is
        12,000 / (21,000 * 20) = 1/35 of the value. At the roll the next contract opens at 21,210, 1% higher, and the
        rate is divided by 1.01, so two still take 24,000 and the reversal opens two. Undivided it would ask for
        2 * 21,210 * 20 / 35 = 24,240, more than there is: one contract."""
        P = Price(tick=0.25)
        rows = []
        # the roll is decided on the 07:30 bar and filled at 08:30; so is the reversal
        for hhmm in ("04:30", "05:30", "06:30", "07:30", "08:30", "09:30"):
            t = pd.Timestamp(us(f"2026-12-10 {hhmm}"), unit="us", tz="UTC")
            rows += [(t, name, *[price] * 4, 1000.0) for name, price in (("NQZ26", 21_000.0), ("NQH27", 21_210.0))]
        chain = wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"]), table())
        for side in (1.0, -1.0):
            @strategy(futures=nq(), size=contracts(2), capital=24_100,
                      margin=Margin.per_contract(initial=12_000, maintenance=10_000))
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(hour(t, CHI) < 7, side, -side), when_in_position="reverse")
            for engine, res in results(s, chain):
                with self.subTest(side=side, engine=engine):
                    self.assertEqual(res.bars["position"].tolist(), [0.0] + [2 * side] * 3 + [-2 * side] * 2)
                    self.assertEqual(res.bars["entry_price"].iat[4], 21_210.0)

    def test_7_per_contract_maintenance_on_the_rolls_bar(self):
        """10,000 dollars of maintenance a contract. The rate read at 20,000 is 10,000 / (20,000 * 20) = 1/40 of the
        value. At the roll the next contract opens at 20,200, 1% higher, and the rate is divided by 1.01: 10,000 on
        404,000.

        Long, on 13,940: 1% lower, at 19,998, the account has 13,940 - 202 * 20 = 9,900, and the maintenance there is
        1% less than 10,000, the same 9,900: that is the liquidation price. At 1/40 it would be 19,503 / 0.975 =
        20,003.08, so a low of 20,000 tells them apart.
        Short, on 14,140: 1% higher, at 20,402, the account has 14,140 - 4,040 = 10,100, and the maintenance is 10,100.
        At 1/40 it would be 20,907 / 1.025 = 20,397.07, so a high of 20,400 tells them apart."""
        P, hours = Price(tick=0.25), ("04:30", "05:30", "06:30", "07:30", "08:30", "09:30")
        for side, capital, near, past, level in ((1.0, 13_940, 20_000.0, 19_990.0, 19_998.0),
                                                 (-1.0, 14_140, 20_400.0, 20_410.0, 20_402.0)):
            @strategy(futures=nq(), size=contracts(1), capital=capital,
                      margin=Margin.per_contract(initial=12_000, maintenance=10_000))
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(hour(t, CHI) < 6, side, 0.0))
            for worst, exits in ((near, []), (past, [(level, "liquidation")])):
                rows = []
                for hhmm in hours:   # the roll fills at the 08:30 open
                    t = pd.Timestamp(us(f"2026-12-10 {hhmm}"), unit="us", tz="UTC")
                    far = worst if hhmm == "08:30" else 20_200.0
                    rows += [(t, "NQZ26", *[20_000.0] * 4, 1000.0),
                             (t, "NQH27", 20_200.0, max(20_200.0, far), min(20_200.0, far), 20_200.0, 1000.0)]
                chain = wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"]),
                                 table())
                for engine, res in results(s, chain):
                    with self.subTest(side=side, worst=worst, engine=engine):
                        closed = res.trades[res.trades["exit_price"].notna()]
                        self.assertEqual(list(zip(closed["exit_price"], closed["reason"])), exits)
                        self.assertEqual(res.bars["position"].tolist(),
                                         [0.0] + [side] * 3 + [0.0 if exits else side] * 2)


class Portfolios(unittest.TestCase):
    def test_4_a_small_closing_order_with_nothing_to_size_with(self):
        """On 1,000, at prices of 10: 1,500 of A on credit, 300 of B, 100 of C. C then falls to 5, so its 10 units are
        worth 50. At the second rebalance everything should go. A has no row, and its 1,500 are more than the account,
        so there is nothing to size with; D's price is below 0. Then only the targets of 0 are closed: B's 30 units,
        and C's 10 units only where 50 isn't below ``min_notional``."""
        times = pd.date_range("2024-01-01", periods=4, tz="UTC")
        for side in (1.0, -1.0):
            weights = {"A": 1.5, "B": 0.3 * side, "C": 0.1 * side, "D": 0.0}
            rows = []
            for i, t in enumerate(times):
                for name, w in weights.items():
                    if name == "A" and i == 2:
                        continue
                    price = {"C": 5.0, "D": -1.0}.get(name, 10.0) if i >= 2 else 10.0
                    rows.append((t, name, price, price, w if i == 0 else 0.0, float(i in (0, 2))))
            data = pd.DataFrame(rows, columns=["t", "name", "open", "close", "w", "go"]).set_index(["t", "name"])
            for least, small in ((0.0, 0.0), (50.0, 0.0), (50.5, 10.0 * side), (100.0, 10.0 * side)):
                @portfolio(capital=1_000, max_gross=2.0, cash_buffer=0.0, long_only=False, min_notional=least)
                def p(open: Price, close: Price, w: Ratio, go: Ratio) -> Weights:
                    return Weights(w, rebalance=go > 0.0)
                for engine, res in results(p, data):
                    with self.subTest(side=side, min_notional=least, engine=engine):
                        held = res.bars["units"].unstack()
                        self.assertEqual(held.iloc[1].tolist(), [150.0, 30.0 * side, 10.0 * side, 0.0])
                        self.assertEqual(held.iloc[3].tolist(), [150.0, 0.0, small, 0.0])
                        self.assertEqual(res.equity.tolist(), [1_000.0] * 2 + [1_000.0 - 50 * side] * 2)

    def test_5_the_mark_after_a_split_without_a_close(self):
        """A tick of 2.5. Half of 10,000 buys 10 shares at 500, 200 ticks. After a 3-for-1 split they are 30, marked at
        200/3 = 66.67 ticks, no whole number: ``30 * (66.67 * 5 / 2)`` is still 5,000. The split's day has no close, so
        that mark is what the account is worth. At 66 whole ticks it would be 4,950."""
        P = Price(tick=2.5)
        data = daily([[500, 500], [500, 500], [nan, nan], [170, 170]], ["open", "close"])
        data["_split"], data["go"] = [1.0, 1.0, 3.0, 1.0], [1.0, 0.0, 0.0, 0.0]
        for side in (1.0, -1.0):
            @portfolio(capital=10_000, cash_buffer=0.0, long_only=False, splits=True)
            def p(open: P, close: P, go: Ratio) -> Weights:
                return Weights(0.5 * side, rebalance=go > 0.0)
            for engine, res in results(p, data.assign(name="A").set_index("name", append=True)):
                with self.subTest(side=side, engine=engine):
                    self.assertEqual(res.bars["units"].tolist(), [0.0, 10 * side, 30 * side, 30 * side])
                    self.assertAlmostEqual(res.equity.iat[2], 10_000.0, 9)
                    self.assertEqual(res.equity.iat[3], 10_000.0 + side * (30 * 170 - 5_000))   # 170 is 68 ticks


class Overflow(unittest.TestCase):
    """The warning for results past 2^53 ticks counts them and names the first row. Here they come from a sum over the
    last two hours of 15-minute bars: hour ``k`` is known on row ``4k + 3``, and its sum is past the limit when both hours
    closed at 2^53. The engine works in blocks of 1,024 rows, so row 1,203 is in the second."""

    def warned(self, hours, also_now=False):
        P, top = Price(tick=1.0), 2.0 ** 53

        @signal
        def s(t: Time, close: P) -> {"now": P, "two": P}:
            h = timeframe("1h", bar="15min")
            now = close + close if also_now else close
            return {"now": now, "two": rolling_sum(h.last(close), 2, on=h)}
        close = np.where(np.isin(np.arange(2400) // 4, hours), top, 0.0)
        data = pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=2400, freq="15min", tz="UTC"))
        for engine in ENGINES:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s.backtest(data, engine=engine)
            yield engine, [str(x.message) for x in w if "overflow" in str(x.message)]

    def test_8_the_count_and_the_first_row(self):
        for hours, also_now, count, first in (
                ([99, 100, 299, 300, 301], False, 3, 403),   # hour 100 in the first block, 300 and 301 in the second
                ([299, 300, 301], False, 2, 1203),           # the second block only: 1,024 + 179
                ([99, 100], True, 1 + 8, 396),               # and close + close on the 8 rows of both hours, from 396
                ([99], True, 4, 396)):                       # only close + close: the hours, from row 3, add nothing
            for engine, said in self.warned(hours, also_now):
                with self.subTest(hours=hours, engine=engine):
                    self.assertEqual(len(said), 1)
                    self.assertIn(f"{count} result(s)", said[0])
                    self.assertIn(f"first at row {first})", said[0])


class MoreGaps(unittest.TestCase):
    """Four more places, from a later run. The last two checks are the engine's own, behind the Python package's: a
    program in C or Rust meets them, so they are called here through the C interface."""
    HOUR = 3_600_000_000.0
    T0 = 1_704_067_200_000_000.0   # 2024-01-01 00:00 UTC

    def test_9_a_buckets_date_before_1970(self):
        """``h.date`` counts days since 1970-01-01, so 30 December 1969 is -2 and 31 December -1, also for a bucket that
        starts at 18:00. Six-hour buckets of hourly bars from 30 December 18:00: each is complete on its sixth bar."""
        @signal
        def s(t: Time, close: Price) -> Ratio:
            return timeframe("6h", bar="1h").date
        data = pd.DataFrame({"close": 1.0}, index=pd.date_range("1969-12-30 18:00", periods=36, freq="h", tz="UTC"))
        # starts: the 30th 18:00; the 31st 00:00, 06:00, 12:00, 18:00; 1 January 00:00, complete on the last bar
        want = [nan] * 5 + [-2.0] * 6 + [-1.0] * 24 + [0.0]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                np.testing.assert_array_equal(np.asarray(s.backtest(data, engine=engine)), want)

    def test_10_a_shorts_liquidation_price_beyond_the_grid(self):
        """A tick of 1e-8 goes up to 2^53 ticks, 90,071,992.55. Short 0.001 at 50,000 with 5% maintenance, the
        liquidation price is ``(capital + 50) / (0.001 * 1.05)``: 76,238,095.24 on 80,000, and 95,285,714.29 on 100,000,
        beyond the grid, where a short has none (design 0022, §12)."""
        P = Price(tick=1e-8)
        data = daily([[50_000.0] * 4 + [-1.0], [50_000.0] * 4 + [0.0]], ["open", "high", "low", "close", "sig"])
        for capital, level in ((80_000, 80_050 / 0.00105), (100_000, nan)):
            @strategy(size=units(0.001), capital=capital,
                      margin=Margin(initial=0.1, maintenance=0.05, liquidation_fee_pct=0.0))
            def s(open: P, high: P, low: P, close: P, sig: Ratio) -> Orders:
                return Orders(entry=sig)
            for engine, res in results(s, data):
                with self.subTest(capital=capital, engine=engine):
                    self.assertEqual(res.bars["position"].iat[1], -0.001)
                    np.testing.assert_allclose(res.bars["liq_price"].iat[1], level, rtol=0, atol=1e-6)

    def revised(self):
        """The latest print of a figure, on hourly rows, that adds up the closes too: a state a row changes."""
        @signal
        def s(t: Time, close: Ratio, ev: Events(v=Ratio, bar="1h", period=True, revision=True,
                                                vintage="pit")) -> Ratio:
            return ev.latest(ev.v) + rolling_sum(close, 2)
        return s

    @staticmethod
    def pointers(columns):
        arrays = [np.ascontiguousarray(c, dtype=np.float64) for c in columns]
        kind = ctypes.POINTER(ctypes.c_double)
        return arrays, (kind * len(arrays))(*[a.ctypes.data_as(kind) for a in arrays])

    @unittest.skipUnless("rust" in ENGINES, "the Rust engine isn't built")
    def test_11_a_history_with_rows_closer_than_the_bar(self):
        """An event input says its rows are an hour long. A history whose third row comes half an hour after the second,
        or whose first comes half an hour after the last live one, is refused, and the stream is as it was."""
        live = self.revised().live(engine="rust")
        live.update(t=self.T0, close=1.0)
        live.event("ev", known_at=int(self.T0 + 1.5 * self.HOUR), v=10.0, period=int(self.T0), revision=0)
        stream, before = live._stream, live.state_bytes()
        for hours, taken in (([1.0, 2.0, 2.5], False), ([0.5, 1.5, 2.5], False), ([1.0, 2.0, 3.0], True)):
            with self.subTest(hours=hours):
                rows, columns = self.pointers([self.T0 + self.HOUR * np.array(hours), [2.0, 3.0, 4.0]])
                out = np.full(3, nan)
                rc = stream._lib.weir_stream_feed(stream._h, columns, 2, 3,
                                                  out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                self.assertEqual(rc == 0, taken)
                if taken:
                    self.assertEqual(out.tolist(), [10.0 + 1 + 2, 10.0 + 2 + 3, 10.0 + 3 + 4])
                else:
                    self.assertIn("closer than", str(stream._error("feeding")))
                    self.assertEqual(live.state_bytes(), before)

    @unittest.skipUnless("rust" in ENGINES, "the Rust engine isn't built")
    def test_12_a_tables_revisions_going_down(self):
        """Within a period a later print has a higher revision, or the same: 1 and then 0 is refused, in the order of
        ``known_at`` and not of the table. Another period starts again."""
        T0, H = self.T0, self.HOUR
        program = self.revised().live(engine="rust")._stream._program
        for known, period, revision, taken in (([0, 1], [0, 0], [1, 0], False), ([0, 1], [0, 0], [0, 1], True),
                                               ([0, 1], [0, 0], [1, 1], True), ([0, 1], [0, 1], [1, 0], True),
                                               ([1, 0], [0, 0], [0, 1], False), ([1, 0], [0, 0], [1, 0], True)):
            with self.subTest(known=known, period=period, revision=revision):
                held, tables = self.pointers([T0 + H * np.array(known), T0 - H * np.array(period), revision,
                                              [1.0, 1.0]])
                kind = ctypes.POINTER(ctypes.c_double)
                fields = (kind * 1)(tables[3])
                given = engine_rust._EventTable(known_at=tables[0], len=2, fields=fields, n_fields=1, period=tables[1],
                                                revision=tables[2])
                rows, columns = self.pointers([T0 + H * np.arange(2), [0.0, 0.0]])
                out, err = np.empty(2), ctypes.create_string_buffer(512)
                rc = program._lib.weir_batch_events(program._h, columns, 2, 2, ctypes.byref(given), 1,
                                                    out.ctypes.data_as(kind), err, len(err), None)
                self.assertEqual(rc == 0, taken, err.value)
                if not taken:
                    self.assertIn("`revision` goes down within the period", err.value.decode())


if __name__ == "__main__":
    unittest.main()
