"""What a futures program can read besides prices, live on both engines (design 0038, §6.2): calendar functions,
sessions, timeframes, events and costs by the time of day. On the Rust engine ``Stream::update_chain`` makes the
program's inputs from the contracts' bars, so nothing can be left for Python to feed in.

Each program: the backtest, a live run on each engine, a live run restored on the other engine again and again, and a
backtest of the live log give the same values."""

import ctypes
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from test_futures import CME, nq  # noqa: E402
from test_futures_roll import chain_table, quiet, random_chain  # noqa: E402
from test_futures_rust import rows_of  # noqa: E402
from weir import (Bool, Calendar, Costs, Events, Orders, Price, Ratio, Time, adjusted, by_time, contracts,  # noqa: E402
                  day_of_month, from_entry, hour, local_date, minute, minute_of_day, month, session_close, session_open,
                  signal, strategy, timeframe, weekday, where, year)
from weir.account_rules import AccountRules, DailyLoss, before_close  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
P = Price(tick=0.25)
CHI = "America/Chicago"
HOUR = 3_600_000_000


@signal(futures=nq())
def fields(t: Time, close: P) -> {k: Ratio for k in ("y", "mo", "d", "wd", "h", "mi", "mod", "date", "utc")}:
    return {"y": year(t, CHI), "mo": month(t, CHI), "d": day_of_month(t, CHI), "wd": weekday(t, CHI), "h": hour(t, CHI),
            "mi": minute(t, "Asia/Kolkata"), "mod": minute_of_day(t, CHI), "date": local_date(t, CHI), "utc": hour(t)}


@signal(futures=nq())
def morning_close(t: Time, close: P) -> P:
    return where(hour(t, CHI) == 9, close, close + 1.0)


@strategy(futures=nq(), size=contracts(1), capital=30_000,
          margin=wf.Margin.per_contract(initial=20_000.0, maintenance=19_000.0))
def on_margin(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(hour(t, CHI) < 12, 1.0, -1.0), exit=minute_of_day(t, CHI) == 690)


@signal(futures=nq())
def sessions(t: Time, close: P) -> {"opens": Bool, "closes": Bool, "ends": Bool}:
    return {"opens": session_open(t, "08:30", CHI), "closes": session_close(t, "15:00", CHI, bar="1h"),
            "ends": session_close(t, bar="1h", calendar=CME)}


@signal(futures=nq())
def frames(t: Time, close: P) -> {"done": Ratio, "dev": Ratio, "n": Bool}:
    day = timeframe("1D", bar="1h")
    a = adjusted(close)
    return {"done": a / day.last(a), "dev": a / day.so_far.max(a), "n": day.closed}


@strategy(futures=nq(), size=contracts(1), capital=1_000_000)
def by_the_hour(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(hour(t, CHI) == 9, 1.0, 0.0), exit=hour(t, "UTC") == 20, stop=from_entry(-0.002))


@strategy(futures=nq(), size=contracts(1), capital=1_000_000,
          costs=Costs(slippage=by_time([("08:30", "10:00", 0.5)], 0.25, tz=CHI)))
def dear_mornings(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(minute_of_day(t, CHI) % 180 == 30, 1.0, -1.0), when_in_position="reverse")


@strategy(futures=nq(), size=contracts(1), capital=1_000_000, bar="1h",
          account_rules=AccountRules(calendar=CME, daily_loss=DailyLoss(2_000.0), flat_by=before_close("2h")))
def evaluation(t: Time, open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(weekday(t, CHI) < 3, 1.0, -1.0), exit=session_close(t, bar="1h", calendar=CME))


@signal(futures=nq())
def news(t: Time, close: P, ev: Events(v=Ratio, bar="1h")) -> {"v": Ratio, "h": Ratio}:
    return {"v": ev.v, "h": hour(t, CHI)}


@signal(futures=nq())
def news_alone(t: Time, close: P, ev: Events(v=Ratio, bar="1h")) -> Ratio:
    return ev.v


@signal(futures=nq())
def news_and_unused(t: Time, close: P, ev: Events(v=Ratio, bar="1h")) -> Ratio:
    adjusted(close)
    return ev.v


def trades_news(**options):
    @strategy(futures=nq(), size=contracts(1), capital=1_000_000, **options)
    def on_news(t: Time, open: P, high: P, low: P, close: P, ev: Events(v=Ratio, bar="1h")) -> Orders:
        adjusted(close)
        return Orders(entry=where(ev.v % 2 == 1, 1.0, -1.0))
    return on_news


def values(x):
    """A live row's outputs, or a step's."""
    x = x if isinstance(x, (dict, float)) else x.values
    return [float(v) for v in x.values()] if isinstance(x, dict) else [float(x)]


def run_saved(program, ch, text=None):
    """The saved file's backtest on the contracts' bars alone, as Rust and C run it (``weir_chain_backtest``): a row per
    row of the chain, a column per output."""
    from weir import engine_rust
    prog = engine_rust.RustProgram(program.ir, program.saved_ir(chain_table(ch)) if text is None else text)
    lib = prog._lib
    n, d, z = len(ch.t), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_size_t)
    t, k = np.asarray(ch.t, dtype=np.float64), np.asarray(ch.k, dtype=np.uintp)
    cols = [np.ascontiguousarray(ch.values[c], dtype=np.float64) for c in ("open", "high", "low", "close", "volume")]
    out, rows = np.empty(n * len(program.ir.outputs)), ctypes.c_size_t()
    bars = (d * 5)(*(c.ctypes.data_as(d) for c in cols))
    lib.weir_chain_backtest.argtypes = [ctypes.c_void_p, d, z, ctypes.POINTER(d), ctypes.c_size_t, d, z, d,
                                        ctypes.c_size_t, d, z, ctypes.c_void_p]
    code = lib.weir_chain_backtest(prog._h, t.ctypes.data_as(d), k.ctypes.data_as(z), bars, n, None, None, None, 0,
                                   out.ctypes.data_as(d), ctypes.byref(rows), None)
    assert code == 0, code
    return out[:rows.value * len(program.ir.outputs)].reshape(-1, rows.value).T


class LiveInputs(unittest.TestCase):
    def check(self, program, seeds=(3, 8), events=False):
        for seed in seeds:
            ch = random_chain(seed, names_n=3)
            tb, rows = chain_table(ch), list(rows_of(ch))
            tables = {}
            if events:
                at = np.asarray([rows[i][0] for i in range(5, len(rows), 97)], dtype=np.int64) + HOUR // 3
                tables["ev"] = pd.DataFrame({"known_at": pd.to_datetime(at, unit="us", utc=True),
                                             "v": np.arange(len(at)) + 1.0})
            res = quiet(program.backtest, ch, **tables)
            want = getattr(res, "bars", res)
            want = want.to_frame() if isinstance(want, pd.Series) else want
            for engine in ENGINES:
                for restored in (False, True):
                    lv = program.live(contracts=tb, engine=engine)
                    pushed, got = 0, []
                    for i, (t, bars) in enumerate(rows):
                        if restored and i % 150 == 149:
                            other = ENGINES[(ENGINES.index(engine) + i // 150) % len(ENGINES)]
                            lv = quiet(weir.load_state, program, lv.state_bytes(), engine=other, contracts=tb)
                        while events and pushed < len(at) and at[pushed] < t + HOUR:
                            lv.event("ev", known_at=int(at[pushed]), v=pushed + 1.0)
                            pushed += 1
                        out = quiet(lv.update, t, bars=bars)
                        if out is not None:
                            got.append(values(out))
                    np.testing.assert_array_equal(np.array(got)[:, :want.shape[1]], want.to_numpy(dtype=float),
                                                  f"{program.name} {seed} {engine} {restored}")
                    if not restored:
                        again = quiet(program.backtest, lv.log, **(lv.event_log if events else {}))
                        again = getattr(again, "bars", again)
                        np.testing.assert_array_equal(np.asarray(again, dtype=float).reshape(want.shape),
                                                      want.to_numpy(dtype=float))

    def test_calendar_fields(self):
        self.check(fields)
        self.check(morning_close, seeds=(3,))

    def test_sessions(self):
        self.check(sessions)

    def test_timeframes(self):
        self.check(frames)

    def test_a_strategy_by_the_hour(self):
        self.check(by_the_hour)
        self.check(on_margin, seeds=(3,))

    def test_costs_by_the_time_of_day(self):
        self.check(dear_mornings)

    def test_account_rules_and_sessions(self):
        self.check(evaluation)

    def test_a_row_outside_the_session_calendar(self):
        """The same message from a backtest and live, on both engines: it names the calendar and what to do."""
        short = Calendar.session(CHI, "17:00", "16:00", start="2026-01-01", end="2026-08-28", name="short")

        @signal(futures=nq())
        def closes(t: Time, close: P) -> Bool:
            return session_close(t, bar="1h", calendar=short)
        ch = random_chain(3, names_n=3)
        text = "is outside calendar 'short', which .* Give the calendar a range"
        for engine in ENGINES:
            with self.assertRaisesRegex(ValueError, text):
                quiet(closes.backtest, ch, engine=engine)
        texts = set()
        for engine in ENGINES:
            lv = closes.live(contracts=chain_table(ch), engine=engine)
            with self.assertRaisesRegex(ValueError, text) as e:
                for t, bars in rows_of(ch):
                    quiet(lv.update, t, bars=bars)
            texts.add(str(e.exception))
        self.assertEqual(len(texts), 1, texts)

    @unittest.skipUnless("rust" in ENGINES, "needs the Rust engine")
    def test_a_saved_file_with_calendar_fields(self):
        """Loading one makes each field a node of the program, so it is no input of it any more."""
        for program in (fields, morning_close, sessions, by_the_hour, on_margin, dear_mornings, evaluation):
            ch = random_chain(3, names_n=3)
            res = quiet(program.backtest, ch)
            want = res.bars[list(program.output_names)] if hasattr(res, "bars") else res
            want = want.to_numpy(dtype=float).reshape(len(want), -1)
            np.testing.assert_array_equal(run_saved(program, ch), want, program.name)

    @unittest.skipUnless("rust" in ENGINES, "Rust engine not built")
    def test_a_saved_file_whose_adjusted_price_is_not_used(self):
        """Its rolls are still its actions table: Rust and C refused its backtest, which Python ran."""
        @signal(futures=nq())
        def unused(t: Time, close: P) -> P:
            adjusted(close)
            return close

        @strategy(futures=nq(), size=contracts(1), capital=1_000_000)
        def trades(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            adjusted(close)
            return Orders(entry=where(hour(t, CHI) < 12, 1.0, -1.0), when_in_position="reverse")
        ch = random_chain(3, names_n=3)
        text = unused.saved_ir(chain_table(ch))
        self.assertIn("nodes 2\n", text)  # written by hand: it reads the table itself, which live never fills
        by_hand = text.replace("nodes 2\n", "nodes 3\n")
        by_hand = by_hand.replace("\noutput 1\n", "\nev 0 5 0 2 -1 86400000000 0\noutput 2\n")
        with self.assertRaisesRegex(AssertionError, "-?[1-9]"):
            run_saved(unused, ch, by_hand)
        for program in (unused, trades):
            with self.subTest(program=program.name):
                res = quiet(program.backtest, ch, engine="python")
                want = res.bars[list(program.output_names)] if hasattr(res, "bars") else res
                want = want.to_numpy(dtype=float).reshape(len(want), -1)
                np.testing.assert_array_equal(run_saved(program, ch), want)

    def test_events(self):
        self.check(news_alone, events=True)

    def test_events_and_the_hour(self):
        self.check(news, events=True)

    def test_events_and_an_unused_adjusted(self):
        """``event_log`` leaves the rolls' actions out also when nothing uses ``adjusted()``'s result: a backtest of
        the live log refuses ``actions=``."""
        for program in (news_and_unused, trades_news(), trades_news(splits=True)):
            with self.subTest(program=program.name, splits=getattr(program, "splits", None)):
                self.assertEqual(list(program.live(contracts=chain_table(random_chain(3, names_n=3))).event_log), ["ev"])
                self.check(program, events=True)


if __name__ == "__main__":
    unittest.main()
