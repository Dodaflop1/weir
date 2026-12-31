"""Comparing a translation with TradingView's list of trades (design 0033, §6): on files written here in the format of
TradingView's help pages, from the trades of the reference interpreter. No real export is in the repository."""

import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_interp  # noqa: E402
import pine_tools as tools  # noqa: E402
from weir import pine  # noqa: E402
from weir.__main__ import main  # noqa: E402
from weir.pine.validate import HEADER, read_bars, read_trades  # noqa: E402

ZONE = "America/New_York"
START = pd.Timestamp("2024-02-20 09:30", tz=ZONE)       # the clocks change on 10 March


def prices(n=300, seed=4) -> pd.DataFrame:
    df = tools.bars(n, seed)
    return df.set_index(pd.date_range(START, periods=n, freq="4h"))


def bars_csv(df, unix=True) -> str:
    out = df.rename(columns={"volume": "Volume"}).reset_index(names="time")
    out["time"] = [int(t.timestamp()) if unix else t.isoformat() for t in df.index]
    return out.assign(**{"Plot": 1.0}).to_csv(index=False)


def trades_csv(source, df, qty=1.0, newest_first=False, change=None) -> str:
    """The Strategy Tester's table, from the interpreter's trades."""
    run = pine_interp.run(source, df.reset_index(drop=True))
    trades = [list(t) for t in run.trades] + ([[*run.open, None, None, "open"]] if run.open else [])
    if change:
        change(trades)
    rows = []
    for i, (a, side, p, x, q, why) in enumerate(trades, 1):
        word = "Long" if side > 0 else "Short"
        pnl = f"{side * (q - p) * qty:.2f}" if q is not None else "0.00"
        row = lambda kind, bar, price, signal: [  # noqa: E731
            i, f"{kind} {word}", df.index[bar].tz_convert(ZONE).strftime("%Y-%m-%d %H:%M"), signal, f"{price:,.2f}",
            f"{qty:g}", pnl, "0", "0"]
        pair = [row("Entry", a, p, "Long" if side > 0 else "Short"),
                row("Exit", x, q, {"stop": "X", "target": "X"}.get(why, "Close entry(s)")) if q is not None else
                row("Exit", len(df) - 1, df["close"].iloc[-1], "Open")]
        rows.append(pair[::-1] if newest_first else pair)
    head = ["Trade #", "Type", "Date/Time", "Signal", "Price USD", "Position size (qty)", "Net P&L USD", "Run-up USD",
            "Drawdown USD"]
    return pd.DataFrame([r for pair in (rows[::-1] if newest_first else rows) for r in pair], columns=head).to_csv(index=False)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)

    def path(self, name, text=None):
        p = os.path.join(self.tmp.name, name)
        if text is not None:
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        return p

    def compare(self, source, df=None, bars=None, trades=None, tz=ZONE, **kw):
        df = prices() if df is None else df
        t = pine.translate(source, tick=0.25)
        return pine.validate(t, bars=self.path("bars.csv", bars or bars_csv(df)),
                             trades=self.path("trades.csv", trades or trades_csv(source, df, **kw)), tz=tz)


class Verdicts(Files):
    def test_every_script_matches(self):
        total = 0
        for name, source in tools.corpus().items():
            if name in tools.NO_ORACLE or "percent_of_equity" in source or "strategy.cash" in source \
                    or "commission" in source:
                continue
            for order in (False, True):
                with self.subTest(name, newest_first=order):
                    v = self.compare(source, newest_first=order)
                    self.assertEqual((v.verdict, v.matched), ("matched", v.total), v.report())
            total += v.total
        self.assertGreater(total, 100)

    def test_the_record(self):
        source = tools.corpus()["two_sided_brackets.pine"]
        v = self.compare(source)
        self.assertRegex(v.header(), rf"^{re.escape(HEADER)}{v.total} of {v.total} trades, 2024-\d\d-\d\d to 2024-\d\d-\d\d "
                                     r"\(bars sha256 [0-9a-f]{64}, trades sha256 [0-9a-f]{64}\)\.$")
        record = json.loads(v.record())
        self.assertEqual(len(record["trades"]), v.total)
        kinds = {(r["tradingview"].get("exit_kind"), r["weir"]["exit_kind"]) for r in record["trades"]}
        self.assertLessEqual(kinds, {("stop", "stop"), ("target", "target"), (None, "open"), ("close", "open"),
                                     ("unknown", "open"), ("market", "stop"), ("market", "target")})
        self.assertIn(("stop", "stop"), kinds)
        self.assertIn(("target", "target"), kinds)

    def test_sizes_apart(self):
        source = tools.corpus()["reversal.pine"]
        v = self.compare(source, qty=2.0)
        self.assertEqual((v.verdict, v.matched, v.ok), ("sizes differ", v.total, True))
        self.assertRegex(" ".join(v.notes), r"differ, by at most 0\.5 .* is 2 on TradingView and 1 here|P&L of trade")
        self.assertIn("sizes differ", v.header())

    def test_each_difference_is_found(self):
        source = tools.corpus()["two_sided_brackets.pine"]
        def nudge(k, by):
            return lambda trades: trades[2].__setitem__(k, trades[2][k] + by)
        for what, change in {"entry price": nudge(2, 0.25), "exit price": nudge(4, -0.25), "exit bar": nudge(3, 1),
                             "entry bar": nudge(0, -1), "side": lambda t: t[2].__setitem__(1, -t[2][1])}.items():
            with self.subTest(what):
                v = self.compare(source, change=change)
                self.assertEqual(v.verdict, "mismatch")
                self.assertIn(f"trade 3 ({what}", v.message)
                self.assertTrue(any(n.startswith("TradingView: ") for n in v.notes))
                self.assertTrue(any(n.startswith("Weir: ") for n in v.notes))
        self.assertTrue(self.compare(source, change=nudge(4, 0.1)).ok)                     # within half a tick
        v = self.compare(source, change=lambda t: t.pop(1))
        self.assertIn("trade 2", v.message)
        self.assertEqual(self.compare(source, change=lambda t: t.pop()).verdict, "mismatch")

    def test_a_trade_without_a_bar(self):
        """It used to land on the last bar before it, and could match there (second review, finding 5)."""
        source = '//@version=6\nstrategy("T")\nif close > 0\n    strategy.entry("L", strategy.long)\nif close < 0\n    strategy.close("L")'
        df = prices(60)
        text = trades_csv(source, df)
        self.assertEqual(self.compare(source, df, trades=text).verdict, "matched")
        first = text.split("\n")[1:3]
        entry = next(x for x in first if "Entry" in x)
        stamp = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d", entry).group()
        step = df.index[1] - df.index[0]
        for when, ok in ((df.index[-1] + step, False), (df.index[-1] + 400 * step, False), (df.index[-1] + step / 2, True)):
            with self.subTest(when=when):
                moved = text.replace(entry, entry.replace(stamp, when.strftime("%Y-%m-%d %H:%M")))
                if ok:
                    self.assertEqual(self.compare(source, df, trades=moved).verdict, "mismatch")
                else:
                    with self.assertRaisesRegex(pine.ExportError, "no bar of the bars file"):
                        self.compare(source, df, trades=moved)
        with self.assertRaisesRegex(pine.ExportError, "no bar of the bars file"):       # a hole where the trade is
            self.compare(source, df, trades=text, bars=bars_csv(df.drop(df.index[1])))
        self.assertEqual(self.compare(source, df, trades=text, bars=bars_csv(df.iloc[5:])).verdict, "mismatch")

    def test_likely_reasons(self):
        source = tools.corpus()["reversal.pine"]
        df = prices()
        text = trades_csv(source, df)
        v = self.compare(source, df, trades=text, bars=bars_csv(df.iloc[60:]))
        self.assertIn("before the first exported bar", " ".join(v.notes))
        shifted = df.set_index(df.index + pd.Timedelta("4h"))
        v = self.compare(source, df, trades=text, bars=bars_csv(shifted))
        self.assertIn("one bar off", " ".join(v.notes))
        long = next(i for i, t in enumerate(pine_interp.run(source, df.reset_index(drop=True)).trades) if t[3] - t[0] > 2)
        text = trades_csv(source, df, change=lambda trades: trades[long].__setitem__(3, trades[long][3] - 1))
        lines = text.split("\n")
        lines[2 * long + 2] = lines[2 * long + 2].replace("Close entry(s)", "Margin call")
        v = self.compare(source, df, trades="\n".join(lines))
        self.assertEqual(v.verdict, "mismatch")
        self.assertIn("lack of margin", " ".join(v.notes))

    def test_a_bar_that_reaches_both_levels(self):
        source = tools.corpus()["two_sided_brackets.pine"]
        df = prices()
        found = False
        t = pine.translate(source).make().backtest(df)
        for i, x in enumerate(t.trades.itertuples()):
            row, levels = df.iloc[x.exit_bar], t.bars.iloc[x.exit_bar - 1]
            if x.reason in ("stop", "target") and x.exit_bar > x.entry_bar:
                wide = df.copy()
                wide.iloc[x.exit_bar, 1:3] = [max(row["high"], levels["stop"], levels["target"]),
                                              min(row["low"], levels["stop"], levels["target"])]
                other = float(levels["target" if x.reason == "stop" else "stop"])
                again = pine.translate(source).make().backtest(wide).trades
                if len(again) <= i or again.exit_price.iloc[i] == other:
                    continue
                v = self.compare(source, wide, change=lambda trades: trades[i].__setitem__(4, other))
                self.assertEqual(v.verdict, "mismatch")
                self.assertIn("reaches both the stop and the limit", " ".join(v.notes))
                found = True
                break
        self.assertTrue(found)

    def test_the_signal_column(self):
        source = tools.corpus()["reversal.pine"]
        df = prices()
        text = trades_csv(source, df)
        self.assertEqual(self.compare(source, df, trades=text).verdict, "matched")
        first = text.split("\n")[1]
        name = "Short" if ",Long," in first else "Long"
        wrong = text.replace(first, first.replace(f",{'Long' if name == 'Short' else 'Short'},", f",{name},"), 1)
        v = self.compare(source, df, trades=wrong)
        self.assertEqual(v.verdict, "mismatch")
        self.assertIn("Signal", v.message)

    def test_nothing_to_compare_is_not_a_match(self):
        source = '//@version=6\nstrategy("T")\nif close > 1e9\n    strategy.entry("L", strategy.long)'
        self.assertEqual(self.compare(source).verdict, "mismatch")

    def test_what_cannot_be_validated(self):
        df = prices()
        files = {"bars": self.path("b.csv", bars_csv(df)), "trades": self.path("t.csv", "Trade #\n")}
        with self.assertRaisesRegex(ValueError, "refused"):
            pine.validate(pine.translate(""), **files, tick=1)
        with self.assertRaisesRegex(ValueError, "partial"):
            pine.validate(pine.translate(tools.corpus()["excursions.pine"], partial=True), **files, tick=1)
        with self.assertRaisesRegex(ValueError, "tick"):
            pine.validate(pine.translate(tools.corpus()["reversal.pine"]), **files)


class Formats(Files):
    def test_times(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        self.assertEqual(self.compare(source, df, bars=bars_csv(df, unix=False)).verdict, "matched")
        with self.assertRaisesRegex(pine.ExportError, "--trades-tz"):
            self.compare(source, df, tz=None)
        zoned = re.sub(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d)", lambda m: pd.Timestamp(m.group(0), tz=ZONE).isoformat(),
                       trades_csv(source, df))
        self.assertEqual(self.compare(source, df, trades=zoned, tz=None).verdict, "matched")
        self.assertEqual(self.compare(source, df, trades=trades_csv(source, df), tz="Asia/Tokyo").verdict, "mismatch")

    def test_daily_bars(self):
        """A daily list names days; the chart's bars start at the session's open."""
        source = tools.corpus()["reversal.pine"]
        df = prices().set_index(pd.date_range("2023-01-02 09:30", periods=300, freq="B", tz=ZONE))
        text = re.sub(r"(\d{4}-\d\d-\d\d) \d\d:\d\d", r"\1", trades_csv(source, df))
        self.assertEqual(self.compare(source, df, trades=text).verdict, "matched")

    def test_tables(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        t = pine.translate(source, tick=0.25)
        table = pd.read_csv(io.StringIO(trades_csv(source, df)), dtype=str)
        self.assertEqual(pine.validate(t, bars=df, trades=table, tz=ZONE).verdict, "matched")

    def test_other_titles_and_numbers(self):
        source, df = tools.corpus()["reversal.pine"], prices() * [100, 100, 100, 100, 1]
        text = trades_csv(source, df)
        self.assertIn('"1', text)             # thousands separators
        for a, b in (("Price USD", "Price"), ("Position size (qty)", "Contracts"), ("Net P&L USD", "Profit USDT"),
                     ("Entry Long", "Entry long"), ("-", "\u2212")):
            changed = text.replace(a, b) if a != "-" else re.sub(r",-(\d)", ",\u2212\\1", text)
            self.assertEqual(self.compare(source, df, trades=changed).verdict, "matched", b)

    def test_format_errors_name_the_column(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        good, bars = trades_csv(source, df), bars_csv(df)
        for text, words in ((good.replace("Trade #", "Nr"), "`trade #`"), (good.replace("Date/Time", "When"), "`date/time`"),
                            (good.replace("Price USD", "Cost"), "`price`"), (good.replace("Entry Long", "Buy", 1), "`Type`"),
                            (re.sub(r"\d{4}-(\d\d)-(\d\d) ", r"\1/\2/24 ", good, count=1), "`Date/Time`"),
                            (good.replace("Exit Long", "Entry Long", 1), "two entry rows"), ("", "empty"),
                            (good + "1,2\n", "values for"), (re.sub(r"(Long,)[\d.\",]+?,1,", r"\1abc,1,", good, count=1),
                                                            "not a number")):
            with self.subTest(words), self.assertRaises(pine.ExportError) as caught:
                self.compare(source, df, trades=text or "\n")
            self.assertIn(words, str(caught.exception))
        for text, words in ((bars.replace("open", "o", 1), "`open`"), (bars.replace("time", "t", 1), "`time`"),
                            ("\n".join([bars.split("\n")[0], *bars.split("\n")[:0:-1]]), "in order"),
                            (bars.split("\n")[0], "no bars")):
            with self.subTest(words), self.assertRaises(pine.ExportError) as caught:
                self.compare(source, df, bars=text)
            self.assertIn(words, str(caught.exception))
        for text in ('time,"' + "x" * 200_000, "time,op\x1b[2Jen\n1,2\n"):       # too long a value; a title to print
            with self.assertRaises(pine.ExportError) as caught:
                self.compare(source, df, bars=text)
            self.assertTrue(str(caught.exception).isprintable())
            self.assertLess(len(str(caught.exception)), 700)
        volume = '//@version=6\nstrategy("T")\nif volume > volume[1]\n    strategy.entry("L", strategy.long)'
        with self.assertRaisesRegex(pine.ExportError, "Volume"):
            self.compare(volume, df, bars=bars_csv(df.drop(columns="volume")))

    def test_line_endings(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        trades, bars = trades_csv(source, df).replace("\r\n", "\n"), bars_csv(df).replace("\r\n", "\n")
        want = self.compare(source, df, trades=trades, bars=bars)
        self.assertEqual(want.verdict, "matched")
        for end in ("\r\n", "\r"):
            v = self.compare(source, df, trades=trades.replace("\n", end), bars=bars.replace("\n", end))
            self.assertEqual((v.verdict, v.trades), ("matched", want.trades))
        table = pd.DataFrame({"time": ["2024-01-02"], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0]})
        text = "time,open,high,low,close\n2024-01-02,1.0,1.0,1.0,1.0\n"
        self.assertEqual(read_bars(table, "UTC")[2], hashlib.sha256(text.encode()).hexdigest())

    def test_readers(self):
        df = prices(50)
        got, daily, _ = read_bars(self.path("b.csv", bars_csv(df)))
        self.assertFalse(daily)
        pd.testing.assert_frame_equal(got, df.set_index(df.index.tz_convert("UTC")), check_freq=False, check_names=False,
                                      check_index_type=False)
        trades, _ = read_trades(self.path("t.csv", trades_csv(tools.corpus()["reversal.pine"], df)), got.index, ZONE)
        self.assertEqual([t.number for t in trades], [str(i) for i in range(1, len(trades) + 1)])


class CommandLine(Files):
    def weir(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            code = main(["import-pine", *args])
        return code, err.getvalue()

    def test_it(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        script, bars = self.path("s.pine", source), self.path("b.csv", bars_csv(df))
        trades = self.path("t.csv", trades_csv(source, df))
        files = ("--bars", bars, "--trades", trades, "--trades-tz", ZONE)
        code, err = self.weir(script, *files, "--tick", "0.25")
        self.assertEqual(code, 0, err)
        self.assertIn("matched TradingView", err)
        with open(self.path("s.py"), encoding="utf-8") as f:
            text = f.read()
        self.assertRegex(text, rf"(?m)^{re.escape(HEADER)}\d+ of \d+ trades")
        with open(self.path("s.validation.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["verdict"], "matched")
        self.assertEqual(self.weir(script, *files, "--tick", "0.25")[0], 0)       # the header isn't a hand edit

        self.path("t.csv", trades_csv(source, df, change=lambda t: t[1].__setitem__(4, t[1][4] + 1)))
        code, err = self.weir(script, *files, "--tick", "0.25")
        self.assertEqual(code, 2)
        self.assertIn("MISMATCH", err)
        with open(self.path("s.py"), encoding="utf-8") as f:
            self.assertIn(HEADER + "MISMATCH", f.read())

    def test_arguments(self):
        source, df = tools.corpus()["reversal.pine"], prices()
        script, bars = self.path("s.pine", source), self.path("b.csv", bars_csv(df))
        trades = self.path("t.csv", trades_csv(source, df))
        for args, code, words in ((("--bars", bars), 4, "together"), (("--bars", bars, "--trades", trades), 1, "P0501"),
                                  (("--bars", bars, "--trades", trades, "--tick", "1"), 4, "--trades-tz"),
                                  (("--bars", "no.csv", "--trades", trades, "--tick", "1"), 4, "can't read no.csv"),
                                  (("--bars", bars, "--trades", trades, "--partial"), 4, "--partial")):
            got, err = self.weir(script, *args)
            self.assertEqual((got, words in err), (code, True), err)
        self.assertFalse(os.path.exists(self.path("s.py")))


if __name__ == "__main__":
    unittest.main()
