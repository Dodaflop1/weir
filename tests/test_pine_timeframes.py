"""``request.security`` and the session, imported (design 0033, §4.7): the three forms against bars resampled here with
pandas, on a 24/7 market and on an exchange's session, with what the script then does with them on the chart."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_interp  # noqa: E402
import pine_random  # noqa: E402
import pine_tools as tools  # noqa: E402
from test_pine_differential import gaps_allowed  # noqa: E402
from weir import pine  # noqa: E402

NY = "America/New_York"
CRYPTO = {"bar": "1h", "calendar": "24/7"}
STOCK = {"bar": "30min", "tz": NY, "session": "09:30-16:00"}
OFF, ON, GAPS = "", ", lookahead = barmerge.lookahead_on", ", gaps = barmerge.gaps_on"
BUY = '    strategy.entry("L", strategy.long)\n'


def crypto(n=24 * 45, seed=1) -> pd.DataFrame:
    return tools.bars(n, seed).set_index(pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))


def stock(days=45, seed=2) -> pd.DataFrame:
    """Half-hour bars of the session, across a change of the clocks."""
    at = [d + pd.Timedelta(hours=9, minutes=30 + 30 * k) for d in pd.bdate_range("2024-02-19", periods=days) for k in
          range(13)]
    return tools.bars(len(at), seed).set_index(pd.DatetimeIndex(at).tz_localize(NY))


def buckets(index, spec) -> np.ndarray:
    """Which higher bar each chart bar is in, numbered from 0."""
    local = index.tz_localize(None) if str(index.tz) == "UTC" else index.tz_convert(NY).tz_localize(None)
    key = {"D": lambda: local.normalize(), "W": lambda: local.to_period("W-SUN"), "M": lambda: local.to_period("M"),
           "240": lambda: local.floor("4h")}[spec]()
    return pd.factorize(key)[0]


def requested(df, spec, expression, form, prelude="") -> np.ndarray:
    """What ``request.security`` gives on each chart bar, from its description: ``expression`` is computed on the higher
    bars. By default a chart bar shows the last higher bar that is complete when it closes; with lookahead on, the
    higher bar it is in, final value included (so `x[1]` there is the one before); with gaps, a value only where a
    higher bar completes."""
    b = buckets(df.index, spec)
    high = df.groupby(b).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                             volume=("volume", "sum"))
    x = pine_interp.run(f"//@version=6\nstrategy('T')\n{prelude}\nx = {expression}\n", high).values["x"]
    last = np.r_[b[1:] != b[:-1], False]               # the data's last bucket never closes here
    if form == ON:
        return x[b]
    done = np.where(last, b, b - 1)
    out = np.where(done >= 0, x[np.maximum(done, 0)], np.nan)
    return np.where(last, out, np.nan) if form == GAPS else out


def interpreted(source, df, given) -> pine_interp.Run:
    """The script with the requests' values as series of the chart."""
    before = dict(pine_interp.SERIES)
    try:
        pine_interp.SERIES.update({k: (k,) for k in given})
        script = pine_interp.P.parse(source)
        run = pine_interp.Interpreter(script, df.reset_index(drop=True), None, None, None)
        run.columns = {**run.columns, **{k: [float(v) for v in x] for k, x in given.items()}}
        return run.run()
    finally:
        pine_interp.SERIES.clear()
        pine_interp.SERIES.update(before)


FORMS = [("close", OFF), ("ta.sma(close, 3)", OFF), ("ta.atr(4)", OFF), ("hl2", GAPS), ("high[1]", ON), ("close[2]", ON),
         ("ta.ema(ohlc4, 4)[1]", ON), ("ta.highest(3) - (high - low)", OFF), ("mean + 1", OFF), ("mean[1]", OFF),
         ("ta.crossover(close, mean) ? high : low", OFF), ("twice(close) - close", OFF), ("ta.lowest(n)", GAPS),
         ("math.sum(volume, 2) > volume * 2 ? open : close", OFF)]
PRELUDE = "n = 2\ntwice(x) => x * 2\nmean = ta.sma(close, n)"


class Requests(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")
        self.addCleanup(warnings.resetwarnings)

    def markets(self):
        yield "24/7", crypto(), CRYPTO, ("D", "W", "240", "M")
        yield "session", stock(), STOCK, ("D", "W")

    def test_each_form(self):
        for market, df, options, specs in self.markets():
            for spec in specs:
                if spec == "M":
                    df = crypto(24 * 200)
                for expression, form in FORMS:
                    with self.subTest(market, spec=spec, expression=expression + form):
                        t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\n{PRELUDE}\nx = request.security(syminfo.tickerid, '
                                           f'"{spec}", {expression}{form})\nif close > x\n{BUY}', **options)
                        self.assertTrue(t.ok, t.report())
                        self.assertEqual({d.code for d in t.warnings}, set() if form == ON else {"P0921"})
                        want = requested(df, spec, expression, form, PRELUDE)
                        for engine in tools.ENGINES:
                            got = tools.weir_values(t, df, engine)["x"]
                            np.testing.assert_array_equal(got[:-1], want[:-1])
                        self.assertGreater(np.isfinite(want).sum(), 1)

    def test_what_the_chart_does_with_them(self):
        """Random scripts that use daily and weekly values: on the chart, history counts the chart's bars."""
        patch = gaps_allowed()
        patch.start()
        self.addCleanup(patch.stop)
        trades = translated = 0
        count = int(os.environ.get("WEIR_PROPTEST_N", 300)) // 4
        frames = [(crypto(500), CRYPTO), (stock(35), STOCK)]
        requests = {"dayClose": ("D", "close", OFF), "dayMean": ("D", "ta.sma(close, 2)", OFF), "before": ("D", "high[1]", ON),
                    "weekLow": ("W", "low", OFF)}
        lines = tuple(f'{k} = request.security(syminfo.tickerid, "{s}", {e}{f})' for k, (s, e, f) in requests.items())
        given = [{k: requested(df, s, e, f) for k, (s, e, f) in requests.items()} for df, _ in frames]
        for seed in range(count):
            source = pine_random.Script(seed, head=lines, given=tuple(requests)).text()
            df, options = frames[seed % 2]
            t = pine.translate(source, **options)
            if not t.ok:
                self.assertLessEqual({d.code for d in t.errors}, {"P0102", "P0103", "P0108", "P0109", "P0301"}, t.report())
                continue
            translated += 1
            want = interpreted("\n".join(x for x in source.split("\n") if x not in lines), df, given[seed % 2])
            got = tools.weir_trades(t.make(), df, tools.ENGINES[seed // 2 % len(tools.ENGINES)])
            self.assertEqual(got, (want.trades, want.open), f"seed {seed}\n{source}\n{t.source}")
            values = tools.weir_values(t, df, tools.ENGINES[-1])
            for k in set(values) & set(want.values):
                x, y = values[k][:-1], np.asarray(want.values[k], dtype=float)[:-1]
                same = (x == y) | (np.isnan(x) & np.isnan(y))
                if set(np.unique(y[~np.isnan(y)])) <= {0.0, 1.0}:
                    same |= (np.isnan(x) & (y == 0)) | (np.isnan(y) & (x == 0))
                self.assertTrue(same.all(), f"seed {seed}: `{k}` at {np.flatnonzero(~same)[:1]}\n{source}\n{t.source}")
            trades += len(want.trades)
        self.assertGreater(translated, 0.6 * count)
        self.assertGreater(trades, 5 * count)

    def test_planted_bugs(self):
        source = ('//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\nd = request.security(syminfo.tickerid, "D", close)\n'
                  'p = request.security(syminfo.tickerid, "D", high[1], lookahead = barmerge.lookahead_on)\n'
                  'm = ta.sma(d, 5)\nvar float held = 0\nheld := d > d[1] ? held + 1 : held * 0.9\ncross = ta.crossover(d, m)\n'
                  f'if cross or p != p[1]\n{BUY}if close < m or held > 2\n    strategy.close("L")')
        t = pine.translate(source, **CRYPTO)
        df = crypto(24 * 20)
        given = {"d": requested(df, "D", "close", OFF), "p": requested(df, "D", "high[1]", ON)}
        want = interpreted("\n".join(x for x in source.split("\n") if "request" not in x), df, given)
        good = tools.weir_trades(t.make(), df, tools.ENGINES[-1])
        self.assertEqual(good, (want.trades, want.open))
        for name, (a, b) in {"history stepped by day": (', on="bar"', ""), "the completed bar a bar early":
                             ('lag(day.max(high), 1, on="bar")', "day.max(high)"),
                             "the open day's high": ('lag(day.max(high), 1, on="bar")', "day.so_far.max(high)")}.items():
            with self.subTest(name):
                self.assertIn(a, t.source)
                module = {}
                exec(t.source.replace(a, b), module)
                self.assertNotEqual(tools.weir_trades(module["make"](), df, tools.ENGINES[-1]), good)

    def test_the_charts_own_timeframe(self):
        for spec in ('"60"', "timeframe.period", '""'):
            t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\nx = request.security(syminfo.tickerid, {spec}, ta.sma(close, 3))\n'
                               f"if close > x\n{BUY}", bar="1h")
            self.assertIn("x = ta.sma(close, 3)", t.source)
            self.assertEqual(t.warnings, [])

    def test_live_equals_the_backtest(self):
        t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\nd = request.security(syminfo.tickerid, "D", ta.ema(close, 3))\n'
                           f'if ta.crossover(close, d)\n{BUY}if ta.crossunder(close, d)\n    strategy.close("L")', **CRYPTO)
        df = crypto(24 * 15)
        s = t.make()
        for engine in tools.ENGINES:
            whole = s.backtest(df, t=df.index, engine=engine).bars
            live = s.live(engine=engine)
            rows = [live.update(t=at, open=r.open, high=r.high, low=r.low, close=r.close).values
                    for at, r in zip(df.index, df.itertuples())]
            np.testing.assert_array_equal(pd.DataFrame(rows)[list(whole.columns)].to_numpy(dtype=float),
                                          whole.to_numpy(dtype=float))


class Refused(unittest.TestCase):
    def check(self, code, call, before="", **options):
        t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\n{before}\nx = {call}\nif close > x\n{BUY}', **{**CRYPTO, **options})
        self.assertEqual({d.code for d in t.errors}, {code}, t.report())
        return t

    def test_requests(self):
        r = "request.security(syminfo.tickerid, "
        for code, call in (("P0201", r + '"D", close, lookahead = barmerge.lookahead_on)'),
                           ("P0201", r + '"D", close[0], lookahead = barmerge.lookahead_on)'),
                           ("P0201", r + '"D", ta.sma(close[1], 3), lookahead = barmerge.lookahead_on)'),
                           ("P0401", 'request.security("NASDAQ:QQQ", "D", close)'),
                           ("P0401", 'request.security(ticker.new("A", "B"), "D", close)'),
                           ("P0402", 'request.security_lower_tf(syminfo.tickerid, "1", close)'),
                           ("P0403", 'request.dividends(syminfo.tickerid)'),
                           ("P0403", r + '"D", bar_index)'), ("P0403", r + '"D", total)'),
                           ("P0403", r + '"D", close, currency = currency.USD, gaps = barmerge.gaps_on, '
                            'lookahead = barmerge.lookahead_on)'.replace(", lookahead", "[1], lookahead", 0)),
                           ("P0404", r + '"3D", close)'), ("P0404", r + '"7", close)'), ("P0404", r + '"30", close)'),
                           ("P0110", "close > open ? " + r + '"D", close) : open')):
            if "currency" in call:
                call = r + '"D", close[1], barmerge.gaps_on, barmerge.lookahead_on)'
            with self.subTest(call):
                self.check(code, call, "var total = 0.0\ntotal += close")

    def test_missing_facts(self):
        call = 'request.security(syminfo.tickerid, "D", close)'
        for options, name in (({"bar": None}, "--bar"), ({"calendar": None}, "--calendar")):
            self.assertIn(name, self.check("P0501", call, **options).report())
        for name, options, want in (("session.isfirstbar_regular", {}, "--session"),
                                    ("session.islastbar_regular", {"bar": None}, "--bar")):
            t = pine.translate(f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\nif {name}\n{BUY}', **{**CRYPTO, **options})
            self.assertEqual([d.code for d in t.errors], ["P0501"])
            self.assertIn(want, t.report())

    def test_facts_are_checked(self):
        for bad in ({"tz": "Mars"}, {"bar": "x"}, {"bar": 5}, {"calendar": 'X"\nimport os'}, {"session": "9-16", "tz": NY},
                    {"session": "09:30-16:00"}, {"session": "09:30-16:00", "tz": NY, "calendar": "XNYS"},
                    {"session": "09:30-25:00", "tz": NY}, {"tick": 0}, {"point_value": float("nan")}):
            with self.subTest(bad), self.assertRaises(ValueError):
                pine.translate("", **bad)


class Session(unittest.TestCase):
    def test_first_and_last_bar(self):
        df = stock(12)
        source = (f'//@version=6\nstrategy("T", margin_long = 0, margin_short = 0)\nif session.isfirstbar_regular\n{BUY}'
                  'if session.islastbar_regular\n    strategy.close_all(immediately = true)')
        t = pine.translate(source, **STOCK)
        self.assertTrue(t.ok, t.report())
        local = df.index.tz_convert(NY)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for engine in tools.ENGINES:
                trades = t.make().backtest(df, t=df.index, engine=engine).trades
                self.assertEqual(len(trades), 12)
                self.assertEqual({local[i].strftime("%H:%M") for i in trades.entry_bar}, {"10:00"})
                self.assertEqual({local[i].strftime("%H:%M") for i in trades.exit_bar}, {"15:30"})
                np.testing.assert_array_equal(trades.exit_price, df["close"].iloc[trades.exit_bar])


if __name__ == "__main__":
    unittest.main()
