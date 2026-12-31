"""Every report of a live warmup that continues another, on the same live object or on one restored from its state,
against a single backtest's.

A report may read again what the warmup was fed: the input columns, and after them the ones made from the times (the hour,
the weekday, a session). ``excursions()`` left those out and raised ``IndexError`` on a strategy that reads one. Each case
here has another kind of extra column, on one instrument, on a panel, and in a portfolio.

The history is cut after its first bar and in its middle, where a split falls. The bars, equity, fills, trades, costs
and excursions must be the backtest's from the cut on, for every trade entered there; the days of an account and the
months after the cut's must be its too; and counts and sums over the two parts must add up to it."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.account_rules as rules  # noqa: E402
from test_excursions import quiet  # noqa: E402
from test_warmup_parts import KEEP  # noqa: E402
from weir import (Bool, Capacity, Costs, Events, Margin, Orders, Price, Time, Volume, Weights, adjusted,  # noqa: E402
                  as_traded, by_time, cs_rank, ema, hour, limit, rolling_mean, session_close, session_open, timeframe, units,
                  weekday, where)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
NY, N, CUTS = "America/New_York", 130, (1, 61)
T = Price(tick=0.25)
TIMES = pd.date_range("2024-01-28 16:00", periods=N, freq="1h", tz="UTC")   # February from row 80


def bars(seed):
    r = np.random.default_rng(seed)
    c = 100 + np.cumsum(r.integers(-4, 5, N)) * 0.25
    o = c + r.integers(-2, 3, N) * 0.25
    split = np.ones(N)
    split[[30, 61, 100]] = 2.0, 0.5, 2.0
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5, "close": c,
                         "volume": r.integers(50, 500, N) * 1.0, "go": (r.random(N) < 0.3) * 1.0,
                         "out": (r.random(N) < 0.2) * 1.0, "spread": r.integers(1, 4, N) * 0.25, "_split": split}, index=TIMES)


ONE = bars(1)
TWO = pd.concat({"A": bars(1), "B": bars(2)}).swaplevel().sort_index().rename_axis(["timestamp", "instrument"])
TWO["_delist"] = 0.0
KNOWN = pd.DataFrame({"known_at": TIMES[[3, 40, 70, 100]] + pd.Timedelta("10min"), "d": [1.0, 2.0, 0.5, 1.5]})
ACTIONS = pd.DataFrame({"effective": TIMES[[30, 61, 100]], "kind": "split", "value": [2.0, 0.5, 2.0]})


def go(x):
    return where(x, 1.0, 0.0)


def no_calendar(open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
    return Orders(entry=go(go_), exit=out, stop=rolling_mean(low, 4) - 1.0)


def calendar(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
    leave = out | session_open(t, "09:30", NY) | session_close(t, "16:00", NY, bar="1h")
    return Orders(entry=go(go_ & (hour(t) > 3) & (weekday(t) < 6)), exit=leave,
                  stop=rolling_mean(low, 4) * where(hour(t, NY) > 12, 0.99, 0.98))


def resting(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
    return Orders(entry=go(go_), entry_type=limit(close * where(hour(t) > 12, 0.995, 0.998)), exit=out, expire=3,
                  stop=rolling_mean(low, 4) - 2.0)


def on_a_timeframe(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
    h = timeframe("4h", bar="1h")
    return Orders(entry=go(go_), exit=out,
                  stop=rolling_mean(h.last(low), 3, on=h) * where(weekday(t) < 3, 0.99, 0.98))


def with_events(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool,
                risk: Events(d=Price, bar="1h")) -> Orders:
    return Orders(entry=go(go_), exit=out, stop=rolling_mean(low, 3) * where(hour(t) > 12, 0.99, 0.995) - risk.d)


def cost_series(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool,
                spread: Price) -> Orders:
    return Orders(entry=go(go_), exit=out, stop=rolling_mean(low, 4) - 1.0,
                  costs=Costs(slippage=where(hour(t) > 12, rolling_mean(spread, 3), spread)))


def ticked(t: Time, open: T, high: T, low: T, close: T, go_: Bool, out: Bool) -> Orders:
    return Orders(entry=go(go_), exit=out, stop=where(hour(t) > 12, weir.lag(low, 2), weir.lag(low, 3)))


def margined(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool, volume: Volume) -> Orders:
    return Orders(entry=go(go_ & (hour(t) > 2)), exit=out, stop=rolling_mean(low, 4) - 1.0,
                  initial_margin=where(hour(t) > 12, 0.3, 0.2) + ema(go(go_), 5) * 0.1,
                  maintenance_margin=where(weekday(t) > 2, 0.1, 0.05))


def adjusted_stop(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
    return Orders(entry=go(go_), exit=out, stop=as_traded(ema(adjusted(close), 5)) * where(hour(t) > 12, 0.99, 0.98))


ACCOUNT = rules.AccountRules(calendar="24/7", tz="UTC", daily_loss=rules.DailyLoss(900),
                             max_drawdown=rules.MaxDrawdown(4_000), flat_by="21:00")
MARGIN = {"margin": Margin(0.2, 0.1, 0.5), "borrow_pct": 5.0}
STRATEGIES = {
    "no calendar": (no_calendar, {}),
    "calendar": (calendar, {}),
    "resting entry": (resting, {}),
    "timeframe": (on_a_timeframe, {}),
    "events": (with_events, {}),
    "cost series": (cost_series, {}),
    "costs by time": (calendar, {"costs": Costs(slippage=by_time([("09:00", "12:00", 0.5)], 0.25, tz="UTC"))}),
    "ticks": (ticked, {}),
    "financing": (no_calendar, MARGIN),
    "capacity and margin": (margined, {**MARGIN, "capacity": Capacity(0.1, impact=0.01), "size": units(60)}),
    "splits": (calendar, {"splits": True}),
    "adjusted": (adjusted_stop, {}),
    "account rules": (calendar, {"bar": "1h", "account_rules": ACCOUNT}),
}


def weights(t: Time, open: Price, close: Price, go_: Bool) -> Weights:
    return Weights(where(hour(t) > 12, 0.3, 0.2) * where(close > rolling_mean(close, 5), 1.0, 0.5),
                   rebalance=go_ & (weekday(t) < 6))


def ranked(t: Time, open: Price, close: Price, go_: Bool, risk: Events(d=Price, bar="1h")) -> Weights:
    h = timeframe("4h", bar="1h")
    up = h.last(close) > rolling_mean(close, 5) + risk.d
    return Weights(where(up, 0.3, 0.2) * cs_rank(ema(close, 4)) * where(hour(t) > 12, 1.0, 0.9), rebalance=go_)


PORTFOLIOS = {"calendar": (weights, {}), "splits": (weights, {"splits": True}),
              "costs and financing": (weights, {"borrow_pct": 5.0, "max_gross": 2.0, "costs": Costs(commission_pct=0.05)}),
              "events and timeframe": (ranked, {}), "events and splits": (ranked, {"splits": True})}


def tables(f, panel) -> dict:
    """The event tables ``f`` takes."""
    if f is adjusted_stop:
        table = ACTIONS
        if panel:
            table = pd.concat([ACTIONS.assign(instrument=k) for k in "AB"]).sort_values("effective", kind="stable")
        return {"actions": weir.actions.events(table.reset_index(drop=True))}
    if f not in (with_events, ranked):
        return {}
    if not panel:
        return {"risk": KNOWN}
    both = pd.concat([KNOWN.assign(instrument="A"), KNOWN.assign(instrument="B", d=KNOWN["d"] + 0.25)])
    return {"risk": both.sort_values("known_at", kind="stable").reset_index(drop=True)}


def reports(res, df, given) -> dict:
    """Every report of ``res``, by name."""
    out = {"stats": res.stats(), "by_month": res.by_month(), "by_year": res.by_year(), "carried_in": res.carried_in,
           "events": res.events, "restated": res.restated, "repr": repr(res), "trades": res.trades}
    if hasattr(res, "costs"):
        out |= {"costs": res.costs(), "excursions": res.excursions(df, **given),
                "summary": res.excursion_summary(df, **given), "margin": res.margin, "capacity": res.capacity}
    if hasattr(res, "evaluation"):   # one instrument
        out |= {"evaluation": res.evaluation, "exact": res.costs(exact=True)}
    return out


def entered(table, res):
    """When each row's trade was entered, from its bar's number: every instrument has a row at every time."""
    return res.equity.index[table["entry_bar"].to_numpy(dtype=int)]


class Reports(unittest.TestCase):
    def parts(self, check, program, df, given, panel):
        """Calls ``check`` with (the backtest, its reports, the cut, the first part, the second, the second's reports)
        for each engine and cut, with and without a restart there (a panel: in turn)."""
        when = df.index.get_level_values(0)
        full = quiet(program.backtest, df, **given)
        want = quiet(reports, full, df, given)
        later = {k: v.iloc[:0] for k, v in given.items()}   # the tables went to the first part, whole
        kw = {"universe": ["A", "B"]} if panel else {}
        for engine in ENGINES:
            for k in CUTS:
                a, b = df[when < TIMES[k]], df[when >= TIMES[k]]
                live = program.live(engine=engine, **kw)
                one = quiet(live.warmup, a, **given)
                state, names = live.state_bytes(), {"instruments": live.instruments} if panel else {}
                again = weir.load_state(program, state, engine=engine, **kw, **names)
                ways = [("second", live), ("restored", again)]
                if panel:   # slower: one of the two, in turn over the engines and the cuts
                    ways = [ways[(engine == "rust") ^ (k == CUTS[0])]]
                for how, obj in ways:
                    with self.subTest(engine=engine, cut=k, how=how):
                        two = quiet(obj.warmup, b, **later)
                        got = quiet(reports, two, b, later)
                        check(full, want, TIMES[k], one, two, got)

    def same_run(self, full, two, cut):
        """The bars and the equity from the cut on, and the months after the cut's."""
        rows = full.bars[full.bars.index.get_level_values(0) >= cut]
        pd.testing.assert_frame_equal(two.bars, rows, check_exact=True, check_freq=False)
        pd.testing.assert_series_equal(two.equity, full.equity[full.equity.index >= cut], check_exact=True,
                                       check_freq=False)
        a, b = two.by_month(), full.by_month()
        later = a.index[1:]
        self.assertEqual(later.tolist(), [(2024, 2)])
        pd.testing.assert_frame_equal(a.loc[later].drop(columns="trades"), b.loc[later].drop(columns="trades"))

    def check_strategy(self, name, panel):
        f, options = STRATEGIES[name]
        s = weir.strategy(**{"capital": 100_000.0, "size": units(10), **({"sleeves": 2} if panel else {}), **options})(f)
        df = (TWO if panel else ONE).rename(columns={"go": "go_"})
        if not options.get("splits"):
            df = df.drop(columns="_split")
        seen = []

        def check(full, want, cut, one, two, got):
            self.same_run(full, two, cut)
            order = ["entry_time", "instrument"] if panel else ["entry_time"]
            for table in ("trades", "excursions"):
                a = got[table].sort_values(order, kind="stable")
                b = want[table][want[table]["entry_time"] >= cut].sort_values(order, kind="stable")
                self.assertEqual(len(a), len(b))
                known = np.ones(len(a), dtype=bool)
                if name == "resting entry" and table == "excursions":   # an order from before the part, filled on its first
                    known = a["entry_bar"].to_numpy() > 0               # bar: its stop then may be known to nobody (blank)
                for c in KEEP if table == "excursions" else ["side", "qty", "entry_price", "exit_price", "pnl", "reason"]:
                    rows = known if c in ("stop_distance", "mae_r", "mfe_r") else slice(None)
                    np.testing.assert_array_equal(a[c].to_numpy()[rows], b[c].to_numpy()[rows], err_msg=c)
            pd.testing.assert_frame_equal(got["summary"], weir.excursions.summary(got["excursions"]))
            for table in ("costs", "exact") if "exact" in got else ("costs",):
                a, b = got[table], want[table][entered(want[table], full) >= cut]
                self.assertEqual(len(a), len(b))
                for c in ("commission", "slippage", "spread", "impact", "rounding", "total"):
                    np.testing.assert_allclose(np.sort(a[c].astype(float)), np.sort(b[c].astype(float)), rtol=1e-9, atol=1e-9)
            self.assertEqual(got["stats"]["trades"], len(got["trades"]))
            for report, added in (("margin", ("liquidations", "capped", "clamped", "refused", "funding", "borrow")),
                                  ("capacity", ("entries", "entries_capped", "starved", "over_cap", "impact"))):
                self.assertEqual(got[report] is None, want[report] is None)
                for c in added if got[report] is not None else ():
                    self.assertAlmostEqual(getattr(one, report)[c] + got[report][c], want[report][c], 6, (report, c))
            if name == "account rules":
                days = got["evaluation"].days   # but the cut's own day, which began before it
                pd.testing.assert_frame_equal(days.iloc[1:], want["evaluation"].days.loc[days.index[1:]])
                self.assertEqual(str(got["evaluation"]), str(want["evaluation"]))
            seen.append(len(got["excursions"]))
        self.parts(check, s, df, tables(f, panel), panel)
        self.assertGreater(sum(seen), 15)

    def test_strategies(self):
        for name in STRATEGIES:
            with self.subTest(name):
                self.check_strategy(name, panel=False)

    def test_panels(self):
        for name in STRATEGIES:
            if name != "account rules":   # one strategy on one instrument (W0238)
                with self.subTest(name):
                    self.check_strategy(name, panel=True)

    def test_portfolios(self):
        for name, (f, options) in PORTFOLIOS.items():
            p = weir.portfolio(**{"capital": 100_000.0, **options})(f)
            df = TWO.rename(columns={"go": "go_"})
            if not options.get("splits"):
                df = df.drop(columns="_split")
            with self.subTest(name):
                seen = []

                def check(full, want, cut, one, two, got):
                    self.same_run(full, two, cut)
                    fills = full.fills[full.fills["time"] >= cut].reset_index(drop=True)
                    pd.testing.assert_frame_equal(two.fills, fills, check_exact=True)
                    trades = full.trades[full.trades["entry_time"] >= cut].reset_index(drop=True)
                    pd.testing.assert_frame_equal(two.trades.reset_index(drop=True), trades, check_dtype=False)
                    seen.append(len(fills))
                self.parts(check, p, df, tables(f, True), True)
                self.assertGreater(sum(seen), 15)

    def test_the_smallest_case(self):
        """Bought on the second part's first bar, with a stop read one bar before, at 21:00, that needs the hour and the
        two bars before that."""
        df = ONE.rename(columns={"go": "go_"}).drop(columns="_split").iloc[:12].assign(go_=0.0, out=0.0)
        df.loc[TIMES[5], "go_"], df.loc[TIMES[8], "out"] = 1.0, 1.0

        @weir.strategy(capital=1_000.0, size=units(1))
        def s(t: Time, open: Price, high: Price, low: Price, close: Price, go_: Bool, out: Bool) -> Orders:
            return Orders(entry=go(go_), exit=out, stop=rolling_mean(low, 3) * where(hour(t) == 21, 0.5, 0.25))
        stop = df["low"].iloc[3:6].mean() * 0.5
        for engine in ENGINES:
            live = s.live(engine=engine)
            live.warmup(df.iloc[:6])
            x = live.warmup(df.iloc[6:]).excursions(df.iloc[6:])
            self.assertEqual(x["entry_bar"].tolist(), [0])
            self.assertAlmostEqual(x["stop_distance"].iat[0], df["open"].iat[6] - stop, 9)


if __name__ == "__main__":
    unittest.main()
