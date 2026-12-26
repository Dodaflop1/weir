"""``res.costs()`` against a slow model of what each fill was charged.

The model takes the settings and one fast fact from the engine, each fill's adverse move (the ``*_adverse`` columns), and
works out from design 0039 alone what the fill should have paid: the constants, the series read at the last close with
prices, and the timetables at the bar's start, or, for a fill at the bar's close with ``bar=``, at its last instant. The
engine must have charged that, rounded up by less than a tick; and ``costs()`` must split it so, trade by trade, with
nothing in ``rounding`` that a tick can't explain.

Found here: a flat-by close (``flat_time``) was charged at the bar's end and split at the bar's start.
"""

import math
import os
import sys
import unittest
from fractions import Fraction as F

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from test_futures import CME, nq  # noqa: E402
from test_trades_after_account_close import ENGINES, quiet  # noqa: E402
from test_trades_at_rolls import gapped_chain  # noqa: E402
from weir import (Bool, Calendar, Capacity, Costs, Margin, Orders, Price, Ratio, Time, Volume, by_time, contracts,  # noqa: E402
                  from_entry, hour, limit, session_close, stop, strategy, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.orders import Strategy  # noqa: E402

nan = math.nan
CLOSE, FLAT, ENTRY = "close", "flat_time", "entry"
DAY = Calendar.session("UTC", "08:00", "20:00", start="2024-01-01", end="2024-12-31")
# the edges fall inside the hourly bars whose closes are used: a bar's start and its end have different values there
WINDOWS = [("08:00", "09:30", 5), ("11:30", "13:15", 3), ("13:15", "14:10", 4), ("14:10", "15:20", 7),
           ("16:30", "17:30", 9)]


class Field:
    """One cost field: a number, a timetable (its fills at a close at the bar's end, or not) or a column."""

    def __init__(self, kind, unit, tz="UTC", bar="1h"):
        self.kind, self.unit = kind, F(unit)
        value = [(a, b, float(k * self.unit)) for a, b, k in WINDOWS]
        self.given = {"number": lambda: float(self.unit), "end": lambda: by_time(value, float(2 * self.unit), tz=tz, bar=bar),
                      "start": lambda: by_time(value, float(2 * self.unit), tz=tz)}.get(kind, lambda: None)()
        self.tz = tz

    def at(self, start, end, latched):
        """What it is for a fill on the bar from ``start``; ``end``: whether it is made at the bar's close."""
        if self.kind == "number":
            return self.unit
        if self.kind == "column":
            return F(latched)
        t = start + (pd.Timedelta("1h") - pd.Timedelta("1us")) * int(end and self.kind == "end")
        minute = t.tz_convert(self.tz)
        minute = minute.hour * 60 + minute.minute
        for a, b, k in WINDOWS:
            if int(a[:2]) * 60 + int(a[3:]) <= minute < int(b[:2]) * 60 + int(b[3:]):
                return k * self.unit
        return 2 * self.unit


def slow_costs(res, fields, *, pv, tick=None, commission=(0, 0), column=None, split=None):
    """Each trade's costs, one fill at a time, in Fractions: ``[{part: money}]`` in ``costs()``' order. Asserts what
    the engine charged. And ``told``: how often the bar's start and end differ for a fill at a close."""
    b = {k: res.bars[k].to_numpy(dtype=float) for k in res.bars.columns}
    n, times = len(res.bars), res.bars.index
    get = lambda k, t: b[k][t] if k in b else nan  # noqa: E731
    names = {1.0: "stop", 2.0: "target", 3.0: "exit", 4.0: "reverse", 5.0: CLOSE, 6.0: "rest", 7.0: "liquidation",
             8.0: "account", 9.0: FLAT, 11.0: "expiry"}
    latched, held, trade, done = nan, 0.0, None, []
    told = {}  # the fills at a close whose cost there isn't the bar's start's, by reason
    for t in range(n):
        fills = []
        if split is not None and trade is not None:  # before the row's fills
            trade["q"] *= F(split[t])
        for px, why, adv, imp, q in (("exit_price", "exit_reason", "exit_adverse", "exit_impact", "exit_qty"),
                                     ("exit2_price", "exit2_reason", "exit2_adverse", "exit2_impact", "exit2_qty")):
            if not math.isnan(get(px, t)):
                fills.append((names[get(why, t)], get(px, t), get(adv, t), get(imp, t), get(q, t)))
        entry = None
        if not math.isnan(b["entry_price"][t]):
            entry = (ENTRY, b["entry_price"][t], b["entry_adverse"][t], get("entry_impact", t), b["entry_qty"][t])
        # with a position before the bar the first exit closes it; without one every exit follows the entry
        order = fills if entry is None else fills[:1] + [entry] + fills[1:] if held else [entry] + fills
        for why, px, adv, imp, q in order:
            if why == ENTRY:
                trade = {"commission": F(0), "slippage": F(0), "spread": F(0), "impact": F(0), "rounding": F(0), "q": F(q)}
                done.append(trade)
            q = -float(trade["q"]) if math.isnan(q) else q
            side, units = (1 if q > 0 else -1), abs(F(q))
            raw = F(px) - side * F(adv)
            end = why == CLOSE or (why == FLAT and not (get("flat_gap", t) == 1.0 and entry is None))
            s, h, sp, hp = (x.at(times[t], end, latched) for x in fields)
            if end and [s, h, sp, hp] != [x.at(times[t], False, latched) for x in fields]:
                told[why] = told.get(why, 0) + 1
            slip, spread = s + abs(raw) * sp / 100, h + abs(raw) * hp / 100
            imp = F(0) if math.isnan(imp) else F(imp)
            over = F(adv) - slip - spread - imp
            top = F(tick) if tick else F(0)
            assert -F(1, 10**8) < over < top + F(1, 10**8), (t, why, float(over), px)
            trade["commission"] += units * pv * abs(F(px)) * F(commission[0]) / 100 + units * F(commission[1])
            for k, x in (("slippage", slip), ("spread", spread), ("impact", imp), ("rounding", over)):
                trade[k] += units * pv * x
            if why != ENTRY:
                trade["q"] += F(q)
                if math.isnan(get("exit_qty", t)):
                    trade["q"] = F(0)
        held = b["position"][t]
        if column is not None and not math.isnan(b["avg_price"][t] if held else b["equity"][t]) \
                and not math.isnan(b["equity"][t]):
            latched = column[t]
    closed = [x for x in done if x["q"] == 0]
    return closed + [x for x in done if x["q"] != 0], told


PARTS = ("commission", "slippage", "spread", "impact", "rounding")


def compare(test, res, want, tick, pv, what, exact=False):
    got = res.costs(exact=exact)
    test.assertEqual(len(got), len(want), what)
    for k in PARTS:
        g = np.array([float(x) for x in got[k]]) if k in got else np.zeros(len(got))
        w = np.array([float(x[k]) for x in want])
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-6, err_msg=f"{what} {k}")


def fields_of(rng, tick=None, tz="UTC", pct=True):
    """Slippage, half spread, and both as percents: at least one a timetable, on a unit that is exact."""
    pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
    kinds = [pick(["end", "end", "start", "number"]) for _ in range(4)]
    kinds[int(rng.integers(0, 2))] = "end"
    out = [Field(k, F(1, 4) if i < 2 else F(1, 64) * pct, tz) for i, k in enumerate(kinds)]
    costs = dict(zip(("slippage", "half_spread", "slippage_pct", "half_spread_pct"), (f.given for f in out)))
    return out, costs


FEATURES = ("flat by", "limits", "borrow", "close", "margin", "capacity", "fill bar", "reverse", "both", "splits")


def drawn(seed):
    rng = np.random.default_rng(12_000 + seed)
    feature = FEATURES[seed % len(FEATURES)]
    tick = [None, 0.5][seed // len(FEATURES) % 2]
    fields, costs = fields_of(rng, tick)
    comm = (float(rng.choice([0.0, 0.015625])), float(rng.choice([0.0, 0.5])))
    kw = {"costs": Costs(commission_pct=comm[0], commission_per_unit=comm[1], **costs)}
    if feature in ("flat by", "limits", "borrow", "reverse"):
        kw["account_rules"] = AccountRules(
            calendar=DAY, flat_by=None if feature == "limits" else "18:30",
            daily_loss=DailyLoss(150) if feature != "flat by" else None,
            max_drawdown=MaxDrawdown(20_000, trail="intraday"))
    if feature == "borrow":
        kw["borrow_pct"] = 5_000.0
    if feature in ("margin", "both"):
        kw["margin"] = Margin(0.9, 0.895, 0.5)
    if feature == "splits":
        kw["splits"] = True
    if feature in ("capacity", "both"):
        kw["capacity"] = Capacity(0.1)
    P = Price if tick is None else Price(tick=tick)
    kind = ["market", "limit", "stop"][int(rng.integers(0, 3))] if feature not in ("reverse", "capacity", "both") else "market"
    policy = "reverse" if kind == "market" and rng.random() < 0.6 else "ignore"

    def fn(t: Time, open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, ex: Bool) -> Orders:
        how = {}
        if kind != "market":
            up, down = close + 2.0, close - 2.0
            how["entry_type"] = (stop(where(sig > 0.0, up, down)) if kind == "stop" else limit(where(sig > 0.0, down, up)))
        if feature in ("close", "capacity", "margin", "both", "splits"):
            how["exit_on_close"] = session_close(t, "17:00", "UTC", bar="1h")
        if feature == "fill bar":
            how["exits_on_fill_bar"] = True
        return Orders(entry=sig, exit=ex, when_in_position=policy, stop=None if feature == "margin" else from_entry(-0.01), target=from_entry(0.012), **how)
    s = Strategy(fn, "paid", size=contracts(4, point_value=2.0), capital=7_250.0 if feature in ("margin", "both") else 100_000.0,
                 bar="1h", **kw)
    t = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in pd.bdate_range("2024-03-01", periods=14, tz="UTC")
                          for h in range(8, 20)])
    t = t[rng.random(len(t)) > 0.08]
    T = len(t)
    c = 1_000.0 + np.cumsum(rng.integers(-8, 9, T)) / 2.0
    o = np.r_[c[0], c[:-1]] + rng.integers(-4, 5, T) / 2.0
    side = np.where(rng.random(T) < 0.5, 1.0, -1.0)
    df = pd.DataFrame({"t": t, "open": o, "high": np.maximum(o, c) + rng.integers(0, 8, T) / 2.0,
                       "low": np.minimum(o, c) - rng.integers(0, 8, T) / 2.0, "close": c,
                       "volume": rng.choice([0.0, 20.0, 60.0, 1000.0], T),
                       "sig": np.where(rng.random(T) < 0.4, side, 0.0), "ex": rng.random(T) < 0.06}, index=t)
    df.loc[rng.random(T) < 0.03, ["open", "high", "low", "close"]] = nan
    if feature == "splits":
        df["_split"] = np.where(rng.random(T) < 0.05, rng.choice([2.0, 0.5], T), 1.0)
    return s, df, fields, comm, tick, feature


class Hand(unittest.TestCase):
    """Long from the 09:00 open; slippage is 0.25, and 1.0 from 17:15 to 18:00."""

    def run_it(self, times, tick=None, pct=False):
        table = by_time([("17:15", "18:00", 1.0)], 0.25, tz="UTC", bar="1h")
        P = Price if tick is None else Price(tick=tick)

        def fn(open: P, high: P, low: P, close: P, sig: Ratio) -> Orders:
            return Orders(entry=sig)
        s = Strategy(fn, "late", size=contracts(1), capital=50_000.0, bar="1h",
                     costs=Costs(**{"slippage_pct" if pct else "slippage": table}),
                     account_rules=AccountRules(calendar=DAY, flat_by="18:00"))
        t = pd.DatetimeIndex(times, tz="UTC")
        df = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close")}, index=t)
        df["sig"] = [1.0] + [0.0] * (len(t) - 1)
        return [quiet(s.backtest, df, engine=e) for e in ENGINES]

    def test_a_flat_by_close_is_at_the_bars_end(self):
        times = [f"2024-03-04 {h:02d}:00" for h in range(8, 20)]
        for pct in (False, True):
            for tick in (None, 0.25):
                for res in self.run_it(times, tick, pct):
                    self.assertEqual(res.trades["reason"].tolist(), ["flat_time"])
                    for exact in (False, True):
                        c = res.costs(exact=exact)
                        self.assertAlmostEqual(float(c["slippage"].iloc[0]), 1.25, 12)
                        self.assertAlmostEqual(float(c["rounding"].iloc[0]), 0.0, 12)
                        self.assertAlmostEqual(float(c["total"].iloc[0]), 1.25, 12)

    def test_at_the_open_after_a_gap_it_is_at_the_bars_start(self):
        """The rows from 16:00 are missing, and the position is closed at the 18:00 or the next day's 17:00 open."""
        for late in ("2024-03-04 18:00", "2024-03-05 17:00"):
            times = [f"2024-03-04 {h:02d}:00" for h in range(8, 16)] + [late]
            for res in self.run_it(times):
                self.assertEqual((res.trades["reason"].tolist(), res.bars["flat_gap"].iat[-1]), (["flat_time"], 1.0))
                c = res.costs()
                self.assertEqual((c["slippage"].iloc[0], c["rounding"].iloc[0]), (0.5, 0.0))


class Random(unittest.TestCase):
    def test_every_fill(self):
        seen, told = {}, {CLOSE: 0, FLAT: 0}
        for seed in range(240):
            s, df, fields, comm, tick, feature = drawn(seed)
            res = quiet(s.backtest, df, engine=ENGINES[seed % len(ENGINES)])
            with self.subTest(seed=seed, feature=feature):
                want, n = slow_costs(res, fields, pv=2, tick=tick, commission=comm,
                                     split=df["_split"].to_numpy() if feature == "splits" else None)
                compare(self, res, want, tick, 2, (seed, feature), exact=seed % 5 == 0)
            told = {k: told[k] + n.get(k, 0) for k in told}
            for why in res.trades["reason"]:
                seen[why] = seen.get(why, 0) + 1
        self.assertGreater(min(told.values()), 100, told)
        for why in ("stop", "target", "exit", "reverse", "close", "liquidation", "account", "flat_time"):
            self.assertGreater(seen.get(why, 0), 5, seen)

    def test_a_column_and_a_timetable(self):
        """A half spread from a column is the one of the last close with prices, for every fill of the bar."""
        for seed in range(12):
            rng = np.random.default_rng(seed)
            fields = [Field("end", F(1, 4)), Field("column", 1), Field("number", 0), Field("number", 0)]

            def fn(t: Time, open: Price, high: Price, low: Price, close: Price, sig: Ratio, spread: Price) -> Orders:
                return Orders(entry=sig, costs=Costs(slippage=fields[0].given, half_spread=spread), when_in_position="reverse")
            s = Strategy(fn, "both", size=contracts(4, point_value=2.0), capital=100_000.0, bar="1h",
                         account_rules=AccountRules(calendar=DAY, flat_by="18:30"))
            _, df, *_ = drawn(seed)
            df = df.assign(spread=rng.integers(1, 9, len(df)) / 8.0)
            res = quiet(s.backtest, df[["t", "open", "high", "low", "close", "sig", "spread"]])
            want, _ = slow_costs(res, fields, pv=2, column=df["spread"].to_numpy())
            compare(self, res, want, None, 2, seed)


class Panels(unittest.TestCase):
    def test_every_fill(self):
        """Sleeves: an instrument that delists is closed at its last bar's close."""
        delisted = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            fields, costs = fields_of(rng)

            def fn(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                return Orders(entry=sig, stop=from_entry(-0.01), when_in_position="reverse")
            s = Strategy(fn, "panel", size=contracts(4, point_value=2.0), capital=300_000.0, sleeves=3, bar="1h",
                         costs=Costs(**costs))
            parts = []
            for k, name in enumerate("ABC"):
                df = drawn(100 * seed + 8 * k)[1][["open", "high", "low", "close", "sig"]]
                parts.append(df.iloc[:len(df) - 30 * k].assign(instrument=name))
            long = pd.concat(parts).rename_axis("timestamp").set_index("instrument", append=True).sort_index()
            res = quiet(s.backtest, long, engine=ENGINES[seed % len(ENGINES)])
            for name in "ABC":
                one = res.instrument(name)
                want, _ = slow_costs(one, fields, pv=2)
                compare(self, one, want, None, 2, (seed, name))
            delisted += int((res.trades["reason"] == "close").sum())
        self.assertGreater(delisted, 5)


class Futures(unittest.TestCase):
    def test_every_fill(self):
        """Rolls, expiries and exits at the old contract's open; the rolls' own costs are the part ``roll``."""
        seen, rolls, told = {}, 0, {CLOSE: 0, FLAT: 0}
        for seed in range(40):
            rng = np.random.default_rng(700 + seed)
            fields, costs = fields_of(rng, 0.25, tz="America/Chicago")
            P = Price(tick=0.25)
            kw = {"account_rules": AccountRules(calendar=CME, flat_by="15:10")} if seed % 2 else {}

            @strategy(futures=nq(), size=contracts(1), capital=1_000_000, bar="1h",
                      costs=Costs(commission_per_unit=2.5, **costs), **kw)
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(hour(t, "America/Chicago") < 12, 1.0, -1.0), stop=from_entry(-0.004),
                              when_in_position="reverse" if seed % 4 > 1 else "ignore",
                              exit_on_close=session_close(t, "14:00", "America/Chicago", bar="1h") if seed % 3 == 0 else None)
            res = quiet(s.backtest, gapped_chain(seed), engine=ENGINES[seed % len(ENGINES)])
            if (res.trades["reason"] == "unknown").any():
                continue
            with self.subTest(seed=seed):
                want, n = slow_costs(res, fields, pv=20, tick=0.25, commission=(0, 2.5))
                compare(self, res, want, 0.25, 20, seed)
            told = {k: told[k] + n.get(k, 0) for k in told}
            rolls += int((res.costs()["roll"] != 0.0).sum())
            for why in res.trades["reason"]:
                seen[why] = seen.get(why, 0) + 1
        self.assertGreater(rolls, 5)
        self.assertGreater(min(told.values()), 5, told)
        for why in ("stop", "close", "flat_time"):
            self.assertGreater(seen.get(why, 0), 5, seen)


if __name__ == "__main__":
    unittest.main()
