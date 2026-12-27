"""A futures roll on a row whose new contract lacks a high, low or close (design 0038, §4.1).

The roll happens at the opens, so from that row on the levels in force are the new contract's: ``entry_stop`` (a waiting
stop or stop-limit entry), ``rule_level`` (the account rules' protective stop), ``liq_price``, ``best_price`` and
``stop_floor``. Both engines must write them on the row itself, since live orders are made from them. On a row where a
contract expires instead, the position is closed, so it has no level.

And a bar with two exits on a broker with one exit slot, which only a roll makes (the old contract closed at its open by
a level, then an entry that closes too): the second exit is in no column, and no other column holds a part of it.
"""

import math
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
from test_futures import CME, US_H, grid, last_of, make_bars, nq, table  # noqa: E402
from test_futures_roll import (CHI_TZ, FILL, chain_table, feed_live, flat, hand_case_rows, hand_chain, quiet,  # noqa: E402
                               two)
from test_futures_rust import _step_key, rows_of  # noqa: E402
from weir import (Breakeven, Costs, Margin, Orders, Price, Time, adjusted, contracts, ema, from_entry, limit, stop,  # noqa: E402
                  stop_limit, strategy, trail, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
P = Price(tick=0.25)
nan = math.nan
LEVELS = ("entry_stop", "rule_level", "liq_price", "best_price", "stop_floor")


def same(a, b, msg=""):
    """Two results' columns, bit for bit."""
    pd.testing.assert_index_equal(a.bars.columns, b.bars.columns)
    for c in a.bars.columns:
        np.testing.assert_array_equal(a.bars[c].to_numpy(dtype=float), b.bars[c].to_numpy(dtype=float), f"{msg} {c}")


def buy_stop(open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(close == 21000, 1.0, 0.0), entry_type=stop(close + 400.0))


def buy_stop_limit(open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=where(close == 21000, 1.0, 0.0), entry_type=stop_limit(close + 400.0, close + 500.0))


def hold(open: P, high: P, low: P, close: P) -> Orders:
    return Orders(entry=1.0)


class Hand(unittest.TestCase):
    """Z26 closes at 21,000 and H27 at 21,210 at the decision, a factor of 1.01; both open there on the roll's row."""

    def check(self, column, before, after, rules, **kw):
        s = strategy(futures=nq(), size=contracts(1), **{"capital": 100_000, **kw})(rules)
        for missing in (None, "high", "low", "close"):
            bar = [21210.0 if k != missing else nan for k in ("open", "high", "low", "close")]
            rows = hand_case_rows()
            rows[FILL] = two(flat(21000), tuple(bar))
            for engine in ENGINES:
                with self.subTest(missing=missing, engine=engine):
                    res = quiet(s.backtest, hand_chain(rows), engine=engine)
                    self.assertEqual(res.bars[column].iloc[FILL - 1:FILL + 1].tolist(), [before, after])
            _, steps = quiet(feed_live, s, hand_chain(rows))
            yield missing, steps[FILL]

    def test_a_waiting_stop_entry(self):
        for missing, step in self.check("entry_stop", 21400.0, 21614.0, buy_stop):
            if missing != "close":
                self.assertEqual([(o["type"], o["price"], o["contract"]) for o in step.intents],
                                 [("stop", 21614.0, "NQH27")], missing)

    def test_a_waiting_stop_limit_entry(self):
        for missing, step in self.check("entry_stop", 21400.0, 21614.0, buy_stop_limit):
            if missing != "close":
                self.assertEqual([(o["type"], o["price"], o["limit"]) for o in step.intents],
                                 [("stop_limit", 21614.0, 21715.0)], missing)

    def test_the_account_rules_stop(self):
        rules = AccountRules(calendar=CME, daily_loss=DailyLoss(3000.0))
        for missing, step in self.check("rule_level", 19850.0, 20060.0, hold, bar="1h", account_rules=rules):
            self.assertEqual([(o["type"], o["price"], o["reason"], o["contract"]) for o in step.intents],
                             [("stop", 20060.0, "account", "NQH27")], missing)

    def test_the_liquidation_level(self):
        m = Margin.per_contract(initial=18_000, maintenance=17_000)
        for _, step in self.check("liq_price", 19801.5, 20012.0, hold, capital=20_000, margin=m):
            self.assertEqual(step.values["liq_price"], 20012.0)

    def test_the_best_price_and_the_stop_floor(self):
        def trailing(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=trail(300.0), breakeven=Breakeven(from_entry(0.01)))
        for column, before, after in (("best_price", 21000.0, 21210.0), ("stop_floor", 20000.0, 20200.0)):
            for _ in self.check(column, before, after, trailing):
                pass

    def test_an_expiry_on_a_row_without_all_its_prices(self):
        """The position is closed there, so none of its levels is left."""
        tb = table().iloc[[1]].reset_index(drop=True)
        times = grid("2026-12-17 12:30", "2026-12-18 07:30", US_H)
        bars = [(pd.Timestamp(int(t), unit="us", tz="UTC"), "NQZ26", o, o + 5.0, o - 5.0, o, 1.0)
                for t, o in zip(times, 20000.0 + 10.0 * np.arange(len(times)))]
        df = pd.DataFrame(bars, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        df.loc[len(df) - 1, "high"] = nan
        margin = {"margin": Margin.per_contract(initial=18_000, maintenance=17_000)}
        rules = {"bar": "1h", "account_rules": AccountRules(calendar=CME, daily_loss=DailyLoss(3000.0))}

        def trailing(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=trail(300.0), breakeven=Breakeven(from_entry(0.0001)))
        for column, program, kw in (("liq_price", hold, margin), ("rule_level", hold, rules),
                                    ("best_price", trailing, {}), ("stop_floor", trailing, {})):
            for engine in ENGINES:
                s = strategy(futures=nq(), size=contracts(1), capital=20_000, **kw)(program)
                res = quiet(s.backtest, wf.Chain(df, tb), engine=engine)
                self.assertEqual((res.bars["position"].iloc[-1], res.futures.frame["_expire"].iloc[-1]), (0.0, 1.0))
                self.assertFalse(math.isnan(res.bars[column].iloc[-2]))
                self.assertTrue(math.isnan(res.bars[column].iloc[-1]), (column, engine))

    def test_two_exits_on_one_bar(self):
        """Long Z26 from 20,500, stopped at its open, 19,500; a limit fills in H27 at 21,000 and closes on that bar too,
        by its stop or at the close. The second exit is in the cash alone."""
        rows = hand_case_rows(fill_old=19500.0)
        rows[FILL] = two(flat(19500), (21000, 21000, 20500, 20600))
        rows[5] = rows[6] = two(flat(20600), flat(20600))
        costs = Costs(slippage_pct=0.01, commission_per_unit=2.0)
        margin = Margin.per_contract(initial=100, maintenance=90)
        for how in ("fill bar", "close"):
            for kw in ({}, {"margin": margin}, {"costs": costs}, {"costs": costs, "margin": margin}):
                @strategy(futures=nq(), size=contracts(1), capital=100_000, **kw)
                def s(open: P, high: P, low: P, close: P) -> Orders:
                    out = {"exits_on_fill_bar": True} if how == "fill bar" else {"exit_on_close": open == 21000.0}
                    return Orders(entry=where(close >= 20000, 1.0, 0.0), entry_type=limit(close), stop=from_entry(-0.02),
                                  **out)
                results = [quiet(s.backtest, hand_chain(rows), engine=e) for e in ENGINES]
                for res in results[1:]:
                    same(results[0], res, (how, kw))
                b = results[0].bars.iloc[FILL]
                self.assertEqual((b["position"], b["exit_reason"]), (0.0, 1.0))
                self.assertTrue(math.isnan(b["roll_old_price"]) and math.isnan(b["roll_new_price"]))
                self.assertEqual((b["roll_cost"], b["zero_size"]), (0.0, 0.0))
                if not kw:
                    self.assertEqual(b["cash"], 100_000.0 - 20_000.0 - (8_400.0 if how == "fill bar" else 8_000.0))
                if "margin" in kw:
                    self.assertEqual((b["margin_capped"], b["maintenance"]), (0.0, 0.0))


class EquityWhereThePositionCloses(unittest.TestCase):
    """A position that closes on a row without all its prices leaves cash, which needs no price: the row's equity is the
    cash. The data may end there, and nothing else would count the exit."""

    def both(self, s, chain, tb):
        """The backtest, the same on each engine and as the live steps."""
        results = [quiet(s.backtest, chain, engine=e) for e in ENGINES]
        for other in results[1:]:
            same(results[0], other)
        for e in ENGINES:
            live = s.live(contracts=tb, engine=e)
            steps = [quiet(live.update, t, bars=b) for t, b in rows_of(chain)]
            np.testing.assert_array_equal(results[0].bars["equity"], [x.values["equity"] for x in steps if x is not None])
        return results[0]

    def expiring(self, gone):
        """Hourly bars of 21,000 up to Z26's last hour that ends by its deadline, whose ``gone`` prices are missing."""
        tb = table().iloc[[1]].reset_index(drop=True)
        times = grid("2026-12-17 12:30", "2026-12-18 07:30", US_H)
        bars = [(pd.Timestamp(int(t), unit="us", tz="UTC"), "NQZ26", 21000.0, 21000.0, 21000.0, 21000.0, 1.0) for t in times]
        df = pd.DataFrame(bars, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        df.loc[len(df) - 1, gone] = nan
        return tb, wf.Chain(df, tb)

    def test_an_expiry_on_the_last_row(self):
        """Two contracts at $50 each way: 200 dollars, all of them in the statistics."""
        for gone in (["high"], ["close"], ["open", "high", "low", "close"]):
            for kw in ({}, {"margin": Margin.per_contract(initial=100, maintenance=90)}):
                with self.subTest(gone=gone, margin=bool(kw)):
                    s = strategy(futures=nq(), size=contracts(2), capital=10_000,
                                 costs=Costs(commission_per_unit=50.0), **kw)(hold)
                    tb, chain = self.expiring(gone)
                    res = self.both(s, chain, tb)
                    self.assertEqual(list(res.trades["reason"]), ["expiry"])
                    self.assertEqual((res.bars["cash"].iloc[-1], res.bars["equity"].iloc[-1]), (9_800.0, 9_800.0))
                    self.assertAlmostEqual(res.stats()["return_pct"], -2.0)
                    self.assertAlmostEqual(res.stats()["max_drawdown_pct"], -2.0)
                    x = quiet(res.excursions, res.futures.frame)
                    self.assertEqual((x["mae"].iloc[0], x["mfe"].iloc[0]), (21_000.0, 21_000.0))

    def test_a_flat_row_without_prices_still_has_no_equity(self):
        s = strategy(futures=nq(), size=contracts(2), capital=10_000)(hold)
        tb, chain = self.expiring(["high"])
        log = quiet(feed_live, s, chain)[0].log
        res = quiet(s.backtest, then_a_blank_row(log, len(log) - 1))
        self.assertEqual(list(np.isnan(res.bars["equity"].iloc[-2:])), [False, True])

    def test_an_exit_that_replaces_a_roll(self):
        """Sold at Z26's open on the row where H27, held from then on, has an open and no close; the data ends there."""
        rows = hand_case_rows(fill_old=20900.0)[:FILL + 1]
        rows[FILL] = two(flat(20900), (21110, nan, nan, nan))

        @strategy(futures=nq(), size=contracts(1), capital=100_000, costs=Costs(commission_per_unit=5.0))
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 19990, 1.0, 0.0), exit=close == 21000)
        res = self.both(s, hand_chain(rows), table())
        self.assertEqual(res.bars["equity"].iloc[-1], 100_000 + 20 * 900 - 10)
        self.assertAlmostEqual(res.stats()["return_pct"], 17.99)
        self.assertEqual(quiet(res.excursions, res.futures.frame)["mfe"].iloc[0], 21_000.0)

    def test_a_reversal_there_has_no_equity(self):
        """The new position has no close to be valued at."""
        rows = hand_case_rows()[:FILL + 1]
        rows[FILL] = two(flat(20900), (21110, nan, nan, nan))

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 19990, 1.0, where(close == 21000, -1.0, 0.0)), when_in_position="reverse")
        res = self.both(s, hand_chain(rows), table())
        self.assertEqual(res.bars["position"].iloc[-1], -1.0)
        self.assertTrue(math.isnan(res.bars["equity"].iloc[-1]))

    def test_the_account_rules_days(self):
        """The rules read no equity on a row without prices: the day's table is the last row's that has them."""
        rules = AccountRules(calendar=CME, daily_loss=DailyLoss(3000.0))
        s = strategy(futures=nq(), size=contracts(2), capital=10_000, bar="1h", account_rules=rules,
                     costs=Costs(commission_per_unit=50.0))(hold)
        tb, chain = self.expiring(["close"])
        days = self.both(s, chain, tb).evaluation.days
        self.assertFalse(days[["start_balance", "end_balance", "pnl"]].isna().any().any())
        self.assertEqual(days["end_balance"].iloc[-1], 9_900.0)

    def test_random_entries_take_no_row_without_prices(self):
        """Such a row has an equity now, but the strategy still decides nothing on it."""
        from weir.evaluation import decides, entry_plan
        from weir.sweep import _shift_plan
        s = strategy(futures=nq(), size=contracts(1), capital=100_000)(hold)
        tb, chain = self.expiring(["close"])
        res = quiet(s.backtest, chain)
        last = len(res.bars) - 1
        self.assertFalse(math.isnan(res.bars["equity"].iloc[last]))
        self.assertEqual(list(np.flatnonzero(~decides(res))), [last])
        (room, _), = entry_plan(res, 0)[0]
        self.assertEqual(list(room), list(range(last - 1)))
        self.assertEqual(list(_shift_plan(res, 0, 3)[0][1]), list(range(last - 1)))


# --- random chains -------------------------------------------------------------------------------------------------
def gapped_chain(seed, base):
    """Hourly bars (one in three) of 3 to 5 contracts moved to start near ``base``, some missing; at a roll's fill both
    contracts open away from their last closes, and the new one mostly lacks some of its high, low and close."""
    rng = np.random.default_rng(seed)
    tb = table("2026-06", "2028-06")
    names = list(tb["contract"][1:1 + int(rng.integers(3, 6))])
    last = last_of(tb)
    end = pd.Timestamp(last[names[-2]], unit="us", tz="UTC").tz_convert(CHI_TZ) + pd.Timedelta(days=3)
    times = grid("2026-08-25 00:00", end.strftime("%Y-%m-%d %H:%M"), US_H)
    times = times[np.arange(len(times)) % 3 == 0]
    df = make_bars(times, names, rng, carry=int(rng.choice([60, -60, 0, 400])), last=last)
    prices = ["open", "high", "low", "close"]
    df[prices] += base - 20000.0
    df = df[rng.random(len(df)) >= .05].reset_index(drop=True)
    run = quiet(wf.run, nq(), wf.Chain(df, tb))
    k = run.frame["_contract"].to_numpy().astype(int)
    for i in np.flatnonzero(run.frame["_roll_old_open"].notna().to_numpy()):
        t, gap = run.frame.index[i], float(rng.choice([0, -8, 8, -40, 40, -150, 150]))
        for c in (k[i - 1], k[i]):
            df.loc[(df["t"] == t) & (df["contract"] == run.names[c]), prices] += gap
        gone = [c for c in prices[1:] if rng.random() < .5]
        df.loc[(df["t"] == t) & (df["contract"] == run.names[k[i]]), gone] = nan
    return wf.Chain(df, tb)


def drawn(seed):
    rng = np.random.default_rng(700 + seed)
    kind = ["stop", "stop_limit", "hold", "limit"][seed % 4]
    managed = seed % 8 == 2  # a trailing stop and a breakeven floor
    k, d = int(rng.integers(3, 15)), float(rng.choice([5.0, 30.0, 200.0]))
    kw = {"capital": 1_000_000, "costs": Costs(commission_per_unit=2.5, slippage_ticks=int(rng.integers(0, 3)))}
    if seed // 4 % 3 == 0:
        kw.update(capital=30_000, margin=Margin.per_contract(initial=20_000.0, maintenance=15_000.0))
    elif seed // 4 % 3 == 1:
        kw.update(bar="1h", account_rules=AccountRules(calendar=CME, daily_loss=DailyLoss(5_000.0),
                                                       max_drawdown=MaxDrawdown(20_000.0)))
    if seed % 5 == 1:
        kw.update(roll_costs=Costs(slippage_ticks=2), roll_fill="spread")

    @strategy(futures=nq(), size=contracts(1), **kw)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        up = adjusted(close) > ema(adjusted(close), k)
        side = where(up, 1.0, -1.0)
        if kind == "hold":
            return Orders(entry=side, stop=trail(4 * d) if managed else None,
                          breakeven=Breakeven(from_entry(0.0005)) if managed else None)
        ahead, further, behind = (where(up, close + x, close - x) for x in (d, 2 * d, -d))
        how = {"stop": stop(ahead), "stop_limit": stop_limit(ahead, further), "limit": limit(behind)}[kind]
        return Orders(entry=side, entry_type=how, stop=where(up, close - 3 * d, close + 3 * d),
                      exits_on_fill_bar=bool(seed // 4 % 2))
    return s


def bare_rows(frame):
    """The roll's rows that lack a high, a low or a close."""
    bare = frame[["high", "low", "close"]].isna().any(axis=1) & frame["_roll_old_open"].notna()
    return np.flatnonzero(bare.to_numpy())


def then_a_blank_row(log, row):
    """The log up to ``row``, then a row without prices: its levels are the state after ``row``, whatever ``row`` wrote."""
    out = pd.concat([log.iloc[:row + 1], log.iloc[[row]].set_axis([log.index[row] + pd.Timedelta(minutes=1)])])
    out.index.name = log.index.name
    last = out.index[-1]
    out.loc[last, [c for c in out.columns if not c.startswith("_")]] = nan
    out.loc[last, ["_roll", "_roll_old_open", "_margin_close", "_expire", "_roll_known"]] = [1.0, nan, nan, 0.0, nan]
    out.attrs.update(log.attrs)
    return out


class RandomChains(unittest.TestCase):
    CASES = [(seed, [20000.0, 20000.0, 30.0, -15.0][seed % 7 % 4]) for seed in range(120)]

    def test_the_levels_are_the_state_after_the_roll(self):
        """The engines agree bit for bit, a live run's log too, and each level on such a row is the one in force after it."""
        seen, moved = dict.fromkeys(LEVELS, 0), dict.fromkeys(LEVELS, 0)
        for seed, base in self.CASES:
            chain, s = gapped_chain(seed, base), drawn(seed)
            results = [quiet(s.backtest, chain, engine=e) for e in ENGINES]
            live, _ = quiet(feed_live, s, chain)
            results.append(quiet(s.backtest, live.log))
            for other in results[1:]:
                same(results[0], other, seed)
            bars, frame = results[0].bars, results[0].futures.frame
            closed = (~np.isnan(bars["exit_price"]) & (bars["position"] == 0.0)).to_numpy()
            blank = closed & frame[["open", "high", "low", "close"]].isna().any(axis=1).to_numpy()
            np.testing.assert_array_equal(bars["equity"][blank], bars["cash"][blank])
            np.testing.assert_array_equal(live.log.index, frame.index)
            for row in bare_rows(frame):
                after = quiet(s.backtest, then_a_blank_row(live.log, row), engine=ENGINES[seed % len(ENGINES)]).bars
                for c in LEVELS:
                    if c in bars:
                        got = float(bars[c].iloc[row])
                        np.testing.assert_equal(got, float(after[c].iloc[-1]), f"{seed} row {row} {c}")
                        seen[c] += got == got
                        moved[c] += got == got and got != bars[c].iloc[row - 1]
        self.assertGreater(min(moved.values()), 5, (seen, moved))

    def test_live_and_restores(self):
        """Live on each engine, and restored on the other engine before and after each such row: the same steps."""
        rolls = 0
        for seed, base in self.CASES[::6]:
            chain, s = gapped_chain(seed, base), drawn(seed)
            tb, rows = chain_table(chain), list(rows_of(chain))
            bare = set(quiet(s.backtest, chain).futures.frame.index[bare_rows(quiet(s.backtest, chain).futures.frame)])
            at = {i for i, (t, _) in enumerate(rows) if pd.Timestamp(int(t), unit="us", tz="UTC") in bare}
            rolls += len(at)
            want = None
            for first in ENGINES:
                for restored in (False, True):
                    live, got = s.live(contracts=tb, engine=first), []
                    for i, (t, b) in enumerate(rows):
                        if restored and (i in at or i - 1 in at):
                            other = ENGINES[(ENGINES.index(first) + i) % len(ENGINES)]
                            live = quiet(weir.load_state, s, live.state_bytes(), engine=other, contracts=tb)
                        got.append(_step_key(quiet(live.update, t, bars=b)))
                    want = got if want is None else want
                    self.assertEqual(got, want, (seed, first, restored))
        self.assertGreater(rolls, 10)


if __name__ == "__main__":
    unittest.main()
