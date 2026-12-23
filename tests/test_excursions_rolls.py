"""``res.excursions(res.futures.frame)`` where a futures contract rolls (design 0038 with 0036, §3.5).

The rows the strategy reads hold one contract each: on a roll's bar, the new one. A position held into that bar was last in
the old contract at its open (`_roll_old_open`): what closes it there never held the new contract, and what is carried on
is measured in the contract the trade was entered in, the new contract's prices divided by the roll's factor, as across a
split, or, for a roll with no factor (no closes above 0), less the gap between the two opens.

The hand cases are small logs (the stage's columns as given); the random chains are checked against each contract's own
bars.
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
from test_futures_roll import (CHI_TZ, FILL, feed_live, flat, hand_case_rows, hand_chain, long_from_entry, quiet,  # noqa: E402
                               two)
from test_trades_at_rolls import buyer, rows as roll_rows  # noqa: E402
from weir import (Costs, Margin, Orders, Price, Time, adjusted, contracts, ema, from_entry, limit, strategy,  # noqa: E402
                  where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.clock import to_us  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
P = Price(tick=0.25)
nan = math.nan
NAMES = ("NQZ26", "NQH27", "NQM27", "NQU27")
COLS = ["mae", "mfe", "stop_distance", "mae_r", "mfe_r", "mae_bar", "mfe_bar"]


def log(rows):
    """A live log's rows: ``(contract, (open, high, low, close))``, and on a roll's bar ``factor, old open`` after them."""
    out = []
    for k, bar, *roll in rows:
        r, old = roll if roll else (1.0, nan)
        out.append((*map(float, bar), 1000.0, float(r), float(old), float(k), float(bar[3]), 0.0))
    index = pd.date_range("2026-12-10 10:00", periods=len(rows), freq="1h", tz="UTC")
    df = pd.DataFrame(out, columns=["open", "high", "low", "close", "volume", "_roll", "_roll_old_open", "_contract",
                                    "_margin_close", "_expire"], index=index)
    df["_roll_known"] = np.where((df["_roll"] != 1.0) | df["_roll_old_open"].notna(), to_us(index, "t"), nan)
    df.attrs["contracts"] = list(NAMES)
    return df


class Hand(unittest.TestCase):
    def check(self, program, data, want, trade=0):
        """The trade's row on both engines, from the chain's or log's result."""
        for engine in ENGINES:
            res = quiet(program.backtest, data, engine=engine)
            x = quiet(res.excursions, res.futures.frame)
            self.assertEqual(len(x), len(res.trades))
            np.testing.assert_allclose(x[COLS].iloc[trade].to_numpy(dtype=float), want, rtol=1e-12, err_msg=engine)
        return res

    def test_a_gap_through_the_stop_at_the_rolls_open(self):
        # long at 20,000, stop 19,600; Z26 opens at 19,500 on the roll's bar and is stopped there
        self.check(long_from_entry(), hand_chain(hand_case_rows(fill_old=19500.0)),
                   (19500.0, 21000.0, 400.0, -1.25, 2.5, FILL, 3))

    def test_a_gap_through_the_target(self):
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, target=from_entry(0.06), when_in_position="ignore")
        res = self.check(s, hand_chain(hand_case_rows(fill_old=21500.0)), (20000.0, 21500.0, nan, nan, nan, 1, FILL))
        self.assertEqual((res.trades["reason"].iloc[0], res.trades["exit_price"].iloc[0]), ("target", 21500.0))

    def test_a_gap_through_liquidation(self):
        @strategy(futures=nq(), size=contracts(1), capital=20_000,
                  margin=Margin.per_contract(initial=18_000, maintenance=17_000))
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        res = self.check(s, hand_chain(hand_case_rows(fill_old=19000.0)), (19000.0, 21000.0, nan, nan, nan, FILL, 3))
        self.assertEqual(res.trades["reason"].iloc[0], "liquidation")

    def test_a_stop_hit_after_the_roll_on_its_bar(self):
        # rolled at 21,210 (factor 1.01), then down through 19,796, which is 19,600 in Z26
        self.check(long_from_entry(), hand_chain(hand_case_rows(low_new=19700.0)),
                   (19600.0, 21000.0, 400.0, -1.0, 2.5, FILL, 3))

    def test_a_stop_hit_on_a_later_bar(self):
        rows = hand_case_rows()
        rows[5] = two(flat(19500), (19796, 19796, 19700, 19796))
        self.check(long_from_entry(), hand_chain(rows), (19600.0, 21000.0, 400.0, -1.0, 2.5, 5, 3))

    def test_a_liquidation_after_the_roll_on_its_bar(self):
        @strategy(futures=nq(), size=contracts(1), capital=20_000,
                  margin=Margin.per_contract(initial=18_000, maintenance=17_000))
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0)
        for engine in ENGINES:
            res = quiet(s.backtest, hand_chain(hand_case_rows(low_new=19000.0)), engine=engine)
            t, x = res.trades.iloc[0], quiet(res.excursions, res.futures.frame).iloc[0]
            self.assertEqual((t["reason"], t["exit_bar"], t["rolls"]), ("liquidation", FILL, 1))
            self.assertAlmostEqual(x["mae"], t["exit_price"] / 1.01, places=9)
            self.assertEqual((x["mfe"], x["mae_bar"]), (21000.0, FILL))

    def test_a_rules_exit_at_the_rolls_open(self):
        # the exit replaces the roll: closed in Z26 at 21,000, and H27's 21,210 was never held
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20500, 1.0, 0.0), exit=close >= 21000, stop=from_entry(-0.02))
        self.check(s, hand_chain(hand_case_rows()), (20000.0, 21000.0, 400.0, 0.0, 2.5, 1, 3))

    def test_a_short(self):
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=-1.0, stop=from_entry(-0.06))
        # stop 21,200 in Z26, 21,412 in H27: hit on the roll's bar
        rows = hand_case_rows()
        rows[4] = two(flat(21000), (21210, 21500, 21210, 21210))
        self.check(s, hand_chain(rows), (21200.0, 20000.0, 1200.0, -1.0, 0.0, FILL, 1))

    def test_a_limit_filled_on_the_rolls_bar(self):
        # a limit at 21,000 waits across the roll as 21,210 and its stop, 20,000, as 20,200: the trade is all in H27. The
        # stop read at the roll bar's close, 20,250, then closes it
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where((close >= 21000) & (close < 21100), 1.0, 0.0), entry_type=limit(close),
                          stop=close - 1000.0)
        rows = hand_case_rows()
        rows[4] = two(flat(21100), (21300, 21300, 21210, 21250))
        rows[5] = two(flat(20000), (20250, 20250, 20100, 20200))
        res = self.check(s, hand_chain(rows), (20250.0, 21250.0, 1010.0, -960.0 / 1010.0, 40.0 / 1010.0, 5, FILL))
        self.assertEqual(res.trades["entry_price"].iloc[0], 21210.0)

    def test_a_market_entry_on_the_rolls_bar(self):
        # the stop read at the decision's close, 20,000 in Z26, is 20,200 in H27: 1,010 from the fill at 21,210
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 21000, 1.0, 0.0), stop=close - 1000.0)
        rows = hand_case_rows()
        rows[5] = two(flat(21000), flat(20210))
        self.check(s, hand_chain(rows), (20210.0, 21210.0, 1010.0, -1000.0 / 1010.0, 0.0, 5, FILL))

    def test_rolls_on_two_bars_running(self):
        # 100 in Z26 is 110 in H27 and 121 in M27; the stop, 90, is 99 and 108.75 (108.9 down to the grid)
        rows = [(0, flat(100)), (0, (100, 104, 98, 100)), (1, (110, 111, 107.25, 110), 1.1, 100),
                (2, (121, 125, 117.75, 121), 1.1, 110), (2, (120, 120, 100, 105)), (2, flat(105))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.1))
        self.check(s, log(rows), (108.75 / 1.21, 104.0, 10.0, (108.75 / 1.21 - 100) / 10.0, .4, 4, 1))

    def test_a_roll_and_an_exit_at_the_next_rolls_open(self):
        rows = [(0, flat(100)), (0, (100, 104, 98, 100)), (1, (110, 111, 107.25, 108), 1.1, 100),
                (2, (200, 210, 190, 200), 1.1, 121), (2, flat(200))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 100, 1.0, 0.0), exit=close == 108)
        self.check(s, log(rows), (107.25 / 1.1, 110.0, nan, nan, nan, 2, 3))

    def test_no_factor(self):
        # the old contract at -10, the new one at 5: no ratio. The gap, 15, isn't a move of the trade's
        rows = [(0, flat(-8)), (0, (-8, -6, -11, -10)), (1, (5, 8, 3, 6), nan, -10), (1, (6, 12, 1, 4)), (1, flat(4)),
                (1, flat(4))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == -8, 1.0, 0.0), exit=close == 4)
        res = self.check(s, log(rows), (-14.0, -3.0, nan, nan, nan, 3, 3))
        self.assertEqual(res.trades["pnl"].iloc[0], 20.0 * ((-10.0 - -8.0) + (4.0 - 5.0)))

    def test_no_factor_then_a_factor(self):
        # -10 to 5 with no factor, then 5 to 6 at 1.2: 12 in the third is 10 in the second, and -5 in the first
        rows = [(0, flat(-8)), (0, flat(-8, -10)), (1, flat(5), nan, -10), (2, (6, 12, 6, 6), 1.2, 5), (2, flat(4)),
                (2, flat(4))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == -8, 1.0, 0.0), exit=close == 4)
        self.check(s, log(rows), (4 / 1.2 - 15.0, -5.0, nan, nan, nan, 4, 3))

    def test_a_factor_and_prices_below_zero(self):
        rows = [(0, flat(4)), (0, flat(4, 2)), (1, (2.5, 2.5, -5, -5), 1.25, 2), (1, flat(-5)), (1, flat(-5))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 4, 1.0, 0.0), exit=close == -5)
        self.check(s, log(rows), (-4.0, 4.0, nan, nan, nan, 2, 1))

    def test_no_factor_and_a_stop(self):
        # a stop at 2 stays at 2 with no factor. It is hit in the new contract, 8 below its open: 3 below 0 in the old
        rows = [(0, flat(5)), (0, flat(5)), (1, (10, 10, 1, 3), nan, 5), (1, flat(3))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 5, 1.0, 0.0), stop=from_entry(-0.6))
        res = self.check(s, log(rows), (-3.0, 5.0, 3.0, -8.0 / 3.0, 0.0, 2, 1))
        self.assertEqual(res.trades["pnl"].iloc[0], 20.0 * (2.0 - 10.0))

    def test_a_roll_on_a_row_without_all_its_prices(self):
        # H27 has an open alone: both legs trade there, and the stop is hit on the next bar
        rows = [(0, flat(100)), (0, (100, 104, 98, 100)), (1, (110, nan, nan, nan), 1.1, 105), (1, (108, 108, 90, 95)),
                (1, flat(95))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 100, 1.0, 0.0), stop=from_entry(-0.1))
        self.check(s, log(rows), (90.0, 105.0, 10.0, -1.0, .5, 3, 2))

    def test_a_waiting_stop_entry_rolled_on_such_a_row(self):
        # a buy stop at 120 rolls to 132 on a row with an open alone, and fills on the next: this relies on that row's
        # `entry_stop` being the level after the roll (`tests/test_roll_row_levels.py`)
        rows = [(0, flat(100)), (1, (110, nan, nan, nan), 1.1, 100), (1, (111, 135, 111, 130)), (1, flat(130)),
                (1, flat(130))]

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 100, 1.0, 0.0), entry_type=weir.stop(close + 20.0), exit=close == 130)
        self.check(s, log(rows), (130.0, 135.0, nan, nan, nan, 2, 2))

    def test_a_reversal_on_such_a_row(self):
        # Z26 closes at its open and H27 is sold at its own, the row's only prices: no path between
        rows = [(0, flat(100)), (0, flat(100, 104)), (1, (110, nan, nan, nan), 1.1, 105), (1, (112, 115, 105, 100)),
                (1, flat(100)), (1, flat(100))]
        rows[3] = (1, (112, 115, 100, 100))

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def s(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close == 104, -1.0, where(close == 100, 1.0, 0.0)), when_in_position="reverse")
        self.check(s, log(rows), (100.0, 105.0, nan, nan, nan, 1, 2))
        self.check(s, log(rows), (115.0, 100.0, nan, nan, nan, 3, 3), trade=1)

    def test_an_exit_and_an_entry_at_a_roll(self):
        # stopped at Z26's open, 19,500, and a limit fills in H27 on the same bar
        self.check(buyer(), hand_chain(roll_rows()), (19500.0, 21000.0, 410.0, -1000 / 410.0, 500 / 410.0, FILL, 3))
        # the new position's own stop is hit on that bar too: no column has that exit, so its extremes aren't known
        both, data = buyer(exits_on_fill_bar=True), hand_chain(roll_rows())
        self.check(both, data, (19500.0, 21000.0, 410.0, -1000 / 410.0, 500 / 410.0, FILL, 3))
        res = self.check(both, data, (nan, nan, 420.0, nan, nan, FILL, FILL), trade=1)
        self.assertEqual(res.excursion_summary(res.futures.frame)["trades"].tolist(), [2, 0, 2])

    def test_a_chain_is_refused_and_the_error_says_what_to_pass(self):
        chain = hand_chain(hand_case_rows())
        res = quiet(long_from_entry().backtest, chain)
        with self.assertRaisesRegex(TypeError, r"pass `res\.futures\.frame`"):
            res.excursions(chain)

    def test_the_old_contracts_open_must_be_the_results(self):
        res = quiet(long_from_entry().backtest, hand_chain(hand_case_rows(fill_old=19500.0)))
        other = res.futures.frame.copy()
        other.loc[other.index[FILL], "_roll_old_open"] = 19400.0
        with self.assertRaisesRegex(ValueError, "doesn't match the result"):
            res.excursions(other)

    def test_without_a_roll_nothing_changes(self):
        # a futures strategy's trades that no roll falls in, against the same strategy on plain bars
        rows = [(0, b) for b in ((100, 101, 99, 100), (100, 104, 98, 103), (103, 106, 95, 96), (96, 97, 88, 90),
                                 (90, 92, 89, 91), (91, 99, 91, 98), (98, 98, 90, 91), (91, 91, 91, 91))]
        data = log(rows)

        def rules(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.05), target=from_entry(0.03))
        a = strategy(futures=nq(), size=contracts(1), capital=100_000)(rules)
        b = strategy(size=contracts(1, point_value=20.0), capital=100_000)(rules)
        ra, rb = quiet(a.backtest, data), quiet(b.backtest, data[["open", "high", "low", "close"]])
        x, y = ra.excursions(ra.futures.frame), rb.excursions(data[["open", "high", "low", "close"]])
        self.assertGreater(len(x), 1)
        pd.testing.assert_frame_equal(x, y, check_exact=True)


# --- random chains -----------------------------------------------------------------------------------------------------
def gapped_chain(seed, base):
    """Hourly bars of 3 to 5 contracts, some missing, moved to start near ``base``; at each roll's fill the two contracts
    open away from their last closes, and sometimes the new one lacks a high or a close."""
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
        t, gap, u = run.frame.index[i], float(rng.choice([0, -8, 8, -40, 40, -150, 150])), rng.random()
        for c in (k[i - 1], k[i]):
            df.loc[(df["t"] == t) & (df["contract"] == run.names[c]), prices] += gap
        if u < .3:
            df.loc[(df["t"] == t) & (df["contract"] == run.names[k[i]]), "high" if u < .1 else "close"] = nan
    return wf.Chain(df, tb)


def drawn(seed):
    rng = np.random.default_rng(500 + seed)
    kind = ["hold", "reverse", "stop", "limit", "hold"][seed % 5]
    k, d = int(rng.integers(3, 15)), float(rng.choice([5.0, 10.0, 30.0]))
    kw = {"size": contracts(1), "capital": 1_000_000,
          "costs": Costs(commission_per_unit=2.5, slippage_ticks=int(rng.integers(0, 3)))}
    if seed % 3 == 0:
        kw.update(capital=float(rng.choice([21_000, 30_000])),
                  margin=Margin.per_contract(initial=20_000.0, maintenance=[19_000.0, 12_000.0][seed % 2]))
    elif seed % 3 == 1:
        kw.update(bar="1h", account_rules=AccountRules(calendar=CME, daily_loss=DailyLoss([400.0, 1500.0][seed % 2])))
    if seed % 5 == 1:
        kw.update(roll_costs=Costs(slippage_ticks=2), roll_fill="spread")

    @strategy(futures=nq(), **kw)
    def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        if kind == "hold":
            return Orders(entry=[1.0, -1.0][seed % 2], stop=from_entry(-0.02) if seed % 4 < 2 else None)
        up = adjusted(close) > ema(adjusted(close), k)
        if kind == "reverse":
            return Orders(entry=where(up, 1.0, -1.0), when_in_position="reverse", stop=where(up, close - d, close + d))
        how = limit(close - 2.0) if kind == "limit" else weir.stop(close + 2.0)
        return Orders(entry=where(up, 1.0, 0.0), entry_type=how, stop=close - d, target=close + 2 * d,
                      exit=adjusted(close) < ema(adjusted(close), 3 * k), exits_on_fill_bar=bool(seed % 2))
    return s


class RandomChains(unittest.TestCase):
    def bounds(self, res, chain):
        """Per trade that a roll falls in: the row, and the least and the most its extremes can be, from each contract's
        own bars: every price surely held, and those of the bars it entered and left on, which it held in part."""
        fr, old = res.futures.frame, res.bars["roll_old_price"].to_numpy()
        k, r = fr["_contract"].to_numpy().astype(int), fr["_roll"].to_numpy()
        times = np.asarray(to_us(fr.index, "t"), dtype=float)
        bars = {(float(chain.times[i]), int(chain.k[j])): [float(chain.values[c][j]) for c in ("open", "high", "low", "close")]
                for i in range(len(chain)) for j in range(chain.starts[i], chain.starts[i + 1])}
        for n, tr in enumerate(res.trades.itertuples()):
            e, x = tr.entry_bar, tr.exit_bar
            if x == e or (k[e:x + 1] == k[e]).all():
                continue
            def back(p):
                return p
            sure, part = [], [p for p in bars[times[e], k[e]] if p == p]
            for t in range(e + 1, x + 1):
                before, now = bars.get((times[t], k[t - 1])), bars.get((times[t], k[t]))
                if k[t] != k[t - 1] and before is not None:
                    sure.append(back(before[0]))
                if not np.isnan(old[t]):
                    gap, f = now[0] - before[0], back
                    if np.isnan(r[t]):
                        def back(p, f=f, gap=gap):
                            return f(p - gap)
                    else:
                        def back(p, f=f, q=r[t]):
                            return f(p / q)
                    sure.append(back(now[0]))
                elif k[t] != k[t - 1]:
                    break  # closed in the old contract
                if now is not None:
                    whole = [back(p) for p in now if p == p]
                    (sure if t < x and len(whole) == 4 else part).extend(whole if t == x or len(whole) == 4 else [])
            yield n, min(sure), max(sure), min(sure + part), max(sure + part)

    def test_against_each_contracts_own_bars(self):
        across = none = stopped = 0
        for seed in range(160):
            chain = gapped_chain(seed, [20000.0, 30.0, 0.0, -15.0][seed // 4 % 4])
            res = quiet(drawn(seed).backtest, chain, engine=ENGINES[seed % len(ENGINES)])
            if not len(res.trades):
                continue
            x = quiet(res.excursions, res.futures.frame)
            unknown = (res.trades["reason"] == "unknown").to_numpy()  # an exit no column shows: no extremes
            np.testing.assert_array_equal(x["mae"].isna(), unknown)
            np.testing.assert_array_equal(x["mfe"].isna(), unknown)
            fill, side = x["fill_price"].to_numpy(), x["side"].to_numpy()
            low, high = (np.where(side > 0, x[a], x[b]) for a, b in (("mae", "mfe"), ("mfe", "mae")))
            rolled = res.bars["roll_old_price"].notna().to_numpy()
            none += int((rolled & res.futures.frame["_roll"].isna().to_numpy()).sum())
            for n, a, b, lo, hi in self.bounds(res, chain):
                across += 1
                stopped += res.trades["reason"].iloc[n] in ("stop", "target", "liquidation", "account")
                eps, msg = 1e-7 * (1.0 + abs(a) + abs(b)), (seed, n)
                self.assertTrue(min(lo, fill[n]) - eps <= low[n] <= min(a, fill[n]) + eps, (msg, lo, low[n], a))
                self.assertTrue(max(b, fill[n]) - eps <= high[n] <= max(hi, fill[n]) + eps, (msg, b, high[n], hi))
        self.assertGreater(min(across, none, stopped), 15, (across, none, stopped))

    def test_the_engines_and_the_live_log_agree(self):
        for seed in range(0, 40, 5):
            chain, s = gapped_chain(seed, 20000.0), drawn(seed)
            results = [quiet(s.backtest, chain, engine=e) for e in ENGINES]
            live, _ = quiet(feed_live, s, chain)
            results.append(quiet(s.backtest, live.log))
            tables = [quiet(r.excursions, r.futures.frame) for r in results]
            for t in tables[1:]:
                pd.testing.assert_frame_equal(t, tables[0], check_exact=True)


if __name__ == "__main__":
    unittest.main()
