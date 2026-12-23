"""The portfolio broker's phase 3 (design 0015, D8; LUC-46): whole lots, a
minimum order size (``min_notional``) and open and close on a tick grid.

* **Lots read as exact decimals** (``engine_py.lot_scale``) against Python's
  shortest spelling, and the rounding toward zero (``engine_py.lot_units``)
  against an exact ``Fraction`` floor with 0002 §4.4's snap.
* **Invariants** on random portfolios with lots (per instrument, an input
  column, or a constant), a minimum notional and half of them on a tick grid,
  by independent code: every position and every rebalance fill is a whole
  number of lots; every non-forced fill is at least ``min_notional`` at the
  close its order was sized at; fills on the grid; and phase 1's invariants
  (the account in ``Fraction``s and bit for bit against a lane-order sum with
  0002 §4.4's money, cash and units replayed from the fills, the cash floor).
* **Hand cases:** a target rounded to zero, rounding toward zero for longs and
  shorts, an order below the minimum kept back while a delisting close below
  it still trades, a scaled buy rounded to its lot and one dropped below the
  minimum, ticked money to the cent.
* **The planted bug** "lots rounded to the nearest" (patched over
  ``engine_py.lot_units``), caught by the cash invariant.
* **Rust == Python**, bit for bit, on every random case and on one instrument;
  batch == an independent row schedule, and Rust's live panel == its batch.
* **Live == backtest** for portfolios with lots (the Assembler with late
  ticks, on both engines), and **the replay matcher** of §8 written again
  from §4 alone, now with lots and the minimum notional, reproducing every
  expected fill bit for bit.
"""

import dataclasses
import math
import os
import sys
import unittest
import warnings
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_portfolio import (hand_panel, invariants, lane, lane_order_sum, random_panel,  # noqa: E402
                            row_schedule_mismatch, run_captured, same)
from test_portfolio_live import (ENGINES, check_live, feed, first_universe, replay as replay_fractional,  # noqa: E402
                                 sections, snapshot_mismatch, _Sum)
from weir import (Bool, Costs, Price, Ratio, Time, Volume, WeirWarning, Weights, cs_count, cs_rank,  # noqa: E402
                  cs_top, cs_zscore, engine_py, isnan, lag, portfolio, where)

NAN = float("nan")
N_RANDOM = int(os.environ.get("WEIR_LOT_PORTFOLIOS", "40"))
HAS_RUST = weir.engine() == "rust"
LOTS = (0.001, 0.01, 0.1, 0.25, 0.5, 1.0, 5.0, 0.0)  # 0: fractional units
TICK = Fraction(1, 100)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


# --- the lot arithmetic, written again ------------------------------------------------------
def snap_toward_zero(u: float, lot: Fraction, nearest=False) -> float:
    """0002 §4.4's snap with the lot as the tick, then toward zero, from the
    design's text: y = (u * q) / p (two roundings); a y within min(|n| 2^-36,
    2^-4) of the nearest integer n is n; else floor for a positive y, ceil for
    a negative one. The units are n * lot, rounded once."""
    p, q = lot.numerator, lot.denominator
    y = (u * q) / p
    n = math.floor(y + 0.5) if y - math.floor(y) != 0.5 else math.floor(y) + 1
    if not nearest and abs(y - n) > min(abs(n) * 2.0 ** -36, 2.0 ** -4):
        n = math.floor(y) if y > 0 else math.ceil(y)
    return float(Fraction(n) * lot)


def whole_lots(x: float, lot: float) -> bool:
    if lot == 0.0 or math.isnan(lot) or x == 0.0:
        return True
    k = Fraction(x) / Fraction(repr(float(lot)))
    return abs(k - round(k)) <= Fraction(1, 2 ** 30) * max(1, abs(k))


class LotArithmetic(unittest.TestCase):
    def test_lots_read_as_their_shortest_decimal(self):
        rng = np.random.default_rng(3)
        lots = [1e-5, 1e-8, 0.001, 0.01, 0.1, 0.25, 0.5, 1.0, 5.0, 100.0, 0.3, 0.07, 1e-15, 123.456, 2.0 ** 52]
        lots += [float(f"{m}e{e}") for m, e in zip(rng.integers(1, 10 ** 6, 200), rng.integers(-12, 3, 200))]
        for lot in lots:
            want = Fraction(repr(float(lot)))
            p, q = engine_py.lot_scale(lot)
            with self.subTest(lot=lot):
                self.assertEqual(Fraction(p, q), want)
                self.assertEqual(math.gcd(p, q), 1)
        for bad in (0.0, -0.01, math.inf, NAN, 1 / 3, 2.0 ** 60, 1e-16, 0.1 + 0.2):
            self.assertIsNone(engine_py.lot_scale(bad), bad)

    def test_rounding_toward_zero_with_the_snap(self):
        rng = np.random.default_rng(5)
        for _ in range(4000):
            lot = float(rng.choice([0.001, 0.01, 0.1, 0.25, 1.0, 5.0, 0.3, 1e-5]))
            u = float(rng.normal(0, 1)) * 10.0 ** float(rng.integers(-2, 4))
            if rng.random() < 0.3:  # float noise around a whole number of lots
                exact = Fraction(int(rng.integers(-500, 500))) * Fraction(repr(float(lot)))
                u = float(exact) * (1 + float(rng.normal(0, 1e-14)))
            got = engine_py.lot_units(u, lot)
            want = snap_toward_zero(u, Fraction(repr(float(lot)))) if u != 0.0 else u
            self.assertEqual(got, want, (u, lot))
            self.assertLessEqual(abs(got), abs(u) * (1 + 2 ** -30))  # toward zero, up to the snap
            self.assertTrue(whole_lots(got, lot))
        self.assertEqual(engine_py.lot_units(0.30000000000000004, 0.1), 0.3)  # float noise snaps
        self.assertEqual(engine_py.lot_units(0.29999999, 0.1), 0.2)          # a real shortfall doesn't
        self.assertEqual(engine_py.lot_units(-7.9, 5.0), -5.0)               # toward zero for a short
        self.assertEqual(engine_py.lot_units(2.5, NAN), 2.5)                 # NaN or 0: fractional
        self.assertEqual(engine_py.lot_units(2.5, 0.0), 2.5)
        self.assertTrue(math.isnan(engine_py.lot_units(2.5, -1.0)))          # no order
        self.assertTrue(math.isnan(engine_py.lot_units(1e300, 0.01)))        # more than 2^53 lots


# --- random portfolios with lots --------------------------------------------------------------
def lot_panel(seed: int, ticked: bool) -> pd.DataFrame:
    df = random_panel(seed)
    rng = np.random.default_rng(seed + 101)
    insts = df.index.get_level_values(1)
    times = df.index.get_level_values(0)
    per = {i: float(rng.choice(LOTS)) for i in insts.unique()}
    # some instruments' lots get finer from a random time on (a divisor, so positions stay whole lots);
    # lots that get coarser are a hand case
    cut = {i: times.unique()[int(rng.integers(0, times.nunique()))] for i in insts.unique()}
    finer = {i: float(Fraction(repr(per[i])) / int(rng.choice([2, 5, 10]))) if rng.random() < 0.4 else per[i]
             for i in insts.unique()}
    df["lot"] = [finer[i] if t >= cut[i] else per[i] for t, i in zip(times, insts)]
    if ticked:
        df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
    return df


def lot_portfolio(seed: int, ticked: bool | None = None, **override):
    rng = np.random.default_rng(seed + 202)
    ticked = bool(seed % 2) if ticked is None else ticked
    wk = ["top", "z", "const", "rank", "ew"][seed % 5]
    rk = ["always", "flag", "up"][int(rng.integers(3))]
    k = int(rng.integers(1, 4))
    lot_kind = ["input", "input", "const", "none"][int(rng.integers(4))]
    const_lot = float(rng.choice([0.01, 0.5, 2.0]))
    long_only = bool(rng.random() < 0.6)
    capital = float(rng.choice([1_000.0, 100_000.0]))
    costs = dict(commission_pct=float(rng.choice([0.0, 0.1, 1.0])),
                 commission_per_order=float(rng.choice([0.0, 0.5])))
    if ticked:
        costs["slippage_ticks"] = int(rng.choice([0, 1, 3]))
    else:
        costs["slippage"] = float(rng.choice([0.0, 0.05]))
    kw = dict(fills=str(rng.choice(["tradingview", "close"])), long_only=long_only,
              max_gross=float(rng.choice([1.0, 1.5])), cash_buffer=float(rng.choice([0.0, 0.01])),
              cost_basis=str(rng.choice(["solve", "pre_trade"])),
              absent="hold" if rng.random() < 0.85 else "last_close",
              min_notional=float(rng.choice([0.0, 5.0, 50.0, 500.0])) * capital / 1000.0,
              costs=Costs(**costs), capital=capital)
    kw.update(override)
    P = Price(tick=0.01) if ticked else Price

    @portfolio(name=f"lots{seed}", **kw)
    def lots_pf(t: Time, open: P, close: P, x: Ratio, flag: Bool, lot: Volume) -> Weights:
        if wk == "top":
            w = where(cs_top(close / lag(close, 3), k), 1.0, 0.0) / float(k)
        elif wk == "z":
            w = cs_zscore(x) * 0.4
        elif wk == "const":
            w = where(isnan(lag(close, 1)), NAN, 0.6)
        elif wk == "rank":
            w = cs_rank(x, pct=True) - 0.3
        else:
            w = 1.0 / cs_count(close)
        reb = {"always": True, "flag": flag, "up": close > lag(close, 1)}[rk]
        return Weights(w, rebalance=reb, lot={"input": lot, "const": const_lot, "none": None}[lot_kind])

    lots_pf._lot_kind, lots_pf._const_lot, lots_pf._ticked = lot_kind, const_lot, ticked
    return lots_pf


def lots_of(pf, df) -> np.ndarray:
    """Each long row's lot, as the portfolio reads it (0: fractional)."""
    if pf._lot_kind == "input":
        return df["lot"].to_numpy(dtype=float)
    return np.full(len(df), pf._const_lot if pf._lot_kind == "const" else 0.0)


def money(u: float, m: float, ticked: bool) -> float:
    """0002 §4.4: ``(u * (n * p)) / q`` for a price of n ticks, rounded once per step."""
    if not ticked:
        return u * m
    n = round(Fraction(m) / TICK)
    return (u * (n * TICK.numerator)) / TICK.denominator


def lot_invariants(pf, df, res) -> str | None:
    """Phase 3's invariants (§8) from the outputs and fills alone; None if all hold."""
    if not pf._ticked:
        problem = invariants(pf, df, res)  # phase 1's, unchanged
        if problem:
            return problem
    b = res.bars
    cols = {c: b[c].to_numpy() for c in b.columns}
    t, lane_ = res._t, res._lane
    lots = lots_of(pf, df.loc[b.index]) if not df.index.equals(b.index) else lots_of(pf, df)
    lot_of = {}  # lane -> its lot (constant per instrument in these panels)
    for r in range(len(b)):
        lot_of[lane_[r]] = lots[r]
    # every position is a whole number of lots. Not with absent="last_close" (a backtest-only parity
    # switch): a lane with no bar at a fill trades at its mark there, and its lot, an arg of a row it
    # doesn't have, isn't read, so a scaled buy of it isn't rounded.
    whole = pf.absent == "hold"
    for r in range(len(b) if whole else 0):
        if not whole_lots(cols["units"][r], lots[r]):
            return f"row {t[r]} lane {lane_[r]}: units {cols['units'][r]} is not a whole number of lots of {lots[r]}"
    # the previous mark of each (lane, row): the close an order filled at this row's open was sized at
    order = np.lexsort((t, lane_))
    prev_mark = np.full(len(b), NAN)
    last = {}
    for r in order:
        prev_mark[r] = last.get(lane_[r], NAN)
        if not math.isnan(cols["mark"][r]):
            last[lane_[r]] = cols["mark"][r]
    at_close = pf.fills == "close"
    for r in range(len(b)):
        q = cols["fill_qty"][r]
        if math.isnan(q) or cols["fill_reason"][r] != engine_py.FILL_REBALANCE:
            continue
        if whole and not whole_lots(q, lot_of[lane_[r]]):
            return f"row {t[r]} lane {lane_[r]}: a fill of {q} is not a whole number of lots of {lot_of[lane_[r]]}"
        ref = cols["mark"][r] if at_close else prev_mark[r]
        if pf.min_notional > 0.0 and abs(money(q, ref, pf._ticked)) < pf.min_notional * (1 - 1e-12):
            return f"row {t[r]} lane {lane_[r]}: a fill of {q} at {ref} is below min_notional {pf.min_notional}"
        if pf._ticked:
            for px in (cols["fill_price"][r], cols["mark"][r]):
                if Fraction(px) / TICK != round(Fraction(px) / TICK) and float(round(Fraction(px) / TICK) * TICK) != px:
                    return f"row {t[r]}: price {px} is off the tick grid"
    if pf._ticked and pf.absent == "hold":  # the account, bit for bit, with 0002 §4.4's money
        units, marks = {}, {}
        rows_by_t = np.lexsort((lane_, t))
        for k, r in enumerate(rows_by_t):
            units[lane_[r]], marks[lane_[r]] = cols["units"][r], cols["mark"][r]
            if k + 1 < len(rows_by_t) and t[rows_by_t[k + 1]] == t[r]:
                continue  # the account after the row's last present lane
            oracle = lane_order_sum([cols["cash"][r]] + [money(units[j], marks[j], True) for j in sorted(units)
                                                          if units[j] != 0.0])
            if oracle != cols["equity"][r]:
                return f"row {t[r]}: equity {cols['equity'][r]} but the lane-order sum is {oracle}"
        cash_account = pf.long_only and pf.max_gross <= 1.0
        if cash_account and np.nanmin(cols["cash"] + 1e-12 * np.abs(cols["equity"])) < 0.0:
            return "a cash account's cash went below zero"
    return None


CASES = [(seed, lot_portfolio(seed), None) for seed in range(N_RANDOM)]
CASES = [(seed, pf, lot_panel(seed, pf._ticked)) for seed, pf, _ in CASES]


# The same portfolios as cash accounts (long only, max_gross 1) with no buffer. Without a per-order
# commission: a sell whose proceeds are below that commission takes such an account below zero (phase 1's
# rule, not lots'; a minimum notional is what keeps those sells out).
CASH_CASES = [(seed, lot_portfolio(seed, long_only=True, max_gross=1.0, cash_buffer=0.0,
                                   costs=dataclasses.replace(pf.costs, commission_per_order=0.0)), df)
              for seed, pf, df in CASES]


class RandomLotPortfolios(unittest.TestCase):
    def test_invariants(self):
        for seed, pf, df in CASES + CASH_CASES:
            with self.subTest(seed=seed, ticked=pf._ticked):
                res = quiet(pf.backtest, df, engine="python")
                self.assertIsNone(lot_invariants(pf, df, res))

    def test_the_cases_round_and_skip(self):
        """The random cases exercise what they claim: lots that change orders,
        orders dropped below the minimum, ticked fills."""
        rounded = dropped = ticked = 0
        for seed, pf, df in CASES:
            res = quiet(pf.backtest, df, engine="python")
            if pf._lot_kind != "none" and len(res.fills):
                rounded += 1
            if pf.min_notional > 0:
                base = lot_portfolio(seed, min_notional=0.0)
                dropped += len(quiet(base.backtest, df, engine="python").fills) > len(res.fills)
            ticked += pf._ticked and len(res.fills) > 0
        self.assertGreater(rounded, 10)
        self.assertGreater(dropped, 3)
        self.assertGreater(ticked, 5)

    def test_batch_equals_row_schedule(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                _, cap = run_captured(pf, df)
                self.assertIsNone(row_schedule_mismatch(pf, cap))


@unittest.skipUnless(HAS_RUST, "Rust engine not built")
class RustEqualsPython(unittest.TestCase):
    def test_random_portfolios(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed, ticked=pf._ticked):
                a = quiet(pf.backtest, df, engine="python")
                b = quiet(pf.backtest, df, engine="rust")
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))

    def test_cash_accounts_with_no_buffer(self):
        """The cases whose buys are scaled for cash shortfalls, then rounded to lots."""
        shortfalls = 0
        for seed, pf, df in CASH_CASES:
            with self.subTest(seed=seed, ticked=pf._ticked):
                a = quiet(pf.backtest, df, engine="python")
                b = quiet(pf.backtest, df, engine="rust")
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
                shortfalls += a.counts["shortfalls"]
        self.assertGreater(shortfalls, 20)

    def test_one_instrument(self):
        for seed, pf, df in CASES[:16]:
            inst = df.index.get_level_values(1)[0]
            one = df.xs(inst, level=1).assign(_delist=0.0)
            with self.subTest(seed=seed):
                a = quiet(pf.backtest, one, engine="python")
                b = quiet(pf.backtest, one, engine="rust")
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))

    def test_rust_live_panel_equals_the_batch_schedule(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                _, cap = run_captured(pf, df)
                self.assertIsNone(row_schedule_mismatch(pf, cap, pf._program(weir.engine_rust).panel_stream()))

    def test_saved_files_run_the_same(self):
        """A saved portfolio with lots is IR 9, on a tick grid IR 11, with ``absent="hold"`` IR 27; Rust loads
        the file and gives the bits Python's engine gives."""
        import tempfile
        for seed, pf, df in CASES[:6]:
            text = pf.saved_ir() if not _has_calendar(pf) else None
            if text is None:
                continue
            self.assertTrue(text.startswith(f"weir-ir {27 if pf.absent == 'hold' else 11 if pf._ticked else 9}\n"), seed)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "p.weir-ir")
                pf.save(path)
                self.assertEqual(open(path).read(), text)


def _has_calendar(pf) -> bool:
    try:
        pf.saved_ir()
        return False
    except weir.WeirError:
        return True


# --- hand cases --------------------------------------------------------------------------------
def lot_hand(lot=None, **kw):
    kw.setdefault("capital", 1000.0)
    kw.setdefault("cash_buffer", 0.0)

    @portfolio(**kw)
    def hand(open: Price, close: Price, w: Ratio, flag: Bool, lot: Volume) -> Weights:
        return Weights(w, rebalance=flag, lot=lot)

    return hand


def lot_rows(rows, lots) -> pd.DataFrame:
    """``lots``: {instrument: lot}, or a function of (day, instrument) for lots that change."""
    df = hand_panel(rows)
    lot_of = lots if callable(lots) else (lambda day, inst: lots[inst])
    df["lot"] = [lot_of(r[0], r[1]) for r in rows]
    return df


class HandCases(unittest.TestCase):
    def test_a_target_rounded_to_zero(self):
        """A 4% weight of 1,000 at 100 is 0.4 units: below a lot of 1, so no order."""
        df = lot_rows([(0, "A", 100.0, 100.0, 0.04, 1.0), (0, "B", 10.0, 10.0, 0.5, 1.0),
                       (1, "A", 100.0, 100.0, 0.04, 0.0), (1, "B", 10.0, 10.0, 0.5, 0.0)], {"A": 1.0, "B": 1.0})
        res = quiet(lot_hand().backtest, df)
        self.assertEqual(lane(res, "A", "order")[0], 0.0)
        self.assertEqual(lane(res, "A", "target")[0], 0.04)
        self.assertEqual(lane(res, "B", "order")[0], 50.0)
        self.assertEqual(list(res.fills["instrument"]), ["B"])

    def test_toward_zero_for_longs_and_shorts(self):
        """Long: buys less (2.7 -> 2 lots), then sells more (to 1.35 -> 1). Short:
        -2.7 -> -2 lots, then covers more (to -1.35 -> -1). Lots of 1."""
        rows = [(0, "L", 100.0, 100.0, 0.27, 1.0), (0, "S", 100.0, 100.0, -0.27, 1.0),
                (1, "L", 100.0, 100.0, 0.135, 1.0), (1, "S", 100.0, 100.0, -0.135, 1.0),
                (2, "L", 100.0, 100.0, 0.0, 0.0), (2, "S", 100.0, 100.0, 0.0, 0.0)]
        res = quiet(lot_hand(long_only=False, max_gross=1.0).backtest, lot_rows(rows, {"L": 1.0, "S": 1.0}))
        self.assertEqual(list(lane(res, "L", "units")), [0.0, 2.0, 1.0])
        self.assertEqual(list(lane(res, "S", "units")), [0.0, -2.0, -1.0])

    def test_min_notional_skips_an_order_but_not_a_delisting(self):
        """An order of 40 below min_notional=50 is dropped (the lane keeps its
        units); the delisting close of a 40 position still trades."""
        rows = [(0, "A", 10.0, 10.0, 0.4, 1.0), (0, "B", 10.0, 10.0, 0.4, 1.0),
                (1, "A", 10.0, 10.0, 0.44, 1.0), (1, "B", 10.0, 10.0, 0.4, 0.0),
                (2, "A", 10.0, 10.0, 0.44, 0.0), (2, "B", 10.0, 10.0, 0.04, 1.0),
                (3, "A", 10.0, 10.0, 0.44, 0.0), (3, "B", 10.0, 10.0, 0.04, 0.0),
                (4, "A", 10.0, 10.0, 0.44, 0.0)]
        res = quiet(lot_hand(min_notional=50.0).backtest, lot_rows(rows, {"A": 0.0, "B": 0.0}))
        self.assertEqual(lane(res, "A", "order")[1], 0.0)  # +4 units, 40 of notional: kept back
        self.assertEqual(lane(res, "A", "units")[2], 40.0)
        self.assertEqual(lane(res, "B", "order")[2], -36.0)  # 360: sent
        b = res["B"]
        self.assertEqual(b["delist_qty"].iloc[-1], -4.0)  # 40 of notional, but a forced close
        self.assertEqual(b["units"].iloc[-1], 0.0)

    def test_a_scaled_buy_is_rounded_to_its_lot_and_checked_again(self):
        """No buffer, an opening gap up: the buys are scaled by one factor, then
        each is rounded toward zero to its lot (A: lots of 1), and B's, below
        the minimum notional at the close it was sized at, is dropped."""
        rows = [(0, "A", 10.0, 10.0, 0.9, 1.0), (0, "B", 10.0, 10.0, 0.1, 1.0),
                (1, "A", 11.0, 11.0, 0.9, 0.0), (1, "B", 11.0, 11.0, 0.1, 0.0)]
        res = quiet(lot_hand(min_notional=95.0).backtest, lot_rows(rows, {"A": 1.0, "B": 0.0}))
        # decided at 10: A 90 units, B 10 units (100 >= 95); at 11 the cash pays for 1000/1100 of them
        self.assertEqual(lane(res, "A", "order")[0], 90.0)
        self.assertEqual(lane(res, "B", "order")[0], 10.0)
        self.assertEqual(res.counts["shortfalls"], 1)
        k = 1000.0 / 1100.0
        self.assertEqual(lane(res, "A", "fill_qty")[1], 81.0)  # 90 k = 81.8 -> 81 lots
        self.assertTrue(math.isnan(lane(res, "B", "fill_qty")[1]))  # 10 k = 9.09 units, 90.9 at 10: < 95
        self.assertGreater(10.0 * k * 10.0, 90.0)
        self.assertGreaterEqual(res.cash.iloc[-1], 0.0)

    def test_a_scaled_buy_rounds_the_position_not_the_order(self):
        """D8 rounds positions. A holds 33 (lots of 1); the lot becomes 2 and the
        target 100, so the order is 67. At an opening gap to 11 the cash pays for
        670/737 of it, 60.9 units: the position 93.9 rounds toward zero to 92
        (a buy of 59), not 33 + 60 = 93, an odd number of lots of 2."""
        rows = [(0, "A", 10.0, 10.0, 0.33, 1.0), (1, "A", 10.0, 10.0, 1.0, 1.0), (2, "A", 11.0, 11.0, 1.0, 0.0)]
        df = lot_rows(rows, lambda day, inst: 1.0 if day == 0 else 2.0)
        for engine in ENGINES:
            res = quiet(lot_hand().backtest, df, engine=engine)
            self.assertEqual(list(lane(res, "A", "units")), [0.0, 33.0, 92.0], engine)
            self.assertEqual(lane(res, "A", "fill_qty")[2], 59.0)
            self.assertEqual(res.counts["shortfalls"], 1)

    def test_a_scaled_buy_takes_the_fill_rows_lot(self):
        """Decided with lots of 1 (100 units), filled where the lot is 4: the cash
        pays for 1000/1100 of it, 90.9 units, rounded to the fill row's lot: 88
        (with the decision's lot it would be 90)."""
        rows = [(0, "A", 10.0, 10.0, 1.0, 1.0), (1, "A", 11.0, 11.0, 1.0, 0.0)]
        df = lot_rows(rows, lambda day, inst: 1.0 if day == 0 else 4.0)
        for engine in ENGINES:
            res = quiet(lot_hand().backtest, df, engine=engine)
            self.assertEqual(lane(res, "A", "order")[0], 100.0)
            self.assertEqual(lane(res, "A", "fill_qty")[1], 88.0, engine)

    def test_a_lot_that_cant_be_applied_warns(self):
        """A lot that isn't a decimal with at most 15 places gives no order, and
        is counted with the fixed-point overflows: the backtest warns, on both
        engines and in both schedules, with the row of the instrument."""
        rows = [(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 10.0, 10.0, 0.5, 1.0),
                (1, "A", 10.0, 10.0, 0.5, 0.0), (1, "B", 10.0, 10.0, 0.5, 0.0)]
        df = lot_rows(rows, {"A": 1.0, "B": 0.1 + 0.2})
        for engine in ENGINES:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = lot_hand().backtest(df, engine=engine)
            msgs = [str(w.message) for w in caught if "overflow" in str(w.message)]
            self.assertEqual(len(msgs), 1, engine)
            self.assertIn("1 result(s) exceeded ±2^53 ticks or lots, or had a lot that isn't a positive decimal", msgs[0])
            self.assertIn("first at row 1", msgs[0])  # B's row at day 0 in the long frame
            self.assertEqual(lane(res, "B", "order")[0], 0.0)
            self.assertEqual(lane(res, "A", "order")[0], 50.0)
            live = lot_hand().live(universe=["A", "B"], engine=engine)
            quiet(feed, live, sections(df))
            self.assertEqual(live.overflowed, 1, engine)

    def test_a_tick_overflow_is_counted_in_both_schedules(self):
        """A pending buy whose fill-row open is (2^53 - 1) / 100 on a 0.01 grid
        with 3 ticks of slippage overflows: NaN, and one overflow counted by the
        backtest and by live, on both engines (the Rust panel backtest used to
        drop it)."""
        P = Price(tick=0.01)

        @portfolio(capital=1000.0, cash_buffer=0.0, costs=Costs(slippage_ticks=3))
        def big(open: P, close: P, w: Ratio, flag: Bool) -> Weights:
            return Weights(w, rebalance=flag)

        top = (2 ** 53 - 1) / 100
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 10.0, 10.0, 0.5, 1.0),
                         (1, "A", top, top, 0.5, 0.0), (1, "B", 10.0, 10.0, 0.5, 0.0)])
        bars = {}
        for engine in ENGINES:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bars[engine] = big.backtest(df, engine=engine).bars.to_numpy()
            msgs = [str(w.message) for w in caught if "overflow" in str(w.message)]
            self.assertEqual(msgs, ["fixed-point overflow: 1 result(s) exceeded ±2^53 ticks (first at row 2)"], engine)
            live = big.live(universe=["A", "B"], engine=engine)
            quiet(feed, live, sections(df))
            self.assertEqual(live.overflowed, 1, engine)
        self.assertTrue(same(bars["python"], bars[ENGINES[-1]]))

    def test_ticked_money(self):
        """On a 0.01 grid with one tick of slippage: the fill is at the open plus
        a cent, and the cash moves by 0002 §4.4's (q * (n * p)) / q."""
        P = Price(tick=0.01)

        @portfolio(capital=1000.0, cash_buffer=0.0, costs=Costs(slippage_ticks=1, commission_pct=0.1))
        def ticked(open: P, close: P, w: Ratio, flag: Bool, lot: Volume) -> Weights:
            return Weights(w, rebalance=flag, lot=lot)

        rows = [(0, "A", 33.33, 33.33, 0.5, 1.0), (1, "A", 33.35, 33.4, 0.5, 0.0)]
        res = quiet(ticked.backtest, lot_rows(rows, {"A": 0.1}))
        f = res.fills.iloc[0]
        self.assertEqual(f.price, 33.36)
        q = f.qty
        self.assertTrue(whole_lots(q, 0.1))
        want = (1000.0 - (q * (3336 * 1)) / 100) - f.cost
        self.assertEqual(res.cash.iloc[-1], want)
        self.assertEqual(f.cost, ((abs(q) * 1.0) * 33.36) * 0.001)


# --- the planted bug: lots rounded to the nearest ------------------------------------------------
def _nearest_lot_units(u, lot):
    if math.isnan(lot) or lot == 0.0 or u == 0.0:
        return u
    s = engine_py.lot_scale(lot)
    return snap_toward_zero(u, Fraction(*s), nearest=True) if s else NAN


class PlantedBugs(unittest.TestCase):
    def test_lots_rounded_to_the_nearest_break_the_cash_invariant(self):
        """A cash account at 1,000 buying at 400 with lots of 1: 2.5 lots. To the
        nearest, 3 (1,200); the shortfall scaling's 2.5 rounds to 3 again, and
        the cash ends at -200, which the cash invariant reports. Toward zero, 2."""
        rows = [(0, "A", 400.0, 400.0, 1.0, 1.0), (1, "A", 400.0, 400.0, 1.0, 0.0)]
        df = lot_rows(rows, {"A": 1.0})
        pf = lot_hand(fills="close")
        pf._lot_kind, pf._ticked = "input", False
        good = quiet(pf.backtest, df, engine="python")
        self.assertIsNone(lot_invariants(pf, df, good))
        self.assertEqual(lane(good, "A", "units")[-1], 2.0)
        with mock.patch.object(engine_py, "lot_units", _nearest_lot_units):
            bad = quiet(pf.backtest, df, engine="python")
            problem = lot_invariants(pf, df, bad)
            print(f"\nplanted 'lots rounded to the nearest': {problem}")
            self.assertIn("a cash account's cash is -200.0", problem)
            # and on the random portfolios as cash accounts with no buffer: caught there by the cash invariant
            found = []
            for seed, rpf, rdf in CASH_CASES:
                p = lot_invariants(rpf, rdf, quiet(rpf.backtest, rdf, engine="python"))
                if p:
                    found.append(p)
            print(f"on {len(CASH_CASES)} random cash accounts: {len(found)} caught, e.g. {found[:1]}")
            self.assertTrue(any("a cash account's cash is" in p for p in found), found)
        for seed, rpf, rdf in CASH_CASES:
            self.assertIsNone(lot_invariants(rpf, rdf, quiet(rpf.backtest, rdf, engine="python")))
        self.assertIsNone(lot_invariants(pf, df, quiet(pf.backtest, df, engine="python")))


# --- live == backtest, and the replay matcher --------------------------------------------------------
LIVE = dict(fills="tradingview", absent="hold")
N_LIVE = int(os.environ.get("WEIR_LIVE_LOT_PORTFOLIOS", "16"))


def live_lot_cases(seeds, ticked=None):
    """Live-eligible portfolios with lots (changing over time on some
    instruments), half of them on a tick grid unless ``ticked`` says."""
    out = []
    for seed in seeds:
        cash = seed % 3 != 0  # most are cash accounts with no buffer: shortfalls scale buys, then lots round them
        tk = bool(seed % 2) if ticked is None else ticked
        pf = lot_portfolio(seed, ticked=tk, **LIVE, **(dict(long_only=True, max_gross=1.0, cash_buffer=0.0)
                                                       if cash else {}))
        out.append((seed, pf, lot_panel(seed, tk)))
    return out


def replay(pf, step, prev, rows, lanes) -> dict:
    """§4.1 with D8, written again: the fractional matcher's sells and buys,
    then the position after every scaled buy rounded toward zero to its lot
    (the lot read from its shortest decimal, 0002 D1, with §4.4's snap; the
    fill row's lot), the buy being the difference, and dropped below the
    minimum notional at the close it was sized at (the previous step's mark)."""
    c = pf.costs
    adv, rate, unit, per_order = c.slippage + c.half_spread, c.commission_pct / 100.0, c.commission_per_unit, \
        c.commission_per_order
    cash = step.account["cash"]
    order = sorted(step.intents, key=lambda i: lanes.index(i))
    fills = {}

    def tradable(inst):
        r = rows.get(inst)
        return r is not None and not math.isnan(r["open"]) and not math.isnan(r["close"])

    def comm(q, px):
        return (abs(q) * px) * rate + abs(q) * unit + per_order

    for inst in order:
        q = step.intents[inst].qty
        if q < 0.0 and tradable(inst):
            px = rows[inst]["open"] - adv
            cm = comm(q, px)
            cash = (cash - q * px) - cm
            fills[inst] = (q, px, cm, step.intents[inst].reason)
    buys = [i for i in order if step.intents[i].qty > 0.0 and tradable(i)]
    k = 1.0
    if buys and pf.long_only and pf.max_gross <= 1.0 and all(step.intents[i].reason == "rebalance" for i in buys):
        need, fixed = _Sum(), _Sum()
        for inst in buys:
            q, px = step.intents[inst].qty, rows[inst]["open"] + adv
            need.add(q * px + comm(q, px))
            fixed.add(per_order)
        n, f = need.value(), fixed.value()
        if n - cash > 1e-12 * n:
            k = (cash - f) / (n - f) if cash > f else 0.0
    for inst in buys:
        q, px = step.intents[inst].qty, rows[inst]["open"] + adv
        if k != 1.0:
            q = q * k
            lot = {"input": rows[inst]["lot"], "const": pf._const_lot, "none": 0.0}[pf._lot_kind]
            if lot and not math.isnan(lot):  # the position after the buy, toward zero; the order is the difference
                held = prev[inst]["units"]
                q = snap_toward_zero(held + q, Fraction(repr(float(lot)))) - held
            if pf.min_notional > 0.0 and abs(q * prev[inst]["mark"]) < pf.min_notional:
                q = 0.0
        if q > 0.0:
            fills[inst] = (q, px, comm(q, px), step.intents[inst].reason)
    return {i: fills[i] for i in sorted(fills, key=lambda i: lanes.index(i))}


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = live_lot_cases(range(N_LIVE))

    def test_backtest_of_the_log_reproduces_every_step(self):
        for engine in ENGINES:
            for late in (False, True):
                with self.subTest(engine=engine, late=late):
                    self.assertEqual(check_live(self.cases, engine, late=late), [])

    def test_intents_are_whole_lots_above_the_minimum(self):
        n = 0
        for seed, pf, df in self.cases:
            live = pf.live(universe=first_universe(sections(df)), engine=ENGINES[-1])
            for (t, rows), s in zip(sections(df), quiet(feed, live, sections(df))):
                for inst, i in s.intents.items():
                    if i.reason != "rebalance":
                        continue
                    lot = {"input": rows[inst]["lot"], "const": pf._const_lot, "none": 0.0}[pf._lot_kind]
                    self.assertTrue(whole_lots(i.qty, lot), (seed, t, inst, i.qty, lot))
                    self.assertGreaterEqual(abs(i.qty * s.values[inst]["mark"]), pf.min_notional * (1 - 1e-12))
                    n += 1
        self.assertGreater(n, 100)

    def test_snapshots_restore_on_each_engine(self):
        """Saved at random steps and restored on the same engine and on the other:
        every later step and the final state, bit for bit (lots, ticks)."""
        pairs = [(e, e) for e in ENGINES] + ([("python", "rust"), ("rust", "python")] if HAS_RUST else [])
        self.assertEqual(snapshot_mismatch(self.cases, pairs, splits=2), [])

    def test_a_naive_matcher_reproduces_the_expected_fills(self):
        """Plain prices (the matcher doesn't do ticks), the "solve" basis."""
        checked = scaled = 0
        for seed, pf, df in live_lot_cases(range(2 * N_LIVE), ticked=False):
            if pf.cost_basis != "solve":
                continue
            secs = sections(df)
            live = pf.live(universe=first_universe(secs), engine=ENGINES[-1])
            steps = quiet(feed, live, secs)
            for (s, nxt), (_, rows) in zip(zip(steps, steps[1:]), secs[1:]):
                want = {i: (f.qty, f.price, f.cost, f.reason) for i, f in nxt.expected_fills.items()}
                got = replay(pf, s, s.values, rows, live.instruments)
                self.assertEqual({i: tuple(np.float64(x).view(np.uint64) if isinstance(x, float) else x for x in v)
                                  for i, v in got.items()},
                                 {i: tuple(np.float64(x).view(np.uint64) if isinstance(x, float) else x for x in v)
                                  for i, v in want.items()}, f"seed {seed} at {nxt.t}")
                checked += bool(s.intents)
                scaled += nxt.account["shortfalls"] > s.account["shortfalls"]
                if pf._lot_kind == "none" and pf.min_notional == 0.0:  # phase 4's matcher agrees
                    self.assertEqual(got, replay_fractional(pf, s, rows, live.instruments))
        self.assertGreater(checked, 50)
        self.assertGreater(scaled, 3)
        print(f"\nreplay: {checked} steps with intents, {scaled} with a cash shortfall")


if __name__ == "__main__":
    unittest.main()
