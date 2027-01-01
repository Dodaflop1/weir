"""Design 0031, phase 1: real fills against the model's. Simulated and hand-written fills only; no network, no keys."""

import collections
import csv
import importlib
import io
import itertools
import math
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import unittest
import warnings
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, "..", "python")
sys.path.insert(0, PYTHON)
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.reconcile as reconcile_module  # noqa: E402
from reconcile_mutants import mutant  # noqa: E402
from test_paper_run import feature_cases, panel_cases, random_cases  # noqa: E402
from weir import (Bool, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, Weights, from_entry, portfolio,  # noqa: E402
                  strategy, units)
from weir.reconcile import Fills, PrivacyWarning, SimBroker, order_id, read_fills, reconcile  # noqa: E402
from weir.run import Runner  # noqa: E402
from weir.run import program as programs  # noqa: E402

R = reconcile_module
MIN = 60_000_000
_socket = socket.socket


def setUpModule():
    def refuse(*args, **kwargs):
        raise AssertionError("the reconciliation opened a socket")
    socket.socket = refuse


def tearDownModule():
    socket.socket = _socket


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def record(rows):
    """A ``Fills`` from dicts, through the reader's own checks."""
    return Fills._of(rows)


def text(rows, columns=R.FILL_COLUMNS):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([columns, *[[r.get(c, "") for c in columns] for r in rows]])
    return "# weir-fills 1\n" + out.getvalue()


# the corpus, less the programs that can't be reconciled yet (`Refusals`)
REFUSED = {"splits portfolio": "cash in lieu", "scaling": "closes them in parts"}
CASES = [(n, s, df) for n, s, df in random_cases() + panel_cases() + feature_cases()
         if n not in REFUSED and not getattr(s.ir, "scaling", False)]


@strategy(size=units(100), sleeves=3, costs=Costs(slippage=0.01))
def flips(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go, when_in_position="reverse")


@strategy(size=units(100), costs=Costs(slippage=0.01, commission_per_unit=0.005))
def hand(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price, tp: Price) -> Orders:
    return Orders(entry=go, exit=out, stop=sl, target=tp)


def flip_log(sessions=40, bars=8, instruments=("A", "B", "C"), start="2024-01-02 14:30", seed=0):
    """Flat prices per instrument, a reversal decided on every bar."""
    days = pd.date_range(start, periods=sessions, freq="1D", tz="UTC")
    t = [d + pd.Timedelta(minutes=30 * k) for d in days for k in range(bars)]
    rng = np.random.default_rng(seed)
    parts = []
    for k, name in enumerate(instruments):
        close = 50.0 * (k + 1) + np.round(np.cumsum(rng.normal(0, 0.05, len(t))), 2)
        df = pd.DataFrame({"open": close, "high": close + 0.05, "low": close - 0.05, "close": close,
                           "go": np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0), "_delist": 0.0}, index=t)
        parts.append(df.assign(instrument=name))
    out = pd.concat(parts).set_index("instrument", append=True).sort_index(kind="stable")
    out.index.names = ["timestamp", "instrument"]
    return out


def hand_log(rows, freq="1min"):
    """Rows of (open, high, low, close, go, out, stop, target)."""
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "go", "out", "sl", "tp"], dtype=float,
                        index=pd.date_range("2024-01-02 14:30", periods=len(rows), freq=freq, tz="UTC"))


NO = math.nan
ROUND_TRIP = [(10, 10, 10, 10, 1, 0, NO, NO), (10.5, 10.6, 10.4, 10.5, 0, 0, 9.0, 12.0),
              (10.6, 10.7, 10.5, 10.6, 0, 1, 9.0, 12.0), (10.8, 10.9, 10.7, 10.8, 0, 0, 9.0, 12.0),
              (10.8, 10.9, 10.7, 11.0, 0, 0, NO, NO)]


def fill(oid, side, qty, price, t, exec_id, instrument="hand", **more):
    return {"kind": "fill", "time": R.iso(t), "instrument": instrument, "order_id": oid, "exec_id": exec_id,
            "side": side, "qty": str(qty), "price": str(price), **more}


def hand_ids(log=None, s=hand):
    """``{reason: base}`` of the only trade of ``ROUND_TRIP``, and the bars' times."""
    log = hand_log(ROUND_TRIP) if log is None else log
    m = R._Model(s, log)
    return {o.reason: o.base for o in m.orders.values()}, m.lanes["hand"].t


# --- the checks, which a planted bug must fail ----------------------------------------------------
def check_identity(R, cases=CASES):
    """A broker that fills exactly as the model: every order full, every error and every gap term exactly 0."""
    orders = 0
    for name, s, df in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error", weir.WeirWarning)
            rec = R.reconcile(s, df, R.SimBroker(pieces=3, latency="2s", shuffle=True).fills(s, df))
        assert set(rec.orders["status"]) <= {"full", "both_missed"}, name
        assert (rec.orders["err"].dropna() == 0.0).all(), name
        assert all(x == 0 for e in rec.gap._exact for x in e[3]), name
        assert not len(rec.divergence) and not len(rec.unexpected), name
        orders += int((rec.orders["status"] == "full").sum())
    return orders


def other_account(R, s, df, rec, rows):
    """The real fills' equity, computed again from the record alone: every execution at the model's bar for its
    order, marked at the same closes."""
    m = R._Model(s, df)
    pv = Fraction(repr(m.pv))
    at = {}
    for o in m.orders.values():
        for f in o.fills:
            at.setdefault(o.base, []).append((f.bar, o.sent))
    moves = {name: [] for name in m.lanes}
    lanes = {str(k): k for k in m.lanes}
    for r in rows:
        if r.kind != "fill" or r.instrument not in lanes:
            continue
        lane = m.lanes[lanes[r.instrument]]
        base, *n = r.order_id.split(".")
        order = m.orders.get(base)
        if order is None or not order.fills or r.side != order.side:
            bar = max(int(np.searchsorted(lane.t, r.time, side="right")) - 1, 0)
        else:
            bars = sorted({b for b, _ in at[base]})
            bar = bars[0] if len(bars) == 1 else next(
                (b for b in bars if b > order.sent.get(int(n[0]), (10 ** 9,))[0]), bars[-1])
        moves[lane.name].append((bar, r))
    cash = Fraction(repr(float(s.capital)))
    values = {}
    for name, lane in m.lanes.items():
        units_, spent, mark = Fraction(0), Fraction(0), Fraction(0)
        mine = sorted(moves[name], key=lambda x: x[0])
        for i, t in enumerate(lane.t):
            if lane.split is not None and lane.split[i] != 1.0:
                units_, mark = units_ * Fraction(repr(float(lane.split[i]))), mark / Fraction(repr(float(lane.split[i])))
            while mine and mine[0][0] == i:
                r = mine.pop(0)[1]
                units_ += r.side * r.qty
                spent += pv * r.side * r.qty * r.price + r.commission
            c = lane.close[i] if not m.portfolio else lane.mark[i]
            if not math.isnan(c + (0.0 if m.portfolio else lane.open[i] + lane.high[i] + lane.low[i])):
                mark = Fraction(repr(float(c)))
            values.setdefault(t, []).append((name, pv * units_ * mark - spent))
    latest, out = {}, []
    for t in m.times:
        latest.update(values[t])
        out.append(cash + sum(latest.values()))
    return out


def check_gap(R, cases, seed=5):
    """On a broker with every fault: the four terms add up to the difference of two accounts, one of them computed
    again from the record alone, exactly, at every bar."""
    moved = 0
    for name, s, df in cases:
        sim = R.SimBroker(0.01, session_sd=0.005, tail="t3", fill_prob=0.8, partial=0.2, model_missed=0.2,
                          unexpected=0.05, replace_ids=0.03, strip_ids=0.03, duplicates=0.05, revisions=0.05,
                          pieces=3, shuffle=True, seed=seed, financing=None, book="")
        f = sim.fills(s, df)
        rec = quiet(R.reconcile, s, df, f)
        if set(rec.assumed) & {"funding", "borrow", "interest"} or rec._model.res.bars.get("forgiven", pd.Series([0.0])).any():
            continue  # the model's charges are taken as the account's: nothing to recompute them from
        want = other_account(R, s, df, rec, f.rows)
        for (t, model, account, terms), w in zip(rec.gap._exact, want, strict=True):
            assert account == w, (name, t, float(account), float(w))
            assert model - account == sum(terms), (name, t)
        moved += rec.gap.total["gap"] != 0.0
    return moved


PLANTED = {"A": 0.02, "B": 0.05, "C": 0.11}


def check_recovery(R):
    """A constant adverse move per instrument, no noise: recovered exactly, for buys and sells."""
    df = flip_log(5)
    rec = quiet(R.reconcile, flips, df, R.SimBroker(PLANTED).fills(flips, df))
    got = rec.summary("instrument")
    for name, a in PLANTED.items():
        assert abs(got.loc[name, "a"] - a) < 1e-12, (name, got.loc[name, "a"])
        assert abs(got.loc[name, "a_median"] - a) < 1e-12
    side = rec.summary(["instrument", "side"])["a"]
    assert all(abs(side[k] - PLANTED[k[0]]) < 1e-12 for k in side.index)
    # the model charged 0.01: the rest is its error
    err = rec.orders.groupby("instrument")["err"].mean()
    assert all(abs(err[k] - (a - 0.01)) < 1e-12 for k, a in PLANTED.items())


def check_pieces(R):
    """One order in three pieces at three prices: their quantity-weighted average, all of them counted."""
    log = hand_log(ROUND_TRIP)
    ids, t = hand_ids(log)
    rows = [fill(ids["entry"] + ".0", "buy", 10, "10.52", t[1], "1"), fill(ids["entry"] + ".0", "buy", 30, "10.54", t[1], "2"),
            fill(ids["entry"] + ".0", "buy", 60, "10.60", t[1], "3"), fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "4")]
    rec = quiet(R.reconcile, hand, log, record_of(R, rows))
    o = rec.orders.set_index("reason")
    assert o.loc["entry", "vwap_real"] == float(Fraction("10.52") / 10 + Fraction("10.54") * 3 / 10 + Fraction("10.60") * 6 / 10)
    assert (o.loc["entry", "q_real"], o.loc["entry", "status"], o.loc["entry", "executions"]) == (100.0, "full", 3)
    assert abs(o.loc["entry", "a"] - (o.loc["entry", "vwap_real"] - 10.5)) < 1e-12
    assert abs(o.loc["exit", "a"] - 0.01) < 1e-12 and abs(o.loc["exit", "short"] - (10.6 - 10.79)) < 1e-12


def record_of(R, rows):
    return R.Fills._of(rows)


def check_outcomes(R):
    """Every way an order can end, planted and counted."""
    log = hand_log(ROUND_TRIP)
    ids, t = hand_ids(log)
    buy = lambda q=100, n=".0", x="1": fill(ids["entry"] + n, "buy", q, "10.51", t[1], x)  # noqa: E731
    sell = lambda q=100, x="2": fill(ids["exit"] + ".0", "sell", q, "10.79", t[3], x)  # noqa: E731
    base = {"full": 0, "partial": 0, "over": 0, "real_missed": 0, "model_missed": 0, "both_missed": 0, "unexpected": 0,
            "sync": 0, "matched_nearest": 0}
    fp = programs.fingerprint(hand)
    sync = order_id(fp, t[2], "hand", "sync", 0)
    cases = {
        "as the model": ([buy(), sell()], dict(full=2, both_missed=2), False),
        "in part": ([buy(60), sell(60)], dict(partial=2, both_missed=2), True),
        "too much": ([buy(150), sell(150)], dict(over=2, both_missed=2), True),
        "missed": ([], dict(real_missed=2, both_missed=2), True),
        "a stop the bars never reached": (
            [buy(), fill(ids["stop"] + ".2", "sell", 100, "8.99", t[2] + 1, "2")],
            dict(full=1, model_missed=1, real_missed=1, both_missed=1), True),
        "by hand": ([buy(), sell(), fill("", "buy", 5, "10.6", t[2], "3")], dict(full=2, both_missed=2, unexpected=1), True),
        "another program": ([buy(), sell(), fill("w0000000000000.0", "buy", 5, "10.6", t[2], "3")],
                            dict(full=2, both_missed=2, unexpected=1), True),
        "a resend": ([buy(n=".0.2"), sell()], dict(full=2, both_missed=2), False),
        "twice in the file": ([buy(), buy(), sell()], dict(full=2, both_missed=2), False),
        "a corrective order": ([buy(), fill(sync, "sell", 100, "10.6", t[2], "3")],
                               dict(full=1, real_missed=1, both_missed=2, sync=1), True),
    }
    for name, (rows, want, warns) in cases.items():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            rec = R.reconcile(hand, log, record_of(R, rows))
        assert dict(rec.outcomes) == {**base, **want}, (name, dict(rec.outcomes))
        codes = [str(w.message)[:5] for w in seen if issubclass(w.category, weir.WeirWarning)]
        assert codes == ["W0946"] * warns, (name, codes)
        assert len(rec.unexpected) == want.get("unexpected", 0)
        if name == "a corrective order":
            assert rec.sync.iloc[0].to_dict() == {"instrument": "hand", "step": pd.Timestamp(t[2], unit="us", tz="UTC"),
                                                  "count": 1, "qty": -100.0, "closed_down_to": 100.0}
            # in the gap's quantity term: from the price it was filled at (+0.4 a share by the last bar), and the
            # model's own exit, which the broker never made, at the model's price
            assert rec.gap.total["price"] == float(Fraction("0"))
            assert rec.summary(None)["fills"].iloc[0] == 1
        if name == "a stop the bars never reached":
            assert rec.orders.set_index("reason").loc["stop", "raw"] == 9.0
            assert abs(rec.orders.set_index("reason").loc["stop", "a"] - 0.01) < 1e-12
            assert rec.divergence.iloc[0]["cause"] == "model_missed"


def check_quantity_term(R):
    """A missed exit is priced from the trade it would have been: 100 units short of the model's close at 10.79."""
    log = hand_log(ROUND_TRIP)
    ids, t = hand_ids(log)
    rec = quiet(R.reconcile, hand, log, record_of(R, [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1",
                                                          commission="0.5")]))
    # the model sold 100 at 10.79 and paid 0.5; the account still holds them at 11
    assert abs(rec.gap.total["quantity"] - -100 * (11.0 - 10.79)) < 1e-9, rec.gap.total
    assert abs(rec.gap.total["commission"] - -0.5) < 1e-9
    assert rec.gap.total["price"] == 0.0


def check_calibration(R, sessions, seeds=1500, resamples=1000, iid=False):
    """§6: the one-sided 95% bound covers a planted mean at its nominal rate, over many simulated accounts."""
    hit = 0
    for seed in range(seeds):
        rng = np.random.default_rng([seed, sessions])
        day = np.repeat(np.arange(sessions), 10)
        n = len(day)
        a = 0.010 + rng.normal(0, 0.006, sessions)[day] + 0.01 * rng.standard_t(3, n)
        w = rng.lognormal(0.0, 0.5, n)
        mean, se, s = R._mean(np.arange(n) if iid else day, w, a, seed, resamples)
        hit += mean + R._t(s, 0.95) * se >= 0.010
    return hit / seeds


BAND = 3 * math.sqrt(0.95 * 0.05 / 1500)


def two_reversals():
    @strategy(size=units(500), capacity=Capacity(max_participation=0.1, impact=0.01), costs=Costs(slippage=0.02),
              capital=1e6)
    def cap(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio, out: Bool, moc: Ratio,
            sl: Price) -> Orders:
        return Orders(entry=go, exit=out, stop=sl, when_in_position="reverse", 
                      exit_on_close=weir.lag(moc, 1) > 0.5)
    return cap


def cap_log(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "go", "out", "moc", "sl"], dtype=float,
                        index=pd.date_range("2024-01-02 14:30", periods=len(rows), freq="1min", tz="UTC"))


def fills_of(R, s, log):
    m = R._Model(s, log)
    lane = m.lanes[s.name]
    out = sorted((f.bar, k + 2 * (f.slot == 2), f.reason, f.qf, float(f.raw), f.pf, f.part)
                 for o in lane.orders for k, f in enumerate(o.fills))
    return m, out


def check_reversal_raw(R):
    """0021 §3.2's third example: the close leg and the new entry share the bar's budget, and pay different impacts."""
    cap = two_reversals()
    log = cap_log([(10, 10, 10, 10, 3000, 1, 0, 0, NO), (10, 10, 10, 10, 5000, -1, 0, 0, NO),
                   (10, 10, 10, 10, 5000, 0, 0, 0, NO), (10, 10, 10, 10, 5000, 0, 0, 0, NO)])
    _, got = fills_of(R, cap, log)
    assert [g[2:5] for g in got] == [("entry", 300.0, 10.0), ("reverse", -300.0, 10.0), ("entry", -200.0, 10.0)], got
    assert abs(got[1][5] - (10 - 0.02 - 0.1 * math.sqrt(0.06))) < 1e-12 and abs(got[2][5] - (10 - 0.02 - 0.1 * math.sqrt(0.1))) < 1e-12
    assert [round(g[6], 12) for g in got] == [0.1, 0.06, 0.1]
    rec = R.reconcile(cap, log, R.SimBroker(0.03).fills(cap, log))
    assert np.allclose(rec.orders["a"], 0.03, atol=1e-12), rec.orders["a"]


def check_order(R):
    """§3.1's rules for repeated ids, by line, and a report that doesn't depend on the file's order."""
    log = hand_log(ROUND_TRIP)
    ids, t = hand_ids(log)
    buy = fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1")
    sell = fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2")
    first = {**buy, "price": "10.55", "note": "revises: wrong price"}
    second = {**buy, "price": "10.60", "note": "revises: again"}
    earlier = {**buy, "price": "10.52", "note": "revises: bust", "time": R.iso(t[1] - 5)}
    price = lambda rows: quiet(R.reconcile, hand, log, record_of(R, rows)).orders.set_index("reason").loc["entry", "vwap_real"]  # noqa: E731
    assert price([buy, buy, sell]) == 10.51
    assert price([buy, sell, first]) == 10.55           # the same time as its original
    assert price([buy, sell, first, second]) == 10.60   # two revisions: the later line
    assert price([buy, sell, second, first]) == 10.55
    assert price([buy, first, buy, sell]) == 10.55      # the original imported again is a duplicate
    assert price([buy, sell, first, earlier]) == 10.52  # by line, whatever its time
    for bad, why in (([buy, {**buy, "price": "10.6"}], "lines 3 and 4"), ([first, sell], "line 3")):
        try:
            record_of(R, bad)
        except ValueError as e:
            assert why in str(e), e
        else:
            raise AssertionError(why)


def check_duplicates(R):
    df = flip_log(3)
    clean = R.SimBroker(0.02, seed=4).fills(flips, df)
    again = R.SimBroker(0.02, seed=4).fills(flips, df)._cells()
    rows = [dict(zip(R.FILL_COLUMNS, c)) for c in again]
    rows += rows[::3]
    f = record_of(R, rows)
    assert f.duplicates == len(rows) - len(clean)
    a, b = R.reconcile(flips, df, clean), R.reconcile(flips, df, f)
    pd.testing.assert_frame_equal(a.orders, b.orders)
    assert a.gap.total.equals(b.gap.total) and f.sha256 == clean.sha256


def check_time_of_day(R):
    """Bars at 14:30 UTC are the New York open in winter: the profile is in the exchange's zone."""
    df = flip_log(8)
    rec = R.reconcile(flips, df, R.SimBroker(0.02, by_time={"15:30": 0.05}).fills(flips, df), tz="America/New_York")
    got = rec.summary("time_of_day")["a"]
    assert list(got.index) == ["first bar", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00"], got.index
    assert abs(got["10:30"] - 0.07) < 1e-12 and np.allclose(got.drop("10:30"), 0.02, atol=1e-12)


class Identity(unittest.TestCase):
    def test_a_broker_that_fills_like_the_model(self):
        self.assertGreater(check_identity(R), 2000)

    def test_a_paper_runs_record(self):
        """0034's end-to-end test: a run's own fills.csv against its own bars."""
        cases = [c for c in CASES if c[0] in ("random1", "random4", "panel0", "panel6", "portfolio1", "portfolio9",
                                               "margin", "margin panel", "capacity", "capacity panel", "entry_orders",
                                               "percent_costs panel", "splits", "account_rules")]
        self.assertEqual(len(cases), 14)
        with tempfile.TemporaryDirectory() as tmp:
            for i, (name, s, df) in enumerate(cases):
                with self.subTest(name=name), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    panel = isinstance(df.index, pd.MultiIndex)
                    run = Runner(s, bars=df, run_dir=os.path.join(tmp, str(i)), **({} if panel else
                                                                                   {"instrument": "EUR_USD"})).until_end()
                    warnings.simplefilter("error", weir.WeirWarning)
                    rec = reconcile(s, df, os.path.join(run.run_dir, "fills.csv"),
                                    **({} if panel else {"instrument": "EUR_USD"}))
                    self.assertLessEqual(set(rec.orders["status"]), {"full", "both_missed"})
                    self.assertTrue((rec.orders["err"].dropna() == 0.0).all())
                    self.assertTrue(all(x == 0 for e in rec.gap._exact for x in e[3]))
                    self.assertEqual(rec.book, "paper")

    def test_a_live_panels_log(self):
        """The ids of the live intents are the ones the reconciliation expects."""
        df = flip_log(3)
        live = flips.live(universe=["A", "B", "C"])
        rows, sent = [], {}
        for k, (t, part) in enumerate(df.groupby(level=0)):
            step = live.update(t, {i: r.to_dict() for (_, i), r in part.iterrows()})
            for inst, fills in step.expected_fills.items():
                for f in fills:  # the trader sent yesterday's intents: the reversal is one order
                    self.assertEqual(f["id"], sent[inst])
                    rows.append(fill(f["id"], "buy" if f.get("qty", 0) > 0 else "sell", 100, f["price"],
                                     t.value // 1000, f"{inst}{k}{f['kind']}", inst))
            sent = {i: o["id"] for i, os_ in step.intents.items() for o in os_}
        sells = {r["order_id"]: r["side"] for r in rows if r["exec_id"].endswith("entry")}
        rows = [{**r, "side": sells[r["order_id"]]} for r in rows]
        with warnings.catch_warnings():
            warnings.simplefilter("error", weir.WeirWarning)
            rec = reconcile(flips, live.log, record(rows))
        self.assertEqual(rec.outcomes["full"], len(sells))
        self.assertTrue((rec.orders["err"].dropna() == 0.0).all())

    def test_two_reconciliations_are_the_same(self):
        s, df = flips, flip_log(6)
        f = SimBroker(0.02, session_sd=0.01, tail="t3", fill_prob=0.9, partial=0.2, unexpected=0.1, shuffle=True).fills(s, df)
        a, b = quiet(reconcile, s, df, f), quiet(reconcile, s, df, f)
        pd.testing.assert_frame_equal(a.orders, b.orders, check_exact=True)
        pd.testing.assert_frame_equal(a.summary("instrument"), b.summary("instrument"), check_exact=True)
        self.assertEqual(a.to_markdown(redact=False), b.to_markdown(redact=False))


class TheRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, content):
        p = os.path.join(self.tmp.name, "fills.csv")
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return p

    ROW = {"kind": "fill", "time": "2024-01-02T14:31:00.123456Z", "instrument": "A", "order_id": "x.0", "exec_id": "1",
           "side": "buy", "qty": "0.1", "price": "100.05"}

    def test_exact_numbers_and_any_column_order(self):
        cols = list(R.FILL_COLUMNS)
        random.Random(1).shuffle(cols)
        f = read_fills(self.path(text([self.ROW, {**self.ROW, "exec_id": "2", "qty": "1e-3", "price": "00.30"}], cols)))
        self.assertEqual([(r.qty, r.price) for r in f.rows], [(Fraction(1, 10), Fraction(10005, 100)),
                                                              (Fraction(1, 1000), Fraction(3, 10))])
        self.assertEqual(f.rows[0].time, 1704205860123456)
        self.assertEqual(f.frame["qty"].tolist(), ["0.1", "0.001"])
        self.assertEqual(len(read_fills(self.path(text([self.ROW], ("kind", "time", "instrument", "exec_id", "side",
                                                                    "qty", "price"))))), 1)

    def test_written_and_read_again(self):
        df = flip_log(2)
        f = SimBroker(0.0123, tail="normal", half_spread=0.004, partial=0.4, latency="1500ms").fills(flips, df)
        p = os.path.join(self.tmp.name, "private", "fills.csv")
        f.write(p)
        g = read_fills(p)
        self.assertEqual((g.sha256, g._cells()), (f.sha256, f._cells()))
        with open(os.path.join(self.tmp.name, "private", ".gitignore")) as h:
            self.assertEqual(h.read(), "*\n")
        with self.assertRaises(FileExistsError):
            f.write(p)

    def test_every_malformed_line_is_named(self):
        good = self.ROW
        for bad, why in (({"kind": "trade"}, "kind"), ({"time": "2024-01-02 14:31:00"}, "UTC"),
                         ({"time": "2024-01-02T14:31:00+01:00"}, "UTC"), ({"time": "2024-13-02T14:31:00Z"}, "time"),
                         ({"time": ""}, "time"), ({"qty": "0"}, "qty"), ({"qty": "-1"}, "qty"), ({"qty": ""}, "qty"),
                         ({"price": "0"}, "price"), ({"price": "1,5"}, "price"), ({"price": "nan"}, "price"),
                         ({"price": "inf"}, "price"), ({"exec_id": ""}, "exec_id"), ({"side": "long"}, "side"),
                         ({"side": ""}, "side"), ({"instrument": ""}, "instrument"), ({"commission": "x"}, "commission"),
                         ({"bid": "."}, "bid"), ({"order_type": "iceberg"}, "order_type"),
                         ({"kind": "funding"}, "amount"), ({"kind": "cancel", "instrument": ""}, "instrument")):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as e:
                read_fills(self.path(text([good, {**good, "exec_id": "2", **bad}])))
            self.assertRegex(str(e.exception), rf"^line 4: .*{why}")
        for content, line in (("kind,time\n", 1), ("# weir-fills 2\nkind,time\n", 1), ("# weir-fills 1\n", 2),
                              ("# weir-fills 1\nkind,time,account\n", 2), ("# weir-fills 1\nkind,qty\n", 2),
                              ("# weir-fills 1\nkind,time,time\n", 2), ("# weir-fills 1\nkind,time\nfill\n", 3)):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, f"^line {line}: "):
                read_fills(self.path(content))

    def test_a_line_after_a_note_of_two_lines(self):
        rows = [{**self.ROW, "note": "two\nlines"}, {**self.ROW, "exec_id": "2", "qty": "x"}]
        with self.assertRaisesRegex(ValueError, "^line 5: "):
            read_fills(self.path(text(rows)))

    def test_saved_by_a_spreadsheet(self):
        """It pads every line to the table's width, the first one too."""
        want = read_fills(self.path(text([self.ROW])))
        cols = list(self.ROW)
        body = ",".join(cols) + "\n" + ",".join(self.ROW.values()) + "\n"
        pad = "," * (len(cols) - 1)
        for content in (f"# weir-fills 1{pad}\n{body}", f'"# weir-fills 1"{pad}\n{body}',
                        f"# weir-fills 1{pad},,\r\n" + body.replace("\n", ",,\r\n") + pad + ",,\r\n"):
            self.assertEqual(read_fills(self.path(content)).sha256, want.sha256)
        with self.assertRaisesRegex(ValueError, "semicolons"):
            read_fills(self.path((f"# weir-fills 1{pad}\n" + body).replace(",", ";")))
        with self.assertRaisesRegex(ValueError, "line 3: `exec_id` is '8.8123E\\+11'.*spreadsheet shortened"):
            read_fills(self.path(text([{**self.ROW, "exec_id": "8.8123E+11"}])))
        with self.assertRaisesRegex(ValueError, "line 3: 9 cells"):  # a value too many isn't padding
            read_fills(self.path(f"# weir-fills 1\n{','.join(cols)}\n{','.join(self.ROW.values())},x\n"))

    def test_repeated_ids(self):
        check_order(R)

    def test_duplicates(self):
        check_duplicates(R)

    def test_the_files_order_changes_nothing(self):
        df = flip_log(4)
        rows = SimBroker(0.02, tail="t3", partial=0.3, fill_prob=0.8, unexpected=0.1, duplicates=0.1, pieces=2).fills(flips, df)
        cells = [dict(zip(R.FILL_COLUMNS, c)) for c in rows._cells()]
        want = quiet(reconcile, flips, df, record(cells))
        random.Random(3).shuffle(cells)
        got = quiet(reconcile, flips, df, record(cells))
        pd.testing.assert_frame_equal(got.orders, want.orders, check_exact=True)
        self.assertEqual(got.to_markdown(redact=False), want.to_markdown(redact=False))
        self.assertEqual(got.fills.sha256, want.fills.sha256)

    def test_books(self):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1", book=b) for b in ("live", "paper")]
        with self.assertRaisesRegex(ValueError, "2 books"):
            reconcile(hand, log, record(rows))
        self.assertEqual(quiet(reconcile, hand, log, record(rows), book="live").outcomes["full"], 1)
        with self.assertRaisesRegex(ValueError, "no book"):
            reconcile(hand, log, record(rows), book="x")


class Matching(unittest.TestCase):
    def test_every_outcome(self):
        check_outcomes(R)

    def test_order_outcomes_are_kept(self):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        for how in ("cancel", "reject", "expire"):
            row = {"kind": how, "time": R.iso(t[1]), "instrument": "hand", "order_id": ids["entry"] + ".0"}
            rec = quiet(reconcile, hand, log, record([row]))
            self.assertEqual(rec.orders.set_index("reason").loc["entry", ["status", "outcome"]].tolist(), ["real_missed", how])

    def test_planted_faults_are_counted(self):
        """Per fault: what the simulated broker did is what the report counts."""
        df = flip_log(20)
        n = quiet(reconcile, flips, df, SimBroker().fills(flips, df)).outcomes["full"]
        self.assertGreater(n, 400)
        for kw, count in ((dict(fill_prob=0.7), "real_missed"), (dict(partial=0.3), "partial"),
                          (dict(unexpected=0.2), "unexpected")):
            f = SimBroker(seed=9, **kw).fills(flips, df)
            out = quiet(reconcile, flips, df, f).outcomes
            chance = 1 - kw["fill_prob"] if "fill_prob" in kw else next(iter(kw.values()))
            self.assertAlmostEqual(out[count] / n, chance, delta=4 * math.sqrt(chance * (1 - chance) / n))
            self.assertEqual(out["full"] + out["partial"] + out["real_missed"], n)
        f = SimBroker(model_missed=1.0).fills(*(c := next(c for c in CASES if c[0] == "random2"))[1:])
        rec = quiet(reconcile, *c[1:], f)
        want = {r.order_id.split(".")[0] for r in f.rows} & set(rec.orders["id"][rec.orders["q_model"] == 0.0])
        self.assertEqual(rec.outcomes["model_missed"], len(want))
        self.assertGreater(len(want), 4)

    def test_stripped_ids(self):
        """Unexpected by default; the fallback matches them, in their own column, and never one it can't place."""
        df = flip_log(6)
        f = SimBroker(0.02, strip_ids=0.3, seed=2, latency="3s").fills(flips, df)
        bare = sum(not r.order_id for r in f.rows)
        self.assertGreater(bare, 30)
        rec = quiet(reconcile, flips, df, f)
        self.assertEqual(rec.outcomes["unexpected"], bare)
        with warnings.catch_warnings():
            warnings.simplefilter("error", weir.WeirWarning)
            rec = reconcile(flips, df, f, match="id_then_nearest")
        # a reversal's two pieces are one order: both without an id, one with and one without
        self.assertEqual(rec.outcomes["unexpected"], 0)
        self.assertGreater(rec.outcomes["matched_nearest"], 0)
        self.assertEqual(rec.summary(None)["nearest"].iloc[0], rec.outcomes["matched_nearest"])
        self.assertTrue(np.allclose(rec.orders["a"].dropna(), 0.02, atol=1e-12))

    def test_the_fallback_needs_side_bar_and_quantity(self):
        log = hand_log(ROUND_TRIP)
        _, t = hand_ids(log)
        for side, at, matched in (("buy", 1, True), ("buy", 2, True), ("sell", 1, False), ("buy", 3, False)):
            rec = quiet(reconcile, hand, log, record([fill("", side, 100, "10.51", t[at], "1")]), match="id_then_nearest")
            self.assertEqual(rec.outcomes["matched_nearest"], int(matched), (side, at))
            self.assertEqual(rec.outcomes["unexpected"], int(not matched))

    def test_an_id_with_another_instrument_or_side_is_unexpected(self):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        out = fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2")
        for more in (dict(instrument="other"), dict(side="sell")):
            row = {**fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1"), **more}
            rec = quiet(reconcile, hand, log, record([row, out]))
            self.assertEqual((rec.outcomes["unexpected"], rec.outcomes["real_missed"]), (1, 1))
            self.assertEqual(rec.unpriced, int("instrument" in more))

    def test_a_rest_sent_again_each_bar(self):
        """0021's carried exit: one order, three sends, each execution against the bar its send filled on."""
        cap = two_reversals()
        log = cap_log([(10, 10, 10, 10, 5000, 1, 0, 0, NO), (10, 10, 10, 10, 1000, 0, 1, 0, NO),
                       (11, 11, 11, 11, 1000, 0, 0, 0, NO), (12, 12, 12, 12, 2000, 0, 0, 0, NO),
                       (13, 13, 13, 13, 9000, 0, 0, 0, NO), (14, 14, 14, 14, 9000, 0, 0, 0, NO)])
        m, got = fills_of(R, cap, log)
        self.assertEqual([(g[2], g[3], g[4]) for g in got], [("entry", 500.0, 10.0), ("exit", -100.0, 11.0),
                                                             ("rest", -100.0, 12.0), ("rest", -200.0, 13.0),
                                                             ("rest", -100.0, 14.0)])
        rest = next(o for o in m.orders.values() if o.reason == "rest")
        self.assertEqual(sorted(rest.sent), [2, 3, 4])
        rec = reconcile(cap, log, SimBroker(0.03, shuffle=True).fills(cap, log))
        row = rec.orders.set_index("reason").loc["rest"]
        self.assertEqual((row["requested"], row["q_real"], row["status"], row["sends"]), (400.0, 400.0, "full", 3))
        self.assertAlmostEqual(row["a"], 0.03, places=12)
        # the middle send only: 200 of the 400, at that bar's open
        f = [r for r in SimBroker(0.03).fills(cap, log).rows if not r.order_id == f"{rest.base}.3"]
        rec = quiet(reconcile, cap, log, Fills([r for r in SimBroker(0.03).fills(cap, log).rows
                                                if r.order_id.split(".")[0] != rest.base or r.order_id.endswith(".3")]))
        row = rec.orders.set_index("reason").loc["rest"]
        self.assertEqual((row["status"], row["raw"], row["q_real"]), ("partial", 13.0, 200.0))
        self.assertAlmostEqual(row["a"], 0.03, places=12)
        self.assertTrue(f)

    def test_two_orders_with_one_base_are_refused(self):
        log = hand_log(ROUND_TRIP)
        real = sys.modules["weir.run.orders"].order_id
        with mock.patch.object(sys.modules["weir.run.orders"], "order_id",
                               lambda fp, t, i, why, n=0: real(fp, 0, i, "same", n)):
            with self.assertRaisesRegex(ValueError, "two orders have one id.*entry of hand.*2024-01-02T14:30.* and "):
                R._Model(hand, log)

    def test_no_two_sends_share_an_id(self):
        for name, s, df in CASES:
            m = R._Model(s, df)
            sent = [(o.base, n) for o in m.orders.values() for n in o.sent]
            self.assertEqual(len(sent), len(set(sent)), name)
            for o in m.orders.values():
                if not m.portfolio and o.kind != "close":
                    bars = [b for b, *_ in o.sent.values()]
                    self.assertEqual(len(bars), len(set(bars)), (name, o.reason))


class Prices(unittest.TestCase):
    """§3.4. Every fill of the corpus was checked already: ``_Model`` raises when a price before costs, read from the
    log, and what the broker charged don't give the fill's price (and 0021's impacts the bar's total)."""

    def test_a_reversal_sharing_a_bars_budget(self):
        check_reversal_raw(R)

    def test_a_rest_and_a_market_on_close_on_one_bar(self):
        cap = two_reversals()
        log = cap_log([(10, 10, 10, 10, 5000, 1, 0, 0, NO), (10, 10, 10, 10, 1000, 0, 1, 0, NO),
                       (11, 11, 11, 11, 1000, 0, 0, 1, NO), (12, 13, 12, 12.5, 9000, 0, 0, 0, NO),
                       (13, 13, 13, 13, 9000, 0, 0, 0, NO)])
        _, got = fills_of(R, cap, log)
        self.assertEqual([(g[0], g[2], g[3], g[4]) for g in got], [(1, "entry", 500.0, 10.0), (2, "exit", -100.0, 11.0),
                                                                   (3, "rest", -100.0, 12.0), (3, "close", -300.0, 12.5)])
        # the open's 100 of 1000; at the close the bar's 400 of 9000
        self.assertEqual([g[6] for g in got[2:]], [0.1, 400 / 9000])

    def test_a_stop_gapped_through_and_one_touched(self):
        for o, low, raw in ((8.5, 8.0, 8.5), (9.5, 8.9, 9.0)):
            log = hand_log([*ROUND_TRIP[:2], (o, o, low, 9.2, 0, 0, NO, NO), (9, 9, 9, 9, 0, 0, NO, NO)])
            _, got = fills_of(R, hand, log)
            self.assertEqual([(g[2], g[4]) for g in got], [("entry", 10.5), ("stop", raw)])

    def test_a_liquidation(self):
        @strategy(size=units(100), margin=Margin(0.1, 0.05, 1.0), capital=120.0, costs=Costs(slippage=0.01))
        def lev(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go)

        log = pd.DataFrame({"open": [10.0, 10.0, 9.5, 9.0], "high": [10.0, 10.0, 9.6, 9.0], "low": [10.0, 10.0, 9.0, 9.0],
                            "close": [10.0, 10.0, 9.2, 9.0], "go": [1.0, 0.0, 0.0, 0.0]},
                           index=pd.date_range("2024-01-02", periods=4, freq="1min", tz="UTC"))
        m, got = fills_of(R, lev, log)
        self.assertEqual([g[2] for g in got], ["entry", "liquidation"])
        self.assertEqual(got[1][4], m.lanes["lev"].cols["liq_price"][1])
        # its fee is part of what the fill cost
        paid = next(o for o in m.orders.values() if o.reason == "liquidation").fills[0]
        self.assertAlmostEqual(float(paid.cost), 0.01 * 100 * paid.pf, places=9)

    def test_market_orders_the_model_missed_use_their_bars_open(self):
        @portfolio(capital=1000.0)
        def two(open: Price, close: Price) -> Weights:
            return Weights(0.4 * weir.where(close > 0.0, 1.0, 1.0))

        t = pd.date_range("2024-01-01", periods=4, freq="1min", tz="UTC")
        rows = [(t[i], n, 10.0 + i) for i in range(4) for n in ("A", "B") if (n, i) != ("B", 1)]
        df = pd.DataFrame(rows, columns=["t", "i", "open"]).assign(close=lambda d: d["open"], _delist=0.0).set_index(["t", "i"])
        m = R._Model(two, df)
        lost = next(o for o in m.orders.values() if o.instrument == "B" and not o.fills)
        at = int(t[2].value // 1000)
        rec = quiet(reconcile, two, df, record([fill(lost.base + ".0", "buy", 5, "12.5", at, "1", "B")]))
        row = rec.orders.set_index("id").loc[lost.base]
        self.assertEqual((row["status"], row["raw"], row["a"]), ("model_missed", 12.0, 0.5))
        self.assertTrue(math.isnan(row["err"]))


class Measured(unittest.TestCase):
    def test_planted_costs_are_recovered(self):
        check_recovery(R)

    def test_pieces_are_averaged_by_quantity(self):
        check_pieces(R)

    def test_time_of_day(self):
        check_time_of_day(R)

    def test_the_zone_of_the_programs_calendar(self):
        @strategy(size=units(1))
        def ny(t: weir.Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=weir.where(weir.hour(t, "America/New_York") < 11.0, 1.0, 0.0))
        df = hand_log(ROUND_TRIP)[["open", "high", "low", "close"]]
        self.assertEqual(quiet(reconcile, ny, df, SimBroker().fills(ny, df)).tz, "America/New_York")
        df = flip_log(2)
        self.assertEqual(reconcile(flips, df, SimBroker().fills(flips, df)).tz, "UTC")

    def test_latency_and_bar_offset(self):
        df = flip_log(2)
        rec = reconcile(flips, df, SimBroker(latency="2500ms").fills(flips, df))
        filled = rec.orders[rec.orders["status"] == "full"]
        self.assertEqual((set(filled["latency_s"]), set(filled["bar_offset"])), ({2.5}, {0.0}))
        rec = reconcile(flips, df, SimBroker(latency="31min").fills(flips, df))
        # a real fill a bar late is still that order's: no position differs
        self.assertEqual(rec.orders["bar_offset"].median(), 1.0)
        self.assertEqual(len(rec.divergence), 0)

    def test_intervals_hold_their_rate(self):
        """Per instrument and per half hour: how often the 95% interval holds the planted cost."""
        df = flip_log(20, bars=4)
        hits = {"instrument": [], "time_of_day": []}
        truth = {"first bar": 0.0, "15:00": 0.0, "15:30": 0.02, "16:00": 0.0}
        for seed in range(100):
            sim = SimBroker(0.03, session_sd=0.01, tail="t3", noise=0.01, by_time={"15:30": 0.02}, seed=seed)
            rec = reconcile(flips, df, sim.fills(flips, df))
            with mock.patch.object(R, "RESAMPLES", 1000):
                by = rec.summary(["instrument", "time_of_day"])
            for (inst, at), r in by.iterrows():
                hits["time_of_day"].append(r["low"] <= 0.03 + truth[at] <= r["high"])
        rate = np.mean(hits["time_of_day"])
        # 100 independent accounts, twelve groups each that share their days
        self.assertLess(abs(rate - 0.95), 3 * math.sqrt(0.05 * 0.95 / 100), rate)

    def test_one_session_has_no_interval(self):
        df = flip_log(1)
        row = reconcile(flips, df, SimBroker(0.02).fills(flips, df)).summary(None).iloc[0]
        self.assertEqual(row["sessions"], 1)
        self.assertTrue(math.isnan(row["low"]) and math.isnan(row["high"]) and row["a"] > 0)

    def test_a_price_improvement_is_a_negative_cost(self):
        df = flip_log(3)
        rec = reconcile(flips, df, SimBroker(-0.02).fills(flips, df))
        self.assertAlmostEqual(rec.summary(None)["a"].iloc[0], -0.02, places=12)

    def test_unknown_groups(self):
        df = flip_log(1)
        with self.assertRaisesRegex(ValueError, "by='hour'"):
            reconcile(flips, df, SimBroker().fills(flips, df)).summary("hour")


class Calibration(unittest.TestCase):
    """§6 and §7.2, one test per setting so that they run side by side."""

    def holds(self, sessions):
        self.assertLessEqual(abs(check_calibration(R, sessions) - 0.95), BAND)

    def fails(self, sessions):
        self.assertLess(check_calibration(R, sessions, resamples=200, iid=True), 0.95 - BAND)

    def test_20_sessions(self):
        self.holds(20)

    def test_40_sessions(self):
        self.holds(40)

    def test_80_sessions(self):
        self.holds(80)

    def test_fills_resampled_instead_of_sessions_20(self):
        self.fails(20)

    def test_fills_resampled_instead_of_sessions_40(self):
        self.fails(40)

    def test_fills_resampled_instead_of_sessions_80(self):
        self.fails(80)


class TheGap(unittest.TestCase):
    def test_the_terms_add_up(self):
        self.assertGreater(check_gap(R, CASES), 30)

    def test_a_missed_exit(self):
        check_quantity_term(R)

    def test_the_forex_bots_gap(self):
        """The spread the model ignored: all of it in the price term."""
        df = flip_log(4)
        rec = reconcile(flips, df, SimBroker(0.05).fills(flips, df))
        units_ = rec.orders["q_real"].sum()
        self.assertAlmostEqual(rec.gap.total["price"], (0.05 - 0.01) * units_, places=6)
        self.assertEqual(rec.gap.total["quantity"], 0.0)
        self.assertEqual(rec.gap.total["commission"], 0.0)
        last = rec.gap.instruments.groupby(level="instrument").last()
        self.assertAlmostEqual(last["price"].sum(), rec.gap.total["price"], places=6)
        self.assertAlmostEqual(rec.gap.bars["model_equity"].iloc[-1] - rec.gap.bars["real_equity"].iloc[-1],
                               rec.gap.total["gap"], places=6)

    def test_what_the_record_doesnt_give(self):
        """A commission that isn't there is not given, not zero (0034 §13): the model's is taken, and said."""
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1"), fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2")]
        rec = reconcile(hand, log, record(rows))
        self.assertEqual((rec.assumed, rec.gap.total["commission"]), (["commission"], 0.0))
        rec = reconcile(hand, log, record([{**r, "commission": "0.75"} for r in rows]))
        self.assertEqual((rec.assumed, rec.gap.total["commission"]), ([], 0.5))
        # charged apart from the fills
        apart = [*rows, {"kind": "commission", "time": R.iso(t[3]), "amount": "1.5"}]
        rec = reconcile(hand, log, record(apart))
        self.assertEqual((rec.assumed, rec.gap.total["commission"]), ([], 0.5))

    def test_currencies(self):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        usd = fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1", commission="0.6", currency="USD")
        bnb = fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2", commission="0.001", currency="BNB")
        with self.assertRaisesRegex(ValueError, "BNB, USD.*currency="):
            reconcile(hand, log, record([usd, bnb]))
        # one currency alone isn't the account's either: fees are often all paid in another
        only = [{**usd, "currency": "BNB"}, bnb]
        with self.assertRaisesRegex(ValueError, "in BNB: say which"):
            reconcile(hand, log, record(only))
        with self.assertWarnsRegex(weir.WeirWarning, r"^2 amounts are in BNB, not USDT, and are left out of the gap\. The "
                                                     r"record has no amount in USDT: is it"):
            rec = reconcile(hand, log, record(only), currency="USDT")
        self.assertEqual((rec.left_out, rec.assumed, rec.gap.total["commission"]), (2, ["commission"], 0.0))
        for name in ("USD", "usd", " Usd "):
            with self.assertWarnsRegex(weir.WeirWarning, r"^1 amount is in BNB, not USD, and is left out of the gap$"):
                rec = reconcile(hand, log, record([usd, bnb]), currency=name)
            self.assertEqual((rec.currency, rec.left_out, rec.assumed), ("USD", 1, ["commission"]))
            self.assertAlmostEqual(rec.gap.total["commission"], 0.1, places=12)
        # one the record hasn't: said, not silently a gap of 0
        with self.assertWarnsRegex(weir.WeirWarning, "are in BNB, USD, not EUR, .*no amount in EUR"):
            reconcile(hand, log, record([usd, bnb]), currency="EUR")
        for bad, error in (("", ValueError), (" ", ValueError), (5, TypeError)):
            with self.assertRaisesRegex(error, "currency="):
                reconcile(hand, log, record([usd, bnb]), currency=bad)
        # nothing is nothing in any currency: a commission of 0 is given, not left out
        free = [{**usd, "commission": "0"}, {**bnb, "commission": "0"}]
        for kw in ({}, {"currency": "USD"}, {"currency": "EUR"}):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                rec = reconcile(hand, log, record(free), **kw)
            self.assertEqual((rec.left_out, rec.assumed), (0, []))
            self.assertEqual(rec.gap.total["commission"], -1.0)   # the model's: 200 units at 0.005

    def test_financing(self):
        name, s, df = next(c for c in CASES if c[0] == "margin")
        rec = reconcile(s, df, SimBroker(financing=1.5).fills(s, df))
        paid = rec._model.res.margin
        whole = paid["funding"] + paid["borrow"] + paid["carry"]
        self.assertNotEqual(whole, 0.0)
        self.assertAlmostEqual(rec.gap.total["financing"], 0.5 * whole, places=6)
        rec = reconcile(s, df, SimBroker(financing=None).fills(s, df))
        self.assertEqual((rec.assumed, rec.gap.total["financing"]), (["funding", "borrow", "interest"], 0.0))
        # a kind the record has says nothing of the others: a fee is a cost, and the borrow is still the model's
        fee = {"kind": "fee", "time": R.iso(rec._model.times[5]), "amount": "0.01"}
        cells = [dict(zip(R.FILL_COLUMNS, c)) for c in rec.fills._cells()]
        rec = reconcile(s, df, record([*cells, {**fee, "book": "sim"}]))
        self.assertEqual((rec.assumed, rec.gap.total["financing"]), (["funding", "borrow", "interest"], 0.01))
        rec = reconcile(s, df, record([*cells, {**fee, "book": "sim", "kind": "funding"}]))
        self.assertEqual(rec.assumed, ["borrow", "interest"])
        self.assertAlmostEqual(rec.gap.total["financing"], 0.01 - paid["funding"], places=6)

    def test_one_commission_adjustment(self):
        """It isn't a price list: the fills that don't give a commission are still not given."""
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1", commission="0.5"),
                fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2"),
                {"kind": "commission", "time": R.iso(t[3]), "amount": "0.02"}]
        rec = reconcile(hand, log, record(rows))
        self.assertEqual(rec.assumed, ["commission"])
        self.assertAlmostEqual(rec.gap.total["commission"], 0.02, places=9)


@strategy(size=units(100), costs=Costs(slippage=0.01))
def fx(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
    return Orders(entry=go, when_in_position="reverse")


def fx_log(sessions=3, seed=0):
    return flip_log(sessions, instruments=("X",), seed=seed).droplevel(1).drop(columns="_delist")


def fx_traded(log, name=None, live=None):
    """What a trader's own code does: each order sent under its intent's id, and filled as the model says. Returns the
    record and the live object."""
    live = live or (fx.live() if name is None else fx.live(instrument=name))
    rows, sent = [], None
    for k, (t, r) in enumerate(log.iterrows()):
        step = live.update(t=t, **r.to_dict())
        for f in step.expected_fills if sent is not None else ():
            rows.append(fill(sent["id"], "buy" if sent["side"] > 0 else "sell", 100, f["price"], t.value // 1000,
                             f"{k}{f['kind']}", "EUR_USD"))
        sent = step.intents[0] if step.intents else None
    return rows, live


class OneInstrument(unittest.TestCase):
    """The review's first finding: a strategy on one market, whose fills carry the market's name."""

    def test_named(self):
        log = fx_log()
        rows, _ = fx_traded(log, "EUR_USD")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rec = reconcile(fx, log, record(rows), instrument="EUR_USD")
        self.assertEqual((rec.outcomes["full"], rec.outcomes["real_missed"], rec.outcomes["unexpected"]), (23, 0, 0))
        self.assertTrue((rec.orders["err"].dropna() == 0.0).all())

    def test_not_named_live(self):
        """The ids were made with the strategy's name: ``instrument=`` says which market's fills they are."""
        log = fx_log()
        rows, _ = fx_traded(log)
        self.assertEqual(reconcile(fx, log, record(rows), instrument="EUR_USD").outcomes["full"], 23)
        with self.assertRaisesRegex(ValueError, r"fills are of 'EUR_USD', and this log's orders are named 'fx', after the "
                                                r"strategy: pass `instrument='EUR_USD'`.*live\(instrument"):
            reconcile(fx, log, record(rows))

    def test_named_otherwise_live(self):
        """Everything misses: W0946 says why it may be. With one id of the model's, or a record without ids, it doesn't."""
        log = fx_log()
        rows, _ = fx_traded(log, "EUR_USD")
        rows = [{**r, "instrument": "EURUSD"} for r in rows]
        with self.assertWarnsRegex(weir.WeirWarning, r"^W0946: .*None of the record's order ids is the model's: maybe "
                                                     r"`live\(instrument=...\)` had another name than 'EURUSD'"):
            rec = reconcile(fx, log, record(rows), instrument="EURUSD")
        self.assertEqual((rec.outcomes["full"], rec.outcomes["unexpected"]), (0, len(rows)))
        mine = {**fx_traded(log, "EURUSD")[0][0], "instrument": "EURUSD"}
        for other in ([mine, *rows[1:]], [{**r, "order_id": ""} for r in rows]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                reconcile(fx, log, record(other), instrument="EURUSD")
            self.assertTrue(any(str(w.message).startswith("W0946") for w in caught))
            self.assertFalse(any("None of the record's" in str(w.message) for w in caught))
        # a panel's are named by its bars: nothing about `live(instrument=)`
        df = flip_log(1)
        strange = [{**dict(zip(R.FILL_COLUMNS, c)), "order_id": f"w{k:013}.0"} for k, c in
                   enumerate(SimBroker().fills(flips, df)._cells())]
        with self.assertWarnsRegex(weir.WeirWarning, "None of the record's order ids is the model's: maybe the strategy was"):
            reconcile(flips, df, record(strange))

    def test_no_time_no_name(self):
        """Without a ``Time`` input there is no id to name: refused, and a run of one goes on and restarts as before."""
        with self.assertRaisesRegex(TypeError, "`hand`: `instrument=` names its orders' ids.*`Time` input they have none"):
            hand.live(instrument="X")
        with self.assertRaisesRegex(TypeError, "`Time` input"):
            weir.load_state(hand, hand.live().state_bytes(), instrument="X")
        log = hand_log(ROUND_TRIP)
        with tempfile.TemporaryDirectory() as tmp:
            run = Runner(hand, bars=log, run_dir=os.path.join(tmp, "r"), instrument="X")
            n = 0
            while run.step() is not None:
                n += 1
            run.close()
            self.assertEqual(n, len(log))

    def test_two_markets(self):
        """Named, they share no id; not named, they share them all."""
        log = fx_log()
        ids = lambda name: {r["order_id"] for r in fx_traded(log, name)[0]}  # noqa: E731
        self.assertFalse(ids("EUR_USD") & ids("GBP_USD"))
        self.assertEqual(ids(None), ids("fx"))
        # and the other market's fills aren't this one's, whatever their ids
        rows, _ = fx_traded(log)
        with self.assertRaisesRegex(ValueError, "named 'GBP_USD': pass"):
            reconcile(fx, log, record(rows), instrument="GBP_USD")

    def test_restored(self):
        log = fx_log()
        old = fx.live(instrument="EUR_USD")
        old.warmup(log.iloc[:9])
        new = weir.load_state(fx, old.state_bytes(), instrument="EUR_USD")
        want = {r["order_id"] for r in fx_traded(log, "EUR_USD")[0]}
        got = {r["order_id"] for r in fx_traded(log.iloc[9:], live=new)[0]}
        self.assertLessEqual(got - {None}, want)   # the first was decided before the restart
        self.assertGreater(len(got), 10)

    def test_a_panel_named_otherwise(self):
        df = flip_log(1)
        rows = [{**dict(zip(R.FILL_COLUMNS, c)), "instrument": "Z"} for c in SimBroker().fills(flips, df)._cells()]
        with self.assertRaisesRegex(ValueError, "fills are of 'Z', and the log's instruments are 'A', 'B', 'C'"):
            reconcile(flips, df, record(rows))

    def test_what_live_refuses(self):
        for kw in (dict(instrument=""), dict(instrument=3)):
            with self.assertRaises(TypeError):
                fx.live(**kw)
        with self.assertRaisesRegex(TypeError, "universe="):
            flips.live(universe=["A"], instrument="A")
        with self.assertRaises(TypeError):
            weir.load_state(flips, b"", universe=["A"], instruments=["A"], instrument="A")

    def test_a_runs_steps_have_the_records_ids(self):
        log = fx_log(1)
        with tempfile.TemporaryDirectory() as tmp:
            run = Runner(fx, bars=log, run_dir=os.path.join(tmp, "r"), instrument="EUR_USD")
            seen = set()
            while (s := run.step()) is not None:
                seen |= {f["id"] for f in s.step.expected_fills}
            run.close()
            f = read_fills(os.path.join(tmp, "r", "fills.csv"))
        self.assertEqual(seen, {r.order_id for r in f.rows})


class TheLogsReach(unittest.TestCase):
    def test_rows_from_outside_it(self):
        """Left out and counted, not booked on the first bar or the last."""
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", 100, "10.51", t[1], "1"), fill(ids["exit"] + ".0", "sell", 100, "10.79", t[3], "2")]
        far = [fill("", "buy", 7, "9", t[0] - 3600 * 10 ** 6, "3"), fill("old.0", "sell", 7, "9", t[0] - 1, "4"),
               fill("", "buy", 5, "9", t[-1] + 86400 * 10 ** 6, "5"),
               {"kind": "fee", "time": R.iso(t[0] - 3 * 86400 * 10 ** 6), "amount": "9"}]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rec = reconcile(hand, log, record(rows + far))
        self.assertEqual((rec.outside, rec.outcomes["unexpected"], len(rec.divergence)), (4, 0, 0))
        self.assertEqual(rec.gap.total["financing"], 0.0)
        self.assertIn("4 rows are from before", rec.to_markdown())
        # inside it, down to the last bar's end, a fill nobody ordered is still unexpected
        rec = quiet(reconcile, hand, log, record(rows + [fill("", "buy", 7, "9", t[-1] + MIN, "3")]))
        self.assertEqual((rec.outside, rec.outcomes["unexpected"]), (0, 1))

    def test_fills_before_their_decision(self):
        """New York times written as UTC: five hours early."""
        df = flip_log(3)
        cells = [dict(zip(R.FILL_COLUMNS, c)) for c in SimBroker(latency="2s").fills(flips, df)._cells()]
        late = pd.to_datetime([c["time"] for c in cells]) - pd.Timedelta("5h")
        for c, x in zip(cells, late):
            c["time"] = R.iso(x.value // 1000)
        with self.assertWarnsRegex(weir.WeirWarning, r"^\d+ executions are dated before their orders were decided, the first "
                                                     r"'A' at .*are the record's times in UTC\?$"):
            rec = reconcile(flips, df, record(cells))
        self.assertIn("check the record's time zone", rec.to_markdown())
        with warnings.catch_warnings():  # a clock a second behind is a clock
            warnings.simplefilter("error")
            for c, r in zip(cells, SimBroker().fills(flips, df).rows):
                c["time"] = R.iso(r.time - 10 ** 6)
            reconcile(flips, df, record(cells))


class Start(unittest.TestCase):
    """``start=``: a log whose first part was a warm-up."""

    def test_only_what_was_sent(self):
        """Over the corpus: the record from a time on, against the log with its warm-up. Every order full, no gap."""
        level_of = lambda x: x.index.get_level_values(0)  # noqa: E731
        seen = collections.Counter()
        for name, s, df in CASES:
            times = level_of(df).unique().sort_values()
            if len(times) < 9:
                continue
            start = times[len(times) // 2]
            us = start.value // 1000
            f = SimBroker().fills(s, df)
            later = Fills([r for r in f.rows if r.time >= us])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", weir.WeirWarning)
                rec = reconcile(s, df, later, start=start)
            # the model's own position then, and nothing else, is warned of
            before = rec.positions[level_of(rec.positions) < start]["model"].groupby(level="instrument").last()
            self.assertEqual(sorted(rec._model.held), sorted((str(k), v) for k, v in before.items() if v), name)
            self.assertEqual([str(w.message)[:28] for w in caught], ["at `start=` the model holds "] * bool(rec._model.held),
                             name)
            seen[isinstance(s, weir.Portfolio), bool(rec._model.held)] += 1
            self.assertLessEqual(set(rec.orders["status"]), {"full", "both_missed"}, name)
            self.assertTrue(all(x == 0 for e in rec.gap._exact for x in e[3]), name)
            self.assertEqual((rec.outside, len(rec.divergence)), (0, 0), name)
            self.assertTrue((rec.orders["time"] >= start).all(), name)
            # the whole record: what was before is left out, and counted
            whole = quiet(reconcile, s, df, f, start=start)
            self.assertEqual(whole.outside, len(f.rows) - len(later.rows), name)
            self.assertTrue(whole.gap.total.equals(rec.gap.total), name)
        self.assertEqual(len(seen), 4, seen)   # portfolios and strategies, flat and not

    def test_a_portfolio_started_flat(self):
        """The model holds 49.5 of A and none of B at ``start``; the account held nothing: the report can't know, and says
        what it took."""
        @portfolio(capital=1000.0)
        def half(open: Price, close: Price) -> Weights:
            return Weights(weir.where(close > 0.0, weir.where(open < 11.0, 0.5, 0.0), 0.0))

        t = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
        df = pd.DataFrame([[p, p, 0.0] for k in range(5) for p in ((10.0, 12.0) if k < 3 else (12.0, 12.0))],
                          columns=["open", "close", "_delist"], index=pd.MultiIndex.from_product([t, ["A", "B"]], names=["t", "i"]))
        f = Fills([r for r in SimBroker().fills(half, df).rows if r.time >= t[3].value // 1000])
        with self.assertWarnsRegex(weir.WeirWarning, r"^at `start=` the model holds 49.5 of 'A', and the account is taken to "
                                                     r"hold the same\. If it didn't,.*start where the model is flat$"):
            rec = reconcile(half, df, f, start=t[3])
        self.assertIn("held a position in 1 instrument at `start=`", rec.to_markdown())
        self.assertNotIn("49.5", rec.to_markdown())

    def test_where_the_model_is_flat(self):
        log = hand_log(ROUND_TRIP)
        t = log.index
        flat = [k for k, q in enumerate(hand.backtest(log).bars["position"]) if q == 0.0]
        self.assertEqual(flat[:2], [0, 3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reconcile(hand, log, SimBroker().fills(hand, log), start=t[0])
            reconcile(hand, log, record([]), start=t[4])
        with self.assertWarnsRegex(weir.WeirWarning, "holds 100 of 'hand', and"):
            reconcile(hand, log, record([]), start=t[2])

    def test_after_the_log(self):
        log = hand_log(ROUND_TRIP)
        quiet(reconcile, hand, log, record([]), start=log.index[-1])
        for late in (log.index[-1] + pd.Timedelta("1us"), "2031-01-01"):
            with self.assertRaisesRegex(ValueError, "`start` is .*, after the log's last bar .*nothing to compare"):
                reconcile(hand, log, record([]), start=late)

    def test_decided_before_filled_after(self):
        """As the guide says: it is compared, so it is missed when nobody sent it."""
        log = hand_log(ROUND_TRIP)
        rec = quiet(reconcile, hand, log, record([]), start=log.index[1])
        self.assertEqual(rec.orders["status"].iloc[0], "real_missed")
        self.assertLess(rec.orders["decided"].iloc[0], log.index[1])

    def test_no_zone_is_utc(self):
        log = hand_log(ROUND_TRIP).tz_convert("America/New_York")
        a, b = (quiet(reconcile, hand, log, record([]), start=s) for s in
                (log.index[2], str(log.index[2].tz_convert("UTC").tz_localize(None))))
        self.assertEqual(a._model.start, b._model.start)

    def test_without_it_they_are_missed(self):
        df = flip_log(4)
        start = df.index.get_level_values(0).unique()[16]
        later = Fills([r for r in SimBroker(0.03).fills(flips, df).rows if r.time >= start.value // 1000])
        self.assertGreater(quiet(reconcile, flips, df, later).outcomes["real_missed"], 40)
        rec = reconcile(flips, df, later, start=str(start))
        self.assertEqual(rec.outcomes["real_missed"], 0)
        self.assertAlmostEqual(rec.gap.total["price"], 0.02 * rec.orders["q_real"].sum(), places=6)


class Positions(unittest.TestCase):
    def test_the_first_bar_that_differs(self):
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        with self.assertWarnsRegex(weir.WeirWarning, r"^W0946: the account isn't trading `hand`: the position isn't the "
                                   r"model's in 1 instrument, first 'hand' at 2024-01-02T14:31"):
            rec = reconcile(hand, log, record([fill(ids["entry"] + ".0", "buy", 60, "10.51", t[1], "1")]))
        row = rec.divergence.iloc[0]
        self.assertEqual((row["time"], row["model"], row["real"], row["cause"]), (log.index[1], 100.0, 60.0, "partial"))
        self.assertEqual(rec.positions["difference"].tolist(), [0.0, 40.0, 40.0, -60.0, -60.0])

    def test_a_lot(self):
        """A difference of one lot is not reported; of more, it is."""
        @portfolio(capital=1000.0)
        def lots(open: Price, close: Price) -> Weights:
            return Weights(0.5 * weir.where(close > 0.0, 1.0, 1.0), lot=10)

        t = pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC")
        df = pd.DataFrame({"open": 10.0, "close": 10.0, "_delist": 0.0},
                          index=pd.MultiIndex.from_product([t, ["A"]], names=["t", "i"]))
        m = R._Model(lots, df)
        o = next(o for o in m.orders.values() if o.fills)
        held = abs(o.fills[0].qf)
        for less, n in ((10, 0), (11, 1)):
            rec = quiet(reconcile, lots, df, record([fill(o.base + ".0", "buy", held - less, "10", int(t[1].value // 1000),
                                                         "1", "A")]))
            self.assertEqual(len(rec.divergence), n)


class Privacy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.git = lambda *a: subprocess.run(["git", "-C", self.tmp.name, *a], check=True, capture_output=True)  # noqa: E731

    def put(self, *parts):
        p = os.path.join(self.tmp.name, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text([TheRecord.ROW]))
        return p

    def test_outside_a_work_tree(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read_fills(self.put("fills.csv"), strict_private=True)

    def test_inside_one(self):
        self.git("init")
        p = self.put("data", "fills.csv")
        with self.assertWarnsRegex(PrivacyWarning, r"data.fills\.csv holds account data.*\.gitignore: /data/fills\.csv$"):
            read_fills(p)
        with self.assertRaisesRegex(ValueError, "holds account data"):
            read_fills(p, strict_private=True)
        with open(os.path.join(self.tmp.name, ".gitignore"), "w") as f:
            f.write("/data/fills.csv\n")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read_fills(p, strict_private=True)
        self.git("add", "-f", "data/fills.csv")  # tracked: ignoring it no longer keeps it out
        with self.assertWarns(PrivacyWarning):
            read_fills(p)

    def test_without_git_installed(self):
        self.git("init")
        with mock.patch.object(R.subprocess, "run", side_effect=FileNotFoundError), self.assertWarns(PrivacyWarning):
            read_fills(self.put("fills.csv"))

    def test_a_folder_it_makes_is_ignored(self):
        self.git("init")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            record([TheRecord.ROW]).write(os.path.join(self.tmp.name, "real", "fills.csv"))

    def test_no_account_column(self):
        self.assertFalse([c for c in R.FILL_COLUMNS if re.search("account|login|name|user", c)])

    def test_the_text_has_no_money_and_no_quantity(self):
        """Every number of the private text that isn't in the public one is money or a quantity; the public one has
        none of the record's or the accounts' amounts."""
        log = hand_log(ROUND_TRIP)
        ids, t = hand_ids(log)
        rows = [fill(ids["entry"] + ".0", "buy", "73.25", "10.5317", t[1], "1", commission="0.6113"),
                fill("", "sell", "5.125", "10.6619", t[2], "2", commission="0.2711")]
        rec = quiet(reconcile, hand, log, record(rows))
        public, private = rec.to_markdown(), rec.to_markdown(redact=False)
        for x in ("73.25", "10.53", "10.66", "0.611", "0.271", "68.125", "100.0 "):
            self.assertNotIn(x, public)
        self.assertIn("73.25", private)
        self.assertIn(f"{rec.gap.total['gap']:.3f}", private)
        self.assertNotIn(f"{rec.gap.total['gap']:.3f}", public)

    def test_nothing_here_can_connect(self):
        with open(R.__file__, encoding="utf-8") as f:
            source = f.read()
        self.assertIsNone(re.search(r"^\s*(import|from)\s+(socket|http|urllib|ssl|requests|asyncio)\b", source, re.M))
        with self.assertRaises(AssertionError):
            socket.socket()


class Refusals(unittest.TestCase):
    def test_programs(self):
        df = flip_log(1)
        with self.assertRaisesRegex(TypeError, "needs a"):
            reconcile(lambda: 0, df, record([]))
        for name, s, frame in feature_cases():
            if name in REFUSED:
                with self.subTest(name), self.assertRaisesRegex(ValueError, REFUSED[name]):
                    reconcile(s, frame, record([]))

        @weir.signal
        def plain(close: Price) -> Ratio:
            return close / weir.lag(close, 1)
        with self.assertRaisesRegex(TypeError, "is a signal"):
            reconcile(plain, df, record([]))

        @portfolio(fills="close")
        def now(open: Price, close: Price) -> Weights:
            return Weights(1.0 * weir.where(close > 0.0, 1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "can't trade live"):
            reconcile(now, df, record([]))

    def test_options(self):
        df, none = flip_log(1), record([])
        for kw, why in ((dict(match="guess"), "match"), (dict(level=1.0), "level"), (dict(buckets="90s"), "buckets"),
                        (dict(instrument="A"), "instrument"), (dict(tz="Mars/Base"), "Mars")):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, why):
                reconcile(flips, df, none, **kw)
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            reconcile(flips, [1], none)
        with self.assertRaisesRegex(ValueError, "no times"):
            reconcile(hand, hand_log(ROUND_TRIP).reset_index(drop=True), none)

    def test_an_empty_record(self):
        with self.assertWarns(weir.WeirWarning):
            rec = reconcile(flips, flip_log(1), record([]))
        self.assertEqual(rec.outcomes["full"], 0)
        rec.to_markdown()

    def test_the_simulated_broker(self):
        for kw in (dict(tail="t4"), dict(fill_prob=1.5), dict(impact=0.1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SimBroker(**kw)


class AModule(unittest.TestCase):
    def test_weir_reconcile_is_the_module(self):
        """§5: whatever is imported first, ``weir.reconcile`` is the module, never its function."""
        lines = ("import weir", "from weir.reconcile import reconcile", "import weir.reconcile")
        for order in itertools.permutations(lines):
            code = "; ".join(order) + "; import types; assert isinstance(weir.reconcile, types.ModuleType)"
            subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": PYTHON})
        code = "import weir, types; assert isinstance(weir.reconcile, types.ModuleType); from weir.reconcile import *; "
        subprocess.run([sys.executable, "-c", code + "assert isinstance(weir.reconcile, types.ModuleType)"], check=True,
                       env={**os.environ, "PYTHONPATH": PYTHON})
        self.assertNotIn("reconcile", weir.__all__)


class PlantedBugs(unittest.TestCase):
    """§6: each is caught by a check above, which passes on the module as it is."""

    def caught(self, check, *edits, **kw):
        bad = mutant(*edits)
        with self.assertRaises((AssertionError, ValueError, KeyError)):
            check(bad, **kw)

    def test_the_sign_not_flipped_for_sells(self):
        self.caught(check_recovery, ("cost = s * (sum((money for", "cost = (sum((money for"))

    def test_slippage_against_the_decision_close(self):
        self.caught(check_pieces, ("            raw = sum((f.raw * q for f, q in weights), ZERO) / w",
                                   "            raw = dec(lane.close[max(bar - 1, 0)])"))

    def test_an_unweighted_mean_of_the_executions(self):
        self.caught(check_pieces, ("                money = sum((q * r.price for r, q in mine), ZERO)",
                                   "                money = qty * sum((r.price for r, _ in mine), ZERO) / max(len(mine), 1)"))

    def test_time_of_day_in_utc(self):
        self.caught(check_time_of_day, ("zone = calendars.zone(self.tz)", 'zone = calendars.zone("UTC")'))

    def test_executions_after_the_first_dropped(self):
        self.caught(check_pieces, ("                o.execs.append(r)\n", "                o.execs = o.execs or [r]\n"))

    def test_duplicates_counted_twice(self):
        self.caught(check_duplicates, ("            duplicates += 1\n", "            duplicates += 1\n            out.append(r)\n"))

    def test_the_suffix_stripped_from_the_last_dot(self):
        self.caught(check_outcomes, ('        base = r.order_id.partition(".")[0]\n',
                                     '        base = r.order_id.rpartition(".")[0]\n'))

    def test_a_corrective_order_called_unexpected(self):
        self.caught(check_outcomes, ("            if step is not None and step[1] == r.instrument:", "            if False:"))

    def test_unexpected_fills_dropped_silently(self):
        self.caught(check_outcomes, ("    unexpected += bare\n", ""))

    def test_model_missed_called_real_missed(self):
        self.caught(check_outcomes, ('return "model_missed" if real', 'return "real_missed" if real'))

    def test_the_quantity_term_at_the_close(self):
        self.caught(check_quantity_term, ("pv * (s[4] * c - s[5])", "pv * (s[4] * c)"))

    def test_the_raw_price_from_the_bars_whole_impact(self):
        self.caught(check_reversal_raw, (
            "                    f.raw = dec(raw) * tick if tick is not None else dec(raw)\n",
            "                    side = 1 if f.qf > 0 else -1\n"
            "                    f.raw = f.px - side * (self.adv + dec(b['impact'][t] / abs(f.qf)))\n"))

    def test_a_revision_ordered_by_time(self):
        self.caught(check_order, ("s[-1] for s in live.values()", "max(s, key=lambda r: r.time) for s in live.values()"))

    def test_a_rest_sent_again_under_its_last_id(self):
        orders = sys.modules["weir.run.orders"]
        real = orders.StrategyOrders._id
        with mock.patch.object(orders.StrategyOrders, "_id",
                               lambda self, a, why, i: real(self, a, why, a[1] + 1 if why == "rest" else i)):
            with self.assertRaises((AssertionError, ValueError)):
                Matching("test_a_rest_sent_again_each_bar").test_a_rest_sent_again_each_bar()

    def test_a_stop_anchored_to_its_entrys_fill(self):
        """The live layer's: the stop's id must be known on the bar the entry is decided on."""
        from test_order_ids import LiveIds
        ids = importlib.import_module("weir.order_ids")
        real = ids._Orders._id
        with mock.patch.object(ids._Orders, "_id",
                               lambda self, a, why, i: real(self, (a[0] + MIN, a[1] + 1) if why == "stop" else a, why, i)):
            with self.assertRaises(AssertionError):
                LiveIds("test_a_stop_is_named_before_its_entry_fills").test_a_stop_is_named_before_its_entry_fills()

    def test_the_checks_pass_without_them(self):
        for check in (check_recovery, check_pieces, check_time_of_day, check_duplicates, check_outcomes,
                      check_quantity_term, check_reversal_raw, check_order):
            check(mutant())


if __name__ == "__main__":
    unittest.main()
