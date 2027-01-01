"""Design 0038 phase 1: futures chains and the signals built on them (``weir.futures``).

- Compatibility: programs without ``futures=`` keep their IR versions, texts,
  fingerprints, outputs, trades and snapshots on both engines, their compile
  errors and ``weir explain`` texts (``futures_compat.py``, a fixture recorded
  on main before any change).
- Specs and listing: NQ, MNQ, ES, MES; CME's equity index expiry, on a
  holiday; the listing's order and range; the same table on ``"CMES"`` when
  ``exchange_calendars`` is installed.
- The chain's checks at load and at run: duplicates, unknown contracts, bars
  after the last trade, a gap, prices off the grid.
- The roll rules, hand cases with every instant written out: the default rule
  on Z26 with 1-hour, 15-minute and daily bars, a roll date on a holiday, a
  missing decision bar, ``at="session_end"``; the volume rule with
  ``confirm=2`` and a session that flips back; the open-interest rule with
  values stamped on their trade date and with real ``known_at``; the
  backstop (W0964); a missing next close (W0966); a non-positive close,
  deferred then forced with no factor; a fill carried (W0969), and carried to
  the deadline (``_expire``); the last contract; never back; the first
  contract held.
- An independent oracle of the default rule (decision, fill and factor from
  the table and the bars, with none of the stage's code) on random chains, and
  of ``adjusted(close)`` on them, bit for bit.
- Causality on the chain axis: changing any contract's bars, open interest or
  ``known_at`` after a row leaves every output at or before it unchanged, and
  so does adding a far-deferred contract's bars. Invariance of degree-0 outputs
  to a constant price scale.
- Compile errors: W0240 for each stateful operator on each raw input, through
  level-keeping arithmetic, in a helper, in ``weir.ta``, a timeframe accessor
  and a ``scan``, with the span on the user's call; never on what one row makes
  of its prices, ``chain_volume`` or programs without ``futures=``. W0241 for a
  point value and a tick. 0020's W0214 and W0215 on a chain.
- ``check_continuous`` (W0968) on a planted stitch, and none on the chain's own
  series.
- Planted bugs, each caught, then reverted: the factor from the fill bar's
  opens, open interest read on its stamp date, the volume rule reading the
  session so far, a roll back to the old contract.
"""

import datetime as dt
import json
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import (Bool, Calendar, Costs, Orders, Price, Ratio, Time, Volume, WeirError, WeirWarning, adjusted,  # noqa: E402
                  as_traded, contracts, cumsum, diff, ema, ffill, lag, rolling_max, rolling_mean, rolling_min,
                  rolling_std, rolling_sum, scan, signal, strategy, timeframe, valuewhen, where)

US_H = 3_600_000_000
CHI = "America/Chicago"
HOLIDAYS = ["2026-11-26", "2026-12-25", "2027-01-01", "2027-03-26"]
CME = Calendar.session(CHI, "17:00", "16:00", holidays=HOLIDAYS, start="2024-01-01", end="2029-12-31", name="CME")


def us(s) -> int:
    """UTC µs of a time written in Chicago (``"2026-12-10 08:30"``) or UTC (ending in ``Z``)."""
    ts = pd.Timestamp(s.rstrip("Z"))
    ts = ts.tz_localize("UTC") if s.endswith("Z") else ts.tz_localize(CHI)
    return int(ts.value // 1000)


EPOCH = pd.Timestamp(0, tz="UTC")


def t_us(x):
    """Times (a Series, an Index or a Timestamp) as UTC µs, whatever unit pandas holds them in."""
    if isinstance(x, pd.Timestamp):
        return int((x - EPOCH) // pd.Timedelta(1, "us"))
    return np.asarray((x - EPOCH) // pd.Timedelta(1, "us"), dtype=np.int64)


def chi(t_us) -> str:
    return pd.Timestamp(int(t_us), unit="us", tz="UTC").tz_convert(CHI).strftime("%Y-%m-%d %H:%M")


def table(start="2026-09", end="2027-12", spec=wf.NQ, cal=CME):
    return spec.listing(start, end, calendar=cal)


def grid(start, end, bar_us, cal=CME):
    """Bar starts from ``start`` to ``end`` (Chicago) whose bar lies inside a session (daily bars: each session's
    open)."""
    d0 = pd.Timestamp(start).date() - dt.timedelta(days=2)
    d1 = pd.Timestamp(end).date() + dt.timedelta(days=2)
    lo, hi = us(start), us(end)
    out = []
    for o, c, _, _, _ in cal.sessions(d0, d1):
        if bar_us >= 86_400_000_000:
            if lo <= o <= hi:
                out.append(o)
            continue
        t = o
        while t + bar_us <= c:
            if lo <= t <= hi:
                out.append(t)
            t += bar_us
    return np.array(sorted(out), dtype=np.int64)


def uniform(rng, lo, hi):
    return lo + (hi - lo) * rng.random()


def make_bars(times, names, rng, *, carry=1100, start_tick=80_000, step=20, volume=(100, 5_000), last=None,
              tick=0.25):
    """Long-format bars of ``names`` at ``times``: one integer random walk in ticks for the front, and each later
    contract ``carry`` ticks above the one before (plus its own small integer noise), so every price is exact. A
    contract has no bar at or after its last trade (``last``: name -> µs)."""
    n = len(times)
    base = start_tick + np.cumsum(rng.integers(-step, step + 1, n))
    rows = []
    for j, name in enumerate(names):
        noise = rng.integers(-3, 4, n)
        c = base + j * carry + noise
        o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n)
        h = np.maximum(o, c) + rng.integers(0, 6, n)
        lo_ = np.minimum(o, c) - rng.integers(0, 6, n)
        v = rng.integers(volume[0], volume[1], n)
        for i in range(n):
            if last is not None and times[i] >= last[name]:
                continue
            rows.append((pd.Timestamp(int(times[i]), unit="us", tz="UTC"), name, o[i] * tick, h[i] * tick,
                         lo_[i] * tick, c[i] * tick, float(v[i])))
    return pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])


def chain_df(chain):
    """A chain's bars back in long format."""
    return pd.DataFrame({"t": pd.to_datetime(chain.t.astype(np.int64), unit="us", utc=True),
                         "contract": [chain.contracts[k] for k in chain.k],
                         **{c: chain.values[c] for c in ("open", "high", "low", "close", "volume")}})


def last_of(tb) -> dict:
    return dict(zip(tb["contract"], tb["last_trade"]))


def _close(close: Price) -> Price:
    return close


def _ret(t: Time, close: Price) -> Ratio:
    return adjusted(close) / lag(adjusted(close), 1)


def nq(roll=None, bar="1h", spec=wf.NQ):
    return wf.Futures(spec, roll=roll, bar=bar, calendar=CME)


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        return fn(*a, **k)


def caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        out = fn(*a, **k)
    return out, [str(x.message) for x in w if issubclass(x.category, WeirWarning)]


def z26_chain(bar="1h", start="2026-12-01 00:00", end="2026-12-17 16:00", seed=1, names=("NQZ26", "NQH27"),
              edit=None):
    tb = table()
    bar_us = wf._bar_us(bar)
    times = grid(start, end, bar_us)
    df = make_bars(times, list(names), np.random.default_rng(seed), last=last_of(tb))
    if edit is not None:
        df = edit(df)
    return wf.Chain(df, tb), tb


# =====================================================================================================================
class Compatibility(unittest.TestCase):
    def test_programs_without_futures_are_unchanged(self):
        """Every digest recorded on main before phase 1 (``futures_compat.py``): IR versions, texts,
        fingerprints, outputs, trades, snapshots, compile errors and explanations, on both engines; the only new
        entries are this phase's explanations."""
        import futures_compat
        with open(os.path.join(HERE, "fixtures", "futures_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(futures_compat.digests(), default=lambda v: None if v != v else v))
        import test_calendars
        other = "ar_signal_cal_noxc" if test_calendars.xc is not None else "ar_signal_cal_xc"
        before = {k: v for k, v in before.items() if not k.startswith(other)}
        new = {f"p1_explain_W0{c}" for c in (240, 241, 242, 964, 965, 966, 967, 968, 969)}
        new.add("p1_explain_W0977")  # design 0030's phase 2: a score's interval assumes independent periods
        new |= {"p1_explain_" + c for c in ("W0108", "W0109", "W0110", "W0978", "W0979", "W0981", "W0982")}  # design 0030: training sets
        new |= {f"p1_explain_W0{c}" for c in (226, 227, 228, 229, 921, 922)}  # design 0024: cross-sectional research
        new |= {"p1_explain_W0923", "p1_explain_W0924"}  # design 0026's fragility report (phase 1)
        new.add("p1_explain_W0243")  # design 0038's phase 3: a chain that disagrees with the program's table
        new.add("p1_explain_W0980")  # LUC-165: an old exchange_calendars closes the CME day late
        new.add("p1_explain_W0948")  # LUC-179: a paper run's bars that never came
        new |= {"p1_explain_W0945", "p1_explain_W0946"}  # design 0031: real fills against the model's
        new |= {f"p1_explain_W0{c}" for c in (925, 926, 927, 928, 929)}  # design 0027's dataset ledger
        new |= {f"p1_explain_{c}" for c in ("W0233", "W0952", "W0953", "W0954")}  # design 0036's phase 3: sizing
        new |= {f"p1_explain_{c}" for c in ("W0230", "W0231")}  # design 0036's phase 4: trade state
        new |= {f"p1_explain_{c}" for c in ("W0956",)}  # design 0036's phase 5: scaling
        new |= {f"p1_explain_{c}" for c in ("W0949", "W0957")}  # design 0036, §18: a trade without its stop, a dead entry
        new.add("p1_explain_W0947")  # design 0034, phase 3: a run that was halted
        new.add("p1_explain_W0985")  # design 0034, phase 3: a position without its stop
        new.add("p1_explain_W0986")  # design 0034, phase 3: the broker's position isn't the record's
        new |= {"p1_explain_W0917", "p1_explain_W0919"}  # the documentation check before 0.9.0: two live warnings had no explanation
        # the documentation check before 0.9.0 corrects these explanations
        reworded = {f"p1_explain_W{c:04}" for c in (105, 212, 301, 401, 402, 501, 934)}
        new |= {f"p1_explain_W0{c}" for c in (937, 938, 939, 983, 984)}  # how a table is laid out
        new |= {"p1_explain_W0935", "p1_explain_W0936"}  # design 0028's calendar checks (phase 2)
        self.assertEqual(sorted(set(now) - set(before)), sorted(new))
        self.assertEqual(sorted(set(before) - set(now)), [])
        for name in before:
            if name == "p1_explain_W0217":  # phase 2 says a futures strategy never warns (test_futures_roll checks it)
                continue
            if name in reworded:
                self.assertNotEqual(now[name], before[name])
                continue
            # LUC-150: they name where `restated=` really is; W0913 names liquidations too (0022 §13); W0903: a tick
            # the live panel already had; W0209 says when a Category column must hold codes
            if name in ("p1_explain_W0220", "p1_explain_W0221", "p1_explain_W0903", "p1_explain_W0913",
                        "p1_explain_W0209"):
                continue
            if name in {f"p1_explain_W0{c}" for c in (930, 931, 932, 933)}:  # and the data checks' say that a signal skips them
                continue
            if name == "p1_explain_W0219":  # design 0020's phase 4, merged since: a dividend pushed twice too
                continue
            if name in [f"p1_explain_W021{c}" for c in (4, 5, 6)]:  # design 0020's phase 5: back-adjusted prices
                continue
            # design 0036's phase 5 adds a paragraph to each: test_scaling checks the rest
            if name in ("p1_explain_W0232", "p1_explain_W0405"):
                continue
            with self.subTest(name=name):
                self.assertEqual(now[name], before[name])


# =====================================================================================================================
class Specs(unittest.TestCase):
    def test_the_shipped_specs(self):
        self.assertEqual((wf.NQ.point_value, float(wf.NQ.tick), wf.NQ.months), (20.0, 0.25, "HMUZ"))
        self.assertEqual((wf.MNQ.point_value, float(wf.MNQ.tick)), (2.0, 0.25))
        self.assertEqual((wf.ES.point_value, wf.MES.point_value), (50.0, 5.0))
        self.assertEqual(wf.MNQ.point_value / wf.NQ.point_value, 0.1)
        self.assertEqual(wf.NQ.contract(2026, 12), "NQZ26")
        self.assertEqual(wf.MNQ.contract(2025, 3), "MNQH25")

    def test_the_expiry_is_the_third_friday_at_0930_new_york(self):
        lt = wf.cme_equity_index_expiry(2026, 12, CME)
        self.assertEqual(pd.Timestamp(lt, unit="us", tz="UTC").tz_convert("America/New_York").strftime("%a %Y-%m-%d %H:%M"),
                         "Fri 2026-12-18 09:30")
        self.assertEqual(chi(lt), "2026-12-18 08:30")
        # March 2027's third Friday is the 19th; in summer, New York 09:30 is 13:30 UTC
        self.assertEqual(wf.cme_equity_index_expiry(2027, 6, CME), us("2027-06-18 13:30Z"))

    def test_an_expiry_on_a_holiday_moves_to_the_trading_date_before(self):
        cal = Calendar.session(CHI, "17:00", "16:00", holidays=["2026-12-18"], start="2026-01-01", end="2027-12-31")
        lt = wf.cme_equity_index_expiry(2026, 12, cal)
        self.assertEqual(pd.Timestamp(lt, unit="us", tz="UTC").tz_convert("America/New_York").strftime("%a %d %H:%M"),
                         "Thu 17 09:30")

    def test_listing(self):
        tb = table("2026-09", "2027-06")
        self.assertEqual(list(tb["contract"]), ["NQU26", "NQZ26", "NQH27", "NQM27"])
        self.assertTrue((np.diff(tb["last_trade"].to_numpy()) > 0).all())
        self.assertTrue(tb["first_notice"].isna().all())
        self.assertEqual(tb.attrs["root"], "NQ")
        self.assertEqual(len(wf.NQ.listing(calendar=CME.__class__.session(CHI, "17:00", "16:00", start="2000-01-01",
                                                                          end="2036-01-31"))), 36 * 4)

    def test_cmes_gives_the_same_table(self):
        try:
            import exchange_calendars  # noqa: F401
        except ImportError:
            self.skipTest("exchange_calendars isn't installed")
        a, b = wf.NQ.listing("2024-06", "2027-06"), table("2024-06", "2027-06")
        self.assertEqual(list(a["contract"]), list(b["contract"]))
        self.assertEqual(list(a["last_trade"]), list(b["last_trade"]))

    def test_bad_specs_and_rules(self):
        for kw in ({"point_value": 0, "tick": 0.25}, {"point_value": 20, "tick": 0}, {"point_value": 20, "tick": 0.25,
                                                                                       "months": "HMA"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                wf.Spec("X", **kw)
        for bad in (lambda: wf.Roll.volume(confirm=0), lambda: wf.Roll.before_expiry(days=-1),
                    lambda: wf.Roll.before_expiry(at="25:00"), lambda: wf.Futures(wf.NQ),
                    lambda: wf.Futures(wf.NQ, bar="1W")):
            with self.assertRaises((ValueError, Exception)):
                bad()
        with self.assertRaises(TypeError):
            signal(futures=wf.NQ)(_close)


# =====================================================================================================================
class ChainChecks(unittest.TestCase):
    def setUp(self):
        self.tb = table()
        self.times = grid("2026-12-07 00:00", "2026-12-09 00:00", US_H)
        self.df = make_bars(self.times, ["NQZ26", "NQH27"], np.random.default_rng(3), last=last_of(self.tb))

    def test_a_good_chain(self):
        c = wf.Chain(self.df, self.tb)
        self.assertEqual(len(c), len(self.times))
        self.assertEqual(c.with_bars, {1, 2})
        self.assertEqual(c.contracts[1], "NQZ26")
        f = wf.Chain.from_frames({n: g.drop(columns="contract").set_index("t") for n, g in self.df.groupby("contract")},
                                 self.tb)
        self.assertTrue(np.array_equal(f.t, c.t) and np.array_equal(f.values["close"], c.values["close"]))

    def test_a_duplicate_bar(self):
        df = pd.concat([self.df, self.df.iloc[[5]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "repeats the bar of 'NQ"):
            wf.Chain(df, self.tb)

    def test_a_contract_not_in_the_table(self):
        df = self.df.copy()
        df.loc[3, "contract"] = "NQX26"
        with self.assertRaisesRegex(ValueError, "row 3 is a bar of 'NQX26', which isn't in the contract table"):
            wf.Chain(df, self.tb)

    def test_a_bar_after_the_last_trade(self):
        df = self.df.copy()
        df.loc[0, "contract"] = "NQU26"   # last trade in September
        with self.assertRaisesRegex(ValueError, "row 0, a bar of 'NQU26' .* starts at or after the contract's last"):
            wf.Chain(df, self.tb)

    def test_a_gap_in_the_chain(self):
        tb = table()
        times = grid("2026-12-14 00:00", "2026-12-28 00:00", US_H)
        df = make_bars(times, ["NQZ26", "NQM27"], np.random.default_rng(4), last=last_of(tb))   # no NQH27 at all
        sig = signal(futures=nq())(_close)
        with self.assertRaisesRegex(ValueError, "no bars of NQH27, which is the contract held"):
            sig.backtest(wf.Chain(df, tb))

    def test_a_price_off_the_grid(self):
        df = self.df.copy()
        df.loc[7, "close"] += 0.1
        with self.assertRaisesRegex(ValueError, r"the close of NQ.* is .* off NQ's tick grid \(0.25\)"):
            wf.run(nq(), wf.Chain(df, self.tb))

    def test_the_table_must_be_the_programs_root(self):
        with self.assertRaisesRegex(ValueError, "MNQ's, but the program trades NQ"):
            wf.run(nq(), wf.Chain(self.df.assign(contract="M" + self.df["contract"]), table(spec=wf.MNQ)))


# =====================================================================================================================
def decision(r, i=0):
    """The ``i``-th roll's decision and fill, in Chicago time."""
    row = r.rolls.iloc[i]
    return chi(row["decided"].value // 1000), chi(row["filled"].value // 1000)


class DefaultRule(unittest.TestCase):
    """``Roll.before_expiry(days=8, at="08:30")`` on Z26, whose last trade is Friday 18 December 2026 at 09:30 New
    York: the decision is on Thursday 10 December, on the first bar ending at or after 08:30 Chicago."""

    def test_hourly(self):
        chain, _ = z26_chain()
        r = wf.run(nq(), chain)
        self.assertEqual(len(r.rolls), 1)
        self.assertEqual(decision(r), ("2026-12-10 08:00", "2026-12-10 09:00"))   # 08:00-09:00 ends after 08:30
        row = r.rolls.iloc[0]
        self.assertEqual((row["from"], row["to"], row["forced"], row["reason"]), ("NQZ26", "NQH27", False, "rule"))
        f = r.frame
        d = f.index.get_loc(row["decided"])
        cz, ch = chain.values["close"][(chain.k == 1)], chain.values["close"][(chain.k == 2)]
        tz, th = chain.t[chain.k == 1], chain.t[chain.k == 2]
        at = row["decided"].value // 1000
        self.assertEqual(row["factor"], ch[th == at][0] / cz[tz == at][0])
        # the held contract's own close (the owner's option A on design 0038 phase 2's review; it was the next
        # contract's close, and the broker now divides per-contract rates by the factor at the fill)
        self.assertEqual(f["_margin_close"].iloc[d], cz[tz == at][0])
        self.assertEqual(f["_contract"].iloc[d], 1.0)
        self.assertEqual(f["_contract"].iloc[d + 1], 2.0)
        self.assertEqual(f["_roll"].iloc[d + 1], row["factor"])
        self.assertEqual(f["_roll_old_open"].iloc[d + 1], chain.values["open"][(chain.k == 1) & (chain.t == f.index[d + 1].value // 1000)][0])
        self.assertEqual(f["open"].iloc[d + 1], chain.values["open"][(chain.k == 2) & (chain.t == f.index[d + 1].value // 1000)][0])
        self.assertTrue((f["_roll"].drop(f.index[d + 1]) == 1.0).all())
        # the action: effective at the fill bar's start, known at the decision bar's end
        self.assertEqual(int(r.actions["known_at"][0]), at + US_H)
        self.assertEqual(r.actions["effective"][0], float(f.index[d + 1].value // 1000))

    def test_fifteen_minutes(self):
        chain, _ = z26_chain(bar="15min", start="2026-12-08 00:00", end="2026-12-12 00:00")
        r = wf.run(nq(bar="15min"), chain)
        self.assertEqual(decision(r), ("2026-12-10 08:15", "2026-12-10 08:30"))   # 08:15-08:30 ends at 08:30

    def test_daily(self):
        chain, _ = z26_chain(bar="1D", start="2026-11-20 00:00", end="2026-12-17 16:00")
        r = wf.run(nq(bar="1D"), chain)
        # the daily bar of the session labelled the 10th, from 17:00 on the 9th, ends after 08:30 on the 10th
        self.assertEqual(decision(r), ("2026-12-09 17:00", "2026-12-10 17:00"))

    def test_a_roll_date_on_a_holiday(self):
        cal = Calendar.session(CHI, "17:00", "16:00", holidays=["2026-12-10"], start="2024-01-01", end="2029-12-31")
        tb = wf.NQ.listing("2026-09", "2027-12", calendar=cal)
        times = grid("2026-12-01 00:00", "2026-12-17 16:00", US_H, cal)
        chain = wf.Chain(make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(2), last=last_of(tb)), tb)
        r = wf.run(wf.Futures(wf.NQ, bar="1h", calendar=cal), chain)
        self.assertEqual(decision(r), ("2026-12-09 08:00", "2026-12-09 09:00"))

    def test_a_missing_decision_bar(self):
        drop = us("2026-12-10 08:00")
        chain, _ = z26_chain(edit=lambda df: df[df["t"] != pd.Timestamp(drop, unit="us", tz="UTC")])
        r = wf.run(nq(), chain)
        self.assertEqual(decision(r), ("2026-12-10 09:00", "2026-12-10 10:00"))   # the next row that arrives

    def test_session_end(self):
        chain, _ = z26_chain()
        r = wf.run(nq(wf.Roll.before_expiry(at="session_end")), chain)
        # the session's last bar, 15:00-16:00; the fill at the next session's open, 17:00
        self.assertEqual(decision(r), ("2026-12-10 15:00", "2026-12-10 17:00"))

    def test_the_first_contract_held(self):
        tb = table()
        times = grid("2026-12-17 18:00", "2027-01-10 00:00", US_H)
        chain = wf.Chain(make_bars(times, ["NQH27", "NQM27"], np.random.default_rng(5), last=last_of(tb)), tb)
        r = wf.run(nq(), chain)
        self.assertEqual(r.frame["_contract"].iloc[0], 2.0)   # Z26's cutoff has passed: H27
        self.assertEqual(len(r.rolls), 0)

    def test_a_first_row_after_the_roll_date_rolls_at_once(self):
        chain, _ = z26_chain(start="2026-12-14 00:00")
        r = wf.run(nq(), chain)
        self.assertEqual(r.rolls.iloc[0]["decided_row"], 0)


class BarLength(unittest.TestCase):
    """``bar=`` must be the bars' length: rows closer than it would make the rules read a bar's end, and what is known
    then, too late (review of phase 1). Refused, as design 0023 refuses event inputs' rows closer than their bar."""

    def fifteen(self, oi=False):
        chain, tb = z26_chain(bar="15min", start="2026-12-07 00:00", end="2026-12-11 16:00")
        if not oi:
            return chain, tb
        times = grid("2026-12-07 00:00", "2026-12-11 16:00", wf._bar_us("15min"))
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(1), last=last_of(tb))
        return wf.Chain(df.assign(open_interest=np.where(df["contract"] == "NQZ26", 100.0, 150.0)), tb), tb

    def test_fifteen_minute_bars_declared_hourly(self):
        for rule in (wf.Roll.open_interest(), wf.Roll.before_expiry(), wf.Roll.volume()):
            with self.subTest(rule=rule):
                chain, _ = self.fifteen(oi=True)
                with self.assertRaisesRegex(ValueError, r"chain bars of NQZ26: bars at .* are 15 minutes apart, "
                                                        r"closer than the chain's bar='1h'"):
                    wf.run(nq(rule), chain)

    def test_fifteen_minute_bars_declared_daily(self):
        chain, _ = self.fifteen(oi=True)
        with self.assertRaisesRegex(ValueError, r"are both in the session of trading date 2026-12-0\d, but "
                                                r"bar='1D' declares one bar per session"):
            wf.run(nq(wf.Roll.open_interest(), bar="1D"), chain)

    def test_contracts_on_offset_grids(self):
        """Each contract's bars an hour apart, but on grids 30 minutes apart: the program's rows are 30 minutes
        apart."""
        tb = table()
        times = grid("2026-12-07 00:00", "2026-12-09 00:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(3), last=last_of(tb))
        h = df["contract"] == "NQH27"
        df.loc[h, "t"] = df.loc[h, "t"] + pd.Timedelta(minutes=30)
        with self.assertRaisesRegex(ValueError, "chain rows: bars at .* are 30 minutes apart"):
            wf.run(nq(), wf.Chain(df, tb))

    def test_every_roll_is_known_by_its_fill(self):
        for seed in range(12):
            for bar in ("1h", "15min", "1D"):
                with self.subTest(seed=seed, bar=bar):
                    chain, _, _ = random_chain(700 + seed, bar=bar, missing=0.05)
                    r = quiet(wf.run, nq(bar=bar), chain)
                    self.assertTrue((r.actions["known_at"].to_numpy() <= r.actions["effective"].to_numpy()).all())
                    if len(r.rolls):
                        fills = t_us(r.rolls["filled"])
                        decided = t_us(r.rolls["decided"])
                        self.assertTrue((decided < fills).all())


class DailyBars(unittest.TestCase):
    """A daily bar ends at its session's close (16:00 Chicago), not 24 hours after it opens (17:00 the day before):
    the backstop and the expiry read the session's close (review of phase 1)."""

    def test_the_backstop(self):
        """The volume rule never fires: §3.3's cutoff is Thursday 17 December 16:00, the close of Thursday's daily
        bar, so the roll is decided on Thursday's bar (17:00 Wednesday to 16:00 Thursday) and filled at Friday's
        open (17:00 Thursday)."""
        tb = table()
        times = grid("2026-11-20 00:00", "2026-12-21 00:00", wf._bar_us("1D"))
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(8), last=last_of(tb))
        df["volume"] = np.where(df["contract"] == "NQZ26", 1000.0, 10.0)
        r = wf.run(nq(wf.Roll.volume(), bar="1D"), wf.Chain(df, tb))
        self.assertEqual(decision(r), ("2026-12-16 17:00", "2026-12-17 17:00"))
        self.assertEqual(int(r.actions["known_at"][0]), us("2026-12-17 16:00"))   # Thursday's bar's close

    def test_the_expiry(self):
        """Z26 alone: the deadline is Friday 08:30. Thursday's bar ends at 16:00 Thursday, before it, and Friday's
        at 16:00 Friday, after it, so the position is closed at the open of Thursday's bar (17:00 Wednesday), the
        last bar that can trade: decided at Wednesday's close."""
        tb = table("2026-09", "2026-12")
        times = grid("2026-12-01 00:00", "2026-12-17 16:00", wf._bar_us("1D"))
        chain = wf.Chain(make_bars(times, ["NQZ26"], np.random.default_rng(9), last=last_of(tb)), tb)
        r = wf.run(nq(bar="1D"), chain)
        exp = r.frame.index[r.frame["_expire"] == 1.0]
        self.assertEqual([chi(t_us(x)) for x in exp], ["2026-12-16 17:00"])

    def test_a_bar_on_a_date_the_calendar_has_no_session_for(self):
        """A vendor's daily bar on Good Friday 2027 (26 March), a holiday of the calendar: it starts between two
        sessions, so it is refused, naming the date and the fix (review of phase 1: it was read as Monday's session's
        and refused as "in the same session" as Monday's bar, three days later)."""
        tb = table("2027-03", "2027-12")
        times = list(grid("2027-03-15 00:00", "2027-04-02 00:00", wf._bar_us("1D")))
        good_friday = us("2027-03-25 17:00")
        self.assertNotIn(good_friday, times)
        times = np.array(sorted(times + [good_friday]), dtype=np.int64)
        chain = wf.Chain(make_bars(times, ["NQH27", "NQM27"], np.random.default_rng(4), last=last_of(tb)), tb)
        with self.assertRaisesRegex(ValueError, r"chain bars of NQM27: the daily bar at 2027-03-25 22:00:00\+00:00 "
                                                r"\(2027-03-25 17:00 in America/Chicago\) starts between two "
                                                r"sessions of the calendar 'CME'.*trading date 2027-03-29.*give "
                                                r"`Futures\(..., calendar=\)` a calendar with that session"):
            wf.run(nq(bar="1D"), chain)
        traded = Calendar.session(CHI, "17:00", "16:00", start="2024-01-01", end="2029-12-31")   # no holiday
        ok = wf.run(wf.Futures(wf.NQ, bar="1D", calendar=traded), wf.Chain(chain_df(chain), tb))
        self.assertIn(pd.Timestamp(good_friday, unit="us", tz="UTC"), ok.frame.index)

    def test_across_a_dst_change(self):
        """Daily bars 23 or 25 hours apart around a DST change are one per session: accepted."""
        tb = table("2027-03", "2027-12")
        times = grid("2027-03-01 00:00", "2027-03-31 00:00", wf._bar_us("1D"))
        self.assertTrue(len(set(np.diff(times) // US_H)) > 1)
        chain = wf.Chain(make_bars(times, ["NQH27", "NQM27"], np.random.default_rng(4), last=last_of(tb)), tb)
        self.assertEqual(decision(wf.run(nq(bar="1D"), chain)), ("2027-03-10 17:00", "2027-03-11 17:00"))


class VolumeRule(unittest.TestCase):
    def chain(self, ahead):
        """Z26 and H27 from Monday 30 November; on each session in ``ahead`` H27 trades more than Z26."""
        tb = table()
        times = grid("2026-11-29 17:00", "2026-12-17 16:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(6), last=last_of(tb))
        sess = [chi(t)[:10] for t in (t_us(df["t"]) + 7 * US_H)]   # 17:00 starts the next date
        z = df["contract"] == "NQZ26"
        df.loc[z, "volume"] = 1000.0
        df.loc[~z, "volume"] = [1500.0 if s in ahead else 500.0 for s, zz in zip(sess, z) if not zz]
        return wf.Chain(df, tb), df

    def test_confirm_two_with_a_session_that_flips_back(self):
        chain, _ = self.chain({"2026-12-02", "2026-12-04", "2026-12-07"})
        r = wf.run(nq(wf.Roll.volume(confirm=2)), chain)
        # 2nd ahead, 3rd not (flips back), 4th and 7th (the next session) ahead: decided at the 7th's last bar
        self.assertEqual(decision(r), ("2026-12-07 15:00", "2026-12-07 17:00"))
        r1 = wf.run(nq(wf.Roll.volume(confirm=1)), chain)
        self.assertEqual(decision(r1), ("2026-12-02 15:00", "2026-12-02 17:00"))

    def test_the_volume_rule_compares_whole_sessions(self):
        """H27 trades more than Z26 in the first hours of the 2nd's session only. With two such hours the session
        as a whole is Z26's (2 x 3000 + 21 x 500 < 23 x 1000): no roll, though the volume so far was H27's after
        17:00. With eight such hours (8 x 3000 + 15 x 500 > 23 x 1000) the session's close decides."""
        tb = table()
        times = grid("2026-11-29 17:00", "2026-12-04 16:00", US_H)
        base = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(6), last=last_of(tb))
        base["volume"] = np.where(base["contract"] == "NQZ26", 1000.0, 500.0)
        start = us("2026-12-01 17:00")
        for hours, want in ((2, None), (8, ("2026-12-02 15:00", "2026-12-02 17:00"))):
            with self.subTest(hours=hours):
                df = base.copy()
                t = t_us(df["t"])
                early = (df["contract"] == "NQH27").to_numpy() & (t >= start) & (t < start + hours * US_H)
                df.loc[early, "volume"] = 3000.0
                r = wf.run(nq(wf.Roll.volume()), wf.Chain(df, tb))
                if want is None:
                    self.assertEqual(len(r.rolls), 0)
                else:
                    self.assertEqual(decision(r), want)


class OpenInterestRule(unittest.TestCase):
    def frame(self):
        tb = table()
        times = grid("2026-11-29 17:00", "2026-12-17 16:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(7), last=last_of(tb))
        sess = [chi(t)[:10] for t in (t_us(df["t"]) + 7 * US_H)]
        # H27's open interest passes Z26's on the trading date of the 8th
        df["open_interest"] = [100.0 if c == "NQZ26" else (150.0 if s >= "2026-12-08" else 50.0)
                               for c, s in zip(df["contract"], sess)]
        return df, tb

    def test_a_column_stamped_on_its_trade_date_rolls_a_session_later(self):
        df, tb = self.frame()
        r, w = caught(wf.run, nq(wf.Roll.open_interest()), wf.Chain(df, tb))
        # the 8th's value is published at 08:30 on the 9th: seen at the 9th's close
        self.assertEqual(decision(r), ("2026-12-09 15:00", "2026-12-09 17:00"))
        self.assertTrue(r.oi_column)

    def test_real_known_at(self):
        df, tb = self.frame()
        oi = pd.DataFrame({"contract": ["NQZ26", "NQH27", "NQH27"],
                           "known_at": [pd.Timestamp(us(s), unit="us", tz="UTC") for s in
                                        ("2026-11-30 08:30", "2026-11-30 08:30", "2026-12-08 14:00")],
                           "open_interest": [100.0, 50.0, 150.0]})
        r = wf.run(nq(wf.Roll.open_interest()), wf.Chain(df.drop(columns="open_interest"), tb, open_interest=oi))
        self.assertEqual(decision(r), ("2026-12-08 15:00", "2026-12-08 17:00"))   # known during the 8th
        self.assertFalse(r.oi_column)

    def test_w0965_once(self):
        df, tb = self.frame()
        sig = signal(futures=nq(wf.Roll.open_interest()))(_close)
        _, w = caught(sig.backtest, wf.Chain(df, tb))
        self.assertEqual(sum("W0965" in m for m in w), 1)

    def test_no_open_interest(self):
        df, tb = self.frame()
        with self.assertRaisesRegex(KeyError, "needs open interest"):
            wf.run(nq(wf.Roll.open_interest()), wf.Chain(df.drop(columns="open_interest"), tb))


class Backstop(unittest.TestCase):
    def test_a_rule_that_never_fires(self):
        """The volume rule with H27 always behind: decided on the bar ending at or before Thursday 17 December
        16:00 Chicago (the session before Friday's, which holds the 08:30 deadline), filled at 17:00."""
        tb = table()
        times = grid("2026-12-10 00:00", "2026-12-21 00:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(8), last=last_of(tb))
        df["volume"] = np.where(df["contract"] == "NQZ26", 1000.0, 10.0)
        sig = signal(futures=nq(wf.Roll.volume()))(_close)
        r = wf.run(nq(wf.Roll.volume()), wf.Chain(df, tb))
        self.assertEqual(decision(r), ("2026-12-17 15:00", "2026-12-17 17:00"))
        self.assertEqual((bool(r.rolls.iloc[0]["forced"]), r.rolls.iloc[0]["reason"]), (True, "backstop"))
        _, w = caught(sig.backtest, wf.Chain(df, tb))
        self.assertEqual([m[:40] for m in w if "W0964" in m], ["W0964: `_close`: 1 roll forced by the ba"])

    def test_exit_before_two(self):
        tb = table()
        times = grid("2026-12-10 00:00", "2026-12-21 00:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(8), last=last_of(tb))
        df["volume"] = np.where(df["contract"] == "NQZ26", 1000.0, 10.0)
        r = wf.run(nq(wf.Roll.volume(exit_before=2)), wf.Chain(df, tb))
        self.assertEqual(decision(r), ("2026-12-16 15:00", "2026-12-16 17:00"))


class Waits(unittest.TestCase):
    def test_a_missing_next_close_defers_the_decision(self):
        at = pd.Timestamp(us("2026-12-10 08:00"), unit="us", tz="UTC")
        chain, _ = z26_chain(edit=lambda df: df[~((df["t"] == at) & (df["contract"] == "NQH27"))])
        sig = signal(futures=nq())(_close)
        r = wf.run(nq(), chain)
        self.assertEqual(decision(r), ("2026-12-10 09:00", "2026-12-10 10:00"))
        self.assertEqual(r.deferred, 1)
        _, w = caught(sig.backtest, chain)
        self.assertEqual(sum("W0966" in m and "waited 1 bar " in m for m in w), 1)

    def test_a_non_positive_close_deferred_then_forced_with_no_factor(self):
        def edit(df):
            h = (df["contract"] == "NQH27") & (df["t"] >= pd.Timestamp(us("2026-12-10 00:00"), unit="us", tz="UTC"))
            df = df.copy()
            df.loc[h, "close"] = np.where(np.arange(h.sum()) % 2 == 0, 0.0, -5.0)
            return df
        chain, _ = z26_chain(end="2026-12-18 08:00", edit=edit)
        r = wf.run(nq(), chain)
        self.assertEqual(decision(r), ("2026-12-17 15:00", "2026-12-17 17:00"))
        row = r.rolls.iloc[0]
        self.assertTrue(np.isnan(row["factor"]))
        self.assertEqual((bool(row["forced"]), row["reason"]), (True, "backstop, no factor"))
        self.assertGreater(r.deferred, 100)

        @signal(futures=nq())
        def a(t: Time, close: Price) -> dict:
            return {"ret": adjusted(close) / lag(adjusted(close), 1), "c": close}
        out, w = caught(a.backtest, chain)
        fill = out.index.get_loc(row["filled"])
        self.assertFalse(out["ret"].iloc[fill - 5:fill].isna().any())
        self.assertTrue(out["ret"].iloc[fill:].isna().all())        # the adjusted series is NaN from the fill
        self.assertFalse(out["c"].iloc[fill:].isna().any())
        self.assertTrue(any("W0964" in m and "no factor" in m for m in w))

    def test_a_fill_carried_while_the_next_contract_has_no_open(self):
        gone = [pd.Timestamp(us(s), unit="us", tz="UTC") for s in ("2026-12-10 09:00", "2026-12-10 10:00")]
        chain, _ = z26_chain(edit=lambda df: df[~(df["t"].isin(gone) & (df["contract"] == "NQH27"))])
        r = wf.run(nq(), chain)
        self.assertEqual(decision(r), ("2026-12-10 08:00", "2026-12-10 11:00"))
        self.assertEqual((r.carried, int(r.rolls.iloc[0]["carried"])), (2, 2))
        f = r.frame
        for g in gone:   # the old contract is still the one held, and its bars are the inputs
            self.assertEqual(f.loc[g, "_contract"], 1.0)
            self.assertEqual(f.loc[g, "close"], chain.values["close"][(chain.k == 1) & (chain.t == g.value // 1000)][0])
        sig = signal(futures=nq())(_close)
        _, w = caught(sig.backtest, chain)
        self.assertEqual(sum("W0969" in m and "waited 2 bars" in m for m in w), 1)

    def test_a_fill_carried_to_the_deadline_closes_at_expiry(self):
        after = pd.Timestamp(us("2026-12-10 08:00"), unit="us", tz="UTC")
        back = pd.Timestamp(us("2026-12-18 09:00"), unit="us", tz="UTC")

        def edit(df):
            h = (df["contract"] == "NQH27") & (df["t"] > after) & (df["t"] < back)
            return df[~h]
        chain, _ = z26_chain(end="2026-12-21 12:00", edit=edit)
        r = wf.run(nq(), chain)
        f = r.frame
        # Z26's deadline is Friday 08:30: the last bar that can still be followed by one ending by then is
        # 05:00-06:00 (06:00 + 2h <= 08:30 < 06:00 + 3h... the decision is at the close of the bar starting 06:00),
        # so `_expire` is on the next bar, 07:00-08:00, which ends before the deadline
        exp = f.index[f["_expire"] == 1.0]
        self.assertEqual([chi(x.value // 1000) for x in exp], ["2026-12-18 07:00"])
        self.assertEqual(decision(r), ("2026-12-10 08:00", "2026-12-18 09:00"))
        self.assertTrue(np.isnan(f.loc[back, "_roll_old_open"]))   # the old contract was closed at expiry
        self.assertEqual(f.loc[back, "_contract"], 2.0)

    def test_the_last_contract_with_no_next(self):
        tb = table("2026-09", "2026-12")
        times = grid("2026-12-14 00:00", "2026-12-18 08:00", US_H)
        chain = wf.Chain(make_bars(times, ["NQZ26"], np.random.default_rng(9), last=last_of(tb)), tb)
        r = wf.run(nq(), chain)
        self.assertEqual(len(r.rolls), 0)
        exp = r.frame.index[r.frame["_expire"] == 1.0]
        self.assertEqual([chi(x.value // 1000) for x in exp], ["2026-12-18 07:00"])

    def test_never_back(self):
        """The volume rule rolls Z26 into H27; Z26's volume is larger again afterwards, and the chain stays on
        H27."""
        tb = table()
        times = grid("2026-11-29 17:00", "2026-12-17 16:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27", "NQM27"], np.random.default_rng(10), last=last_of(tb))
        cut = pd.Timestamp(us("2026-12-03 16:00"), unit="us", tz="UTC")
        z, h = df["contract"] == "NQZ26", df["contract"] == "NQH27"
        df.loc[z, "volume"] = np.where(df.loc[z, "t"] < cut, 100.0, 9000.0)
        df.loc[h, "volume"] = 1000.0
        df.loc[df["contract"] == "NQM27", "volume"] = 1.0
        r = wf.run(nq(wf.Roll.volume()), wf.Chain(df, tb))
        self.assertEqual(list(r.rolls["from"]), ["NQZ26"])
        self.assertTrue((np.diff(r.frame["_contract"].to_numpy()) >= 0).all())


# =====================================================================================================================
def random_chain(seed, *, bar="1h", missing=0.0, n_contracts=None, every_contract=False, oi=False):
    """A random chain: 2 to 5 quarterly contracts of NQ from a random start, hourly bars in CME sessions, carry
    positive, negative or zero, bars missing at random (``missing``), each contract's bars from about three weeks
    before it becomes the front (or all listed contracts, ``every_contract``)."""
    rng = np.random.default_rng(seed)
    tb = table("2026-06", "2028-12")
    n = int(rng.integers(2, 6)) if n_contracts is None else n_contracts
    first = int(rng.integers(0, 3))
    names = list(tb["contract"][first:first + n])
    lt = last_of(tb)
    start = pd.Timestamp(lt[names[0]], unit="us", tz="UTC").tz_convert(CHI) - pd.Timedelta(days=int(rng.integers(12, 40)))
    end = pd.Timestamp(lt[names[-1]], unit="us", tz="UTC").tz_convert(CHI) - pd.Timedelta(days=int(rng.integers(1, 20)))
    bar_us = wf._bar_us(bar)
    times = grid(start.strftime("%Y-%m-%d %H:%M"), end.strftime("%Y-%m-%d %H:%M"), bar_us)
    carry = int(rng.choice([1100, -400, 0, 60]))
    df = make_bars(times, names, rng, carry=carry, start_tick=int(rng.integers(30_000, 90_000)), last=lt)
    if not every_contract:   # a contract's bars from three weeks before the previous one's last trade
        keep = np.ones(len(df), dtype=bool)
        for j, nm in enumerate(names[1:], 1):
            begin = lt[names[j - 1]] - 21 * 24 * US_H
            keep &= ~((df["contract"] == nm).to_numpy() & (t_us(df["t"]) < begin))
        df = df[keep]
    if missing:
        df = df[rng.random(len(df)) >= missing]
    if oi:
        df = df.assign(open_interest=rng.integers(1_000, 100_000, len(df)).astype(np.float64))
    return wf.Chain(df.reset_index(drop=True), tb), df.reset_index(drop=True), tb


def oracle_default(chain: wf.Chain, bar_us, days=8, at=(8, 30)):
    """Design 0038's default rule from the table and the bars, with none of the stage's code: for each contract
    held, the decision is at the first row (one where the held or the next contract has a bar) whose end reaches
    ``at`` on the date ``days`` before the last trade (the trading date before it if it isn't one) and where both
    closes are positive; the fill at the next row where both have an open; the factor the ratio of the decision
    bar's closes. Returns [(decided, filled, factor)] and each row's held contract index."""
    bars = {}
    for t, k, o, c in zip(chain.t, chain.k, chain.values["open"], chain.values["close"]):
        bars.setdefault(float(t), {})[int(k)] = (o, c)
    times = sorted(bars)
    lts = chain.last_trade
    zone = pd.Timestamp(0, tz=CHI).tz

    import functools

    @functools.lru_cache(maxsize=None)
    def instant(k):
        d = pd.Timestamp(int(lts[k]), unit="us", tz="UTC").tz_convert(CHI).date() - dt.timedelta(days=days)
        while not CME.sessions(d, d):
            d -= dt.timedelta(days=1)
        return pd.Timestamp(dt.datetime(d.year, d.month, d.day, *at)).tz_localize(zone).value // 1000

    @functools.lru_cache(maxsize=None)
    def cutoff(k):
        dl = lts[k]
        ses = CME.sessions(pd.Timestamp(int(dl), unit="us", tz="UTC").date() - dt.timedelta(days=10),
                           pd.Timestamp(int(dl), unit="us", tz="UTC").date() + dt.timedelta(days=3))
        i = next(j for j, s in enumerate(ses) if s[1] >= dl)
        return ses[i - 1][1]

    t0 = times[0]
    h = next(k for k in range(len(lts)) if lts[k] > t0 and cutoff(k) > t0 + bar_us)
    out, held, pending = [], {}, None
    for t in times:
        row = bars[t]
        if h not in row and h + 1 not in row:
            continue
        if pending is not None:
            if h in row and h + 1 in row and np.isfinite(row[h][0]) and np.isfinite(row[h + 1][0]):
                out.append((pending[0], t, pending[1]))
                h, pending = h + 1, None
        held[t] = h
        if pending is None and h + 1 < len(lts):
            ch = row[h][1] if h in row else np.nan
            cn = row[h + 1][1] if h + 1 in row else np.nan
            due = t + bar_us >= instant(h) or t + 2 * bar_us > cutoff(h)
            if due and ch > 0 and cn > 0:
                pending = (t, cn / ch)
    return out, held


class Oracle(unittest.TestCase):
    def test_the_default_rule_against_an_independent_oracle(self):
        n_rolls = 0
        for seed in range(30):
            with self.subTest(seed=seed):
                chain, _, _ = random_chain(100 + seed, missing=0.08 if seed % 2 else 0.0)
                r = quiet(wf.run, nq(), chain)
                want, held = oracle_default(chain, US_H)
                got = [(float(row["decided"].value // 1000), float(row["filled"].value // 1000), row["factor"])
                       for _, row in r.rolls.iterrows()]
                self.assertEqual(got, want)
                f = r.frame
                self.assertEqual(dict(zip((t_us(f.index)).astype(float), f["_contract"])),
                                 {t: float(k) for t, k in held.items()})
                n_rolls += len(got)
        self.assertGreater(n_rolls, 40)

    def test_adjusted_close_against_the_schedule(self):
        """``adjusted(close)`` is the held contract's close over the product of the factors filled so far, bit for
        bit; ``as_traded`` of it is the close up to one rounding."""
        @signal(futures=nq())
        def a(t: Time, close: Price) -> dict:
            return {"adj": as_traded(adjusted(close)) / close, "ratio": adjusted(close) / lag(adjusted(close), 1)}

        @signal(futures=nq())
        def b(t: Time, close: Price) -> Price:
            return as_traded(lag(adjusted(close), 1))
        for seed in range(10):
            with self.subTest(seed=seed):
                chain, _, _ = random_chain(200 + seed, missing=0.05)
                r = quiet(wf.run, nq(), chain)
                f = r.frame
                m = np.ones(len(f))
                for _, row in r.rolls.iterrows():
                    m[int(row["filled_row"]):] = m[int(row["filled_row"]):] * row["factor"]
                c = f["close"].to_numpy()
                adj = c * 1.0 / m
                out = quiet(a.backtest, chain)
                with np.errstate(invalid="ignore"):
                    want = adj[1:] / adj[:-1]
                np.testing.assert_array_equal(out["ratio"].to_numpy()[1:], want)
                self.assertTrue(np.allclose(out["adj"].dropna(), 1.0, rtol=0, atol=1e-15))
                prev = quiet(b.backtest, chain).to_numpy()
                ok = ~np.isnan(prev)
                np.testing.assert_allclose(prev[ok], (np.r_[np.nan, adj[:-1]] * m)[ok], rtol=1e-15)


# =====================================================================================================================
@signal(futures=nq())
def _probe(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, chain_volume: Volume) -> dict:
    a = adjusted(close)
    return {"a": a / ema(a, 10), "up": adjusted(high) > rolling_max(lag(adjusted(high), 1), 5),
            "stop": as_traded(rolling_min(adjusted(low), 5)), "rng": rolling_mean(high - low, 7),
            "cv": rolling_mean(chain_volume, 3), "c": close, "bear": lag(close < open, 3)}


def outputs_at(sig, chain):
    out = quiet(sig.backtest, chain)
    return out


class Causality(unittest.TestCase):
    def perturb(self, df, cut, rng, oi=False):
        """Every contract's bars after ``cut`` changed: new prices on the grid, new volumes, and open interest."""
        df = df.copy()
        late = t_us(df["t"]) > cut
        n = int(late.sum())
        for c in ("open", "high", "low", "close"):
            df.loc[late, c] = df.loc[late, c].to_numpy() + rng.integers(-400, 401, n) * 0.25
        df.loc[late, "high"] = np.maximum.reduce([df.loc[late, c].to_numpy() for c in ("open", "high", "low",
                                                                                        "close")])
        df.loc[late, "volume"] = rng.integers(1, 10_000, n).astype(np.float64)
        if oi:
            df.loc[late, "open_interest"] = rng.integers(1, 100_000, n).astype(np.float64)
        return df

    def test_later_bars_never_change_earlier_outputs(self):
        for seed in range(16):
            rule = [wf.Roll.before_expiry(), wf.Roll.volume(confirm=1 + seed % 3), wf.Roll.open_interest(),
                    wf.Roll.before_expiry(at="session_end")][seed % 4]
            with self.subTest(seed=seed, rule=rule):
                chain, df, tb = random_chain(300 + seed, missing=0.05, oi=True)
                rng = np.random.default_rng(seed)
                f = nq(rule)
                sig = signal(futures=f)(_probe.fn)
                base = quiet(wf.run, f, chain)
                out = outputs_at(sig, chain)
                times = t_us(base.frame.index)
                around = [times[int(i)] for i in np.r_[base.rolls["decided_row"], base.rolls["filled_row"]]
                          if 0 < int(i) < len(times) - 1]
                for cut in list(rng.choice(times[10:-10], 2, replace=False)) + around:
                    alt_df = self.perturb(df, int(cut), rng, oi=True)
                    alt_chain = wf.Chain(alt_df, tb)
                    alt = quiet(wf.run, f, alt_chain)
                    keep = times <= cut
                    a_keep = (t_us(alt.frame.index)) <= cut
                    pd.testing.assert_frame_equal(base.frame[keep], alt.frame[a_keep])
                    pd.testing.assert_frame_equal(out[keep], outputs_at(sig, alt_chain)[a_keep])
                    dec = base.rolls[t_us(base.rolls["decided"]) <= cut]
                    adec = alt.rolls[t_us(alt.rolls["decided"]) <= cut]
                    pd.testing.assert_frame_equal(dec[["from", "decided", "factor"]].reset_index(drop=True),
                                                  adec[["from", "decided", "factor"]].reset_index(drop=True))

    def test_later_open_interest_events_never_change_earlier_outputs(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                chain, df, tb = random_chain(400 + seed)
                rng = np.random.default_rng(seed)
                t_all = np.unique(t_us(df["t"]))
                n = 60
                ev = pd.DataFrame({"contract": rng.choice(tb["contract"][2:8], n),
                                   "known_at": rng.choice(t_all, n) + rng.integers(0, 3, n) * US_H // 2,
                                   "open_interest": rng.integers(1, 1000, n).astype(np.float64)})
                f = nq(wf.Roll.open_interest())
                sig = signal(futures=f)(_probe.fn)
                ch = wf.Chain(df, tb, open_interest=ev)
                base, out = quiet(wf.run, f, ch), outputs_at(sig, ch)
                times = t_us(base.frame.index)
                cut = int(rng.choice(times[20:-20]))
                later = ev["known_at"] > cut + US_H     # not yet known at the end of the bar starting at `cut`
                alt = ev.copy()
                alt.loc[later, "open_interest"] = rng.integers(1, 1000, int(later.sum())).astype(np.float64)
                alt.loc[later, "known_at"] = alt.loc[later, "known_at"] + rng.integers(0, 50, int(later.sum())) * US_H
                ach = wf.Chain(df, tb, open_interest=alt)
                a2 = quiet(wf.run, f, ach)
                keep = times <= cut
                pd.testing.assert_frame_equal(base.frame[keep], a2.frame[(t_us(a2.frame.index))
                                                                         <= cut])
                pd.testing.assert_frame_equal(out[keep], outputs_at(sig, ach)[keep[:len(out)]])

    def test_a_far_deferred_contracts_bars_change_nothing(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                chain, df, tb = random_chain(500 + seed, n_contracts=3)
                f = nq()
                base = quiet(wf.run, f, chain)
                out = outputs_at(signal(futures=f)(_probe.fn), chain)
                # bars of the contracts two and three after the one held, at random times while it is held
                rng = np.random.default_rng(seed)
                t = t_us(base.frame.index)
                held = base.frame["_contract"].to_numpy().astype(int)
                extra = []
                for i in rng.choice(len(t), min(200, len(t)), replace=False):
                    for k in (held[i] + 2, held[i] + 3):
                        if k < len(tb) and t[i] + US_H < tb["last_trade"][k]:
                            p = float(rng.integers(40_000, 90_000)) * 0.25
                            extra.append((pd.Timestamp(int(t[i]), unit="us", tz="UTC"), tb["contract"][k], p, p, p, p,
                                          5.0))
                # and at times no contract held or next has a bar
                more = pd.DataFrame(extra, columns=df.columns[:7])
                ch = wf.Chain(pd.concat([df, more], ignore_index=True), tb)
                alt = quiet(wf.run, f, ch)
                pd.testing.assert_frame_equal(base.frame, alt.frame)
                pd.testing.assert_frame_equal(out, outputs_at(signal(futures=f)(_probe.fn), ch))

    def test_invariance_to_a_price_scale(self):
        """Degree-0 outputs (ratios, comparisons) are the same on a chain whose every price is doubled."""
        @signal(futures=nq())
        def deg0(t: Time, open: Price, high: Price, low: Price, close: Price) -> dict:
            a = adjusted(close)
            return {"r": a / lag(a, 4), "x": a > ema(a, 8), "z": (a - rolling_mean(a, 9)) / rolling_std(a, 9),
                    "bar": (close - open) / open, "w": (high - low) / close}
        for seed in range(6):
            with self.subTest(seed=seed):
                chain, df, tb = random_chain(600 + seed, missing=0.05)
                two = df.copy()
                for c in ("open", "high", "low", "close"):
                    two[c] = two[c] * 2.0
                a = quiet(deg0.backtest, chain)
                b = quiet(deg0.backtest, wf.Chain(two, tb))
                np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)


# =====================================================================================================================
def compile_error(fn, *, futures=None, kind="signal"):
    f = nq() if futures is None else futures
    try:
        if kind == "signal":
            signal(futures=f)(fn)
        else:
            strategy(futures=f)(fn)
    except WeirError as e:
        return e
    return None


class W0240(unittest.TestCase):
    OPS = {
        "lag": lambda x: lag(x, 5), "diff": lambda x: diff(x, 1), "rolling_mean": lambda x: rolling_mean(x, 5),
        "rolling_sum": lambda x: rolling_sum(x, 5), "rolling_min": lambda x: rolling_min(x, 5),
        "rolling_max": lambda x: rolling_max(x, 5), "rolling_std": lambda x: rolling_std(x, 5),
        "ema": lambda x: ema(x, 5), "cumsum": lambda x: cumsum(x), "ffill": lambda x: ffill(x),
        "valuewhen": lambda x: valuewhen(x > 0, x),
    }

    def test_every_stateful_operator_on_every_raw_input(self):
        for name, op in self.OPS.items():
            for inp in ("open", "high", "low", "close", "volume"):
                with self.subTest(op=name, input=inp):
                    def fn(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Ratio:
                        x = {"open": open, "high": high, "low": low, "close": close, "volume": volume}[inp]
                        return op(x) / op(x)
                    e = compile_error(fn)
                    self.assertIsNotNone(e)
                    self.assertEqual(e.codes, ["W0240"])
                    d = e.diagnostics[0]
                    self.assertIn("mixes contracts: after a roll", d.message)
                    self.assertEqual(d.label, "a raw futures price carried across rows")

    def test_the_message_and_span(self):
        def fn(open: Price, high: Price, low: Price, close: Price) -> Ratio:
            stop = lag(low, 5)
            return stop / close
        e = compile_error(fn)
        d = e.diagnostics[0]
        self.assertEqual(d.message, "`lag(low, 5)` mixes contracts: after a roll, the low 5 bars ago is the old "
                                    "contract's")
        self.assertEqual(d.loc.lineno, fn.__code__.co_firstlineno + 1)
        self.assertEqual(d.help[0], "carry the adjusted price and convert at the end: "
                                    "`as_traded(lag(adjusted(low), 5))`")
        self.assertEqual(d.help[1], "this is the same level when no roll happened in the window, and that level in "
                                    "today's contract when one did")

    def test_through_level_keeping_arithmetic(self):
        for name, body in (("scaled", lambda o, h, l, c: lag(c * 1.5, 1) / c),
                           ("average", lambda o, h, l, c: lag((h + l) / 2, 1) / c),
                           ("plus a range", lambda o, h, l, c: lag(c + (h - l) * 2, 1) / c),
                           ("minimum", lambda o, h, l, c: rolling_mean(weir.minimum(o, c), 3) / c),
                           ("where", lambda o, h, l, c: lag(where(c > o, c, o), 2) / c),
                           ("divided by a number", lambda o, h, l, c: ema(c / 4, 3) / c),
                           ("2 x close - open", lambda o, h, l, c: lag(2 * c - o, 1) / c),
                           ("a pivot", lambda o, h, l, c: lag(2 * ((h + l + c) / 3) - l, 1) / c),
                           ("a float pivot", lambda o, h, l, c: lag(2.0 * ((h + l + c) / 3.0) - l, 1) / c),
                           ("negated", lambda o, h, l, c: lag(-(c - 2 * o), 1) / c),
                           ("level times a series", lambda o, h, l, c: lag(c * (h - l) / o, 1) / c),
                           ("levels times different series",
                            lambda o, h, l, c: lag(c * (h - l) - o * (c - l), 1) / (c * c))):
            with self.subTest(name):
                def fn(open: Price, high: Price, low: Price, close: Price) -> Ratio:
                    return body(open, high, low, close)
                self.assertEqual(compile_error(fn).codes, ["W0240"])

    def test_in_a_helper_a_ta_function_a_timeframe_and_a_scan(self):
        def helper(x):
            return rolling_mean(x, 3)

        def via_helper(open: Price, high: Price, low: Price, close: Price) -> Ratio:
            return helper(close) / close

        def via_ta(open: Price, high: Price, low: Price, close: Price) -> Ratio:
            return weir.ta.atr(high, low, close, 14) / close

        def via_tf(t: Time, open: Price, high: Price, low: Price, close: Price) -> Ratio:
            day = timeframe("1D", t=t, calendar=CME, bar="1h")
            return day.last(close) / close

        def via_scan(open: Price, high: Price, low: Price, close: Price) -> Ratio:
            top = scan(0.0, lambda s: where(close > s, close, s), unit=Price(tick=0.25))
            return top / close
        for fn, text in ((via_helper, "rolling_mean(x, 3)"), (via_ta, "weir.ta.atr(high, low, close, 14)"),
                         (via_tf, "day.last(close)"), (via_scan, None)):
            with self.subTest(fn.__name__):
                e = compile_error(fn)
                self.assertIsNotNone(e)
                self.assertEqual(set(e.codes), {"W0240"})
                if text:
                    self.assertIn(f"`{text}`", e.diagnostics[0].message)

    def test_the_case_studys_momentum_rules(self):
        sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "tradingview-strategies"))
        try:
            import strategies
        finally:
            sys.path.pop(0)

        def momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
            stop = lag(low, strategies.N_SEQ)
            return Orders(entry=strategies._momentum_sequence(open, low, close), stop=stop,
                          target=close + (close - stop) * 1.5, frozen=True)
        e = compile_error(momentum, kind="strategy")
        self.assertIn("W0240", e.codes)
        self.assertIn("`lag(low, strategies.N_SEQ)` mixes contracts", e.diagnostics[0].message)

    def test_what_compiles(self):
        @signal(futures=nq())
        def fine(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume,
                 chain_volume: Volume, fx: Ratio) -> dict:
            stop = as_traded(lag(adjusted(low), 5))
            k = rolling_mean(volume / chain_volume, 5)   # a series common to two terms: still a range
            return {"a": close > 20000, "b": close - open, "c": (close + (close - stop) * 1.5) / close,
                    "d": lag(close < open, 5), "e": rolling_sum(where(close > open, 1.0, 0.0), 5), "f": lag((close - open) / open, 1),
                    "g": rolling_mean(high - low, 14), "h": rolling_mean(chain_volume, 5),
                    "i": lag(volume / chain_volume, 2), "j": ema(adjusted(close), 5) / adjusted(close),
                    "k": lag(close / open, 3), "m": stop,
                    "n": lag((high + low) / 2 - close, 1), "o": rolling_mean(2 * close - open - close, 3),
                    "p": lag(-(high - low), 1), "q2": lag(where(close > open, close - low, open - low), 1),
                    "r": ema(close * fx - open * fx, 10), "s": lag(high * k - low * k, 1),
                    "u": rolling_mean((close - open) * fx / k, 3)}
        self.assertEqual(fine.ir.futures.spec.root, "NQ")

        @strategy(futures=nq(), size=contracts(1), costs=Costs(commission_per_unit=2.5, slippage_ticks=1))
        def trades(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            stop = as_traded(lag(adjusted(low), 5))
            return Orders(entry=close > open, stop=stop, target=close + (close - stop) * 1.5, frozen=True)
        self.assertEqual(trades.size.point_value, 20.0)

    def test_programs_without_futures_are_never_checked(self):
        @signal
        def plain(open: Price, high: Price, low: Price, close: Price) -> Ratio:
            return lag(low, 5) / ema(close, 3)
        self.assertIsNone(plain.ir.futures)

    def test_a_dividend_adjustment_is_not_refused(self):
        """``adjusted(close, dividends=True)`` carries the previous raw close inside its lowering: not the user's."""
        @signal(futures=nq())
        def d(t: Time, close: Price) -> Ratio:
            a = adjusted(close, dividends=True)
            return a / lag(a, 1)
        self.assertIsNotNone(d.ir)


class W0241(unittest.TestCase):
    def test_a_point_value_that_disagrees(self):
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open)
        with self.assertRaises(WeirError) as cm:
            strategy(futures=nq(spec=wf.MNQ), size=contracts(1, point_value=20.0))(s)
        d = cm.exception.diagnostics[0]
        self.assertEqual((d.code, d.message), ("W0241", "`contracts(1, point_value=20.0)` but the chain trades MNQ, "
                                                        "$2.0 a point"))
        self.assertEqual(d.help, ["leave `point_value` out: the contract spec sets it (design 0038, D6)"])
        ok = strategy(futures=nq(spec=wf.MNQ), size=contracts(1, point_value=2.0))(s)
        self.assertEqual(ok.size.point_value, 2.0)
        self.assertEqual(strategy(futures=nq(spec=wf.MNQ), size=weir.units(3))(s).size.point_value, 2.0)

    def test_a_tick_that_disagrees(self):
        def fn(open: Price(tick=0.5), high: Price(tick=0.5), low: Price(tick=0.5), close: Price(tick=0.5)) -> Ratio:
            return close / open
        e = compile_error(fn)
        self.assertEqual(set(e.codes), {"W0241"})
        self.assertEqual(e.diagnostics[0].message, "`open: price[tick=0.5]` but the chain trades NQ, tick 0.25")

        def same(open: Price(tick=0.25), close: Price) -> Ratio:
            return close / open
        self.assertEqual(signal(futures=nq())(same).inputs[0][1], Price(tick=0.25))
        self.assertEqual(signal(futures=nq())(same).inputs[1][1], Price(tick=0.25))   # the spec's

    def test_with_futures(self):
        @strategy(futures=nq(), size=contracts(2), costs=Costs(commission_per_unit=2.5))
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=adjusted(close) > ema(adjusted(close), 5))
        m = s.with_futures(nq(spec=wf.MNQ))
        self.assertEqual((s.size.point_value, m.size.point_value, m.size.value), (20.0, 2.0, 2.0))
        self.assertEqual(m.futures.spec.root, "MNQ")
        sig = signal(futures=nq())(_close)
        self.assertEqual(sig.with_futures(nq(spec=wf.ES)).futures.spec.root, "ES")


class AdjustedOnAChain(unittest.TestCase):
    """0020's W0214 and W0215, with `adj_roll` from a chain."""

    def test_w0214_and_w0215(self):
        def level(t: Time, close: Price) -> Bool:
            return adjusted(close) > 20000
        self.assertEqual(compile_error(level).codes, ["W0214"])

        def stop(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open, stop=lag(adjusted(low), 5))
        self.assertEqual(compile_error(stop, kind="strategy").codes, ["W0215"])


# =====================================================================================================================
class Running(unittest.TestCase):
    def setUp(self):
        self.chain, self.tb = z26_chain()
        self.sig = signal(futures=nq())(_close)

    def test_engines_saving_and_live(self):
        """Since phase 3 both engines run a futures program, it saves as IR 26, and it runs live on its own table:
        the spec's listing clipped to its calendar's range (the test calendar covers 2024 to 2029)."""
        a = quiet(self.sig.backtest, self.chain, engine="rust")
        np.testing.assert_array_equal(a, quiet(self.sig.backtest, self.chain, engine="python"))
        self.assertTrue(self.sig.saved_ir().startswith("weir-ir 26\n"))
        self.assertIsInstance(self.sig.live(contracts=self.tb), wf.LiveChain)   # live since phase 2 (test_futures_roll)
        live = self.sig.live()
        self.assertEqual(live._names[0], "NQH24")
        self.assertEqual(len(a), len(self.chain))

    def test_a_sweep_takes_a_futures_program(self):
        """Phase 1 refused it (W0501); since phase 3 a sweep runs a futures program on a chain, each setting as its
        own ``backtest(chain)`` would."""
        def make(n):
            @strategy(futures=nq(), size=contracts(1), capital=100_000)
            def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                a = adjusted(close)
                return Orders(entry=where(a > lag(a, n), 1.0, -1.0), when_in_position="reverse")
            return s
        res = quiet(weir.sweep, make, self.chain, grid={"n": [1, 2]}, workers=1)
        for n, row in zip([1, 2], res.table.itertuples()):
            alone = quiet(make(n).backtest, self.chain).stats()
            self.assertEqual(row.sharpe, alone["sharpe"])

    def test_wrong_data(self):
        with self.assertRaisesRegex(TypeError, "pass a `weir.futures.Chain`"):
            self.sig.backtest(pd.DataFrame({"close": [1.0, 2.0]}))
        plain = signal(_close)
        with self.assertRaisesRegex(TypeError, "doesn't trade futures"):
            plain.backtest(self.chain)
        a = signal(futures=nq())(_ret)
        with self.assertRaisesRegex(ValueError, "leave `actions=` out"):
            a.backtest(self.chain, actions=pd.DataFrame())

    def test_a_strategy_holding_across_a_roll_is_rolled_without_w0217(self):
        """Phase 1 warned W0217 here; since phase 2 the broker rolls the position (design 0038, D5), so neither
        the chain nor the adjust kernel warns."""
        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > 0)
        res, w = caught(hold.backtest, self.chain)
        self.assertEqual(len(res.futures.rolls), 1)
        self.assertEqual(len(res.futures.fills), 2)
        self.assertFalse(any("W0217" in m for m in w))

        @strategy(futures=nq(), size=contracts(1), capital=100_000)
        def adj(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=adjusted(close) > 0)
        _, w = caught(adj.backtest, self.chain)
        self.assertFalse(any("W0217" in m for m in w))

    def test_mnq_against_nq(self):
        """The same rules and bars on NQ and MNQ: the same trades, one tenth of the P&L."""
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            a = adjusted(close)
            return Orders(entry=where(a > ema(a, 6), 1.0, -1.0), when_in_position="reverse",
                          stop=as_traded(rolling_min(adjusted(low), 4)))
        tb = table()
        times = grid("2026-12-01 00:00", "2026-12-09 16:00", US_H)
        df = make_bars(times, ["NQZ26", "NQH27"], np.random.default_rng(12), last=last_of(tb))
        mini = df.assign(contract="M" + df["contract"])
        a = quiet(strategy(futures=nq(), size=contracts(1))(rules).backtest, wf.Chain(df, tb))
        b = quiet(strategy(futures=nq(spec=wf.MNQ), size=contracts(1))(rules).backtest,
                  wf.Chain(mini, table(spec=wf.MNQ)))
        self.assertGreater(len(a.trades), 3)
        names = ["pnl", "roll_costs", "entry_contract", "exit_contract"]
        pd.testing.assert_frame_equal(a.trades.drop(columns=names), b.trades.drop(columns=names))
        np.testing.assert_allclose(b.trades["pnl"], a.trades["pnl"] / 10.0, rtol=1e-12)
        self.assertEqual(list(b.trades["entry_contract"]), ["M" + c for c in a.trades["entry_contract"]])


# =====================================================================================================================
class CheckContinuous(unittest.TestCase):
    def test_a_planted_stitch(self):
        """A chain with 2% carry and its series stitched at each expiry: every stitch is found, and nothing on the
        chain's own front series (the held contract's closes, which roll a week before expiry, with a factor)."""
        tb = table("2026-06", "2028-06")
        lt = last_of(tb)
        names = list(tb["contract"][1:6])
        times = grid("2026-08-20 00:00", "2027-11-30 00:00", US_H)
        rng = np.random.default_rng(13)
        df = make_bars(times, names, rng, carry=1600, step=8, last=lt)
        piv = df.pivot(index="t", columns="contract", values="close")
        stitched = pd.Series(np.nan, index=piv.index)
        for nm in names:   # the front contract until its last trade, then the next: stitched at expiry
            alive = piv[nm].notna() & stitched.isna()
            stitched[alive] = piv[nm][alive]
        found, w = caught(wf.check_continuous, stitched, wf.NQ, calendar=CME)
        expiries = [lt[n] for n in names[:-1] if lt[n] < times[-1]]
        self.assertEqual(len(expiries), 4)
        hit = set(found["contract"])
        self.assertEqual(hit, {n for n in names[:-1] if lt[n] < times[-1]})
        self.assertTrue(any(m.startswith("W0968") for m in w))
        # the chain's own (adjusted) series: no jump to find
        r = quiet(wf.run, nq(), wf.Chain(df, tb))
        m = np.ones(len(r.frame))
        for _, row in r.rolls.iterrows():
            m[int(row["filled_row"]):] *= row["factor"]
        smooth = pd.Series(r.frame["close"].to_numpy() / m, index=r.frame.index)
        found, w = caught(wf.check_continuous, smooth, wf.NQ, calendar=CME)
        self.assertEqual(len(found), 0)
        self.assertFalse(any(m.startswith("W0968") for m in w))


# =====================================================================================================================
class PlantedBugs(unittest.TestCase):
    """Each bug planted in the stage is caught by the tests above, then reverted."""

    def fails(self, test):
        with self.assertRaises(AssertionError):
            test()

    def test_the_factor_from_the_fill_bars_opens(self):
        real = wf.ChainStage.update

        def bug(self, t, bars):
            n = len(self.rolls)
            out = real(self, t, bars)
            if len(self.rolls) > n:   # a fill on this row: take the factor from the two opens instead
                p = self.rolls[-1]
                h = bars.get(p["from"])
                nb = bars.get(p["to"])
                p["r"] = nb[0] / h[0]
                out["_roll"] = p["r"]
            return out
        with mock.patch.object(wf.ChainStage, "update", bug):
            self.fails(Oracle("test_the_default_rule_against_an_independent_oracle")
                       .test_the_default_rule_against_an_independent_oracle)

    def test_open_interest_on_its_stamp_date(self):
        with mock.patch.object(wf.ChainStage, "oi_known_at", lambda self, t: float(t)):
            self.fails(OpenInterestRule("test_a_column_stamped_on_its_trade_date_rolls_a_session_later")
                       .test_a_column_stamped_on_its_trade_date_rolls_a_session_later)

    def test_the_volume_rule_reading_the_session_so_far(self):
        real = wf.ChainStage._rule

        def bug(self, t, h, n, hb, nb):
            fired = real(self, t, h, n, hb, nb)
            if self.rule.kind == "volume" and self.acc is not None and self.acc[2] > self.acc[1]:
                return True
            return fired
        with mock.patch.object(wf.ChainStage, "_rule", bug):
            self.fails(VolumeRule("test_the_volume_rule_compares_whole_sessions")
                       .test_the_volume_rule_compares_whole_sessions)

    def test_the_factor_from_the_bar_after_the_fill(self):
        """A lookahead: the roll effective at the fill bar, with the closes of the bar after it."""
        real = wf.ChainStage.update

        def bug(self, t, bars):
            out = real(self, t, bars)
            p = self.rolls[-1] if self.rolls else None
            if p is not None and p["fill_row"] == self.row - 1 and not p.get("moved"):
                h, n = bars.get(p["from"]), bars.get(p["to"])
                if h is not None and n is not None:
                    p["r"], p["moved"] = n[3] / h[3], True
            return out
        with mock.patch.object(wf.ChainStage, "update", bug):
            self.fails(Causality("test_later_bars_never_change_earlier_outputs")
                       .test_later_bars_never_change_earlier_outputs)

    def test_a_roll_back(self):
        real = wf.ChainStage.update

        def bug(self, t, bars):
            out = real(self, t, bars)
            if self.held > 0 and self.rule.kind == "volume" and self.pending is None and self.held - 1 in bars \
                    and self.held in bars and bars[self.held - 1][4] > bars[self.held][4]:
                self.held -= 1   # back to the old contract when its volume is larger again
            return out
        with mock.patch.object(wf.ChainStage, "update", bug):
            self.fails(Waits("test_never_back").test_never_back)


if __name__ == "__main__":
    unittest.main()
