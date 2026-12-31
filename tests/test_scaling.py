"""Design 0036, phase 5: several entries in one position and exits in parts (D13 to D15, §3.7, §3.8; the scaling bit,
IR 32).

- Compatibility: strategies that don't scale keep their IR version, text,
  fingerprint, outputs, trades and snapshots (``scaling_compat.py``, a
  fixture written on phase 4's commit).
- Scaling that changes nothing: an add that never comes, ``part(1.0)`` and
  legs at one level equal the same strategy without them.
- An independent reference (``reference``) of the position, average, cash,
  legs and fills, written from §3.7 and §3.8 on the path's arc length: none
  of the broker's code.
- Invariants, batch == live, causality, snapshots, Rust == Python, on random
  strategies with every other block that may go with scaling.
- Hand cases, the compile-time checks, the tables, the goldens, and planted
  bugs.
"""

import functools
import hashlib
import json
import math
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

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import matrix, quiet  # noqa: E402
from test_sizing import live_bars, perturb  # noqa: E402
import test_trade_state as ts  # noqa: E402
import weir  # noqa: E402
from weir import (Breakeven, Capacity, Costs, Margin, Orders, Price, Ratio, Time, Trade, WeirError,  # noqa: E402
                  WeirWarning, adjusted, as_float, contracts, cs_rank, cumsum, engine_py, from_entry, lag, leg, limit, load_state, part,
                  percent_of_equity, risk, stop, stop_limit, trail, units, where)
from weir.orders import Strategy  # noqa: E402

from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_SCALING_SINGLE", "120"))
N_PANEL = int(os.environ.get("WEIR_SCALING_PANEL", "14"))
N_REFERENCE = int(os.environ.get("WEIR_SCALING_REFERENCE", "120"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" and not os.environ.get("WEIR_TMP_PY") else ["python"]
BLOCKS = ("plain", "management", "trail", "percent", "series", "account", "split", "financing", "timetable")
RATIOS = (0.012, 0.02, 0.03)  # the legs' distances from the average
nan = math.nan


# --- random strategies --------------------------------------------------------------------------
def scale(sp, o, sig, lvl, x):
    """``sp["scale"]`` on the orders ``test_trade_state.build`` returns."""
    k = sp["scale"]
    kw = {"pyramiding": k["pyramiding"]}
    if k["part"]:
        kw["exit"] = part(where(lag(sig, 2) != 0.0, x * 0.5, 0.0))
    if k["legs"] > 1:
        fr = (k["first"], x * 0.3)
        levels = [from_entry(r) for r in k["ratios"]]
        kw["target"] = [leg(v, f) for v, f in zip(levels[:k["legs"] - 1], fr)] + [leg(levels[k["legs"] - 1])]
        if o.breakeven is not None:
            kw["breakeven"] = Breakeven(from_entry(0.01), moves="stop")
    return o.replace(**kw)


def draw(seed, blocks=BLOCKS, sleeves=None):
    sp = ts.draw(seed, sleeves)
    rng = np.random.default_rng(seed + 90_000)
    block = blocks[seed % len(blocks)]
    if sleeves and block in ("account", "timetable"):
        block = "plain"
    sp["block"], sp["fill_bar"] = block, block == "management" or (block in ("trail", "plain") and rng.random() < 0.4)
    if block == "trail":
        sp["stop"] = "trail"
    elif sp["stop"] == "trail":
        sp["stop"] = "rel"
    if sp["size"] == "risk" and sp["stop"] not in ("rel", "abs"):
        sp["size"] = "units"
    legs = int(rng.integers(1, 4))
    ratios = sorted(rng.choice(np.arange(4, 32), legs, replace=False) / 1000.0)
    if rng.random() < 0.2:
        ratios = ratios[::-1]  # the last leg nearest: it closes everything
    sp["scale"] = {"pyramiding": int(rng.choice([1, 2, 3, 16])), "part": bool(rng.integers(2)), "legs": legs,
                   "first": float(rng.choice([0.4, 0.12])),
                   "ratios": [float(r) for r in ratios]}
    if sp["scale"]["pyramiding"] == 1 and legs == 1:
        sp["scale"]["part"] = True
    sp["lot"] = [None, None, 1, 0.1][int(rng.integers(4))]
    sp["scaling"] = scale
    if block == "account":
        realized = rng.random() < 0.3
        sp["rules"] = AccountRules(
            daily_loss=DailyLoss(float(rng.choice([4.0, 8.0, 30.0])), basis="realized" if realized else "equity"),
            max_drawdown=MaxDrawdown(500.0, trail=str(rng.choice(["intraday", "eod"])), lock_at=None),
            max_contracts=int(rng.choice([7, 12, 40])), max_trades_per_day=int(rng.choice([4, 30])),
            flat_by=[None, "21:00"][int(rng.integers(2))], path=str(rng.choice(["tradingview", "worst"])),
            calendar="24/7")
    return sp


@functools.lru_cache(maxsize=None)
def corpus():
    """``(sp, strategy, frame, Python backtest)``."""
    out = []
    for seed in range(7_000, 7_000 + N_SINGLE):
        sp = draw(seed)
        s = ts.build(sp, "read" if seed % 3 else "none")
        df = ts.frame(np.random.default_rng(seed + 7), 260, sp)
        df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
        df = ts.with_time(s, df)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference --------------------------------------------------------------------------------
def grid(px, tick, up):
    """A level on the grid by the way price reaches it, with a snap for float noise."""
    if not tick or px != px:
        return px
    k = px / tick
    k = round(k) if abs(k - round(k)) < 1e-6 else (math.ceil(k) if up else math.floor(k))
    return k * tick


class Walk:
    """A bar's path by its arc length: ``first(reached)`` is where a price condition first holds from here on."""

    def __init__(self, pts):
        self.pts, self.at, self.px = pts, 0.0, pts[0]
        self.ends = np.cumsum([0.0] + [abs(b - a) for a, b in zip(pts, pts[1:])])

    def reach(self, level, rising):
        """(arc, price) where a level reached by a rise (or a fall) fills: here when already passed, else at the
        level; None when the rest of the path never gets there."""
        if self.px >= level if rising else self.px <= level:
            return self.at, self.px
        for a, b, start, end in zip(self.pts, self.pts[1:], self.ends, self.ends[1:]):
            if end < self.at or not (b >= level if rising else b <= level):
                continue
            return max(start + abs(level - a), self.at), level
        return None

    def go(self, arc, px):
        self.at, self.px = arc, px


def reference(sp, df) -> list:
    """Each bar's (position, average, cash, entries, fills, legs' units) after its close; a fill is (kind, price,
    units). For strategies without a trade read, on one instrument, with fixed costs."""
    k, tick = sp["scale"], sp["tick"]
    slip = tick or 0.01
    base = {"units": 5.0, "notional": 700.0, "risk": 40.0}[sp["size"]]
    lot = sp["lot"]
    eps = 1e-9
    q, avg, cash, n, stop, extras = 0.0, nan, 10_000.0, 0, nan, None
    legs, rest, market, out_units = [], None, None, 0.0
    out = []

    def lots(u):
        return u if not lot else math.floor(u / lot + 1e-7) * lot

    def size(raw, side, x, stp, held_stop, equity):
        px = raw + side * slip
        if sp["size"] == "units":
            return lots(base * x)
        if sp["size"] == "notional":
            return lots(base * x / px)
        s = held_stop
        if s is None:
            s = px * (1.0 - side * 0.015) if sp["stop"] == "rel" else stp
            s = grid(s, tick, side < 0)
        d = abs(px - s)
        return lots(base * x / d) if d > 0.0 else 0.0

    def leg_units(fr):
        carry = 0.0
        for i, x in enumerate(legs[:-1]):
            if x["done"]:
                continue
            f = fr[i]
            carry += f if f > 0.0 else 0.0
            u = lots(min(carry, 1.0) * abs(q))
            x["units"] = u if u > eps else 0.0
            if x["units"]:
                carry = 0.0

    def enter(order, raw, fills):
        nonlocal q, avg, cash, n, stop, legs, extras
        side = order["side"]
        if order["units"] is not None:
            u = order["units"]
        else:
            u = size(raw, side, order["x"], order["stp"], stop if q else None, None)
        if not u > eps:
            return False
        px = raw + side * slip
        cash -= u * px * 0.0004 + 0.5
        avg = px if not q else (abs(q) * avg + u * px) / (abs(q) + u)
        fresh = not q
        q += side * u
        n += 1
        fills.append(("entry", px, side * u))
        if fresh:
            legs = [{"done": False, "units": 0.0, "r": r, "level": nan} for r in k["ratios"]]
            if k["legs"] == 1:
                legs[0]["r"] = 0.03
            extras = order
            stop = nan
            if sp["frozen"] or sp["fill_bar"]:
                levels(order["stp"], side)
        leg_units(order["fr"])
        return True

    def levels(stp, side):
        nonlocal stop
        if sp["stop"] == "rel":
            stop = grid(avg * (1.0 - side * 0.015), tick, side < 0)
        elif sp["stop"] == "abs":
            stop = grid(stp, tick, side < 0)
        for x in legs:
            if not x["done"]:
                x["level"] = grid(avg * (1.0 + side * x["r"]), tick, side > 0)

    def leave(raw, units, kind, fills):
        nonlocal q, avg, cash, n, stop, legs, rest
        side = 1.0 if q > 0 else -1.0
        whole = units >= abs(q) * (1.0 - 1e-12)
        u = abs(q) if whole else units
        px = raw - side * slip
        cash += side * u * (px - avg) - (u * px * 0.0004 + 0.5)
        fills.append((kind, px, -side * u))
        if not whole:
            q -= side * u
            return
        if rest and rest["side"] == side and n < k["pyramiding"]:
            rest = None
        q, avg, n, stop, legs = 0.0, nan, 0, nan, []

    sig, lvl, stp, xs = (df[c].to_numpy() for c in ("sig", "lvl", "stp", "x"))
    for t, (o, h, lo, c) in enumerate(df[["open", "high", "low", "close"]].to_numpy()):
        fills = []
        if o != o:
            out.append((q, avg, cash, n, fills, [x["units"] for x in legs]))
            continue
        walk = Walk(ts.path(o, h, lo, c))
        brackets, added, resting = q != 0.0, False, None
        if market:
            if q and q * market["side"] < 0:
                leave(o, math.inf, "reverse", fills)
                brackets = False
            held = q != 0.0
            added = enter(market, o, fills) and held
            if not held:
                brackets = sp["fill_bar"]
        elif q and out_units:
            leave(o, out_units, "exit", fills)
        elif rest and not q:
            raw = entry_price(rest, o, h, lo)
            if raw is not None:
                order, rest = rest, None
                if raw != o:
                    walk.go(*walk.reach(raw, raw > o))
                enter(order, raw, fills)
                brackets = sp["fill_bar"]
        market, out_units = None, 0.0
        if rest and q and rest["side"] * q > 0 and n < k["pyramiding"] and brackets:
            raw = entry_price(rest, o, h, lo)
            if raw is not None:
                resting = (0.0, raw) if raw == o else walk.reach(raw, raw > o)
        while q and brackets:
            side = 1.0 if q > 0 else -1.0
            found = []
            if stop == stop:
                hit = walk.reach(stop, side < 0)
                found += [(hit[0], 0, hit[1], None)] if hit else []
            for i, x in enumerate(legs):
                last = i == len(legs) - 1
                if x["level"] == x["level"] and not x["done"] and (last or x["units"] > 0.0):
                    hit = walk.reach(x["level"], side > 0)
                    # legs passed together (a gap) fill the nearest level first
                    found += [(hit[0], 1 + side * x["level"] * 1e-9 + i * 1e-12, hit[1], i)] if hit else []
            if resting and rest:
                found.append((resting[0], 9, resting[1], "add"))
            if not found:
                break
            arc = min(f[0] for f in found)
            _, _, px, what = min((f for f in found if f[0] <= arc + eps), key=lambda f: f[1])
            walk.go(arc, px)
            if what == "add":
                order, rest, resting = rest, None, None
                added = enter(order, px, fills)
            elif what is None:
                leave(px, math.inf, "stop", fills)
            else:
                x = legs[what]
                leave(px, math.inf if what == len(legs) - 1 else x["units"], "target", fills)
                x["done"], x["units"], x["level"] = True, 0.0, nan
        if sp["moc"] and t >= 3 and sig[t - 3] > 0.5 and q:
            leave(c, math.inf, "close", fills)
        side = 1.0 if q > 0 else -1.0
        if q and not sp["frozen"]:
            if not (sp["stop"] == "abs" and stp[t] != stp[t]):
                levels(stp[t], side)
        elif q and added:
            levels(extras["stp"], side)
        want = k["part"] and t >= 2 and sig[t - 2] != 0.0 and q
        part_units = nan
        if want:
            f = xs[t] * 0.5
            part_units = math.inf if f >= 1.0 else lots(f * abs(q))
            want = part_units > 0.0
        s = sig[t]
        if s:
            add = q * s > 0 and n < k["pyramiding"]
            order = {"side": s, "x": xs[t], "stp": stp[t], "fr": (k["first"], xs[t] * 0.3), "units": None, "kind": sp["entry"]}
            place = (sp["entry"] != "market" or not q or (add and not want)
                     or (sp["policy"] == "reverse" and q * s < 0))
            if sp["entry"] in ("stop", "limit", "stop_limit"):
                order["stop"] = grid(lvl[t], tick, s > 0) if sp["entry"] != "limit" else nan
                cap = lvl[t] * (1.0 + 0.002 * s) if sp["entry"] == "stop_limit" else lvl[t]
                order["limit"] = grid(cap, tick, s < 0) if sp["entry"] != "stop" else nan
                if sp["entry"] == "stop_limit" and (order["limit"] - order["stop"]) * s < 0:
                    order["limit"] = order["stop"]
                order["age"] = 0
            if place and sp["decision"]:
                at = c if sp["entry"] == "market" else order["limit"] if sp["entry"] == "limit" else order["stop"]
                u = size(at, s, xs[t], stp[t], stop if add else None, None)
                order["units"], place = u, u > eps
        else:
            place = False
        if rest and sp["entry"] == "stop":  # expire=3
            rest["age"] += 1
            if rest["age"] >= 3:
                rest = None
        if place and sp["entry"] == "market":
            market = order
        elif place:
            rest = order
        if not market and want:
            out_units = part_units
        out.append((q, avg, cash, n, fills, [x["units"] for x in legs]))
    return out


def entry_price(order, o, h, lo):
    """§3.2: the raw price a resting entry fills at on a bar, None for none."""
    buy, s, lim = order["side"] > 0, order["stop"], order["limit"]
    if s == s and lim == lim and (o > lim if buy else o < lim):
        order["stop"] = s = nan
    if s != s:
        if o <= lim if buy else o >= lim:
            return o
        return lim if (lo <= lim if buy else h >= lim) else None
    if o >= s if buy else o <= s:
        return o
    return s if (h >= s if buy else lo <= s) else None


def reference_failures(sp, s, df, res) -> list:
    """The bars where the backtest isn't the reference's (to 1e-7 of the value)."""
    from weir.scaling import bar_fills
    b, bad = res.bars, []
    cols = {c: b[c].to_numpy(dtype=float) for c in b}

    def near(x, y):
        return (x != x and y != y) or abs(x - y) <= 1e-7 * max(1.0, abs(x), abs(y))
    kinds = {0.0: "entry", 1.0: "stop", 2.0: "target", 3.0: "exit", 4.0: "reverse", 5.0: "close"}
    for t, (q, avg, cash, n, fills, legs) in enumerate(reference(sp, df)):
        v = {c: x[t] for c, x in cols.items()}
        got = [(kinds[f.reason], f.price, f.qty) for f in bar_fills(v)]
        ok = (near(v["position"], q) and near(v["avg_price"], avg) and near(v["cash"], cash) and v["entries"] == n
              and len(got) == len(fills)
              and all(a[0] == e[0] and near(a[1], e[1]) and near(a[2], e[2]) for a, e in zip(got, fills)))
        if not ok:
            bad.append((t, (v["position"], v["avg_price"], v["cash"], v["entries"], got), (q, avg, cash, n, fills)))
            break  # the rest follows from it
    return bad


@functools.lru_cache(maxsize=None)
def reference_corpus():
    out = []
    for seed in range(8_000, 8_000 + 2 * N_REFERENCE):
        sp = draw(seed, blocks=("plain", "management"))
        if seed >= 8_000 + N_REFERENCE:  # a few units in whole lots: legs of none that an add inside the bar makes larger
            sp.update(entry=["limit", "stop", "stop_limit"][seed % 3], lot=1, size="units", decision=True, moc=False,
                      policy="ignore")
            sp["scale"].update(pyramiding=max(sp["scale"]["pyramiding"], 2), first=0.12)
            if sp["scale"]["legs"] == 1:
                sp["scale"].update(legs=2, ratios=[sp["scale"]["ratios"][0], sp["scale"]["ratios"][0] + 0.011])
        s = ts.build(sp, "none")
        df = ts.frame(np.random.default_rng(seed + 7), 300, sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


def nothing(sp, o, sig, lvl, x):
    """Scaling that changes nothing: a whole exit written as a part, and legs that merge into the last."""
    out = part(where(lag(sig, 2) != 0.0, 1.0, 0.0)) if sp["part"] else (lag(sig, 2) != 0.0)
    if not sp["as_scaling"]:
        return o.replace(exit=lag(sig, 2) != 0.0) if sp["part"] else o
    target = [leg(from_entry(0.05), 0.0 * x), leg(from_entry(0.04), 0.0 * x), leg(from_entry(0.03))]
    if o.breakeven is not None:
        target = o.target
    return o.replace(target=target, **({"exit": out} if sp["part"] else {"pyramiding": 1}))


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(9_000, 9_000 + N_PANEL):
        rng = np.random.default_rng(seed)
        n, T = int(rng.integers(2, 6)), 130
        sp = draw(seed, sleeves=n)
        sp["reads"] = [i for i in sp["reads"] if ts.READS[i] != "timeframe"] or [0]
        times = pd.date_range("2024-01-01", periods=T, freq="1h")
        parts = []
        for j in range(n):
            a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
            b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
            frame = ts.frame(rng, b - a, sp)
            keep = rng.random(b - a) >= 0.08
            keep[0] = True
            frame = frame[keep]
            frame.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())],
                                                    names=["t", "inst"])
            parts.append(frame)
        df = pd.concat(parts).sort_index(level=0, kind="stable")
        s = ts.build(sp, "read" if seed % 2 else "none")
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


def exit_prices(b) -> list:
    return [c for c in b.columns if c.startswith("exit") and c.endswith("_price")]


class Compatibility(unittest.TestCase):
    def test_strategies_that_do_not_scale_are_unchanged(self):
        import scaling_compat
        with open(os.path.join(HERE, "fixtures", "scaling_compat.json")) as f:
            want = json.load(f)
        got = scaling_compat.digests()
        self.assertEqual(sorted(got), sorted(want))
        for k in want:
            with self.subTest(case=k):
                self.assertEqual({n: v for n, v in got[k].items() if n in want[k]},
                                 {n: v for n, v in want[k].items() if n in got[k]})
        self.assertGreater(sum(v["version"] == "weir-ir 31" for v in want.values()), 40)

    def test_the_two_explanations_only_gain_a_paragraph(self):
        """The older phases' fixtures hold hashes of ``weir explain``: W0232's and W0405's are the old text's still."""
        from weir.diagnostics import EXPLANATIONS
        with open(os.path.join(HERE, "fixtures", "account_rules_rust_compat.json")) as f:
            before = json.load(f)
        for code, new in (("W0232", "\n\nSo are phase 5's: "), ("W0405", "\n\nAdding to a position and closing it")):
            old, paragraph = EXPLANATIONS[code].split(new)
            self.assertNotIn("\n\n", paragraph)
            self.assertEqual(hashlib.sha256(old.encode()).hexdigest()[:16], before["explain_" + code], code)

    def test_scaling_that_changes_nothing(self):
        """Off a tick grid to the bit; on one the average is a float price, so to rounding."""
        exits = 0
        for seed in range(7_500, 7_560):
            sp = draw(seed)
            sp.pop("scale")
            sp.update(scaling=nothing, part=bool(seed % 2))
            if not sp["part"] and "breakeven" in [ts.READS[i] for i in sp["reads"]]:
                sp["reads"] = [0]
            df = ts.frame(np.random.default_rng(seed + 7), 260, sp)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
            mode = "read" if seed % 3 and not sp["part"] else "none"
            a, b = (ts.build({**sp, "as_scaling": x}, mode) for x in (False, True))
            with self.subTest(seed=seed):
                self.assertFalse(a.ir.scaling)
                self.assertTrue(b.ir.scaling)
                ra, rb = (quiet(x.backtest, ts.with_time(x, df), engine="python").bars for x in (a, b))
                cols = [c for c in ra.columns if c not in ("exit_qty", "exit2_qty", "target")]
                x, y = ra[cols].to_numpy(dtype=float), rb[cols].to_numpy(dtype=float)
                exits += int(ra["exit_price"].notna().sum())
                if sp["tick"] is None:
                    self.assertTrue(same(x, y))
                else:
                    np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-7)
        self.assertGreater(exits, 1_000)


def scaled(n):
    """At the top level, so that the workers of a sweep can import it on Windows and Mac too."""
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig, stop=from_entry(-0.02), pyramiding=n,
                      target=[leg(from_entry(0.01), 0.5), leg(from_entry(0.03))])
    return Strategy(rules, f"s{n}", capital=10_000.0, size=units(5))


class Corpus(unittest.TestCase):
    def test_the_reference(self):
        for sp, s, df, res in reference_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, s, df, res), [])

    def test_the_corpus_is_not_vacuous(self):
        n = dict.fromkeys(["adds", "resting adds", "legs", "every slot used", "merged", "parts", "add after an exit",
                           "add before an exit", "all legs at a gap", "stop after a leg", "an add cancelled",
                           "account after a leg", *BLOCKS], 0)
        for sp, s, df, res in corpus():
            b = res.bars
            px = b[exit_prices(b)].notna().to_numpy()
            k, held = px.sum(axis=1), b["position"].to_numpy()
            why = b[[c.replace("_price", "_reason") for c in exit_prices(b)]].to_numpy()
            add = (b["entry_price"].notna() & (b["entries"].shift(1, fill_value=0.0) > 0)
                   & (b["position"].shift(1, fill_value=0.0) * b["entry_qty"] > 0)).to_numpy()
            n[sp["block"]] += int(add.sum()) + int(k.sum())
            n["adds"] += int(add.sum())
            n["resting adds"] += int(add.sum()) * (sp["entry"] != "market")
            n["legs"] += int(((why == engine_py.TARGET).any(axis=1) & (held != 0.0)).sum())
            n["every slot used"] += int((k == px.shape[1]).sum())
            n["merged"] += int(b["leg_merged"].sum())
            n["parts"] += int(((why[:, 0] == engine_py.EXIT) & (held != 0.0)).sum())
            n["add after an exit"] += int((add & (b["entry_after"] > 0)).sum())
            n["add before an exit"] += int((add & (b["entry_after"] < k)).sum())
            n["all legs at a gap"] += int(((why[:, 1] == engine_py.TARGET) & (why[:, 0] == engine_py.TARGET)
                                           & (b["exit_price"] == b["exit2_price"])).sum())
            n["stop after a leg"] += int(((why[:, 0] == engine_py.TARGET) & (why[:, 1] == engine_py.STOP)).sum())
            n["account after a leg"] += int(((why[:, 1:] == engine_py.ACCOUNT_EXIT).any(axis=1)).sum())
            rest = b["entry_limit"].notna() | b["entry_stop"].notna()
            n["an add cancelled"] += int((rest.shift(1, fill_value=False) & ~rest & (k > 0) & (held == 0.0)
                                          & b["entry_price"].isna()).sum())
        for name, v in n.items():
            with self.subTest(event=name):
                self.assertGreaterEqual(v, 5, n)

    def test_the_accounting(self):
        """Equity is the capital, the trades' P&L and the open position's; every entry's units leave exactly once; no bar
        has more exits than slots, more than one entry, or a leg that fills twice."""
        for sp, s, df, res in corpus():
            b = res.bars
            with self.subTest(seed=sp["seed"]):
                legs = sp["scale"]["legs"]
                self.assertEqual(len(exit_prices(b)), legs + 1)
                self.assertLessEqual(b["entries"].max(), sp["scale"]["pyramiding"])
                pnl = sum(b["trade_pnl" if c == "exit_price" else c.replace("price", "pnl")].fillna(0.0).cumsum()
                          for c in exit_prices(b))
                if sp["block"] != "financing":  # which leaves the cash bar by bar
                    held = b["position"] != 0.0
                    np.testing.assert_allclose(b["cash"][~held], 10_000.0 + pnl[~held], atol=1e-6)
                if sp["block"] != "split":
                    units = b["entry_qty"].fillna(0.0) + sum(b[c.replace("price", "qty")].fillna(0.0)
                                                             for c in exit_prices(b))
                    np.testing.assert_allclose(b["position"], units.cumsum(), atol=1e-6)
                self.assertTrue((b["equity"].isna() | np.isclose(
                    b["equity"], b["cash"] + np.where(b["position"] != 0.0, b["position"] * (df["close"] - b["avg_price"]),
                                                      0.0))).all())

    def test_financing_on_every_unit_held(self):
        """0022's charges computed again from the fills alone: funding on what is held after the open's fills, borrow and
        carry on what is held at the close; and every trade's P&L and the open one's add up to the cash."""
        seen = dict.fromkeys(("funding", "borrow", "carry", "funding after a fill at the open", "several entries"), 0)
        from weir.scaling import bar_fills
        for seed in range(7_600, 7_640):
            sp = draw(seed, blocks=("financing",))
            s = ts.build(sp, "none")
            df = ts.frame(np.random.default_rng(seed + 7), 260, sp)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
            res = quiet(s.backtest, ts.with_time(s, df), engine=ENGINES[-1])
            b = res.bars
            q, skipped, last, totals = 0.0, 0.0, nan, np.zeros(3)
            for t, (o, h, lo, c, fund, brw) in enumerate(df[["open", "high", "low", "close", "fund", "brw"]].to_numpy()):
                v = b.iloc[t].to_dict()
                if o != o:
                    skipped += fund
                    continue
                moved, at_open = 0.0, 0.0
                for f in bar_fills(v):
                    q += f.qty
                    raw = f.price - np.sign(f.qty) * (sp["tick"] or 0.01)
                    if abs(raw - o) < 1e-9 and moved == at_open and f.reason != 5.0:  # not at the close
                        at_open += f.qty
                        seen["funding after a fill at the open"] += int(fund != 0.0)
                    moved += f.qty
                q = v["position"] if abs(q - v["position"]) < 1e-6 else self.fail((seed, t))
                charge = np.array([(q - moved + at_open) * (fund + skipped), 0.0, 0.0])
                years = (1.0 if last == last else 0.0) * (t - (last if last == last else t)) / (365.25 * 24.0)
                if q < 0.0:
                    charge[1] = (0.30 if brw != brw else brw / 100.0) * years * abs(q) * c
                elif q > 0.0:
                    held = v["cash"] + (c - v["avg_price"]) * q
                    # the engine charges carry on the equity before the bar's charges: undo them
                    owed = q * c - (held + v["carry"] - totals[2] + charge[0])
                    charge[2] = 0.05 * years * max(owed, 0.0)
                totals += charge
                last, skipped = t, 0.0
                got = [v["funding"], v["borrow"], v["carry"]]
                np.testing.assert_allclose(got, totals, atol=1e-7, err_msg=f"{seed} {t}")
                for name, x in zip(("funding", "borrow", "carry"), charge):
                    seen[name] += int(x != 0.0)
                seen["several entries"] += int(v["entries"] > 1.0 and bool(charge.any()))
            if res.open_trade is None:
                self.assertAlmostEqual(b["cash"].iloc[-1], 10_000.0 + res.trades["pnl"].sum(), places=6)
        for name, n in seen.items():
            with self.subTest(event=name):
                self.assertGreater(n, 30 if name != "carry" else -1, seen)

    def test_each_fill_pays_the_cost_latched_before_it(self):
        """0039's series with adds, parts and legs: every fill of a bar pays the spread read at the last close with prices,
        on the side it trades, whichever exit slot it is in."""
        from weir.scaling import bar_fills
        n = later = 0
        for seed in range(7_700, 7_740):
            sp = draw(seed, blocks=("series",))
            s = ts.build(sp, "none")
            df = ts.frame(np.random.default_rng(seed + 7), 260, sp)
            res = quiet(s.backtest, df, engine=ENGINES[-1])
            slots = ["exit_adverse", "exit2_adverse", "exit3_adverse", "exit4_adverse"]
            latched, tick = nan, sp["tick"]
            for t, v in enumerate(res.bars.to_dict("records")):
                if v["entry_price"] == v["entry_price"]:
                    self.assertAlmostEqual(v["entry_adverse"], latched, places=9, msg=(seed, t))
                fills_, exits = bar_fills(v), 0
                for f in fills_:
                    n += 1
                    if f.reason == 0.0:
                        continue
                    self.assertAlmostEqual(v[slots[exits]], latched, places=9, msg=(seed, t, exits))
                    exits += 1
                later += exits > 1
                if df["open"].iloc[t] == df["open"].iloc[t]:
                    latched = df["spread"].iloc[t]
                    if tick:  # 0004: a fill off the grid moves to the next tick against it
                        latched = math.ceil(latched / tick - 1e-9) * tick
        self.assertGreater(n, 1_000)
        self.assertGreater(later, 30)

    def test_the_daily_limit_on_the_path(self):
        """0037 with adds, parts and legs, on the fills alone: walking each bar's path with them, the account's equity stays
        above the day's floor until an ``account`` flatten, and has reached it there."""
        flattened = 0
        for seed in range(7_300, 7_300 + 9 * 24, 9):
            sp = draw(seed)
            while sp["block"] != "account":
                seed += 1
                sp = draw(seed)
            sp["rules"] = AccountRules(daily_loss=DailyLoss(6.0 + seed % 5 * 5.0), max_contracts=40, calendar="24/7")
            s = ts.build(sp, "none")
            df = ts.frame(np.random.default_rng(seed + 7), 300, sp)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
            b = quiet(s.backtest, df, engine="python").bars
            with self.subTest(seed=seed):
                flattened += self.on_the_path(sp, df, b)
        self.assertGreater(flattened, 60)

    def on_the_path(self, sp, df, b) -> int:
        from weir.scaling import bar_fills
        slip, n, rows = sp["tick"] or 0.01, 0, b.to_dict("records")
        for t in range(1, len(df)):
            o, h, lo, c = df[["open", "high", "low", "close"]].to_numpy()[t]
            if o != o:
                continue
            q, avg, cash, floor = (rows[t - 1]["position"], rows[t - 1]["avg_price"], rows[t - 1]["cash"],
                                   rows[t]["daily_floor"])
            walk, breached = Walk(ts.path(o, h, lo, c)), False

            def lowest(to):
                """The lowest equity from here to arc ``to``."""
                pts = [walk.px] + [p for p, a in zip(walk.pts, walk.ends) if walk.at < a <= to]
                return min(cash + q * (p - avg) for p in pts) if q else cash
            for f in bar_fills(rows[t]):
                raw = f.price - slip * float(np.sign(f.qty))
                kind = {-1: "entry"}.get(f.slot, f.reason)
                if kind in (engine_py.EXIT, engine_py.REVERSE) or (kind == "entry" and sp["entry"] == "market"):
                    arc = 0.0
                elif kind in (engine_py.CLOSE, engine_py.FLAT_TIME):
                    arc = walk.ends[-1]
                elif kind == engine_py.ACCOUNT_EXIT:
                    # at the level on the way down (up for a short), or where the walk is when a fill passed it
                    equity = cash + q * (walk.px - avg)
                    arc = walk.at if equity <= floor + 1e-6 else walk.reach(raw, q < 0)[0]
                else:
                    rising = (kind == engine_py.TARGET) == (q > 0) if kind != "entry" else raw > walk.px
                    hit = walk.reach(raw - 1e-9 if rising else raw + 1e-9, rising)
                    self.assertIsNotNone(hit, (t, f))
                    arc = hit[0]
                if q and arc > walk.at:
                    pts = [p for p, a in zip(walk.pts, walk.ends) if walk.at < a < arc]
                    for p in pts:
                        self.assertGreater(cash + q * (p - avg), floor - 1e-6, (t, f))
                walk.go(arc, raw)
                if kind == engine_py.ACCOUNT_EXIT:
                    gap = slip * abs(q) + 1e-6  # on a grid the level is rounded by less than a tick
                    self.assertLessEqual(cash + q * (raw - avg), floor + gap, (t, f))
                    n, breached = n + 1, True
                fee = abs(f.qty) * f.price * 0.0004 + 0.5
                if kind == "entry":
                    avg = f.price if not q else (q * avg + f.qty * f.price) / (q + f.qty)
                    cash, q = cash - fee, q + f.qty
                else:
                    cash += -f.qty * (f.price - avg) - fee
                    q = 0.0 if abs(q + f.qty) < 1e-9 * abs(f.qty) else q + f.qty
            if q and not breached:
                self.assertGreater(lowest(walk.ends[-1]), floor - 1e-6, t)
            self.assertAlmostEqual(cash, rows[t]["cash"], places=6)
        return n

    def test_the_tables(self):
        """``trades``, ``trades_by_entry``, ``costs``, ``excursions`` and a sweep agree about the money."""
        for sp, s, df, res in corpus()[::2]:
            with self.subTest(seed=sp["seed"]):
                t = res.trades
                self.assertEqual(int(t["entries"].sum()) + (res.open_trade or {}).get("entries", 0),
                                 int(res.bars["entry_price"].notna().sum()))
                self.assertEqual(len(quiet(res.excursions, df)), len(t))
                x = quiet(res.excursions, df)
                self.assertTrue((((x["mfe"] - x["mae"]) * x["side"]) >= -1e-9).all())
                pieces = res.trades_by_entry()
                if sp["block"] != "financing":
                    np.testing.assert_allclose(pieces.groupby("trade")["pnl"].sum().to_numpy(), t["pnl"], atol=1e-6)
                if sp["block"] != "split":
                    np.testing.assert_allclose(pieces.groupby("trade")["qty"].sum().to_numpy(), t["qty"], rtol=1e-9)
                c = quiet(res.costs, exact=True)
                self.assertEqual(len(c), len(t) + (res.open_trade is not None))
                self.assertTrue(all(row["total"] == sum(row[k] for k in ("commission", "slippage", "spread", "impact",
                                                                        "rounding")) for _, row in c.iterrows()))

    def test_a_panels_tables(self):
        """A panel's trades, costs, excursions and trades by entry are each instrument's own, and a sweep counts the same
        trades."""
        n = 0
        for sp, s, df, res in panel_corpus():
            with self.subTest(seed=sp["seed"]):
                t = res.trades
                x = quiet(res.excursions, df)
                pieces = res.trades_by_entry()
                self.assertEqual(len(x), len(t))
                for name in res.instruments:
                    one = res.instrument(name)
                    mine = t[t["instrument"] == name].drop(columns="instrument").reset_index(drop=True)
                    pd.testing.assert_frame_equal(mine, one.trades[list(mine)], check_dtype=False)
                    if sp["block"] != "financing":
                        self.assertAlmostEqual(pieces.loc[pieces["instrument"] == name, "pnl"].sum(),
                                               one.trades["pnl"].sum(), places=6)
                self.assertEqual(len(quiet(res.costs)), len(t) + len(res.open_trades))
                n += int((t["entries"] > 1).sum())
        self.assertGreater(n, 50)

    def test_a_sweep_counts_the_same_trades(self):
        """``weir.sweep`` reduces the broker's columns itself: one setting's statistics are the backtest's."""
        sp = draw(7_001)
        df = ts.frame(np.random.default_rng(5), 400, {**sp, "tick": None, "entry": "market", "block": "plain"})
        df.index = pd.date_range("2024-01-01", periods=len(df), freq="1D")
        for engine in ENGINES:
            sw = quiet(weir.sweep, scaled, df[["open", "high", "low", "close", "sig"]], grid={"n": [1, 3]}, engine=engine)
            for k, n in enumerate((1, 3)):
                res = quiet(scaled(n).backtest, df, engine=engine)
                want = res.stats()
                row = sw.table.iloc[k]
                self.assertGreater(len(res.trades), 20)
                same_keys = [c for c in want if c in sw.table and isinstance(want[c], (int, float))]
                self.assertGreater(len(same_keys), 5)
                for c in same_keys:
                    np.testing.assert_allclose(row[c], want[c], rtol=1e-12, err_msg=c)

    def test_rust_equals_python(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        for sp, s, d, res in corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"], sleeves=sp["sleeves"]):
                self.assertTrue(same(matrix(quiet(s.backtest, d, engine="rust")), matrix(res)))


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, d, res in corpus()[:54]:
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(quiet(live_bars, s, d, engine)[2], matrix(res)))

    def test_live_panels(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus() if not s.splits][:8]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_snapshots(self):
        rng = np.random.default_rng(3)
        for sp, s, d, res in corpus()[:54]:
            held = np.flatnonzero((res.bars["entries"] > 1.0).to_numpy()[:-1]) + 1
            ks = {int(rng.integers(1, len(d)))} | ({int(rng.choice(held))} if len(held) else set())
            for k in ks:
                for a, b in [(e, f) for e in ENGINES for f in ENGINES]:
                    live = s.live(engine=a)
                    quiet(live.warmup, d.iloc[:k])
                    rest = quiet(load_state(s, live.state_bytes(), engine=b).warmup, d.iloc[k:])
                    with self.subTest(seed=sp["seed"], k=k, engines=(a, b)):
                        self.assertTrue(same(matrix(rest), matrix(res)[k:]))

    def test_the_two_engines_write_the_same_state(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        for sp, s, d, _ in corpus()[:54]:
            states = []
            for e in ENGINES:
                live = s.live(engine=e)
                quiet(live.warmup, d.iloc[:150])
                states.append(live.state_bytes())
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(states[0], states[1])

    def test_causality(self):
        """Changing any input after t changes nothing at or before t."""
        rng = np.random.default_rng(4)
        for sp, s, d, res in corpus()[:54]:
            cut = int(rng.integers(0, len(d)))
            noisy = perturb(d, np.arange(len(d)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))

    def restarted(self, s, ch, i, b):
        import weir.futures as wf
        from test_futures_roll import chain_table

        def feed(live, rows):
            out = []
            for r in rows:
                on = range(ch.starts[r], ch.starts[r + 1])
                step = quiet(live.update, float(ch.times[r]), bars={
                    ch.contracts[int(ch.k[j])]: {c: float(ch.values[c][j]) for c in wf.RAW} for j in on})
                out += [] if step is None else [step.values]
            return out
        a = feed(live := s.live(engine=ENGINES[0], contracts=chain_table(ch)), range(i))
        live = quiet(load_state, s, live.state_bytes(), engine=ENGINES[-1], contracts=chain_table(ch))
        a += feed(live, range(i, len(ch)))
        np.testing.assert_array_equal(pd.DataFrame(a)[list(b)].to_numpy(), b.to_numpy())

    def test_futures(self):
        """A chain with rolls: a part, an add and legs around them. Rust == Python, live == batch, and the trades' P&L is
        the account's."""
        import weir.futures as wf
        from futures_roll_compat import CME, chain
        from test_futures_roll import feed_live
        P = Price(tick=0.25)
        seen = dict.fromkeys(("rolls", "after a part", "adds"), 0)
        for seed in range(12):
            rng = np.random.default_rng(seed)
            k = {"p": int(rng.integers(1, 5)), "legs": int(rng.integers(1, 4)), "frozen": bool(rng.integers(2)),
                 "entry": ["market", "stop", "limit"][seed % 3], "rules": seed % 4 == 3}

            def rules(t: Time, open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
                up = adjusted(close) > lag(adjusted(close), 6)
                c = as_float(close)
                legs = [leg(from_entry(0.004), 0.4), leg(from_entry(0.01), 0.3), leg(from_entry(0.03))][3 - k["legs"]:]
                kind = {"market": "market", "stop": stop(c * where(up, 1.002, 0.998)),
                        "limit": limit(c * where(up, 0.998, 1.002))}[k["entry"]]
                return Orders(entry=where(up, 1.0, -1.0), entry_type=kind, stop=from_entry(-0.05), target=legs,
                              when_in_position="reverse" if seed % 6 == 0 else "ignore", frozen=k["frozen"],
                              pyramiding=k["p"], exit=part(where(trade.bars % 2.0 == 1.0, 0.3, 0.0)))
            kw = {"account_rules": AccountRules(daily_loss=DailyLoss(9_000.0), max_contracts=9, calendar=CME),
                  "bar": "1h"} if k["rules"] else {}
            s = Strategy(rules, "f", size=contracts(int(rng.integers(4, 9)), 20), capital=1_000_000,
                         costs=Costs(commission_per_unit=2.0, slippage_ticks=1),
                         futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME), **kw)
            ch = chain(73_000 + seed, 700)
            with self.subTest(seed=seed):
                res = quiet(s.backtest, ch, engine="python")
                b = res.bars
                if "rust" in ENGINES:
                    self.assertTrue(same(matrix(quiet(s.backtest, ch, engine="rust")), matrix(res)))
                rolled = b["roll_qty"].notna()
                before = b["position"].shift(1, fill_value=0.0)
                seen["rolls"] += int(rolled.sum())
                seen["after a part"] += int((rolled & (b["roll_qty"] != before)).sum())
                seen["adds"] += int((b["entries"] > 1.0).sum())
                qty = [c for c in b if c.startswith("exit") and c.endswith("qty")]
                self.assertTrue((b[qty + ["entry_qty", "roll_qty", "position"]].fillna(0.0) % 1.0 == 0.0).all(axis=None))
                f = res.futures.fills
                self.assertEqual(f["qty"].iloc[::2].tolist(), b["roll_qty"].dropna().abs().tolist())
                if res.open_trade is None:
                    self.assertAlmostEqual(b["cash"].iloc[-1], 1e6 + res.trades["pnl"].sum(), places=4)
                rows = np.flatnonzero(rolled.to_numpy())
                for i in (*rows[:2], len(b) // 2):  # a stream saved the row before a roll and restored on the other engine
                    self.restarted(s, ch, int(i), b)
                if seed < 6:
                    _, steps = quiet(feed_live, s, ch)
                    steps = [x for x in steps if x is not None]
                    np.testing.assert_array_equal(pd.DataFrame([x.values for x in steps])[list(b)].to_numpy(),
                                                  b.to_numpy())
                    held = {}
                    for x in steps:  # each contract's fills leave the position in the contract held, and none elsewhere
                        for y in x.expected_fills:
                            held[y["contract"]] = held.get(y["contract"], 0.0) + y["qty"]
                        self.assertEqual({c: q for c, q in held.items() if q},
                                         {x.contract: x.values["position"]} if x.values["position"] else {})
        for name, n in seen.items():
            self.assertGreaterEqual(n, 2, seen)


# --- hand cases ---------------------------------------------------------------------------------------
FREE = Costs()


def hand(rows, orders, *, tick=None, size=None, costs=FREE, trade=False, **kw):
    """``orders(close, sig, x)`` (with ``trade``, ``orders(close, sig, x, trade)``) on ``rows`` of (open, high, low,
    close, sig, x)."""
    P = Price if tick is None else Price(tick=tick)

    def plain(open: P, high: P, low: P, close: P, sig: Ratio, x: Ratio) -> Orders:
        return orders(close, sig, x)

    def reads(open: P, high: P, low: P, close: P, sig: Ratio, x: Ratio, trade: Trade) -> Orders:
        return orders(close, sig, x, trade)
    s = Strategy(reads if trade else plain, "hand", size=size or units(100), capital=100_000, costs=costs, **kw)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "x"], dtype=float)
    runs = [quiet(s.backtest, df, engine=e) for e in ENGINES]
    for r in runs[1:]:
        assert same(matrix(r), matrix(runs[0]))
    return runs[0]


def flat(px, sig=0.0, x=0.0):
    return (px, px, px, px, sig, x)


def fills(res, t):
    from weir.scaling import step_fills
    return [(f["kind"], f["price"], f["qty"]) for f in step_fills(res.bars.iloc[t].to_dict())]


class WithAccountRules(unittest.TestCase):
    """0037's rules where a position adds or closes in parts."""

    def test_a_part_after_a_roll_counts_its_share_of_it(self):
        """5 NQ bought at 20,000, rolled at 21,000 and 21,210, sold at 20,191 in the new contract: $19 a point times 20
        lost on each. 2 of them sold first are a loss of $760 that day, not the $32,760 since the roll nor only the last
        exit's; the other 3 make it $1,900."""
        from test_futures_roll import FILL, P, hand_chain
        from test_futures import nq
        from test_realized_loss_over_rolls import rows, rules
        for limit_, at in ((760, FILL + 1), (761, FILL + 2), (1_900, FILL + 2), (1_901, None)):
            def held(open: P, high: P, low: P, close: P) -> Orders:
                n = cumsum(where(close > 0.0, 1.0, 1.0))
                return Orders(entry=where(n < 2.0, 1.0, 0.0), exit=part(where(n == 5.0, 0.4, where(n == 6.0, 1.0, 0.0))))
            s = Strategy(held, "h", futures=nq(), size=contracts(5), capital=100_000, bar="1h", account_rules=rules(limit_))
            ch = hand_chain(rows((19_981.0, 20_191.0)))
            a, b = (quiet(s.backtest, ch, engine=e) for e in (ENGINES[0], ENGINES[-1]))
            self.assertTrue(same(matrix(a), matrix(b)))
            hit = np.flatnonzero(a.bars["eval_event"].to_numpy() == engine_py.EV_DAILY)
            self.assertEqual(hit.tolist()[:1], [] if at is None else [at], limit_)
            if limit_ > 760:
                self.assertEqual(a.bars["trade_pnl"].dropna().tolist(), [-760.0, -1_140.0])
            self.assertEqual(a.trades["pnl"].tolist(), [-1_900.0])

    def test_an_add_is_no_reversal_of_a_late_position(self):
        """The day's last bars are missing, so ``flat_by`` closes the position at the next day's first open. An add
        waiting for that open isn't placed: only a reversal closes the position itself."""
        times = pd.DatetimeIndex(["2024-01-02 17:00", "2024-01-02 18:00", "2024-01-03 09:00", "2024-01-03 10:00"], tz="UTC")
        for kind in ("market", "limit"):
            def rules_(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
                return Orders(entry=sig, entry_type="market" if kind == "market" else limit(close + 5.0), pyramiding=2,
                              stop=from_entry(-0.5))
            s = Strategy(rules_, "late", size=units(10), capital=10_000, bar="1h",
                         account_rules=AccountRules(calendar="24/7", flat_by="21:00", daily_loss=DailyLoss(5_000.0)))
            df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "sig": [1.0, 1.0, 0.0, 0.0]},
                              index=times)
            for e in ENGINES:
                res = quiet(s.backtest, df, engine=e)
                self.assertEqual([k for k, _, _ in fills(res, 1)], ["entry"])
                self.assertEqual(fills(res, 2), [("flat_time", 100.0, -10.0)], (kind, e))
                self.assertEqual(res.bars["position"].tolist()[2:], [0.0, 0.0])

    def test_excursions_end_where_the_broker_filled(self):
        """An account level moves with an intraday trail, and with every add, part and leg: the trade ends on the leg of
        the path the broker filled on, not the first that crosses the level."""
        from weir import excursions
        n = later = 0
        real, broker = excursions._ScaledWalker._trail_crossing, engine_py.Broker
        for seed in (*range(1, 60), 287, *range(330, 380), 410, 440):
            sp = draw(seed, blocks=("account",))
            sp["rules"] = (AccountRules(
                max_drawdown=MaxDrawdown(float(6 + seed % 4 * 6), trail=["intraday", "eod"][seed % 5 == 0], lock_at=None),
                path=["tradingview", "worst"][seed % 2], calendar="24/7", on_pass="continue") if seed % 3 else AccountRules(
                    daily_loss=DailyLoss(6.0), max_drawdown=MaxDrawdown(30.0, trail="intraday", lock_at=None),
                    path="worst", calendar="24/7"))
            s = ts.build(sp, "none")
            df = ts.frame(np.random.default_rng(seed + 7), 260, sp)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
            df = ts.with_time(s, df)
            row, events, want, told, moved = [-1], {}, {}, {}, []

            def step(b, a, real=broker.step):
                row[0] += 1
                return real(b, a)

            def event(b, side, walk, hi, real=broker._account_event):
                b._seen = (walk, real(b, side, walk, hi))
                return b._seen[1]

            def walked(b, bar, walk, *a, real=broker._scaled_walk, **k):
                b._seen = None
                out = real(b, bar, walk, *a, **k)
                events[walk.path] = b._seen
                return out

            def barred(b, bar, walk, *a, real=broker._scaled_bar, **k):
                events.clear()
                out = real(b, bar, walk, *a, **k)
                seen = events.get(out[1].path)
                if b.qty == 0.0 and seen and seen[1][1] is not None and b.a_fill == seen[1][0]:
                    want[row[0]] = seen
                return out

            def until(w, points, t, *a, real=excursions._ScaledWalker._account_until):
                told[t] = (real(w, points, t, *a), points)
                return told[t][0]

            def crossing(w, points, t, slot, side, raw, at):
                k = real(w, points, t, slot, side, raw, at)
                moved.append(k != at[0])
                return k
            with mock.patch.multiple(broker, step=step, _account_event=event, _scaled_walk=walked, _scaled_bar=barred):
                res = quiet(s.backtest, df, engine="python")
            with mock.patch.multiple(excursions._ScaledWalker, _account_until=until, _trail_crossing=crossing):
                quiet(res.excursions, df)
            for t, (at, (fill, k, *_)) in want.items():
                if t not in told:
                    continue
                n += 1
                held, points = told[t]
                off = len(at.path) - len(points)
                start = k == 0 and at.seg == 0 and at.start == at.path[0]
                path = points[:1] if start else (*points[:max((k if k > 0 else at.seg + 1) - off, 1)], fill)
                self.assertEqual(tuple(dict.fromkeys(held)), tuple(dict.fromkeys(path)), (seed, t))
            later += sum(moved)
        self.assertGreater(n, 150)
        self.assertGreater(later, 0)


class Hand(unittest.TestCase):
    def test_the_designs_two_resting_adds(self):
        """§3.7: long 100 at 10.00, stop 9.50, a buy-stop add at 10.50."""
        def orders(close, sig, x):
            return Orders(entry=where(sig > 0.0, 1.0, 0.0), entry_type=stop(sig * close), stop=close * 0.0 + 9.5,
                          pyramiding=2)
        rows = [flat(10.0, 1.0), flat(10.0, 1.05)]
        a = hand([*rows, (10.0, 10.6, 9.45, 10.2, 0, 0), (10.2, 10.8, 10.2, 10.3, 0, 0)], orders)
        self.assertEqual(fills(a, 2), [("stop", 9.5, -100.0)])
        self.assertEqual((a.bars["next_entry"][2], fills(a, 3)), (0.0, []))  # the add went with its position
        b = hand([*rows, (10.0, 10.55, 9.40, 10.2, 0, 0)], orders)
        self.assertEqual(fills(b, 2), [("add", 10.5, 100.0), ("stop", 9.5, -200.0)])
        self.assertEqual(b.bars["trade_pnl"][2], (200.0) * (9.5 - 10.25))

    def test_a_leg_that_an_add_inside_the_bar_makes_larger(self):
        """It had no units (half of 1, in whole lots), so the bar's path passed its level for nothing; after the add it
        fills only if the rest of the path gets there."""
        def rules(sign):
            return lambda close, sig, x: Orders(entry=sig, entry_type=limit(close - sign), pyramiding=2,
                                                target=[leg(from_entry(0.05), 0.5), leg(from_entry(0.5))])
        for sign in (1.0, -1.0):
            def row(o, h, lo, c, sig):
                o, h, lo, c = (100.0 + sign * (p - 100.0) for p in (o, h, lo, c))
                return (o, max(h, lo), min(h, lo), c, sign * sig, 0.0)
            first = [row(100, 100, 100, 100, 1), row(100, 100, 99, 100, 0), row(100, 100, 100, 100, 1)]
            entry = 100.0 - sign
            target = entry * (1.0 + 0.05 * sign)
            for last, want in ((row(105, 105, 99, 100, 0), []), (row(100, 104.2, 95, 104.06, 0), [target]),
                               (row(100, 104.2, 95, 103, 0), []), (row(100, 104.8, 95, 99, 0), [])):
                got = fills(hand(first + [last], rules(sign), size=units(1), lot=1), 3)
                if sign < 0.0 and want:  # mirrored: 5% below 101 is passed too
                    self.assertLess(last[3], target)
                self.assertEqual([k for k, _, _ in got], ["add"] + ["target"] * len(want), (sign, last))
                self.assertEqual([p for _, p, _ in got], [entry] + want)

    def test_an_exit_and_an_add_at_one_price(self):
        """A gap past the stop and a limit add below it: the stop fills first and cancels the add."""
        def orders(close, sig, x):
            return Orders(entry=where(sig > 0.0, 1.0, 0.0), entry_type=limit(sig * close), stop=close * 0.0 + 9.5,
                          pyramiding=2)
        r = hand([flat(10.0, 1.0), flat(10.0, 0.95), (9.0, 9.2, 8.9, 9.0, 0, 0), flat(9.0)], orders)
        self.assertEqual(fills(r, 2), [("stop", 9.0, -100.0)])
        self.assertEqual(r.bars["position"].tolist(), [0.0, 100.0, 0.0, 0.0])

    def test_the_average_on_a_grid(self):
        """The formula of §3.7, to the bit, between two ticks; ``from_entry`` levels follow it from the next close."""
        r = hand([flat(10.0, 1.0), flat(10.01, 1.0), flat(10.09, 1.0), flat(10.04), flat(10.04)],
                 lambda c, sig, x: Orders(entry=sig, target=from_entry(0.1), pyramiding=3), tick=0.01, size=units(3))
        first = (3.0 * 10.01 + 3.0 * 10.09) / 6.0
        self.assertEqual(first.hex(), "0x1.4199999999999p+3")  # not 10.05, as avg + (dq / q) * (fill - avg) gives
        self.assertEqual(r.bars["avg_price"].tolist()[1:3], [10.01, first])
        want = (6.0 * first + 3.0 * 10.04) / 9.0
        self.assertEqual(r.bars["avg_price"][3], want)
        self.assertEqual(r.bars["entries"].tolist(), [0.0, 1.0, 2.0, 3.0, 3.0])
        self.assertEqual(r.bars["target"][3], math.ceil(want * 1.1 * 100.0) / 100.0)
        self.assertEqual(r.bars["position"][4], 9.0)  # a fourth entry isn't taken

    def test_frozen_levels_follow_the_average(self):
        """Relative levels fixed with the first entry are priced again after an add, with the first entry's ratios."""
        def orders(close, sig, x):
            return Orders(entry=where(sig != 0.0, 1.0, 0.0), stop=from_entry(-0.1 * sig), target=from_entry(0.2 * sig),
                          frozen=True, pyramiding=2)
        r = hand([flat(10.0, 1.0), flat(10.0, 3.0), flat(11.0), flat(11.0)], orders)
        self.assertEqual((r.bars["stop"][1], r.bars["target"][1]), (9.0, 12.0))
        self.assertAlmostEqual(r.bars["stop"][2], 10.5 * 0.9)
        self.assertAlmostEqual(r.bars["target"][2], 10.5 * 1.2)

    def test_three_legs_and_a_close(self):
        """K = 3: a part at the open, two legs on the path and a market-on-close: four exits, in time order."""
        def orders(close, sig, x):
            return Orders(entry=sig, exit=part(x), exit_on_close=lag(sig, 2) > 0.0,
                          target=[leg(from_entry(0.1), 0.25), leg(from_entry(0.2), 0.25), leg(from_entry(0.5))])
        r = hand([flat(10.0, 1.0), flat(10.0, 0.0, 0.2), (10.0, 12.5, 9.9, 11.5, 0, 0), flat(11.5)], orders)
        self.assertEqual(fills(r, 2), [("exit", 10.0, -20.0), ("target", 11.0, -25.0), ("target", 12.0, -25.0),
                                       ("close", 11.5, -30.0)])
        self.assertEqual(r.bars["cash"][2], 100_000 + 25.0 + 50.0 + 45.0)
        t = r.trades.iloc[0]
        self.assertEqual((t["qty"], t["entries"], t["exit_fills"], t["reason"], t["pnl"]), (100.0, 1, 4, "exit", 120.0))

    def test_a_leg_larger_than_what_a_part_left(self):
        r = hand([flat(10.0, 1.0), flat(10.0, 0.0, 0.9), (10.0, 11.0, 10.0, 11.0, 0, 0), flat(11.0)],
                 lambda c, sig, x: Orders(entry=sig, exit=part(x), target=[leg(from_entry(0.1), 0.5),
                                                                          leg(from_entry(0.5))]))
        self.assertEqual(fills(r, 2)[0], ("exit", 10.0, -90.0))
        self.assertEqual([f[0] for f in fills(r, 2)], ["exit", "target"])
        self.assertAlmostEqual(fills(r, 2)[1][2], -10.0)
        self.assertEqual(r.bars["position"][2], 0.0)

    def test_part_reads(self):
        """``part(x)``: a fraction of what is held then; 1 or more is everything; 0, NaN or 0 lots is nothing."""
        def orders(close, sig, x):
            return Orders(entry=sig, exit=part(x))
        r = hand([flat(10.0, 1.0), flat(10.0, 0.0, 0.5), flat(10.0, 0.0, 0.5), flat(10.0, 0.0, math.nan),
                  flat(10.0, 0.0, -1.0), flat(10.0, 0.0, 0.01), flat(10.0, 0.0, 2.0), flat(10.0)], orders, lot=1)
        self.assertEqual(r.bars["position"].tolist(), [0.0, 100.0, 50.0, 25.0, 25.0, 25.0, 25.0, 0.0])
        self.assertEqual(r.bars["exit_size"][1], 50.0)
        self.assertTrue(np.isnan(r.bars["exit_size"][6]) and r.bars["next_exit"][6] == 1.0)

    def test_an_exit_and_an_add_asked_at_one_close(self):
        r = hand([flat(10.0, 1.0), flat(10.0, 1.0, 1.0), flat(10.0), flat(10.0)],
                 lambda c, sig, x: Orders(entry=sig, exit=x > 0.0, pyramiding=2))
        self.assertEqual(r.bars["position"].tolist(), [0.0, 100.0, 0.0, 0.0])
        self.assertEqual(r.bars["next_entry"][1], 0.0)

    def test_merged_legs(self):
        """5 lots: the first leg's 0.75 is none, so its fraction goes to the second, 0.3 of 5 = 1.5, which is 1 (W0956)."""
        def orders(close, sig, x):
            return Orders(entry=sig, target=[leg(from_entry(0.1), 0.15), leg(from_entry(0.2), 0.15), leg(from_entry(0.3))])
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            df = pd.DataFrame([flat(10.0, 1.0), flat(10.0), flat(10.0)],
                              columns=["open", "high", "low", "close", "sig", "x"])

            def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, x: Ratio) -> Orders:
                return orders(close, sig, x)
            res = Strategy(rules, "merged", size=units(5), lot=1).backtest(df)
        self.assertIn("W0956: `merged` had 1 entry (the first at 1)", " ".join(str(w.message) for w in got))
        b = res.bars
        self.assertTrue(np.isnan(b["target_qty"][1]) and np.isnan(b["target"][1]))
        self.assertEqual((b["target2_qty"][1], b["target2"][1], b["target3_qty"][1]), (1.0, 12.0, 4.0))

    def test_an_adds_risk_is_to_the_stop_in_force(self):
        r = hand([flat(10.0, 1.0), flat(11.0, 1.0), flat(12.0), flat(12.0)],
                 lambda c, sig, x: Orders(entry=sig, stop=from_entry(-0.2), pyramiding=2), size=risk(100))
        self.assertAlmostEqual(r.bars["entry_qty"][1], 100 / (11.0 * 0.2))
        self.assertAlmostEqual(r.bars["entry_qty"][2], 100 / (12.0 - r.bars["stop"][1]))

    def test_an_adds_share_of_the_equity(self):
        """``percent_of_equity`` counts the open profit at the add's fill."""
        r = hand([flat(10.0, 1.0), flat(10.0, 1.0), flat(20.0)],
                 lambda c, sig, x: Orders(entry=sig, pyramiding=2), size=percent_of_equity(10))
        self.assertAlmostEqual(r.bars["entry_qty"][2], 0.1 * (100_000 + 1_000 * 10.0) / 20.0)

    def test_the_commission_of_the_entries_is_in_the_last_exit(self):
        r = hand([flat(10.0, 1.0), flat(10.0, 1.0), flat(10.0, 0.0, 0.5), flat(10.0, 0.0, 1.0), flat(10.0)],
                 lambda c, sig, x: Orders(entry=sig, exit=part(x), pyramiding=2), costs=Costs(commission_per_order=1.0))
        self.assertEqual(r.bars["trade_pnl"].tolist()[3:], [-1.0, -3.0])
        self.assertEqual(r.trades["pnl"].tolist(), [-4.0])

    def test_the_open_pnl_after_a_part_keeps_the_whole_entry_commission(self):
        """What ``Trade.open_pnl`` says: 100 at 10, half sold at 11, the close at 12; the entry cost 1."""
        rows = [flat(10.0, 1.0), flat(10.0, 0.0, 0.5), flat(11.0), (12.0, 12.0, 12.0, 12.0, 0.0, 0.0)]
        r = hand(rows, lambda c, sig, x, trade: Orders(entry=sig, exit=part(where(trade.in_position, x, 0.0))), trade=True,
                 costs=Costs(commission_per_order=1.0))
        self.assertEqual(r.bars["trade_pnl"].iloc[2], 50.0 - 1.0)  # the sale's own commission, not the entry's
        f = ts.trade_fields(r.strategy, pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "x"], dtype=float,
                                                     index=pd.date_range("2024-01-01", periods=4, freq="1h")))
        self.assertEqual(f["open_pnl"].tolist()[1:], [-1.0, 50.0 - 1.0, 100.0 - 1.0])

    def test_the_trade_as_the_rules_read_it(self):
        def orders(close, sig, x, trade):
            return Orders(entry=sig, stop=from_entry(-0.1), pyramiding=2, exit=trade.entry_price > 10.4)
        r = hand([flat(10.0, 1.0), flat(10.0, 1.0), flat(11.0), flat(11.0), flat(11.0)], orders, trade=True, tick=0.01)
        f = ts.trade_fields(r.strategy, pd.DataFrame([flat(10.0, 1.0), flat(10.0, 1.0), flat(11.0), flat(11.0)],
                                                     columns=["open", "high", "low", "close", "sig", "x"],
                                                     index=pd.date_range("2024-01-01", periods=4, freq="1h")))
        self.assertEqual(f["entries"].tolist(), [0.0, 1.0, 2.0, 0.0])
        self.assertEqual(f["bars"].tolist()[1:3], [0.0, 1.0])
        self.assertAlmostEqual(f["open_r"].iloc[2], 0.5)  # from the average, by the first entry's risk of 1.00
        self.assertEqual(f["exited"].iloc[3], 1.0)

    def test_account_rules(self):
        """0037 §9: an add is cut to ``max_contracts`` and is a trade; a part that reaches the limit closes the rest."""
        rules = AccountRules(max_contracts=150, max_trades_per_day=2, calendar="24/7", daily_loss=DailyLoss(100.0,
                             basis="realized"))

        def strategy_rules(t: Time, open: Price, high: Price, low: Price, close: Price, sig: Ratio, x: Ratio) -> Orders:
            return Orders(entry=sig, exit=part(x), pyramiding=5)
        s = Strategy(strategy_rules, "a", size=units(100), capital=100_000, costs=FREE, account_rules=rules, bar="1h")
        df = pd.DataFrame([flat(10.0, 1.0), flat(10.0, 1.0), flat(10.0, 1.0), flat(10.0, 0.0, 0.5), flat(8.0), flat(8.0)],
                          columns=["open", "high", "low", "close", "sig", "x"],
                          index=pd.date_range("2024-01-02", periods=6, freq="1h", name="t"))
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            self.assertEqual(b["position"].tolist(), [0.0, 100.0, 150.0, 150.0, 0.0, 0.0])
            self.assertEqual(b["rule_cut"].tolist()[2], 1.0)
            self.assertEqual((b["exit_reason"].iloc[4], b["exit2_reason"].iloc[4]), (3.0, 8.0))
            self.assertEqual((b["exit_qty"].iloc[4], b["exit2_qty"].iloc[4]), (-75.0, -75.0))


class Live(unittest.TestCase):
    def restart(self, s, d, res, ks):
        """At each row of ``ks``, a stream warmed up on the bars before it goes on as one that saw them live."""
        for k in ks:
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, d.iloc[:k])
                rest = quiet(live.warmup, d.iloc[k:])
                self.assertTrue(same(matrix(rest), matrix(res)[k:]), (s.name, k, engine))

    def test_restarted_from_the_bars_so_far(self):
        for sp, s, d, res in corpus()[54:90]:
            held = np.flatnonzero((res.bars["entries"] > 1.0).to_numpy()[:-1]) + 1
            self.restart(s, d, res, [len(d) // 2, *held[:1]])

    def step(self, rows, orders, **kw):
        s = hand(rows, orders, **kw).strategy
        live = s.live()
        for r in rows:
            out = live.update(*r)
        return out

    def test_intents(self):
        def fixed(close, sig, x):
            return Orders(entry=sig, exit=part(x), stop=from_entry(-0.1), pyramiding=2,
                          target=[leg(from_entry(0.1), 0.25), leg(from_entry(0.2))])
        add = self.step([flat(10.0, 1.0), flat(10.0, 1.0)], fixed).intents
        self.assertEqual(add[0], {"type": "market", "side": 1, "reason": "add"})
        self.assertEqual([(i["reason"], i["price"], i["qty"], i.get("leg")) for i in add[1:]],
                         [("stop", 9.0, 100.0, None), ("target", 11.0, 25.0, 1), ("target", 12.0, 75.0, 2)])
        out = self.step([flat(10.0, 1.0), flat(10.0, 0.0, 0.5)], fixed).intents
        self.assertEqual((out[0]["reason"], out[0]["qty"]), ("exit", 50.0))
        # the targets are for the 50 that the part leaves, 25 and 25; the stop for the 100 held until it is sold
        self.assertEqual([(i["reason"], i["qty"], i.get("leg")) for i in out[1:]],
                         [("stop", 100.0, None), ("target", 25.0, 1), ("target", 25.0, 2)])
        none_left = self.step([flat(10.0, 1.0), flat(10.0, 0.0, 0.8)], fixed).intents
        self.assertEqual([(i["reason"], round(i["qty"], 9), i.get("leg")) for i in none_left],
                         [("exit", 80.0, None), ("stop", 100.0, None), ("target", 20.0, 1)])
        whole = self.step([flat(10.0, 1.0), flat(10.0, 0.0, 1.0)], fixed).intents
        self.assertEqual(whole, [{"type": "market", "side": -1, "reason": "exit"}])

    def test_the_account_level_beside_a_part_is_for_the_whole_position(self):
        from weir.orders import intents
        n = 0
        for sp, _, _, res in corpus():
            if sp["block"] != "account" or not sp["scale"]["part"]:
                continue
            for v in res.bars.to_dict("records"):
                orders = intents(v, None, sp["scale"]["pyramiding"])
                part_ = [i for i in orders if i["reason"] == "exit" and "qty" in i]
                stops = [i for i in orders if i["type"] == "stop" and i["reason"] in ("stop", "account")]
                for i in stops:
                    self.assertEqual(i["qty"], abs(v["position"]))
                n += bool(part_) and any(i["reason"] == "account" for i in stops)
                if part_:
                    left = abs(v["position"]) - part_[0]["qty"]
                    self.assertLessEqual(sum(i["qty"] for i in orders if i["reason"] == "target"), left + 1e-9)
        self.assertGreater(n, 20)

    def test_each_leg_lists_what_it_would_sell(self):
        """The nearer leg first, whichever comes first in the list; then the model sells just that."""
        def ladder(close, sig, x):
            return Orders(entry=sig, target=[leg(from_entry(0.10), 0.25), leg(from_entry(0.05), 0.8), leg(from_entry(0.2))])
        for side in (1.0, -1.0):
            rows = [flat(10.0, side), flat(10.0)]
            res = self.step(rows, ladder)
            self.assertEqual([(i["leg"], i["qty"]) for i in res.intents], [(1, 20.0), (2, 80.0)])
            up = 10.0 * (1.0 + 0.11 * side)
            got = fills(hand(rows + [(10.0, max(10.0, up), min(10.0, up), up, 0.0, 0.0)], ladder), 2)
            self.assertEqual([(k, round(q * side, 9)) for k, _, q in got], [("target", -80.0), ("target", -20.0)])

        def two(close, sig, x):
            return Orders(entry=sig, exit=part(x), target=[leg(from_entry(0.05), 0.5), leg(from_entry(0.1))])
        after = self.step([flat(10.0, 1.0), flat(10.0, 0.0, 0.5), flat(10.0)], two)
        self.assertEqual([(i["leg"], i["qty"]) for i in after.intents], [(1, 50.0)])

        def nearest_last(close, sig, x):
            return Orders(entry=sig, target=[leg(from_entry(0.2), 0.5), leg(from_entry(0.1))])
        self.assertEqual([(i["leg"], i["qty"]) for i in self.step([flat(10.0, 1.0), flat(10.0)], nearest_last).intents],
                         [(2, 100.0)])

    def test_the_bar_of_an_add_with_several_targets(self):
        """At the close of the bar an add filled on, inside the bar or at its open, the orders are for the larger
        position, and they fill as the model does on the next bar."""
        def rules(kind):
            return lambda close, sig, x: Orders(
                entry=sig, entry_type=kind(close), pyramiding=3, stop=from_entry(-0.2),
                target=[leg(from_entry(0.02), 0.12), leg(from_entry(0.05), 0.4), leg(from_entry(0.1))])
        first = [flat(100.0, 1.0), (100.0, 100.0, 99.0, 100.0, 0.0, 0.0), flat(100.0, 1.0)]
        for kind, rows, avg in ((lambda c: limit(c - 1.0), first + [(100.0, 100.5, 98.5, 100.0, 0.0, 0.0)], 99.0),
                                (lambda c: "market", [flat(100.0, 1.0), flat(100.0, 1.0), flat(100.0)], 100.0)):
            step = self.step(rows, rules(kind), size=units(5), lot=1)
            self.assertIn("add", [f["kind"] for f in step.expected_fills])
            got = [(i["reason"], i["qty"], i.get("leg")) for i in step.intents]
            # 10 units: 0.12 is one lot now (it was none of 5), 0.4 is 4, the rest is 5
            self.assertEqual(got, [("stop", 10.0, None), ("target", 1.0, 1), ("target", 4.0, 2), ("target", 5.0, 3)])
            np.testing.assert_allclose([i["price"] for i in step.intents], [avg * r for r in (0.8, 1.02, 1.05, 1.1)])
            res = hand(rows + [(100.0, 112.0, 100.0, 111.0, 0.0, 0.0)], rules(kind), size=units(5), lot=1)
            self.assertEqual([q for _, _, q in fills(res, len(rows))], [-1.0, -4.0, -5.0])

    def test_replay_from_the_intents(self):
        """0014 §6: an exchange that knows nothing of the strategy, given each bar's intents alone, fills what the backtest
        fills."""
        n = resized = 0
        for sp, s, df, res in reference_corpus():
            if sp["fill_bar"] or sp["moc"] or sp["size"] == "risk" or not sp["decision"]:
                continue
            live = s.live()
            pos, orders = 0.0, []
            slip = sp["tick"] or 0.01
            for t, row in enumerate(df[[k for k, _ in s.inputs]].to_dict("records")):
                step = quiet(live.update, **row)
                if row["open"] == row["open"]:
                    got = exchange(orders, pos, row, slip)
                    want = [(f["price"], f["qty"]) for f in step.expected_fills]
                    if got is None:
                        resized += 1
                        self.assertIn("add", [f["kind"] for f in step.expected_fills])
                    else:
                        self.assertEqual(len(got), len(want), (sp["seed"], t, got, want, orders))
                        for g, w in zip(got, want):
                            np.testing.assert_allclose(g, w, rtol=1e-9)
                        n += len(want)
                    pos = step.values["position"]
                    orders = step.intents
        self.assertGreater(n, 400)
        self.assertGreater(resized, 5)  # and only bars with an add


def exchange(orders, pos, bar, slip):
    """The fills of ``orders`` on ``bar``: market orders at the open, then the resting ones along the path, a position's
    own exits before an entry at one price; an order whose position is gone is void. None when an add fills with legs still
    working: the model sizes them again at that fill, and the intents only show it with the next bar's."""
    out, side = [], float(np.sign(pos))
    bar = {k: round(bar[k], 9) for k in ("open", "high", "low", "close")}  # a grid's prices without their float noise
    walk = Walk(ts.path(bar["open"], bar["high"], bar["low"], bar["close"]))
    work = [{**o, **{k: round(o[k], 9) for k in ("price", "limit") if k in o}} for o in orders]
    entered = False

    def fill(o, px, qty):
        nonlocal pos, entered
        out.append((px + slip * float(np.sign(qty)), qty))
        pos += qty
        if abs(pos) < 1e-9:
            pos = 0.0
    for o in [o for o in work if o["type"] == "market"]:
        if o["reason"] == "exit":
            fill(o, bar["open"], -min(o.get("qty", abs(pos)), abs(pos)) * side)
        else:
            if pos * o["side"] < 0.0:
                fill(o, bar["open"], -pos)
            fill(o, bar["open"], o["qty"] * o["side"])
            entered = True
            if o["reason"] == "add":
                if any("leg" in w for w in work):
                    return None
                for w in work:
                    w["qty"] = w["qty"] + o["qty"] if w["reason"] not in ("entry", "add") else w["qty"]
        work.remove(o)
        if pos == 0.0 or (entered and o["reason"] == "entry"):
            return out
    was_flat = pos == 0.0
    while work:
        found = []
        for i, o in enumerate(work):
            is_entry = o["reason"] in ("entry", "add")
            if o["reason"] == "entry" and not was_flat:
                continue
            if o["type"] == "stop_limit":
                raw = entry_price({"side": o["side"], "stop": o["price"], "limit": o["limit"]}, bar["open"], bar["high"],
                                  bar["low"])
                hit = None if raw is None else (0.0, raw) if raw == bar["open"] else walk.reach(raw, raw > bar["open"])
            else:
                hit = walk.reach(o["price"], (o["side"] > 0) == (o["type"] == "stop"))
            if hit is not None:
                # two targets passed by one gap: the one the price would have reached first
                near = -o["side"] * o["price"] * 1e-9 if o["reason"] == "target" else 0.0
                found.append((hit[0], 3.0 if is_entry else 1.0 + near if o["reason"] == "target" else 0.0, i, hit[1]))
        if not found:
            return out
        arc = min(f[0] for f in found)
        _, _, i, px = min((f for f in found if f[0] <= arc + 1e-9), key=lambda f: (f[1], f[2]))
        o = work.pop(i)
        walk.go(arc, px)
        if o["reason"] in ("entry", "add"):
            fill(o, px, o["qty"] * o["side"])
            if o["reason"] == "entry":
                return out
            if any("leg" in w for w in work):
                return None
            for w in work:  # the runner's part: the exits cover the larger position as soon as the add fills
                if w["reason"] not in ("entry", "add"):
                    w["qty"] += o["qty"]
        else:
            fill(o, px, -min(o["qty"], abs(pos)) * float(np.sign(pos)))  # reduce-only
            if pos == 0.0:
                return out
    return out


class Checks(unittest.TestCase):
    def refused(self, code, orders, text, **kw):
        with self.assertRaises(WeirError) as e:
            hand([flat(10.0)], orders, **kw)
        self.assertIn(f"error[{code}]", str(e.exception))
        self.assertIn(text, str(e.exception))

    def test_w0232(self):
        for n in (0, 17, 1.5, True, "2"):
            self.refused("W0232", lambda c, s, x: Orders(entry=s, pyramiding=n), "pyramiding=")
        for x_ in (0.0, 1.5, -0.1, nan):
            self.refused("W0232", lambda c, s, x: Orders(entry=s, exit=part(x_)), "part() has the fraction")
            self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(from_entry(0.1), x_), leg(from_entry(0.2))]),
                         "leg() has the fraction")
        self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(from_entry(0.1), 0.2)] * 4), "4 legs")
        self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[]), "0 legs")
        # what would be ignored, or fail with another message
        for x_, text in ((None, "part() has no fraction"), (True, "part() has the fraction True"),
                         (np.False_, "part() has the fraction False")):
            self.refused("W0232", lambda c, s, x: Orders(entry=s, exit=part(x_)), text)
        self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(c, True), leg(c)]), "leg() has the fraction True")
        for last in (0.5, True):
            self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(c, 0.5), leg(c, last)]), "the last leg of")
        self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(c, 0.5), leg(c, x)]), "the last leg of")
        for only in (0.5, True):
            self.refused("W0232", lambda c, s, x: Orders(entry=s, target=[leg(c, only)]), "the only leg of")
        one, two = (hand([flat(10.0)], lambda c, s, x: Orders(entry=s, target=[leg(from_entry(0.1), 0.5), last])).strategy
                    for last in (leg(from_entry(0.2)), leg(from_entry(0.2), 1.0)))
        self.assertEqual(one.ir.to_text(), two.ir.to_text())  # 1.0 is all of what is left, as it does
        hand([flat(10.0)], lambda c, s, x: Orders(entry=s, target=[leg(c, 1)]))

    def test_w0405(self):
        two = [leg(from_entry(0.1), 0.5), leg(from_entry(0.2))]
        self.refused("W0405", lambda c, s, x: Orders(entry=s, target=two), "`margin=`", margin=Margin(0.5, 0.25, 0.0))
        self.refused("W0405", lambda c, s, x: Orders(entry=s, pyramiding=2), "`margin=`", margin=Margin(0.5, 0.25, 0.0))
        self.refused("W0405", lambda c, s, x: Orders(entry=s, target=two, breakeven=from_entry(-0.1)), "breakeven=level")
        self.refused("W0405", lambda c, s, x: Orders(entry=s, target=[from_entry(0.1), from_entry(0.2)]), "item 1")
        self.refused("W0405", lambda c, s, x: Orders(entry=s, target=[leg(from_entry(0.1)), leg(from_entry(0.2))]),
                     "no fraction")
        self.refused("W0405", lambda c, s, x: Orders(entry=s, exit=part(c)), "the fraction of part()")

        def volume(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume) -> Orders:
            return Orders(entry=1.0, exit=part(0.5))
        with self.assertRaises(WeirError) as e:
            Strategy(volume, "v", capacity=Capacity(0.1))
        self.assertIn("`capacity=`", str(e.exception))

    def test_the_program(self):
        """IR 32 and bit 16, only for a strategy that uses it; one leg, and ``pyramiding=1``, are the plain broker's."""
        plain = hand([flat(10.0)], lambda c, s, x: Orders(entry=s, target=from_entry(0.1), exit=x > 0.0)).strategy
        same_ = hand([flat(10.0)], lambda c, s, x: Orders(entry=s, target=[leg(from_entry(0.1))], exit=x > 0.0,
                                                          pyramiding=1)).strategy
        self.assertEqual(plain.ir.to_text(), same_.ir.to_text())
        s = hand([flat(10.0)], lambda c, s, x: Orders(entry=s, pyramiding=2)).strategy
        self.assertTrue(s.ir.to_text().startswith("weir-ir 32\n"))
        node = next(n for n in s.ir.nodes if n.op == "broker")
        self.assertEqual(engine_py.broker_flags(node.params), engine_py.FLAG_SCALING)
        self.assertEqual(node.params[-5:], (2.0, 0.0, 1.0, 0.0, 0.0))

    def test_a_block_that_is_not_one_is_refused(self):
        s = hand([flat(10.0)], lambda c, s, x: Orders(entry=s, pyramiding=2, target=from_entry(0.1))).strategy
        params = next(n for n in s.ir.nodes if n.op == "broker").params
        for block in ((1.0, 0.0, 1.0, 0.0, 0.0), (17.0, 0.0, 1.0, 0.0, 0.0), (2.0, 2.0, 1.0, 0.0, 0.0),
                      (2.0, 0.0, 4.0, 1.0, 1.0), (2.0, 0.0, 2.0, 0.0, 0.0), (2.0, 0.0, 1.0, 1.0, 0.0),
                      (2.0, 0.0, 2.0, 3.0, 0.0)):
            with self.assertRaises(ValueError):
                engine_py.Broker(params[:-5] + block)

    def test_a_state_no_stream_can_be_in_is_refused(self):
        s = hand([flat(10.0, 1.0), flat(10.0)], lambda c, s, x: Orders(entry=s, pyramiding=2)).strategy
        live = s.live(engine="python")
        for r in (flat(10.0, 1.0), flat(10.0)):
            live.update(*r)
        from test_sizing import find_broker
        k = find_broker(live)
        for name, bad in (("entries", 3.0), ("entries", 0.0), ("part_qty", -1.0)):
            with mock.patch.object(k, name, bad):
                data = live.state_bytes()
            for engine in ENGINES:
                with self.assertRaises(weir.CorruptSnapshotError):
                    load_state(s, data, engine=engine)


# --- a rule may read the trade in any one place ---------------------------------------------------------------------
def _scaled(open, high, low, close, sig, **kw):
    """Orders whose legs and part are given, but for the one that ``kw`` replaces."""
    return dict(entry=sig, stop=from_entry(-0.02), pyramiding=3,
                target=[leg(from_entry(0.01), 0.3), leg(from_entry(0.02), 0.5), leg(from_entry(0.03))]) | kw


# name -> (the orders' arguments, the strategy's). ``r(a, b)`` is ``a`` while a position is open, else ``b``: with
# ``r = lambda a, b: b`` nothing reads the trade. Nothing else in the orders does
PLACES = {
    "entry": (lambda r, o, h, l, c, sig: dict(entry=r(0.0, 1.0) * sig, pyramiding=3), {}),
    "exit": (lambda r, o, h, l, c, sig: dict(entry=sig, exit=r(1.0, 0.0) > 0.5), {}),
    "part": (lambda r, o, h, l, c, sig: dict(entry=sig, exit=part(r(0.5, 0.2))), {}),
    "stop": (lambda r, o, h, l, c, sig: dict(entry=sig, stop=from_entry(-r(0.01, 0.03))), {}),
    "stop as a price": (lambda r, o, h, l, c, sig: dict(entry=where(sig > 0.0, sig, 0.0), stop=l * (1.0 - r(0.01, 0.03))), {}),
    "target": (lambda r, o, h, l, c, sig: dict(entry=sig, target=from_entry(r(0.01, 0.03))), {}),
    "first leg's level": (lambda r, *a: _scaled(*a, target=[leg(from_entry(r(0.005, 0.01)), 0.5), leg(from_entry(0.03))]), {}),
    "first leg's fraction": (lambda r, *a: _scaled(*a, target=[leg(from_entry(0.01), r(0.5, 0.2)), leg(from_entry(0.02))]),
                             {}),
    "second leg's level": (lambda r, *a: _scaled(*a, target=[leg(from_entry(0.01), 0.5), leg(from_entry(r(0.02, 0.04)))]), {}),
    "second leg's fraction": (lambda r, *a: _scaled(*a, target=[leg(from_entry(0.01), 0.3), leg(from_entry(0.02), r(0.5, 0.2)),
                                                                leg(from_entry(0.03))]), {}),
    "third leg's level": (lambda r, *a: _scaled(*a, target=[leg(from_entry(0.01), 0.3), leg(from_entry(0.02), 0.5),
                                                            leg(from_entry(r(0.025, 0.05)))]), {}),
    "trail": (lambda r, o, h, l, c, sig: dict(entry=sig, stop=trail(c * r(0.01, 0.03))), {}),
    "trail(activate=)": (lambda r, o, h, l, c, sig: dict(
        entry=sig, stop=trail(c * 0.01, activate=from_entry(r(0.005, 0.02)))), {}),
    "breakeven": (lambda r, o, h, l, c, sig: dict(entry=sig, breakeven=Breakeven(from_entry(r(0.005, 0.02)), moves="stop")), {}),
    "breakeven's offset": (lambda r, o, h, l, c, sig: dict(
        entry=sig, breakeven=Breakeven(from_entry(0.008), moves="stop", offset=from_entry(r(0.004, 0.001)))), {}),
    "limit()": (lambda r, o, h, l, c, sig: dict(entry=sig, entry_type=limit(c * (1.0 - sig * r(0.002, 0.006))), pyramiding=3), {}),
    "stop()": (lambda r, o, h, l, c, sig: dict(entry=sig, entry_type=stop(c * (1.0 + sig * r(0.002, 0.006))), pyramiding=3), {}),
    "stop_limit()'s stop": (lambda r, o, h, l, c, sig: dict(
        entry=sig, entry_type=stop_limit(c * (1.0 + sig * r(0.002, 0.004)), c * (1.0 + sig * 0.006)), pyramiding=3), {}),
    "stop_limit()'s limit": (lambda r, o, h, l, c, sig: dict(
        entry=sig, entry_type=stop_limit(c * (1.0 + sig * 0.002), c * (1.0 + sig * r(0.002, 0.006))), pyramiding=3), {}),
    "cancel": (lambda r, o, h, l, c, sig: dict(
        entry=where(lag(sig, 1) != 0.0, 0.0, sig), entry_type=limit(c * (1.0 - sig * 0.004)), cancel=r(1.0, 0.0) > 0.5,
        pyramiding=3), {}),
    "units()": (lambda r, o, h, l, c, sig: dict(entry=sig, size=units(r(2.0, 5.0)), pyramiding=3), {}),
    "risk()": (lambda r, o, h, l, c, sig: dict(entry=sig, size=risk(r(20.0, 50.0)), stop=from_entry(-0.02), pyramiding=3), {}),
    "percent_of_equity(), at the decision": (
        lambda r, o, h, l, c, sig: dict(entry=sig, size=percent_of_equity(r(5.0, 10.0)), pyramiding=3), {"size_at": "decision"}),
    "initial_margin": (lambda r, o, h, l, c, sig: dict(entry=sig, initial_margin=r(1.0, 0.2) * 0.9, when_in_position="reverse"),
                       {"margin": Margin(0.5, 0.05, 0.5), "size": percent_of_equity(300)}),
    "maintenance_margin": (lambda r, o, h, l, c, sig: dict(entry=sig, maintenance_margin=r(0.3, 0.05)),
                           {"margin": Margin(0.4, 0.05, 0.5), "size": percent_of_equity(200)}),
    "slippage": (lambda r, o, h, l, c, sig: dict(entry=sig, costs=Costs(slippage=c * r(0.002, 0.001))), {}),
    "half_spread_pct": (lambda r, o, h, l, c, sig: dict(entry=sig, costs=Costs(half_spread_pct=r(0.2, 0.1))), {}),
}


def place(name, read, sleeves=None) -> Strategy:
    """The strategy that reads the trade in place ``name`` alone, by ``read(trade)``: a condition, or None for no read."""
    orders, kw = PLACES[name]

    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, trade: Trade) -> Orders:
        r = (lambda a, b: b) if read is None else (lambda a, b: where(read(trade), a, b))
        return Orders(**({"exit": lag(sig, 3) != 0.0} if name in ("stop", "stop as a price", "target") else {})
                      | orders(r, open, high, low, close, sig))
    size = {} if name.startswith(("units()", "risk()", "percent_of_equity()")) else {"size": units(5)}
    return Strategy(rules, "s", **{"capital": 10_000.0} | size | kw, sleeves=sleeves)


def place_frame(seed, n=400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(rng.normal(0.0, 0.001, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1.0 + 0.004 * rng.random(n)),
                         "low": np.minimum(o, c) * (1.0 - 0.004 * rng.random(n)), "close": c,
                         "sig": rng.choice([1.0, -1.0, 0.0], n, p=[0.3, 0.1, 0.6])})


class EveryPlaceThatReadsTheTrade(unittest.TestCase):
    """The trade read in one place of the orders and nowhere else: each is seen when the trade is given to its rules."""

    def test_each_runs_the_same_everywhere(self):
        """Python == Rust, live == backtest, the saved program == its source; and the read changes the orders."""
        df = place_frame(1)
        cols = [df[k].to_numpy() for k in ("open", "high", "low", "close", "sig")]
        for name in PLACES:
            with self.subTest(place=name):
                s = place(name, lambda t: t.in_position)
                self.assertTrue(s.ir.trade_state)
                want = matrix(quiet(s.backtest, df, engine="python"))
                self.assertFalse(same(want, matrix(quiet(place(name, None).backtest, df, engine="python"))))
                for engine in ENGINES:
                    self.assertTrue(same(want, matrix(quiet(s.backtest, df, engine=engine))), engine)
                    self.assertTrue(same(want, quiet(live_bars, s, df, engine)[2]), engine)
                if "rust" in ENGINES:
                    from weir.engine_rust import RustProgram
                    saved = quiet(RustProgram(s.ir, s.saved_ir()).batch, cols)
                    self.assertTrue(same(saved, np.asarray(quiet(s._program(None).batch, cols))))

    def test_each_on_a_panel(self):
        dfs = [place_frame(k, 150).assign(instrument=x, t=range(150)) for k, x in ((2, "A"), (3, "B"))]
        df = pd.concat(dfs).set_index(["t", "instrument"]).sort_index()
        for name in PLACES:
            s = place(name, lambda t: t.in_position, sleeves=2)
            for engine in ENGINES:
                with self.subTest(place=name, engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, df, engine="python")), matrix(quiet(s.backtest, df, engine=engine))))
                    self.assertEqual(quiet(check_live, [(name, s, df)], engine), [])

    def test_a_comparison_across_instruments_is_refused_in_each(self):
        """W0231, whatever the place: no engine is given the program."""
        for name in PLACES:
            with self.subTest(place=name), self.assertRaises(WeirError) as e:
                place(name, lambda t: cs_rank(t.open_pnl, pct=True) > 0.5, sleeves=2)
            self.assertEqual([d.code for d in e.exception.diagnostics], ["W0231"])

    def test_the_two_programs_that_were_refused(self):
        """A leg alone reads the trade; and beside an exit that does, a leg compares it across instruments."""
        def one(open: Price, high: Price, low: Price, close: Price, sig: Ratio, trade: Trade) -> Orders:
            return Orders(entry=sig, target=[leg(from_entry(0.01), where(trade.bars > 2, 0.5, 0.2)), leg(from_entry(0.02))])
        s, df = Strategy(one, "one"), place_frame(4)
        for engine in ENGINES:
            self.assertTrue(same(matrix(quiet(s.backtest, df, engine="python")), matrix(quiet(s.backtest, df, engine=engine))))

        def ranked(open: Price, high: Price, low: Price, close: Price, sig: Ratio, trade: Trade) -> Orders:
            return Orders(entry=sig, exit=trade.bars > 8, target=[leg(from_entry(0.01), cs_rank(trade.open_pnl, pct=True)),
                                                                  leg(from_entry(0.02))])
        with self.assertRaises(WeirError) as e:
            Strategy(ranked, "ranked", sleeves=2)
        self.assertIn("reads `trade.open_pnl`", str(e.exception))


class Goldens(unittest.TestCase):
    """``tests/golden/v32_scaling*`` (IR 32) were written once from ``scaling_golden_program`` by the Python engine: its
    programs and data still match them. (``cargo test`` checks that Rust reproduces them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import scaling_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v32_scaling.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v32_scaling.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        df = g.frame()
        b = quiet(s.backtest, df).bars
        held = b["position"] != 0.0
        self.assertEqual(b["entries"].max(), 4.0)
        self.assertGreaterEqual(int((held & (df["_split"] != 1.0)).sum()), 3)
        self.assertGreaterEqual(int((held & df["open"].isna()).sum()), 2)
        self.assertGreaterEqual(int((b["exit3_price"].notna()).sum()), 1)
        self.assertGreaterEqual(int((b["rule_ambiguous"] == 2.0).sum()), 1)
        self.assertGreaterEqual(int(b["leg_merged"].sum()), 10)

    def test_panel(self):
        import scaling_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v32_scaling_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v32_scaling_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), cube[:, r, lane]), at)


class PlantedBugs(unittest.TestCase):
    """§8's bugs of this phase, one at a time in the Python engine: the reference (or what is named) catches each. Rust's
    are in ``engine/src/scaling_tests.rs``."""

    @classmethod
    def setUpClass(cls):
        reference_corpus(), corpus()  # cached for every test: before any bug is planted, whatever class runs first

    def failures(self) -> int:
        n = 0
        for sp, s, df, _ in reference_corpus():
            n += bool(reference_failures(sp, s, df, quiet(s.backtest, df, engine="python")))
            if n >= 3:
                break
        return n

    def caught(self, name, bug):
        self.assertEqual(self.failures(), 0)
        with mock.patch.object(engine_py.Broker, name, bug):
            self.assertGreater(self.failures(), 0, "the planted bug wasn't caught")

    def caught_by(self, case, name, bug):
        """By a hand case, on the Python engine alone."""
        with mock.patch(f"{__name__}.ENGINES", ["python"]):
            Hand(case).debug()
            with mock.patch.object(engine_py.Broker, name, bug), self.assertRaises(AssertionError):
                Hand(case).debug()

    def test_the_average_in_another_order(self):
        """A last bit: only the hand case, and Rust, see it."""
        real = engine_py.Broker._added

        def bug(b, dq, fill, comm, adverse, out):
            q, avg = b.qty + dq, b.avg
            real(b, dq, fill, comm, adverse, out)
            b.avg = avg + (dq / q) * (b._price(fill) - avg)
        self.caught_by("test_the_average_on_a_grid", "_added", bug)

    def test_the_entry_commission_at_the_first_part(self):
        real = engine_py.Broker._close

        def bug(b, px, reason, out, W=nan, forced=False, units=math.inf):
            before, slot = b.entry_comm, b._slot()
            done = real(b, px, reason, out, W, forced, units)
            if done and b.qty != 0.0 and before:
                out[slot + 2] -= before
                b.entry_comm = 0.0
            return done
        self.caught_by("test_the_commission_of_the_entries_is_in_the_last_exit", "_close", bug)

    def test_a_leg_filled_twice(self):
        real = engine_py.Broker._leg_works

        def bug(b, i):
            return real(b, i) or (b.qty != 0.0 and b.leg_done[i])
        real_level = engine_py.Broker._leg_level

        def level(b, i):
            x = real_level(b, i)
            return b.t_first_leg if b.leg_done[i] and i == 0 else x
        real_size = engine_py.Broker._size_legs

        def size(b, out):
            real_size(b, out)
            b.t_first_leg = b.target
        units_ = engine_py.Broker._leg_units

        def leg_units(b, i):
            return b.leg_qty[i] or 1.0 if i < b.legs - 1 else units_(b, i)
        with mock.patch.multiple(engine_py.Broker, _leg_level=level, _size_legs=size, _leg_units=leg_units):
            self.caught("_leg_works", bug)

    def test_the_path_from_the_open_after_an_add(self):
        """The rest of the bar still ending at its open, as for a position held from it."""
        import inspect
        import textwrap
        source = textwrap.dedent(inspect.getsource(engine_py.Broker._scaled_walk))
        self.assertEqual(source.count("held = path\n"), 1)
        scope = dict(vars(engine_py))
        exec(source.replace("held = path\n", "pass\n"), scope)
        self.caught("_scaled_walk", scope["_scaled_walk"])
        self.caught_by("test_a_leg_that_an_add_inside_the_bar_makes_larger", "_scaled_walk", scope["_scaled_walk"])

    def test_legs_not_sized_again_by_an_add(self):
        real = engine_py.Broker._size_legs
        self.caught("_size_legs", lambda b, out: None if b.entries > 1.0 else real(b, out))

    def test_a_merged_legs_fraction_lost(self):
        def bug(b, out):
            for i in range(b.legs - 1):
                if not b.leg_done[i]:
                    x = b.pend_x[i]
                    b.leg_qty[i] = b._lots_after(min(x if x > 0.0 else 0.0, 1.0) * abs(b.qty), b.pend_lot)
        self.caught("_size_legs", bug)

    def test_levels_kept_after_an_add(self):
        self.caught("_replace_levels", lambda b: None)

    def test_the_add_before_the_stop(self):
        self.caught("_add_first", staticmethod(lambda path, seg, start, add_seg, add, k, fill: True))

    def test_an_add_kept_after_its_position(self):
        real = engine_py.Broker._flattened

        def bug(b, side):
            rest = (b.pend, b.pend_limit, b.pend_trigger)
            real(b, side)
            b.pend, b.pend_limit, b.pend_trigger = rest
        self.caught("_flattened", bug)

    def test_a_part_of_the_first_quantity(self):
        real = engine_py.Broker._part_units

        def bug(b, x, args):
            q, b.qty = b.qty, math.copysign(max(abs(b.qty), 8.0), b.qty) if b.qty else 0.0
            try:
                return real(b, x, args)
            finally:
                b.qty = q
        self.caught("_part_units", bug)

    def test_one_entry_too_many(self):
        self.caught("_adding", lambda b, side: b.scaling and b.qty * side > 0.0 and b.entries <= b.pyramiding)

    def test_the_farthest_leg_first(self):
        def bug(b, side):
            level, leg_ = nan, 0
            for i in range(b.legs):
                x = b._leg_level(i)
                if b._leg_works(i) and x == x and (level != level or (x > level if side > 0.0 else x < level)):
                    level, leg_ = x, i
            return level, leg_
        self.caught("_next_leg", bug)

    def test_the_rest_kept_after_a_breach(self):
        self.caught_by("test_account_rules", "_post_part", lambda b, raw, out: b._post_fill(raw))

    def test_the_account_level_of_the_position_before_the_add(self):
        """The level kept from before the bar's fills, and no level at all: the walk along the path finds both."""
        real = engine_py.Broker._account_event

        def old_level(b, side, walk, hi):
            q, avg = b.qty, b.avg
            if b.exits or b.added:
                b.qty = q / 2.0
            try:
                return real(b, side, walk, hi)
            finally:
                b.qty, b.avg = q, avg
        for bug in (old_level, lambda b, side, walk, hi: (None, None, 0.0, nan, [])):
            result = unittest.TestResult()
            with mock.patch.object(engine_py.Broker, "_account_event", bug):
                Corpus("test_the_daily_limit_on_the_path").run(result)
            self.assertTrue(result.failures or result.errors)

    def test_an_add_over_the_contract_limit(self):
        real = engine_py.Broker._contract_cut

        def bug(b, q):
            held, b.qty = b.qty, 0.0
            try:
                return real(b, q)
            finally:
                b.qty = held
        self.caught_by("test_account_rules", "_contract_cut", bug)


if __name__ == "__main__":
    unittest.main()
