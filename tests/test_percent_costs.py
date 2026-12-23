"""Design 0039, phase 1: slippage and spread as a percent of the price (the percent-costs bit, IR 21).

- Compatibility: programs that don't use them keep their IR version, text,
  fingerprint, outputs, trades, snapshots and walk-forward switch costs
  (``percent_costs_compat.py``, a fixture written on main before LUC-133).
- An independent reference of §3.2 and D9 (``adverse``), written from the
  design alone in exact arithmetic: each fill's adverse move from its price
  before costs, the off-grid constants and the percents, rounded up once on a
  tick grid after 0002's snap. Every fill of a random corpus (biased so that
  every rule fires, asserted) is checked against it, its price before costs
  must be one the bar offers (the open, a level inside the bar, the close),
  and each trade's ``res.costs()`` must sum exactly to what it paid.
- Rust == Python on every output, single and panel; batch == live (the
  Python and Rust streams, the live panel, ``backtest(live.log)``, the
  independent row schedule); causality; snapshots split at random bars;
  ``expected_fills``' ``adverse``.
- §3.2's hand cases with exact fractions, the walk-forward switch cost (D11),
  the codes (W0245, W0247, W0248, W0405 relaxed under the bit), IR 21, and
  the planted bugs of §8 that phase 1 can hold, each caught, then reverted
  (Rust's are in ``engine/src/broker.rs``).
"""

import functools
import json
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

from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import live_rows, matrix, quiet  # noqa: E402
from test_panel_strategies import row_schedule  # noqa: E402
from entry_orders_golden_program import _prices  # noqa: E402
import sweep_factories as SF  # noqa: E402
import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, WeirError, WeirWarning,  # noqa: E402
                  engine_py, from_entry, lag, limit, load_state, percent_of_equity, portfolio, risk, stop, units,
                  Weights, where)
from weir.compiler import PERCENT_COSTS_IR_VERSION  # noqa: E402
from weir.orders import COST_PARTS, Strategy  # noqa: E402
from weir.ticks import LEVEL_SNAP, LEVEL_SNAP_MAX  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_PERCENT_COSTS_SINGLE", "60"))
N_PANEL = int(os.environ.get("WEIR_PERCENT_COSTS_PANEL", "12"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
# (price, adverse, units) of each slot, in ``orders.fill_events``' numbering: the first exit slot, the entry, the second
SLOTS = (("exit_price", "exit_adverse", "exit_qty"), ("entry_price", "entry_adverse", "entry_qty"),
         ("exit2_price", "exit2_adverse", "exit2_qty"))


# --- the corpus --------------------------------------------------------------------------------
def draw(seed, *, sleeves=None, capital=10_000.0):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed, "sleeves": sleeves, "capital": capital}
    sp["tick"] = [None, None, 0.25, 1.0, 0.01][int(rng.integers(5))]
    sp["fs"] = float(rng.choice([0.0, 0.002, 0.05, 0.3]))
    sp["fh"] = float(rng.choice([0.0, 0.01, 0.1])) if sp["fs"] else float(rng.choice([0.01, 0.1]))
    on = sp["tick"] is not None
    # absolute constants: on a grid whole ticks, plus an off-grid half spread (D9) half the time
    sp["slip_ticks"] = int(rng.integers(0, 3)) if on else 0
    sp["half_spread"] = (float(rng.choice([0.0, 0.1, sp["tick"] * 0.3])) if on
                         else float(rng.choice([0.0, 0.005, 0.02])))
    sp["slippage"] = 0.0 if on else float(rng.choice([0.0, 0.01, -0.002]))  # a negative one is kept (D12)
    sp["policy"] = ["ignore", "reverse"][int(rng.integers(2))]
    sp["entry"] = ["market", "market", "limit", "stop"][int(rng.integers(4))] if sp["policy"] == "ignore" else "market"
    sp["stop"] = float(rng.choice([-0.01, -0.03])) if rng.random() < 0.7 else None
    sp["target"] = float(rng.choice([0.01, 0.03])) if rng.random() < 0.5 else None
    sp["moc"] = rng.random() < 0.4
    sp["size"] = ["units", "percent", "risk"][int(rng.integers(3))] if sp["stop"] else "units"
    sp["block"] = [None, None, "capacity", "margin"][int(rng.integers(4))]
    return sp


def costs_of(sp) -> Costs:
    return Costs(commission_pct=0.03, commission_per_order=0.2, slippage=sp["slippage"], slippage_ticks=sp["slip_ticks"],
                 half_spread=sp["half_spread"], slippage_pct=sp["fs"], half_spread_pct=sp["fh"])


def build(sp, *, name=None, costs=None):
    tick = sp["tick"]
    P = Price if tick is None else Price(tick=tick)

    def orders(sig, lvl, flag, mm=None) -> Orders:
        kw = {} if mm is None else {"maintenance_margin": mm}
        if sp.get("mconst") is not None:  # a constant maintenance margin given to Orders
            kw["maintenance_margin"] = sp["mconst"]
        if sp["entry"] == "limit":
            kw["entry_type"] = limit(lvl)
        elif sp["entry"] == "stop":
            kw["entry_type"] = stop(lvl)
        if sp["stop"] is not None:
            kw["stop"] = from_entry(sp["stop"])
        if sp["target"] is not None:
            kw["target"] = from_entry(sp["target"])
        if sp["moc"]:
            kw["exit_on_close"] = lag(flag, 1) > 0.0
        return Orders(entry=sig, when_in_position=sp["policy"], **kw)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, flag: Ratio) -> Orders:
        return orders(sig, lvl, flag)

    fn = rules
    if sp["block"] in ("capacity", "both"):
        def rules_v(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, lvl: Price, flag: Ratio) -> Orders:
            return rules(open, high, low, close, sig, lvl, flag)
        fn = rules_v
    if sp.get("mseries") is not None:  # a maintenance margin series (design 0022), with capacity
        def rules_m(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, lvl: Price, flag: Ratio,
                    mm: Ratio) -> Orders:
            return orders(sig, lvl, flag, margin_expr(sp.get("mexpr"), mm))
        fn = rules_m
    size = {"units": units(50), "percent": percent_of_equity(sp.get("pct", 150)), "risk": risk(200.0)}[sp["size"]]
    return Strategy(fn, name or f"p{sp['seed']}", size=size, costs=costs or costs_of(sp), capital=sp["capital"],
                    sleeves=sp["sleeves"],
                    capacity=Capacity(0.3, impact=0.03) if sp["block"] in ("capacity", "both") else None,
                    margin=Margin(0.3, sp.get("maintenance", 0.25), 0.5) if sp["block"] in ("margin", "both") else None)


def columns(rng, T, high, low, sp):
    sig = np.where(rng.random(T) < 0.4, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.choice([0.0, 0.001, 0.004], T) + rng.integers(0, 97, T) / 100_000.0
    if sp["entry"] == "stop":
        lvl = np.where(buy, high * (1.0 + u), low * (1.0 - u))
    else:
        lvl = np.where(buy, low * (1.0 + u), high * (1.0 - u))
    return {"sig": sig, "lvl": lvl, "flag": (rng.random(T) < 0.2).astype(float),
            "volume": rng.choice([30.0, 200.0, 5_000.0], T)}


def single_data(sp, T=300):
    rng = np.random.default_rng(50_000 + sp["seed"])
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan = rng.random(T) < 0.03
    for x in (o, h, lo, c):
        x[nan] = np.nan
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2024-01-01", periods=T, freq="1h")).assign(**columns(rng, T, h, lo, sp))
    if sp.get("mseries") is not None:
        df["mm"] = margin_series(sp, T, 0)
    return df if sp["block"] in ("capacity", "both") else df.drop(columns="volume")


def margin_expr(kind, mm):
    """``sp["mexpr"]``: the maintenance margin series as given (None), or computed with an operator with memory
    (True or "lag": the bar before's; "ema"; "window": a rolling maximum), or through exp and log ("exp")."""
    if not kind:
        return mm
    if kind is True or kind == "lag":
        return lag(mm, 1)
    if kind == "ema":
        return mm.ewm(span=4).mean()
    if kind == "window":
        return mm.rolling(3).max()
    if kind == "exp":
        return weir.exp(weir.log(mm.ewm(span=4).mean()))
    raise ValueError(kind)


def margin_series(sp, T, j):
    """``sp["mseries"]``: one maintenance margin for every bar, or a tuple drawn from bar by bar (NaN: the
    constant; above the initial margin: out of range, the constant too)."""
    m = sp["mseries"]
    if not isinstance(m, tuple):
        return np.full(T, float(m))
    return np.random.default_rng(70_000 + 31 * sp["seed"] + j).choice(np.array(m, dtype=float), T)


def panel_data(sp):
    rng = np.random.default_rng(60_000 + sp["seed"])
    n, T = int(rng.integers(2, 6)), 150
    times = pd.date_range("2024-01-01", periods=T, freq="1h")
    parts = []
    for j in range(n):
        a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
        b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
        o, h, lo, c = _prices(rng, b - a, tick=sp["tick"])
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}).assign(**columns(rng, b - a, h, lo, sp))
        if sp.get("mseries") is not None:
            df["mm"] = margin_series(sp, b - a, j)
        keep = rng.random(b - a) >= 0.08
        keep[0] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    out = pd.concat(parts).sort_index(level=0, kind="stable")
    return out if sp["block"] in ("capacity", "both") else out.drop(columns="volume")


@functools.lru_cache(maxsize=None)
def single_corpus():
    out = []
    for seed in range(N_SINGLE):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(700, 700 + N_PANEL):
        sp0 = draw(seed)
        df = panel_data(sp0)
        n = df.index.get_level_values(1).nunique()
        sp = dict(sp0, sleeves=n, capital=10_000.0 * n)
        s = build(sp)
        out.append((sp, s, df, quiet(s.backtest, df, engine="python")))
    return out


# --- the reference: §3.2 and D9 from the design alone, exact -----------------------------------
def cost_ticks(x: Fraction, tick: Fraction) -> int:
    """D9: a positive float part in whole ticks, rounded up once after 0002 §4.4's snap (exact arithmetic)."""
    if x <= 0:
        return 0
    scaled = x / tick
    nearest = math.floor(scaled + Fraction(1, 2))
    if abs(scaled - nearest) <= min(abs(nearest) * Fraction(LEVEL_SNAP), Fraction(LEVEL_SNAP_MAX)):
        return nearest
    return math.ceil(scaled)


def adverse(sp, raw: float) -> float:
    """The adverse move per unit of a fill at ``raw`` (a price), without impact: off a grid ``adv + |raw| *
    (fs + fh)`` in floats, in §3.2's order; on a grid the whole ticks plus the float part rounded up once."""
    fsum = sp["fs"] / 100.0 + sp["fh"] / 100.0
    if sp["tick"] is None:
        return (sp["slippage"] + sp["half_spread"]) + abs(raw) * fsum
    tick = Fraction(sp["tick"]).limit_denominator(1000)
    x = float(sp["half_spread"]) if Fraction(sp["half_spread"]) / tick % 1 else 0.0  # an off-grid constant (A_h)
    whole = sp["slip_ticks"] + (0 if x else int(Fraction(sp["half_spread"]).limit_denominator(1000) / tick))
    x = x + abs(raw) * fsum  # the float part, as the broker sums it
    return float((whole + cost_ticks(Fraction(x), tick)) * tick)


def fills_of(bars):
    """Every fill: (bar, slot, price, adverse, units)."""
    out = []
    for slot, (p, a, q) in enumerate(SLOTS):
        if a not in bars:  # a broker with one exit slot has no second
            continue
        px, adv = bars[p].to_numpy(), bars[a].to_numpy()
        qty = bars[q].to_numpy() if q in bars else np.full(len(px), np.nan)
        for t in np.flatnonzero(~np.isnan(px)):
            out.append((int(t), slot, float(px[t]), float(adv[t]), float(qty[t])))
    return out


def fill_side(bars, t, slot):
    """+1 for a buy fill, -1 for a sell: an entry's side is its quantity's, an exit's the opposite of the
    position it closed (a market-on-close after an entry closes that entry)."""
    q = bars["entry_qty"].to_numpy()[t]
    if slot == 1:
        return math.copysign(1.0, q)
    entered = q == q and q != 0.0
    if entered and (slot == 2 or engine_py.after_entry(bars["exit_reason"].to_numpy()[t])):
        return -math.copysign(1.0, q)  # it closes the bar's own entry
    pos = bars["position"].to_numpy()[:t]
    before = pos[~np.isnan(pos)]
    held = before[-1] if len(before) else 0.0
    return -math.copysign(1.0, held)


def reference_failures(sp, bars, d) -> tuple:
    """(failures, events) on one instrument: each fill's adverse move against ``adverse`` of its price before
    costs, which must be one the bar offers."""
    out, ev = [], {}
    o, h, lo, c = (d[k] for k in ("open", "high", "low", "close"))
    for t, slot, px, a, _ in fills_of(bars):
        side = fill_side(bars, t, slot)
        raw = px - side * a
        if sp["tick"] is not None:
            raw = round(raw / sp["tick"]) * sp["tick"]
        if sp["block"] != "capacity":
            want = adverse(sp, raw)
            if not (a == want or abs(a - want) <= 1e-12 * max(1.0, abs(want))):
                out.append(f"bar {t} slot {slot}: adverse {a!r} != {want!r} (raw {raw!r})")
                break
        elif a < adverse(sp, raw) - 1e-9:
            out.append(f"bar {t} slot {slot}: adverse {a!r} below its costs without impact")
            break
        tol = 1e-9 * abs(raw)
        if not (abs(raw - o[t]) <= tol or abs(raw - c[t]) <= tol or lo[t] - tol <= raw <= h[t] + tol):
            out.append(f"bar {t} slot {slot}: raw {raw!r} outside the bar")
            break
        pct = abs(raw) * (sp["fs"] + sp["fh"]) / 100.0
        where = "gap" if abs(raw - o[t]) <= tol else "close" if abs(raw - c[t]) <= tol else "level"
        reason = bars[SLOTS[slot][0].replace("price", "reason")].to_numpy()[t] if slot != 1 else 0.0
        for k, hit in (("percent", pct > 0), (where, True), ("slot3", slot == 2),
                       ("rounded", sp["tick"] is not None and sp["block"] != "capacity" and pct > 0),
                       ("liquidation", reason == engine_py.LIQUIDATION), ("capacity", sp["block"] == "capacity")):
            ev[k] = ev.get(k, 0) + int(hit)
    return out, ev


def instruments(sp, res, df):
    """(bars, columns) per instrument."""
    if "inst" not in (df.index.names or []):
        return [(res.bars, {k: df[k].to_numpy() for k in df.columns})]
    return [(res[n].bars, {k: df.iloc[res._rows[n]][k].to_numpy() for k in df.columns}) for n in res.instruments]


def corpus_failures() -> tuple:
    fails, total = [], {}
    for corpus in (single_corpus(), panel_corpus()):
        for sp, s, df, res in corpus:
            for bars, d in instruments(sp, res, df):
                f, ev = reference_failures(sp, bars, d)
                fails += [f"seed {sp['seed']}: {x}" for x in f]
                for k, v in ev.items():
                    total[k] = total.get(k, 0) + v
    return fails, total


def costs_failures(sp, res) -> list:
    """``res.costs(exact=True)``: each trade's parts sum to its total, the totals to the commission plus every
    fill's adverse money, on a grid ``rounding`` is at least 0 without capacity, and off a grid it is a float
    residue."""
    out = []
    c = res.costs(exact=True)
    closed = c[~c["open"]]
    if list(closed["entry_bar"]) != list(res.trades["entry_bar"]) or \
            list(closed["exit_bar"]) != list(res.trades["exit_bar"]):
        out.append("its trades aren't res.trades")
    if (res.open_trade is None) == bool(c["open"].any()):
        out.append("its open trade isn't res.open_trade")
    floats = res.costs()
    if not np.allclose(floats["total"].to_numpy(), np.array([float(v) for v in c["total"]]), rtol=1e-9, atol=1e-9):
        out.append("the float table isn't the exact one")
    pv = 1.0
    for _, r in c.iterrows():
        parts = sum(r[p] for p in ("commission", "slippage", "spread", "impact", "rounding"))
        if parts != r["total"]:
            out.append(f"trade at {r['entry_bar']}: parts {parts} != total {r['total']}")
    adverse_money = sum(Fraction(abs(q if q == q else 0.0)) * Fraction(pv) * Fraction(a) for _, slot, _, a, q in
                        fills_of(res.bars) if slot == 1)
    entries = Fraction(0)
    for t, slot, px, a, q in fills_of(res.bars):
        if slot == 1:
            entries += Fraction(abs(res.bars["entry_qty"].to_numpy()[t])) * Fraction(a)
    if entries != adverse_money:
        out.append("entry adverse money")
    if sp["tick"] is not None and sp["block"] != "capacity" and any(v < 0 for v in c["rounding"]):
        out.append("a negative rounding on a grid")
    if sp["tick"] is None and sp["block"] != "capacity" and any(abs(v) > 1e-9 for v in c["rounding"]):
        out.append("a rounding off a grid beyond float residue")
    return out


def live_bars(s, df, engine):
    live = s.live(engine=engine)
    steps = [live.update(**r) for r in live_rows(s, df)]
    return steps, np.array([[st.values[k] for k in s.bar_columns] for st in steps])


def perturb(df, rows, rng, tick=None):
    noisy = df.copy()
    k = int(rows.sum())
    o = noisy.loc[rows, "open"].to_numpy()
    c = o * (1.0 + 0.1 * (rng.random(k) - 0.5))
    noisy.loc[rows, "close"] = c
    noisy.loc[rows, "high"] = np.maximum(o, c) * (1.0 + 0.05 * rng.random(k))
    noisy.loc[rows, "low"] = np.minimum(o, c) * (1.0 - 0.05 * rng.random(k))
    for col in ("sig", "lvl", "flag"):
        noisy.loc[rows, col] = rng.permutation(noisy.loc[rows, col].to_numpy())
    if tick:
        for col in ("open", "high", "low", "close"):
            noisy[col] = np.round(noisy[col] / tick) * tick
        noisy["high"] = noisy[["open", "high", "close"]].max(axis=1)
        noisy["low"] = noisy[["open", "low", "close"]].min(axis=1)
    return noisy


# --- hand cases ---------------------------------------------------------------------------------
def hand(rows, *, tick=None, costs=None, policy="ignore", stop_=None, moc=None, size=None, capacity=None,
         volume=None, margin=None):
    """A strategy over hand-written bars (o, h, l, c, sig) and its Python result, after checking Rust agrees."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, mc: Ratio, volume: Volume) -> Orders:
        kw = {}
        if stop_ is not None:
            kw["stop"] = stop_
        if moc is not None:
            kw["exit_on_close"] = lag(mc, 1) > 0.0  # decided at the bar before
        return Orders(entry=sig, when_in_position=policy, **kw)

    s = Strategy(rules, "hand", size=size or units(10), costs=costs, capital=100_000.0, capacity=capacity,
                 margin=margin)
    a = np.array(rows, dtype=float)
    df = pd.DataFrame({"open": a[:, 0], "high": a[:, 1], "low": a[:, 2], "close": a[:, 3], "sig": a[:, 4],
                       "mc": moc if moc is not None else np.zeros(len(a)),
                       "volume": volume if volume is not None else np.full(len(a), 1e9)},
                      index=pd.date_range("2024-01-01", periods=len(a), freq="1h"))
    res = quiet(s.backtest, df, engine="python")
    for engine in ENGINES[1:]:
        assert same(matrix(quiet(s.backtest, df, engine=engine)), matrix(res)), "Rust != Python"
    return s, res.bars, res


def fr(x):
    return Fraction(x)


class Hand(unittest.TestCase):
    """§3.2's rows, values written out (exact fractions where the arithmetic is exact)."""

    def test_a_market_fill_a_gap_and_a_level(self):
        # 0.1% slippage, 0.05% half spread, a cent of slippage: a = 0.01 + |raw| * 0.0015
        c = Costs(slippage=0.01, slippage_pct=0.1, half_spread_pct=0.05)
        a = lambda raw: 0.01 + abs(raw) * (0.001 + 0.0005)  # noqa: E731 (§3.2's order of operations)
        _, b, _ = hand([[100, 100, 100, 100, 1], [101, 102, 100.5, 101.5, 0], [100, 100.5, 94, 96, 0]],
                       costs=c, stop_=95.0)
        self.assertEqual(b["entry_price"].iat[1], 101.0 + a(101.0))
        self.assertEqual(b["entry_adverse"].iat[1], a(101.0))
        self.assertEqual(b["exit_price"].iat[2], 95.0 - a(95.0))  # the level inside the bar
        self.assertEqual(b["exit_adverse"].iat[2], a(95.0))
        # a short's stop gapped through: of the open
        _, b, _ = hand([[100, 100, 100, 100, -1], [100, 100, 100, 100, 0], [120, 121, 119, 120, 0]],
                       costs=c, stop_=110.0)
        self.assertEqual(b["exit_price"].iat[2], 120.0 + a(120.0))

    def test_a_negative_price(self):
        """|price(raw)|: a percent on a negative price is still a cost (D2)."""
        c = Costs(slippage_pct=1.0)
        _, b, _ = hand([[-10, -9, -11, -10, 1], [-10, -9, -11, -9.5, 0]], costs=c, moc=np.array([1.0, 0.0]))
        self.assertEqual(b["entry_price"].iat[1], -10.0 + 10.0 * 0.01)
        self.assertEqual(b["exit_price"].iat[1], -9.5 - 9.5 * 0.01)  # a market-on-close: of the close
        self.assertGreater(b["entry_adverse"].iat[1], 0.0)

    def test_one_round_up_on_a_grid(self):
        # 0.1 of off-grid half spread + 400 * 0.05% = 0.3: two quarters, plus a whole tick of slippage
        c = Costs(slippage_ticks=1, half_spread=0.1, slippage_pct=0.05)
        _, b, _ = hand([[400, 400, 400, 400, 1], [400, 400, 400, 400, 0]], tick=0.25, costs=c)
        self.assertEqual(b["entry_price"].iat[1], 400.75)
        self.assertEqual(fr(b["entry_adverse"].iat[1]), fr(3) / 4)

    def test_a_few_ulps_over_a_tick_snaps(self):
        """300 * 0.0001 is 0.030000000000000002: three cents, not four."""
        self.assertGreater(300 * (0.01 / 100.0), 0.03)
        _, b, _ = hand([[300, 300, 300, 300, 1], [300, 300, 300, 300, 0]], tick=0.01, costs=Costs(slippage_pct=0.01))
        self.assertEqual(b["entry_price"].iat[1], 300.03)

    def test_a_half_tick_spread_on_a_one_tick_market(self):
        """Half a tick of spread costs a tick per side (with a percent too small to add a tick), and so does
        half a tick of spread with half a tick's worth of percent slippage (100 * 0.125% = 0.125)."""
        for c in (Costs(half_spread=0.125, slippage_pct=1e-6), Costs(half_spread=0.125, slippage_pct=0.125)):
            with self.subTest(costs=c):
                _, b, _ = hand([[100, 100, 100, 100, -1], [100, 100, 100, 100, 0]], tick=0.25, costs=c)
                self.assertEqual(b["entry_price"].iat[1], 99.75)

    def test_impact_joins_the_round_up(self):
        """0.1 of half spread plus 0.316 of impact: two quarters together (three, rounded apart)."""
        cap = Capacity(None, impact=0.001)
        _, b, _ = hand([[100, 100, 100, 100, 1], [100, 100, 100, 100, 0]], tick=0.25, size=units(10),
                       costs=Costs(half_spread=0.1, half_spread_pct=0.0001), capacity=cap, volume=np.full(2, 1.0))
        imp = 100.0 * (0.001 * math.sqrt(10.0))
        self.assertEqual(b["entry_price"].iat[1], 100.5)
        self.assertEqual(b["impact"].iat[1], 10.0 * imp)  # the impact before the round-up, a price

    def test_sizing_and_margin_read_the_adverse_move(self):
        """percent_of_equity sizes at the open plus its adverse move; a liquidation pays a percent of its
        level."""
        c = Costs(slippage_pct=1.0)
        _, b, _ = hand([[100, 100, 100, 100, 1], [100, 100, 100, 100, 0]], costs=c, size=percent_of_equity(100))
        self.assertEqual(b["entry_qty"].iat[1], 100_000.0 / (100.0 + 100.0 * 0.01))
        _, b, _ = hand([[100, 100, 100, 100, 1], [100, 100, 100, 100, 0], [100, 100, 40, 50, 0]], costs=c,
                       size=percent_of_equity(300), margin=Margin(0.4, 0.3, 0.0))
        t = int(np.flatnonzero((b["exit_reason"] == engine_py.LIQUIDATION).to_numpy())[0])
        px, a = b["exit_price"].iat[t], b["exit_adverse"].iat[t]
        self.assertEqual(a, abs(px + a) * 0.01)

    def test_every_new_field_at_0_is_todays_broker(self):
        """Costs(slippage_pct=0, half_spread_pct=0) is Costs(): the same program, IR and fingerprint."""
        sp = draw(3)
        a = build(sp, costs=Costs(slippage=0.01))
        b = build(sp, costs=Costs(slippage=0.01, slippage_pct=0.0, half_spread_pct=0.0))
        self.assertEqual(a.saved_ir(), b.saved_ir())
        self.assertEqual(Costs(slippage_pct=0.0), Costs())
        self.assertEqual(hash(Costs(slippage_pct=0.0)), hash(Costs()))
        self.assertNotEqual(Costs(slippage_pct=0.1), Costs())

    def test_costs_breakdown_by_hand(self):
        """res.costs(): one round trip, every part written out."""
        c = Costs(commission_per_unit=0.01, slippage=0.01, half_spread_pct=0.1)
        _, b, res = hand([[100, 100, 100, 100, 1], [100, 101, 99, 100, -1], [110, 110, 110, 110, 0]], costs=c,
                         policy="reverse")
        t = res.costs(exact=True)
        self.assertEqual(list(t["open"]), [False, True])
        first = t.iloc[0]
        self.assertEqual(first["commission"], fr(20 * 0.01))  # 10 units each way, a cent a unit
        self.assertEqual(first["slippage"], 20 * fr(0.01))
        self.assertEqual(first["spread"], 10 * fr(100.0) * fr(0.001) + 10 * fr(110.0) * fr(0.001))
        self.assertEqual(first["total"], sum(first[p] for p in ("commission", "slippage", "spread", "impact",
                                                                 "rounding")))
        self.assertEqual(first["impact"], 0)

    def test_expected_fills_carry_their_adverse_move(self):
        sp = draw(5)
        s = build(sp)
        df = single_data(sp)
        steps, _ = quiet(live_bars, s, df, "python")
        res = quiet(s.backtest, df, engine="python")
        n = 0
        for t, st in enumerate(steps):
            for f in st.expected_fills:
                n += 1
                col = "entry_adverse" if f["kind"] == "entry" else "exit_adverse"
                if f["kind"] != "entry" and "exit2_adverse" in res.bars and f["price"] == res.bars["exit2_price"].iat[t] \
                        and res.bars["exit2_adverse"].iat[t] == res.bars["exit2_adverse"].iat[t]:
                    col = "exit2_adverse"
                self.assertEqual(f["adverse"], res.bars[col].iat[t])
        self.assertGreater(n, 20)
        plain = build(sp, costs=Costs(slippage=0.01) if sp["tick"] is None else Costs(slippage_ticks=1))
        steps, _ = quiet(live_bars, plain, df, "python")
        self.assertTrue(all("adverse" not in f for st in steps for f in st.expected_fills))


# --- res.costs() on bars where several fills meet --------------------------------------------------
FLAT = [[100, 100, 100, 100, 1], [100, 100, 100, 100, -1], [100, 100, 100, 100, 0], [100, 100, 100, 100, 0]]
VOLUME = np.array([250.0, 250.0, 1_000.0, 1_000.0])


def impact_money(q, price, k, u, w, tick=None):
    """0021's impact of one fill, from its formula: ``|q| * (|price| * (k * sqrt(u / W)))``, the impact per unit
    rounded up to whole ticks on its own on a ``tick`` grid (0021 without percent costs)."""
    imp = abs(price) * (k * math.sqrt(u / w))
    return abs(q) * (math.ceil(imp / tick) * tick if tick else imp)


class CostsBreakdown(unittest.TestCase):
    """res.costs() against a hand computation and a zero-cost twin, on the bars where fills of two trades meet:
    a reversal at the open (W the open reference for both legs), and a reversal then a market-on-close of the new
    position (W the bar's own volume for the close), with and without percent costs, off and on a grid."""

    def check(self, costs, moc, tick=None):
        cap = Capacity(None, impact=0.1)
        mc = np.array([0.0, 1.0, 0.0, 0.0]) if moc else None
        s, b, res = hand(FLAT, tick=tick, costs=costs, policy="reverse", size=units(100), capacity=cap,
                         volume=VOLUME, moc=mc)
        _, _, twin = hand(FLAT, tick=tick, costs=Costs(), policy="reverse", size=units(100),
                          capacity=Capacity(None, impact=0.0), volume=VOLUME, moc=mc)
        c = res.costs(exact=True)
        rounded = tick if tick and not (costs.slippage_pct or costs.half_spread_pct) else None
        imp = functools.partial(impact_money, tick=rounded)
        # the long: in at bar 1's open (W = bar 0's volume), out at bar 2's open, the reversal's first leg
        want_long = imp(100, 100.0, 0.1, 100, 250.0) + imp(100, 100.0, 0.1, 100, 250.0)
        # the short: in at bar 2's open after the long's 100 units (u = 200, the open reference 250), then out at
        # bar 2's close (u = 300, the bar's own 1000) or at bar 3's open (u = 100, bar 2's 1000)
        out_short = imp(100, 100.0, 0.1, 300, 1_000.0) if moc else imp(100, 100.0, 0.1, 100, 1_000.0)
        want_short = imp(100, 100.0, 0.1, 200, 250.0) + out_short
        self.assertAlmostEqual(float(c["impact"].iloc[0]), want_long, delta=1e-9)
        if moc:
            self.assertAlmostEqual(float(c["impact"].iloc[1]), want_short, delta=1e-9)
        for k in range(len(c)):
            row = c.iloc[k]
            self.assertEqual(row["total"], sum(row[p] for p in ("commission", "slippage", "spread", "impact",
                                                                 "rounding")))
            if tick is None:
                self.assertLess(abs(float(row["rounding"])), 1e-9)
        # the twin pays nothing and fills the same units: each closed trade's P&L differs by its costs
        for k in range(len(res.trades)):
            self.assertAlmostEqual(float(twin.trades["pnl"].iloc[k] - res.trades["pnl"].iloc[k]),
                                   float(c["total"].iloc[k]), delta=1e-7)

    def test_a_reversal_at_the_open(self):
        for costs in (Costs(commission_pct=0.1), Costs(commission_pct=0.1, slippage=0.01, half_spread_pct=0.05)):
            with self.subTest(costs=costs):
                self.check(costs, moc=False)

    def test_a_reversal_then_a_market_on_close(self):
        for costs in (Costs(commission_pct=0.1), Costs(commission_pct=0.1, slippage=0.01, half_spread_pct=0.05)):
            with self.subTest(costs=costs):
                self.check(costs, moc=True)

    def test_on_a_tick_grid(self):
        self.check(Costs(slippage_ticks=1, half_spread=0.1, slippage_pct=0.01), moc=True, tick=0.25)

    def test_on_a_tick_grid_without_percents(self):
        self.check(Costs(slippage_ticks=1, commission_per_unit=0.01), moc=True, tick=0.25)

    def test_from_the_bars_alone(self):
        """res.costs() reads the bars (and, without percents under capacity, copies of the open and close made at
        the backtest): a live warmup gives the same table, and changing the caller's arrays afterwards changes
        nothing."""
        for costs in (Costs(slippage_pct=0.1, commission_pct=0.05), Costs(slippage=0.01, commission_pct=0.05)):
            sp = dict(draw(2), block="capacity")
            s = build(sp, costs=costs)
            df = single_data(sp)
            cols = {k: df[k].to_numpy().copy() for k in df.columns}
            res = quiet(s.backtest, **cols)
            want = res.costs(exact=True)
            for k in cols:
                cols[k] *= 2.0
            pd.testing.assert_frame_equal(res.costs(exact=True), want)
            pd.testing.assert_frame_equal(quiet(s.live(engine="python").warmup, df).costs(exact=True), want)

    def test_impact_of_capacity_without_percents(self):
        """On the corpus's capacity strategies with the percents taken out (single instruments): every fill's
        impact res.costs() finds is the Python broker's own, bit for bit, fill by fill, in the same order."""
        checked, fills = 0, 0
        for sp, _, df, _ in single_corpus():
            if sp["block"] != "capacity":
                continue
            charged, found = broker_and_costs_impacts(without_percents(sp), df)
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(found, charged)
            checked, fills = checked + 1, fills + len(charged)
        self.assertGreater(checked, 5)
        self.assertGreater(fills, 500)

    def test_impact_with_margin_and_liquidations(self):
        """Capacity and margin without percents: liquidations (after an entry on the same bar, after a partial
        rest), placed by rebuilding the level from the bar's earlier fills, fill by fill the broker's own."""
        liquidations = 0
        for seed in range(900, 930):
            sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.29)
            df = single_data(sp)
            charged, found = broker_and_costs_impacts(without_percents(sp), df)
            with self.subTest(seed=seed):
                self.assertEqual(found, charged)
            res = quiet(without_percents(sp).backtest, df, engine="python")
            liquidations += int((res.bars["exit_reason"] == engine_py.LIQUIDATION).sum())
        self.assertGreater(liquidations, 20)

    def test_impact_with_a_margin_series(self):
        """A maintenance margin series that changes bar by bar (NaN and out-of-range values among it), given as an
        input or as an expression of one, on and off a grid, with entries and liquidations on the same bar: every
        liquidation level rebuilt at the rates the broker read, every fill's impact the Python broker's own, bit
        for bit, and the same from the Rust engine's bars. A constant ``maintenance_margin=`` too."""
        same, grids = 0, set()
        series = (0.29, 0.02, 0.1, math.nan, 0.5)
        for seed in range(900, 940):
            for mexpr in (False, True):
                sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                          mseries=series, mexpr=mexpr)
                df = single_data(sp)
                s = without_percents(sp)
                charged, found = broker_and_costs_impacts(s, df)
                with self.subTest(seed=seed, mexpr=mexpr):
                    self.assertEqual(found, charged)
                    want = quiet(s.backtest, df, engine="python").costs(exact=True)
                    pd.testing.assert_frame_equal(quiet(s.backtest, df, engine="rust").costs(exact=True), want)
                    if mexpr and seed < 905:  # a live warmup keeps them too
                        pd.testing.assert_frame_equal(quiet(s.live(engine="python").warmup, df).costs(exact=True),
                                                      want)
                b = quiet(s.backtest, df, engine="python").bars
                k = int(((b["exit_reason"] == engine_py.LIQUIDATION) & b["entry_price"].notna()).sum())
                same += k
                if k:
                    grids.add(sp["tick"])
        self.assertGreater(same, 100)
        self.assertTrue({1.0, 0.25, None} <= grids)
        for seed in range(900, 920):  # a constant given to Orders
            sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02, mconst=0.29)
            charged, found = broker_and_costs_impacts(without_percents(sp), single_data(sp))
            with self.subTest(constant=seed):
                self.assertEqual(found, charged)

    def test_a_margin_series_on_panels(self):
        """A panel with a maintenance margin series: each instrument's liquidations at the rates its own broker
        read, the impacts the Python broker's own, from both engines and a live panel's warmup."""
        same = 0
        for seed in range(700, 712):
            for mexpr in (False, True):
                sp0 = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                           mseries=(0.29, 0.02, 0.1, math.nan), mexpr=mexpr)
                df = panel_data(sp0)
                n = df.index.get_level_values(1).nunique()
                sp = dict(sp0, sleeves=n, capital=10_000.0 * n)
                s = without_percents(sp)
                charged, found = broker_and_costs_impacts(s, df)
                with self.subTest(seed=seed, mexpr=mexpr):
                    self.assertEqual(sorted(found), sorted(charged))
                    want = quiet(s.backtest, df, engine="python").costs(exact=True)
                    pd.testing.assert_frame_equal(quiet(s.backtest, df, engine="rust").costs(exact=True), want)
                    if seed < 703:  # a live panel's warmup (no delisting at its last rows): its own bars' impact
                        live = s.live(universe=sorted(set(df.index.get_level_values(1))), engine="python")
                        res = quiet(live.warmup, df)
                        got = float(sum(res.costs(exact=True)["impact"]))
                        self.assertAlmostEqual(got, float(np.nansum(res.bars["impact"])), delta=1e-9 * max(1.0, got))
                b = quiet(s.backtest, df, engine="python").bars
                same += int(((b["exit_reason"] == engine_py.LIQUIDATION) & b["entry_price"].notna()).sum())
        self.assertGreater(same, 10)

    def test_a_wrong_impact_is_refused(self):
        """A reconstruction whose impact is off (the broker's rule changed after the backtest) raises rather than
        giving any fill the rest of its bar, with constant rates and under a margin series alike: off a grid by
        1e-7 of each fill's impact; on a grid, where impact is charged in whole ticks, by half of it."""
        from weir import orders
        impact = engine_py.Broker._impact
        series = dict(block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                      mseries=(0.29, 0.02, math.nan))
        for seed, extra, by in ((11, dict(block="capacity"), 1e-7), (909, series, 1e-7),
                                (3, dict(block="capacity"), 0.5), (901, series, 0.5)):
            sp = dict(draw(seed), **extra)
            self.assertEqual(sp["tick"] is None, by < 0.1)
            s = without_percents(sp)
            res = quiet(s.backtest, single_data(sp), engine="python")
            self.assertGreater(float(np.nansum(res.bars["impact"])), 0.0)

            def off(self, *a, by=by):
                return impact(self, *a) * (1.0 + by)

            with mock.patch.object(engine_py.Broker, "_impact", off), self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "bug in Weir"):
                    res.costs()

    def test_continued_warmups(self):
        """Live warmups that continue each other (two, three, and one after load_state), with capacity, constant
        margin and a margin series, on both engines: each starts from the live state it continues (the carried
        position, its levels, the open reference and the margin rates), so res.costs() rebuilds every fill
        exactly, a carried position's exits included, and each trade entered within a warmup has the costs a
        backtest of the whole history gives it."""
        kinds = {"capacity": dict(block="capacity"),
                 "margin": dict(block="both", size="percent", stop=None, pct=320, maintenance=0.1),
                 "series": dict(block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                                mseries=(0.29, 0.02, 0.1, math.nan))}
        compared, carried = 0, 0
        for seed in range(1, 13):
            for kind, extra in kinds.items():
                sp = dict(draw(seed), **extra)
                df = single_data(sp)
                s = without_percents(sp)
                full = quiet(s.backtest, df, engine="python").costs(exact=True)
                for engine in ENGINES:
                    for cuts in ((150,), (100, 200), ("state", 150)):
                        live = s.live(engine=engine)
                        bounds = [c for c in cuts if c != "state"]
                        edges = [0, *bounds, len(df)]
                        for k, (a, b) in enumerate(zip(edges, edges[1:])):
                            if cuts[0] == "state" and k == 1:
                                live = weir.load_state(s, live.state_bytes(), engine=engine)
                            res = quiet(live.warmup, df.iloc[a:b])
                            with self.subTest(seed=seed, kind=kind, engine=engine, cuts=cuts, part=k):
                                got = res.costs(exact=True)
                                carried += int(k > 0 and res.bars["position"].iat[0] != 0.0)
                                for _, row in got.iterrows():
                                    if row["open"] and b < len(df):
                                        continue  # still open at this warmup's end: its later fills come later
                                    want = full[full["entry_bar"] == row["entry_bar"] + a].iloc[0]
                                    for p in COST_PARTS + ("total",):
                                        self.assertEqual(row[p], want[p], p)
                                    compared += 1
        self.assertGreater(compared, 500)
        self.assertGreater(carried, 20)

    def test_continued_panel_warmups(self):
        """A live panel's warmups that continue each other, and one after load_state, with capacity, constant
        margin and a margin series: every trade entered and closed within a warmup has the costs of a live panel
        fed the whole history at once."""
        compared = 0
        for seed in range(700, 706):
            for extra in (dict(block="capacity"),
                          dict(block="both", size="percent", stop=None, pct=320, maintenance=0.1),
                          dict(block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                               mseries=(0.29, 0.02, 0.1, math.nan))):
                sp0 = dict(draw(seed), **extra)
                df = panel_data(sp0)
                names = sorted(set(df.index.get_level_values(1)))
                s = without_percents(dict(sp0, sleeves=len(names), capital=10_000.0 * len(names)))
                whole = quiet(s.live(universe=names, engine="python").warmup, df)
                times = df.index.get_level_values(0)
                cut = times.unique()[len(times.unique()) // 2]
                for engine in ENGINES:
                    for restart in (False, True):
                        live = s.live(universe=names, engine=engine)
                        parts = [quiet(live.warmup, df[times < cut])]
                        if restart:
                            live = weir.load_state(s, live.state_bytes(), universe=names, instruments=live.instruments,
                                                   t=cut - pd.Timedelta("1h"), engine=engine)
                        parts.append(quiet(live.warmup, df[times >= cut]))
                        for res in parts:
                            c = res.costs(exact=True)
                            for _, row in c[~c["open"]].iterrows():
                                mine, ref = res[row["instrument"]].bars.index, whole[row["instrument"]].bars.index
                                w = whole[row["instrument"]].costs(exact=True)
                                want = w[ref[w["entry_bar"]] == mine[row["entry_bar"]]]
                                with self.subTest(seed=seed, block=sp0["block"], engine=engine, restart=restart):
                                    self.assertEqual(len(want), 1)
                                    for p in COST_PARTS + ("total",):
                                        self.assertEqual(row[p], want[p].iloc[0], p)
                                compared += 1
        self.assertGreater(compared, 100)

    def test_a_margin_series_with_memory_on_a_continued_warmup(self):
        """A margin series computed with an operator with memory (a lag, an ema, a rolling window), on warmups
        that continue each other or follow load_state, single and panel, on both engines: the args are replayed
        from the live state, so every trade entered within a warmup has a backtest's costs (a live panel fed the
        whole history's, for a panel)."""
        compared, replayed = 0, 0
        from weir import orders
        replay = orders._Seed.replay

        def counted(self, feed):
            nonlocal replayed
            replayed += 1
            return replay(self, feed)
        with mock.patch.object(orders._Seed, "replay", counted):
            for mexpr in ("lag", "ema", "window"):
                for seed in range(900, 912):
                    sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                              mseries=(0.29, 0.02, 0.1, math.nan), mexpr=mexpr)
                    df = single_data(sp)
                    s = without_percents(sp)
                    full = quiet(s.backtest, df, engine="python").costs(exact=True)
                    for engine in ENGINES:
                        for restart in (False, True):
                            live = s.live(engine=engine)
                            quiet(live.warmup, df.iloc[:150])
                            if restart:
                                live = weir.load_state(s, live.state_bytes(), engine=engine)
                            got = quiet(live.warmup, df.iloc[150:]).costs(exact=True)
                            for _, row in got.iterrows():
                                want = full[full["entry_bar"] == row["entry_bar"] + 150].iloc[0]
                                with self.subTest(mexpr=mexpr, seed=seed, engine=engine, restart=restart):
                                    for p in COST_PARTS + ("total",):
                                        self.assertEqual(row[p], want[p], p)
                                compared += 1
                for seed in range(700, 704):
                    sp0 = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                               mseries=(0.29, 0.02, 0.1, math.nan), mexpr=mexpr)
                    df = panel_data(sp0)
                    names = sorted(set(df.index.get_level_values(1)))
                    s = without_percents(dict(sp0, sleeves=len(names), capital=10_000.0 * len(names)))
                    whole = quiet(s.live(universe=names, engine="python").warmup, df)
                    times = df.index.get_level_values(0)
                    cut = times.unique()[len(times.unique()) // 2]
                    for engine in ENGINES:
                        for restart in (False, True):
                            live = s.live(universe=names, engine=engine)
                            quiet(live.warmup, df[times < cut])
                            if restart:
                                live = weir.load_state(s, live.state_bytes(), universe=names,
                                                       instruments=live.instruments, engine=engine)
                            res = quiet(live.warmup, df[times >= cut])
                            c = res.costs(exact=True)
                            for _, row in c[~c["open"]].iterrows():
                                mine, ref = res[row["instrument"]].bars.index, whole[row["instrument"]].bars.index
                                w = whole[row["instrument"]].costs(exact=True)
                                want = w[ref[w["entry_bar"]] == mine[row["entry_bar"]]]
                                with self.subTest(mexpr=mexpr, panel=seed, engine=engine, restart=restart):
                                    for p in COST_PARTS + ("total",):
                                        self.assertEqual(row[p], want[p].iloc[0], p)
                                compared += 1
        self.assertGreater(compared, 300)
        self.assertGreater(replayed, 20)

    def test_a_warmup_keeps_none_of_the_callers_data(self):
        """A continued warmup whose margin series has memory, single and panel: changing the frame given to
        warmup() afterwards (the series and the prices) changes nothing in res.costs(), which replays copies, and
        the frame itself is freed once the caller drops it."""
        import gc
        import weakref
        checked = 0
        for seed in (908, 923, 938, 901):
            sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                      mseries=(0.29, 0.02, 0.1, math.nan), mexpr="ema")
            df = single_data(sp)
            s = without_percents(sp)
            want = quiet(s.backtest, df, engine="python").costs(exact=True)
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:150])
                part = df.iloc[150:].copy()
                res = quiet(live.warmup, part)
                gone = weakref.ref(part)
                part["mm"] = 0.5
                part[["open", "high", "low", "close"]] *= 1.37
                del part
                gc.collect()
                with self.subTest(seed=seed, engine=engine):
                    self.assertIsNone(gone())
                    got = res.costs(exact=True)
                    for _, row in got.iterrows():
                        ref = want[want["entry_bar"] == row["entry_bar"] + 150].iloc[0]
                        for p in COST_PARTS + ("total",):
                            self.assertEqual(row[p], ref[p], p)
                checked += 1
        for seed in (700, 701):
            sp0 = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                       mseries=(0.29, 0.02, 0.1, math.nan), mexpr="ema")
            df = panel_data(sp0)
            names = sorted(set(df.index.get_level_values(1)))
            s = without_percents(dict(sp0, sleeves=len(names), capital=10_000.0 * len(names)))
            times = df.index.get_level_values(0)
            cut = times.unique()[len(times.unique()) // 2]
            for engine in ENGINES:
                runs = []
                for change in (False, True):
                    live = s.live(universe=names, engine=engine)
                    quiet(live.warmup, df[times < cut].copy())
                    part = df[times >= cut].copy()
                    res = quiet(live.warmup, part)
                    gone = weakref.ref(part)
                    if change:
                        part["mm"] = 0.5
                        part[["open", "high", "low", "close"]] *= 1.37
                    del part
                    gc.collect()
                    with self.subTest(panel=seed, engine=engine, change=change):
                        self.assertIsNone(gone())
                    runs.append(res.costs(exact=True))
                pd.testing.assert_frame_equal(runs[1], runs[0])
                checked += 1
        self.assertGreater(checked, 5)

    def test_exp_and_log_in_a_continued_rust_warmup(self):
        """A margin series with memory through exp and log, on a Rust warmup that continues another: the Python
        engine's replay can't be guaranteed to match Rust's libm, so a liquidation after an earlier fill on its bar
        is refused, by name; on the Python engine it is rebuilt."""
        if len(ENGINES) < 2:
            self.skipTest("the Rust engine isn't built")
        refused = 0
        for seed in range(900, 930):
            sp = dict(draw(seed), block="both", size="percent", stop=None, pct=320, maintenance=0.02,
                      mseries=(0.29, 0.02, 0.1), mexpr="exp")
            df = single_data(sp)
            s = without_percents(sp)
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:150])
                res = quiet(live.warmup, df.iloc[150:])
                try:
                    res.costs()
                except ValueError as e:
                    self.assertEqual(engine, "rust")
                    self.assertIn("an operator with memory and exp, log or pow", str(e))
                    self.assertIn("a liquidation after an earlier fill on its bar", str(e))
                    refused += 1
        self.assertGreater(refused, 0)

    def test_impact_totals_on_panels(self):
        """Panels: each instrument's impact in res.costs() sums to its bars' impact."""
        checked = 0
        for sp, _, df, _ in panel_corpus():
            if sp["block"] != "capacity":
                continue
            s = without_percents(sp)
            res = quiet(s.backtest, df, engine="python")
            c = res.costs(exact=True)
            for name in getattr(res, "instruments", [None]):
                part = c if name is None else c[c["instrument"] == name]
                bars = res.bars if name is None else res[name].bars
                got = float(sum(part["impact"]))
                self.assertAlmostEqual(got, float(np.nansum(bars["impact"])), delta=1e-9 * max(1.0, abs(got)))
            checked += 1
        self.assertGreater(checked, 0)

    def test_a_market_on_close_on_a_doji(self):
        """A market-on-close reads the bar's own volume, even on a bar that closes at its open (o = c = 104, a
        volume of 50 against an open reference of 400): its impact is the broker's, with nothing left over."""
        rows = [[100, 101, 99, 100, 1], [100, 101, 99, 100, 0], [104, 105, 103, 104, 0], [104, 104, 104, 104, 0]]
        cap = Capacity(None, impact=0.1)
        for tick in (None, 0.25):
            mc = np.array([0.0, 1.0, 0.0, 0.0])
            s, b, res = hand(rows, tick=tick, costs=Costs(commission_pct=0.1), size=units(10), capacity=cap,
                             volume=np.array([400.0, 400.0, 50.0, 50.0]), moc=mc)
            self.assertEqual(b["exit_reason"].iat[2], engine_py.CLOSE)
            want = impact_money(10, 104.0, 0.1, 10, 50.0, tick)  # the bar's own volume, not the open reference
            self.assertAlmostEqual(float(res.costs()["impact"].iloc[0]) - impact_money(10, 100.0, 0.1, 10, 400.0, tick),
                                   want, delta=1e-9)

    def test_drift_is_refused(self):
        """A bar whose fills' impacts don't sum to the broker's, or a result without the kept prices, raises."""
        from weir.orders import Result
        sp = dict(draw(2), block="capacity")
        s = without_percents(sp)
        res = quiet(s.backtest, single_data(sp), engine="python")
        bars = res.bars.copy()
        t = int(np.flatnonzero(bars["impact"].to_numpy() > 0.0)[0])
        bars.iloc[t, bars.columns.get_loc("impact")] *= 1.5
        with self.assertRaisesRegex(ValueError, "bug in Weir"):
            Result(bars, s, prices=res._prices).costs()
        with self.assertRaisesRegex(ValueError, "open and close"):
            Result(res.bars, s).costs()

    def test_panels_from_their_rows(self):
        """A panel keeps copies of its open and close: changing the frame afterwards changes nothing, and a live
        panel's warmup gives the same table."""
        for sp, _, df, _ in panel_corpus():
            if sp["block"] != "capacity":
                continue
            s = without_percents(sp)
            data = df.copy()
            res = quiet(s.backtest, data, engine="python")
            want = res.costs(exact=True)
            data[["open", "high", "low", "close"]] *= 2.0
            pd.testing.assert_frame_equal(res.costs(exact=True), want)
            live = s.live(universe=list(res.instruments), engine="python")
            pd.testing.assert_frame_equal(quiet(live.warmup, df).costs(exact=True), want)
            return
        self.fail("no capacity panel in the corpus")


def without_percents(sp):
    """``sp``'s strategy with its percents (and an off-grid half spread on a grid) taken out."""
    return build(sp, costs=Costs(**{**costs_of(sp)._values(), "slippage_pct": 0.0, "half_spread_pct": 0.0,
                                    "half_spread": 0.0 if sp["tick"] else sp["half_spread"]}))


def broker_and_costs_impacts(s, df):
    """(the Python broker's own impact money of each fill, in time order; the same as ``res.costs()`` finds it,
    in its fills' order)."""
    from weir import orders
    charged, found = [], []
    money, bar = engine_py.Broker._impact_money, orders._Impacts.bar

    def record(self, q, imp):
        m = money(self, q, imp)
        charged.append(m)
        return m

    def watch(self, t, fills):
        out = bar(self, t, fills)
        found.extend(out)
        return out

    with mock.patch.object(engine_py.Broker, "_impact_money", record):
        res = quiet(s.backtest, df, engine="python")
    with mock.patch.object(orders._Impacts, "bar", watch):
        res.costs()
    return charged, found


class NegativePrices(unittest.TestCase):
    def test_impact_is_a_cost_under_the_bit(self):
        """At a negative price, impact under the percent bit is of |price(raw)|, so a fill never moves in the
        trader's favour (§3.7); without the bit too, since LUC-175 (0021 took the signed price)."""
        rows = [[-14, -13.5, -14.5, -14, -1], [-14, -13.5, -14.5, -14, 0], [-14, -13.5, -14.5, -14, 0]]
        cap = Capacity(None, impact=0.1)
        for tick in (None, 0.01):
            _, b, _ = hand(rows, tick=tick, costs=Costs(slippage_pct=0.01), size=units(10), capacity=cap,
                           volume=np.full(3, 100.0))
            px, a = b["entry_price"].iat[1], b["entry_adverse"].iat[1]
            self.assertGreater(a, 0.0)
            self.assertLess(px, -14.0)  # a short fills below its raw price
            self.assertGreater(b["impact"].iat[1], 0.0)
        _, b, _ = hand(rows, costs=Costs(slippage=0.01), size=units(10), capacity=cap, volume=np.full(3, 100.0))
        self.assertGreater(b["impact"].iat[1], 0.0)
        self.assertLess(b["entry_price"].iat[1], -14.01)


class CostsValue(unittest.TestCase):
    def test_copies_carry_the_percents(self):
        import copy
        import dataclasses
        import pickle
        c = Costs(slippage=0.01, slippage_pct=0.1, half_spread_pct=0.2)
        for d in (dataclasses.replace(c), copy.copy(c), copy.deepcopy(c), pickle.loads(pickle.dumps(c)),
                  Costs(**c._values())):
            self.assertEqual(d, c)
            self.assertEqual((d.slippage_pct, d.half_spread_pct), (0.1, 0.2))
        self.assertEqual(dataclasses.replace(c, slippage=0.02).slippage_pct, 0.1)
        # what asdict sees is today's seven fields (the bull-flag shadow run hashes it, §7)
        self.assertNotIn("slippage_pct", dataclasses.asdict(c))
        self.assertEqual(set(c._values()) - set(dataclasses.asdict(c)), {"slippage_pct", "half_spread_pct", "max_age"})


# --- walk-forward (D11) -------------------------------------------------------------------------
def pct_hold(side=1.0, n=1.0, pv=1.0, ticked=False, capital=10_000.0, pct=0.2):
    """``sweep_factories.hold_factory`` with ``slippage_pct=pct`` on top of its costs."""
    s = SF.hold_factory(side=side, n=n, pv=pv, ticked=ticked, capital=capital)
    c = s.costs
    costs = Costs(**{**c._values(), "slippage_pct": pct})
    return Strategy(s.fn, s.name, size=s.size, costs=costs, capital=s.capital)


class _Picks:
    def __init__(self, plan, train, test):
        self.plan, self.train, self.test = plan, train, test

    def __call__(self, frame):
        return self.plan[min((len(frame) - self.train) // self.test, len(self.plan) - 1)]


def walk(make, settings, plan, engine=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        sw = weir.sweep(make, SF.hand_data(), settings=settings, workers=1, periods=365, freq="D", engine=engine)
        return sw, sw.walk_forward(train=5, test=5, select=_Picks(plan, 5, 5))


def hand_switch(s, old, new, px, acct, tick=None):
    """§4.5's cost of switching from ``old`` units to ``new`` at the boundary close ``px``, with design 0039's
    percent of that close (D11), from the strategy's ``Costs`` alone, exact."""
    c = s.costs
    d = new - old
    if d == 0:
        return Fraction(0)
    q, sgn = abs(Fraction(d)), (1 if d > 0 else -1)
    fsum = Fraction(c.slippage_pct / 100.0 + c.half_spread_pct / 100.0)
    if tick is None:
        a = Fraction(c.slippage + c.half_spread) + abs(Fraction(px)) * fsum
    else:
        tk = Fraction(tick)
        whole = c.slippage_ticks + c.half_spread_ticks
        a = (whole + cost_ticks(Fraction(abs(px) * float(fsum)), tk)) * tk
    orders = 2 if old and new and (old > 0) != (new > 0) else 1
    fill = Fraction(px) + sgn * a
    comm = q * fill * Fraction(c.commission_pct / 100.0) + q * Fraction(c.commission_per_unit) \
        + orders * Fraction(c.commission_per_order)
    return (comm + q * a) / Fraction(acct)


class WalkForward(unittest.TestCase):
    SETTINGS = [{"side": 1.0, "n": 2.0}, {"side": -1.0, "n": 1.0}, {"side": 1.0, "n": 3.0}, {"side": 0.0, "n": 1.0}]
    PLAN = [0, 1, 1, None, 0, 2, 3, 0, 1]

    def check(self, ticked):
        settings = [{**s, "ticked": ticked} for s in self.SETTINGS]
        for engine in ENGINES:
            sw, wf = walk(pct_hold, settings, self.PLAN, engine)
            data = SF.hand_data()
            close = data["close"].to_numpy()
            w = wf["windows"]
            prev, charged = None, 0
            for k, row in w.iterrows():
                pick = None if pd.isna(row["pick"]) else int(row["pick"])
                if k and pick != prev:
                    b = data.index.get_loc(row["test_start"]) - 1
                    units_of = lambda i: 0.0 if i is None else settings[i]["side"] * settings[i]["n"]  # noqa: E731
                    acct_row = prev if prev is not None else pick
                    acct = sw.result(acct_row).equity.to_numpy()[b]
                    if prev is not None and pick is not None:
                        e_new = sw.result(pick).equity.to_numpy()[b]
                        new = units_of(pick) * acct / e_new
                    else:
                        new = units_of(pick)
                    s = pct_hold(**settings[pick if pick is not None else prev])
                    want = hand_switch(s, units_of(prev), new, close[b], acct, 0.25 if ticked else None)
                    self.assertAlmostEqual(row["switch_cost"], float(want), delta=1e-15 + 1e-12 * float(want),
                                           msg=f"{engine} window {k}")
                    charged += 1
                prev = pick
            self.assertGreater(charged, 4)

    def test_the_switch_charges_the_percent_of_the_boundary_close(self):
        self.check(False)

    def test_on_a_tick_grid(self):
        self.check(True)

    def test_a_zero_percent_is_todays_switch(self):
        _, a = walk(SF.hold_factory, self.SETTINGS, self.PLAN)
        _, b = walk(functools.partial(pct_hold, pct=0.0), self.SETTINGS, self.PLAN)
        pd.testing.assert_series_equal(a["returns"], b["returns"], check_exact=True)
        _, c = walk(pct_hold, self.SETTINGS, self.PLAN)
        self.assertGreater(float(c["windows"]["switch_cost"].sum()), float(a["windows"]["switch_cost"].sum()))


# --- checks --------------------------------------------------------------------------------------
def compile_error(costs, tick=None, decorator="strategy"):
    P = Price if tick is None else Price(tick=tick)
    try:
        if decorator == "portfolio":
            @portfolio(costs=costs)
            def pf(open: P, close: P) -> Weights:
                return Weights(where(close > 0.0, 0.5, 0.0))
        else:
            def rules(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(close > 0.0, 1.0, 0.0))
            Strategy(rules, "c", costs=costs)
    except WeirError as e:
        return str(e)
    return None


class Checks(unittest.TestCase):
    def test_w0245(self):
        for v in (-0.1, 100.0, 150.0, math.nan, math.inf, "0.1", True, None):
            with self.subTest(v=v):
                self.assertIn("W0245", compile_error(Costs(slippage_pct=v)) or "")
                self.assertIn("W0245", compile_error(Costs(half_spread_pct=v)) or "")
        self.assertIsNone(compile_error(Costs(slippage_pct=99.9)))
        self.assertIsNone(compile_error(Costs(slippage=-0.01)))  # today's fields aren't judged by it (D12)

    def test_w0247_a_portfolio(self):
        self.assertIn("W0247", compile_error(Costs(slippage_pct=0.1), decorator="portfolio") or "")
        self.assertIsNone(compile_error(Costs(slippage=0.01), decorator="portfolio"))

    def test_w0248(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.assertIsNone(compile_error(Costs(slippage_pct=0.0005)))
        self.assertTrue(any("W0248" in str(x.message) for x in w))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            compile_error(Costs(slippage_pct=0.001))
        self.assertFalse(any("W0248" in str(x.message) for x in w))

    def test_w0405_relaxed_under_the_bit(self):
        """An off-grid half spread on a grid: refused alone (today), accepted with a percent (D9); a negative
        or a count-plus-amount one is still refused."""
        self.assertIn("W0405", compile_error(Costs(half_spread=0.1), tick=0.25) or "")
        self.assertIsNone(compile_error(Costs(half_spread=0.1, slippage_pct=0.1), tick=0.25))
        self.assertIn("W0405", compile_error(Costs(half_spread=-0.1, slippage_pct=0.1), tick=0.25) or "")
        self.assertIn("W0405", compile_error(Costs(slippage=0.1, slippage_ticks=1, slippage_pct=0.1), tick=0.25) or "")

    def test_ir_21(self):
        sp = draw(1)
        s = build(sp)
        text = s.saved_ir()
        self.assertTrue(text.startswith(f"weir-ir {PERCENT_COSTS_IR_VERSION}\n"))
        self.assertTrue(s.ir.to_text().startswith(f"weir-ir {PERCENT_COSTS_IR_VERSION}\n"))
        node = next(n for n in s.ir.nodes if n.op == "broker")
        self.assertTrue(engine_py.broker_flags(node.params) & engine_py.FLAG_PERCENT_COSTS)
        at = engine_py.broker_blocks(node.params)[engine_py.FLAG_PERCENT_COSTS][0]
        self.assertEqual(node.params[at:at + 2], (sp["fs"] / 100.0, sp["fh"] / 100.0))
        plain = build(sp, costs=Costs())
        self.assertFalse(plain.saved_ir().startswith(f"weir-ir {PERCENT_COSTS_IR_VERSION}\n"))

    def test_with_design_0040s_operators(self):
        """A strategy with an operator of design 0040 (IR 20) and percent costs is IR 21, saved and as text; Rust
        loads the saved file and runs it as Python does. Operators alone stay IR 20; the version order is percent
        costs, then operators, then entry orders."""
        import tempfile
        from weir.compiler import OPERATORS_IR_VERSION

        def make(costs, entry_type=None):
            @weir.strategy(name="ops", size=units(10), costs=costs, capital=100_000.0)
            def ops(open: Price(tick=0.25), high: Price(tick=0.25), low: Price(tick=0.25),
                    close: Price(tick=0.25)) -> Orders:
                up = weir.valuewhen(close > open, close) > weir.rolling_mean(close, 5)
                kw = ({"when_in_position": "reverse"} if entry_type is None
                      else {"entry_type": entry_type(close), "expire": 3})
                return Orders(entry=where(up & (weir.floor(close) % 2.0 == 0.0), 1.0, -1.0), **kw)
            return ops

        both = make(Costs(slippage_pct=0.05, half_spread_ticks=1))
        self.assertTrue(both.ir.operators_0040 and both.ir.percent_costs)
        self.assertTrue(both.saved_ir().startswith(f"weir-ir {PERCENT_COSTS_IR_VERSION}\n"))
        self.assertTrue(both.ir.to_text().startswith(f"weir-ir {PERCENT_COSTS_IR_VERSION}\n"))
        self.assertTrue(make(Costs(slippage_pct=0.05), stop).saved_ir().startswith("weir-ir 21\n"))
        ops = make(Costs(half_spread_ticks=1))
        self.assertEqual(OPERATORS_IR_VERSION, 20)
        self.assertTrue(ops.saved_ir().startswith("weir-ir 20\n"))
        self.assertTrue(make(Costs(half_spread_ticks=1), stop).saved_ir().startswith("weir-ir 20\n"))

        @weir.signal
        def only(x: Price):
            return round(x % 3.0)
        self.assertTrue(only.saved_ir().startswith("weir-ir 20\n"))
        sp = dict(draw(4), tick=0.25)
        df = single_data(sp)[["open", "high", "low", "close"]]
        res = quiet(both.backtest, df, engine="python")
        self.assertGreater(int(res.bars["entry_price"].notna().sum()), 10)
        if len(ENGINES) < 2:
            return
        from weir import engine_rust
        self.assertTrue(same(matrix(quiet(both.backtest, df, engine="rust")), matrix(res)))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "both.weir-ir")
            both.save(path)
            with open(path, encoding="utf-8") as f:
                prog = engine_rust.RustProgram(both.ir, f.read())
        layout = both._prepare_single(df, {})
        self.assertTrue(same(prog.batch(layout.arrays), both._run(layout, None)))  # None: the Python engine

    def test_only_percent_strategies_have_their_columns(self):
        """A strategy without percents has the columns it had before design 0039; one with them gains the adverse
        columns (two or three) and, with capacity, the impact columns."""
        sp = dict(draw(1), block=None, policy="ignore", entry="market")
        plain = build(sp, costs=Costs())
        self.assertEqual(plain.bar_columns[:len(engine_py.BROKER_OUTPUTS)], list(engine_py.BROKER_OUTPUTS))
        self.assertFalse(set(plain.bar_columns) & set(engine_py.ADVERSE_OUTPUT_NAMES + engine_py.IMPACT_OUTPUT_NAMES))
        one = build(sp)
        self.assertEqual(one.bar_columns[34:36], ["entry_adverse", "exit_adverse"])
        two = build(dict(sp, block="capacity"))
        self.assertEqual(two.bar_columns[34:40], list(engine_py.ADVERSE_OUTPUT_NAMES + engine_py.IMPACT_OUTPUT_NAMES))


class Compatibility(unittest.TestCase):
    def test_programs_without_percent_costs_are_unchanged(self):
        """Every digest recorded on main before LUC-133 (``percent_costs_compat.py``): IR versions, texts,
        fingerprints, outputs, trades, snapshots and walk-forward switch costs."""
        import calendar_fields_compat
        import percent_costs_compat
        with open(os.path.join(HERE, "fixtures", "percent_costs_compat.json")) as f:
            fixture = json.load(f)
        now = percent_costs_compat.digests()
        self.assertEqual(sorted(set(fixture) - set(now)), [])
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    if calendar_fields_compat.newly_saved(self, name, key, value, now[name]):
                        continue  # LUC-119: a strategy with calendar fields saves as IR 24
                    self.assertEqual(now[name].get(key), value)


# --- the corpus -----------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        """§8: each rule fires often."""
        _, ev = corpus_failures()
        for k, least in (("percent", 5000), ("gap", 3000), ("level", 800), ("close", 400), ("slot3", 40),
                         ("rounded", 1500), ("liquidation", 15), ("capacity", 1000)):
            with self.subTest(event=k):
                self.assertGreaterEqual(ev.get(k, 0), least, ev)

    def test_the_reference(self):
        self.assertEqual(corpus_failures()[0], [])

    def test_the_costs_add_up(self):
        for sp, s, df, res in single_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(costs_failures(sp, res), [])
        for sp, s, df, res in panel_corpus()[:4]:
            c = res.costs(exact=True)
            self.assertEqual(sorted(set(c["instrument"])), sorted(res.instruments))

    def test_rust_equals_python(self):
        if len(ENGINES) < 2:
            self.skipTest("the Rust engine isn't built")
        for sp, s, df, res in single_corpus() + panel_corpus():
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(matrix(quiet(s.backtest, df, engine="rust")), matrix(res)))


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, df, res in single_corpus()[:16]:
            for engine in ENGINES:
                _, live = quiet(live_bars, s, df, engine)
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(live, matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(sp["seed"], s, df) for sp, s, df, _ in panel_corpus()[:6]]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_the_row_schedule(self):
        checked = 0
        for sp, s, df, res in panel_corpus():
            if sp["tick"] is not None:  # the helper steps float prices only
                continue
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(res.bars[list(s.output_names)].to_numpy().T, quiet(row_schedule, s, df)))
            checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_snapshots_split_anywhere(self):
        rng = np.random.default_rng(3)
        for sp, s, df, res in single_corpus()[:16]:
            k = int(rng.integers(1, len(df)))
            for engine in ENGINES:
                live = s.live(engine=engine)
                quiet(live.warmup, df.iloc[:k])
                again = load_state(s, live.state_bytes(), engine=engine)
                with self.subTest(seed=sp["seed"], k=k, engine=engine):
                    self.assertTrue(same(matrix(quiet(again.warmup, df.iloc[k:])), matrix(res)[k:]))

    def test_causality(self):
        rng = np.random.default_rng(4)
        for sp, s, df, res in single_corpus()[:24]:
            cut = int(rng.integers(0, len(df)))
            noisy = perturb(df, np.arange(len(df)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))


class Goldens(unittest.TestCase):
    """``tests/golden/v21_percent_costs*`` (IR 21) were written once from ``percent_costs_golden_program`` by the
    Python engine: its programs and data still match them. (``cargo test`` checks that Rust reproduces them, split
    by snapshots too, and that Rust's planted bugs are caught by them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import percent_costs_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v21_percent_costs.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v21_percent_costs.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        b = quiet(s.backtest, g.frame(), engine="python").bars
        self.assertGreaterEqual(int(b["exit2_adverse"].notna().sum()), 5)
        self.assertGreaterEqual(int((b["entry_req"].abs() > b["entry_qty"].abs()).sum()), 10)  # capped, with impact

    def test_panel(self):
        import percent_costs_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v21_percent_costs_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v21_percent_costs_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            head, rest = line.split(":", 1)
            r, lane = (int(x) for x in head.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), cube[:, r, lane]), (r, lane))
        res = quiet(s.backtest, g.panel_frame(), engine="python")
        self.assertGreaterEqual(int((res.bars["exit_reason"] == engine_py.LIQUIDATION).sum()), 10)


# --- planted bugs ---------------------------------------------------------------------------
def all_failures(n_single=16) -> dict:
    out = {"reference": [], "hand": [], "walk": []}
    for seed in range(n_single):
        sp = draw(seed)
        s, df = build(sp), single_data(sp)
        try:
            res = quiet(s.backtest, df, engine="python")
            out["reference"] += reference_failures(sp, res.bars, {k: df[k].to_numpy() for k in df.columns})[0][:1]
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    for cls, key in ((Hand, "hand"), (WalkForward, "walk")):
        case = cls()
        case.failureException = AssertionError
        for name in [n for n in dir(cls) if n.startswith("test_")]:
            try:
                with mock.patch("test_percent_costs.ENGINES", ["python"]):
                    getattr(case, name)()
            except Exception as e:
                out[key].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker
_orig = {n: getattr(B, n) for n in ("_adverse", "_impact")}


class PlantedBugs(unittest.TestCase):
    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertTrue(set(by) & set(found), f"caught only by {sorted(found)}")

    def test_a_percent_of_the_price_after_costs(self):
        def adverse(self, raw, imp=0.0):
            return _orig["_adverse"](self, raw + self.adv, imp)
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand", "reference"})

    def test_a_percent_of_the_signed_price(self):
        def adverse(self, raw, imp=0.0):
            if not self.pct:
                return self.adv
            if not self.tick:
                return self.adv + raw * self.fsum
            return _orig["_adverse"](self, raw, imp)
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand"})

    def test_a_cost_rounded_down(self):
        def adverse(self, raw, imp=0.0):
            a = _orig["_adverse"](self, raw, imp)
            if self.pct and self.tick and a == a and a > self.adv:
                return a - 1.0
            return a
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand", "reference"})

    def test_the_snap_skipped(self):
        def adverse(self, raw, imp=0.0):
            if not (self.pct and self.tick):
                return _orig["_adverse"](self, raw, imp)
            x = (self.a_s + self.a_h) + abs(self._price(raw)) * self.fsum + imp
            n = math.ceil((x * self.tick[1]) / self.tick[0]) if x > 0.0 else 0
            return float(int(self.adv) + n)
        self.caught(mock.patch.object(B, "_adverse", adverse), {"hand"})

    def test_impact_rounded_apart(self):
        def impact(self, raw, W, u):  # the impact rounded up to whole ticks on its own, then again with the rest
            imp = _orig["_impact"](self, raw, W, u)
            if self.pct and self.tick and imp > 0.0:
                return engine_py.ticks_to_price(engine_py.level_to_ticks(imp, *self.tick, True), *self.tick)
            return imp
        self.caught(mock.patch.object(B, "_impact", impact), {"hand"})

    def test_the_switch_priced_with_todays_constant(self):
        with mock.patch("weir.sweep._switch_adverse", lambda spec, px: spec["adv"]):
            found = all_failures(n_single=0)
        self.assertIn("walk", found)


if __name__ == "__main__":
    unittest.main()
