"""Design 0036, phase 4: a strategy's rules read their own trade (``Trade``, D9 to D12; the trade-state bit, IR 31).

- Compatibility: strategies without a ``Trade`` keep their IR version, text,
  fingerprint, outputs, trades and snapshots (``trade_state_compat.py``, a
  fixture written on phase 3's commit).
- The split is invisible: every random strategy with a ``Trade`` read by a
  rule that changes nothing equals the same strategy without one, bit for
  bit, with every other block of the broker.
- An independent reference of the trade's 17 fields (``reference``), written
  from §3.5, §3.9 and §4.3 on the backtest's own fills, equity and orders:
  none of the broker's code.
- Rust == Python and batch == live on random strategies whose rules read the
  trade everywhere they may (entries, exits, levels, sizes, cancels, trails,
  windows, scans and timeframes over it), on one instrument and on panels;
  causality; snapshots split inside trades, across the two engines; a futures
  chain.
- Hand cases, the compile-time checks (W0230, W0231), IR 31, the goldens, and
  §8's planted bugs that phase 4 can hold, each caught, then reverted (Rust's
  are in ``engine/src/panel_tests.rs``).
"""

import dataclasses
import functools
import json
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import _inputs  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_live_panel import check_live  # noqa: E402
from test_margin import matrix, quiet  # noqa: E402
from test_sizing import live_bars, perturb  # noqa: E402
import weir  # noqa: E402
from weir import (Breakeven, Capacity, Costs, Margin, Orders, Price, Ratio, Time, Trade, Volume,  # noqa: E402
                  WeirError, adjusted, as_float, by_time, cs_rank, engine_py, from_entry, lag, limit, load_state,
                  notional, risk, rolling_mean, scan, signal, stop, stop_limit, timeframe, trail,
                  units, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.orders import Strategy  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_TRADE_SINGLE", "88"))
N_PANEL = int(os.environ.get("WEIR_TRADE_PANEL", "14"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
BLOCKS = ("plain", "management", "trail", "margin", "capacity", "percent", "series", "account", "split", "financing",
          "timetable")
FIELDS = engine_py.TRADE_FIELDS
PRICES = ("entry_price", "best", "worst", "stop", "target")
nan, inf = math.nan, math.inf


# --- random strategies --------------------------------------------------------------------------
def draw(seed, sleeves=None):
    """A random strategy's settings, as plain data (the reference reads these, never the Strategy)."""
    rng = np.random.default_rng(seed)
    sp = {"seed": seed, "block": BLOCKS[seed % len(BLOCKS)], "sleeves": sleeves}
    if sleeves and sp["block"] == "account":
        sp["block"] = "margin"
    sp["tick"] = [None, 0.25, 0.01][int(rng.integers(3))]
    sp["policy"] = ["ignore", "reverse"][int(rng.integers(2))]
    sp["entry"] = ("market" if sp["policy"] == "reverse"
                   else ["market", "stop", "stop_limit", "limit"][int(rng.integers(4))])
    sp["stop"] = "trail" if sp["block"] == "trail" else ["rel", "rel", "abs", None][int(rng.integers(4))]
    sp["size"] = ["units", "notional", "risk" if sp["stop"] in ("rel", "abs") else "units"][int(rng.integers(3))]
    sp["frozen"], sp["moc"] = bool(rng.integers(2)), rng.random() < 0.3
    sp["decision"] = rng.random() < 0.3
    sp["fill_bar"] = sp["block"] == "management" or (sp["block"] == "trail" and rng.random() < 0.5)
    sp["reads"] = sorted(rng.choice(len(READS), int(rng.integers(1, 4)), replace=False).tolist())
    return sp


READS = ("exit", "entry", "levels", "size", "cancel", "window", "scan", "breakeven", "r", "timeframe")


def build(sp, mode):
    """The strategy of ``sp``: ``mode`` "none" (no ``Trade``), "no-op" (one read by an exit rule that is never true) or
    "read" (rules that change with the trade, ``sp["reads"]``)."""
    P = Price if sp["tick"] is None else Price(tick=sp["tick"])
    flat = (lambda p: p) if sp["tick"] is None else as_float
    block = sp["block"]
    reads = {READS[i] for i in sp["reads"]} if mode == "read" else set()

    def orders(t, open, close, sig, lvl, stp, dist, x, spread, fund, brw, trade):
        kw = {"entry": sig, "when_in_position": sp["policy"], "frozen": sp["frozen"], "target": from_entry(0.03)}
        if sp["entry"] == "stop":
            kw.update(entry_type=stop(lvl), expire=3)
        elif sp["entry"] == "stop_limit":
            kw["entry_type"] = stop_limit(lvl, lvl * (1.0 + 0.002 * sig))
        elif sp["entry"] == "limit":
            kw["entry_type"] = limit(lvl)
        kw["stop"] = {"rel": from_entry(-0.015), "abs": stp, "trail": trail(dist), None: None}[sp["stop"]]
        if sp["fill_bar"]:
            kw["exits_on_fill_bar"] = True
        if sp["moc"]:
            kw["exit_on_close"] = lag(sig, 3) > 0.5
        size = x
        if block == "series":
            kw["costs"] = Costs(slippage=spread, commission_pct=0.02)
        if block == "financing":
            kw.update(borrow=brw, funding=fund)
        if mode == "no-op":
            kw["exit"] = trade.bars < -1.0
        if "exit" in reads:
            kw["exit"] = (trade.bars >= 4.0) & (trade.open_profit < 0.0) | (trade.open_pnl > 150.0)
        if "r" in reads and sp["stop"] is not None:
            kw["exit"] = trade.open_r > 1.5
        if "entry" in reads:
            kw["entry"] = where((trade.exit_reason == 1) | trade.filled, 0.0, sig)
        if "levels" in reads and sp["stop"] != "trail" and sp["size"] != "risk":
            # below the best price once in a trade (a short's above), else the plain level
            back = flat(trade.best) * (1.0 - 0.02 * trade.side)
            kw["stop"] = where(trade.in_position, back, stp)
            far = flat(trade.worst) * (1.0 + 0.04 * trade.side)
            kw["target"] = where(trade.in_position, far, lvl * (1.0 + 0.05 * sig))
        if "breakeven" in reads:
            kw["breakeven"] = Breakeven(flat(trade.entry_price) * (1.0 + 0.004 * trade.side))
        if "size" in reads:
            size = x * where(trade.exited, 0.5, 1.0 + 0.1 * trade.entries)
        if "cancel" in reads and sp["entry"] != "market":
            kw["cancel"] = (trade.pending != 0.0) & (trade.pending != sig) & (sig != 0.0)
        if "window" in reads:
            kw["entry"] = where(rolling_mean(trade.position, 3) > 1e6, 0.0, kw["entry"])
            kw["exit"] = lag(trade.open_pnl, 2) < -200.0
        if "scan" in reads:
            peak = scan(0.0, lambda p: where(trade.in_position, where(trade.bars > p, trade.bars, p), 0.0))
            kw["exit"] = (peak > 5.0) & (trade.side > 0.0)
        if "timeframe" in reads and t is not None:
            kw["exit"] = timeframe("4h", t=t, bar="1h").last(trade.side) != trade.side
        given = {"units": units, "notional": notional, "risk": risk}[sp["size"]]
        base = {"units": 5.0, "notional": 700.0, "risk": 40.0}[sp["size"]] * (20.0 if block == "margin" else 1.0)
        out = Orders(size=given(size * base), **kw)
        return sp["scaling"](sp, out, sig, lvl, x) if "scaling" in sp else out  # phase 5's (test_scaling.py)

    if mode == "none":
        def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, stp: Price, dist: Price, x: Ratio,
                  spread: Price, fund: Price, brw: Ratio, volume: Volume) -> Orders:
            return orders(None, open, close, sig, lvl, stp, dist, x, spread, fund, brw, None)
    elif "timeframe" in reads:
        def rules(open: P, high: P, trade: Trade, low: P, close: P, sig: Ratio, lvl: Price, stp: Price, dist: Price,
                  x: Ratio, spread: Price, fund: Price, brw: Ratio, volume: Volume, t: Time) -> Orders:
            return orders(t, open, close, sig, lvl, stp, dist, x, spread, fund, brw, trade)
    else:
        def rules(open: P, high: P, trade: Trade, low: P, close: P, sig: Ratio, lvl: Price, stp: Price, dist: Price,
                  x: Ratio, spread: Price, fund: Price, brw: Ratio, volume: Volume) -> Orders:
            return orders(None, open, close, sig, lvl, stp, dist, x, spread, fund, brw, trade)

    kw = {"costs": Costs(commission_pct=0.04, commission_per_order=0.5,
                         **({"slippage_ticks": 1} if sp["tick"] else {"slippage": 0.01}))}
    if block == "margin":
        kw["margin"] = Margin(0.1, 0.095, 0.5)
    elif block == "capacity" and not (sp["fill_bar"] and sp["policy"] == "reverse"):
        kw["capacity"] = Capacity(0.2, impact=0.02)
    elif block == "percent":
        kw["costs"] = Costs(commission_pct=0.03, slippage_pct=0.02, half_spread_pct=0.01)
    elif block == "series":
        kw.pop("costs")
    elif block == "timetable":
        kw["costs"] = Costs(commission_pct=0.02, slippage=by_time([("09:00", "15:00", 0.02)], 0.05, tz="UTC", bar="1h"))
    elif block == "account":
        rules_ = AccountRules(daily_loss=DailyLoss(150.0), max_contracts=45, calendar="24/7")
        kw.update(account_rules=sp.get("rules", rules_), bar="1h")
    elif block == "split":
        kw["splits"] = True
    elif block == "financing":
        kw.update(borrow_pct=30.0, cash_pct=5.0, bar="1h")
    if sp.get("lot"):
        kw["lot"] = sp["lot"]
    return Strategy(rules, f"t{sp['seed']}", size_at="decision" if sp["decision"] else "fill",
                    capital=10_000.0 * (sp["sleeves"] or 1), sleeves=sp["sleeves"], **kw)


def frame(rng, T, sp):
    o, h, lo, c = _prices(rng, T, tick=sp["tick"])
    nan_rows = rng.random(T) < 0.03
    sig = np.where(rng.random(T) < 0.3, rng.choice([1.0, -1.0], T), 0.0)
    buy = sig >= 0.0
    u = rng.integers(0, 97, T) / 50_000.0
    up, down = np.maximum(o, c) * (1.0 + u), np.minimum(o, c) * (1.0 - u)
    lvl = np.where(buy, down, up) if sp["entry"] == "limit" else np.where(buy, up, down)
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "lvl": lvl,
                       "stp": c * (1.0 - 0.02 * np.where(buy, 1.0, -1.0)), "dist": (h - lo) * rng.choice([1.0, 2.0], T),
                       "x": rng.choice([0.6, 1.0, 1.4], T), "spread": rng.integers(1, 40, T) / 1024.0,
                       "fund": np.where(rng.random(T) < 0.2, rng.integers(-20, 21, T) / 1024.0, 0.0),
                       "brw": np.where(rng.random(T) < 0.1, nan, 20.0), "volume": rng.integers(5, 300, T) * 1.0})
    df.loc[nan_rows, ["open", "high", "low", "close"]] = nan
    if sp["block"] == "split":
        df["_split"] = np.where(rng.random(T) < 0.04, rng.choice([2.0, 0.5, 4.0, 3.0], T), 1.0)
    return df


def with_time(s, df):
    return df.assign(t=df.index) if "t" in dict(s.inputs) else df


@functools.lru_cache(maxsize=None)
def corpus():
    """``(sp, df, {mode: (strategy, its frame, its Python backtest)})``."""
    out = []
    for seed in range(5_000, 5_000 + N_SINGLE):
        sp = draw(seed)
        df = frame(np.random.default_rng(seed + 7), 260, sp)
        df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
        runs = {}
        for mode in ("none", "no-op", "read"):
            s = build(sp, mode)
            d = with_time(s, df)
            runs[mode] = (s, d, quiet(s.backtest, d, engine="python"))
        out.append((sp, df, runs))
    return out


def readers():
    """The corpus's strategies whose rules read the trade."""
    return [(sp, *runs["read"]) for sp, _, runs in corpus() if runs["read"][0].ir.trade_state]


@functools.lru_cache(maxsize=None)
def panel_corpus():
    out = []
    for seed in range(6_000, 6_000 + N_PANEL):
        rng = np.random.default_rng(seed)
        n, T = int(rng.integers(2, 6)), 130
        sp = draw(seed, sleeves=n)
        sp["reads"] = [i for i in sp["reads"] if READS[i] != "timeframe"] or [0]
        times = pd.date_range("2024-01-01", periods=T, freq="1h")
        parts = []
        for j in range(n):
            a = 0 if rng.random() < 0.5 else int(rng.integers(0, T // 2))
            b = T if rng.random() < 0.5 else int(rng.integers(a + 10, T + 1))
            part = frame(rng, b - a, sp)
            keep = rng.random(b - a) >= 0.08
            keep[0] = True
            part = part[keep]
            part.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())],
                                                   names=["t", "inst"])
            parts.append(part)
        df = pd.concat(parts).sort_index(level=0, kind="stable")
        out.append((sp, df, {m: build(sp, m) for m in ("none", "no-op", "read")}))
    return out


# --- the trade's fields ---------------------------------------------------------------------------
def fields_program(s, engine):
    """The strategy's program with its ``trade`` node's outputs as its only outputs."""
    trade = next(i for i, n in enumerate(s.ir.nodes) if n.op == "trade")
    ir = dataclasses.replace(s.ir, outputs=[trade + j for j in range(len(FIELDS))])
    ir.futures = s.ir.futures
    if engine == "rust":
        from weir.engine_rust import RustProgram
        return RustProgram(ir, ir.to_text())
    return engine_py.PyProgram(ir)


def trade_fields(s, df, engine="python") -> pd.DataFrame:
    """``FIELDS`` per bar, prices as prices."""
    data = df.assign(t=df.index.as_unit("us").asi8) if "t" in df else df
    cols = [np.asarray(a, dtype=float) for _, a in _inputs(s, data)]
    out = np.asarray(quiet(fields_program(s, engine).batch, cols))
    f = pd.DataFrame(dict(zip(FIELDS, out)), index=df.index)
    tick = dict(s.inputs)["open"].tick
    if tick is not None:
        for k in PRICES:
            f[k] = f[k] * float(tick)
    return f


def path(o, h, lo, c):
    """TradingView's path: the open, the extreme nearer it (the low on a tie), the other, the close."""
    return [o, h, lo, c] if h - o < o - lo else [o, lo, h, c]


def after_fill(raw, o, h, lo, c):
    """The points a bar's path visits from a fill at ``raw`` on."""
    pts = path(o, h, lo, c)
    if raw == o:
        return pts
    for i in range(3):
        if min(pts[i], pts[i + 1]) <= raw <= max(pts[i], pts[i + 1]):
            return [raw, *pts[i + 1:]]
    return [nan] * 4  # a level re-rounded by a split on this bar


def reference(sp, df, b) -> dict:
    """The trade's fields from the backtest's columns ``b`` alone: its fills, equity and resting orders."""
    T, out = len(df), {k: np.full(len(df), nan) for k in FIELDS}
    unplaced = np.zeros(T, bool)  # the fill bars whose levels are re-read at their close (the hand cases check them)
    o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    q = df["_split"].to_numpy() if "_split" in df else np.ones(T)
    col = {k: b[k].to_numpy(dtype=float) for k in b}
    base, bars, best, worst, r, st, tg, pend = 10_000.0, nan, nan, nan, nan, nan, nan, 0.0
    for t in range(T):
        priced = o[t] == o[t]
        best, worst, r, st, tg = (x / q[t] for x in (best, worst, r, st, tg))
        exits = [(col["exit_reason"][t], col["exit_price"][t], col["trade_pnl"][t]),
                 (col["exit2_reason"][t], col["exit2_price"][t], col["exit2_pnl"][t])]
        exits = [(why, pnl) for why, px, pnl in exits if px == px]
        base += sum(pnl for _, pnl in exits)
        qty, filled = col["position"][t], col["entry_price"][t] == col["entry_price"][t]
        side = float(np.sign(qty))
        if priced:
            pend = col["next_entry"][t - 1] if t else 0.0
        if qty == 0.0:
            bars = best = worst = r = st = tg = nan
        elif filled:
            bars, fill = 0.0, col["entry_price"][t]
            stop_level = {"rel": fill * (1.0 - side * 0.015),
                          "abs": df["stp"].iloc[last(sp, col, t)]}.get(sp["stop"], nan)
            if sp["tick"] and stop_level == stop_level:
                k = stop_level / sp["tick"]
                k = round(k) if abs(k - round(k)) < 1e-6 else (math.floor(k) if side > 0 else math.ceil(k))
                stop_level = k * sp["tick"]
            r = abs(fill - stop_level)
            st, tg = (col["stop"][t], col["target"][t]) if sp["frozen"] else (nan, nan)
            if sp["stop"] == "trail" and not sp["fill_bar"]:
                st = nan  # a trail's first level is set at the fill bar's close
            # a fill-bar bracket is re-read at the close unless frozen, a trail always, and an exit that a volume cap
            # held back takes them off there
            unplaced[t] = sp["fill_bar"] or col["next_exit"][t] != 0.0
            raw = o[t]
            if sp["entry"] != "market":
                s_lvl, l_lvl = col["entry_stop"][t - 1] / q[t], col["entry_limit"][t - 1] / q[t]
                buy = side > 0
                if s_lvl == s_lvl and l_lvl == l_lvl:  # a stop-limit: opened beyond its limit, a limit there
                    raw = (l_lvl if (o[t] > l_lvl if buy else o[t] < l_lvl)
                           else max(o[t], s_lvl) if buy else min(o[t], s_lvl))
                elif s_lvl == s_lvl:
                    raw = max(o[t], s_lvl) if buy else min(o[t], s_lvl)
                else:
                    raw = min(o[t], l_lvl) if buy else max(o[t], l_lvl)
            pts = after_fill(raw, o[t], h[t], lo[t], c[t])
            best, worst = (max(pts), min(pts)) if side > 0 else (min(pts), max(pts))
        elif priced:
            bars += 1.0
            up, down = (h[t], lo[t]) if side > 0 else (lo[t], h[t])
            best = max(best, up) if side > 0 else min(best, up)
            worst = min(worst, down) if side > 0 else max(worst, down)
            # the levels the last close set; a part of the position closed on this bar took them off
            st, tg = (nan, nan) if exits else (col["stop"][t - 1] / q[t], col["target"][t - 1] / q[t])
        unplaced[t] |= not priced and t > 0 and unplaced[t - 1]
        row = {"position": qty, "side": side, "in_position": float(qty != 0.0), "entry_price": col["avg_price"][t],
               "bars": bars, "entries": float(qty != 0.0), "filled": float(filled), "exited": float(bool(exits)),
               "exit_reason": exits[-1][0] if exits else 0.0, "best": best, "worst": worst, "stop": st, "target": tg,
               "pending": pend}
        if priced and qty != 0.0:
            row["open_profit"] = side * (c[t] - col["avg_price"][t])
            row["open_pnl"] = col["equity"][t] - base
            row["open_r"] = row["open_profit"] / r if r > 0.0 else nan
        for k, v in row.items():
            out[k][t] = v
    out["unplaced"] = unplaced
    return out


def last(sp, col, t):
    """The close that decided the entry filled on bar ``t``: the last one whose request the waiting order holds."""
    k = t - 1
    if sp["entry"] == "market":
        while k > 0 and col["priced"][k] == 0.0:
            k -= 1
        return k
    while k > 0 and (col["priced"][k] == 0.0 or col["sig"][k] == 0.0):
        k -= 1
    return k


def reference_failures(sp, s, df, res, engine="python") -> list:
    """Where the trade's fields differ from the reference: ``(seed, field, first bar, got, wanted, bars)``. A bar the
    reference can't place is NaN on both sides: with splits the levels and extremes, which are re-rounded (the hand
    cases), and with a trail or an absolute stop on a resting order R (its stop is of the close that placed it)."""
    got = trade_fields(s, df, engine)
    want = reference(sp, df, res.bars.assign(priced=df["open"].notna().astype(float), sig=df["sig"]))
    unplaced = want.pop("unplaced") | (sp["block"] == "split")
    no_r = sp["stop"] == "trail" or sp["block"] == "split" or (sp["stop"] == "abs" and sp["entry"] != "market")
    out = []
    for k, w in want.items():
        g = got[k].to_numpy().copy()
        if k in ("stop", "target") or (k in ("best", "worst") and sp["block"] == "split"):
            g[unplaced], w[unplaced] = nan, nan
        if k == "open_r" and no_r:
            continue
        tol = {"open_pnl": 1e-6, "open_r": 1e-6}.get(k, 1e-9)
        bad = np.flatnonzero(~((np.isnan(g) & np.isnan(w)) | (np.abs(g - w) <= tol * np.maximum(1.0, np.abs(w)))))
        if len(bad):
            out.append((sp["seed"], k, int(bad[0]), float(g[bad[0]]), float(w[bad[0]]), len(bad)))
    return out


class Compatibility(unittest.TestCase):
    def test_strategies_without_a_trade_are_unchanged(self):
        """Every digest recorded on phase 3's commit (``trade_state_compat.py``)."""
        import trade_state_compat
        with open(os.path.join(HERE, "fixtures", "trade_state_compat.json")) as f:
            fixture = json.load(f)
        now = trade_state_compat.digests()
        self.assertEqual(sorted(fixture), sorted(now))
        for name, d in fixture.items():
            for key, value in d.items():
                if key.endswith("_rust") and weir.engine() != "rust":
                    continue
                with self.subTest(case=name, key=key):
                    self.assertEqual(now[name].get(key), value)

    def test_an_unread_trade_changes_nothing(self):
        """A ``Trade`` declared and not read, or read by nothing the orders use, gives the program without one."""
        def none(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > open, 1.0, 0.0), stop=from_entry(-0.01))

        def unread(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            trade.open_r + 1.0
            return Orders(entry=where(close > open, 1.0, 0.0), stop=from_entry(-0.01))
        a, b = (Strategy(f, "s") for f in (none, unread))
        self.assertEqual(a.saved_ir(), b.saved_ir())
        self.assertFalse(b.ir.trade_state)


# --- the corpus -----------------------------------------------------------------------------
class Corpus(unittest.TestCase):
    def test_the_corpus_is_not_vacuous(self):
        n = dict.fromkeys([f"reads {r}" for r in READS] + list(BLOCKS) + [
            "gap in a trade", "split in a trade", "round trip", "fill inside the bar", "stopped", "two exits",
            "changed by the read"], 0)
        for sp, df, runs in corpus():
            s, d, res = runs["no-op"]
            f = trade_fields(s, d)
            held = f["in_position"].to_numpy() == 1.0
            fills = int(f["filled"].sum())
            n[sp["block"]] += fills
            n["gap in a trade"] += int((held & df["open"].isna().to_numpy()).sum())
            if "_split" in df:
                n["split in a trade"] += int((held & (df["_split"].to_numpy() != 1.0)).sum())
            n["round trip"] += int(((f["filled"] == 1.0) & (f["exited"] == 1.0) & ~held).sum())
            n["fill inside the bar"] += int((res.bars["entry_price"].notna() & ~np.isclose(
                res.bars["entry_price"], df["open"], rtol=2e-3)).sum())
            n["stopped"] += int((f["exit_reason"] == engine_py.STOP).sum())
            n["two exits"] += int(res.bars["exit2_price"].notna().sum())
            r = runs["read"]
            n["changed by the read"] += not same(matrix(r[2]), matrix(runs["none"][2]))
            for i in sp["reads"]:
                n[f"reads {READS[i]}"] += int(r[2].bars["entry_qty"].notna().sum()) * r[0].ir.trade_state
        for k, v in n.items():
            with self.subTest(event=k):
                self.assertGreaterEqual(v, 8, n)

    def test_the_split_is_invisible(self):
        """§8: a ``Trade`` read by a rule that changes nothing leaves every output's bits as they are."""
        for sp, _, runs in corpus():
            (a, _, want), (b, d, got) = runs["none"], runs["no-op"]
            self.assertFalse(a.ir.trade_state)
            self.assertTrue(b.ir.trade_state)
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    other = got if engine == "python" else quiet(b.backtest, d, engine=engine)
                    self.assertTrue(same(matrix(other), matrix(want)))

    def test_the_reference(self):
        for sp, _, runs in corpus():
            s, d, res = runs["no-op"]
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(reference_failures(sp, s, d, res), [])

    def test_rust_equals_python(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        for sp, s, d, res in readers():
            with self.subTest(seed=sp["seed"]):
                self.assertTrue(same(matrix(quiet(s.backtest, d, engine="rust")), matrix(res)))
                self.assertTrue(same(trade_fields(s, d, "rust").to_numpy(), trade_fields(s, d).to_numpy()))

    def test_panels(self):
        """Sleeves: the split is invisible there too, and Rust == Python."""
        n = 0
        for sp, df, modes in panel_corpus():
            want = quiet(modes["none"].backtest, df, engine="python")
            for mode in ("no-op", "read"):
                s = modes[mode]
                runs = [quiet(s.backtest, df, engine=e) for e in ENGINES]
                with self.subTest(seed=sp["seed"], mode=mode):
                    for r in runs[1:]:
                        self.assertTrue(same(matrix(r), matrix(runs[0])))
                    if mode == "no-op":
                        self.assertTrue(same(matrix(runs[0]), matrix(want)))
                    else:
                        n += s.ir.trade_state and not same(matrix(runs[0]), matrix(want))
        self.assertGreaterEqual(n, 8)


    def test_costs_and_excursions(self):
        """``res.costs()`` and ``res.excursions()`` compute some of the broker's args again, which may read the trade:
        the same tables as without one, and for rules that read it, tables that agree with the trade's own prices."""
        n = 0
        for sp, _, runs in corpus():
            (_, d0, want), (_, d1, got) = runs["none"], runs["no-op"]
            with self.subTest(seed=sp["seed"]):
                pd.testing.assert_frame_equal(quiet(got.excursions, d1), quiet(want.excursions, d0), check_exact=True)
                self.assertEqual(repr(quiet(got.costs)), repr(quiet(want.costs)))
                s, d, res = runs["read"]
                x = quiet(res.excursions, d)
                self.assertEqual(len(x), len(res.trades))
                if sp["stop"] != "rel" or sp["block"] in ("split", "capacity") or not s.ir.trade_state:
                    continue
                # R at each bar's close: the open profit over the stop distance the excursions found
                f = trade_fields(s, d)
                for _, t in x.iterrows():
                    b = int(t["entry_bar"])
                    if f["open_r"].iloc[b] == f["open_r"].iloc[b]:
                        self.assertAlmostEqual(f["open_r"].iloc[b] * t["stop_distance"], f["open_profit"].iloc[b],
                                               places=9)
                        n += 1
        self.assertGreater(n, 200)


class Guarantees(unittest.TestCase):
    def test_batch_equals_live(self):
        for sp, s, d, res in readers()[:44]:
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(quiet(live_bars, s, d, engine)[2], matrix(res)))

    def test_live_panels_and_the_log(self):
        cases = [(sp["seed"], modes["read"], df) for sp, df, modes in panel_corpus() if not modes["read"].splits][:8]
        for engine in ENGINES:
            self.assertEqual(quiet(check_live, cases, engine), [])

    def test_snapshots_split_inside_a_trade(self):
        """A state saved in a trade restores into either engine, windows and scans over the trade included."""
        rng = np.random.default_rng(3)
        inside = 0
        for sp, s, d, res in readers()[:44]:
            held = np.flatnonzero((res.bars["position"] != 0.0).to_numpy()[:-1]) + 1
            ks = {int(rng.integers(1, len(d)))} | ({int(rng.choice(held))} if len(held) else set())
            inside += bool(len(held))
            for k in ks:
                for a, b in [(e, f) for e in ENGINES for f in ENGINES]:
                    live = s.live(engine=a)
                    quiet(live.warmup, d.iloc[:k])
                    rest = quiet(load_state(s, live.state_bytes(), engine=b).warmup, d.iloc[k:])
                    with self.subTest(seed=sp["seed"], k=k, engines=(a, b)):
                        self.assertTrue(same(matrix(rest), matrix(res)[k:]))
        self.assertGreater(inside, 30)

    def test_the_two_engines_write_the_same_state(self):
        if "rust" not in ENGINES:
            self.skipTest("the Rust engine isn't built")
        for sp, s, d, _ in readers()[:22]:
            states = []
            for e in ENGINES:
                live = s.live(engine=e)
                quiet(live.warmup, d.iloc[:150])
                states.append(live.state_bytes())
            with self.subTest(seed=sp["seed"]):
                self.assertEqual(states[0], states[1])

    def test_causality(self):
        """Changing any input after t changes nothing at or before t, the trade's fields included."""
        rng = np.random.default_rng(4)
        for sp, s, d, res in readers()[:44]:
            cut = int(rng.integers(0, len(d)))
            noisy = perturb(d, np.arange(len(d)) > cut, np.random.default_rng(sp["seed"]), sp["tick"])
            for engine in ENGINES:
                with self.subTest(seed=sp["seed"], engine=engine):
                    self.assertTrue(same(matrix(quiet(s.backtest, noisy, engine=engine))[: cut + 1],
                                         matrix(res)[: cut + 1]))
                    self.assertTrue(same(trade_fields(s, noisy, engine).to_numpy()[: cut + 1],
                                         trade_fields(s, d).to_numpy()[: cut + 1]))

    def test_futures(self):
        """A chain with rolls: the trade's prices follow the held contract, R stays in its terms, and the open profit in
        money is the equity less what the closed trades made. Rust == Python."""
        import weir.futures as wf
        from futures_roll_compat import CME, chain
        ch = chain(72_100, 700)
        P = Price(tick=0.25)

        def rules(t: Time, open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
            up = adjusted(close) > lag(adjusted(close), 6)
            return Orders(entry=where(up, 1.0, -1.0), stop=from_entry(-0.05),
                          exit=(trade.bars >= 90.0) | (trade.best / trade.entry_price > 1.05)
                          | (trade.stop / trade.entry_price > 1.2))
        s = Strategy(rules, "f", capital=1_000_000, costs=Costs(commission_per_unit=2.0, slippage_ticks=1),
                     futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME))
        runs = [quiet(s.backtest, ch, engine=e) for e in ENGINES]
        self.assertGreater(int(runs[0].bars["roll_old_price"].notna().sum()), 1)
        self.assertGreater(len(runs[0].trades), 5)
        for r in runs[1:]:
            self.assertTrue(same(matrix(r), matrix(runs[0])))


# --- hand cases ---------------------------------------------------------------------------------
def flat(px, sig=0.0, **kw):
    return {"open": px, "high": px, "low": px, "close": px, "sig": sig, **kw}


def bar(o, h, lo, c, sig=0.0, **kw):
    return {"open": o, "high": h, "low": lo, "close": c, "sig": sig, **kw}


def hours(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, dtype=float, index=pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC"))


def hand(rows, orders, *, tick=None, **kw):
    """``(bars, trade fields)`` of hand-written bars under ``orders(sig, trade)``'s ``Orders`` fields, the same on both
    engines and live."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, trade: Trade) -> Orders:
        o = {"entry": sig, **orders(trade)}
        o["exit"] = o.get("exit", False) | (trade.bars < -1.0)  # so that the trade is always read
        return Orders(**o)
    s = Strategy(rules, "hand", size=kw.pop("size", units(10)), capital=10_000.0, **kw)
    df = hours(rows)
    df = df.fillna({"_split": 1.0})
    out = [(quiet(s.backtest, df, engine=e).bars, trade_fields(s, df, e)) for e in ENGINES]
    for b, f in out[1:]:
        assert same(b.to_numpy(dtype=float), out[0][0].to_numpy(dtype=float)), "Rust != Python"
        assert same(f.to_numpy(), out[0][1].to_numpy()), "Rust's trade != Python's"
    assert same(quiet(live_bars, s, df, ENGINES[-1])[2], out[0][0].to_numpy(dtype=float)), "live != batch"
    return out[0]


class Hand(unittest.TestCase):
    """Numbers worked out by hand from §3.5, §3.9 and D9."""

    def fields(self, f, t, **want):
        for k, v in want.items():
            with self.subTest(bar=t, field=k):
                got = f[k].iloc[t]
                self.assertTrue(got == v or (got != got and v != v), f"{k}: {got} != {v}")

    def test_a_trade_bar_by_bar(self):
        """Decided at bar 0's close, filled at bar 1's open at 100 with a stop 4% under it: R is 4. At a close of 106
        the profit is 6 a share, 1.5 R, and $59 of money after the $1 commission."""
        rows = [flat(100, 1.0), bar(100, 103, 99, 102), bar(102, 107, 101, 106), bar(106, 106, 95, 97)]
        b, f = hand(rows, lambda t: {"stop": from_entry(-0.04), "target": from_entry(0.2)},
                    costs=Costs(commission_per_order=1.0))
        self.fields(f, 0, position=0.0, side=0.0, in_position=0.0, entry_price=nan, bars=nan, entries=0.0, filled=0.0,
                    exited=0.0, exit_reason=0.0, open_profit=nan, open_pnl=nan, open_r=nan, best=nan, worst=nan,
                    stop=nan, target=nan, pending=0.0)
        self.fields(f, 1, position=10.0, side=1.0, in_position=1.0, entry_price=100.0, bars=0.0, entries=1.0,
                    filled=1.0, exited=0.0, open_profit=2.0, open_pnl=19.0, open_r=0.5, best=103.0, worst=99.0,
                    stop=nan, target=nan, pending=1.0)  # no level acts on the fill bar
        self.fields(f, 2, bars=1.0, filled=0.0, open_profit=6.0, open_pnl=59.0, open_r=1.5, best=107.0, worst=99.0,
                    stop=96.0, target=120.0, pending=0.0)
        self.fields(f, 3, position=0.0, bars=nan, exited=1.0, exit_reason=engine_py.STOP, best=nan, stop=nan)
        self.assertEqual(b["exit_price"].iloc[3], 96.0)

    def test_a_short_mirrors_it(self):
        rows = [flat(100, -1.0), bar(100, 101, 97, 98), bar(98, 99, 93, 94)]
        _, f = hand(rows, lambda t: {"stop": from_entry(-0.04)})
        self.fields(f, 2, position=-10.0, side=-1.0, open_profit=6.0, open_pnl=60.0, open_r=1.5, best=93.0,
                    worst=101.0, stop=104.0)

    def test_a_rule_reacts_to_a_fill_on_its_bar_and_fills_on_the_next(self):
        """§3.9's one subtle point: ``filled`` is true on the bar whose open filled, and the exit it decides fills at
        the next open, never on the same bar."""
        rows = [flat(100, 1.0), flat(101), flat(102), flat(103)]
        b, f = hand(rows, lambda t: {"exit": t.filled})
        self.fields(f, 1, filled=1.0)
        self.assertEqual([b["next_exit"].iloc[1], b["exit_price"].iloc[2], b["exit_price"].notna().sum()],
                         [1.0, 102.0, 1])

    def test_a_round_trip_inside_a_bar(self):
        """Filled at the open, stopped on the same bar's path: both flags, and flat."""
        rows = [flat(100, 1.0), bar(100, 101, 90, 95), flat(95)]
        b, f = hand(rows, lambda t: {"stop": from_entry(-0.05), "exits_on_fill_bar": True})
        self.fields(f, 1, position=0.0, in_position=0.0, filled=1.0, exited=1.0, exit_reason=engine_py.STOP, bars=nan,
                    pending=1.0)
        self.fields(f, 2, filled=0.0, exited=0.0, exit_reason=0.0, pending=0.0)
        self.assertEqual(b["exit_price"].iloc[1], 95.0)

    def test_r_is_fixed_at_the_fill(self):
        """With brackets on the fill bar re-read at each close, R stays the distance to the stop decided with the
        entry (95), not to the one the fill bar's close sets (98)."""
        rows = [flat(100, 1.0, stp=95.0), bar(100, 104, 99, 104, stp=98.0), flat(110, stp=109.0)]
        P = Price

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, stp: Price, trade: Trade) -> Orders:
            return Orders(entry=sig, stop=stp, exits_on_fill_bar=True, exit=trade.bars < -1.0)
        s = Strategy(rules, "r", size=units(1))
        df = hours(rows)
        for e in ENGINES:
            f = trade_fields(s, df, e)
            self.fields(f, 1, open_r=4.0 / 5.0, stop=95.0)
            self.fields(f, 2, open_r=2.0, stop=98.0)

    def test_r_includes_the_costs_of_the_fill(self):
        """Filled at 100 + 1 of slippage: the stop, relative to the fill, is 2% of 101 away; an absolute one at 95 is
        6 away."""
        rows = [flat(100, 1.0), bar(100, 105, 100, 105)]
        _, f = hand(rows, lambda t: {"stop": from_entry(-0.02)}, costs=Costs(slippage=1.0))
        self.fields(f, 1, entry_price=101.0, open_profit=4.0)
        self.assertAlmostEqual(f["open_r"].iloc[1], 4.0 / 2.02, places=12)

    def test_a_trails_r(self):
        """A trail starts its distance behind the price before costs: 100 - 3 against a fill at 101 is 4. One that waits
        for its activation level has no stop at the fill, so no R."""
        rows = [flat(100, 1.0), bar(100, 105, 100, 105)]
        _, f = hand(rows, lambda t: {"stop": trail(3.0)}, costs=Costs(slippage=1.0))
        self.fields(f, 1, open_r=1.0)
        _, f = hand(rows, lambda t: {"stop": trail(3.0, activate=from_entry(0.02))})
        self.fields(f, 1, open_r=nan, open_profit=5.0)

    def test_best_and_worst_start_at_the_fill(self):
        """A buy stop at 102 filled on the way up from the low: the low before it isn't the trade's worst, the close
        after the high is."""
        rows = [flat(100, 1.0), bar(100, 106, 97, 101), bar(101, 103, 100, 102)]
        P = Price

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, trade: Trade) -> Orders:
            return Orders(entry=sig, entry_type=stop(close * 1.02), exit=trade.bars < -1.0)
        s = Strategy(rules, "b", size=units(1))
        for e in ENGINES:
            f = trade_fields(s, hours(rows), e)
            self.fields(f, 1, entry_price=102.0, best=106.0, worst=101.0)
            self.fields(f, 2, best=106.0, worst=100.0)

    def test_a_bar_without_prices_keeps_the_trade(self):
        """§3.9: every field keeps its value, but there is no fill and no mark; the bar isn't counted."""
        rows = [flat(100, 1.0), bar(100, 103, 99, 102), bar(102, 104, 101, 103, -1.0), flat(nan), flat(103)]
        _, f = hand(rows, lambda t: {"stop": from_entry(-0.04), "target": from_entry(0.2)})
        self.fields(f, 3, position=10.0, entry_price=100.0, bars=1.0, best=104.0, worst=99.0, stop=96.0, target=120.0,
                    filled=0.0, exited=0.0, exit_reason=0.0, open_profit=nan, open_pnl=nan, open_r=nan, pending=0.0)
        self.fields(f, 4, bars=2.0, open_r=0.75)
        _, f = hand(rows[:2] + [flat(nan)], lambda t: {"stop": from_entry(-0.04)})
        self.fields(f, 2, filled=0.0, bars=0.0, stop=nan, pending=1.0)  # after the fill bar: its own values

    def test_a_split_inside_a_trade(self):
        """Two new shares for one: twice the quantity, every price halved, R and the money as they were; on the
        split's bar the levels shown are the halved ones, on a bar without prices too."""
        rows = [flat(100, 1.0), bar(100, 104, 98, 102), bar(102, 104, 100, 102), flat(nan, _split=2.0),
                bar(51, 53, 50, 52)]
        _, f = hand(rows, lambda t: {"stop": from_entry(-0.04), "target": from_entry(0.2)}, splits=True)
        self.fields(f, 3, position=20.0, entry_price=50.0, best=52.0, worst=49.0, stop=48.0, target=60.0, bars=1.0)
        self.fields(f, 4, position=20.0, open_profit=2.0, open_pnl=40.0, open_r=1.0, best=53.0, worst=49.0, stop=48.0,
                    target=60.0, bars=2.0)

    def test_the_average_after_a_split_on_a_grid(self):
        """100.25 split 2 for 1 is 50.125, between two quarters: the rules read that price, not a whole tick."""
        seen = {}

        def orders(t):
            seen["ty"] = t.entry_price.ty
            return {"exit": t.entry_price < 50.2}
        rows = [flat(100.25, 1.0), flat(100.25), flat(50.25, _split=2.0), flat(50.25)]
        b, f = hand(rows, orders, tick=0.25, splits=True)
        self.assertIsNone(seen["ty"].tick)
        self.fields(f, 2, entry_price=50.125, open_profit=0.125)
        self.assertEqual(b["next_exit"].tolist(), [0.0, 0.0, 1.0, 0.0])

    def test_a_reversal(self):
        """The bar closes the long and opens the short: the reason is the reversal's, the values the new trade's."""
        rows = [flat(100, 1.0), bar(100, 102, 99, 101), flat(101, -1.0), bar(104, 105, 100, 102)]
        _, f = hand(rows, lambda t: {"when_in_position": "reverse"}, costs=Costs(commission_per_order=1.0))
        self.fields(f, 3, side=-1.0, filled=1.0, exited=1.0, exit_reason=engine_py.REVERSE, bars=0.0, best=100.0,
                    worst=105.0, open_profit=2.0, open_pnl=19.0, pending=-1.0)

    def test_the_financing_is_in_the_open_pnl(self):
        """$1 of funding a unit, charged on each bar held: $10 a bar on 10 units."""
        rows = [flat(100, 1.0), flat(100), flat(103), flat(103)]
        P = Price

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, trade: Trade) -> Orders:
            return Orders(entry=sig, funding=open - open + 1.0, exit=trade.bars < -1.0)
        s = Strategy(rules, "fin", size=units(10), bar="1h")
        df = hours(rows)
        for e in ENGINES:
            f = trade_fields(s, df, e)
            for t, want in ((1, -10.0), (2, 10.0), (3, 0.0)):
                self.fields(f, t, open_pnl=want)

    def test_a_cost_may_read_the_trade(self):
        """A cost series is latched at the close, so it may read the trade: 0.5 of slippage while flat, 2 once in a
        trade, charged on the next bar's exit."""
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, trade: Trade) -> Orders:
            return Orders(entry=sig, exit=trade.bars >= 0.0,
                          costs=Costs(slippage=close * where(trade.in_position, 0.02, 0.005)))
        s = Strategy(rules, "c", size=units(1))
        df = hours([flat(100, 1.0), flat(100), flat(110), flat(110)])
        runs = [quiet(s.backtest, df, engine=e).bars for e in ENGINES]
        self.assertEqual([runs[0]["entry_price"].iloc[1], runs[0]["exit_price"].iloc[2]], [100.5, 108.0])
        for r in runs[1:]:
            self.assertTrue(same(r.to_numpy(dtype=float), runs[0].to_numpy(dtype=float)))

    def test_the_region(self):
        """§5.2: the region is what lies between the trade and its broker, through windows too; the rest runs as
        columns."""
        def rules(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            slow = rolling_mean(close, 5)                       # before: doesn't read the trade
            fading = rolling_mean(trade.open_pnl, 3) < 0.0      # inside, with state
            return Orders(entry=where(close > slow, 1.0, 0.0), exit=fading)
        s = Strategy(rules, "region", sleeves=2, capital=2_000.0)
        nodes = s.ir.nodes
        before, region, after = engine_py.trade_region(nodes)
        self.assertEqual(sorted(before + region + after), list(range(len(nodes))))
        ops = [nodes[i].op for i in region if nodes[i].op != "slot"]
        self.assertEqual(ops, ["trade", "rmean", "lt", "broker"])
        self.assertIn("rmean", [nodes[i].op for i in before])
        self.assertEqual({nodes[i].op for i in after}, {"cs_account"})
        self.assertIsNone(engine_py.trade_region(nodes[:4]))  # no `trade` node


class WhileFlat(unittest.TestCase):
    """What the README and ``Trade`` say of a comparison with a value that is NaN while flat."""

    def entries(self, entry, stop_=None, size=units(1), column="entry_price"):
        def rules(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            return Orders(entry=entry(trade), exit=trade.bars >= 5.0,
                          stop=from_entry(-0.5) if stop_ is None else stop_(close, trade))
        c = 100.0 + np.arange(40.0) % 7.0
        df = pd.DataFrame({"open": c, "high": c + 1.0, "low": c - 1.0, "close": c})
        out = [int(quiet(Strategy(rules, "flat", size=size).backtest, df, engine=e).bars[column].count())
               for e in ENGINES]
        self.assertEqual(len(set(out)), 1)
        return out[0]

    def test_it_is_nan_so_an_entry_never_holds(self):
        from weir import both, either
        for never, does in ((lambda t: ~(t.bars >= 3.0), lambda t: either(~t.in_position, t.bars < 3.0)),
                            (lambda t: where(t.in_position & (t.open_profit < 0.0), 0.0, 1.0),
                             lambda t: where(both(t.in_position, t.open_profit < 0.0), 0.0, 1.0))):
            self.assertEqual(self.entries(never), 0)
            self.assertGreater(self.entries(does), 3)

    def test_a_size_or_a_frozen_target_that_is_nan_while_flat(self):
        def rules(open: Price, high: Price, low: Price, close: Price, trade: Trade, frozen, size, target) -> Orders:
            return Orders(entry=1.0, exit=trade.bars >= 5.0, frozen=frozen, stop=from_entry(-0.5),
                          target=target(close, trade), size=units(size(trade)))
        c = 100.0 + np.arange(40.0) % 7.0
        df = pd.DataFrame({"open": c, "high": c + 1.0, "low": c - 1.0, "close": c})

        def run(frozen, size, target):
            def given(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
                return rules(open, high, low, close, trade, frozen, size, target)
            s = Strategy(given, "flat")
            a, b = [quiet(s.backtest, df, engine=e).bars for e in ENGINES] if len(ENGINES) == 2 else [
                quiet(s.backtest, df).bars] * 2
            self.assertTrue(same(a.to_numpy(dtype=float), b.to_numpy(dtype=float)))
            return int(a["entry_price"].count()), int(a["target"].count())

        def far(close, t):
            return where(t.open_profit > 1e9, close * 3.0, close * 2.0)
        self.assertEqual(run(False, lambda t: where(t.open_profit > 0.0, 2.0, 1.0), far)[0], 0)
        entries, targets = run(True, lambda t: 1.0, far)
        self.assertGreater(entries, 3)
        self.assertEqual(targets, 0)
        self.assertGreater(run(False, lambda t: 1.0, far)[1], 20)  # not frozen, it is read again at each close

    def test_a_stop_that_is_nan_while_flat(self):
        from weir import both

        def nan_stop(close, t):
            return where(t.open_r > 1.0, close * 0.95, close * 0.9)

        def says(close, t):
            return where(both(t.in_position, t.open_r > 1.0), close * 0.95, close * 0.9)
        always = lambda t: 1.0  # noqa: E731
        self.assertGreater(self.entries(always, nan_stop), 3)  # it buys,
        self.assertEqual(self.entries(always, nan_stop, column="stop"), 0)  # and never has a stop
        self.assertEqual(self.entries(always, nan_stop, risk(10)), 0)
        self.assertGreater(self.entries(always, says, column="stop"), 20)
        self.assertGreater(self.entries(always, says, risk(10)), 3)


class Checks(unittest.TestCase):
    def refused(self, fn, code, **kw):
        with self.assertRaises(WeirError) as e:
            Strategy(fn, "s", **kw)
        self.assertEqual([d.code for d in e.exception.diagnostics], [code])
        return str(e.exception)

    def test_w0230(self):
        """What the broker reads during the fills can't read the trade, lagged or not, through a scan or a window."""
        P = Price
        for how in (lambda t: t.in_position, lambda t: lag(t.bars, 1) >= 10.0,
                    lambda t: scan(0.0, lambda p: where(t.filled, 1.0, p)) > 0.0,
                    lambda t: rolling_mean(t.open_profit, 3) > 0.0):
            def rules(open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
                return Orders(entry=where(close > open, 1.0, 0.0), exit_on_close=how(trade))
            text = self.refused(rules, "W0230")
            self.assertIn("`exit_on_close` reads the trade", text)
            self.assertIn("use `exit=`", text)

        def volume_(open: P, high: P, low: P, close: P, volume: Volume, trade: Trade) -> Orders:
            return Orders(entry=where(close > open, 1.0, 0.0),
                          open_volume=where(trade.in_position, volume, volume * 0.5))
        self.assertIn("`open_volume` reads the trade", self.refused(volume_, "W0230", capacity=Capacity(0.1)))

        def funding(open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
            return Orders(entry=where(close > open, 1.0, 0.0), funding=close * 0.001 * trade.side)
        self.assertIn("`funding` reads the trade", self.refused(funding, "W0230", bar="1h"))

    def test_everything_else_may_read_it(self):
        P = Price

        def rules(open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
            on = where(trade.in_position, 1.0, 2.0)
            return Orders(entry=where(trade.exited, 0.0, 1.0), entry_type=stop(high * on), expire=3,
                          cancel=trade.pending > 0.0, exit=trade.bars > 3.0, stop=close * 0.9 * on,
                          target=close * 2.0 * on,
                          breakeven=Breakeven(close * on), initial_margin=0.5 * on, maintenance_margin=0.25 * on,
                          size=risk(10.0 * on), exit_on_close=lag(close, 1) > 5.0)
        s = Strategy(rules, "s", margin=Margin(0.5, 0.25, 0.5))
        self.assertTrue(s.ir.trade_state)

    def test_w0231(self):
        P = Price

        def two(open: P, high: P, low: P, close: P, a: Trade, b: Trade) -> Orders:
            return Orders(entry=1.0)
        self.assertIn("two `Trade` parameters", self.refused(two, "W0231"))
        with self.assertRaises(WeirError) as e:
            @signal
            def sig(close: Price, trade: Trade) -> Ratio:
                return close / close
        self.assertIn("isn't a strategy", str(e.exception))
        with self.assertRaises(WeirError) as e:
            @weir.portfolio(capital=1.0)
            def port(open: Price, close: Price, trade: Trade) -> weir.Weights:
                return weir.Weights(close / close)
        self.assertEqual(e.exception.diagnostics[0].code, "W0231")

        def ranked(open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
            return Orders(entry=where(cs_rank(trade.open_r) > 0.5, 1.0, 0.0), stop=from_entry(-0.01))
        self.assertIn("reads `trade.open_r`", self.refused(ranked, "W0231", sleeves=2))

        def no_stop(open: P, high: P, low: P, close: P, trade: Trade) -> Orders:
            return Orders(entry=1.0, exit=trade.open_r > 1.0)
        self.assertIn("`open_r` needs a stop", self.refused(no_stop, "W0231"))

    def test_a_trades_price_is_the_held_contracts(self):
        """Design 0038, §3.5: carrying a futures trade's price across a roll mixes contracts."""
        import weir.futures as wf

        def rules(t: Time, open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            return Orders(entry=1.0, exit=as_float(close) < lag(trade.best, 1))
        self.assertIn("trade.best", self.refused(rules, "W0240", futures=wf.Futures(wf.NQ, bar="1h")))

    def test_the_types(self):
        """§4.3's table."""
        got = {}
        T1 = Price(tick=0.25)

        def rules(open: T1, high: T1, low: T1, close: T1, trade: Trade) -> Orders:
            got.update({k: getattr(trade, k).ty.name for k in FIELDS})
            return Orders(entry=1.0, stop=from_entry(-0.01), exit=close < trade.entry_price)
        Strategy(rules, "s")
        price = got["entry_price"]
        self.assertIn("tick", price)
        self.assertEqual(got, {**dict.fromkeys(PRICES, price), "position": "volume", "side": "ratio",
                               "in_position": "bool", "bars": "ratio", "entries": "ratio", "filled": "bool",
                               "exited": "bool", "exit_reason": "category", "open_profit": "price",
                               "open_pnl": "notional", "open_r": "ratio", "pending": "ratio"})

    def test_ir_31(self):
        s = readers()[0][1]
        self.assertTrue(s.saved_ir().startswith("weir-ir 31\n"))
        self.assertTrue(s.ir.to_text().startswith("weir-ir 31\n"))
        line = next(ln for ln in s.saved_ir().splitlines() if ln.startswith("broker "))
        self.assertTrue(int(line.split()[3 + int(line.split()[1]) + 17]) & engine_py.FLAG_TRADE)

    def test_copies_keep_the_trade(self):
        s = readers()[0][1]
        self.assertTrue(s.with_entries().ir.trade_state)
        self.assertEqual(s._stressed(2.0).ir.trade_state, True)
        self.assertNotIn("_trade", s.__getstate__())

    def test_a_state_no_stream_can_be_in_is_refused(self):
        def rules(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            return Orders(entry=1.0, exit=trade.bars > 50.0)
        s = Strategy(rules, "s")
        live = s.live(engine="python")
        for px in (10.0, 11.0, 12.0):
            live.update(open=px, high=px, low=px, close=px)
        from test_sizing import find_broker
        for name, bad in (("t_bars", 0.5), ("t_bars", nan), ("t_pend", 2.0)):
            broker = find_broker(live)
            was = getattr(broker, name)
            setattr(broker, name, bad)
            data = live.state_bytes()
            setattr(broker, name, was)
            for e in ENGINES:
                with self.subTest(field=name, engine=e), self.assertRaises(weir.CorruptSnapshotError):
                    load_state(s, data, engine=e)
        for e in ENGINES:
            load_state(s, live.state_bytes(), engine=e)


class Goldens(unittest.TestCase):
    """``tests/golden/v31_trade_state*`` (IR 31) were written once from ``trade_state_golden_program`` by the Python
    engine: its programs and data still match them. (``cargo test`` checks that Rust reproduces them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def test_one_instrument(self):
        import trade_state_golden_program as g
        from test_margin_rust import _unhex
        s, cols = g.columns()
        with open(os.path.join(HERE, "golden", "v31_trade_state.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        out = np.asarray(quiet(s._program(None).batch, cols))
        golden = self.lines("v31_trade_state.golden")
        self.assertEqual(len(golden), g.ROWS)
        for i, line in enumerate(golden):
            ins, outs = line.split("->")
            self.assertTrue(same(np.array([_unhex(v) for v in ins.split()]), np.array([c[i] for c in cols])), i)
            self.assertTrue(same(np.array([_unhex(v) for v in outs.split()]), out[:, i]), i)
        df = g.frame()
        f = trade_fields(s, df)
        held = f["in_position"] == 1.0
        self.assertGreaterEqual(int((held & (df["_split"] != 1.0)).sum()), 3)
        self.assertGreaterEqual(int((held & df["open"].isna()).sum()), 2)
        self.assertGreaterEqual(int((f["exit_reason"] == engine_py.EXIT).sum()), 10)

    def test_panel(self):
        import trade_state_golden_program as g
        from test_margin_rust import _unhex
        s, grids, presence = g.panel_columns()
        with open(os.path.join(HERE, "golden", "v31_trade_state_panel.weir-ir"), encoding="utf-8") as f:
            self.assertEqual(self.strip(f.read()), self.strip(s.saved_ir()))
        cube = np.asarray(quiet(s._program(None).batch_panel, grids, presence))
        golden = self.lines("v31_trade_state_panel.panel-golden")
        self.assertEqual(golden[0].split(), ["lanes", str(g.LANES), "rows", str(presence.shape[0])])
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            outs = rest.split("->")[1]
            self.assertTrue(same(np.array([_unhex(x) for x in outs.split()]), cube[:, r, lane]))


class Tasc(unittest.TestCase):
    """§9: TASC One Percent A Week written with ``Trade`` (Pine's fill flag and the bars in the trade) against the
    port with ``from_entry`` levels, bit for bit."""

    def test_the_two_ports_agree(self):
        from test_orders import ny_hours, st
        n = dict(trades=0, breakeven=0, target=0)
        for seed in range(4):
            df = ny_hours(T=5000, seed=seed)
            for engine in ENGINES:
                old = st.tasc_strategy(slip=0.01 * (seed % 2)).backtest(df, engine=engine)
                new = st.tasc_trade_strategy(slip=0.01 * (seed % 2)).backtest(df, engine=engine)
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(matrix(new), matrix(old)))
                    pd.testing.assert_frame_equal(new.trades, old.trades, check_exact=True)
            t = old.trades
            n["trades"] += len(t)
            n["breakeven"] += int(((t.reason == "target") & (t.exit_price <= t.entry_price)).sum())
            n["target"] += int(((t.reason == "target") & (t.exit_price > t.entry_price)).sum())
        self.assertGreater(min(n.values()), 30, n)


# --- planted bugs (§8), each caught, then reverted -------------------------------------------
def all_failures() -> dict:
    """What the reference, the split's invisibility, batch == live and the hand cases find (Python engine only)."""
    out = {"reference": [], "split": [], "live": [], "hand": []}
    for sp, d, runs in corpus()[:33]:
        s, d, _ = runs["no-op"]
        try:
            res = quiet(s.backtest, d, engine="python")
            out["reference"] += reference_failures(sp, s, d, res)[:1]
            if not same(matrix(res), matrix(runs["none"][2])):
                out["split"].append(sp["seed"])
            s, d, _ = runs["read"]
            if not same(matrix(quiet(s.backtest, d, engine="python")), quiet(live_bars, s, d, "python")[2]):
                out["live"].append(sp["seed"])
        except Exception as e:  # a broken broker can break the readers: a catch too
            out["reference"].append(f"{type(e).__name__}: {e}")
    case = Hand()
    case.failureException = AssertionError
    for name in [n for n in dir(Hand) if n.startswith("test_")]:
        try:
            with mock.patch(f"{__name__}.ENGINES", ["python"]):
                getattr(case, name)()
        except Exception as e:
            out["hand"].append(f"{name}: {str(e)[:160]}")
    return {k: v for k, v in out.items() if v}


B = engine_py.Broker


class PlantedBugs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        corpus()  # cached for every test: before any bug is planted, whatever class runs first

    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual(all_failures(), {})

    def caught(self, patch, by):
        with patch:
            found = all_failures()
        self.assertTrue(found, "the bug went unnoticed")
        self.assertEqual(set(by) - set(found), set(), f"caught only by {sorted(found)}")

    def test_the_trade_written_after_the_orders(self):
        """One bar late: the rules read the trade as the last bar left it."""
        fill = B.fill

        def late(self, args):
            before = getattr(self, "_late", [0.0] * 3 + [nan] * 2 + [0.0] * 4 + [nan] * 7 + [0.0])
            self._late = fill(self, args)
            return before
        self.caught(mock.patch.object(B, "fill", late), {"reference", "hand"})

    def test_the_region_run_columnwise(self):
        """Every node over the whole column before the next: the fills never see an order."""
        def columnwise(region, nodes, cols, T, overflow, rows):
            k = engine_py._Rows(nodes, overflow, region)
            inside = set(region)
            vals = [[nan] * len(nodes) for _ in range(T)]
            for t in range(T):
                for i in region:
                    for a in nodes[i].args:
                        if a not in inside:
                            vals[t][a] = cols[a][t]
            for i in region:
                k.only = [i]
                for t in range(T):
                    k.vals = vals[t]
                    k.run(())
            for i in region:
                cols[i] = [v[i] for v in vals]
        self.caught(mock.patch.object(engine_py.PyProgram, "_region_columns", staticmethod(columnwise)),
                    {"split", "live", "hand"})

    def test_the_best_price_from_before_the_fill(self):
        def path_best(side, path, seg, start):
            return max(path) if side > 0 else min(path)
        self.caught(mock.patch.object(engine_py, "path_best", path_best), {"reference", "hand"})

    def test_r_measured_from_the_raw_price(self):
        initial = B._initial_r
        self.caught(mock.patch.object(B, "_initial_r", lambda self, side, fill, raw: initial(self, side, raw, raw)),
                    {"reference", "hand"})

    def test_bars_counted_from_one(self):
        values = B._trade_values

        def counted(self, out, c):
            v = values(self, out, c)
            v[4] = v[4] + 1.0
            return v
        self.caught(mock.patch.object(B, "_trade_values", counted), {"reference", "hand"})

    def test_the_entry_commission_left_out(self):
        values = B._trade_values

        def gross(self, out, c):
            v = values(self, out, c)
            v[10] = v[10] + self.entry_comm
            return v
        self.caught(mock.patch.object(B, "_trade_values", gross), {"reference", "hand"})

    def test_the_levels_of_the_next_bar(self):
        """``stop`` and ``target`` as this close sets them, not as they were in force on the bar."""
        place = B._place

        def placed(self, args, filled):
            out = place(self, args, filled)
            if self.trade and self.qty != 0.0:
                self.t_stop, self.t_target = self.stop, self.target
            return out
        self.caught(mock.patch.object(B, "_place", placed), {"hand"})


if __name__ == "__main__":
    unittest.main()
