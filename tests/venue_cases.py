"""Programs and bars for the tests of a run at a broker (``test_sim_exchange.py`` and others; design 0034, phase 3)."""

import csv
import glob
import json
import os
from collections import defaultdict
from decimal import Decimal

import numpy as np
import pandas as pd

import weir
from test_orders import ohlc
from weir import (Breakeven, Costs, Orders, Portfolio, Price, Strategy, Weights, ema, from_entry, lag, limit,
                  Time, rolling_max, rolling_min, stop, stop_limit, trail, units, where)

BAR = "15min"
QUARTER = 900_000_000


def panel_bars(n=300, names=("A",), seed=1, start="2024-01-01", freq=BAR):
    """Bars of each name at the same times, as a frame with a column of their instrument."""
    index = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="t")
    frames = [ohlc(T=n, seed=seed + 17 * k)[["open", "high", "low", "close"]].set_axis(index).assign(instrument=i)
              for k, i in enumerate(names)]
    return pd.concat(frames).sort_index(kind="stable")


def venue_strategy(seed, sleeves=None) -> Strategy:
    """A random strategy a broker can trade: every entry type, exits, brackets, trails, both policies."""
    rng = np.random.default_rng(seed)
    fast, slow = int(rng.integers(2, 6)), int(rng.integers(6, 15))
    kind = ["market", "limit", "stop", "stop_limit"][seed % 4]
    policy = "reverse" if kind == "market" and rng.integers(2) else "ignore"
    bracket = ["none", "stop", "target", "both", "trail", "levels"][int(rng.integers(6))]
    use_exit, use_be, frozen = bool(rng.integers(2)) or bracket == "none", bool(rng.integers(2)), bool(rng.integers(2))
    size = float(rng.choice([1.0, 3.0, 100.0, 0.25]))
    costs = Costs(slippage=float(rng.choice([0.0, 0.2])), commission_pct=float(rng.choice([0.0, 0.05])))
    expire = int(rng.integers(1, 5)) if kind != "market" and rng.integers(2) else None

    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        f, s = ema(close, fast), ema(close, slow)
        entry = where((f > s) & (lag(f, 1) <= lag(s, 1)), 1.0, where((f < s) & (lag(f, 1) >= lag(s, 1)), -1.0, 0.0))
        more = {}
        if bracket in ("stop", "both"):
            more["stop"] = from_entry(-0.008)
        if bracket in ("target", "both"):
            more["target"] = from_entry(0.012)
        if bracket == "trail":
            more["stop"] = trail(from_entry(0.01))
        if bracket == "levels":
            more["stop"], more["target"] = rolling_min(low, slow), rolling_max(high, slow) * 1.01
        if use_be and bracket in ("stop", "both"):
            more["breakeven"] = Breakeven(from_entry(0.004), moves="stop")
        if use_exit:
            more["exit"] = abs(close - s) / close > 0.006
        if kind == "limit":
            more["entry_type"] = limit(close * (1.0 - entry * 0.002))
        elif kind == "stop":
            more["entry_type"] = stop(close * (1.0 + entry * 0.002))
        elif kind == "stop_limit":
            more["entry_type"] = stop_limit(close * (1.0 + entry * 0.002), close * (1.0 + entry * 0.003))
        if expire is not None:
            more["expire"] = expire
        return Orders(entry=entry, when_in_position=policy, frozen=frozen, **more)
    return Strategy(rules, f"venue{seed}", size=units(size), costs=costs, capital=100_000.0, sleeves=sleeves)


def venue_portfolio(seed) -> Portfolio:
    rng = np.random.default_rng(seed)
    span, every, long_only = int(rng.integers(3, 12)), int(rng.integers(1, 9)), bool(rng.integers(2))
    lot = [None, 1.0, 0.01][int(rng.integers(3))]

    def rules(t: Time, open: Price, close: Price) -> Weights:
        m = close / ema(close, span) - 1.0
        due = weir.hour(t, "UTC") % every == 0.0
        return Weights(where(m > 0.0, 0.3, -0.1 if not long_only else 0.0), rebalance=due,
                       **({} if lot is None else {"lot": lot}))
    return Portfolio(rules, f"book{seed}", capital=100_000.0, long_only=long_only, cash_buffer=0.05,
                     costs=Costs(slippage=0.1))


def cells(path, version=None):
    with open(path, encoding="utf-8", newline="") as f:
        if version is not None:
            assert f.readline() == version + "\n", path
        return list(csv.DictReader(f))


def steps_of(run_dir, kind=None) -> list:
    rows = [r for p in sorted(glob.glob(os.path.join(run_dir, "steps", "*.csv"))) for r in cells(p)]
    return [r for r in rows if kind is None or r["kind"] == kind]


def fills_of(run_dir, kind="fill") -> list:
    return [r for r in cells(os.path.join(run_dir, "fills.csv"), "# weir-fills 1") if kind is None or r["kind"] == kind]


def events_of(run_dir, *kinds) -> list:
    return [e for e in cells(os.path.join(run_dir, "events.csv")) if not kinds or e["event"] in kinds]


def base(oid) -> str:
    return oid.partition(".")[0]


def by_order(rows) -> dict:
    """``{(base id, side): [quantity, {prices}, instrument]}``: exact sums."""
    out = defaultdict(lambda: [Decimal(0), set(), None])
    for r in rows:
        x = out[base(r.get("order_id") or r["id"]), r["side"]]
        x[0] += Decimal(r["qty"])
        x[1].add(float(r["price"]))
        x[2] = r["instrument"]
    return dict(out)


def book_of(run_dir) -> dict:
    """Each instrument's units by the record alone: every execution once, of the orders the run says it sent."""
    sent = {json.loads(e["detail"])["id"] for e in events_of(run_dir, "sent")}
    out = defaultdict(Decimal)
    seen = set()
    for r in fills_of(run_dir):
        assert r["exec_id"] not in seen, r
        seen.add(r["exec_id"])
        if r["order_id"] in sent:
            out[r["instrument"]] += Decimal(r["qty"]) * (1 if r["side"] == "buy" else -1)
    return {i: q for i, q in out.items() if q}
