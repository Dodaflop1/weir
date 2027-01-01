"""Digests of strategies with constant sizes, for design 0036 phase 3's
compatibility check (tests/test_sizing.py, ``Compatibility``).

A program that doesn't use phase 3 of design 0036 (a size series, ``size_at=``,
``lot=``) must keep its exact IR version, text, fingerprint, outputs, trades
and snapshots (0036 §7, 0022 D14). ``digests()`` uses only what existed before
phase 3, so the same code runs on the old and the new version.
``tests/fixtures/sizing_compat.json`` holds the result on main before phase 3
(``9557bd8``), generated once, never regenerated:

    git worktree add /tmp/before 9557bd8
    cp tests/sizing_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/sizing_compat.py > sizing_compat.json

The older fixtures (``trade_management_compat.json``, ``account_rules_compat.json``,
...) still check the programs they hold. The cases here are the ones phase 3
could disturb: each of the five sizing rules with a constant (and a point
value), over market, limit, stop and stop-limit entries, both policies, with
capacity, margin, financing, percent costs, cost series, fill-bar brackets,
trails, account rules, splits and a futures chain; off and on a tick grid, on
single instruments and on panels with sleeves.

Data are integer random walks over 1024 (``two_exits_compat.bars``), so the
digests are the same bits on every machine.

**Recorded again when main (``75d596f``) was merged,** before this phase's release: main's fixes change the snapshots of
strategies that apply splits, and `rule_level` on a trading day's last bar with a position held (design 0042, "the
account stop after a day's last bar"). Every digest is main's own, from this file run on that commit.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Time, Volume, WeirWarning, adjusted,  # noqa: E402
                  as_float, contracts, ema, from_entry, lag, limit, notional, percent_of_equity, risk, stop, stop_limit,
                  trail, units, where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from capacity_compat import _snapshot, _volume  # noqa: E402
from two_exits_compat import _sha, _trades, bars, panel_bars  # noqa: E402

BLOCKS = ("plain", "capacity", "margin", "financing", "percent", "series", "management", "account", "split")


def _strategy(seed, sleeves=None, tick=None):
    block = BLOCKS[seed % len(BLOCKS)]
    P = Price if tick is None else Price(tick=tick)
    entry = ["market", "stop", "limit", "market", "stop_limit"][seed // 2 % 5]
    reverse = entry == "market" and seed % 4 == 0
    size = [units(30), contracts(3, point_value=2.0), notional(9_000), percent_of_equity(80), risk(60.0)][seed % 5]

    def orders(open, high, low, close, spread):
        side = where(ema(close, 3 + seed % 4) > ema(close, 9 + seed % 5), 1.0, -1.0 if seed % 3 else 0.0)
        hi, lo, cl = (high, low, close) if tick is None else (as_float(high), as_float(low), as_float(close))
        kw = {}
        if entry == "stop":
            kw.update(entry_type=stop(where(side > 0.0, hi, lo) * (1.0 + side * 0.001)), expire=2)
        elif entry == "limit":
            kw["entry_type"] = limit(cl * (1.0 - side * 0.002))
        elif entry == "stop_limit":
            level = where(side > 0.0, hi, lo)
            kw["entry_type"] = stop_limit(level, level * (1.0 + side * 0.003))
        if block == "management":
            kw["exits_on_fill_bar"] = True
        if block == "series":
            kw["costs"] = Costs(slippage=spread, commission_pct=0.02)
        return Orders(entry=side, stop=trail(from_entry(0.012)) if block == "management" and seed % 2
                      else from_entry(-0.01), target=from_entry(0.02), frozen=bool(seed % 2),
                      when_in_position="reverse" if reverse else "ignore",
                      exit=close < lag(close, 5) if seed % 3 == 1 else None,
                      exit_on_close=open < lag(close, 1) * 0.997 if seed % 4 == 2 else None, **kw)

    def rules(open: P, high: P, low: P, close: P, spread: Price) -> Orders:
        return orders(open, high, low, close, spread)

    def rules_v(open: P, high: P, low: P, close: P, spread: Price, volume: Volume) -> Orders:
        return orders(open, high, low, close, spread)

    slip = {"slippage_ticks": 1} if tick else {"slippage": 0.01}
    kw = {"costs": Costs(commission_pct=0.03, commission_per_unit=0.002, **slip)}
    if block == "capacity":
        kw["capacity"] = Capacity(0.2, impact=0.01)
    elif block == "margin":
        kw["margin"] = Margin(0.3, 0.2, 0.5)
    elif block == "financing":
        kw.update(borrow_pct=4.0, cash_pct=5.0)
    elif block == "percent":
        kw["costs"] = Costs(commission_pct=0.03, slippage_pct=0.02, half_spread_pct=0.01)
    elif block == "series":
        kw.pop("costs")
    elif block == "account" and sleeves is None:
        kw.update(account_rules=AccountRules(daily_loss=DailyLoss(400.0), max_contracts=20, max_trades_per_day=6,
                                             calendar="24/7"), bar="1h")
    elif block == "split":
        kw["splits"] = True
    return Strategy(rules_v if block == "capacity" else rules, f"sized{seed}", size=size,
                    capital=20_000.0 * (sleeves or 1), sleeves=sleeves, **kw)


def _columns(df, seed, block):
    rng = np.random.default_rng(seed)
    df = df.assign(spread=rng.integers(1, 40, len(df)) / 1024.0)
    if block == "capacity":
        df = _volume(df, seed + 1)
        df["volume"] = df["volume"] // 4
    if block == "split":
        df = df.assign(_split=np.where(rng.random(len(df)) < 0.02, rng.choice([2.0, 0.5, 4.0], len(df)), 1.0))
    return df


def cases():
    out = []
    for seed in range(45):
        tick = [None, 0.25, None, 1.0][seed % 4]
        df = bars(300, 41_000 + seed, nan_rate=0.01 * (seed % 3 == 0), tick=tick)
        df = df.set_axis(pd.date_range("2024-03-01", periods=len(df), freq="1h", tz="UTC"))
        df = _columns(df, 41_100 + seed, BLOCKS[seed % len(BLOCKS)])
        out.append((f"sized{seed}", _strategy(seed, tick=tick), df))
    for seed in range(9):
        df = panel_bars(41_300 + seed)
        df = _columns(df, 41_400 + seed, BLOCKS[seed % len(BLOCKS)])
        out.append((f"sized_panel{seed}", _strategy(seed, df.index.get_level_values("inst").nunique()), df))
    return out


def futures_cases():
    """A futures chain with each sizing rule: sizes are whole contracts (design 0038, D7)."""
    import weir.futures as wf
    from futures_roll_compat import CME, chain

    ch = chain(71_000, 800)
    fut = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME)
    P = Price(tick=0.25)

    def rules(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        up = adjusted(close) > lag(adjusted(close), 6)
        return Orders(entry=where(up, 1.0, -1.0), stop=from_entry(-0.01), target=from_entry(0.02))

    for k, size in enumerate((contracts(2), notional(900_000), percent_of_equity(110), risk(9_000.0))):
        yield f"sized_futures{k}", Strategy(rules, f"fsized{k}", size=size, capital=1_000_000, futures=fut,
                                            costs=Costs(commission_per_unit=2.0, slippage_ticks=1)), ch


# The file format's numbers of design 0036 when these fixtures were recorded, before it was merged. Only a text's first
# line has the number, so the recorded hashes still say that nothing else of it changed.
PROVISIONAL = {29: 30, 30: 31, 31: 32}


def _recorded(text: str) -> str:
    """``text`` with the file format's number it was recorded with."""
    head, rest = text.split("\n", 1)
    n = int(head.removeprefix("weir-ir "))
    return f"weir-ir {PROVISIONAL.get(n, n)}\n{rest}"


def _digest(s, df, engines, single) -> dict:
    saved = "".join(line for line in s.saved_ir().splitlines(True) if not line.startswith("writer "))
    saved = _recorded(saved)
    try:
        text = _sha(_recorded(s.ir.to_text()))
    except ValueError:
        text = None
    d = {"saved": _sha(saved), "text": text, "version": saved.split("\n", 1)[0],
         "fingerprint": f"{s._program(None).fingerprint:016x}"}
    for engine in engines:
        res = s.backtest(df, engine=engine)
        d[f"bars_{engine}"] = _sha(res.bars.to_numpy(dtype=float))
        d[f"trades_{engine}"] = _trades(res.trades)
        if single:
            d[f"snapshot_{engine}"] = _snapshot(s, df, engine)
    return d


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            out[name] = _digest(s, df, engines, not name.startswith("sized_panel"))
        for name, s, ch in futures_cases():
            out[name] = _digest(s, ch, engines, False)
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
