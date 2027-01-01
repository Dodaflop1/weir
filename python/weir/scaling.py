"""Several entries in one position, and exits in parts (design 0036, phase 5): ``Orders(pyramiding=)``, ``part()`` and
``leg()``, the broker block they compile to, and the tables of a strategy that uses them.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import engine_py
from .diagnostics import Diagnostic
from .expr import Expr, report
from .units import Bool, Price, Ratio

MAX_PYRAMIDING, MAX_LEGS = engine_py.MAX_PYRAMIDING, engine_py.MAX_LEGS


@dataclass(frozen=True)
class Part:
    """An exit of a fraction of the position (see ``part``)."""
    fraction: object


@dataclass(frozen=True)
class Leg:
    """One target of several (see ``leg``)."""
    level: object
    fraction: object = None


def part(x) -> Part:
    """``Orders(exit=part(x))``: close the fraction ``x`` of the position at
    the next open (design 0036, D14). ``x`` is a ``Ratio`` series read at each
    close: 0 or NaN closes nothing, 1 or more everything, and 0.5 half of what
    is held then (not half of what was first bought). With ``lot=`` the
    quantity is rounded toward zero to whole lots, and 0 lots close nothing.
    The stop and the target keep acting on the rest."""
    return Part(x)


def leg(level, fraction=None) -> Leg:
    """``Orders(target=[leg(level, x), leg(level)])``: take profit in up to
    3 pieces (design 0036, D14). Each leg is a target of its own, a price or
    ``from_entry(r)``, that closes the fraction ``x`` of the position when it
    is reached; the last leg closes what is left and takes no fraction (or 1.0).
    The quantities are fixed when the position opens, and again when it adds,
    rounded toward zero to the lot; a leg that rounds to 0 is merged into the
    next one (W0956). Each leg fills once. The stop closes whatever is left."""
    return Leg(level, fraction)


def _bad(msg, label, hint) -> None:
    report(Diagnostic("W0232", msg, None, label, [hint]))


def _constant(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _fraction(x, what) -> bool:
    if x is None or isinstance(x, (bool, np.bool_)):
        _bad(f"{what} has {'no fraction' if x is None else f'the fraction {bool(x)}'}", what,
             "the fraction is how much of the position to close, a number or a `Ratio` series: `0.5` is half; for a "
             "condition, `where(condition, 0.5, 0.0)`, or `exit=condition` to close everything (design 0036, D14)")
        return False
    if _constant(x) and not 0.0 < x <= 1.0:
        _bad(f"{what} has the fraction {x!r}", what, "a constant fraction of the position is above 0 and at most 1: "
             "`0.5` is half (design 0036, D14)")
        return False
    return True


def uses(o) -> bool:
    """Whether these ``Orders`` add to a position or close it in parts."""
    return (isinstance(o.exit, Part) or (isinstance(o.target, (list, tuple)) and len(o.target) > 1)
            or not (_constant(o.pyramiding) and o.pyramiding == 1))


def check(strategy, o) -> bool:
    """The options' ranges and the combinations refused (D16); False after a report."""
    n = o.pyramiding
    if not (_constant(n) and float(n).is_integer() and 1 <= n <= MAX_PYRAMIDING):
        _bad(f"pyramiding={n!r} is out of range", "pyramiding",
             "`pyramiding` is the most entries one position takes, a whole constant from 1 (no adds, the default) to "
             "16 (design 0036, D13)")
        return False
    if isinstance(o.exit, Part) and not _fraction(o.exit.fraction, "part()"):
        return False
    if isinstance(o.target, (list, tuple)):
        legs = o.target
        if not 1 <= len(legs) <= MAX_LEGS:
            _bad(f"`target=` has {len(legs)} legs", "target", "a list of targets has 1 to 3 legs (design 0036, D14)")
            return False
        for i, x in enumerate(legs):
            if not isinstance(x, Leg):
                report(Diagnostic("W0405", f"`target=` is a list, but its item {i + 1} is `{type(x).__name__}`", None,
                                  "target", ["write each target of a list as `leg(level, fraction)`, and the last as `leg(level)`"]))
                return False
            if x.level is None or (i < len(legs) - 1 and x.fraction is None):
                missing = "level" if x.level is None else "fraction"
                report(Diagnostic("W0405", f"leg {i + 1} of `target=` has no {missing}", None, "target",
                                  ["every leg has a level, and every leg but the last the fraction of the position it "
                                   "closes: `target=[leg(from_entry(0.02), 0.5), leg(from_entry(0.04))]`"]))
                return False
            if i < len(legs) - 1 and not _fraction(x.fraction, "leg()"):
                return False
        last = legs[-1].fraction
        if last is not None and not (_constant(last) and last == 1.0):  # 1.0: all of what is left, as it does
            _bad("the last leg of `target=` has a fraction" if len(legs) > 1 else "the only leg of `target=` has a "
                 "fraction", "target", "the last leg closes whatever is left, so it takes no fraction: write "
                 "`leg(level)`. To keep some of the position past the last target, there is only the stop and `exit=` "
                 "(design 0036, D14)")
            return False
    if not uses(o):
        return True
    for given, what in ((strategy.capacity, "capacity="), (strategy.margin, "margin=")):
        if given is not None:
            why = ("a leg that volume fills only in part would need a rule of its own" if what == "capacity=" else
                   "the initial margin is checked on an account without a position")
            report(Diagnostic("W0405", f"`pyramiding=`, `part()` and several target legs are not supported with "
                                       f"`{what}`", None, "scaling", [f"{why} (design 0036, D16)", f"drop `{what}`"]))
            return False
    b = o.breakeven
    pins = b is not None and getattr(b, "moves", "target") == "target"
    if pins and isinstance(o.target, (list, tuple)) and len(o.target) > 1:
        report(Diagnostic("W0405", "`breakeven=level` moves the target to the entry price, and there are several "
                                   "targets", None, "breakeven",
                          ["use `Breakeven(trigger, moves=\"stop\")`, which moves the stop and leaves the legs alone "
                           "(design 0036, D8 and D14)"]))
        return False
    return True


def block(strategy, o, price) -> tuple | None:
    """(the block's params, its args) for ``Orders`` that use it (``uses``); None after a report."""
    nan = Expr("const", (), (math.nan,), Price, None)
    none = Expr("const", (), (math.nan,), Ratio, None)
    legs = list(o.target) if isinstance(o.target, (list, tuple)) else [None]
    modes, levels, fractions = [0.0, 0.0], [nan, nan], [none, none]
    for i, x in enumerate(legs[1:]):
        modes[i], levels[i] = strategy._level(x.level, "leg()", price)
    for i, x in enumerate(legs[:-1]):
        fractions[i] = strategy._series(x.fraction, "the fraction of leg()", Ratio, math.nan)
    if any(x is None for x in levels + fractions):
        return None
    return ((float(o.pyramiding), float(isinstance(o.exit, Part)), float(len(legs)), *modes), (*fractions, *levels))


def exit_series(strategy, o):
    """The broker's exit arg: a ``Bool`` series, or ``part()``'s fraction. None after a report."""
    if isinstance(o.exit, Part):
        return strategy._series(o.exit.fraction, "the fraction of part()", Ratio, 0.0)
    return strategy._series(o.exit, "exit", Bool, 0.0)


# --- the fills of a scaling strategy's bars -----------------------------------------------------------------------
@dataclass(frozen=True)
class Fill:
    """One fill: its bar, its place among the bar's exits (-1 for the entry), its price, exit reason (0 for an entry),
    P&L (NaN for an entry), signed units, adverse move per unit (NaN without a cost bit) and target leg (0: none)."""
    bar: int
    slot: int
    price: float
    reason: float
    pnl: float
    qty: float
    adverse: float = math.nan
    leg: int = 0


def max_entries(ir) -> int:
    """``pyramiding=`` of a program's strategy."""
    params = next(n for n in ir.nodes if n.op == "broker").params
    return int(params[engine_py.broker_blocks(params)[engine_py.FLAG_SCALING][0]])


def slot_names(i) -> tuple:
    """The columns of exit slot ``i`` (0 the first): price, reason, P&L, units, adverse move."""
    k = "" if i == 0 else str(i + 1)
    return f"exit{k}_price", f"exit{k}_reason", "trade_pnl" if i == 0 else f"exit{k}_pnl", f"exit{k}_qty", \
        f"exit{k}_adverse"


def slot_count(names) -> int:
    """How many exit slots a broker with these outputs has."""
    return sum(slot_names(i)[0] in names for i in range(MAX_LEGS + 1))


def is_scaled(columns) -> bool:
    """Whether these column names are a scaling broker's."""
    return "entry_after" in columns


def bar_fills(v, t=0) -> list:
    """One bar's fills in time order, ``v`` its values by column name."""
    out = []
    for i in range(MAX_LEGS + 1):
        names = slot_names(i)
        if names[0] in v and not math.isnan(v[names[0]]):
            out.append(Fill(t, i, *(float(v[n]) for n in names[:4]), float(v.get(names[4], math.nan)),
                            int(v.get(names[1].replace("reason", "leg"), 0.0))))
    if not math.isnan(v["entry_price"]):
        e = Fill(t, -1, float(v["entry_price"]), 0.0, math.nan, float(v["entry_qty"]),
                 float(v.get("entry_adverse", math.nan)))
        out.insert(int(v["entry_after"]), e)
    return out


def all_fills(col, names) -> list:
    """Every fill of one instrument's bars, in time order. ``col(name)``: a column's values; ``names``: the columns."""
    prices = [slot_names(i)[0] for i in range(MAX_LEGS + 1) if slot_names(i)[0] in names]
    used = ["entry_price", "entry_qty", "entry_after"] + (["entry_adverse"] if "entry_adverse" in names else [])
    for i in range(len(prices)):
        used += [n for n in slot_names(i) if n in names]
    cols = {n: np.asarray(col(n), dtype=float) for n in used}
    hit = ~np.isnan(cols["entry_price"])
    for n in prices:
        hit |= ~np.isnan(cols[n])
    out = []
    for t in np.flatnonzero(hit):
        out += bar_fills({n: x[t] for n, x in cols.items()}, int(t))
    return out


def positions(fills, split=None, held=None) -> tuple:
    """(closed, open): each position from flat to flat as ``{"fills", "left", "ratio", "at"}``, ``left`` its units after
    its fills in the shares of bar ``at`` and ``ratio`` the product of the splits it was held across. ``held``: the
    units held before the first bar, a position entered on bar ``orders.BEFORE``."""
    from .orders import BEFORE, held_ratio, held_units
    closed, cur = [], None
    if held is not None:
        cur = {"fills": [], "left": held, "at": BEFORE, "ratio": 1.0, "entry_bar": BEFORE}
    for f in fills:
        if cur is None:
            if f.slot >= 0:
                continue
            cur = {"fills": [], "left": 0.0, "at": f.bar, "ratio": 1.0, "entry_bar": f.bar}
        if split is not None and f.bar > cur["at"]:
            cur["left"] = held_units(cur["left"], split, cur["at"], f.bar)
            cur["ratio"], cur["at"] = cur["ratio"] * held_ratio(split, cur["at"], f.bar), f.bar
        cur["fills"].append(f)
        # the broker's own additions, in its order: the fill that closes the position leaves exactly 0
        cur["left"] = cur["left"] + f.qty
        if f.slot >= 0 and cur["left"] == 0.0:
            closed.append(cur)
            cur = None
    return closed, cur


def trade_numbers(fills, split=None) -> np.ndarray:
    """Each fill's trade, numbered from 0 by its first entry; -1 for an exit of a position held before the bars."""
    from .orders import held_units
    out, k, left, at = [], -1, 0.0, 0
    for f in fills:
        if left == 0.0:
            if f.slot >= 0:
                out.append(-1)
                continue
            k += 1
        else:
            left = held_units(left, split, at, f.bar)
        out.append(k)
        left, at = left + f.qty, f.bar
    return np.array(out, dtype=np.int64)


def _mean(fills) -> float:
    if len(fills) == 1:
        return fills[0].price
    num = den = 0.0
    for f in fills:
        num, den = num + abs(f.qty) * f.price, den + abs(f.qty)
    return num / den


def trade_table(col, names, at=None, split=None) -> tuple:
    """``orders.trades_from_bars`` for a scaling strategy: one row per position, flat to flat, with ``entries`` and
    ``exit_fills``, how many fills it had each way. ``qty`` is the units bought in all, ``entry_price`` and
    ``exit_price`` the averages of the fills weighted by their units, ``reason`` the first exit's."""
    import pandas as pd

    from .orders import EXIT_REASONS, held_ratio, held_units
    closed, cur = positions(all_fills(col, names), split)

    def row(p):
        ins, outs = [f for f in p["fills"] if f.slot < 0], [f for f in p["fills"] if f.slot >= 0]
        qty = 0.0
        for f in ins:
            qty = qty + abs(f.qty)
        return {"entry_bar": ins[0].bar, "side": 1 if ins[0].qty > 0 else -1, "qty": qty, "entry_price": _mean(ins),
                "entries": len(ins), "exit_fills": len(outs)}, outs
    rows = []
    for p in closed:
        r, outs = row(p)
        pnl = 0.0
        for f in outs:
            pnl = pnl + f.pnl
        rows.append({**r, "exit_bar": outs[-1].bar, "exit_price": _mean(outs), "pnl": pnl if len(outs) > 1 else
                     outs[0].pnl, "reason": EXIT_REASONS.get(outs[0].reason, "?"), "ratio": p["ratio"]})

    def values(k, dtype):
        return np.array([r[k] for r in rows], dtype=dtype)
    df = pd.DataFrame({"entry_bar": values("entry_bar", np.int64), "exit_bar": values("exit_bar", np.int64),
                       "side": values("side", np.int64), "qty": values("qty", float),
                       "entry_price": values("entry_price", float), "exit_price": values("exit_price", float),
                       "reason": values("reason", object), "pnl": values("pnl", float),
                       "entries": values("entries", np.int64), "exit_fills": values("exit_fills", np.int64)})
    if split is not None:
        df["split_ratio"] = values("ratio", float)
    if at is not None and len(df):
        df.insert(1, "entry_time", at(df["entry_bar"].to_numpy()))
        df.insert(3, "exit_time", at(df["exit_bar"].to_numpy()))
    open_trade = None
    if cur is not None:
        open_trade = {**row(cur)[0], "remaining": abs(cur["left"])}
        if split is not None:
            n = len(split) - 1
            open_trade["split_ratio"] = cur["ratio"] * held_ratio(split, cur["at"], n)
            open_trade["remaining"] = abs(held_units(cur["left"], split, cur["at"], n))
    return df, open_trade


def closed_positions(col, names, group=None, split=None) -> tuple:
    """(entry rows, exit rows, P&Ls) of the closed trades, as ``trade_table`` lists them; ``group`` keeps instruments
    apart (rows of one instrument are contiguous and in time order)."""
    fills = all_fills(col, names)
    cuts = [0] + [i for i in range(1, len(fills))
                  if group is not None and group[fills[i].bar] != group[fills[i - 1].bar]]
    rows = []
    for a, b in zip(cuts, cuts[1:] + [len(fills)]):
        for p in positions(fills[a:b], split)[0]:
            outs = [f for f in p["fills"] if f.slot >= 0]
            pnl = 0.0
            for f in outs:
                pnl = pnl + f.pnl
            rows.append((p["entry_bar"], outs[-1].bar, pnl if len(outs) > 1 else outs[0].pnl))
    e, x, pnl = zip(*rows) if rows else ((), (), ())
    return np.array(e, dtype=np.int64), np.array(x, dtype=np.int64), np.array(pnl, dtype=float)


def carried_exit(col, names, units, split=None):
    """``orders.carried_exit``: how a position held before the bars ended on them, or None while it is held."""
    from .orders import BEFORE, EXIT_REASONS
    closed, _ = positions(all_fills(col, names), split, held=units)
    if not closed or closed[0]["entry_bar"] != BEFORE:
        return None
    outs = [f for f in closed[0]["fills"] if f.slot >= 0]
    return {"exit_bar": int(outs[-1].bar), "exit_price": _mean(outs), "reason": EXIT_REASONS.get(outs[0].reason, "?")}


def by_entry(col, names, params, at=None, split=None):
    """``Result.trades_by_entry``: each exit's units matched to the entries first in, first out, as TradingView lists
    trades (``close_entries_rule="FIFO"``). A row per matched piece: its P&L is the price difference on those units
    less their share of each fill's commission. The pieces' P&Ls sum to the trade's, but for its financing, rolls
    and cash dividends, to rounding."""
    import pandas as pd

    from .orders import EXIT_REASONS, held_units
    c = engine_py.broker_costs(params)
    pv = c["pv"]

    def commission(q, px):
        return ((abs(q) * pv) * abs(px)) * c["rate"] + abs(q) * c["unit"] + c["order"]
    rows = []
    for k, p in enumerate(positions(all_fills(col, names), split)[0]):
        queue, side = [], 1.0 if p["fills"][0].qty > 0 else -1.0
        for f in p["fills"]:
            if f.slot < 0:
                queue.append([f, abs(f.qty), f.bar])
                continue
            left, last = abs(f.qty), f is p["fills"][-1]
            for lot in queue:
                lot[1], lot[2] = held_units(lot[1], split, lot[2], f.bar), f.bar
            while queue and (left > 0.0 or last):
                e, held, _ = queue[0]
                q = held if last else min(held, left)
                # units left after rounding are not a piece of their own
                whole = held - q <= engine_py.CRUMB * held
                q = held if whole else q
                ratio = held_units(1.0, split, e.bar, f.bar)
                entered = q / ratio
                gross = side * (q * pv) * (f.price - e.price / ratio)
                paid = (commission(e.qty, e.price) * (entered / abs(e.qty))
                        + commission(f.qty, f.price) * (q / abs(f.qty)))
                rows.append((k, e.bar, f.bar, int(side), entered, e.price, f.price, EXIT_REASONS.get(f.reason, "?"),
                             gross - paid))
                left = max(left - q, 0.0)
                if whole:
                    queue.pop(0)
                else:
                    queue[0][1] = held - q
                if left <= engine_py.CRUMB * abs(f.qty) and not last:
                    break
    cols = ("trade", "entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "reason", "pnl")
    ints = {"trade", "entry_bar", "exit_bar", "side"}
    df = pd.DataFrame({n: np.array([r[i] for r in rows], dtype=np.int64 if n in ints else object if n == "reason"
                                   else float) for i, n in enumerate(cols)})
    if at is not None and len(df):
        df.insert(2, "entry_time", at(df["entry_bar"].to_numpy()))
        df.insert(4, "exit_time", at(df["exit_bar"].to_numpy()))
    return df


# --- live ---------------------------------------------------------------------------------------------------------
def step_fills(v, adverse=False) -> list:
    """``orders.fills`` for a scaling strategy: the bar's fills in time order, each with its signed ``qty``."""
    from .orders import EXIT_REASONS
    out = []
    fills = bar_fills(v)
    held = v["position"] - sum(f.qty for f in fills)  # before the bar; what is held at each fill, to rounding
    for f in fills:
        add = f.slot < 0 and abs(held) > 1e-9 * abs(f.qty)
        held += f.qty
        d = ({"kind": "add" if add else "entry", "price": f.price, "qty": f.qty} if f.slot < 0 else
             {"kind": EXIT_REASONS.get(f.reason, "?"), "price": f.price, "pnl": f.pnl, "qty": f.qty})
        if adverse:
            d["adverse"] = f.adverse
        if f.leg:
            d["leg"] = f.leg
        out.append(d)
    return out


def legs(v, held) -> list:
    """The target legs with something to sell of ``held``, the position less a part that closes first, as (their number
    from 1, level, units). The columns count from the position, the nearest leg first, and so does this."""
    side = 1.0 if v["position"] > 0.0 else -1.0
    out = []
    for i, level in enumerate(("target", "target2", "target3")):
        qty = f"{level}_qty"
        if qty in v and not math.isnan(v[qty]) and not math.isnan(v[level]):
            out.append((side * v[level], i + 1, v[level], v[qty]))
    kept = []
    for _, i, level, qty in sorted(out):
        qty = min(qty, held)
        held -= qty
        if qty > engine_py.CRUMB * abs(v["position"]):  # less is a float's dust, which the leg before took along
            kept.append((i, level, qty))
    return sorted(kept)


def flat_time(v) -> bool:
    """Whether one of the bar's exits is the account rules' flat-by flatten."""
    return any(v.get(slot_names(i)[1]) == engine_py.FLAT_TIME for i in range(MAX_LEGS + 1))


def warn_merged(strategy, bars, stacklevel=3) -> None:
    """W0956 once per backtest: entries (or adds) with a leg of 0 units, merged into the next, the count and the
    first bar."""
    hit = np.flatnonzero(bars["leg_merged"].to_numpy(dtype=float) != 0.0)
    if not len(hit):
        return
    index = bars.index
    first = index[hit[0]] if index is not None and type(index).__name__ != "RangeIndex" else int(hit[0])
    say_merged(strategy, len(hit), first, stacklevel + 1)


def say_merged(strategy, count, first, stacklevel) -> None:
    """``warn_merged`` from the number of entries and the first one's bar."""
    import warnings

    from .diagnostics import WeirWarning
    warnings.warn(f"W0956: `{strategy.name}` had {count} entr{'y' if count == 1 else 'ies'} (the first at "
                  f"{first}) with a target leg of 0 units: its fraction rounded to 0 lots, or was NaN, zero or "
                  "negative. The leg was merged into the next one (design 0036, D14)",
                  WeirWarning, stacklevel=stacklevel)
