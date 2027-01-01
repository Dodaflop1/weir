"""Trade excursions (LUC-118): for each closed trade, the worst price it reached against the position (the
maximum adverse excursion, MAE) and the best in its favour (the maximum favourable excursion, MFE).

They are results only, computed from the broker's columns, the trade table and the bars the broker read: nothing
here changes a fill, the IR or a fingerprint. The definition is design 0036, §3.5's best and worst since the fill:

- on the fill bar, the extremes of the intrabar polyline open -> E1 -> E2 -> close (§3.4, ``engine_py.tv_path``)
  from the fill point on (``engine_py.path_best`` from the segment ``path_segment`` finds, as the broker's
  ``best_price`` is taken): a fill at the open sees the whole bar, a limit or stop filled inside the bar only the
  path after its level;
- on later bars, the bar's high and low;
- a bar without prices moves nothing;
- for a short, best and worst swap (its MFE is the lowest price, its MAE the highest).

A trade ends at its last exit fill, so its exit bar counts only the path up to that fill (``_held_until``):
nothing for an exit at the open (a market exit, a reversal, a carried rest), the path up to the level for a stop, a
target or a liquidation (the open itself on a gap), the whole path for a market-on-close. While the trade is open
at a close, the running best and worst are exactly §3.5's.

The fill points are the fills' prices before costs, as the broker found them (``orders._raw_price``, from the
levels in force at the last close; a liquidation after an earlier fill on its bar from the level rebuilt as
``orders._Impacts`` rebuilds it), so the excursions are prices before costs and their percents are of the fill
price before costs. 0022 liquidates on the fill bar against both of its extremes, so a liquidation there can fire
on an extreme from before the fill (design 0036, §3.4's last paragraph): the trade then held the path after the
fill and lost at the liquidation's level, which ends its path. R is the distance from the entry price to the stop
the trade had when it filled, priced from the fill (D9): with ``frozen=True`` the level the broker froze, else
the stop read at the last close before the fill. Everything is computed in the broker's units (tick
counts on a grid, so the path's tie rule compares whole ticks) and given back as prices.

A trade held across a split (design 0020) is measured in the shares it was entered in: prices after a split of ``q``
new shares per old count as ``q`` times themselves, and the levels of the last close are rescaled on the split's bar
as the broker rescales them.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

import math

import numpy as np

from . import engine_py, scaling
from .engine_py import path_best, path_segment, tv_path  # the broker's own intrabar path (design 0036, §3.4-§3.5)

def _plain(xs) -> str:
    """Prices as plain numbers, for messages."""
    return "(" + ", ".join(repr(float(x)) for x in xs) + ")"


def _held_until(points, level, past=False) -> tuple:
    """The points of a path held up to an exit at ``level``, that point included: the first point alone when the
    exit is there (at the open, or a gap through a level), else up to the first segment that reaches ``level``.
    ``past``: the exit may lie off the points (a liquidation on its fill bar, which design 0022 checks against
    both of the bar's extremes, so it can fire on one from before the fill: design 0036, §3.4's last paragraph);
    then every point, and the exit price last."""
    if level == points[0]:
        return tuple(points[:1])
    for k in range(len(points) - 1):
        a, b = points[k], points[k + 1]
        if (a <= level <= b) if a <= b else (b <= level <= a):
            return tuple(points[:k + 1]) + (level,)
    if past:
        return tuple(points) + (level,)
    raise ValueError(f"excursions: the path {_plain(points)} never reaches the exit at {float(level)!r}; this is a "
                     "bug in Weir")


LEVELS = ("stop", "target", "entry_limit", "entry_stop", "liq_price")  # ``_raw_price``'s ``lv``, in its order
BEFORE = -1  # the close before the first bar, for a live warmup that continues another
COLUMNS = ("fill_price", "mae", "mfe", "mae_pct", "mfe_pct", "stop_distance", "mae_r", "mfe_r", "mae_bar",
           "mfe_bar")
KEYS = ("instrument", "entry_bar", "entry_time", "exit_bar", "exit_time", "side", "entry_price", "pnl")
ARGS = ("entry", "exit", "stop", "target", "limit", "stop_level")  # the broker's order args ``table`` reads


def _plain_trades(b, col, split) -> tuple:
    """(the closed trades, the bars' fills in time order, the walker) of a strategy with one entry a trade."""
    from . import orders
    walk = [col(k) for k in orders._TRADE_COLUMNS + orders._EXIT_QTY_COLUMNS]
    rolls, first = orders.roll_fills(lambda k: b[k] if k in b else None), None
    if rolls is not None:  # a futures strategy's bars with an exit at the old contract's open, then an entry
        walk[5:8], first = rolls.exit2, rolls.first
    closed, _ = orders.walk_trades(*walk, split=split, first=first)
    events = orders.fill_events(walk[0], walk[1], walk[3], walk[5], walk[8], walk[9], first)
    return closed, events, _Walker


def _scaled_trades(b, split) -> list:
    """The closed positions of a scaling strategy (design 0036, phase 5), with ``orders.walk_trades``' keys."""
    closed, _ = scaling.positions(scaling.all_fills(lambda c: b[c], b), split)
    return [{"entry_bar": p["entry_bar"],
             "fills": [(f.bar, f.price, f.reason, f.pnl, f.qty, f.slot) for f in p["fills"]],
             "adverse": p["fills"][-1].adverse} for p in closed]


def table(b, inputs, strategy, trades, split=None, seed=None, dividend=None):
    """The excursions of one instrument's closed trades, a row per row of ``trades`` (its trade table), with the
    same index: the trade's columns in ``KEYS`` it has, then ``COLUMNS``.

    ``b``: the instrument's bars, column -> array in time order. ``inputs``: what the broker read of the data,
    aligned with ``b`` (``orders._excursion_inputs``): ``ohlc``, the open, high, low and close in its units (tick
    counts on a grid); its order args by name (``ARGS``: the entry, the exit, the stop, the target, the entry's
    limit and stop levels), which give each trade's stop and target at its fill; and ``margin``, with a margin
    series its args ``(initial, maintenance)``, which a liquidation's rebuilt level reads (None: constants or no
    margin). ``split``: each bar's split, for a broker that rescales across them; ``dividend``: its cash dividend per
    share, for one paid them. ``seed``: for a live warmup that
    continues another, the state it started from (``orders._Seed``), which stands for the bars before. Refuses data that clearly isn't the
    result's: a bar it traded that has no prices here, a position's mark at a close that isn't the result's equity,
    or a fill outside its bar's low and high (other differences can't be seen)."""
    params = next(n for n in strategy.ir.nodes if n.op == "broker").params
    if engine_py.broker_worst_fill(params):
        raise ValueError("excursions() isn't defined for the worst fill (design 0026): its prices are a bound, not "
                         "points of the bar's path. Take the excursions of the strategy itself")
    tick = engine_py.broker_costs(params)["tick"]
    o, h, l, c = (np.asarray(x, dtype=float) for x in inputs["ohlc"])
    n = len(o)
    col = (lambda k: np.asarray(b[k], dtype=float) if k in b else np.full(n, math.nan))  # noqa: E731
    if scaling.is_scaled(b):  # design 0036, phase 5
        closed, walker_type = _scaled_trades(b, split), _ScaledWalker
        events = scaling.all_fills(lambda k: b[k], b)
    else:
        closed, events, walker_type = _plain_trades(b, col, split)
    got = [(tr["entry_bar"], tr["fills"][-1][0]) for tr in closed]
    want = list(zip(trades["entry_bar"].to_numpy().tolist(), trades["exit_bar"].to_numpy().tolist()))
    if got != want:
        raise ValueError("excursions: the bars' fills don't make the result's trades; this is a bug in Weir")
    walker = walker_type(params, tick, col, (o, h, l, c), inputs, events, strategy, split, seed, dividend)
    walker.check_marks()
    rows = [walker.trade(tr) for tr in closed]
    # what a trade risked and gained per unit is measured from its (first) entry's fill
    entry = (col("entry_price")[trades["entry_bar"].to_numpy(dtype=np.int64)] if walker_type is _ScaledWalker
             else trades["entry_price"].to_numpy(dtype=float))
    side = trades["side"].to_numpy(dtype=float)
    fill, mae, mfe, stop = (np.array([r[k] for r in rows], dtype=float) for k in range(4))
    distance = np.abs(entry - stop)
    distance[~(distance > 0.0)] = math.nan  # no stop at the fill, or none away from it
    scale = np.abs(fill)
    scale[scale == 0.0] = math.nan
    out = trades[[k for k in KEYS if k in trades.columns]].copy()
    out["fill_price"], out["mae"], out["mfe"] = fill, mae, mfe
    out["mae_pct"] = 100.0 * (side * (mae - fill)) / scale
    out["mfe_pct"] = 100.0 * (side * (mfe - fill)) / scale
    out["stop_distance"] = distance
    out["mae_r"] = (side * (mae - entry)) / distance
    out["mfe_r"] = (side * (mfe - entry)) / distance
    out["mae_bar"] = np.array([r[4] for r in rows], dtype=np.int64)
    out["mfe_bar"] = np.array([r[5] for r in rows], dtype=np.int64)
    return out


class _Rolls:
    """A futures strategy's rolls (design 0038), per bar: ``r`` the factor (NaN: none), ``old_open`` the old
    contract's open in the broker's units, ``expires`` whether the bar's open closes a contract that can't be
    rolled, ``fills`` whether a roll fills there, and ``held`` whether a position was rolled."""

    def __init__(self, columns, roll_old_price):
        self.r, self.old_open, expire = (np.asarray(x, dtype=float) for x in columns)
        self.expires = expire == 1.0
        self.fills = (self.r != 1.0) | ~np.isnan(self.old_open) | (expire == 2.0)  # as ``Broker.step`` reads them
        self.held = ~np.isnan(roll_old_price)

    def ratio(self, t) -> float:
        """What the broker multiplies its levels by on bar ``t``: the factor, or 1 without one."""
        return 1.0 if self.r[t] != self.r[t] else self.r[t]


class _Walker:
    """Walks one instrument's trades over its bars (``table``)."""

    def __init__(self, params, tick, col, ohlc, inputs, events, strategy, split=None, seed=None, dividend=None):
        from . import orders

        self.tick, self.ticked = tick, bool(tick)
        self.split = split if split is not None and (np.asarray(split) != 1.0).any() else None
        self.dividend = dividend if dividend is not None and (np.asarray(dividend) != 0.0).any() else None
        self.col = col
        self.o, self.h, self.l, self.c = ohlc
        self.args = {k: np.asarray(inputs[k], dtype=float) for k in ARGS}
        self.events = events
        self.lv = [col(k) for k in LEVELS]
        self.qty, self.exit_qty, self.exit2_qty = col("entry_qty"), col("exit_qty"), col("exit2_qty")
        self.entry_px, self.exit_px, self.exit2_px = col("entry_price"), col("exit_price"), col("exit2_price")
        self.params, self.margin = params, inputs["margin"]
        self.constants = orders._margin_constants(strategy.ir)
        self.stepped = ~np.isnan(np.vstack(ohlc)).any(axis=0)
        self.br = engine_py.Broker(params, overflow=engine_py._Overflow())  # its level and mark arithmetic
        self.resting = self.br.entry_type != 0.0 or self.br.stop_type != 0.0
        self.worst = self.br.acct and self.br.worst
        broker = next(n for n in strategy.ir.nodes if n.op == "broker")
        self.same_stop = strategy.ir.nodes[broker.args[6]].op == "const"  # every close reads the same stop value
        self.roll = None if inputs.get("roll") is None else _Rolls(inputs["roll"], col("roll_old_price"))
        self.seed = seed
        self.prior = None if seed is None else seed.row()  # the broker's state at the last close before the bars

    def units(self, x):
        """A price from the bars, in the broker's units (``_Impacts.units``)."""
        if not self.ticked or x != x:
            return x
        from fractions import Fraction
        return float(round(Fraction(x) / Fraction(*self.tick)))

    def price(self, x):  # a price across a split can be a fraction of a tick (design 0020)
        return engine_py.count_to_price(x, *self.tick) if self.ticked else x

    def average(self, t):
        """The average price at bar ``t``'s close, in the broker's units."""
        from fractions import Fraction
        from . import orders
        return orders.average_units(self.col("avg_price")[t], Fraction(*self.tick) if self.ticked else None)

    def levels(self, t):
        """The levels in force at bar ``t``'s open, in the broker's units: those of the last close, rescaled by a
        split on the bar."""
        from . import orders

        p = self.prior
        if t > 0:
            lv = [self.units(v[t - 1]) for v in self.lv]
        else:
            lv = [math.nan if p is None else p[k] for k in LEVELS]
        split = self.split is not None and self.split[t] != 1.0
        rolls = self.roll is not None and self.roll.fills[t]
        if (split or rolls) and (t > 0 or p is not None):
            br = engine_py.Broker(self.params, overflow=engine_py._Overflow())
            qty, avg, pend = ((self.col("position")[t - 1], self.average(t - 1), self.col("next_entry")[t - 1])
                              if t > 0 else (p["position"], p["avg_price"], p["next_entry"]))
        if rolls and (t > 0 or p is not None):  # a futures roll at the bar's open (design 0038, §4.1)
            br.qty, br.avg, br.pend = qty, avg, pend
            br.stop, br.target, br.pend_limit, br.pend_trigger = lv[:4]
            br._rescale(self.roll.ratio(t), bool(self.roll.held[t]))
            lv[:4] = br.stop, br.target, br.pend_limit, br.pend_trigger
            if self.br.margin and self.roll.held[t]:
                lv[4] = self._rebuilt_liq(t, [])
        if split and (t > 0 or p is not None):
            lv[:4] = orders.split_levels(br, self.split[t], qty, avg, pend, lv)
        paid = self.dividend is not None and self.dividend[t] != 0.0  # a dividend moves only the liquidation level
        if (split or paid) and (t > 0 or p is not None) and self.br.margin:
            lv[4] = self._rebuilt_liq(t, [])
        return lv

    def _split_arg(self, v, mode, j, e, up, trail=False):
        """A level the rules gave at bar ``j``'s close as the broker applies it on bar ``e``, across the splits
        between (``Broker._split_arg``) and the futures rolls (``Broker._roll_arg``; a trail's distance is kept)."""
        from . import orders
        for q in orders.splits_after(self.split, j, e):
            v = self.br._split_arg(v, mode, q, up)
        if self.roll is not None and not trail:
            for t in np.flatnonzero(self.roll.fills[j + 1:e + 1]) + (j + 1):
                v = self.br._roll_arg(v, mode, self.roll.ratio(t), up)
        return v

    def path(self, t):
        """Bar ``t``'s intrabar path; with account rules' ``path="worst"``, the other order on a bar where it took
        it (design 0037, §3.4: ``rule_ambiguous`` 2)."""
        p = tv_path(self.o[t], self.h[t], self.l[t], self.c[t], self.ticked)
        if self.worst and self.col("rule_ambiguous")[t] == 2.0:
            p = (p[0], p[2], p[1], p[3])
        return p

    def check_marks(self) -> None:
        """The data is the result's: every bar the broker stepped has prices here, and every position's mark at a
        close, ``cash + money_move(position, close)`` in the broker's arithmetic, is the result's equity. A futures
        position closed on a row without prices (an expiry, or an exit where its contract rolls) leaves its cash as
        the equity there."""
        eq, pos, cash, avg = (self.col(k) for k in ("equity", "position", "cash", "avg_price"))
        missing = ~self.stepped & ~np.isnan(eq)
        if self.roll is not None:
            missing &= ~((self.roll.expires | self.roll.fills) & (pos == 0.0) & ~np.isnan(self.exit_px) & (eq == cash))
        missing = np.flatnonzero(missing)
        if len(missing):
            raise ValueError(f"the data doesn't match the result: bar {int(missing[0])} has no prices here, but the "
                             "result traded it")
        w = pos * self.br.pv
        if self.ticked:
            p, q = self.tick
            mark = cash + (w * ((self.c - np.round(avg * q / p)) * p)) / q
            if engine_py.broker_split(self.params) or self.roll is not None:
                # a split or a futures roll, maybe one before these bars (a live warmup's), can leave the average between two ticks; the
                # bars give it as a price, rounded, so the mark is the result's within a few roundings of its terms
                a = avg * q / p
                near = cash + (w * ((self.c - a) * p)) / q
                size = np.abs(cash) + np.abs(eq) + np.abs(w) * (np.abs(self.c) + np.abs(a)) * p / q
                mark = np.where(np.abs(near - eq) <= 16.0 * np.finfo(float).eps * size, eq, mark)
        else:
            mark = cash + w * (self.c - avg)
        bad = np.flatnonzero((pos != 0.0) & self.stepped & ~np.isnan(eq) & (mark != eq))
        if len(bad):
            t = int(bad[0])
            raise ValueError(f"the data doesn't match the result: bar {t}'s close {float(self.price(self.c[t]))!r} "
                             f"marks its position at {float(mark[t])!r}, and the result's equity is {float(eq[t])!r}")

    def check_fill(self, t, raw) -> None:
        if not self.l[t] <= raw <= self.h[t]:
            lo, hi = (float(self.price(x)) for x in (self.l[t], self.h[t]))
            raise ValueError(f"the data doesn't match the result: fill at {float(self.price(raw))!r} outside bar "
                             f"{t}'s low-high ({lo!r}-{hi!r})")

    def trade(self, tr) -> tuple:
        """(the fill price before costs, MAE, MFE, the stop at the decision, the bar of the MAE, of the MFE),
        prices (NaN for no stop)."""
        from . import orders

        e, last = tr["entry_bar"], tr["fills"][-1]
        x, slot, why = last[0], last[5], last[2]
        side = 1.0 if self.qty[e] > 0.0 else -1.0
        fill = raw = orders._raw_price(1, math.nan, side, self.o[e], self.c[e], self.levels(e))
        if self.stepped[e]:
            self.check_fill(e, raw)
        if last[1] == math.inf:  # an exit no column shows (``orders.roll_fills``): how far the trade went isn't known
            return self.price(fill), math.nan, math.nan, self.price(self._decision_stop(e, side, fill)), e, e
        path = self.path(e) if self.stepped[e] else (raw,) * 4  # else a reversal at a roll with no other price
        seg = path_segment(path, raw)  # 0 for a fill at the open: the whole bar
        if x == e:  # an exit on the fill bar: the path from the fill, up to the exit
            path, seg = self._until((raw,) + path[seg + 1:], x, slot, why, side), 0
        # each part's (highest, its bar, lowest, its bar), in time order: the fill bar, the bars between, the exit bar
        parts = [(path_best(1.0, path, seg, raw), e, path_best(-1.0, path, seg, raw), e)]
        # what one share entered is on each bar from `e` to `x` (design 0020): prices there are put back into its own
        held_as = None if self.split is None else np.cumprod(np.r_[1.0, self.split[e + 1:x + 1]])
        if self.roll is not None and x > e and self.roll.fills[e + 1:x + 1].any():
            parts += self._across_rolls(e, x, slot, why, side, held_as)
            return self._extremes(parts, e, side, fill)
        stepped = np.flatnonzero(self.stepped[e + 1:x]) + (e + 1)
        if len(stepped):
            hs, ls = self.h[stepped], self.l[stepped]
            if held_as is not None:
                hs, ls = hs * held_as[stepped - e], ls * held_as[stepped - e]
            i, j = int(np.argmax(hs)), int(np.argmin(ls))  # the first bar of each extreme
            parts.append((hs[i], int(stepped[i]), ls[j], int(stepped[j])))
        if x > e:
            expired = self._expiry(x) if why == engine_py.EXPIRY else None
            held = (expired,) if expired is not None else self._until(self.path(x), x, slot, why, side)
            k = 1.0 if held_as is None else held_as[-1]
            parts.append((path_best(1.0, held, 0, held[0]) * k, x, path_best(-1.0, held, 0, held[0]) * k, x))
        return self._extremes(parts, e, side, fill)

    def _extremes(self, parts, e, side, fill) -> tuple:
        """What ``trade`` returns, from the trade's parts in time order: each (highest, its bar, lowest, its bar)."""
        hi, hi_bar, lo, lo_bar = parts[0]
        for p_hi, p_hi_bar, p_lo, p_lo_bar in parts[1:]:  # a later part counts only where it goes strictly beyond
            if p_hi > hi:
                hi, hi_bar = p_hi, p_hi_bar
            if p_lo < lo:
                lo, lo_bar = p_lo, p_lo_bar
        stop = self._decision_stop(e, side, fill)
        fill, stop = self.price(fill), self.price(stop)
        if side > 0.0:
            return fill, self.price(lo), self.price(hi), stop, lo_bar, hi_bar
        return fill, self.price(hi), self.price(lo), stop, hi_bar, lo_bar

    def _expiry(self, t) -> float:
        """The price an expiry closed the position at (design 0038, §3.3): the bar's open, or the last close when the
        bar hasn't all its prices."""
        return self.o[t] if self.stepped[t] else self.c[np.flatnonzero(self.stepped[:t])[-1]]

    def _across_rolls(self, e, x, slot, why, side, held_as) -> list:
        """``trade``'s parts after its fill bar ``e``, for a trade that a futures roll falls in (design 0038): one per
        bar with a price, each in the contract the trade was entered in. On a roll's bar the old contract's open is
        the last price held in it. The position then is either rolled (the new contract's path follows, its prices
        put back by the roll: divided by its factor, as across a split; with no factor, less the gap between the two
        opens, since a ratio of prices that aren't both above 0 means nothing), or closed there and then, at that
        open, and never held the new contract."""
        rolls, parts = self.roll, []
        a, b = 1.0, 0.0  # a price here is ``a * price + b`` in the contract entered
        for t in range(e + 1, x + 1):
            k = 1.0 if held_as is None else held_as[t - e]
            pts = []
            if rolls.fills[t]:
                old = rolls.old_open[t]
                if old == old:
                    pts.append(a * (old * k) + b)
                if rolls.held[t]:
                    r = rolls.r[t]
                    a, b = (a / r, b) if r == r else (a, b - a * ((self.o[t] - old) * k))
                    if not self.stepped[t]:
                        pts.append(a * (self.o[t] * k) + b)
                elif t == x and slot == 0 and not rolls.expires[t]:  # closed in the old contract
                    if old != old:  # which had no bar here: at its last close
                        old = self.c[np.flatnonzero(self.stepped[:t])[-1]]
                        pts.append(a * (old * k) + b)
                    if side * (self.units(self.exit_px[t]) - old) > 0.0:
                        raise ValueError(f"the data doesn't match the result: the exit at {float(self.exit_px[t])!r} is "
                                         f"better than the old contract's open on bar {t} ({float(self.price(old))!r})")
                    parts.append((max(pts), t, min(pts), t))
                    return parts
            if t == x:
                held = ((self._expiry(t),) if why == engine_py.EXPIRY
                        else self._until(self.path(t), t, slot, why, side))
                pts += [a * (p * k) + b for p in (path_best(1.0, held, 0, held[0]), path_best(-1.0, held, 0, held[0]))]
            elif self.stepped[t]:
                pts += [a * (self.h[t] * k) + b, a * (self.l[t] * k) + b]
            if pts:
                parts.append((max(pts), t, min(pts), t))
        return parts

    def _until(self, points, t, slot, why, side):
        """The part of bar ``t``'s path ``points`` (from its open, or from the fill on the fill bar) the trade
        held, up to its last exit fill (``slot``, reason ``why``)."""
        from . import orders

        if why == engine_py.CLOSE:
            return points
        if why in (engine_py.EXIT, engine_py.REVERSE, engine_py.REST):
            return points[:1]
        if why == engine_py.FLAT_TIME:  # design 0037: at the close, or at the open after a gap
            # (no entry fills on that open's bar; a late reversal marks the gap too, and this is its new position's)
            return points[:1] if self.col("flat_gap")[t] != 0.0 and self.entry_px[t] != self.entry_px[t] else points
        if why == engine_py.ACCOUNT_EXIT:
            if slot == 0 and self.entry_px[t] == self.entry_px[t] and not self._earlier_fills(t, slot):
                return points[:1]  # at the open, before the bar's entry (`rule_fill` can be a later flatten's)
            return self._account_until(points, t, slot, side)
        lv = self.levels(t)
        earlier = self._earlier_fills(t, slot)
        if why == engine_py.LIQUIDATION and (earlier or not lv[4] > 0.0):  # `liq_price` may not show one at or below 0
            lv[4] = self._rebuilt_liq(t, earlier)
        elif why in (engine_py.STOP, engine_py.TARGET) and earlier:
            # design 0036, D6: a bracket on its entry's bar acts at the levels decided with the entry, priced from
            # the fill, which no column holds (the last close's are the previous trade's or none)
            lv[0], lv[1] = self._entry_levels(t, side, points[0])
        before = ()
        first = self.col("exit_reason")[t]
        if (why == engine_py.LIQUIDATION and first in (engine_py.STOP, engine_py.TARGET)
                and any(s != 1 for s, _, _ in earlier)):
            # after a stop or target the volume cap cut: the path to that exit, then the level on the rest of it (the
            # exit's costs move the level, so the path before it may cross it)
            if any(s == 1 for s, _, _ in earlier):
                lv[0], lv[1] = self._entry_levels(t, side, points[0])
            cut = orders._raw_price(0, first, -side, points[0], self.c[t], lv)
            held = _held_until(points, cut)
            before, points, earlier = held[:-1], (cut, *points[len(held) - 1:]) if len(held) > 1 else points, ()
        raw = orders._raw_price(slot, why, -side, points[0], self.c[t], lv)
        if raw != raw:
            raise ValueError(f"excursions: no level for the exit on bar {t}; this is a bug in Weir")
        self.check_fill(t, raw)
        # a liquidation after the bar's entry may have fired on an extreme from before the fill (0022's rule)
        return before + _held_until(points, raw, past=why == engine_py.LIQUIDATION and bool(earlier))

    def _account_until(self, points, t, slot, side):
        """An account rule's flatten (design 0037) at its price before costs (``rule_fill``): at the path's start,
        else on the first segment that moves against the position through it, or at a segment's start (a level
        an intraday trail raised past it). An intraday trail's level rises along the path, so there the segment is
        the first that reached the level in force on it (``_trail_crossing``)."""
        raw = self.units(self.col("rule_fill")[t])
        self.check_fill(t, raw)
        at = [0] if raw == points[0] else []  # the points it can be at: the start, or the end of an adverse segment
        for k in range(1, len(points)):
            a, b = points[k - 1], points[k]
            if (b < a and b <= raw <= a) if side > 0.0 else (b > a and a <= raw <= b):
                at.append(k)
        if not at:
            raise ValueError(f"excursions: the path {_plain(points)} never reaches the account flatten at "
                             f"{float(raw)!r}; this is a bug in Weir")
        k = at[0] if len(at) == 1 or not self._level_moves() else self._trail_crossing(points, t, slot, side, raw, at)
        if k == 0:
            return tuple(points[:1])
        return tuple(points[:k]) if raw == points[k - 1] else tuple(points[:k]) + (raw,)

    def _level_moves(self) -> bool:
        """Whether the account level can change along one bar's path."""
        return self.br.a_trail == 2.0

    def _trail_crossing(self, points, t, slot, side, raw, at) -> int:
        """Which of the points ``at`` of bar ``t``'s path ends the segment on which an intraday trail's level flattened
        the position at ``raw`` (0: the start), by moving the level along the path as the broker does
        (``Broker._account_event``): each favourable point can raise it for what follows."""
        earlier = self._earlier_fills(t, slot)
        if at[0] == 0 and not earlier and t > 0 and self.col("eval_state")[t - 1] != engine_py.S_ACTIVE:
            return 0  # a breach at the close before, flattened at this open wherever its level is
        dd, lock = self.br.dd, self.br.lock
        floor = math.nan if self.br.realized else self.col("daily_floor")[t]
        br, equities = self._broker_at(t, earlier)
        threshold = self._threshold_before(t)
        for eq in equities:  # after an exit or a roll at the open, the equity there
            threshold = max(threshold, min(eq - dd, lock))
        level, _ = br._a_nearer(threshold, floor)
        if br._passed(side, points[0], level):
            return 0
        for k in range(1, len(points)):
            a, b = points[k - 1], points[k]
            if (b > a) if side > 0.0 else (b < a):
                threshold = max(threshold, min(br._equity_at(b) - dd, lock))
                level, _ = br._a_nearer(threshold, floor)
            elif k in at and (br._passed(side, a, level) or br._passed(side, b, level)):
                return k
        return at[0] if at[0] == 0 else at[-1]  # a roll's costs at the open; or a level reached within a rounding

    def _threshold_before(self, t) -> float:
        """The drawdown threshold in force when bar ``t`` began: the last row's (``dd_threshold``), or where the
        evaluation starts on ``t``, the one from the balance there."""
        if t > 0:
            last, cash = self.col("dd_threshold")[t - 1], self.col("cash")[t - 1]
        elif self.seed is not None:
            br = self.seed.broker()
            last, cash = br._T(), br.cash
        else:
            last, cash = math.nan, self.br.cash
        return last if last == last else min(cash - self.br.dd, self.br.lock)

    def _entry_levels(self, e, side, raw) -> tuple:
        """The stop and target a position filled at bar ``e`` (``raw`` before costs) starts with, as the broker
        places them at the fill (``Broker._open``): from the values read at its decision close, the stop through
        ``Broker._entry_stop`` (a trail's level behind the fill point), the target priced from the fill."""
        j = self._decision_bar(e, side)
        if j is None:
            return math.nan, math.nan
        br, fill = self.br, self.units(self.entry_px[e])
        up = br._target_up(side)
        target = self.args["target"][j] if j >= 0 else self.prior["pend_target"]
        return (br._entry_stop(self._stop_arg(j, e, side), side, fill, raw),
                br._level(br.target_mode, self._split_arg(target, br.target_mode, j, e, up), side, fill, up))

    def _stop_arg(self, j, e, side):
        """The stop the rules gave at bar ``j``'s close (a trail's distance), in bar ``e``'s shares; ``BEFORE`` the
        first bar, the one the broker keeps with the waiting entry."""
        br = self.br
        stop = self.args["stop"][j] if j >= 0 else self.prior["pend_stop"]
        return self._split_arg(stop, br.stop_mode, j, e, True if br.trail else br._stop_up(side), br.trail)

    def _decision_stop(self, e, side, raw) -> float:
        """The stop the broker applies to the trade that filled at bar ``e`` (``raw`` before costs), as known at its
        fill, priced from the fill (design 0036, D9's R; ``Broker._entry_stop``: a trail's level behind the fill
        point, NaN while it waits for its activation level), in the broker's units; NaN without one. With
        ``frozen=True`` or ``exits_on_fill_bar=True`` it is the value the broker keeps with the order: the stop read
        at the close that placed a resting entry (``_place_rest``), or at the last close with prices before a market
        entry. Otherwise the stop read at the last close with prices before the fill, whenever the order was
        placed (a level set at the fill bar's own close is never R, D9)."""
        br = self.br
        j = self._decision_bar(e, side) if br.frozen != 0.0 or br.fill_bar else self._last_close(e)
        if j is None:
            return math.nan
        return br._entry_stop(self._stop_arg(j, e, side), side, self.units(self.entry_px[e]), raw)

    def _last_close(self, e):
        """The last close with prices before bar ``e``: ``BEFORE`` when only the state a warmup started from knows it
        and still holds the stop read there; None if none. A resting entry keeps the stop of the close that placed
        it, which is the last close's at age 0 or when the stop is a constant; else it isn't known (the broker counts
        an entry's age only with ``expire=``)."""
        stepped = np.flatnonzero(self.stepped[:e])
        if len(stepped):
            return int(stepped[-1])
        known = self.prior is not None and (not self.resting or self.same_stop or self.prior["age"] == 0.0)
        return BEFORE if known else None

    def _decision_bar(self, e, side):
        """The close that decided the entry filled at bar ``e`` (None if none is found): a market entry fills at
        the open after the last close with prices (``BEFORE``: one before the first bar, which the state a warmup
        started from stands for); a resting one was placed at the last close with prices before
        the fill that read an entry on its side and placed it: its levels were valid (a stop level finite, a limit
        not NaN), it wasn't refused (a stop-limit's limit on the wrong side, W0955; a short that can't be borrowed,
        0022 D9), and no capacity rest was in progress (0021 D5), so the order it left rests at that close."""
        before = None if self.prior is None or self.prior["next_entry"] != side else BEFORE
        stepped = np.flatnonzero(self.stepped[:e])
        if not len(stepped):
            return before
        if not self.resting:
            return int(stepped[-1])  # a market entry: the last close before its fill
        a = self.args
        nxt, pos, nxt_exit = self.col("next_entry"), self.col("position"), self.col("next_exit")
        refused = np.nan_to_num(self.col("stop_limit_refused")) + np.nan_to_num(self.col("borrow_refused"))
        for j in stepped[::-1]:
            if not (a["entry"][j] > 0.0 if side > 0.0 else a["entry"][j] < 0.0) or nxt[j] != side or refused[j]:
                continue
            if self.br.stop_type != 0.0 and not abs(a["stop_level"][j]) < math.inf:
                continue
            if self.br.entry_type != 0.0 and a["limit"][j] != a["limit"][j]:
                continue
            exiting = self.br.capacity and pos[j] != 0.0 and nxt_exit[j] != 0.0 and not (
                a["exit"][j] == a["exit"][j] and a["exit"][j] != 0.0)
            if not exiting:
                return int(j)
        return before

    def _earlier_fills(self, t, slot) -> list:
        """The fills of bar ``t`` before the one in ``slot``, in time order, as ``(slot, units, price)``; exits due
        that filled nothing are left out."""
        out = []
        for u, s in self.events:
            if u != t:
                continue
            if s == slot:
                break
            if s == 1:
                out.append((1, self.qty[t], self.entry_px[t]))
            else:
                px, q = (self.exit_px[t], self.exit_qty[t]) if s == 0 else (self.exit2_px[t], self.exit2_qty[t])
                if px == px:
                    out.append((s, q, px))
        return out

    def _points_before_zero(self, br, stepped) -> tuple:
        """LUC-177: the per-contract initial and maintenance dollars in force at a close of 0, as points of price: those
        of the last close that isn't 0, NaN without one (``stepped``: the bars with prices so far)."""
        known = stepped[self.c[stepped] != 0.0]
        if not len(known):
            return math.nan, math.nan
        px = abs(br._price(self.c[known[-1]]))
        return abs(self.margin[0][known[-1]]) * px, abs(self.margin[1][known[-1]]) * px

    def _rebuilt_liq(self, t, earlier) -> float:
        """The liquidation level after bar ``t``'s earlier fills, as ``_Impacts.bar`` rebuilds it: the position,
        average and cash of the last close, the earlier fills replayed, at the margin rates read at the last close
        with prices (before the first, the constants)."""
        br, _ = self._broker_at(t, earlier)
        return br._liq_check(br.m_l, br.m_s)

    def _broker_at(self, t, earlier, old=()) -> tuple:
        """A scratch broker with the position, average, cash and margin rates after bar ``t``'s ``earlier`` fills, and
        the equities the broker checked on the way (after a roll's legs and after each exit). ``old``: the exits, as
        (units, price), at the old contract's open before the rest rolled (design 0036, phase 5)."""
        from . import orders

        equities = []
        br = engine_py.Broker(self.params, overflow=engine_py._Overflow())
        scratch = [0.0] * len(engine_py.broker_output_names(self.params))
        if not br.margin:
            pass
        elif self.constants is not None:
            br._rates(*self.constants, scratch)
        else:
            j = np.flatnonzero(self.stepped[:t])
            if len(j):
                if br.rc_per_contract and self.c[j[-1]] == 0.0:
                    br.points = self._points_before_zero(br, j)
                br._rates(self.margin[0][j[-1]], self.margin[1][j[-1]], scratch, self.c[j[-1]])
            elif self.prior is not None:
                br.i_l, br.m_l, br.i_s, br.m_s = self.prior["rates"]
        p = t - 1
        if p >= 0:
            br.qty, br.avg, br.cash = self.col("position")[p], self.average(p), self.col("cash")[p]
        elif self.prior is not None:
            br.qty, br.avg, br.cash = (self.prior[k] for k in ("position", "avg_price", "cash"))
        else:
            br.qty, br.avg, br.cash = 0.0, math.nan, 0.0
        if self.split is not None and self.split[t] != 1.0:
            br._split(self.split[t])
        if self.dividend is not None and self.dividend[t] != 0.0:
            br._pay_dividend(self.dividend[t])
        if self.roll is not None:
            stepped = np.flatnonzero(self.stepped[:t])
            since = stepped[-1] + 1 if len(stepped) else 0  # the rates are the last close's: every roll since moved them
            br.last_c = self.c[stepped[-1]] if len(stepped) else math.nan
            for i in np.flatnonzero(self.roll.fills[since:t + 1]) + since:
                r = self.roll.r[i]
                br._roll_rates(br._no_factor_ratio(self.o[i]) if r != r else r)
            for q, px in old:
                orders._replay_fill(br, 0, q, self.units(px))
            if self.roll.fills[t] and self.roll.held[t]:
                br._roll_legs(self.roll.ratio(t), self.roll.old_open[t], self.o[t], scratch)
                equities.append(br._equity_at(self.o[t]))
        for s, q, px in earlier:
            if s != 1 and q != q:  # an exit without a quantity closes the whole position
                q = -br.qty
            orders._replay_fill(br, s, q, self.units(px))
            if s != 1:
                equities.append(br.cash)
        return br, equities


class _ScaledWalker(_Walker):
    """``_Walker`` for a strategy that adds or closes in parts: a trade runs from its first entry to the fill that
    leaves it flat, whose price before costs is the fill's less its adverse move. ``events``: the bars' fills."""

    def average(self, t):
        return self.col("avg_price")[t]  # a scaling broker's is a price on a grid too (§3.7)

    def _earlier_fills(self, t, slot) -> list:
        return []  # what the base class reads of them is for a trade with one entry

    def _raw(self, f) -> float:
        """A fill's price before its costs, in the broker's units."""
        adverse = self.br.adv if f.adverse != f.adverse else self.units(f.adverse)
        return self.units(f.price) - (1.0 if f.qty > 0.0 else -1.0) * adverse

    def _level_moves(self) -> bool:
        return True  # an add, a part or a leg moves it too, whatever the trail

    def _trail_crossing(self, points, t, slot, side, raw, at) -> int:
        """As the base class's, with the bar's earlier fills (parts, legs and an add) where the path reaches them: each
        changes the position, and so the level. The peak moves at the path's points and after each exit, as in
        ``Broker._scaled_walk``."""
        fills = [f for f in self.events if f.bar == t][:-1]
        old = []
        if self.roll is not None and self.roll.fills[t] and self.roll.held[t]:
            q = self.col("position")[t - 1] if t > 0 else self.prior["position"]
            while fills and fills[0].slot >= 0 and q != self.col("roll_qty")[t]:
                q = q + fills[0].qty
                old.append((fills[0].qty, fills[0].price))
                fills.pop(0)
        elif not fills and at[0] == 0 and t > 0 and self.col("eval_state")[t - 1] != engine_py.S_ACTIVE:
            return 0  # a breach at the close before, flattened at this open wherever its level is
        br, equities = self._broker_at(t, [], old)
        dd, lock, trail = self.br.dd, self.br.lock, self.br.a_trail == 2.0
        floor = math.nan if self.br.realized else self.col("daily_floor")[t]
        threshold = self._threshold_before(t)

        def mark(eq):
            nonlocal threshold
            if trail:
                threshold = max(threshold, min(eq - dd, lock))

        def fill():
            f = fills.pop(0)
            px = self.units(f.price)
            if f.slot < 0 and br.qty != 0.0:  # an add
                q = br.qty + f.qty
                br.avg = ((br.qty * br.pv) * br.avg + (f.qty * br.pv) * br._price(px)) / (q * br.pv)
                br.cash, br.qty = br.cash - br._comm(f.qty, px), q
            elif f.slot < 0:
                br.cash, br.qty, br.avg = br.cash - br._comm(f.qty, px), f.qty, br._price(px)
            else:
                orders._replay_fill(br, 0, f.qty, px)
                mark(br._equity_at(self._raw(f)))

        def passed(x):
            return br.qty != 0.0 and br._passed(side, x, br._a_nearer(threshold, floor)[0])

        from . import orders
        near = 1e-9 * max(abs(points[0]), 1.0)
        for eq in equities:
            mark(eq)
        while fills and (abs(self._raw(fills[0]) - points[0]) <= near or br.qty * side <= 0.0):
            fill()  # at the open, or (where the trade began on this bar) up to its entry
        if at[0] == 0 and not fills and passed(points[0]):
            return 0
        for k in range(1, len(points)):
            a, b = points[k - 1], points[k]
            adverse = (b < a) if side > 0.0 else (b > a)
            while fills and min(a, b) - near <= self._raw(fills[0]) <= max(a, b) + near:
                a = self._raw(fills[0])
                fill()
                if not fills and k in at and passed(a):
                    return k
            if not adverse:
                mark(br._equity_at(b))
            elif not fills and k in at and (passed(a) or passed(b)):
                return k
        return at[-1]

    def check_marks(self) -> None:
        eq, pos, cash, avg = (self.col(k) for k in ("equity", "position", "cash", "avg_price"))
        missing = ~self.stepped & ~np.isnan(eq)
        if self.roll is not None:  # closed on a row without prices, as in ``_Walker``
            missing &= ~((self.roll.expires | self.roll.fills) & (pos == 0.0) & ~np.isnan(self.exit_px) & (eq == cash))
        missing = np.flatnonzero(missing)
        if len(missing):
            raise ValueError(f"the data doesn't match the result: bar {int(missing[0])} has no prices here, but the "
                             "result traded it")
        for t in np.flatnonzero((pos != 0.0) & self.stepped & ~np.isnan(eq)):
            mark = cash[t] + (pos[t] * self.br.pv) * (self.price(self.c[t]) - avg[t])
            if mark != eq[t]:
                raise ValueError(f"the data doesn't match the result: bar {t}'s close {float(self.price(self.c[t]))!r} "
                                 f"marks its position at {float(mark)!r}, and the result's equity is {float(eq[t])!r}")

    def trade(self, tr) -> tuple:
        t, px, why, pnl, q, slot = tr["fills"][-1]
        self.last = (px, tr["adverse"], q)
        if self.roll is not None and t > tr["entry_bar"] and self.roll.fills[t] and not self.roll.held[t]:
            slot = 0  # closed at the old contract's open
        else:
            slot = 2
        return super().trade({**tr, "fills": [(t, px, why, pnl, q, slot)]})

    def _until(self, points, t, slot, why, side):
        if why not in (engine_py.STOP, engine_py.TARGET):
            return super()._until(points, t, slot, why, side)
        px, adverse, q = self.last
        px, adverse = self.units(px), (self.br.adv if adverse != adverse else self.units(adverse))
        raw = px - (1.0 if q > 0.0 else -1.0) * adverse
        self.check_fill(t, min(max(raw, self.l[t]), self.h[t]) if abs(raw - px) < math.inf else raw)
        return self._first_touch(points, raw)

    def _account_until(self, points, t, slot, side):
        """As the base class's; but a leg's exit can break a rule by what it books (a short's dividends or its costs, on
        a segment in the position's favour): the rest is then flattened there, at the leg's price."""
        fills = [f for f in self.events if f.bar == t]
        if len(fills) > 1 and fills[-2].slot >= 0 and fills[-2].reason in (engine_py.STOP, engine_py.TARGET):
            raw = self.units(self.col("rule_fill")[t])
            if abs(self._raw(fills[-2]) - raw) <= 1e-9 * max(abs(raw), 1.0):
                self.check_fill(t, raw)
                return self._first_touch(points, raw)
        return super()._account_until(points, t, slot, side)

    @staticmethod
    def _first_touch(points, raw) -> tuple:
        near = 1e-9 * max(abs(raw), 1.0)
        for k in range(len(points)):
            if abs(points[k] - raw) <= near:
                return tuple(points[:k + 1])
            if k + 1 < len(points) and min(points[k], points[k + 1]) <= raw <= max(points[k], points[k + 1]):
                return tuple(points[:k + 1]) + (raw,)
        raise ValueError(f"excursions: the path {_plain(points)} never reaches the exit at {float(raw)!r}; this is a "
                         "bug in Weir")


def summary(excursions):
    """Medians of an excursion table (``table``) for all its trades, the winners (``pnl > 0``) and the losers
    (``pnl < 0``): one row each, with the number of trades and the median MAE and MFE as a percent of the fill
    price and in R (NaN medians where no trade has a stop distance)."""
    import pandas as pd

    pnl = excursions["pnl"].to_numpy(dtype=float)
    groups = {"all": np.ones(len(pnl), dtype=bool), "winners": pnl > 0.0, "losers": pnl < 0.0}
    rows = {}
    for name, keep in groups.items():
        part = excursions[keep]
        row = {"trades": int(keep.sum())}
        for k in ("mae_pct", "mfe_pct", "mae_r", "mfe_r"):
            v = part[k].to_numpy(dtype=float)
            v = v[~np.isnan(v)]
            row[f"median_{k}"] = float(np.median(v)) if len(v) else math.nan
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")
