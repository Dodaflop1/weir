"""The order layer (#14): strategies whose trades, not just signals, are the
same in a backtest and live.

    from weir import strategy, Orders, Costs, Price, notional

    @strategy(size=notional(10_000), costs=Costs(slippage=0.5))
    def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
        fast, slow = ema(close, 10), ema(close, 50)
        return Orders(entry=where(fast > slow, 1.0, -1.0), when_in_position="reverse")

    res = cross.backtest(df)          # Result: .trades, .equity, .bars, .stats()
    live = cross.live()
    step = live.update(open=..., high=..., low=..., close=...)
    step.intents                      # orders to send now, for the next bar

A strategy is a signal whose function returns ``Orders``. The broker is one
more node in the program (``broker``), so it runs in both schedules like any
other kernel, in Rust (``engine/src/broker.rs``) or the Python reference.
Fills follow TradingView's broker emulator; see ``engine_py.Broker`` for the
exact rules.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import functools
import inspect
import math
import sys
from dataclasses import InitVar, dataclass, field, fields
from fractions import Fraction

import numpy as np

from . import checks, clock, durations, engine_py, frames, ledger, order_checks, panel, scaling, ticks
from .relative import Tables, extend, from_opening, stats
from .compiler import _STATE, CS_OPS, MULTI_OUT, LiveSignal, Signal, _ast_loc, _engine
from .diagnostics import Diagnostic, WeirError, caller_loc
from .expr import _TRACES, Expr, _mark_raw, adjusted_misplaced, as_float, report
from .ticks import MAX_TICKS
from .units import Bool, Category, Notional, Price, Ratio, Time, Type, Volume, decimal_fraction, tick_text

BROKER_OUTPUTS = engine_py.BROKER_OUTPUTS
BROKER_TYPES = (Volume, Price, Notional, Notional, Price, Price, Ratio, Notional, Ratio, Bool, Price, Price,
                Volume, Price, Bool, Price, Ratio, Notional, Volume, Volume, Volume, Notional,
                Price, Notional, Ratio, Ratio, Notional, Notional, Notional, Notional, Ratio, Price, Ratio, Ratio)
# design 0039's per-slot columns, only on a broker with the percent bit: the adverse moves (on a tick grid in ticks,
# converted at the outputs like every price) and, with capacity, the impacts (already prices: `FLOAT_PRICES`)
PERCENT_COLUMNS = engine_py.ADVERSE_OUTPUT_NAMES + engine_py.IMPACT_OUTPUT_NAMES
# design 0039, phase 2: the value each cost field gives a bar's fills (prices, then percents), and three counts
SERIES_COLUMNS = engine_py.COST_VALUE_NAMES + engine_py.COST_COUNT_NAMES
COST_COLUMNS = PERCENT_COLUMNS + SERIES_COLUMNS
FLOAT_PRICES = frozenset(engine_py.IMPACT_OUTPUT_NAMES + engine_py.COST_VALUE_NAMES[:2])
# design 0036 phase 2's columns, only on a broker with the management bit: the best price since the fill and the
# breakeven floor (on a tick grid in ticks, converted at the outputs)
MANAGEMENT_COLUMNS = engine_py.MANAGEMENT_OUTPUT_NAMES
# design 0037's columns, only on a broker with account rules (``engine_py.ACCOUNT_OUTPUT_NAMES``): codes, counts and a
# time (Ratio), money (Notional), and two prices (the account level and the flatten's price before costs, converted
# at the outputs)
ACCOUNT_TYPES = {"eval_state": Ratio, "eval_day": Ratio, "day_pnl": Notional, "daily_floor": Notional,
                 "dd_threshold": Notional, "rule_level": Price, "rule_refused": Ratio, "rule_cut": Ratio,
                 "rule_ambiguous": Ratio, "flat_gap": Ratio, "eval_event": Ratio, "eval_low": Notional,
                 "rule_fill": Price, "entry_blocked": Ratio, "flat_at": Ratio, "trades_left": Ratio}
assert tuple(ACCOUNT_TYPES) == engine_py.ACCOUNT_OUTPUT_NAMES
ACCOUNT_COLUMNS = engine_py.ACCOUNT_OUTPUT_NAMES
# design 0038, phase 2's columns, only on a broker with the roll bit: a roll's two fills and its costs, and an entry
# whose size rounded to 0 contracts
ROLL_COLUMNS = engine_py.ROLL_OUTPUT_NAMES
# design 0036, phase 3's columns, only on a broker with the sizing bit: the decided quantity of the entry waiting or
# resting now, and three per-bar counts (W0952, W0953, W0954)
SIZING_COLUMNS = engine_py.SIZING_OUTPUT_NAMES
# design 0036, phase 5's columns, only on a broker with the scaling bit (``engine_py.scaling_output_names``): the exit
# slots after the second, the entries so far, the entry's place among the bar's exits, a pending part, a merged leg
# (W0956), and each leg's units and level
SCALING_TYPES = {**{f"exit{i}_{k}": ty for i in (3, 4) for k, ty in (("price", Price), ("reason", Ratio),
                                                                     ("pnl", Notional), ("qty", Volume),
                                                                     ("adverse", Price))},
                 "entries": Ratio, "entry_after": Ratio, "exit_size": Volume, "leg_merged": Ratio,
                 "target_qty": Volume, "target2_qty": Volume, "target3_qty": Volume, "target2": Price,
                 "target3": Price, "roll_qty": Volume, "exit_leg": Ratio, "exit2_leg": Ratio, "exit3_leg": Ratio,
                 "exit4_leg": Ratio}
OWN_COLUMNS = frozenset(tuple(SCALING_TYPES) + COST_COLUMNS + MANAGEMENT_COLUMNS + ACCOUNT_COLUMNS + ROLL_COLUMNS
                        + SIZING_COLUMNS)  # only the brokers with their bit
BROKER_TYPE = {**dict(zip(engine_py.BROKER_OUTPUTS, BROKER_TYPES)),
               **{n: Price for n in PERCENT_COLUMNS + MANAGEMENT_COLUMNS},
               **dict(zip(SERIES_COLUMNS, (Price, Price, Ratio, Ratio, Ratio, Ratio, Ratio))),
               **ACCOUNT_TYPES,
               "roll_old_price": Price, "roll_new_price": Price, "roll_cost": Notional, "zero_size": Ratio,
               **dict(zip(SIZING_COLUMNS, (Volume, Ratio, Ratio, Ratio))), **SCALING_TYPES}
# 15 outputs, 18 for a broker with a second exit slot (design 0016, D3), 22 with capacity (design 0021, D13)
MULTI_OUT["broker"] = engine_py.broker_outputs
MULTI_OUT[engine_py.TRADE] = len(engine_py.TRADE_FIELDS)
ONE_EXIT = engine_py.ONE_EXIT_OUTPUTS
TWO_EXIT = engine_py.TWO_EXIT_OUTPUTS
# the second exit slot's values on a bar without a second exit, and on every bar of a 15-output broker
EXIT2_EMPTY = {"exit2_price": math.nan, "exit2_reason": 0.0, "exit2_pnl": math.nan}
# design 0021's four columns on every bar of a broker without capacity
CAPACITY_EMPTY = {"entry_req": math.nan, "exit_qty": math.nan, "exit2_qty": math.nan, "impact": 0.0}
# design 0022's columns on every bar of a broker without margin, or without financing
MARGIN_EMPTY = {"liq_price": math.nan, "maintenance": math.nan, "margin_capped": 0.0, "margin_clamped": 0.0,
                "forgiven": 0.0}
FINANCING_EMPTY = {"funding": 0.0, "borrow": 0.0, "carry": 0.0, "borrow_refused": 0.0}
# design 0036's columns on every bar of a broker without stop entries, expiry or cancel
ENTRY_ORDERS_EMPTY = {"entry_stop": math.nan, "entry_bars_left": math.nan, "stop_limit_refused": 0.0}
COLUMN_EMPTY = {**EXIT2_EMPTY, **CAPACITY_EMPTY, **MARGIN_EMPTY, **FINANCING_EMPTY, **ENTRY_ORDERS_EMPTY}
# a strategy with sleeves (design 0004, phase 5) adds the account's totals: output -> broker output summed
ACCOUNT_OUTPUTS = {"account_equity": "equity", "account_cash": "cash"}
# cash, qty, avg, entry commission, pending side/limit/exit/stop/target, stop, target, pinned
_STATE["broker"] = lambda params: (12 + engine_py.broker_capacity(params)  # 0021: and `exiting`
                                   + 4 * engine_py.broker_margin(params) + 6 * engine_py.broker_financing(params)
                                   + 2 * engine_py.broker_entry_orders(params)  # 0036: the stop level, the age
                                   + 4 * engine_py.broker_management(params)  # 0036 phase 2: best, trail, floor
                                   + (len(engine_py.Broker._ACCOUNT_STATE) + len(engine_py.Broker._ACCOUNT_FLAGS))
                                   * engine_py.broker_account(params)  # 0037: the evaluation's state
                                   + 3 * engine_py.broker_sizing(params)  # 0036 phase 3: the size, lot, quantity
                                   + (7 - engine_py.broker_management(params))  # its phase 4: the trade's values
                                   * engine_py.broker_trade(params)
                                   # its phase 5: the entries, the part, the first entry's values, then per leg
                                   + (8 + 5 * (engine_py.broker_legs(params) - 1)) * engine_py.broker_scaling(params)
                                   + (1 + engine_py.broker_delay(params) * len(engine_py.broker_order_args(params))
                                      if engine_py.broker_delay(params) else 0))  # 0026: the delay's line
EXIT_REASONS = {1.0: "stop", 2.0: "target", 3.0: "exit", 4.0: "reverse", 5.0: "close", 6.0: "rest",
                7.0: "liquidation", 8.0: "account", 9.0: "flat_time", 11.0: "expiry"}
OHLC = ("open", "high", "low", "close")


# --- what a strategy returns --------------------------------------------------
@dataclass(frozen=True)
class FromEntry:
    """A bracket level relative to the fill price: ``fill * (1 + side * r)``.

    ``r`` is private."""
    r: object


@dataclass(frozen=True)
class Limit:
    """A resting limit entry at ``price`` (see ``limit``)."""
    price: object


def limit(price) -> Limit:
    """``Orders(entry_type=limit(price))``: the entry rests at ``price`` (a price
    series, read at the signal bar) from the next bar until it fills or a new
    entry request replaces it. A buy fills at the open if the bar opens at or
    below the limit, else at the limit if the low reaches it (a sell: the
    mirror image). A limit placed while in a position waits, and can fill from
    the bar after the position closes (TradingView keeps an entry order that
    the pyramiding limit blocks). Needs ``when_in_position="ignore"``."""
    return Limit(price)


@dataclass(frozen=True)
class Stop:
    """A resting stop entry at ``price`` (see ``stop``)."""
    price: object


@dataclass(frozen=True)
class StopLimit:
    """A resting stop-limit entry (see ``stop_limit``)."""
    stop: object
    limit: object


def stop(price) -> Stop:
    """``Orders(entry_type=stop(price))``: a buy stop (a sell stop for a short
    entry) at ``price``, a price series read at the signal bar (design 0036,
    D1). It rests from the next bar until it fills, expires (``expire=``), is
    cancelled (``cancel=``) or a new entry request replaces it. A buy stop
    fills at the open if the bar opens at or above the level, else at the
    level if the high reaches it (a sell stop: the mirror image), plus
    slippage and spread. A NaN or infinite level places nothing. Like a limit,
    it is placed even while in a position and fills only while flat. Needs
    ``when_in_position="ignore"``."""
    return Stop(price)


def stop_limit(stop, limit) -> StopLimit:
    """``Orders(entry_type=stop_limit(stop, limit))``: a stop entry at ``stop``
    that won't pay more than ``limit`` (a buy: ``limit >= stop``; a sell:
    ``limit <= stop``; design 0036, D2). A buy fills at the open if the bar
    opens between the two, at ``stop`` if it opens below it and the high
    reaches it; if the bar opens above ``limit``, the order triggers and rests
    as a limit at ``limit`` until it fills, expires or is replaced. A limit on
    the wrong side of the stop places nothing (W0955)."""
    return StopLimit(stop, limit)


@dataclass(frozen=True)
class Trail:
    """A trailing stop (see ``trail``)."""
    distance: object
    activate: object = None


def trail(distance, activate=None) -> Trail:
    """``Orders(stop=trail(distance))``: a trailing stop (design 0036, D7).
    Its level is the best price since the fill (the highest for a long, the
    lowest for a short) less ``distance`` (plus, for a short), recomputed at
    each close and never loosened; it acts from the next bar (on the fill
    bar's path too with ``exits_on_fill_bar=True``, from the price it filled
    at on the bar, before costs, less the distance). ``distance`` is a price series or ``from_entry(r)``, a
    fraction ``r`` of the fill price; re-read at each close, or the one read
    with the entry when ``frozen=True``. A distance that is NaN or negative on
    a bar leaves the stop where it is. With ``activate=`` (a price, or
    ``from_entry(r)`` relative to the fill, re-read at each close), the trail
    starts at the first close whose bar traded beyond that level in the
    trade's favour, and there is no stop until then. The level moves only at
    closes: the stop doesn't ratchet inside a bar (TradingView's
    ``trail_offset`` does; that order is not this one)."""
    return Trail(distance, activate)


class Breakeven:
    """``Orders(breakeven=Breakeven(trigger, moves="stop", offset=0.0))``
    (design 0036, D8): once a bar trades beyond ``trigger`` in the trade's
    favour (the high above it for a long, the low below it for a short;
    checked at each close from the fill bar on, on the fill bar only after the
    fill), the stop is floored at the entry price, plus ``offset`` in the
    trade's favour, for the rest of the trade: a looser stop from the rules
    can't undo it, and with no ``stop=`` it becomes the stop. ``trigger`` and
    ``offset`` are prices or ``from_entry(r)``; the trigger is re-read at each
    close, the offset read when the trigger fires. The trade can still lose
    its costs, or more on a gap through the floor.

    ``moves="target"`` is today's ``breakeven=level``: an adverse trigger (the
    low below it for a long) that moves the target to the entry price (TASC's
    rule); it takes no offset."""

    def __init__(self, trigger, moves="stop", offset=0.0):
        self.trigger, self.moves, self.offset = trigger, moves, offset

    def __repr__(self) -> str:
        return f"Breakeven({self.trigger!r}, moves={self.moves!r}, offset={self.offset!r})"


def from_entry(r) -> FromEntry:
    """A stop or target relative to the entry fill, signed by side: for a long,
    ``from_entry(-0.02)`` is 2% below the fill, ``from_entry(0.03)`` 3% above;
    for a short the signs flip, so the same rule works both ways. Below 0 it is
    a fraction of the price's size: 10% below a fill at -10 is -11."""
    return FromEntry(r)


class Orders:
    """Order requests, read at each bar's close and acted on from the next bar.

    entry
        +1 (be long), -1 (be short), 0 or NaN (nothing). Fills at the next open,
        or rests at a limit price with ``entry_type=limit(price)``.
    entry_type
        ``"market"`` (default), ``limit(price)``: a resting limit entry,
        ``stop(price)``: a resting stop entry (a buy stop for a long, a sell
        stop for a short), or ``stop_limit(stop, limit)`` (design 0036). A
        request whose level is NaN places nothing. Unlike a market entry, a
        resting entry is placed even while in a position; it fills only once
        flat, and a new request replaces it.
    expire
        With a resting entry (design 0036, D3): a whole number of bars from 1
        to 2^16. The entry can fill on the first ``expire`` bars with prices
        after the bar that placed it, and is cancelled at the close of the
        last one if unfilled (``expire=1``: good for the next bar only).
        Default: it rests until filled or replaced.
    cancel
        With a resting entry: a ``Bool`` series; true cancels the entry
        resting at this close, before this close's request is placed.
    exit
        Bool: close the position at the next open. ``part(x)`` closes the
        fraction ``x`` of it (design 0036, D14).
    pyramiding
        The most entries one position takes, a whole number from 1 to 16
        (design 0036, D13; default 1: no adds). An entry on the side of the
        position held then adds to it, sized as any entry; ``risk()`` sizes it
        by the stop in force. Profit is measured from the average price.
        ``from_entry`` levels move to the new average at the close after an
        add. A resting add is cancelled if the position closes first.
    stop, target
        Bracket levels: a price series, or ``from_entry(r)``. Re-read at every
        close while in a position, from the bar that filled the entry on, unless
        ``frozen``. When either is NaN at a close, both keep the levels they
        had. A trade that has none yet goes on without a stop and a target,
        with no warning: so a level given only on the signal's bar, such as
        ``stop=where(signal, level, nan)``, needs ``frozen=True`` (or
        ``exits_on_fill_bar=True``, which also reads the signal's bar).
        ``stop=trail(distance)`` is a trailing stop (design 0036, D7).
        ``target=[leg(level, x), ..., leg(level)]`` takes profit in up to 3
        pieces (design 0036, D14).
    when_in_position
        ``"ignore"``: entries are ignored while in a position. ``"reverse"``: an
        opposite entry closes the position and opens the new one at the same open.
    frozen
        Keep the stop and target read at the entry signal's bar for the whole trade.
    exits_on_fill_bar
        ``True``: the stop, the target and a ``Breakeven`` act from the
        entry's fill on, on the bar it filled (design 0036, D6), along
        TradingView's path inside the bar (open, the extreme nearer the open,
        the other extreme, close): an entry at the open checks the whole bar,
        one filled inside it only the path after its fill. The levels acting
        on that bar are the ones decided with the entry, priced from the fill
        (as ``frozen=True`` places them). Default ``False``: brackets act from
        the next bar, as before. TradingView acts on the fill bar: a Pine port
        should set this to ``True`` to match it. Live, the step that lists the
        entry in ``intents`` doesn't list its stop and target: work them out
        from the same rule and send them with the entry.
    exit_on_close
        Bool: a market-on-close exit, filled at this bar's close. It must be
        known before the close, so it may read the clock (``session_close``,
        ``weekday``, ...), this bar's open and earlier bars, but not this bar's
        high, low, close or other inputs (W0106). With ``"reverse"``, a bar can
        then reverse at the open and close the new position at the close: its
        second exit is in ``exit2_price``, ``exit2_reason``, ``exit2_pnl``
        (design 0016). With sleeves, an instrument's delisting bar closes the
        position whatever this says there, NaN included.
    breakeven
        A trigger level (a price, or ``from_entry(r)``): once a bar trades
        beyond it (the low below it for a long, the high above it for a short;
        checked at each close from the fill bar on), the target moves to the
        entry price for the rest of the trade. ``Breakeven(trigger,
        moves="stop")`` moves the stop instead, once the trade has gone far
        enough in its favour (design 0036, D8).
    open_volume
        With ``capacity=`` (design 0021): the volume that caps fills at the
        next open, a ``Volume`` series read at this bar's close, like every
        other field (default: the ``volume`` input, i.e. this bar's volume).
        ``rolling_mean(volume, 20)`` gives a smoother reference. A fill inside
        the bar or at its close is capped by that bar's own ``volume``.
    initial_margin, maintenance_margin
        With ``margin=`` (design 0022): per-bar margin rates (``Ratio``,
        fractions of notional), read at each close, for longs, and for shorts
        unless ``Margin(initial_short=, maintenance_short=)`` is given (an
        explicit short constant wins). A NaN falls back to the side's
        constant; a value out of range is treated as missing there (the
        constant applies) and counted (W0916).
    borrow
        Percent a year to borrow the instrument for a short (``Ratio``), read
        at each close; NaN means "not borrowable": a short entry decided on
        that bar is refused and counted, and a short already open accrues at
        the decorator's ``borrow_pct``. Needs ``borrow_pct=``.
    funding
        The perpetual funding per unit held on each bar (a ``Price``):
        ``fillna(new_sum(rate * mark), 0)`` over the bar's settlements, rates
        as fractions, positive when longs pay: from an event input,
        ``fillna(funding.new_sum(funding.rate * funding.mark), 0.0)`` (design
        0023), or the column ``weir.margin.funding_per_bar`` builds from a
        venue's events, which gives the same bits. A NaN is 0. Needs ``bar=``.
    costs
        A ``Costs`` whose fields may be series (design 0039, D3), such as
        ``Costs(half_spread=spread / 2, slippage=0.2 * rolling_mean(high -
        low, 20))``: it replaces the strategy's ``costs=``, which must then be
        left out (W0249). Each series is read at the close and used by the
        fills of the next bar with prices.
    size
        A size whose value may be a series (design 0036, D4), such as
        ``risk(where(wild, 50.0, 100.0))`` or ``units(shares)``: it replaces
        the strategy's ``size=``, which must then be left out. The series is
        read at the entry's decision close and kept with the order. A value
        that is NaN, zero, negative or infinite there places no order, and is
        counted (W0952).

    With ticked prices (``Price(tick=...)``), a float level goes on the grid
    when it is placed, as TradingView's broker does: a level reached by a rise
    (a buy stop, a sell limit, a short's break-even trigger) rounds up, one
    reached by a fall (a buy limit, a sell stop, a long's trigger) rounds down,
    so the order fills only where the unrounded one would have. A level a few
    ulps off the grid snaps to it (``ticks.level_to_ticks``). A ticked level is
    used as it is.
    """

    def __init__(self, entry, *, exit=None, stop=None, target=None, when_in_position="ignore", frozen=False,
                 entry_type="market", exit_on_close=None, breakeven=None, open_volume=None, initial_margin=None,
                 maintenance_margin=None, borrow=None, funding=None, expire=None, cancel=None, costs=None,
                 exits_on_fill_bar=False, size=None, pyramiding=1):
        self.entry, self.exit, self.stop, self.target = entry, exit, stop, target
        self.costs, self.size = costs, size
        self.when_in_position, self.frozen = when_in_position, frozen
        self.entry_type, self.exit_on_close, self.breakeven = entry_type, exit_on_close, breakeven
        self.open_volume = open_volume
        self.initial_margin, self.maintenance_margin = initial_margin, maintenance_margin
        self.borrow, self.funding = borrow, funding
        self.expire, self.cancel = expire, cancel
        self.exits_on_fill_bar = exits_on_fill_bar
        self.pyramiding = pyramiding

    def replace(self, **kw) -> "Orders":
        f = dict(exit=self.exit, stop=self.stop, target=self.target, when_in_position=self.when_in_position,
                 frozen=self.frozen, entry_type=self.entry_type, exit_on_close=self.exit_on_close,
                 breakeven=self.breakeven, open_volume=self.open_volume, initial_margin=self.initial_margin,
                 maintenance_margin=self.maintenance_margin, borrow=self.borrow, funding=self.funding,
                 expire=self.expire, cancel=self.cancel, costs=self.costs, exits_on_fill_bar=self.exits_on_fill_bar,
                 size=self.size, pyramiding=self.pyramiding)
        f.update(kw)
        return Orders(kw.get("entry", self.entry), **{k: v for k, v in f.items() if k != "entry"})

    def __repr__(self) -> str:
        return f"Orders(when_in_position={self.when_in_position!r}, frozen={self.frozen})"


# --- sizing and costs -------------------------------------------------------------
@dataclass(frozen=True)
class Size:
    """A position size, from ``units``, ``contracts``, ``notional``, ``percent_of_equity`` or ``risk``. ``mode``
    and ``named`` are private. In ``Orders(size=)`` the ``value`` may be a series (design 0036, D4)."""
    mode: float       # see engine_py.Broker
    value: float
    point_value: float = 1.0
    # design 0038, D6: whether `contracts(n, point_value=)` named the point value; on a futures program one that
    # isn't named is the spec's, and one that disagrees with it is W0241
    named: bool = field(default=False, compare=False)


def _whole_contract_limit(futures, rules, name) -> None:
    """Design 0038, D7: futures trade whole contracts, so a futures strategy's ``max_contracts`` must be whole
    (the broker also truncates its cut toward zero)."""
    m = getattr(rules, "max_contracts", None) if futures is not None else None
    if isinstance(m, (int, float, np.integer, np.floating)) and not isinstance(m, bool) and math.isfinite(m) \
            and not float(m).is_integer():
        raise ValueError(f"`{name}` trades whole futures contracts: `AccountRules(max_contracts={m!r})` isn't a whole "
                         "number (design 0038, D7)")


def _roll_options(futures, roll_costs, roll_fill, margin, name, capacity=None, financing=()) -> None:
    """Design 0038, phase 2: ``roll_costs=``, ``roll_fill=`` and ``Margin.per_contract`` need ``futures=``; a
    futures strategy has no capacity (a volume cap could fill one leg of a roll and not the other) and no
    financing (futures have no borrow or funding, D7); ``roll_fill="spread"`` needs ``roll_costs`` (W0242)."""
    if roll_fill not in ("legs", "spread"):
        raise ValueError(f'roll_fill must be "legs" or "spread", not {roll_fill!r}')
    if roll_costs is not None and not isinstance(roll_costs, Costs):
        raise TypeError(f"roll_costs must be a Costs(...) or None, not {type(roll_costs).__name__}")
    if futures is None:
        given = [n for n, v in (("roll_costs=", roll_costs is not None), ('roll_fill="spread"', roll_fill != "legs"),
                                ("Margin.per_contract", isinstance(margin, PerContractMargin))) if v]
        if given:
            raise ValueError(f"`{name}` has {given[0]}, which needs a futures chain: declare it with "
                             "`futures=weir.futures.Futures(...)` (design 0038)")
        return
    if capacity is not None:
        raise ValueError(f"`{name}` trades a futures chain, which doesn't take `capacity=`: the broker rolls a position "
                         "as one indivisible pair of fills, and a volume cap could fill one leg and not the other "
                         "(design 0038, D10)")
    if financing:
        raise ValueError(f"`{name}` trades a futures chain, which doesn't take `{financing[0]}=`: futures have no "
                         "borrow, carry or funding (design 0038, D7); margin is `Margin.per_contract(...)`")
    if roll_fill == "spread" and roll_costs is None:
        raise WeirError([Diagnostic(
            "W0242", '`roll_fill="spread"` without `roll_costs=`', None, "the spread's cost isn't known",
            ['give `roll_costs=Costs(...)`: a calendar-spread order fills both legs at once at the spread market\'s '
             "own bid and ask, which bar data doesn't carry, so Weir can't know its cost (design 0038, §4.4)",
             'or leave `roll_fill` out: `"legs"` charges each leg the strategy\'s `costs`'])])
    if roll_costs is not None and roll_costs._over_time():
        raise ValueError(f"`{name}`: `roll_costs=` takes constant costs only (numbers, percents included), not a "
                         "series or a timetable (design 0038, phase 2); without `roll_costs` the legs pay the "
                         "strategy's own costs, series included")


def _futures_size(size: Size, futures, bar, name) -> Size:
    """Design 0038, D6: on a futures strategy every size uses the spec's point value; a named one that disagrees
    is W0241. The strategy's `bar=`, if given, must be the chain's."""
    if futures is None:
        return size
    from .compiler import _futures_arg
    futures = _futures_arg(futures)
    spec = futures.spec
    if size.named and size.point_value != spec.point_value:
        n = "..." if isinstance(size.value, Expr) else _num(size.value)
        raise WeirError([Diagnostic(
            "W0241", f"`contracts({n}, point_value={size.point_value!r})` but the chain trades "
                     f"{spec.root}, ${spec.point_value!r} a point", None, "a point value the spec doesn't have",
            ["leave `point_value` out: the contract spec sets it (design 0038, D6)"])])
    if bar is not None:
        from .futures import _bar_us
        if _bar_us(bar) != futures.bar_us:
            raise ValueError(f"`{name}` has bar={bar!r}, but its futures chain has bar={futures.bar!r}: give one bar "
                             "length")
    if size.mode == 0.0 and not isinstance(size.value, Expr) and not float(size.value).is_integer():
        raise ValueError(f"`{name}` trades {spec.root} contracts, which are whole: `contracts({_num(size.value)})` "
                         "isn't a whole number (design 0038, D7)")
    return Size(size.mode, size.value, spec.point_value, named=size.named)


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(v)


def _size_value(x):
    """A sizing rule's argument: a series as it is (design 0036, D4: only in ``Orders(size=)``), else a number."""
    return x if isinstance(x, Expr) else float(x)


def units(n) -> Size:
    """A fixed quantity (shares, coins), or in ``Orders(size=)`` a series of them."""
    return Size(0.0, _size_value(n))


def contracts(n, point_value=None) -> Size:
    """A fixed number of futures contracts; P&L is ``qty * point_value * move``. ``point_value`` is 1 if not
    given, or, on a strategy with ``futures=`` (design 0038), the contract spec's. In ``Orders(size=)``, ``n`` may be
    a series."""
    return Size(0.0, _size_value(n), 1.0 if point_value is None else float(point_value), named=point_value is not None)


def notional(x) -> Size:
    """A fixed amount of money per entry: ``qty = x / fill``. No entry at a
    fill at or below 0, or one so small that ``qty`` overflows. In
    ``Orders(size=)``, ``x`` may be a series."""
    return Size(1.0, _size_value(x))


def percent_of_equity(p) -> Size:
    """``p`` percent of equity at the fill: ``qty = (p / 100) * equity / fill``.
    No entry at a fill at or below 0, or one so small that ``qty`` overflows,
    nor with no equity (cash at or below 0, after a loss larger than the
    account, LUC-128). In ``Orders(size=)``, ``p`` may be a series."""
    return Size(2.0, _size_value(p) / 100.0)


def risk(amount) -> Size:
    """Size so that hitting the stop loses ``amount``: ``qty = amount / |fill - stop|``.
    Needs a stop. In ``Orders(size=)``, ``amount`` may be a series."""
    return Size(3.0, _size_value(amount))


SIZE_NAMES = {0.0: "units() or contracts()", 1.0: "notional()", 2.0: "percent_of_equity()", 3.0: "risk()"}


def _lot(lot, futures, name):
    """``lot=`` of a strategy (design 0036, D5): None, a positive exact decimal, or an input's name. W0233."""
    if lot is None or isinstance(lot, str):
        if lot is not None and futures is not None:
            raise WeirError([Diagnostic("W0233", f"`{name}` trades futures: lot={lot!r} names an input", None, "lot", [
                "a futures lot is one number of whole contracts for the chain, e.g. `lot=5` (design 0036, D5)"])])
        return lot
    ok = isinstance(lot, (int, float, np.integer, np.floating)) and not isinstance(lot, (bool, np.bool_))
    if not ok or engine_py.lot_scale(float(lot)) is None:
        raise WeirError([Diagnostic(
            "W0233", f"lot={lot!r} is not a positive decimal with at most {engine_py.LOT_DECIMALS} places", None, "lot",
            ["give the smallest quantity the venue trades: `lot=1` for whole shares, `lot=0.001` for a coin",
             "or the name of a `Volume` input that holds each instrument's lot (design 0036, D5)"])])
    if futures is not None and not float(lot).is_integer():
        raise WeirError([Diagnostic("W0233", f"`{name}` trades whole futures contracts, but lot={lot!r}", None, "lot", [
            "contracts are whole (design 0038, D7): give a whole lot, or leave `lot=` out"])])
    return float(lot)


@dataclass(frozen=True, eq=False)
class Costs:
    """Every fill moves ``slippage + half_spread`` against the trader. Commission
    per fill: ``commission_pct`` percent of notional, plus ``commission_per_unit``
    per unit, plus ``commission_per_order``. With ticked OHLC, use whole
    ``slippage_ticks`` and ``half_spread_ticks`` or on-grid price amounts.

    ``slippage_pct`` and ``half_spread_pct`` (design 0039, D1) add a percent
    of each fill's price before costs (D2: the open, the stop or limit level,
    the close of a market-on-close), per unit and per fill, on top of the
    absolute amounts: 0.1 means 0.1%. Each is at least 0 and below 100
    (W0245); a positive one below 0.001 looks like a fraction typed as a
    percent and warns (W0248). With either, a tick grid rounds each fill's
    whole cost up to whole ticks once (D9), so off-grid ``slippage`` and
    ``half_spread`` amounts are accepted there. A ``@portfolio`` refuses them
    for now (W0247).

    Costs over time (design 0039, phase 2): ``slippage``, ``half_spread``,
    ``slippage_pct`` and ``half_spread_pct`` each also take a timetable
    (``by_time``, D5: looked up at each fill's bar start) or a series (D3: a
    ``Price`` series for the absolute fields, a ``Ratio`` in percent for the
    percent fields). A series is read at each close and latched: every fill on
    the next bar with prices uses that value, so nothing is read before it is
    known. A series exists only inside the rules, so a ``Costs`` with one is
    returned as ``Orders(costs=...)``, which then holds all of the strategy's
    costs. An invalid value (NaN, negative, infinite, or a percent of 100 or
    more) keeps the last valid one (W0970); no entry is placed before every
    series has had a valid value (W0971), nor, with ``max_age=n``, while a
    value is more than ``n`` bars old (W0972). Exits always fill.

    The percents and ``max_age`` are kept beside the dataclass fields, not
    among them, so ``dataclasses.asdict`` of a ``Costs`` is what it was before
    design 0039 (the bull-flag shadow run hashes it, §7); equality, hashing and
    the repr include them when they are set (a series by its expression, a
    timetable by its table), and ``dataclasses.replace``, ``copy`` and
    ``pickle`` carry them. ``fields()``, ``asdict()`` and ``astuple()`` don't:
    rebuild a ``Costs`` from ``_values()``, which has every field."""
    commission_pct: float = 0.0
    commission_per_unit: float = 0.0
    commission_per_order: float = 0.0
    slippage: float = 0.0
    half_spread: float = 0.0
    slippage_ticks: int = 0
    half_spread_ticks: int = 0
    slippage_pct: InitVar[float] = 0.0
    half_spread_pct: InitVar[float] = 0.0
    max_age: InitVar[int | None] = None

    def __post_init__(self, slippage_pct, half_spread_pct, max_age):
        object.__setattr__(self, "slippage_pct", slippage_pct)
        object.__setattr__(self, "half_spread_pct", half_spread_pct)
        object.__setattr__(self, "max_age", max_age)

    def _values(self) -> dict:
        """Every field, the percents and ``max_age`` included: ``Costs(**c._values())`` is ``c``. A rebuild (a
        stressed copy, design 0026) must start from this, not from ``dataclasses.fields()``."""
        return {**{f.name: getattr(self, f.name) for f in fields(self)},
                **{n: getattr(self, n) for n in EXTRA_COST_FIELDS}}

    def _extra_set(self) -> bool:
        return any(_cost_given(getattr(self, n)) for n in PERCENT_COST_FIELDS) or self.max_age is not None

    def _key(self) -> tuple:
        """Today's fields, then the percents (and ``max_age`` when given) when any is set: a ``Costs`` without
        them compares and hashes as before design 0039. A series compares by its expression, a timetable by
        its table, never with ``Expr.__eq__``."""
        base = tuple(_value_key(getattr(self, f.name)) for f in fields(self))
        if not self._extra_set():
            return base
        extra = tuple(_value_key(getattr(self, n)) for n in PERCENT_COST_FIELDS)
        return base + extra + ((self.max_age,) if self.max_age is not None else ())

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self) -> str:
        v = self._values()
        if self.max_age is None:
            v.pop("max_age")
        if not any(_cost_given(v[n]) for n in PERCENT_COST_FIELDS):
            v = {k: x for k, x in v.items() if k not in PERCENT_COST_FIELDS}
        return f"Costs({', '.join(f'{k}={x!r}' for k, x in v.items())})"

    def _kind(self, name) -> str:
        """``"constant"``, ``"series"`` or ``"timetable"``: how field ``name`` is given."""
        v = getattr(self, name)
        if isinstance(v, Expr):
            return "series"
        from .calendars import TimeTable
        return "timetable" if isinstance(v, TimeTable) else "constant"

    def _over_time(self) -> bool:
        """Whether a field is a series or a timetable (design 0039, phase 2)."""
        return any(self._kind(n) != "constant" for n in SERIES_COST_FIELDS)

    def _constants(self) -> "Costs":
        """This ``Costs`` with every series and timetable field at 0 (what the constant params are built from)."""
        v = self._values()
        for n in SERIES_COST_FIELDS:
            if self._kind(n) != "constant":
                v[n] = 0.0
        v["max_age"] = None
        return Costs(**v)

    def _scaled(self, k) -> "Costs":
        """Design 0026, D5 (amended by 0039, D10): every constant cost multiplied by ``k``, whole ticks kept whole;
        a series or timetable field is left as it is (the broker's ``scale`` multiplies it) and ``max_age`` is
        kept. Each product is exact in decimal (``decimal_fraction``), then rounded once to a float, so an amount
        on a tick grid stays on it. Raises ``ValueError`` when a tick count would stop being whole or a percent
        would reach 100."""
        # exactly, through each number's shortest decimal spelling: 0.07 * 3 is 0.21 (on a 0.01 grid), not
        # 0.21000000000000002
        q = decimal_fraction(k)
        exact = lambda x: float(decimal_fraction(x) * q)  # noqa: E731
        v = self._values()
        for n in ("commission_pct", "commission_per_unit", "commission_per_order"):
            v[n] = exact(v[n])
        for n in SERIES_COST_FIELDS:
            if self._kind(n) == "constant":
                v[n] = exact(v[n])
        for n in ("slippage_ticks", "half_spread_ticks"):
            x = decimal_fraction(v[n]) * q
            if x.denominator != 1:
                raise ValueError(f"{n}={v[n]!r} times {k!r} isn't a whole number of ticks")
            v[n] = int(x)
        for n in PERCENT_COST_FIELDS:
            if self._kind(n) == "constant" and not v[n] < 100.0:
                raise ValueError(f"{n} times {k!r} is {v[n]!r} percent, not below 100")
        return Costs(**v)

    def describe(self) -> str:
        """Every field with its kind (constant, series or timetable), one per line, for ``weir explain``."""
        out = []
        for k, x in self._values().items():
            if k == "max_age":
                out.append(f"max_age: {'none' if x is None else f'{x} bars'}")
                continue
            kind = self._kind(k) if k in SERIES_COST_FIELDS else "constant"
            out.append(f"{k}: {kind}" + (f" {x!r}" if kind != "series" else f" ({x.ty.name})"))
        return "\n".join(out)


def _cost_given(v) -> bool:
    """Whether a percent field is set: a series or a timetable, or a non-zero number (never ``bool(Expr)``)."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return v != 0
    return v is not None and not (isinstance(v, bool) and not v)


def _expr_key(e, memo=None):
    """A series' structure, as a hashable tuple: its ops, params, units and args (design 0039, §4's equality by
    the node, without calling ``Expr.__eq__``)."""
    memo = {} if memo is None else memo
    k = memo.get(id(e))
    if k is None:
        args = tuple(_expr_key(a, memo) if isinstance(a, Expr) else repr(a) for a in e.args)
        params = tuple(x if isinstance(x, (int, float, str)) else repr(x) for x in e.params)
        k = memo[id(e)] = (e.op, params, e.ty.name, args)
    return k


def _value_key(v):
    if isinstance(v, Expr):
        return ("series", _expr_key(v))
    from .calendars import TimeTable
    if isinstance(v, TimeTable):
        return v.key
    return v


@dataclass(frozen=True)
class Capacity:
    """Fills capped by volume, with price impact (design 0021).

    ``max_participation``: each bar's fills total at most this fraction of a
    reference volume, in (0, 1], or None for no cap (impact only; a bar with
    no usable volume still fills nothing, D3). A fill at the open is capped by
    a volume known at the decision close (``Orders(open_volume=)``, by
    default the decision bar's ``volume``); a fill inside the bar or at its
    close by that bar's own ``volume``. All fills of a bar share one budget.
    An entry's unfilled rest is cancelled; an exit's is carried to the next
    open (reason ``rest``) until flat. With ``margin=`` the rest keeps its
    liquidation level, so it can be liquidated on the same bar. A delisting
    close and a liquidation are never capped.

    ``impact``: ``k``, the fraction of the price that trading the bar's whole
    volume costs: a fill that brings the bar's filled total to ``u`` units of
    a reference volume ``W`` moves its price by ``price * k * sqrt(u / W)``
    against the trader, on top of slippage and half spread.

    ``open_from="fill_bar"`` caps fills at the open by the fill bar's own
    volume instead: a lookahead inside the bar, for measuring how much it
    flatters a strategy. Every backtest warns, and ``live()`` refuses it.

    ``params()`` is private."""
    max_participation: float | None = 0.1
    impact: float = 0.0
    open_from: str = "decision"

    def params(self) -> tuple:
        cap = self.max_participation
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))
                                or not 0.0 < float(cap) <= 1.0):
            raise ValueError(f"max_participation must be a fraction in (0, 1], or None for no cap, not {cap!r}")
        k = self.impact
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not 0.0 <= float(k) < math.inf:
            raise ValueError(f"impact must be a finite number >= 0, not {k!r}")
        mode = {"decision": 0.0, "fill_bar": 1.0}.get(self.open_from)
        if mode is None:
            raise ValueError(f'open_from must be "decision" or "fill_bar", not {self.open_from!r}')
        return (math.inf if cap is None else float(cap), float(k), mode)


def _finite(x, what, low=None, high=None, low_ok=True, high_ok=False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise ValueError(f"{what} must be a finite number, not {x!r}")
    x = float(x)
    if low is not None and (x < low or (x == low and not low_ok)):
        raise ValueError(f"{what} must be {'>=' if low_ok else '>'} {low}, not {x!r}")
    if high is not None and (x > high or (x == high and not high_ok)):
        raise ValueError(f"{what} must be {'<=' if high_ok else '<'} {high}, not {x!r}")
    return x


@dataclass(frozen=True)
class Margin:
    """Initial and maintenance margin, and liquidation (design 0022).

    ``initial`` and ``maintenance`` are fractions of a position's notional
    (Binance's "20x" is ``initial=0.05``): an entry is cut to what the equity
    supports at ``initial`` (W0914 when the cut is more than the commission's
    room), and a position is liquidated in full when its equity reaches
    ``maintenance`` times its notional, on the bar's adverse extreme, at the
    exact level (or the open, on a gap), paying ``liquidation_fee_pct``
    percent of the notional on top of the usual costs (exit reason
    ``liquidation``). ``initial_short`` and ``maintenance_short`` margin shorts
    differently (None: as longs). ``deficit="owe"`` (the default) keeps a
    deficit left by a gap on the account; ``"forgive"`` floors the equity at 0
    at the liquidation and counts the amount forgiven.

    Requirements: ``0 < initial``, ``0 <= maintenance <= initial``,
    ``maintenance < 1``, for each side. Per-bar rates come from
    ``Orders(initial_margin=, maintenance_margin=)``.

    ``params()`` is private."""
    initial: float
    maintenance: float
    liquidation_fee_pct: float
    initial_short: float | None = None
    maintenance_short: float | None = None
    deficit: str = "owe"

    def params(self) -> tuple:
        i = _finite(self.initial, "initial", low=0.0, low_ok=False)
        m = _finite(self.maintenance, "maintenance", low=0.0, high=1.0)
        i_s = i if self.initial_short is None else _finite(self.initial_short, "initial_short", low=0.0,
                                                             low_ok=False)
        m_s = m if self.maintenance_short is None else _finite(self.maintenance_short, "maintenance_short",
                                                                low=0.0, high=1.0)
        if m > i:
            raise ValueError(f"maintenance ({m}) must be at most initial ({i})")
        if m_s > i_s:
            raise ValueError(f"the short side's maintenance ({m_s}) must be at most its initial ({i_s})")
        fee = _finite(self.liquidation_fee_pct, "liquidation_fee_pct", low=0.0)
        deficit = {"owe": 0.0, "forgive": 1.0}.get(self.deficit)
        if deficit is None:
            raise ValueError(f'deficit must be "owe" or "forgive", not {self.deficit!r}')
        return (i, m, math.nan if self.initial_short is None else i_s,
                math.nan if self.maintenance_short is None else m_s, fee / 100.0, deficit)

    @staticmethod
    def per_contract(initial, maintenance, liquidation_fee_pct=0.0, deficit="owe") -> "PerContractMargin":
        """Margin in dollars per contract, for a futures strategy (design 0038, D7): ``initial`` and
        ``maintenance`` dollars per contract, both sides. It compiles to 0022's rates, ``dollars / (close ·
        point_value)`` read at each decision close at the held contract's own close; at a roll's fill the broker
        divides them by the roll's factor, so they give the stated dollars on the new contract. Fixed amounts only
        for now. **Provisional:** it may change in a 1.x feature release. At a close
        so low that the maintenance dollars are at least what the contract is worth, the broker uses the dollars
        themselves (LUC-177)."""
        return PerContractMargin(initial, maintenance, liquidation_fee_pct, deficit=deficit)


@dataclass(frozen=True)
class PerContractMargin(Margin):
    """``Margin.per_contract(...)``: ``initial`` and ``maintenance`` are dollars per contract (design 0038, D7).
    Its constants are placeholders the broker never reads on a futures chain: the rates come from the series
    ``dollars / (_margin_close · point_value)``, which every bar with prices has.

    ``dollars()`` and ``params()`` are private."""

    def dollars(self) -> tuple:
        bad = [n for n, v in (("initial", self.initial), ("maintenance", self.maintenance))
               if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))]
        if bad:
            raise TypeError(f"`Margin.per_contract({bad[0]}=)` takes a number of dollars per contract (fixed amounts "
                            f"only, design 0038 phase 2), not {type(getattr(self, bad[0])).__name__}")
        i = _finite(self.initial, "initial", low=0.0, low_ok=False)
        m = _finite(self.maintenance, "maintenance", low=0.0)
        if m > i:
            raise ValueError(f"maintenance (${m:,.2f}) must be at most initial (${i:,.2f}) per contract")
        return i, m

    def params(self) -> tuple:
        self.dollars()
        fee = _finite(self.liquidation_fee_pct, "liquidation_fee_pct", low=0.0)
        deficit = {"owe": 0.0, "forgive": 1.0}.get(self.deficit)
        if deficit is None:
            raise ValueError(f'deficit must be "owe" or "forgive", not {self.deficit!r}')
        return (1.0, 0.5, math.nan, math.nan, fee / 100.0, deficit)


def _duration_us(x, what) -> int:
    """A duration (``"8h"``, ``"1D"``, a ``timedelta``: :mod:`weir.durations`) in whole microseconds, positive and
    below 2^53 (W0405 beyond)."""
    try:
        return durations.parse(x)
    except durations.DurationError as e:
        if e.kind == "long":
            # a saved program must load: the engines read durations as whole microseconds below 2^53 (design 0022,
            # §5.2), so a longer one is refused here, not by the engine that runs the saved file (LUC-110's review)
            raise WeirError([_diag(f"{what}={x!r} is too long: {int(e.us)} microseconds", None, what,
                                   [e.hint])]) from None
        if e.kind == "range":
            raise ValueError(f"{what}={x!r}: {e.hint}") from None
        raise ValueError(f"{what} must be a duration such as \"8h\" or \"1D\", not {x!r}: {e.hint}") from None


def _financing_params(borrow_pct, cash_pct, funding_pct, funding_every, bar) -> tuple | None:
    """Design 0022's financing block (§5.1): borrow and carry (fractions a year), funding (a fraction per
    settlement), the settlement grid and the bar (µs); None when no financing argument is given."""
    if all(x is None for x in (borrow_pct, cash_pct, funding_pct, funding_every)):
        # nothing to charge: `bar=` alone does nothing until `Orders(funding=)` reads it (``Strategy._margin_args``)
        if bar is not None:
            _duration_us(bar, "bar")
        return None
    b = 0.0 if borrow_pct is None else _finite(borrow_pct, "borrow_pct", low=0.0)
    k = 0.0 if cash_pct is None else _finite(cash_pct, "cash_pct", low=0.0)
    f = 0.0 if funding_pct is None else _finite(funding_pct, "funding_pct")
    if (funding_pct is None) != (funding_every is None):
        raise ValueError("funding_pct= and funding_every= go together: a rate per settlement and the settlement "
                         "grid (e.g. funding_pct=0.01, funding_every=\"8h\")")
    every = 0 if funding_every is None else _duration_us(funding_every, "funding_every")
    if funding_pct is not None and bar is None:
        raise ValueError("funding needs bar=, the bar length (e.g. bar=\"1D\"): it says which bar each "
                         "settlement belongs to (design 0022, D10)")
    bar_us = 0 if bar is None else _duration_us(bar, "bar")
    return (b / 100.0, k / 100.0, f / 100.0, float(every), float(bar_us))


def _reads_the_bar(e: Expr, open_: Expr, names: dict, event_names=()) -> str | None:
    """The first input whose current value ``e`` reads that is not known before
    the bar closes, or None. Known before the close: constants, the timestamp
    and calendar fields, this bar's open, and anything lagged by a bar or more."""
    memo: dict[int, str | None] = {}
    stack = [(e, False)]
    while stack:
        x, ready = stack.pop()
        if id(x) in memo:
            continue
        late_event = _event_late(x, event_names)
        if late_event is not None:  # design 0023, D9: a plain event value may be known after the open
            memo[id(x)] = late_event
        elif x.op == "ev" or x.op == "lag" or x.op == "cal" or x.op == "const" or x is open_:
            memo[id(x)] = None
        elif x.op == "input":
            memo[id(x)] = None if x.ty.is_time else names.get(id(x), "input")
        elif not ready:
            stack.append((x, True))
            stack.extend((a, False) for a in x.args if id(a) not in memo)
        else:
            memo[id(x)] = next((memo[id(a)] for a in x.args if memo[id(a)] is not None), None)
    return memo[id(e)]


EVENT_LATE = "event:"


def _event_late(x: Expr, event_names=()) -> str | None:
    """``"event:<input>"`` if ``x`` reads an event input with the plain visibility (``end(t) >= e``): such a value
    may have become known after the bar opened (design 0023, D9); ``at_open`` values are known at the open."""
    from .events import AT_OPEN, PLAIN, EventClock
    if x.op == "ev":
        if int(x.params[4]) == AT_OPEN:
            return None
        k = int(x.params[0])
        return EVENT_LATE + (event_names[k] if k < len(event_names) else "the event input")
    for c in x.clocks:
        if isinstance(c, EventClock) and c.mode == PLAIN:
            return EVENT_LATE + c.label
    return None


# --- the trade a strategy's rules read (design 0036, phase 4) ---------------------------------
def _trade_field(name, doc):
    return property(lambda self: self._read(name), doc=doc)


class Trade:
    """A strategy's own trade, as its rules can read it.

    Declare one parameter of this type, and it isn't a column of the data:

        @strategy
        def ten_bars(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), stop=from_entry(-0.02),
                          exit=(trade.bars >= 10) & (trade.open_r < 1.0))

    Every field is a series, as of the bar's close, after the bar's fills. The
    orders the rules return then fill on the next bar at the earliest. While
    flat, prices, ``bars`` and the open profit are NaN, and so is a comparison
    with them, as everywhere in Weir. For ``exit=`` that changes nothing, but
    an entry that is NaN while flat never buys (``entry=~(trade.bars >= 3.0)``),
    and a stop that is NaN when the entry is decided opens the trade without
    one (``stop=where(trade.open_r > 1.0, a, b)``; with ``risk()`` nothing is
    bought). A NaN ``size=`` buys nothing, and with ``frozen=True`` a NaN
    target never appears. Say what holds while flat, with ``either()`` and ``both()``:
    ``entry=either(~trade.in_position, trade.bars < 3.0)``,
    ``stop=where(both(trade.in_position, trade.open_r > 1.0), a, b)``.

    ``exit_on_close=`` and ``open_volume=`` are used during the bar's fills
    and can't read the trade (W0230): use ``exit=``."""

    _is_trade_type = True

    position = _trade_field("position", "The quantity held: positive for a long, negative for a short, 0 while flat.")
    side = _trade_field("side", "+1 for a long, -1 for a short, 0 while flat.")
    in_position = _trade_field("in_position", "Whether a position is open.")
    entry_price = _trade_field("entry_price", "The average price of the entry's fills, costs included.")
    bars = _trade_field("bars", "Bars since the first entry filled: 0 on the bar it filled.")
    entries = _trade_field("entries", "How many entries filled in this position.")
    filled = _trade_field("filled", "Whether an entry filled on this bar.")
    exited = _trade_field("exited", "Whether an exit filled on this bar, in part or whole.")
    exit_reason = _trade_field("exit_reason", "The reason of this bar's last exit, by ``res.bars``' code (1 stop, "
                                              "2 target, 3 exit, 4 reverse, 5 close, ...), 0 without one.")
    open_profit = _trade_field("open_profit", "How far the close is from the entry price, in the trade's favour.")
    open_pnl = _trade_field("open_pnl", "The open trade's profit in money at the close, less its entry commission and "
                                        "its financing so far, and with the cash dividends it was paid "
                                        "(``dividends=\"cash\"``; a short pays them). After an exit in part it is the "
                                        "profit of what is "
                                        "still held, less the whole entry commission and all the financing so far: "
                                        "the part that was sold takes no share of them. It does take its share of the "
                                        "dividends, also when a volume cap cut the exit. (Proposed wording.)")
    open_r = _trade_field("open_r", "The open profit in multiples of the risk: ``open_profit`` over the distance from "
                                    "the fill to the stop the trade started with. Needs ``stop=``.")
    best = _trade_field("best", "The best price since the entry filled: the highest for a long, the lowest for "
                                "a short.")
    worst = _trade_field("worst", "The worst price since the entry filled.")
    stop = _trade_field("stop", "The stop in force on this bar.")
    target = _trade_field("target", "The target in force on this bar.")
    pending = _trade_field("pending", "The side of the entry order that was waiting when this bar opened, 0 without "
                                      "one.")

    _node = None  # outside a strategy's rules there is no trade to read

    @classmethod
    def _of(cls, price: Type, off_grid: bool, futures: bool, average: bool = False) -> "Trade":
        """The ``Trade`` a strategy's function is called with: a ``trade`` node whose args the broker's compilation
        gives it once the rules have run (``Strategy._link_trade``), and the first place each field was read.
        ``price``: the type of the strategy's prices; ``off_grid``: the average can leave their grid;
        ``average``: it is always a float price (design 0036, §3.7)."""
        self = cls()
        self._types = {**dict.fromkeys(("bars", "entries", "side", "open_r", "pending"), Ratio),
                       **dict.fromkeys(("in_position", "filled", "exited"), Bool),
                       **dict.fromkeys(("entry_price", "best", "worst", "stop", "target"), price),
                       "position": Volume, "open_profit": Price, "open_pnl": Notional, "exit_reason": Category}
        if average:
            self._types["entry_price"] = Price
        self._node = Expr(engine_py.TRADE, (), (), Volume, None)
        self._node.out_types = tuple(self._types[n] for n in engine_py.TRADE_FIELDS)
        self._off_grid, self._futures, self._first_read = off_grid, futures, {}
        return self

    def _read(self, name):
        if self._node is None:
            raise TypeError("a `Trade` is read inside a strategy's rules: declare a parameter `trade: Trade`")
        loc = caller_loc()
        self._first_read.setdefault(name, loc)
        j = engine_py.TRADE_FIELDS.index(name)
        if j == 0:
            self._node.loc = self._node.loc or loc
            return self._node
        x = Expr("slot", (self._node,), (float(j),), self._types[name], loc)
        if name == "entry_price" and self._off_grid and x.ty.tick is not None:
            x = as_float(x)  # after a split or a roll the average is a fraction of a tick: a price, not a count
        if self._futures and name in ("entry_price", "best", "worst", "stop", "target"):
            _mark_raw(x, f"trade.{name}")  # design 0038, §3.5: in the held contract's terms, which a roll changes
        return x


def _trade_reads(roots, node) -> dict:
    """For each node of the graph above ``roots``, by id: ``(it, the field of ``node`` it reads by any path)``, or
    ``(it, None)``."""
    memo = {}
    stack = [(r, False) for r in roots]
    while stack:
        e, ready = stack.pop()
        if id(e) in memo:
            continue
        if e is node or (e.op == "slot" and e.args[0] is node):
            memo[id(e)] = (e, e)
            continue
        args = e.args if e.gate is None else (*e.args, e.gate)
        if not ready:
            stack.append((e, True))
            stack.extend((a, False) for a in args if id(a) not in memo)
            continue
        memo[id(e)] = (e, next((memo[id(a)][1] for a in args if memo[id(a)][1] is not None), None))
    return memo


# --- the strategy -------------------------------------------------------------------
def _diag(msg, loc, label, hints):
    return Diagnostic("W0405", msg, loc, label, hints)


def _adverse_cost(costs, tick, loc, off_grid=False):
    """``(adv, A_s, A_h)``: param 5's constant adverse move (``slippage + half_spread``, whole ticks on a grid),
    and the off-grid slippage and half spread a tick grid rounds with the percent costs (design 0039, D9; 0
    unless ``off_grid``, which accepts a positive off-grid amount there instead of refusing it: W0405). None
    after a report."""
    if tick is None:
        if costs.slippage_ticks or costs.half_spread_ticks:
            report(_diag("tick-based costs need ticked strategy prices", loc, "costs",
                         ["annotate OHLC with one `Price(tick=...)`, or give the costs in price units"]))
            return None
        return costs.slippage + costs.half_spread, 0.0, 0.0
    total, off = 0, []
    for name in ("slippage", "half_spread"):
        value, count = getattr(costs, name), getattr(costs, f"{name}_ticks")
        try:
            count = decimal_fraction(count)
            amount = decimal_fraction(value) / tick
        except (ValueError, ZeroDivisionError):
            count, amount = None, None
        loose = off_grid and count == 0 and amount is not None and amount.denominator != 1 and value > 0
        off.append(float(value) if loose else 0.0)
        if loose:
            continue
        if (count is None or count.denominator != 1 or amount.denominator != 1 or (count and amount)):
            report(_diag(f"`{name}` and `{name}_ticks` must specify one whole-tick cost", loc,
                         f"tick is {tick_text(tick)}",
                         [f"use `{name}_ticks=<integer>` or an on-grid `{name}` amount",
                          "with `slippage_pct=` or `half_spread_pct=`, a positive off-grid amount is accepted: "
                          "each fill's cost is rounded up to whole ticks once (design 0039, D9)"]))
            return None
        total += int(count + amount)
    if abs(total) > MAX_TICKS:
        report(_diag("combined slippage and half-spread exceed ±2^53 ticks", loc, "costs",
                     ["use costs within the representable tick range"]))
        return None
    return float(total), off[0], off[1]


PERCENT_COST_FIELDS = ("slippage_pct", "half_spread_pct")
EXTRA_COST_FIELDS = PERCENT_COST_FIELDS + ("max_age",)
# design 0039, phase 2: the fields that take a series or a timetable, in the broker's order (S, H, fs, fh)
SERIES_COST_FIELDS = ("slippage", "half_spread", "slippage_pct", "half_spread_pct")
SMALL_PERCENT = 0.001  # design 0039, D1: a positive percent below a tenth of a basis point looks like a fraction


def _at(loc):
    """A location, or a function giving one: a cost's location is found only when it is reported (LUC-150)."""
    return loc() if callable(loc) else loc


def _percent_costs(costs, loc, decorator="@strategy") -> tuple | None:
    """Design 0039, phase 1: ``(fs, fh)``, the constant ``slippage_pct`` and ``half_spread_pct`` as fractions,
    or ``()`` when both are 0 (the broker is today's); None after a report. W0245 refuses a value that isn't a
    finite number at least 0 and below 100, W0247 any on a ``@portfolio`` (``decorator``), and W0248 warns of a
    positive one below 0.001."""
    values = []
    for name in PERCENT_COST_FIELDS:
        v = getattr(costs, name)
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not 0.0 <= v < 100.0:
            report(Diagnostic("W0245", f"`Costs({name}={v!r})` is out of range", _at(loc), "costs",
                              ["a percent of each fill's price before costs: a finite number at least 0 and below "
                               "100 (0.1 means 0.1%; design 0039, D1)"]))
            return None
        values.append(float(v))
    if not any(values):
        return ()
    if decorator == "@portfolio":
        report(Diagnostic("W0247", "`slippage_pct=` and `half_spread_pct=` aren't supported on a `@portfolio` yet",
                          _at(loc), "costs", ["the portfolio broker gets percent costs in a later phase (design 0039, "
                                         "D11); give its slippage and half spread as amounts for now"]))
        return None
    for name, v in zip(PERCENT_COST_FIELDS, values):
        if 0.0 < v < SMALL_PERCENT:
            import warnings

            from .diagnostics import WeirWarning
            warnings.warn(f"W0248: `Costs({name}={v!r})` is {v!r} percent, {v / 100.0!r} of the price: it looks "
                          f"like a fraction typed as a percent. {name} is in percent (0.1 means 0.1%, 1 basis "
                          "point is 0.01; design 0039, D1)", WeirWarning,
                          stacklevel=engine_py._user_stacklevel())
    return values[0] / 100.0, values[1] / 100.0


# the kind of a field in the series block (design 0039, phase 2; ``engine_py.SERIES_KINDS``): 1 a series in price
# units (or a percent), 2 a series in tick counts (a ticked Price on the strategy's grid)
SERIES_PRICE, SERIES_TICKS = 1.0, 2.0


def _has_timetable(costs) -> bool:
    return any(costs._kind(n) == "timetable" for n in SERIES_COST_FIELDS)


def _cost_series(costs, price, loc, t, scale=1.0, costs_loc=None) -> dict | None:
    """Design 0039, phase 2: the series block of ``costs`` (``params``: the scale, ``max_age`` (0 for none), then
    each of slippage, half spread, slippage percent and half-spread percent's kind and timetable id; ``args``: each
    series, in that order, then ``t`` when a timetable is used), ``{}`` when no field is a series or a timetable;
    None after a report. W0245 refuses a series of the wrong unit, a series or timetable together with the same
    field's ``_ticks``, and a ``max_age`` that isn't a whole number of bars (or without a series); W0246 a
    timetable value out of range for its field."""
    def bad(code, msg, hints):  # W0245 at the `costs=` that gave them (``costs_loc``, LUC-150)
        where = _at(costs_loc) if code == "W0245" and costs_loc is not None else loc
        report(Diagnostic(code, msg, where, "costs", hints))
        return None

    max_age = costs.max_age
    if max_age is not None and (isinstance(max_age, bool) or not isinstance(max_age, (int, np.integer))
                                or not 1 <= max_age <= engine_py.MAX_AGE_LIMIT):
        return bad("W0245", f"`Costs(max_age={max_age!r})` must be a whole number of bars from 1 to 2^32", [
            "max_age=n refuses new entries while a cost series' latched value is more than n bars old (design "
            "0039, D4)"])
    params, args = [float(scale), 0.0 if max_age is None else float(max_age)], []
    any_series = any_table = False
    for name in SERIES_COST_FIELDS:
        v, kind = getattr(costs, name), costs._kind(name)
        pct = name.endswith("_pct")
        if kind != "constant" and not pct and getattr(costs, f"{name}_ticks"):
            return bad("W0245", f"`{name}` is a {kind} and `{name}_ticks` is given too", [
                f"give one: the {kind}, or the whole ticks (design 0039, §4)"])
        if kind == "constant":
            params += [0.0, -1.0]
        elif kind == "timetable":
            top = [x for x in v.values if pct and x >= 100.0]
            if top:
                return bad("W0246", f"timetable `{name}` has the value {top[0]!r}: a percent must be below 100", [
                    "a percent field's timetable is in percent: 0.1 means 0.1% (design 0039, D1)"])
            params += [engine_py.SERIES_TIMETABLE, float(v.id)]
            any_table = True
        else:
            if v.ty.is_error:
                return None
            if pct:
                if v.ty != Ratio:
                    return bad("W0245", f"`{name}` must be a Ratio series (a percent), but is {v.ty.name}", [
                        "a percent cost is a Ratio in percent: 0.1 means 0.1% (design 0039, D3)"])
                unit = SERIES_PRICE
            elif v.ty.tick is None and v.ty == Price:
                unit = SERIES_PRICE
            elif v.ty.tick is not None and v.ty == price:
                unit = SERIES_TICKS
            else:
                return bad("W0245", f"`{name}` must be a Price series on the strategy's prices, but is {v.ty.name}",
                           ["an absolute cost is a price: give a `Price` series, or one with the strategy's tick "
                            "(design 0039, D3)"])
            params += [unit, -1.0]
            args.append(v)
            any_series = True
    if max_age is not None and not any_series:
        return bad("W0245", "`Costs(max_age=)` needs a cost series", [
            "max_age judges how old a series' latched value is; constants and timetables never age"])
    if not (any_series or any_table):
        return {}
    if any_table:  # the bar's start: a strategy's first compile may not have its clock yet (compiled again)
        args.append(t if t is not None else Expr("const", (), (math.nan,), Time, None))
    return {"params": tuple(params), "args": tuple(args)}


class Strategy(Signal):
    """A compiled strategy. ``.backtest(...)`` returns a ``Result``; ``.live()``
    gives per-bar intents and expected fills.

    ``fn``, ``event_inputs``, ``output_type``, ``costs_used``, ``size_used`` and the upper-case constants are
    private."""

    # design 0020, W0217: a position, and an entry waiting for the next bar (market or resting), sized and priced
    # in the shares before a split or roll that takes effect on that bar
    _EXPOSED = ("position", "next_entry")

    _decorator = "@strategy"  # how W0220 names the opt-in
    ENTRY_INPUT = "_entry"
    DELIST_INPUT = "_delist"
    TIME_INPUT = "_t"
    SPLIT_INPUT = "_split"  # design 0020, phase 3: the bar's split, q new shares per old (1 when none)
    # design 0038, phase 2: the chain stage's outputs the broker's roll block reads (§3.2), and the close
    # `Margin.per_contract` divides by
    ROLL_INPUTS = ("_roll", "_roll_old_open", "_expire")
    MARGIN_CLOSE = "_margin_close"
    CASH_INPUT = "_cash"  # phase 4: the bar's cash dividend per share (0 when none)
    _split_table = None

    def __init__(self, fn, name=None, *, fills="tradingview", size=None, costs=None, capital=10_000.0,
                 sleeves=None, capacity=None, margin=None, borrow_pct=None, cash_pct=None, funding_pct=None,
                 funding_every=None, bar=None, account_rules=None, annotation_locals=None, restated=None,
                 futures=None, splits=False, dividends=None, roll_costs=None, roll_fill="legs", size_at="fill", lot=None,
                 _entries_from_data=False,
                 _resolved_signature=None, _cost_scale=1.0, _costs_x=1.0, _delay=0, _worst_fill=False):
        _whole_contract_limit(futures, account_rules, name or fn.__name__)
        _roll_options(futures, roll_costs, roll_fill, margin, name or fn.__name__, capacity,
                      [n for n, v in (("borrow_pct", borrow_pct), ("cash_pct", cash_pct),
                                      ("funding_pct", funding_pct)) if v is not None])
        self.roll_costs, self.roll_fill = roll_costs, roll_fill
        if capacity is not None and not isinstance(capacity, Capacity):
            raise TypeError(f"capacity must be a Capacity(...) or None, not {type(capacity).__name__}")
        self.capacity = capacity
        self._capacity_params = capacity.params() if capacity is not None else None
        if margin is not None and not isinstance(margin, Margin):
            raise TypeError(f"margin must be a Margin(...) or None, not {type(margin).__name__}")
        self.margin = margin
        self._margin_params = margin.params() if margin is not None else None
        # design 0022: financing (borrow, carry, funding), and the clock it accrues on
        self.borrow_pct, self.cash_pct, self.funding_pct = borrow_pct, cash_pct, funding_pct
        self.funding_every, self.bar = funding_every, bar
        self._financing_params = _financing_params(borrow_pct, cash_pct, funding_pct, funding_every, bar)
        self._funding_used = funding_pct is not None  # constant funding, or (once traced) an Orders(funding=) series
        self._time_name = None
        self._no_clock = False  # set when `bar=` was given but nothing reads the clock (see below)
        self.account_rules = account_rules  # design 0037: compiled into the broker's account block by `_broker`
        self._account_params = None
        self._entries_from_data = _entries_from_data
        self._resolved_signature = _resolved_signature
        if not isinstance(splits, (bool, np.bool_)):
            raise TypeError(f"splits must be True or False, not {splits!r}")
        self.dividends = checked_dividends(dividends, futures)
        # design 0020, phase 3: the broker reads `_split` (flag bit 1); one paid dividends is given the same table
        self.splits = bool(splits) or self.dividends is not None
        if sleeves is not None:
            if isinstance(sleeves, bool) or not isinstance(sleeves, (int, np.integer)) or not 1 <= sleeves < 10**9:
                raise ValueError(f"sleeves must be a whole number of at least 1, not {sleeves!r}")
            sleeves = int(sleeves)
        self.sleeves = sleeves
        if fills != "tradingview":
            raise ValueError(f"unknown fill model {fills!r}; only 'tradingview' exists so far")
        self.fills = fills
        if size_at not in ("fill", "decision"):
            raise ValueError(f'size_at must be "fill" or "decision", not {size_at!r}')
        self.size_at, self.lot = size_at, _lot(lot, futures, name or fn.__name__)
        self._size_given = size is not None
        self.size = size if size is not None else units(1)
        if not isinstance(self.size, Size):
            raise TypeError("size must be units(n), contracts(n, point_value=), notional(x), "
                            "percent_of_equity(p) or risk(amount)")
        if isinstance(self.size.value, Expr):
            raise TypeError("a size series goes in the rules, `Orders(size=...)`: the strategy's `size=` takes numbers")
        self.size = _futures_size(self.size, futures, bar, name or fn.__name__)
        # design 0036, phase 3: the size the broker uses (the decorator's, or the rules' `Orders(size=)`)
        self.size_used = self.size
        self.costs = costs if costs is not None else Costs()
        if not isinstance(self.costs, Costs):
            raise TypeError(f"costs must be a Costs(...) or None, not {type(self.costs).__name__}")
        # design 0039, phase 2: the costs the broker charges (the decorator's, or the rules' `Orders(costs=)`), and
        # 0026's scale of its series and timetables (1 unless a stress sets it)
        self.costs_used = self.costs
        self._cost_scale = float(_cost_scale)
        self._costs_x = float(_costs_x)  # design 0026: the stress on the rules' own `Orders(costs=)` constants
        self._delay, self._worst_fill = int(_delay), bool(_worst_fill)  # design 0026: broker flag bits 6 and 5
        self._costs_clock = False  # the rules' Orders(costs=) has a timetable: compiled again with a clock
        self.capital = float(capital)
        self._restated_arg = restated
        super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated, futures=futures)
        if self.ir.adjusted and not self.splits:
            # design 0020, phase 3 (D10): a strategy that adjusts prices always gets `actions=`, so its broker
            # rescales across the splits in them (flag bit 1)
            self.splits = True
            super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated, futures=futures)
        if self._time_name is None and _has_timetable(self.costs_used) and not self._costs_clock:
            # a timetable is looked up at each bar's start (design 0039, D5): the broker needs the clock
            self._costs_clock = True
            super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated, futures=futures)
        if self.bar is not None and self._financing_params is None and self._time_name == self.TIME_INPUT \
                and not _has_timetable(self.costs_used) and self.account_rules is None:
            # `bar=` alone, and the rules return no `funding=`: nothing is charged, so the program is today's
            # (no hidden clock, no financing block): compile it again without the clock
            self._no_clock, self._time_name = True, None
            super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated, futures=futures)

    @property
    def bar_columns(self) -> list:
        """The columns of ``Result.bars``, ``PanelResult.bars`` and ``Step.values``:
        the broker's 31, then the strategy's extra outputs and the account's
        (with sleeves). Every strategy has one schema: a column the broker
        doesn't write is filled in empty (``COLUMN_EMPTY``). A broker that
        can't exit twice in a bar has no second exit slot (NaN, reason 0;
        design 0016, D3); one without ``capacity=`` has design 0021's four
        columns as ``entry_req``, ``exit_qty``, ``exit2_qty`` NaN, ``impact`` 0;
        one without margin or financing has design 0022's as ``liq_price`` and
        ``maintenance`` NaN, every count and cumulative cost 0. Design 0039's
        per-slot columns (``PERCENT_COLUMNS``) follow the broker's others only
        on a broker with a cost bit, its cost-series columns
        (``SERIES_COLUMNS``) only on one with cost series, and design 0036's
        ``best_price`` and ``stop_floor`` (``MANAGEMENT_COLUMNS``) only on a
        broker with trade management: every other strategy's columns are what
        they were before them."""
        return self._base_columns + list(self.output_names[self._broker_outputs:])

    def _broker_layout(self) -> tuple:
        """``(ir, broker names, base columns, padded)``, derived once per IR: a live bar reads them three times
        (audit 0.8, S4). Keyed on the IR object, which a strategy compiled twice (``__init__``) replaces."""
        ir = self.ir
        layout = self.__dict__.get("_layout")
        if layout is None or layout[0] is not ir:
            names = engine_py.broker_output_names(next(n for n in ir.nodes if n.op == "broker").params)
            base = list(BROKER_OUTPUTS) + [n for n in names if n in OWN_COLUMNS]
            layout = self._layout = (ir, names, base, list(names) != base)
        return layout

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_layout", None)  # derived; a pickle is what it was before
        state.pop("_trade", None)  # the compilation's
        return state

    @property
    def _base_columns(self) -> list:
        """``bar_columns``' broker part: every broker's columns, then design 0039's and design 0036 phase 2's
        this one has. (Shared: don't change it in place.)"""
        return self._broker_layout()[2]

    @property
    def _broker_names(self) -> tuple:
        return self._broker_layout()[1]

    @property
    def _broker_outputs(self) -> int:
        return len(self._broker_names)

    def _pad(self, out: np.ndarray) -> np.ndarray:
        """Engine outputs (k, ...) -> the rows of ``bar_columns``."""
        names, base = self._broker_names, self._base_columns
        k = len(names)
        if list(names) == base:
            return out
        at = {n: j for j, n in enumerate(names)}
        full = len(base)
        padded = np.empty((full + out.shape[0] - k,) + out.shape[1:])  # one copy of the outputs, as before
        for i, n in enumerate(base):
            padded[i] = out[at[n]] if n in at else COLUMN_EMPTY[n]
        padded[full:] = out[k:]
        return padded

    def _pad_values(self, v: dict) -> dict:
        """One bar's outputs by name -> ``bar_columns`` order."""
        _, names, base, padded = self._broker_layout()
        if not padded:
            return v
        k = len(names)
        items = list(v.items())
        return {**{n: v[n] if n in v else COLUMN_EMPTY[n] for n in base}, **dict(items[k:])}

    def _shape(self, out: np.ndarray, index, native: bool = False):
        """(k, T) engine output -> the ``bars`` frame (always pandas)."""
        import pandas as pd
        if isinstance(index, frames.Native):
            index = None
        # One block, no copy: `_pad`'s array (or the engine's own) is fresh and held by nothing else (audit S3)
        return pd.DataFrame(self._pad(out).T, columns=list(self.bar_columns), index=index, copy=False)

    def _input_loc(self, name):
        _, _, _, (fnode, start, indent, filename) = self._resolved_signature
        if fnode is not None:
            for arg in fnode.args.args:
                if arg.arg == name:
                    return _ast_loc(arg.annotation or arg, start, indent, filename)
        return None

    @property
    def sleeve(self) -> float:
        """Each instrument's starting capital: ``capital / sleeves`` (``capital`` without sleeves)."""
        return self.capital / self.sleeves if self.sleeves else self.capital

    _reads_trade = True
    _trade = None  # the rules' `Trade` in this compilation (design 0036, phase 4)

    def _trade_handle(self, inputs):
        """The ``Trade`` parameter's value (design 0036, D9): its prices are of the type of ``open``."""
        price = dict(inputs).get("open") or Price
        self._trade = Trade._of(price, self.splits or self.futures is not None, self.futures is not None)
        return self._trade

    def _link_trade(self, params, args) -> bool | None:
        """Give the ``trade`` node its args, those its broker (``params``, ``args``) reads during a bar's fills
        (``engine_py.broker_fill_args``), if one of the broker's args reads the trade. False when none does (the
        program is then as without a ``Trade``),
        None after a report: W0230 for a fill's arg that reads the trade, W0231 for a comparison across instruments
        between the trade and the orders, or ``open_r`` without a stop."""
        trade = self._trade
        if trade is None:
            return False
        reads = _trade_reads(args, trade._node)
        if not any(field is not None for _, field in reads.values()):
            return False

        def field_name(e):
            return engine_py.TRADE_FIELDS[0 if e is trade._node else int(e.params[0])]
        blocks, at = engine_py.broker_blocks(params), engine_py.broker_fill_args(params)
        given = {9: "exit_on_close"}  # the args the rules give; the others are columns
        if engine_py.FLAG_CAPACITY in blocks:
            given[blocks[engine_py.FLAG_CAPACITY][1]] = "open_volume"
        if engine_py.FLAG_FINANCING in blocks:
            a = blocks[engine_py.FLAG_FINANCING][1]
            given[a + 1], given[a + 2] = "borrow", "funding"
        for i in at:
            field, what = reads[id(args[i])][1], given.get(i)
            if field is not None:
                name = field_name(field)
                hint = (f"use `exit=` with the same condition: it fills at the next open and may read `trade.{name}`"
                        if what == "exit_on_close" else
                        "everything else in `Orders` (entry, exit, levels, size, cancel) may read the trade")
                report(Diagnostic("W0230", f"`{what}` reads the trade", field.loc, f"`trade.{name}` is read here",
                                  [f"`{what}` is used while the bar's orders fill, and `trade.{name}` is what the "
                                   "trade looks like after that: neither can be computed first, and `lag` doesn't "
                                   "change that (design 0036, D12)", hint]))
                return None
        for e, field in reads.values():
            if field is not None and e.op in CS_OPS:
                report(Diagnostic("W0231", "a comparison across instruments reads the trade", e.loc,
                                  f"reads `trade.{field_name(field)}`",
                                  ["each instrument's trade is followed on its own, bar by bar, so its orders can't "
                                   "wait for every other instrument's trade (design 0036, D11)",
                                   "compare the instruments' prices or signals, and read the trade outside the `cs_*` "
                                   "function"]))
                return None
        trade._node.args = tuple(args[i] for i in at)
        return True

    def _run_fn(self, args):
        given = delist = t = split = cash = None
        self._roll_args = self._margin_close = None
        if self.futures is not None:
            if isinstance(self.margin, PerContractMargin):
                args, self._margin_close = args[:-1], args[-1]
            args, self._roll_args = args[:-3], tuple(args[-3:])
        if self.dividends is not None:
            args, cash = args[:-1], args[-1]
        if self.splits:
            args, split = args[:-1], args[-1]
        if self._time_name == self.TIME_INPUT:
            args, t = args[:-1], args[-1]
        if self.sleeves:
            args, delist = args[:-1], args[-1]
        if self._entries_from_data:
            args, given = args[:-1], args[-1]
        names = list(inspect.signature(self.fn).parameters)
        missing = [n for n in OHLC if n not in names]
        if missing:
            report(_diag(f"strategy `{self.name}` needs `open`, `high`, `low` and `close` inputs (missing "
                         f"{', '.join(missing)})", None, "missing inputs",
                         ["the fill model reads every bar's open, high, low and close"]))
            return None
        ohlc = [args[names.index(n)] for n in OHLC]
        self._arg_names = {id(a): n for a, n in zip(args, names)}
        if self._time_name is not None and self._time_name != self.TIME_INPUT:
            t = args[names.index(self._time_name)]
        volume = None
        if self.capacity is not None:
            if "volume" not in names:
                report(_diag(f"strategy `{self.name}` has `capacity=` but no `volume` input", None, "missing input",
                             ["capacity caps each bar's fills by its traded volume (design 0021, D2): add an input "
                              "`volume: Volume`, in the instrument's units (shares, coins or contracts)",
                              "a notional (quote) volume is converted to units in the data first, e.g. "
                              "`quote_volume / close`"]))
                return None
            volume = args[names.index("volume")]
            if volume.ty.adjusted:
                report(adjusted_misplaced("input `volume`", volume.ty, self._input_loc("volume"),
                                          "capacity caps fills by the shares that traded (design 0021)"))
                return None
            if volume.ty != Volume:
                report(_diag(f"input `volume` must be a `Volume`, not `{volume.ty.name}`", self._input_loc("volume"),
                             "wrong unit", ["annotate it `volume: Volume`, in the instrument's units"]))
                return None
        price = ohlc[0].ty
        for n, a in zip(OHLC, ohlc):
            if a.ty.adjusted:
                report(adjusted_misplaced(f"input `{n}`", a.ty, self._input_loc(n),
                                          "the broker fills at the prices that traded"))
                return None
            if a.ty != Price and a.ty.tick is None:
                report(_diag(f"input `{n}` must be a `Price`, not `{a.ty.name}`", self._input_loc(n),
                             "wrong unit", []))
                return None
            if a.ty != price:
                report(_diag(f"input `{n}` is `{a.ty.name}` but `open` is `{price.name}`", self._input_loc(n),
                             "different price types", ["give open, high, low and close the same price annotation"]))
                return None
        loc = self._input_loc("open")
        costs_loc = lambda: self._arg_loc("costs")  # noqa: E731 (LUC-150: W0245 at the `costs=` given)
        constant = self.costs._constants() if self.costs._over_time() else self.costs
        percent = _percent_costs(constant, costs_loc)
        if percent is None:
            return None
        costs = _adverse_cost(constant, price.tick, loc, off_grid=bool(percent) or self.costs._over_time())
        if costs is None:
            return None
        adv, a_s, a_h = costs
        mark = len(_TRACES[-1]) if _TRACES else 0
        out = self.fn(*args)
        if self._trade is not None and price.tick is not None and isinstance(out, Orders) and scaling.uses(out):
            # design 0036, §3.7: a scaling broker's average is a float price, so the rules run again with one
            if _TRACES:
                del _TRACES[-1][mark:]
            handle = self._trade
            self._trade = Trade._of(price, self.splits or self.futures is not None, self.futures is not None, True)
            out = self.fn(*(self._trade if a is handle else a for a in args))
        if not isinstance(out, Orders):
            report(_diag(f"strategy `{self.name}` must return `Orders(...)`, not `{type(out).__name__}`", None,
                         "not Orders", ["return Orders(entry=..., stop=..., target=...)"]))
            return None
        if given is not None:
            out = out.replace(entry=given)
        if not self._rules_size(out):
            return None
        lot = self._lot_series(args, names)
        if lot is None:
            return None
        used = self.costs
        if out.costs is not None:  # design 0039, phase 2: the rules' costs, which may hold series
            if not isinstance(out.costs, Costs):
                report(Diagnostic("W0249", f"`Orders(costs=)` must be a `Costs(...)`, not "
                                           f"`{type(out.costs).__name__}`", None, "costs", []))
                return None
            if self.costs != Costs():
                report(Diagnostic("W0249", "costs are given twice: in the strategy's `costs=` and in "
                                           "`Orders(costs=)`", None, "costs",
                                  ["put every cost in `Orders(costs=Costs(...))` and leave the strategy's `costs=` "
                                   "out: the rules' Costs replaces it whole (design 0039, D3)"]))
                return None
            used = out.costs if self._costs_x == 1.0 else out.costs._scaled(self._costs_x)
        self.costs_used = used
        if used is not self.costs:  # the rules' `Orders(costs=)`
            costs_loc = lambda: self._arg_loc("costs", in_orders=True)  # noqa: E731
        series = _cost_series(used, price, loc, t, self._cost_scale, costs_loc)
        if series is None:
            return None
        if used is not self.costs:
            percent = _percent_costs(used._constants(), costs_loc)
            if percent is None:
                return None
            costs = _adverse_cost(used._constants(), price.tick, loc, off_grid=bool(percent) or bool(series))
            if costs is None:
                return None
            adv, a_s, a_h = costs
        # the percent block: the constant percents, and on a grid the off-grid constants, under any cost bit (§13)
        pblock = (*(percent or (0.0, 0.0)), a_s, a_h) if (percent or a_s or a_h) else ()
        return self._broker(ohlc, out, price, adv, pblock, delist, volume, t, series, split, cash, lot)

    def _rules_size(self, o: Orders) -> bool:
        """Design 0036, D4: ``size_used``, the rules' ``Orders(size=)`` or the decorator's size. False after a report
        (W0405, and W0215 for a size in adjusted shares or money)."""
        self.size_used = self.size
        if o.size is None:
            return True
        loc = self._arg_loc("size", in_orders=True)
        if not isinstance(o.size, Size):
            report(_diag(f"`Orders(size=)` must be a size, not `{type(o.size).__name__}`", loc, "size",
                         ["use `units(n)`, `contracts(n, point_value=)`, `notional(x)`, `percent_of_equity(p)` or "
                          "`risk(amount)`; each takes a number or a series"]))
            return False
        if self._size_given:
            report(_diag("the size is given twice: in the strategy's `size=` and in `Orders(size=)`", loc, "size",
                         ["put it in `Orders(size=...)` and leave the strategy's `size=` out (design 0036, D4)"]))
            return False
        size, v = o.size, o.size.value
        if isinstance(v, Expr):
            if v.ty.is_error:
                return False
            unit = Volume if size.mode == 0.0 else Ratio if size.mode == 2.0 else Notional
            what = SIZE_NAMES[size.mode]
            if v.ty.adjusted and v.ty.unadjusted() in (unit, Volume, Notional):
                report(adjusted_misplaced(f"the size in `{what}`", v.ty, v.loc or loc))
                return False
            if v.ty != unit and v.ty != Ratio:
                report(_diag(f"the size in `{what}` must be {unit.name} or a plain number, but is {v.ty.name}",
                             v.loc or loc, f"this is {v.ty.name}",
                             ["units and contracts are a quantity, notional and risk an amount of money, "
                              "percent_of_equity a percent (design 0036, D4)"]))
                return False
        self.size_used = _futures_size(size, self.futures, self.bar, self.name)
        return True

    def _lot_series(self, args, names):
        """Design 0036, D5: the broker's lot as a series: the constant, a NaN without ``lot=``, or the named ``Volume``
        input. None after a report (W0233)."""
        if not isinstance(self.lot, str):
            return Expr("const", (), (math.nan if self.lot is None else self.lot,), Volume, None)
        if self.lot not in names:
            report(Diagnostic("W0233", f"lot={self.lot!r} names no input of `{self.name}`", self._arg_loc("lot"), "lot",
                              [f"add an input `{self.lot}: Volume` that holds each instrument's lot, or give one number, "
                               "e.g. `lot=1` for whole shares (design 0036, D5)"]))
            return None
        lot = args[names.index(self.lot)]
        if lot.ty != Volume:
            report(Diagnostic("W0233", f"the lot input `{self.lot}` must be a `Volume`, not `{lot.ty.name}`",
                              self._input_loc(self.lot), "lot",
                              ["a lot is a number of units: annotate the input `Volume` (design 0036, D5)"]))
            return None
        return lot

    def _series(self, v, what, ty, default):
        """An order field as a series of the expected unit (numbers become constants)."""
        if v is None:
            return Expr("const", (), (default,), ty, None)
        if isinstance(v, bool):
            return Expr("const", (), (1.0 if v else 0.0,), Bool, None) if ty == Bool else None
        if isinstance(v, (int, float)):
            return Expr("const", (), (float(v),), ty, None)
        if not isinstance(v, Expr):
            report(_diag(f"`{what}` must be a series or a number, not `{type(v).__name__}`", None, what, []))
            return None
        if v.ty.is_error:
            return None
        if v.ty.adjusted and v.ty.unadjusted() == ty:  # design 0020, D3: the broker trades what traded
            report(adjusted_misplaced(f"`{what}`", v.ty, v.loc or self._input_loc(self._arg_names.get(id(v)))))
            return None
        ok = v.ty == ty or (ty == Ratio and v.ty == Bool and what == "entry")
        if not ok:
            report(_diag(f"`{what}` must be {ty.name}, but is {v.ty.name}", v.loc, f"this is {v.ty.name}",
                         {"entry": ["use +1 for long, -1 for short, 0 for nothing, e.g. `where(up, 1.0, 0.0)`"],
                          "exit": ["use a condition such as `close < stop_line`"],
                          **dict.fromkeys(("the fraction of part()", "the fraction of leg()"),
                                          ["a fraction of the position is a ratio, such as `0.5` for half"])}
                         .get(what, ["a level is a price, or `from_entry(r)` with a ratio `r`"])))
            return None
        return v

    def _level(self, v, what, price, *, relative=True):
        """(mode, series): 0 none, 1 absolute price, 2 relative, 3 already in ticks."""
        if v is None:
            return 0.0, Expr("const", (), (math.nan,), Price, None)
        if relative and isinstance(v, FromEntry):
            return 2.0, self._series(v.r, f"from_entry() in `{what}`", Ratio, math.nan)
        if isinstance(v, Expr) and v.ty.tick is not None:
            if v.ty == price:
                return 3.0, v
            if price.tick is None:
                hint = "convert the level explicitly with `as_float(x)`"
            else:
                hint = f'convert the level with `retick(x, {str(price.tick)!r}, rounding="nearest")`'
            report(_diag(f"`{what}` is `{v.ty.name}` but the strategy's prices are `{price.name}`",
                         v.loc or self._input_loc(self._arg_names.get(id(v))), "different price types", [hint]))
            return 1.0, None
        return 1.0, self._series(v, what, Price, math.nan)

    def _broker(self, ohlc, o: Orders, price, adv, percent=(), delist=None, volume=None, t=None, series=None,
                split=None, cash=None, lot=None):
        policy = {"ignore": 0.0, "reverse": 1.0}.get(o.when_in_position)
        if policy is None:
            report(_diag(f"unknown when_in_position={o.when_in_position!r}", None, "policy",
                         ['use "ignore" or "reverse"']))
            return None
        entry = self._series(o.entry, "entry", Ratio, 0.0)
        if not scaling.check(self, o):
            return None
        exit_ = scaling.exit_series(self, o)
        management = self._management(o, price)
        if management is None:
            return None
        (fill_bar, trailing, act_mode, be_stop, off_mode), (act, off) = management
        stop_mode, stop = self._level(o.stop.distance if trailing else o.stop, "trail()" if trailing else "stop",
                                      price)
        first = o.target[0].level if isinstance(o.target, (list, tuple)) else o.target
        target_mode, target = self._level(first, "target", price)
        trigger = o.breakeven.trigger if isinstance(o.breakeven, Breakeven) else o.breakeven
        be_mode, be = self._level(trigger, "breakeven", price)
        none = Expr("const", (), (math.nan,), Price, None)
        entry_type, lim, stop_type, level = 0.0, none, 0.0, none
        et = o.entry_type
        if isinstance(et, (Limit, StopLimit)):
            mode, lim = self._level(et.limit if isinstance(et, StopLimit) else et.price,
                                    "stop_limit()" if isinstance(et, StopLimit) else "limit()", price, relative=False)
            entry_type = 2.0 if mode == 3.0 else 1.0
        if isinstance(et, (Stop, StopLimit)):
            mode, level = self._level(et.stop if isinstance(et, StopLimit) else et.price,
                                      "stop_limit()" if isinstance(et, StopLimit) else "stop()", price,
                                      relative=False)
            stop_type = 2.0 if mode == 3.0 else 1.0
        elif not isinstance(et, Limit) and not (isinstance(et, str) and et == "market"):
            report(_diag(f"unknown entry_type={et!r}", None, "entry type",
                         ['use "market" (the default), `limit(price)`, `stop(price)` or `stop_limit(stop, limit)`']))
            return None
        entry_orders = self._entry_order_args(o, et, stop_type != 0.0 or entry_type != 0.0)
        if entry_orders is None:
            return None
        moc = self._series(o.exit_on_close, "exit_on_close", Bool, 0.0)
        moc_given = o.exit_on_close is not None
        if moc is not None and o.exit_on_close is not None and not isinstance(o.exit_on_close, bool):
            late = _reads_the_bar(moc, ohlc[0], self._arg_names, [n for n, _ in self.event_inputs])
            if late is not None and late.startswith(EVENT_LATE):
                ev = late[len(EVENT_LATE):]
                report(Diagnostic(
                    "W0106", "lookahead bias: a market-on-close exit decided from an event that may have become "
                             "known after this bar opened", moc.loc, f"reads `{ev}` (visible at the bar's end)",
                    ["a plain event value on a row is any event with `known_at` up to the bar's end, so it may "
                     "come out after the open, when the order must already be at the broker (design 0023, D9)",
                     f"read the values known when the bar opened: `{ev}.at_open.arrived`, `{ev}.at_open.<field>`",
                     "to act on the event itself, use `exit=` (it fills at the next open)"]))
                return None
            if late is not None:
                report(Diagnostic(
                    "W0106", "lookahead bias: a market-on-close exit decided from this bar's own data",
                    moc.loc, f"reads this bar's `{late}`",
                    ["the order has to reach the broker before the close, when this bar's high, low and close are "
                     "not known yet",
                     'decide it from the clock (`session_close(t, "16:00", tz, bar="1h")`, `weekday(t, tz)`), '
                     "this bar's open, or earlier bars (`lag(x, 1)`)",
                     "to act on the close itself, use `exit=` (it fills at the next open)"]))
                return None
        if any(x is None for x in (entry, exit_, stop, target, be, lim, level, moc, act, off)):
            return None
        if policy != 0.0 and stop_type != 0.0:
            report(_diag("a reversing stop entry is not supported", None, "policy",
                         ["use when_in_position=\"ignore\", or a market entry",
                          "a reversing stop would close the position and open the other side intrabar, which puts "
                          "the old position's bracket and the new entry on one intrabar path (design 0036, D1)"]))
            return None
        if policy != 0.0 and entry_type != 0.0:
            report(_diag("a reversing limit entry is not supported", None, "policy",
                         ["use when_in_position=\"ignore\", or a market entry",
                          "a reversing limit would close the position and open the other side intrabar, which needs "
                          "a fill rule for the bracket and the limit in one bar (design 0016, §3.4)"]))
            return None
        if self.size_used.mode == 3.0 and stop_mode == 0.0:
            report(_diag("risk() sizing needs a stop", None, "no stop", ["add `stop=` to the Orders"]))
            return None
        if self._trade is not None and "open_r" in self._trade._first_read and stop_mode == 0.0:
            report(Diagnostic("W0231", "`open_r` needs a stop", self._trade._first_read["open_r"], "no stop",
                              ["R is the distance from the entry to the stop: add `stop=` to the Orders, or read "
                               "`trade.open_profit` or `trade.open_pnl` (design 0036, D9)"]))
            return None
        if self.size_used.mode == 3.0 and act_mode != 0.0:
            report(_diag("risk() sizing needs a stop from the fill", None, "trail(activate=)",
                         ["a trail with `activate=` has no stop until the price reaches that level, so there is no "
                          "distance to size by: drop `activate=`, or size another way (design 0036, D7)"]))
            return None
        if fill_bar and policy != 0.0 and self.capacity is not None:
            report(_diag("fill-bar brackets with \"reverse\" are not supported with capacity", None, "policy",
                         ["a reversal at the open, a stop of the new position capped by volume, and a "
                          "market-on-close for its rest would be three exits in one bar (design 0036, D6)",
                          "use when_in_position=\"ignore\", or drop `capacity=` or `exits_on_fill_bar=`"]))
            return None
        if o.open_volume is not None and self.capacity is None:
            report(_diag("`open_volume=` needs `capacity=`", None, "open_volume",
                         ["`open_volume` is the volume that caps fills at the open (design 0021, D2): give the "
                          "strategy `capacity=Capacity(...)`, or drop it"]))
            return None
        cap_args, lot_known = (), None
        if self.capacity is not None:
            ov = volume if o.open_volume is None else self._series(o.open_volume, "open_volume", Volume, math.nan)
            if ov is None:
                return None
            false = Expr("const", (), (0.0,), Bool, None)
            # the open reference is read at the decision close: its value from the bar before the fill (D2)
            ref, latched = _open_reference(ov, ohlc)
            cap_args = (ref, volume, delist if delist is not None else false)
            if isinstance(self.lot, str):  # the lot of an entry waiting for the next open: the live intents round to it
                lot_known = _open_reference(lot, ohlc)[1]
        margin_args, fin_args = self._margin_args(o)
        if margin_args is None:
            return None
        if self._financing_params is not None:
            fin_args = (t,) + fin_args
        if delist is not None:
            # a delisting (the instrument's last bar) closes the position at that bar's close, whatever the
            # rule says, NaN included (LUC-64)
            moc = delist if not moc_given else delisting_wins(delist, moc)
            moc_given = True
        account = None
        if self.account_rules is not None:  # design 0037: the account block (§5.1)
            if self.capacity is not None:
                report(_diag(engine_py.ACCOUNT_CAPACITY, None, "capacity", [engine_py.ACCOUNT_CAPACITY_WHY]))
                return None
            from .account_rules import compile_rules
            account, diags = compile_rules(self.account_rules, self.sleeve, self.bar, self.sleeves)
            for d in diags:
                report(d)
            if account is None:
                return None
            self._account_params = account
        roll_block = ()
        if self.futures is not None:  # design 0038, phase 2: the roll block (§6.2)
            roll_block = self._roll_block(price)
            if roll_block is None:
                return None
        scaled = scaling.block(self, o, price) if scaling.uses(o) else ()  # design 0036, phase 5
        if scaled is None:
            return None
        c, s = self.costs_used, self.size_used
        size_series = isinstance(s.value, Expr)  # design 0036, D4: read from the sizing block's arg, not param 2
        sizing_block = (float(size_series), float(self.size_at == "decision"))
        params = (policy, s.mode, 0.0 if size_series else s.value, s.point_value, self.sleeve, adv,
                  c.commission_pct / 100.0, c.commission_per_unit, c.commission_per_order,
                  stop_mode, target_mode, 1.0 if o.frozen else 0.0, entry_type, be_mode,
                  1.0 if moc_given else 0.0)
        if price.tick is not None:
            params += (price.tick.numerator, price.tick.denominator)
        expire, cancel = entry_orders
        entry_block = (stop_type, expire)
        management_block = (fill_bar, trailing, act_mode, be_stop, off_mode)
        flags = ((engine_py.FLAG_CAPACITY if self.capacity is not None else 0)
                 | (engine_py.FLAG_SPLIT if split is not None else 0)
                 | (engine_py.FLAG_MARGIN if self.margin is not None else 0)
                 | (engine_py.FLAG_FINANCING if self._financing_params is not None else 0)
                 | (engine_py.FLAG_DIVIDEND if cash is not None else 0)
                 | (engine_py.FLAG_WORST_FILL if self._worst_fill else 0)
                 | (engine_py.FLAG_DELAY if self._delay else 0)
                 | (engine_py.FLAG_ENTRY_ORDERS if stop_type != 0.0 or expire != 0.0 or cancel is not None else 0)
                 | (engine_py.FLAG_PERCENT_COSTS if percent else 0)
                 | (engine_py.FLAG_MANAGEMENT if fill_bar or trailing or be_stop else 0)
                 | (engine_py.FLAG_COST_SERIES if series else 0)
                 | (engine_py.FLAG_ACCOUNT if account is not None else 0)
                 | (engine_py.FLAG_ROLL if roll_block else 0)
                 | (engine_py.FLAG_SIZING if any(sizing_block) or self.lot is not None else 0)
                 | (engine_py.FLAG_SCALING if scaled else 0))
        if self.capacity is not None and self._charges_funding(o) and (stop_mode != 0.0 or target_mode != 0.0
                                                                       or be_mode != 0.0):
            flags |= engine_py.FLAG_REST_FUNDING  # LUC-178: only where a bracket can fill in part and funding is charged
        order_args = ()
        if flags & engine_py.FLAG_ENTRY_ORDERS:
            order_args = (level, cancel if cancel is not None else Expr("const", (), (0.0,), Bool, None))
        if flags & engine_py.FLAG_MANAGEMENT:
            order_args += (act, off)
        if series:
            order_args += series["args"]
        if flags & engine_py.FLAG_ACCOUNT:
            order_args += (t,)  # the bar's own time: the day roll and the flat-by rule read it
        if flags & engine_py.FLAG_ROLL:
            order_args += self._roll_args  # design 0038: `_roll`, `_roll_old_open`, `_expire`
        if flags & engine_py.FLAG_SIZING:
            order_args += (s.value if size_series else Expr("const", (), (math.nan,), Ratio, None), lot)
        split_args = (split,) if split is not None else ()  # design 0020: bit 1's arg, after capacity's
        cash_args = (cash,) if cash is not None else ()  # design 0020, phase 4: bit 4's arg, after financing's
        broker_args = (*ohlc, entry, exit_, stop, target, lim, moc, be, *cap_args, *split_args, *margin_args,
                       *fin_args, *cash_args, *order_args)
        if flags:
            # design 0021 (D13) and 0022 (§5.1): the tick pair always (0 0 off a grid), the flag word, then each
            # set bit's params in bit order: capacity (max participation, k, the open reference), margin
            # (initial, maintenance, the short side's, the liquidation fee, the deficit rule), financing (borrow,
            # carry, funding, the settlement grid, the bar), entry orders (design 0036: the stop type, expire),
            # percent costs (design 0039: the slippage and half-spread fractions, then the off-grid constant
            # slippage and half spread a tick grid rounds with them), trade management (design 0036 phase 2:
            # fill-bar brackets, the trail flag, the activation level's mode, breakeven-moves-the-stop, the
            # offset's mode), cost series (design 0039, phase 2: the scale, max_age, then each of slippage, half
            # spread and their percents' kind and timetable), account rules (design 0037: `engine_py.ACCOUNT_PARAMS`),
            # sizing (design 0036, phase 3: whether the size is a series, whether it is fixed at the decision)
            if price.tick is None:
                params += (0, 0)
            params += (flags,)
            for bit, block in ((engine_py.FLAG_CAPACITY, self._capacity_params),
                               (engine_py.FLAG_SPLIT, ()),
                               (engine_py.FLAG_MARGIN, self._margin_params),
                               (engine_py.FLAG_FINANCING, self._financing_params),
                               (engine_py.FLAG_DIVIDEND, ()),
                               (engine_py.FLAG_DELAY, (float(self._delay),)),  # design 0026: its bars
                               (engine_py.FLAG_ENTRY_ORDERS, entry_block),
                               (engine_py.FLAG_PERCENT_COSTS, percent),
                               (engine_py.FLAG_MANAGEMENT, management_block),
                               (engine_py.FLAG_COST_SERIES, series["params"] if series else ()),
                               (engine_py.FLAG_ACCOUNT, account),
                               (engine_py.FLAG_ROLL, roll_block),
                               (engine_py.FLAG_SIZING, sizing_block)):
                if flags & bit:
                    params += tuple(block)
            if scaled:  # design 0036, phase 5: bit 16, after the trade's
                params += scaled[0]
        # with the legs' fractions and levels, which come after the trade's own arg: a rule may read it there alone
        linked = self._link_trade(params, broker_args + (tuple(scaled[1]) if scaled else ()))
        if linked is None:
            return None
        if linked:  # design 0036, phase 4: bit 15, the last block: no params, one arg
            if not flags:
                params += (() if price.tick is not None else (0, 0)) + (0,)
            word = engine_py.FLAG_WORD
            params = params[:word] + (flags | engine_py.FLAG_TRADE,) + params[word + 1:]
            broker_args += (self._trade._node,)
        if scaled:
            broker_args += scaled[1]
        if (self._delay or self._worst_fill) and (linked or scaled or flags & engine_py.FLAG_SIZING):
            raise ValueError(engine_py.STRESSED_PLACEMENT)
        # "reverse" with a market-on-close argument: a second exit slot (design 0016, D3); each flag adds outputs
        names = engine_py.broker_output_names(params)
        floats = FLOAT_PRICES | {"avg_price"} if scaled else FLOAT_PRICES  # a scaling broker's average is a price
        types = tuple(price if BROKER_TYPE[n] == Price and n not in floats else BROKER_TYPE[n] for n in names)
        node = Expr("broker", broker_args, params, types[0], None)
        node.out_types = types
        outs = [node] + [Expr("slot", (node,), (float(j),), ty, None) for j, ty in enumerate(types) if j]
        out = dict(zip(names, outs))
        if self.capacity is not None:
            # design 0021: the bar's volume, and the open reference read at this close (it caps the next open's
            # fills): the live intents' max_qty and res.capacity read them
            out["volume"], out["open_volume"] = volume, latched
            if lot_known is not None:
                out["lot"] = lot_known
        if delist is not None:
            # the account: every sleeve's latest equity / cash, summed in lane order (design 0004, D7)
            nan = (Expr("const", (), (math.nan,), Category, None), Expr("const", (), (math.nan,), Bool, None))
            for name, src in ACCOUNT_OUTPUTS.items():
                out[name] = Expr("cs_account", (out[src], *nan), (float(self.sleeves), self.sleeve), Notional, None)
        return out

    def _charges_funding(self, o: Orders) -> bool:
        """Whether the broker can charge funding: a series (``Orders(funding=)``) or the constant ``funding_pct``."""
        return self._financing_params is not None and (o.funding is not None or self._financing_params[2] != 0.0)

    def _roll_block(self, price) -> tuple | None:
        """Design 0038 phase 2's roll block: whether `roll_costs` is given, its adverse move, commission rate, per
        unit and per order, its percents summed and the off-grid constants, `roll_fill`, and whether the margin is
        per contract (its rates are divided by the roll's factor at the fill). None after a report."""
        mode = 1.0 if self.roll_fill == "spread" else 0.0
        per = 1.0 if isinstance(self.margin, PerContractMargin) else 0.0
        rc = self.roll_costs
        if rc is None:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mode, per)
        loc = self._input_loc("open")
        percent = _percent_costs(rc, loc)
        if percent is None:
            return None
        costs = _adverse_cost(rc, price.tick, loc, off_grid=bool(percent))
        if costs is None:
            return None
        adv, a_s, a_h = costs
        fs, fh = percent or (0.0, 0.0)
        return (1.0, adv, rc.commission_pct / 100.0, float(rc.commission_per_unit), float(rc.commission_per_order),
                fs + fh, a_s + a_h, mode, per)

    def _management(self, o: Orders, price) -> tuple | None:
        """Design 0036 phase 2's block: ((fill bar, trail, the activation level's mode, breakeven moves the stop,
        the offset's mode), (the activation level, the offset)), each 0 and a NaN constant when unused; None
        after a report (W0232)."""
        nan = Expr("const", (), (math.nan,), Price, None)
        fb = o.exits_on_fill_bar
        if not isinstance(fb, (bool, np.bool_)):
            report(Diagnostic("W0232", f"exits_on_fill_bar={fb!r} must be True or False", None, "exits_on_fill_bar",
                              ["a constant: `True` lets the stop and target act on the bar the entry filled "
                               "(design 0036, D6)"]))
            return None
        if isinstance(o.target, Trail):
            report(_diag("`trail()` is a stop, not a target", None, "target",
                         ["give it as `stop=trail(distance)` (design 0036, D7)"]))
            return None
        trailing = isinstance(o.stop, Trail)
        act_mode, act = 0.0, nan
        if trailing:
            d = o.stop.distance
            r = d.r if isinstance(d, FromEntry) else d
            if isinstance(r, (int, float, np.integer, np.floating)) and not isinstance(r, bool) and not r >= 0.0:
                report(Diagnostic("W0232", f"trail() has a negative distance ({r!r})", None, "trail",
                                  ["the distance is how far behind the best price the stop trails: a price, or "
                                   "`from_entry(r)` with `r` a fraction of the fill price, at least 0 (design "
                                   "0036, D7)"]))
                return None
            if o.stop.activate is not None:
                act_mode, act = self._level(o.stop.activate, "trail(activate=)", price)
        be_stop, off_mode, off = False, 0.0, nan
        b = o.breakeven
        if isinstance(b, Breakeven):
            if b.moves not in ("stop", "target"):
                report(Diagnostic("W0232", f"Breakeven(moves={b.moves!r}) is not an option", None, "breakeven",
                                  ['`moves="stop"` floors the stop at the entry price once the trigger trades; '
                                   '`moves="target"` is `breakeven=level`, which moves the target (design 0036, '
                                   "D8)"]))
                return None
            zero = b.offset is None or (isinstance(b.offset, (int, float)) and not isinstance(b.offset, bool)
                                        and b.offset == 0.0)
            if b.moves == "target" and not zero:
                report(Diagnostic("W0232", "Breakeven(moves=\"target\") takes no offset", None, "breakeven",
                                  ['it moves the target to the entry price itself (TASC\'s rule); an offset is for '
                                   '`moves="stop"` (design 0036, D8)']))
                return None
            be_stop = b.moves == "stop"
            if be_stop and not zero:
                off_mode, off = self._level(b.offset, "Breakeven(offset=)", price)
        return (float(bool(fb)), float(trailing), act_mode, float(be_stop), off_mode), (act, off)

    def _entry_order_args(self, o: Orders, et, resting: bool) -> tuple | None:
        """Design 0036's ``(expire, cancel)``: ``expire`` as a param (0 for none), ``cancel`` a Bool series or
        None; None after a report (W0232)."""
        if (o.expire is not None or o.cancel is not None) and not resting:
            what = "expire=" if o.expire is not None else "cancel="
            report(Diagnostic("W0232", f"`{what}` needs a resting entry", None, what,
                              ["a market entry fills at the next open and never rests: give a resting entry type, "
                               "`limit(price)`, `stop(price)` or `stop_limit(stop, limit)` (design 0036, D3)"]))
            return None
        expire = 0.0
        if o.expire is not None:
            n = o.expire
            ok = (isinstance(n, (int, np.integer)) and not isinstance(n, bool)
                  or isinstance(n, (float, np.floating)) and float(n).is_integer())
            if not ok or not 1 <= n <= engine_py.MAX_EXPIRE:
                report(Diagnostic("W0232", f"expire={n!r} is out of range", None, "expire",
                                  ["`expire` is a whole number of bars from 1 to 2^16 (65536), a constant: "
                                   "`expire=1` is good for the next bar only (design 0036, D3)"]))
                return None
            expire = float(n)
        if isinstance(et, StopLimit) and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                             for x in (et.stop, et.limit, o.entry)):
            side = 1.0 if o.entry > 0 else -1.0 if o.entry < 0 else 0.0
            if (side > 0.0 and et.limit < et.stop) or (side < 0.0 and et.limit > et.stop):
                report(Diagnostic("W0232", f"stop_limit({et.stop!r}, {et.limit!r}) has its limit on the wrong side "
                                           "of its stop", None, "stop_limit",
                                  ["a buy stop-limit's limit is at or above its stop (it caps the price paid), a "
                                   "sell's at or below it (design 0036, D2)"]))
                return None
        cancel = None
        if o.cancel is not None:
            cancel = self._series(o.cancel, "cancel", Bool, 0.0)
            if cancel is None:
                return None
        return expire, cancel

    def _margin_args(self, o: Orders) -> tuple:
        """Design 0022's broker args: (margin args, financing args after `t`), or (None, None) after a report.
        An empty margin slot is a constant NaN (the decorator's constants); the borrow slot without a series is
        the constant ``borrow_pct`` (so no short is refused), the funding slot without one a constant 0."""
        margin_given = o.initial_margin is not None or o.maintenance_margin is not None
        if margin_given and self.margin is None:
            report(_diag("`initial_margin=` and `maintenance_margin=` need `margin=`", None, "margin",
                         ["give the strategy `margin=Margin(initial=..., maintenance=..., liquidation_fee_pct=...)` "
                          "(design 0022): the series override its rates bar by bar"]))
            return None, None
        if o.borrow is not None and self.borrow_pct is None:
            report(_diag("`Orders(borrow=)` needs `borrow_pct=` on the strategy", None, "borrow",
                         ["`borrow_pct` is the rate a short already open accrues at where the series is NaN "
                          "(not borrowable, design 0022, D9): e.g. `@strategy(..., borrow_pct=5.0)`"]))
            return None, None
        if o.funding is not None and self.bar is None:
            report(_diag("`Orders(funding=)` needs `bar=` on the strategy", None, "funding",
                         ["`bar=` is the bar length (e.g. `bar=\"1D\"`): it says which bar a settlement belongs to "
                          "(design 0022, D10)"]))
            return None, None
        if o.funding is not None:
            self._funding_used = True
            if self._financing_params is None:  # `bar=` and a funding series, and nothing else: funding alone
                self._financing_params = (0.0, 0.0, 0.0, 0.0, float(_duration_us(self.bar, "bar")))
        margin_args = ()
        if self.futures is not None and (o.funding is not None or o.borrow is not None):
            report(_diag("a futures strategy has no borrow or funding", None, "funding" if o.funding is not None
                         else "borrow", ["futures are margined, not financed (design 0038, D7): leave "
                                         "`Orders(funding=)` and `Orders(borrow=)` out"]))
            return None, None
        if isinstance(self.margin, PerContractMargin):  # design 0038, D7: dollars per contract, as 0022's rates
            if margin_given:
                report(_diag("`Margin.per_contract` and `Orders(initial_margin=, maintenance_margin=)` both give the "
                             "margin", None, "margin", ["give it once: dollars per contract in `Margin.per_contract`"]))
                return None, None
            i, m = self.margin.dollars()
            pv = float(self.size_used.point_value)
            return ((i / pv) / self._margin_close, (m / pv) / self._margin_close), ()
        if self.margin is not None:
            im = self._series(o.initial_margin, "initial_margin", Ratio, math.nan)
            mm = self._series(o.maintenance_margin, "maintenance_margin", Ratio, math.nan)
            if im is None or mm is None:
                return None, None
            margin_args = (im, mm)
        fin_args = ()
        if self._financing_params is not None:
            constant = 0.0 if self.borrow_pct is None else float(self.borrow_pct)
            b = self._series(o.borrow, "borrow", Ratio, constant)
            f = self._series(o.funding, "funding", Price, 0.0)
            if b is None or f is None:
                return None, None
            fin_args = (b, f)
        return margin_args, fin_args

    def _signature(self, annotation_locals=None):
        if self._resolved_signature is None:
            self._resolved_signature = super()._signature(annotation_locals)
        inputs, _ret, diags, where = self._resolved_signature
        if self._entries_from_data:
            inputs = inputs + [(self.ENTRY_INPUT, Ratio)]
        if self.sleeves:
            inputs = inputs + [(self.DELIST_INPUT, Bool)]
        if self._financing_params is not None or (self.bar is not None and not self._no_clock) or \
                self._costs_clock or _has_timetable(self.costs) or self.account_rules is not None:
            # design 0022: the broker accrues on the clock: the strategy's own Time input, else a hidden one
            # (the frame's DatetimeIndex, the panel's timestamps, the live panel's `t`). With `bar=` alone, the
            # clock is provisional: `__init__` drops it if the rules return no `funding=`
            own = [n for n, ty in inputs if ty is not None and ty.is_time and not n.startswith("_")]
            if own:
                self._time_name = own[0]
            else:
                inputs = inputs + [(self.TIME_INPUT, Time)]
                self._time_name = self.TIME_INPUT
        if self.splits:
            check_split_of(self.name, inputs)
            inputs = inputs + [(self.SPLIT_INPUT, Ratio)]  # `_run_fn` takes the last ones first
        if self.dividends is not None:
            check_cash_of(self.name, inputs)
            inputs = inputs + [(self.CASH_INPUT, Price)]
        if self.futures is not None:  # design 0038, phase 2: the roll block's args, after every other input
            price = dict((n, ty) for n, ty in inputs).get("open") or Price
            inputs = inputs + [("_roll", Ratio), ("_roll_old_open", price), ("_expire", Ratio)]
            if isinstance(self.margin, PerContractMargin):
                inputs = inputs + [(self.MARGIN_CLOSE, Ratio)]
        return inputs, None, diags, where  # the return annotation is `Orders`

    @property
    def _given_size(self):
        """The decorator's size, or None when it had none (the rules may give one: ``Orders(size=)``)."""
        return self.size if self._size_given else None

    def with_entries(self) -> "Strategy":
        """The same strategy (exits, levels, sizing, costs) with its entries
        replaced by an extra input column, ``_entry`` (+1, -1, 0). Used by
        ``weir.research.random_entry_control``."""
        return Strategy(self.fn, f"{self.name}_entries", fills=self.fills, size=self._given_size, costs=self.costs,
                        capital=self.capital, sleeves=self.sleeves, capacity=self.capacity, margin=self.margin,
                        borrow_pct=self.borrow_pct, cash_pct=self.cash_pct, funding_pct=self.funding_pct,
                        funding_every=self.funding_every, bar=self.bar, account_rules=self.account_rules,
                        restated=self._restated_arg, futures=self.futures, splits=self.splits, dividends=self.dividends,
                        _entries_from_data=True, size_at=self.size_at, lot=self.lot,
                        roll_costs=self.roll_costs, roll_fill=self.roll_fill,
                        _resolved_signature=self._resolved_signature, _cost_scale=self._cost_scale,
                        _costs_x=self._costs_x, _delay=self._delay, _worst_fill=self._worst_fill)

    def _stressed(self, costs_x=1, delay=0, worst_fill=False, capacity=None) -> "Strategy":
        """Design 0026, D3: the same rules under a stress on the broker alone. ``costs_x`` multiplies every
        constant cost (``Costs._scaled``) and, through the broker's ``scale``, every cost series and timetable,
        whether the costs are the decorator's or the rules' ``Orders(costs=)``, and a futures strategy's
        ``roll_costs`` (design 0026, §12). ``delay``: every order reaches the broker that many bars later (D4;
        added to a delay the strategy already has). ``worst_fill``: market orders and stops fill at the bar's
        worst price (D6; a backtest only: ``live()`` and ``save()`` refuse it). ``capacity``: design 0021's volume
        cap, in place of the strategy's own (D9); it needs a ``volume`` input. The rule nodes are the baseline's,
        node for node; only the broker line differs, and with a cap the strategy didn't have, the open reference
        the broker then reads and the bar's volume among the outputs. Carried through ``with_entries()``."""
        if isinstance(costs_x, bool) or not isinstance(costs_x, (int, float, np.integer, np.floating)) \
                or not 0 < costs_x < math.inf:
            raise ValueError(f"costs_x must be a finite number above 0, not {costs_x!r}")
        if isinstance(delay, bool) or not isinstance(delay, (int, np.integer)) or \
                not 0 <= delay + self._delay <= engine_py.MAX_DELAY:
            raise ValueError(f"delay must be a whole number of bars from 0 to {engine_py.MAX_DELAY}, not {delay!r}")
        worst_fill = bool(worst_fill) or self._worst_fill
        if self.futures is not None and (delay or worst_fill):
            raise ValueError(engine_py.STRESSED_ROLL)
        k = float(costs_x)
        roll_costs = self.roll_costs._scaled(k) if isinstance(self.roll_costs, Costs) else self.roll_costs
        return Strategy(self.fn, self.name, fills=self.fills, size=self._given_size, costs=self.costs._scaled(k),
                        capital=self.capital, sleeves=self.sleeves,
                        capacity=self.capacity if capacity is None else capacity, margin=self.margin,
                        borrow_pct=self.borrow_pct, cash_pct=self.cash_pct, funding_pct=self.funding_pct,
                        funding_every=self.funding_every, bar=self.bar, account_rules=self.account_rules,
                        annotation_locals=self._annotation_locals, restated=self._restated_arg, futures=self.futures,
                        splits=self.splits, dividends=self.dividends, roll_costs=roll_costs, roll_fill=self.roll_fill,
                        size_at=self.size_at, lot=self.lot,
                        _entries_from_data=self._entries_from_data, _resolved_signature=self._resolved_signature,
                        _cost_scale=self._cost_scale * k, _costs_x=self._costs_x * k,
                        _delay=self._delay + int(delay), _worst_fill=worst_fill)

    def with_futures(self, futures) -> "Strategy":
        """The same rules on another futures chain (design 0038, §5.1): ``momentum.with_futures(Futures(MNQ,
        bar="1h"))`` trades MNQ, with its point value in every size and P&L. A ``contracts(n)`` size keeps its
        count; one that named a point value takes the new spec's. **Provisional:** it may change in a 1.x feature
        release."""
        size = self._given_size
        if size is not None and size.named:
            size = Size(size.mode, size.value)
        return Strategy(self.fn, self.name, fills=self.fills, size=size, costs=self.costs,
                        capital=self.capital, sleeves=self.sleeves, capacity=self.capacity, margin=self.margin,
                        borrow_pct=self.borrow_pct, cash_pct=self.cash_pct, funding_pct=self.funding_pct,
                        funding_every=self.funding_every, bar=self.bar, account_rules=self.account_rules,
                        annotation_locals=self._annotation_locals, restated=self._restated_arg, futures=futures,
                        size_at=self.size_at, lot=self.lot,
                        roll_costs=self.roll_costs, roll_fill=self.roll_fill)

    def _trace(self, args, ret_ty, where):
        out, diags = super()._trace(args, ret_ty, where)
        if out is None and not diags:  # _run_fn reported nothing but failed: should not happen
            diags.append(_diag(f"strategy `{self.name}` could not be compiled", None, "", []))
        return out, diags

    def __call__(self, *args):
        raise TypeError(f"`{self.name}` is a strategy; use `{self.name}.backtest(data)` or `{self.name}.live()`")

    def backtest(self, data=None, *, engine: str | None = None, **cols) -> "Result":
        """Run over full history. ``data`` is a pandas, Polars or Arrow frame, or a dict
        of columns. Returns a ``Result``, whose tables are always pandas.

        Several instruments (a *panel*: a long frame indexed by (timestamp,
        instrument), or one wide frame per input, as for signals) need
        ``sleeves=``. Each instrument trades its own sleeve with its own broker
        on its own bars, and the result is a ``PanelResult``."""
        self._reject_universe(cols)
        if (res := self._chunked_backtest(data, engine, cols)) is not None:
            return res
        data, recorder = ledger.enter(self, data, cols)  # a tracked dataset (design 0027)
        if (chain := self._chain_backtest(data, engine, cols)) is not None:
            return chain[0]
        kind = panel.kind(data, self._bar_cols(cols))
        if kind is not None:
            return ledger.done(recorder, self._backtest_strategy_panel(kind, data, cols, engine))
        layout = self._prepare_single(data, cols)
        eng = _engine(engine, self.ir)
        out = self._run(layout, eng)
        self._data_warnings(layout)
        self._adjust_warnings(layout, out)
        bars = self._shape(out, layout.index, native=False)
        by_name = dict(zip([n for n, _ in self.inputs], layout.arrays))
        kept = kept_prices(self, by_name, layout, eng)
        res = Result(bars, self, prices=kept, split=by_name.get(self.SPLIT_INPUT),
                     dividend=by_name.get(self.CASH_INPUT))
        res._events_later = self._event_rows_later(layout)
        self._broker_warnings(res)
        self._fill_warnings(bars, layout)
        return ledger.done(recorder, res)

    def _fill_warnings(self, bars, layout) -> None:
        """W0934 (design 0028, D6): fills on bars with zero or missing volume."""
        checks.warn(checks.strategy_fills(lambda name: bars[name].to_numpy(), layout.cache.get("checks"),
                                          self.capacity, slots=scaling.slot_count(self._broker_names)))

    @property
    def _fills_bars(self) -> bool:
        """Design 0028: a strategy checks the bars it fills on, except a probe of
        ``with_entries()`` (``random_entry_control``'s runs): the strategy's own
        backtest has already warned about the same data."""
        return not self._entries_from_data

    @property
    def _entries_from_probe(self) -> bool:
        return self._entries_from_data

    def _broker_warnings(self, res, stacklevel=4) -> None:
        """The broker's runtime warnings, once per backtest: W0952 to W0955 (design 0036), capacity's (0021), margin's
        and financing's (0022)."""
        _warn_stop_limits(self, res.bars, stacklevel)
        order_checks.warn(self, res, stacklevel)
        if self.ir.sizing:
            _warn_sizing(self, res.bars, stacklevel)
        if self.ir.scaling:
            scaling.warn_merged(self, res.bars, stacklevel)
        if self.ir.cost_series:
            _warn_cost_series(self, res, stacklevel)
        if self.capacity is not None:
            _warn_fill_bar(self, stacklevel)
            _warn_capacity(self, res.capacity, stacklevel)
        if self.margin is not None or self._financing_params is not None:
            _warn_margin(self, res.margin, stacklevel)
            _warn_bar_spacing(self, res._times_us(), stacklevel)
        if self._account_params is not None:
            from .account_rules import warn
            warn(res, stacklevel)

    def _read(self, data, cols):
        if self.sleeves and self.DELIST_INPUT not in cols and not _has_column(data, self.DELIST_INPUT):
            cols = {**cols, self.DELIST_INPUT: np.zeros(_length(data, cols))}  # one instrument: it never delists
        try:
            return super()._read(data, cols)
        except KeyError as e:
            if self._time_name != self.TIME_INPUT or f"`{self.TIME_INPUT}`" not in str(e):
                raise
            what = [n for n, v in (("borrow_pct=", self.borrow_pct), ("cash_pct=", self.cash_pct),
                                   ("funding_pct=", self.funding_pct)) if v is not None] or ["Orders(funding=)"]
            raise KeyError(f"`{self.name}` charges financing ({', '.join(what)}; design 0022), which accrues on "
                           "the bars' times: pass a frame with a DatetimeIndex (or a panel indexed by timestamp), "
                           "or give the strategy a `t: Time` input of its own") from None

    def _panel_defaults(self, long, g) -> None:
        """The delisting flags, unless given: an instrument whose last row comes
        before the panel's last timestamp delists on that row. With splits, each
        instrument's ``_split`` (and, with dividends, ``_cash``) from ``actions=`` (design 0020), unless given."""
        split_defaults(self, long, g)
        if not self.sleeves or self.DELIST_INPUT in long.src:
            return
        long.src[self.DELIST_INPUT] = delist_flags(g)

    # --- design 0020, phase 3: the broker's `_split` -------------------------------------------------------------
    def _bar_cols(self, cols) -> dict:
        return super()._bar_cols(split_bar_cols(self, cols))

    def _prepare_single(self, data, cols):
        cols = split_single(self, data, cols)
        layout = super()._prepare_single(data, cols)
        check_split(self, layout)
        return layout

    def _prepare_panel(self, kind, data, cols, warn_level: int = 4):
        cols = split_panel(self, data, cols)
        try:
            layout = super()._prepare_panel(kind, data, cols, warn_level)
        finally:
            self._split_table = None
        check_split(self, layout)
        return layout

    def _backtest_strategy_panel(self, kind, data, cols, engine) -> "PanelResult":
        if not self.sleeves:
            raise ValueError(f"`{self.name}` got several instruments (a panel), but has no sleeves: give the "
                             f"strategy `sleeves=n` (each instrument trades capital / n with its own broker; "
                             f"design 0004, D7), e.g. `@strategy(..., sleeves=<number of instruments>)`")
        res, layout = self._run_panel(kind, data, cols, engine)
        long, g = layout.long, layout.g
        if len(g.lanes) > self.sleeves:
            raise ValueError(f"`{self.name}` has {self.sleeves} sleeves, but the panel has {len(g.lanes)} instruments; "
                             f"each instrument needs a sleeve of its own: use `sleeves={len(g.lanes)}` or more")
        import pandas as pd
        bars = pd.DataFrame(self._pad(res).T, columns=self.bar_columns, index=long.index, copy=False)
        out = PanelResult(bars, self, long, g, prices=long_prices(self, long, layout, _engine(engine, self.ir)),
                          split=long.src.get(self.SPLIT_INPUT) if self.splits else None,
                          dividend=long.src.get(self.CASH_INPUT) if self.dividends is not None else None)
        out._events_later = self._event_rows_later(layout)
        self._broker_warnings(out, 5)
        self._fill_warnings(bars, layout)
        return out

    def _live_inner(self, clock, program):
        """The live strategy a futures chain feeds (``weir.futures.LiveChain``), on ``program`` (an
        engine program on the chain's contract table)."""
        return LiveStrategy(self, program.stream(), clock)

    def live(self, *, universe=None, engine: str | None = None, clock=None, contracts=None, instrument=None):
        """Per-bar intents and expected fills, one bar per ``update``.

        A futures strategy (design 0038) runs live on contract bars:
        ``live.update(t, bars={"NQZ26": {...}, "NQH27": {...}})``, with the
        spec's contract table (``contracts=`` gives another; provisional, as
        ``futures=`` is); see :class:`weir.futures.LiveChain`.

        With ``universe=[...]`` (a strategy with ``sleeves=``), a live panel:
        ``update(t, {instrument: bar})`` takes one cross-section of finished
        bars and returns a ``PanelStep`` (a ``Step`` per instrument, and the
        account). See :class:`weir.live.LivePanelStrategy`.

        ``clock`` (design 0023, D3): for a signal with an event input, a
        function returning the time now (seconds since the epoch, as
        ``time.time``, the default, or a datetime); an ``update(t)`` it says
        came before the row's end warns W0919, once.

        ``instrument`` names the market a single instrument's strategy trades,
        such as ``"EUR_USD"``. It is part of its orders' ids (design 0031),
        so give it when you send them: without it the strategy's own name is
        used, and one strategy live on two markets gives both the same ids.
        The ids need a ``Time`` input, so a strategy without one refuses it."""
        if instrument is not None and (universe is not None or self.futures is not None):
            raise TypeError(f"`{self.name}`: `instrument=` names a single instrument's strategy"
                            + ("; a live panel's instruments are its `universe=`" if universe is not None else ""))
        if instrument is not None and (not isinstance(instrument, str) or not instrument):
            raise TypeError(f"`{self.name}`: `instrument=` is a name such as \"EUR_USD\", not {instrument!r}")
        if instrument is not None and not any(ty.is_time for _, ty in self.inputs):
            raise TypeError(f"`{self.name}`: `instrument=` names its orders' ids, and without a `Time` input they have none: "
                            "add one (`t: weir.Time`), or leave `instrument=` out")
        if self.futures is not None:  # design 0038, phase 2: contract bars through the chain stage
            from . import futures
            return futures.live(self, engine, clock, contracts)
        if self.capacity is not None and self.capacity.open_from == "fill_bar":
            raise ValueError(f"`{self.name}` has Capacity(open_from=\"fill_bar\"), which caps fills at the open by "
                             "volume that trades after the open: a backtest-only lookahead no live process can trade "
                             "(design 0021, D1). Use the default open_from=\"decision\" live")
        if self._worst_fill:
            raise ValueError(f"`{self.name}` fills at each bar's worst price, which is known only when the bar has "
                             "closed: a bound for a backtest, not a rule a live process can trade (design 0026, D6). "
                             "Run the strategy itself live")
        program = self._program(_engine(engine, self.ir))
        if universe is not None:
            if not self.sleeves:
                raise ValueError(f"`{self.name}` has no sleeves: a live panel (several instruments) needs "
                                 f"`@strategy(..., sleeves=n)`; each instrument trades capital / n with its own "
                                 "broker (design 0004, D7)")
            from .live import LivePanelStrategy
            return LivePanelStrategy(self, program.panel_stream(), universe, clock)
        live = LiveStrategy(self, program.stream(), clock)
        live._instrument = instrument
        return live

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir strategy {self.name}({ins}), {len(self.ir.nodes)} nodes>"


def strategy(fn=None, *, name=None, fills="tradingview", size=None, costs=None, capital=10_000.0, sleeves=None,
             capacity=None, margin=None, borrow_pct=None, cash_pct=None, funding_pct=None, funding_every=None,
             bar=None, account_rules=None, restated=None, futures=None, splits=False, dividends=None,
             roll_costs=None, roll_fill="legs", size_at="fill", lot=None):
    """Compile a function returning ``Orders`` into a strategy.

    ``size``: ``units(n)`` (default 1), ``contracts(n, point_value=)``,
    ``notional(x)``, ``percent_of_equity(p)`` or ``risk(amount)``.
    ``costs``: a ``Costs``. ``capital``: starting cash. A size that changes
    bar by bar goes in the rules: ``Orders(size=risk(x))`` (design 0036, D4),
    and ``size=`` is then left out.

    ``size_at="decision"`` (design 0036, D5) fixes each entry's quantity when
    it is decided, at that bar's close, as a real broker needs: a market entry
    is priced at the close, a limit or stop entry at its own level, both with
    their costs, and ``percent_of_equity`` reads the equity at that close.
    The live intents carry the quantity (``qty``) and ``res.bars`` has it as
    ``entry_size``. Only ``capacity=``, ``margin=`` and account rules can
    still cut it at the fill. ``"fill"`` (the default) sizes at the fill.

    ``lot``: the smallest quantity traded, e.g. ``lot=1`` for whole shares, or
    the name of a ``Volume`` input with each instrument's lot: every entry's
    size is rounded toward zero to whole lots, and one that rounds to 0 places
    nothing (W0953). An entry that a volume cap (``capacity=``) or the initial
    margin (``margin=``) cuts at the fill is rounded down to whole lots again;
    an exit is never rounded.

    ``sleeves``: run on many instruments (design 0004, D7). Each instrument
    gets its own broker and a fixed sleeve of ``capital / sleeves``; the
    account is the sum of the sleeves. Needed for a panel (several
    instruments); at most ``sleeves`` instruments may appear.

    ``capacity``: a ``Capacity`` caps each bar's fills by its volume and
    charges price impact (design 0021); the strategy needs a ``volume: Volume``
    input. Without it (the default), fills are unlimited, as before.

    ``margin``: a ``Margin`` (design 0022): initial margin cuts entries to
    what the equity supports, and a position whose equity reaches the
    maintenance requirement is liquidated in full on the bar's adverse
    extreme. Each sleeve is its own margin account.

    Financing (design 0022), each charged at the close it belongs to and
    included in the trade's P&L: ``borrow_pct`` (percent a year on a short's
    notional), ``cash_pct`` (percent a year on a long's borrowed cash,
    ``max(0, notional - equity)``), ``funding_pct`` with ``funding_every`` (a
    constant perpetual funding rate, percent per settlement on a UTC grid,
    positive when longs pay), and ``bar`` (the bar length, e.g. ``"1D"``;
    needed by any funding). Without margin or financing (the default) the
    account can go below zero and holding costs nothing, as before.

    ``account_rules``: an ``AccountRules`` (design 0037, ``weir.account_rules``):
    a prop firm's evaluation rules (a daily loss limit, a trailing drawdown,
    contract and trade limits, a flat-by time, a profit target), enforced by
    the broker on the bar's path; ``res.evaluation`` gives the verdict. Needs
    ``bar=``; one instrument, no sleeves; the Python engine only until the
    design's phase 2.

    ``restated="allow"``: rules may read a ``vintage="restated"`` event
    table (design 0023, D6), for research only: the result is marked
    (``Result.restated``, ``stats()``), and ``save()`` refuses it (W0221).

    ``splits=True`` (design 0020, phase 3): the broker rescales across
    splits. On a bar where a split of ``q`` new shares per old takes effect
    the position becomes ``q`` times as many shares and its average price,
    stop, target and resting levels are divided by ``q``; cash and equity
    don't change. The bar's ``q`` is the input ``_split`` (1 elsewhere): a
    backtest derives it from ``actions=`` (``weir.actions.split_column``)
    unless the data has the column, and live takes it on ``update`` or
    derives it from the actions pushed with ``live.event("actions", ...)``.
    A strategy that uses ``adjusted()`` always has it. Trades get a
    ``split_ratio`` column.

    ``dividends="cash"`` (design 0020, phase 4): on the bar of a dividend's
    ex-date, before its open's fills, a long is paid the dividend per share
    on every share it holds and a short pays it, in cash; the money is in
    the trade's P&L, and stops, targets and resting levels don't move. The
    bar's dividend is the input ``_cash`` (0 elsewhere), taken from
    ``actions=``, the data or live pushes as ``_split`` is
    (``weir.actions.cash_column``). Trades get a ``dividends`` column, the
    part of their P&L it is. It turns ``splits=True`` on, since the same
    table has the splits. Without it (the default), dividends pay
    nothing, as on TradingView.

    ``futures``: a ``weir.futures.Futures`` (design 0038): the strategy runs
    on a futures chain (``backtest(chain)``), with the spec's point value in
    every size and the spec's tick on its prices. The broker rolls a position
    at the next open after each roll decision (D5): the old contract is sold
    (bought, a short) at its open and the same count of the next one bought
    (sold) at its open, each leg with the strategy's ``costs``, and every
    price level moves with it (times the roll's factor, back on the tick
    grid). Sizes are whole contracts, rounded toward zero (D7), and
    ``Margin.per_contract`` gives margin in dollars per contract. A trade
    spans its rolls: ``res.trades`` has ``rolls``, ``roll_costs``,
    ``entry_contract`` and ``exit_contract``. ``roll_costs``: a ``Costs``
    for the roll's legs in place of ``costs`` (constant fields only).
    ``roll_fill="spread"`` fills both legs at the opens and charges one
    ``roll_costs`` for the pair, as a calendar-spread order (W0242 without
    ``roll_costs``). **Provisional:** ``futures=``, ``roll_costs=`` and
    ``roll_fill=`` may change in a 1.x feature release; saved futures programs
    keep working."""
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Strategy(f, name, fills=fills, size=size, costs=costs, capital=capital, sleeves=sleeves,
                            capacity=capacity, margin=margin, borrow_pct=borrow_pct, cash_pct=cash_pct,
                            funding_pct=funding_pct, funding_every=funding_every, bar=bar,
                            account_rules=account_rules, annotation_locals=annotation_locals, restated=restated,
                            futures=futures, splits=splits, dividends=dividends, roll_costs=roll_costs, roll_fill=roll_fill,
                            size_at=size_at, lot=lot)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)


# --- results ----------------------------------------------------------------------
def trades_from_bars(bars, capacity=False, split=None) -> tuple:
    """(trades, open_trade), derived from the broker's per-bar columns. A trade still
    open at the end is left out (``Result.open_trade`` has it). With ``capacity``
    (design 0021, §3.3) an exit closes a trade only when the position after it
    is 0, and the table has an ``exit_fills`` column. With ``split``, each bar's
    split (a broker with design 0020's flag bit 1), the table has a
    ``split_ratio`` column: the product of the splits a trade was held across,
    those after its entry bar up to its exit bar (a split applies before the
    bar's fills), so ``qty * split_ratio`` is the quantity it exited. A futures
    strategy's rolls (design 0038): ``roll_fills``."""
    import pandas as pd

    index = bars.index
    at = None if index is None or isinstance(index, pd.RangeIndex) else index.__getitem__
    n = len(bars)
    if scaling.is_scaled(bars):  # design 0036, phase 5
        return scaling.trade_table(lambda c: bars[c].to_numpy(), bars, at, split)
    # bars without the second exit slot (a frame built elsewhere) have an empty one
    cols = [bars[c].to_numpy() if c in bars else np.full(n, _EMPTY_EXIT2.get(c, math.nan)) for c in _TRADE_COLUMNS]
    if capacity:
        exit_qty = [bars[c].to_numpy() if c in bars else np.full(n, math.nan) for c in _EXIT_QTY_COLUMNS]
        return _capacity_trade_table(*cols, *exit_qty, at, split=split)
    rolls = roll_fills(lambda c: bars[c].to_numpy() if c in bars else None)
    if rolls is None:
        return _trade_table(*cols, at, split=split)
    cols[5:8] = rolls.exit2
    df, open_trade = _trade_table(*cols, at, split=split, first=rolls.first)
    unknown = np.isinf(df["exit_price"].to_numpy(dtype=float))
    df.loc[unknown, "exit_price"], df.loc[unknown, "reason"] = math.nan, "unknown"
    return df, open_trade


class roll_fills:
    """The bars whose fills aren't in the usual order, from a strategy's columns (``col(name)``: an array, or None):
    a futures strategy's (design 0038, §4.1), and one with account rules' (design 0037). None when it has none, as
    every other strategy.

    On an entry's bar a stop, a target or a liquidation is normally the new position's, so it comes after the entry. But
    a position held into a roll's bar can be closed by one at the old contract's open, and a waiting entry then fill in
    the new contract. An account rule broken at a close (by a financing cost) closes the position at the next open, and
    an entry asked for at that close can fill there after it. ``first``: the bars where the exit in the first slot came
    before the entry: those a position was held into (or, with account rules, held after: an exit after the entry would
    have closed it). If the new position closed on such a bar too, a broker with one exit slot has no column for that exit:
    ``exit2`` (the second slot's price, reason and P&L) then holds a price of infinity, a mark for "not known", and the
    P&L the cash shows (NaN when the columns don't reach back to a bar without a position)."""

    def __new__(cls, col):
        rolls = col("roll_old_price") is not None
        if not rolls and col("flat_gap") is None:
            return None
        entry, x1, position = (np.asarray(col(c), dtype=float) for c in ("entry_price", "exit_price", "position"))
        n = len(entry)
        held = np.r_[False, position[:-1] != 0.0] if n else np.zeros(0, dtype=bool)
        if not rolls:  # held after the bar too: these bars may begin with the one a position was closed on
            held |= position != 0.0
            if col("exit2_price") is not None:
                held |= ~np.isnan(np.asarray(col("exit2_price"), dtype=float))
        first = held & ~np.isnan(entry) & ~np.isnan(x1) & engine_py.after_entry_mask(col("exit_reason"))
        if not first.any():
            return None
        self = super().__new__(cls)
        self.first = first
        px, why, pnl = (np.full(n, _EMPTY_EXIT2.get(c, math.nan)) if col(c) is None else np.array(col(c), dtype=float)
                        for c in ("exit2_price", "exit2_reason", "exit2_pnl"))
        cash, booked = np.asarray(col("cash"), dtype=float), np.asarray(col("trade_pnl"), dtype=float)
        for t in np.flatnonzero(first & (position == 0.0) & np.isnan(px)):
            # flat now and on the last flat bar before: the cash moved by the P&L of the trades closed between
            before = np.flatnonzero(position[:t] == 0.0)
            if not len(before):  # held since before these bars
                px[t] = math.inf
                continue
            flat = int(before[-1])
            if rolls:
                known = np.nansum(booked[flat + 1:t + 1]) + np.nansum(pnl[flat + 1:t + 1])
            else:  # one by one, so a paper run's trades, which keep only the sum, come to the same bits
                known = 0.0
                for a, b in zip(booked[flat + 1:t + 1].tolist(), pnl[flat + 1:t + 1].tolist()):
                    known = known + (a if a == a else 0.0) + (b if b == b else 0.0)
            px[t], pnl[t] = math.inf, (cash[t] - cash[flat]) - known
        self.exit2 = (px, why, pnl)
        return self


def held_ratio(split, e, x) -> float:
    """The product of the splits after bar ``e`` up to bar ``x`` (design 0020): the shares one share entered on
    ``e`` became by ``x``, multiplied in time order."""
    return math.prod(float(v) for v in split[e + 1:x + 1]) if x > e else 1.0


def dividends_paid(position, split, dividend, point_value) -> np.ndarray:
    """The money each bar's dividend moved (design 0020, phase 4), as ``Broker._pay_dividend`` computes it: on the units
    held into the bar, after its split; below 0 for a short. ``position``: the units after each bar."""
    out = np.zeros(len(position))
    for t in np.flatnonzero(np.asarray(dividend, dtype=float) != 0.0).tolist():
        if t > 0:
            units = float(position[t - 1]) * (1.0 if split is None else engine_py.split_ratio(float(split[t])))
            out[t] = (units * point_value) * engine_py.dividend_cash(float(dividend[t]))
    return out


def add_dividends(trades, open_trade, paid) -> None:
    """The ``dividends`` of each trade (and of ``open_trade``, or None), which its P&L counts: what it was paid on the
    bars after its entry up to its exit, added in time order; below 0 when a short paid them."""
    def total(e, x):
        out = 0.0
        for v in paid[e + 1:x + 1].tolist():
            out = out + v
        return out
    trades["dividends"] = np.array([total(int(e), int(x)) for e, x in zip(trades["entry_bar"], trades["exit_bar"])],
                                   dtype=float)
    if open_trade is not None:
        open_trade["dividends"] = total(open_trade["entry_bar"], len(paid) - 1)


def splits_after(split, e, x) -> list:
    """The splits after bar ``e`` up to bar ``x``, in time order, bars without one left out (design 0020)."""
    if split is None or x <= e:
        return []
    part = np.asarray(split[e + 1:x + 1], dtype=float)
    return part[part != 1.0].tolist()


def held_units(q, split, e, x) -> float:
    """What ``q`` units held after bar ``e`` are on bar ``x``: multiplied by each split in turn, as the broker does,
    so the result is its own to the bit (``held_ratio``, their product, can differ by an ulp)."""
    for r in splits_after(split, e, x):
        q = q * r
    return q


def split_levels(br, q, qty, avg, pend, lv) -> list:
    """The levels in force after a split of ``q`` (design 0020, §6.3), by the broker's own rule (``Broker._split``):
    ``lv`` (stop, target, entry limit, entry stop) as of the last close, in the units of the scratch broker ``br``,
    whose position ``qty``, average ``avg`` and entry waiting ``pend`` are set to the last close's and rescaled."""
    br.qty, br.avg, br.pend = qty, avg, pend
    br.stop, br.target, br.pend_limit, br.pend_trigger = lv[:4]
    br._split(q)
    return [br.stop, br.target, br.pend_limit, br.pend_trigger]


def average_units(x, tick) -> float:
    """An average price from the bars in the broker's units: on a tick grid a count, whole unless a split left the
    average between two ticks (design 0020)."""
    if tick is None or x != x:
        return x
    n = Fraction(x) / tick
    whole = round(n)
    return float(whole) if abs(n - whole) < Fraction(1, 10**6) else float(n)


_TRADE_COLUMNS = ("entry_price", "exit_price", "entry_qty", "exit_reason", "trade_pnl",
                  "exit2_price", "exit2_reason", "exit2_pnl")
_EXIT_QTY_COLUMNS = ("exit_qty", "exit2_qty")
# what a scaling strategy's trades are read from (design 0036, phase 5)
SCALED_FILL_COLUMNS = ("entry_price", "entry_qty", "entry_after") + tuple(
    n for i in range(engine_py.MAX_LEGS + 1) for n in scaling.slot_names(i)[:4])
BEFORE = -1  # the entry bar of a position held before the bars
_EMPTY_EXIT2 = {"exit2_reason": 0.0}


def fill_events(entry_px, exit_px, reason, exit2_px, exit_qty=None, exit2_qty=None, first=None):
    """Each bar's fills in time order (design 0016, §3.3): ``(bar, slot)`` with
    slot 0 the first exit slot, 1 the entry, 2 the second exit slot. The first
    exit slot comes before the entry unless it is a market-on-close (which
    fills at the close, after any entry of the bar). With the exit
    quantities (design 0021), an exit that was due but filled nothing (a
    quantity of 0, no price) is an event too. ``first``: ``roll_fills.first``."""
    x1 = ~np.isnan(exit_px) if exit_qty is None else ~np.isnan(exit_px) | (np.asarray(exit_qty) == 0.0)
    x2 = ~np.isnan(exit2_px) if exit2_qty is None else ~np.isnan(exit2_px) | (np.asarray(exit2_qty) == 0.0)
    out = []
    for t in np.flatnonzero(~np.isnan(entry_px) | x1 | x2):
        has_entry, has_exit = not math.isnan(entry_px[t]), bool(x1[t])
        late = engine_py.after_entry(reason[t]) and (first is None or not first[t])
        if has_exit and has_entry and late:  # a close or a liquidation (0022, §3.2)
            out += [(t, 1), (t, 0)]
        else:
            out += ([(t, 0)] if has_exit else []) + ([(t, 1)] if has_entry else [])
        if x2[t]:
            out.append((t, 2))
    return out


def walk_trades(entry_px, exit_px, qty, reason, pnl, exit2_px, reason2, pnl2, exit_qty, exit2_qty, group=None,
                split=None, held=None, first=None):
    """Design 0021's trade walk (§3.3), over ``fill_events``: an entry opens a
    trade; an exit adds its fill to the open trade, and closes it when the
    position after it is 0 (the entry quantity plus the exit quantities, in
    the broker's own order of additions, so the last one gives exactly 0). A
    NaN exit quantity (a broker without capacity) closes the trade. ``group``
    keeps instruments apart, as in ``sweep.closed_trades``. Returns (closed,
    open): closed trades as dicts in exit order, and the trade still open.

    A trade's exit price is its exit fills' quantity-weighted average,
    ``sum(|q| * px) / sum(|q|)`` summed in time order (one fill: its own
    price); its reason is its first exit's, even one that was due and filled
    nothing (so ``rest`` never names a trade); its P&L the sum of its fills'.
    With ``split`` (design 0020), the quantity left is in the shares of each
    fill: the splits since the trade's last event multiply it first, and their
    product is the trade's ``ratio``. ``held``: the units held before the first
    bar, walked as a trade entered on bar ``BEFORE`` (one group only).
    ``first``: ``roll_fills.first``."""
    closed, cur = [], None
    if held is not None:
        cur = {"entry_bar": BEFORE, "left": held, "fills": [], "first": None, "at": BEFORE, "ratio": 1.0}
    for t, slot in fill_events(entry_px, exit_px, reason, exit2_px, exit_qty, exit2_qty, first):
        if cur is not None and group is not None and group[t] != group[cur["entry_bar"]]:
            cur = None
        if slot == 1:
            cur = {"entry_bar": t, "left": qty[t], "fills": [], "first": None, "at": t, "ratio": 1.0}
            continue
        if cur is None:
            continue
        if split is not None and t > cur["at"]:
            cur["left"] = held_units(cur["left"], split, cur["at"], t)
            cur["ratio"], cur["at"] = cur["ratio"] * held_ratio(split, cur["at"], t), t
        px, why, p, q = ((exit_px[t], reason[t], pnl[t], exit_qty[t]) if slot == 0
                         else (exit2_px[t], reason2[t], pnl2[t], exit2_qty[t]))
        if cur["first"] is None:
            cur["first"] = why  # the trade's exit reason: its first exit's, filled or not (`rest` never names one)
        if math.isnan(px):  # due, but nothing filled
            continue
        cur["fills"].append((t, px, why, p, q, slot))
        if not math.isnan(q):
            cur["left"] = cur["left"] + q
        if math.isnan(q) or cur["left"] == 0.0:
            closed.append(cur)
            cur = None
    return closed, cur


def _exit_price(fills) -> float:
    """The average of a trade's exit fills, weighted by their quantities (one fill: its own price)."""
    if len(fills) == 1:
        return fills[0][1]
    num = den = 0.0
    for _, px, _, _, q, _ in fills:
        num, den = num + abs(q) * px, den + abs(q)
    return num / den


def carried_exit(columns, units, split=None):
    """How a position of ``units`` held before the bars ended on them: ``exit_bar``, ``exit_price`` and ``reason`` as a
    trade's, or None while it is held. ``columns``: name -> the bars' values."""
    n = len(columns("entry_price"))
    if columns("entry_after") is not None:  # design 0036, phase 5
        return scaling.carried_exit(columns, [c for c in SCALED_FILL_COLUMNS if columns(c) is not None], units, split)
    cols = [np.asarray(columns(c), dtype=float) if columns(c) is not None else np.full(n, _EMPTY_EXIT2.get(c, math.nan))
            for c in _TRADE_COLUMNS + _EXIT_QTY_COLUMNS]
    # the first exit comes before any entry: only the bars up to the next one matter
    entered = np.flatnonzero(~np.isnan(cols[0]))
    if len(entered):
        cols = [c[:entered[0] + 1] for c in cols]
    # and an exit on that one is this position's, unless an earlier bar closed it
    closed, _ = walk_trades(*cols, split=split, held=units, first=np.ones(len(cols[0]), dtype=bool))
    if not closed or closed[0]["entry_bar"] != BEFORE:
        return None
    tr = closed[0]
    return {"exit_bar": int(tr["fills"][-1][0]), "exit_price": _exit_price(tr["fills"]),
            "reason": EXIT_REASONS.get(tr["first"], "?")}


def carried_table(rows, times=None, bars=False, named=True):
    """``carried_in``: the positions a live warmup began with (LUC-171). How they were entered isn't known, so they
    are not in ``trades`` or ``open_trades``. ``rows``: (instrument, ``units`` held at the start, short below 0, how it
    ended or None). A row per position: ``instrument`` (with ``named``), ``units``, then ``exit_bar`` (with ``bars``),
    ``exit_time`` (with ``times``, an index whose type it takes), ``exit_price`` and ``reason``, empty while it is
    held. With ``capacity=`` an exit can begin before the warmup and end in it: ``reason`` is then ``rest``, as why it
    began isn't known, and ``exit_price`` the average of the fills in it. No rows for a backtest or a first warmup."""
    import pandas as pd
    ends = [end or {} for _, _, end in rows]
    out = {"instrument": pd.Series([r[0] for r in rows], dtype=object)} if named else {}
    out["units"] = pd.Series([r[1] for r in rows], dtype=float)
    if bars:
        out["exit_bar"] = pd.Series([e.get("exit_bar") for e in ends], dtype="Int64")
    if times is not None:
        at = [e.get("exit_time") for e in ends]
        dates = isinstance(times, pd.DatetimeIndex)
        out["exit_time"] = pd.Series(at, dtype=times.dtype if dates else object)
    out["exit_price"] = pd.Series([e.get("exit_price", math.nan) for e in ends], dtype=float)
    out["reason"] = pd.Series([e.get("reason") for e in ends], dtype=object)
    return pd.DataFrame(out)


def _summary(trade, qty):
    fills = trade["fills"]
    price = _exit_price(fills)
    pnl = 0.0
    for f in fills:
        pnl = pnl + f[3]
    e = trade["entry_bar"]
    return {"entry_bar": e, "exit_bar": fills[-1][0], "side": 1 if qty[e] > 0 else -1, "qty": abs(qty[e]),
            "exit_price": price, "reason": EXIT_REASONS.get(trade.get("first") or fills[0][2], "?"),
            "pnl": fills[0][3] if len(fills) == 1 else pnl, "exit_fills": len(fills), "ratio": trade["ratio"]}


def _capacity_trade_table(entry_px, exit_px, qty, reason, pnl, exit2_px, reason2, pnl2, exit_qty, exit2_qty,
                          at=None, split=None) -> tuple:
    """``_trade_table`` for a capacity broker (design 0021, §3.3), with ``exit_fills``."""
    import pandas as pd

    cols = [np.asarray(x, dtype=float) for x in (entry_px, exit_px, qty, reason, pnl, exit2_px, reason2, pnl2,
                                                  exit_qty, exit2_qty)]
    split = None if split is None else np.asarray(split, dtype=float)
    closed, cur = walk_trades(*cols, split=split)
    q = cols[2]
    rows = [_summary(tr, q) for tr in closed]
    e = np.array([r["entry_bar"] for r in rows], dtype=np.int64)
    x = np.array([r["exit_bar"] for r in rows], dtype=np.int64)
    df = pd.DataFrame({
        "entry_bar": e, "exit_bar": x, "side": np.array([r["side"] for r in rows], dtype=np.int64),
        "qty": np.array([r["qty"] for r in rows], dtype=float), "entry_price": cols[0][e],
        "exit_price": np.array([r["exit_price"] for r in rows], dtype=float),
        "reason": np.array([r["reason"] for r in rows], dtype=object),
        "pnl": np.array([r["pnl"] for r in rows], dtype=float),
        "exit_fills": np.array([r["exit_fills"] for r in rows], dtype=np.int64)})
    if not len(df):
        df["reason"] = df["reason"].astype(panel.text_dtype())
    if split is not None:
        df["split_ratio"] = np.array([r["ratio"] for r in rows], dtype=float)
    if at is not None:
        df.insert(1, "entry_time", at(e))
        df.insert(3, "exit_time", at(x))
    open_trade = None
    if cur is not None:
        t = cur["entry_bar"]
        open_trade = {"entry_bar": int(t), "side": 1 if q[t] > 0 else -1, "qty": abs(q[t]),
                      "entry_price": cols[0][t], "remaining": abs(cur["left"]), "exit_fills": len(cur["fills"])}
        if split is not None:  # the splits it has been held across so far, and what is left in today's shares
            n = len(split) - 1
            open_trade["split_ratio"] = cur["ratio"] * held_ratio(split, cur["at"], n)
            open_trade["remaining"] = abs(held_units(cur["left"], split, cur["at"], n))
    return df, open_trade


def _trade_table(entry_px, exit_px, qty, reason, pnl, exit2_px, reason2, pnl2, at=None, split=None,
                 first=None) -> tuple:
    """``trades_from_bars`` on the columns themselves; ``at(positions)`` gives the
    times of bar positions (None: no time columns).

    Each fill bar makes up to four events, in time order (design 0016, §3.3): an
    exit at the open (a plain exit, or the exit half of a reversal), an entry, a
    market-on-close exit after that entry, and the second exit slot (a
    market-on-close after a reversal). An exit closes the open trade, if any; an
    entry opens a new one (replacing any still open). So an entry's trade closes
    at the next event if that event is an exit, and is the open trade if it is
    the last event. ``first``: ``roll_fills.first``."""
    import pandas as pd

    entry_px = np.asarray(entry_px, dtype=float)
    exit_px = np.asarray(exit_px, dtype=float)
    exit2_px = np.asarray(exit2_px, dtype=float)
    has_exit2 = ~np.isnan(exit2_px)
    fill = np.flatnonzero(~(np.isnan(entry_px) & np.isnan(exit_px)) | has_exit2)
    has_entry = ~np.isnan(entry_px[fill])
    # a market-on-close or a liquidation in slot 1 comes after the bar's entry (designs 0016 and 0022, §3.2)
    on_close = engine_py.after_entry_mask(np.asarray(reason, dtype=float)[fill])
    if first is not None:
        on_close &= ~first[fill]
    # (fill bar, slot) in row-major order is the event order; slot 1 is the entry, slot 3 the second exit
    present = np.stack([~np.isnan(exit_px[fill]) & ~(on_close & has_entry), has_entry, has_entry & on_close,
                        has_exit2[fill]], axis=1)
    slot = np.broadcast_to(np.arange(4), present.shape)[present]
    bar = np.broadcast_to(fill[:, None], present.shape)[present]
    is_entry = slot == 1
    entries = np.flatnonzero(is_entry)
    nxt = entries + 1
    closed = nxt < len(slot)
    closed[closed] = ~is_entry[nxt[closed]]
    e, x = bar[entries[closed]], bar[nxt[closed]]
    second = slot[nxt[closed]] == 3

    open_trade = None
    if len(entries) and entries[-1] == len(slot) - 1:
        t = int(bar[-1])
        open_trade = {"entry_bar": t, "side": 1 if qty[t] > 0 else -1, "qty": abs(qty[t]), "entry_price": entry_px[t]}
        if split is not None:
            open_trade["split_ratio"] = held_ratio(np.asarray(split, dtype=float), t, len(split) - 1)

    codes = np.where(second, np.asarray(reason2, dtype=float)[x], np.asarray(reason, dtype=float)[x])
    names = np.full(len(x), "?", dtype=object)
    for code, name in EXIT_REASONS.items():
        names[codes == code] = name
    q = np.asarray(qty[e], dtype=float)
    df = pd.DataFrame({
        "entry_bar": e.astype(np.int64), "exit_bar": x.astype(np.int64),
        "side": np.where(q > 0, 1, -1).astype(np.int64), "qty": np.abs(q),
        "entry_price": entry_px[e], "exit_price": np.where(second, exit2_px[x], exit_px[x]), "reason": names,
        "pnl": np.where(second, np.asarray(pnl2, dtype=float)[x], np.asarray(pnl, dtype=float)[x])})
    if not len(df):
        df["reason"] = df["reason"].astype(panel.text_dtype())
    if split is not None:
        sp = np.asarray(split, dtype=float)
        df["split_ratio"] = np.array([held_ratio(sp, int(a), int(b)) for a, b in zip(e, x)], dtype=float)
    if at is not None:
        df.insert(1, "entry_time", at(e))
        df.insert(3, "exit_time", at(x))
    return df, open_trade


def _has_column(data, name) -> bool:
    if isinstance(data, dict):
        return name in data
    names = getattr(data, "column_names", None) or getattr(data, "columns", None)
    return names is not None and name in list(names)


def _length(data, cols) -> int:
    for v in list(cols.values()) + ([] if data is None else [data]):
        if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
            if isinstance(v, dict):
                return _length(None, v)
            if hasattr(v, "num_rows"):
                return int(v.num_rows)
            return len(v)
    return 0


def _open_reference(ov: Expr, ohlc) -> tuple:
    """(the open reference the broker reads on each row, the reference latched at this row's close).

    The latch is ``ov``'s value at the last bar the broker stepped (one whose
    open, high, low and close are all known): a bar with a NaN price makes no
    decision, so it doesn't move the latch, and an order pending across it
    still reads its decision bar's reference (design 0021, D1 and D2). The
    broker reads the latch one row back, so no fill at the open reads the bar
    it fills on. The ``scan``'s captures are never NaN (``ov`` is passed as
    its NaN flag and its value with NaN as 0, latched apart), so a NaN
    reference on a stepped bar is latched as NaN, not skipped. The live intents' ``max_qty``
    and ``res.capacity`` read the same latch (the ``open_volume`` output)."""
    from .expr import fillna, isnan, scan, where

    o, h, l, c = ohlc
    stepped = ~(isnan(o) | isnan(h) | isnan(l) | isnan(c))
    missing, value = isnan(ov), fillna(ov, 0.0)
    # two states, the NaN flag and the value: a `scan` with a NaN capture outputs NaN and keeps its state
    was_missing, kept = scan((True, 0.0), lambda m, v: (where(stepped, missing, m), where(stepped, value, v)),
                             unit=(Bool, Volume))
    latched = where(was_missing, math.nan, kept)
    return Expr("lag", (latched,), (1.0,), Volume, None), latched


def delisting_wins(delist: Expr, rule: Expr) -> Expr:
    """``delist``, or else ``rule``: true where the instrument delists, whatever
    the rule says there (NaN included), the rule elsewhere. Not ``rule | delist``,
    which is NaN wherever the rule is, a delisting bar included (LUC-64). Built
    from existing ops (``where``, a constant), so no IR version changes."""
    return Expr("where", (delist, Expr("const", (), (1.0,), Bool, None), rule), (), Bool, None)


# --- design 0020, phase 3: the `_split` input of a broker or portfolio that splits ---------------------------------
SPLIT_INPUT = "_split"
SPLIT_OF = "_split_of"  # a live log's column: the splits each row applied (`weir.live.LiveSplits.commit`)
CASH_OF = "_cash_of"  # and, with dividends, those each row paid (`weir.live.LiveDividends.commit`)
class MissingActionsError(ValueError):
    """A strategy or portfolio whose broker splits (design 0020) has no ``_split`` to read: neither the column nor
    ``actions=`` to derive it from (live: neither ``_split=`` nor the bar's time)."""


SPLIT_NEEDED = ("pass `actions=`, the table of splits (`weir.actions`; an empty table if there are none), or a "
                "`_split` column: q new shares per old on the bar where a split takes effect, 1 elsewhere")


# phase 4: the `_cash` input of a broker or portfolio with `dividends="cash"`
CASH_INPUT = "_cash"
CASH_NEEDED = ("pass `actions=`, the table of splits and dividends (`weir.actions`; an empty table if there are none), or "
               "a `_cash` column: the dividend per share on its ex-date's bar, 0 elsewhere")


def checked_dividends(dividends, futures=None):
    """``dividends=`` as given: None, or ``"cash"`` (design 0020, phase 4)."""
    if dividends is not None and dividends != "cash":
        raise ValueError(f"dividends must be \"cash\" (paid in cash on the ex-date) or None, not {dividends!r}")
    if dividends is not None and futures is not None:
        raise ValueError("a futures strategy has no dividends: a futures contract pays none (leave out `dividends=`)")
    return dividends


def _splitting(prog) -> bool:
    return bool(getattr(prog, "splits", False))


def action_inputs(prog) -> tuple:
    """The broker's inputs derived from the actions table: ``_split``, and with ``dividends="cash"`` ``_cash``."""
    if not _splitting(prog):
        return ()
    return (SPLIT_INPUT, CASH_INPUT) if getattr(prog, "dividends", None) is not None else (SPLIT_INPUT,)


def _missing_actions(prog, name) -> MissingActionsError:
    if name == CASH_INPUT:
        return MissingActionsError(f"`{prog.name}` is paid cash dividends (design 0020): {CASH_NEEDED}")
    return MissingActionsError(f"`{prog.name}` rescales across splits (design 0020): {SPLIT_NEEDED}")


def _derived_rows(name, t, effective, ev, mine=slice(None)) -> np.ndarray:
    """The broker's input ``name`` on one lane's rows at ``t``, from the ``mine`` rows of the event table ``ev``."""
    from . import actions
    if name == CASH_INPUT:
        return actions.cash_rows(t, effective[mine], *(np.asarray(ev[f], dtype=np.float64)[mine]
                                                       for f in ("cash", "split")))
    return actions.split_rows(t, effective[mine], np.asarray(ev["split"], dtype=np.float64)[mine])


def split_bar_cols(prog, cols) -> dict:
    """``cols`` without the actions table of a program that splits but doesn't adjust (it isn't an input there:
    only ``_split`` and ``_cash`` are derived from it)."""
    if not cols or not _splitting(prog) or prog.ir.takes_actions or "actions" not in cols:
        return cols
    return {k: v for k, v in cols.items() if k != "actions"}


def _not_given(prog, data, cols) -> list:
    """The broker's derived inputs that the data doesn't have."""
    return [n for n in action_inputs(prog) if n not in cols and not _has_column(data, n)]


def check_cash_of(name, inputs) -> None:
    if any(n == CASH_OF for n, _ in inputs):
        raise ValueError(f"`{name}` has an input named `{CASH_OF}`: a strategy or portfolio paid cash dividends keeps that "
                         "name for a column of `live.log`, the dividends each row paid. Rename the input")


def check_split_of(name, inputs) -> None:
    if any(n == SPLIT_OF for n, _ in inputs):
        raise ValueError(f"`{name}` has an input named `{SPLIT_OF}`: a strategy or portfolio that applies splits keeps "
                         "that name for a column of `live.log`, the splits each row applied. Rename the input")



def _quiet_events(table):
    """``weir.actions.events(table)`` without its W0911 (the backtest warns once, where the table becomes the
    event input; a program that splits without adjusting warns here, once)."""
    import warnings
    from . import actions
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        return actions.events(table)


def split_single(prog, data, cols) -> dict:
    """One instrument's ``cols`` with ``_split`` and, with dividends, ``_cash`` (design 0020, §4.2 and D7): the data's
    column if it has one, else derived from ``actions=`` on the bars' times (a DatetimeIndex, or a ``Time`` input);
    the actions table leaves ``cols`` unless the program adjusts (then it is also its event input)."""
    if not _splitting(prog):
        return cols
    from . import actions
    table = cols.get("actions")
    if table is not None and not prog.ir.takes_actions:
        actions.events(table)  # the checks and W0911, once
    out = split_bar_cols(prog, cols)
    missing = _not_given(prog, data, cols)
    if not missing:
        return out
    if table is None:
        raise _missing_actions(prog, missing[0])
    ev = _quiet_events(table)
    if not prog.ir.takes_actions:  # one that takes them as an event input too has them checked there, in these words
        actions.of_one(ev)
    t = _bar_times_us(prog, data, cols)
    return {**out, **{n: _derived_rows(n, t, actions.effective_us(ev), ev) for n in missing}}


def _bar_times_us(prog, data, cols, required=True):
    """The bars' times in µs, for deriving ``_split``: the frame's DatetimeIndex, else a ``Time`` input (None when
    there is neither and not ``required``)."""
    import pandas as pd
    from . import clock
    index = clock.time_index(getattr(data, "index", None))
    if isinstance(index, pd.DatetimeIndex):
        from .actions import _times_us
        return _times_us(index)
    for n, ty in prog.inputs:
        if ty is not None and ty.is_time and not n.startswith("_"):
            col = cols[n] if n in cols else (data[n] if _has_column(data, n) else None)
            if col is not None:
                return np.asarray(clock.to_us(frames.time_values(col), n), dtype=np.float64)
    if not required:
        return None
    name = _not_given(prog, data, cols)[0]
    raise ValueError(f"`{prog.name}` derives `{name}` from `actions=` on the bars' times: pass a frame indexed by "
                     f"time (a DatetimeIndex) or with a `Time` input, or give the `{name}` column")


def split_panel(prog, data, cols) -> dict:
    """``split_single`` for a panel: the actions table is kept for ``split_defaults``, which derives each
    instrument's ``_split`` and ``_cash`` on its own rows once the panel is laid out."""
    prog._split_table = None
    if not _splitting(prog):
        return cols
    table = cols.get("actions")
    if table is not None and not prog.ir.takes_actions:
        from . import actions
        actions.events(table)
    out = split_bar_cols(prog, cols)
    missing = _not_given(prog, data, cols)
    if not missing:
        return out
    if table is None:
        raise _missing_actions(prog, missing[0])
    if not prog.ir.takes_actions:
        from . import actions
        actions.of_many(_quiet_events(table))
    prog._split_table = table
    return out


def split_defaults(prog, long, g) -> None:
    """Each instrument's ``_split`` and ``_cash`` on its own rows (``weir.actions.split_rows`` and ``cash_rows``: an
    action on a missing bar is folded into its next present row), from the table ``split_panel`` kept; nothing for a
    column the panel has."""
    table = getattr(prog, "_split_table", None)
    names = [n for n in action_inputs(prog) if n not in long.src]
    if table is None or not names:
        return
    from . import actions
    ev = _quiet_events(table)
    eff = actions.effective_us(ev)
    inst = ev["instrument"].to_numpy() if "instrument" in ev else None
    if not prog.ir.takes_actions:
        actions.strangers(ev, g.lanes)
    out = {n: np.empty(len(long.us)) for n in names}
    for j, name in enumerate(g.lanes):
        rows = g.lane_rows(j)
        mine = np.ones(len(eff), dtype=bool) if inst is None else panel.named(inst, name)
        for n in names:
            out[n][rows] = _derived_rows(n, np.asarray(long.us, dtype=np.float64)[rows], eff, ev, mine)
    long.src.update(out)


def splits_among(table, instruments) -> bool:
    """Whether an actions table has a split of one of ``instruments``."""
    ev = _quiet_events(table)
    split = np.asarray(ev["split"], dtype=np.float64) != 1.0
    if "instrument" not in ev or not split.any():
        return bool(split.any())
    inst = ev["instrument"].to_numpy()
    return any(bool((split & panel.named(inst, name)).any()) for name in instruments)


def check_split(prog, layout) -> None:
    """A ``_split`` column must be finite and above 0 on every row (design 0020): q new shares per old, 1 for
    none; and a ``_cash`` column finite and at least 0: the dividend per share, 0 for none."""
    if _splitting(prog):
        check_split_column(prog, layout.arrays)


def check_split_column(prog, arrays) -> None:
    """``check_split`` on the program's input columns ``arrays``."""
    names = [n for n, _ in prog.inputs]
    for name, least, error in ((SPLIT_INPUT, np.greater, split_error), (CASH_INPUT, np.greater_equal, cash_error)):
        if name not in action_inputs(prog):
            continue
        q = np.asarray(arrays[names.index(name)], dtype=np.float64)
        bad = np.flatnonzero(~(np.isfinite(q) & least(q, 0.0)))
        if len(bad):
            raise error(f" at row {int(bad[0])}", q[bad[0]])


def split_error(where: str, q) -> ValueError:
    return ValueError(f"`{SPLIT_INPUT}`{where} is {float(q)}: a split is q new shares per old, finite and above 0, "
                      "and 1 on a bar without one")


def cash_error(where: str, d) -> ValueError:
    return ValueError(f"`{CASH_INPUT}`{where} is {float(d)}: a dividend is the cash per share, finite and at least 0, "
                      "and 0 on a bar without one")


def split_value(value, name: str, row: int) -> float:
    """One live ``_split`` as ``check_split`` takes a column of them, with its error for ``row``."""
    if value.__class__ is float and 0.0 < value < math.inf:
        return value
    q = math.nan if value is None else float(value)
    if not 0.0 < q < math.inf:
        raise split_error(f" at row {row}", q)
    return q


def cash_value(value, name: str, row: int) -> float:
    """One live ``_cash``, as ``split_value`` reads ``_split``."""
    d = math.nan if value is None else float(value)
    if not 0.0 <= d < math.inf:
        raise cash_error(f" at row {row}", d)
    return d


def live_splits(live):
    """A live object's ``weir.live.LiveSplits`` (design 0020, phase 3), made on first use."""
    if getattr(live, "_splits", None) is None:
        from .live import splits_of
        live._splits = splits_of(live, live._row)  # a restored stream's memo, if any
    return live._splits


def live_split_time(prog, named, required=True):
    """The bar's time in µs from an update's named values (``t``, the hidden ``_t`` or a ``Time`` input), to derive
    ``_split`` from pushed actions; with ``required``, a strategy without one must pass ``_split``."""
    from .live import _us
    for n, ty in prog.inputs:
        if ty is not None and ty.is_time and n in named:
            return _us(named[n], n)
    if "t" in named:
        return _us(named["t"], "t")
    if required:
        if getattr(prog, "dividends", None) is not None:
            raise MissingActionsError(f"`{prog.name}` rescales across splits and is paid cash dividends (design 0020): "
                                      "pass `_split=` (q on a split bar, 1 elsewhere) and `_cash=` (the dividend per "
                                      "share on its ex-date's bar, 0 elsewhere) to each update, or give it the bar's "
                                      "time (`t=`, or a `Time` input) and push the actions with "
                                      "`live.event(\"actions\", ...)`")
        raise MissingActionsError(f"`{prog.name}` rescales across splits (design 0020): pass `_split=` (q on a split "
                                  "bar, 1 elsewhere) to each update, or give it the bar's time (`t=`, or a `Time` "
                                  "input) and push the actions with `live.event(\"actions\", ...)`")
    return None


def delist_flags(g) -> np.ndarray:
    """(R,) 1.0 on each instrument's last row when it comes before the
    panel's last timestamp (the instrument delisted there), else 0.0."""
    T = g.shape[0]
    last = g.last
    flags = np.zeros(len(g.t))
    if len(g.t):
        flags[(g.t == last[g.lane]) & (last[g.lane] < T - 1)] = 1.0
    return flags


# --- design 0039: what each trade paid in costs (``res.costs()``) -------------------
FILL_BAR_COSTS = ("res.costs() can't split the impact of a stop or target that filled on its entry's bar "
                  "(exits_on_fill_bar=True) for a strategy with capacity= and no percent costs: its price before "
                  "costs is a level decided with the entry, which the bars don't hold. With percent costs "
                  "(Costs(slippage_pct=...)) or costs given over time (a series or by_time) each fill's adverse "
                  "move is in the bars and res.costs() works")
COST_PARTS = ("commission", "slippage", "spread", "impact", "rounding")
ROLL_PART = "roll"  # after them, on a futures strategy: what the trade paid to roll (design 0038)


def _raw_price(slot, reason, side, o, c, lv) -> float:
    """A fill's price before costs, in the broker's units, by the broker's own rules, from the bar's open and
    close and the levels in force (``lv``: stop, target, entry limit, entry stop, liquidation level). ``side`` is
    the fill's (+1 a buy)."""
    stop, target, lim, trig, liq = lv
    if slot == 1:  # the entry: market at the open; a resting one as ``Broker._rest_fill`` fills it
        buy = side > 0.0
        if lim != lim and trig != trig:
            return o
        if trig == trig and lim == lim and (o > lim if buy else o < lim):
            return lim  # a stop-limit triggered by its gap: a limit at its limit
        if trig != trig:
            return o if (o <= lim if buy else o >= lim) else lim
        return o if (o >= trig if buy else o <= trig) else trig
    if reason == engine_py.CLOSE:
        return c
    if reason in (engine_py.EXIT, engine_py.REVERSE, engine_py.REST):
        return o
    level = {engine_py.STOP: stop, engine_py.TARGET: target, engine_py.LIQUIDATION: liq}.get(reason, math.nan)
    if level != level:
        return math.nan
    # a stop or a liquidation is reached by a move against the position (an exit sells a long): already passed at
    # `o` (a gap) it fills there, the broker's own rule (`path_exit` on a path that stays at `o`), else at the level
    against = reason != engine_py.TARGET
    hit, _ = engine_py.path_exit(-side, (o,) * 4, 0, o, level if against else math.nan, math.nan if against else level)
    return o if hit is not None else level


def _worst_raw(slot, reason, side, raw, o, h, l, lv) -> float:
    """``_raw_price``'s ``raw`` under the worst fill (design 0026, §3.3; ``Broker._worst`` and ``_worst_rest``): the
    bar's high for a buy and its low for a sell, for a fill at the open or at a stop; a stop-limit's never past its
    limit. A limit, a target, a market-on-close and a liquidation keep theirs."""
    lim, trig = lv[2:4]
    worst = h if side > 0.0 else l
    if slot == 1:
        if trig != trig:
            return raw if lim == lim else worst  # a limit, or a market entry
        if lim != lim:
            return worst
        if o > lim if side > 0.0 else o < lim:
            return raw  # a stop-limit its gap triggered: a limit
        return min(worst, lim) if side > 0.0 else max(worst, lim)
    return worst if reason in (engine_py.EXIT, engine_py.REVERSE, engine_py.REST, engine_py.STOP) else raw


def _replay_fill(br, slot, q, fill) -> None:
    """Replays one fill of ``q`` units at ``fill`` (after costs, in the broker's units) on a scratch broker's
    position, average and cash, as the broker made it: an entry (``slot`` 1) opens the position, an exit adds its
    (negative for a long) quantity. What a liquidation level rebuilt after the bar's earlier fills reads."""
    if slot == 1:
        br.cash = br.cash - br._comm(q, fill)
        br.qty, br.avg = q, fill
    else:
        br.cash = br.cash + (br._money_move(-q, fill) - br._comm(q, fill))
        br.qty = 0.0 if q == -br.qty else br.qty + q


def _at_open(slot, reason, raw, o) -> bool:
    """Whether a fill reads the open reference volume (0021, D1): a market entry, an exit at the open (a plain
    exit, a reversal's close leg, a carried rest), or a level filled at the open on a gap; never a
    market-on-close, which reads the bar's own volume even when the bar closes at its open."""
    if reason == engine_py.CLOSE and slot != 1:
        return False
    return raw == o


class _Impacts:
    """Design 0021's impact of each fill of a capacity broker without percent costs, whose bars hold only each
    bar's total (``impact``). For each bar, in the broker's order: each fill's price before costs
    (``_raw_price``; a liquidation's level read from ``liq_price`` at the last close when it is the bar's first
    fill, else rebuilt by the broker's ``_liq_check`` from the position, average and cash after replaying the
    bar's earlier fills, at the margin rates the broker read at its last stepped close), the reference volume it
    reads (``_at_open``), the units the bar filled so far, and the broker's own ``_impact``. Each fill is checked by
    giving its price bit for bit (``_impact_price``), and the bar's impacts, summed as the broker sums them,
    against its ``impact``; any mismatch raises: the rules here no longer follow the broker's.

    ``prices``: the kept open and close, in the broker's units, and with a margin series the broker's margin args
    and the bars it stepped (``kept_prices``); ``margin``: the margin args when both are constants."""

    def __init__(self, params, b, prices, tick, margin=None, split=None, dividend=None):
        self.split = split  # each bar's split (design 0020), or None
        self.dividend = dividend  # and its cash dividend per share, or None
        self.broker = br = engine_py.Broker(params, overflow=engine_py._Overflow())
        self.b, self.o, self.c, self.tick = b, prices.open, prices.close, tick
        self.seed = prices.seed.row() if prices.seed is not None else None
        self.kept = prices
        self.scratch = [0.0] * len(engine_py.broker_output_names(params))
        self.read: list = []  # each fill of the last ``bar``: (price before costs, its volume, units filled so far)
        self.series, self.by_series = None, False
        if br.margin and margin is not None:
            br._rates(*margin, self.scratch)  # the rates every close reads
        elif br.margin:  # a series: the rates read at each bar's last stepped close
            self.by_series = True  # its (initial, maintenance) are read when a rebuilt level first needs them
            stepped = np.asarray(prices.stepped, dtype=bool)
            self.last = np.maximum.accumulate(np.where(stepped, np.arange(len(stepped)), -1))

    def _rates(self, t) -> None:
        """Sets the broker's margin rates to those it read at the last stepped close before bar ``t``: before
        the first, the constants, or a warmup's starting state's."""
        br = self.broker
        j = int(self.last[t - 1]) if t else -1
        if j < 0:
            if self.seed is not None:
                br.i_l, br.m_l, br.i_s, br.m_s = self.seed["rates"]
            else:
                br.i_l, br.m_l, br.i_s, br.m_s = br.c_i, br.c_m, br.c_is, br.c_ms
        else:
            if self.series is None:
                if self.kept.stale and self.kept.replay is None:
                    raise ValueError(
                        "res.costs() can't rebuild a liquidation after an earlier fill on its bar here: the margin "
                        "series uses an operator with memory and exp, log or pow, on a live warmup that continues "
                        "another or follows load_state, on the Rust engine; its values come from replaying the "
                        "warmup on the Python engine, whose libm may differ from Rust's by an ulp. Take res.costs() "
                        "from a backtest of the whole history, or from a warmup on the Python engine")
                self.series = self.kept.margin_args()
            br._rates(self.series[0][j], self.series[1][j], self.scratch)

    def units(self, x):
        """A price from the bars, in the broker's units."""
        return float(round(Fraction(x) / self.tick)) if self.tick is not None and x == x else x

    def bar(self, t, fills) -> list:
        """``fills``: the bar's ``(slot, reason, price, units, side)`` in time order; returns each one's impact
        money (a float, the broker's ``_impact_money``)."""
        br, b = self.broker, self.b
        prev = t - 1 if t else None
        seed = self.seed if prev is None else None
        if seed is not None:  # a warmup's first bar: the live state it started from (in the broker's units)
            br.qty, br.avg, br.cash = seed["position"], seed["avg_price"], seed["cash"]
            lv = [seed[k] for k in ("stop", "target", "entry_limit", "entry_stop", "liq_price")]
        elif prev is None:
            br.qty, br.avg, br.cash = 0.0, math.nan, 0.0
            lv = [math.nan] * 5
        else:
            br.qty, br.avg, br.cash = b["position"][prev], average_units(b["avg_price"][prev], self.tick), b["cash"][prev]
            lv = [self.units(b[k][prev]) for k in ("stop", "target", "entry_limit", "entry_stop", "liq_price")]
        o, c = self.o[t], self.c[t]
        w_bar = b["volume"][t]
        w_open = (w_bar if br.open_from == 1.0 else b["open_volume"][prev] if prev is not None
                  else seed["open_volume"] if seed is not None else math.nan)
        if self.split is not None and self.split[t] != 1.0:  # design 0020: before anything else on the bar
            pend = b["next_entry"][prev] if prev is not None else seed["next_entry"] if seed is not None else 0.0
            lv[:4] = split_levels(br, self.split[t], br.qty, br.avg, pend, lv)
        paid = self.dividend is not None and self.dividend[t] != 0.0
        if paid:
            br._pay_dividend(self.dividend[t])
        if (paid or (self.split is not None and self.split[t] != 1.0)) and br.margin:  # the level moved with them
            if self.by_series:
                self._rates(t)
            lv[4] = br._liq_check(br.m_l, br.m_s)
        if self.split is not None and br.open_from != 1.0:  # the open reference: in the shares of its own close
            last = t - 1
            while last >= 0 and b["equity"][last] != b["equity"][last]:  # a bar without all its prices
                last -= 1
            # none here: from the splits the state a warmup started from already had since its last close
            since = self.seed["ref_q"] if last < 0 and self.seed is not None else 1.0
            factor = held_units(since, self.split, last, t)
            w_open = w_open * factor if factor != 1.0 else w_open
        out, total, u = [], 0.0, 0.0
        self.read = []
        start = o  # where the bar's path starts for a liquidation: after a resting entry or a bracket inside it, there
        for k, (slot, reason, px, q, side) in enumerate(fills):
            if slot != 1 and k and fills[k - 1][0] == 1 and reason in (engine_py.STOP, engine_py.TARGET):
                # design 0036, D6: a fill-bar bracket fills at a level decided with the entry and priced from the
                # fill, which no column holds
                raise ValueError(FILL_BAR_COSTS)
            liq = reason == engine_py.LIQUIDATION and slot != 1
            # the level after the bar's earlier fills, or one at or below 0, which `liq_price` may not show
            if liq and (k or not lv[4] > 0.0):
                if self.by_series:
                    self._rates(t)
                lv[4] = br._liq_check(br.m_l, br.m_s)
            u = u + abs(q)
            raw = _raw_price(slot, reason, side, start if liq else o, c, lv)
            money = None
            if raw == raw:
                at_open = _at_open(slot, reason, raw, o) and (start == o or not liq)
                event = raw  # where the bar's path reached the order: the worst fill prices it elsewhere
                if br.worst_fill:
                    raw = _worst_raw(slot, reason, side, raw, o, self.kept.high[t], self.kept.low[t], lv)
                imp = br._impact(raw, w_open if at_open else w_bar, u)
                got, _ = br._impact_price(raw, side, imp)
                if br._price(got) == px:
                    money = br._impact_money(q, imp)
                    total = total + money
            if money is None:
                raise ValueError(f"res.costs(): fill {k} on bar {t} (price {px!r}) doesn't follow the broker's "
                                 "impact rules; this is a bug in Weir")
            out.append(money)
            self.read.append((raw, w_open if at_open else w_bar, u))
            # replay the fill on the broker's state: the next liquidation level reads it
            _replay_fill(br, slot, q, px if self.tick is None else self.units(px))
            if event != o and (slot == 1 or reason in (engine_py.STOP, engine_py.TARGET)):
                start = event  # what is left after a cut bracket is liquidated on the path from its fill on
        if total != b["impact"][t]:
            raise ValueError(f"res.costs(): the impacts of bar {t}'s fills sum to {total!r}, not the broker's "
                             f"{b['impact'][t]!r}; this is a bug in Weir")
        return out


def _cost_events(f, first=None) -> tuple:
    """Every fill of one instrument's bars, in time order (``fill_events``' order, built with numpy): its bar, its
    slot (0 the first exit slot, 1 the entry, 2 the second exit slot) and its trade (each entry opens one; a
    position is never open twice, so every exit belongs to the latest entry before it; -1 for an exit before
    any entry, of a position a live warmup started with). Exits due that filled nothing are left out. ``first``:
    ``roll_fills.first``."""
    n = len(f["entry_price"])
    entry, x1, x2 = (~np.isnan(f[k]) for k in ("entry_price", "exit_price", "exit2_price"))
    late = engine_py.after_entry_mask(f["exit_reason"])
    if first is not None:
        late &= ~first
    # per bar, four places in time order: an exit at the open or intrabar, the entry, a late exit, the second exit
    present = np.stack([x1 & ~(late & entry), entry, x1 & late & entry, x2], axis=1)
    bars = np.broadcast_to(np.arange(n)[:, None], present.shape)[present]
    place = np.broadcast_to(np.arange(4), present.shape)[present]
    slot = np.array([0, 1, 0, 2])[place]
    return bars, slot, np.cumsum(slot == 1) - 1


def cost_table(b, strategy, prices=None, exact=False, times=None, split=None, dividend=None):
    """``res.costs()`` (design 0039, §4) from one instrument's bars (``b``: column -> array, in time order): a row
    per trade, the closed ones in exit order, then the one still open (``open``), with the money each paid in
    ``commission``, ``slippage``, ``spread``, ``impact`` and ``rounding``, and their ``total``, which sum to the
    costs that moved the trade's P&L. With percent costs the bars hold each fill's adverse move and, with capacity,
    its impact; the price before costs is the fill's price less its adverse move, and ``rounding`` the remainder
    of the money the adverse move cost (a grid's round-up). A capacity broker without them needs ``prices``, what
    ``kept_prices`` kept: the instrument's open and close in the broker's units, and with a margin series its
    margin args (``_Impacts``). With cost series (design 0039, phase 2) each fill's series and timetable values are
    the bar's ``cost_*`` columns, scaled; a fill at its bar's close (``_at_close``) priced at the bar's end by a timetable with ``bar=``
    reads the timetable at ``times`` (the bars' starts, µs) instead. ``exact=True`` computes in Fractions, whose
    parts sum exactly, one fill at a time (slow on long runs); otherwise in floats, with numpy. A trade whose exit
    no column shows (``roll_fills``) has blank costs. ``split``: each
    bar's split, for a broker that rescales across them (design 0020): an exit pays on the shares it closed, those
    after the splits. A futures strategy has one more part, ``roll``, before ``total``: what the trade paid to roll,
    both legs together (the bars' ``roll_cost``, as the trade table's ``roll_costs`` sums it). 0022's liquidation fee
    is not a cost here: ``res.margin`` reports it."""
    import pandas as pd

    params = next(n for n in strategy.ir.nodes if n.op == "broker").params
    c, bc = strategy.costs_used._constants(), engine_py.broker_costs(params)
    tick = Fraction(*bc["tick"]) if bc["tick"] else None
    pct, cap = engine_py.broker_cost_bits(params), engine_py.broker_capacity(params)
    amounts = []
    for name in ("slippage", "half_spread"):
        value = getattr(c, name)
        amounts.append(Fraction(value) if tick is None
                       else Fraction(getattr(c, f"{name}_ticks")) * tick + decimal_fraction(value))
    adv = Fraction(bc["adv"]) * (tick if tick is not None else 1)
    n = len(b["entry_price"])
    f = {k: np.asarray(b[k], dtype=float) if k in b else np.full(n, math.nan)
         for k in _TRADE_COLUMNS + _EXIT_QTY_COLUMNS + PERCENT_COLUMNS}
    rolls = roll_fills(lambda c: b[c] if c in b else None)
    if rolls is not None:
        f["exit2_price"], f["exit2_reason"], f["exit2_pnl"] = rolls.exit2
    scaled = scaling.is_scaled(b)
    if scaled:  # design 0036, phase 5: the bars hold every fill's units, and a trade may have several entries
        rolls, fs_ = None, scaling.all_fills(lambda c: b[c], b)
        t = np.array([x.bar for x in fs_], dtype=np.int64)
        slot = np.array([1 if x.slot < 0 else 0 for x in fs_], dtype=np.int64)
        trade = scaling.trade_numbers(fs_, split)
    else:
        t, slot, trade = _cost_events(f, None if rolls is None else rolls.first)
    unknown = np.zeros(0, dtype=np.int64)
    if rolls is not None:  # an exit no column shows: its trade's costs aren't known
        seen = ~((slot == 2) & np.isinf(f["exit2_price"][t]))
        unknown, unknown_at = trade[~seen], t[~seen]
        t, slot, trade = t[seen], slot[seen], trade[seen]
    pick = {0: "exit", 1: "entry", 2: "exit2"}
    col = lambda name: np.select([slot == k for k in pick], [f[f"{v}_{name}"][t] for v in pick.values()])  # noqa
    px, q, a_col, i_col = col("price"), col("qty"), col("adverse"), col("impact")
    if scaled:
        px, q, a_col = (np.array([getattr(x, k) for x in fs_], dtype=float) for k in ("price", "qty", "adverse"))
    # each fill's trade's entry quantity: a position a live warmup started with (trade -1) is its start's
    seed = prices.seed if prices is not None and prices.seed is not None else None
    carried = seed.row()["position"] if seed is not None and (trade < 0).any() else math.nan
    q0 = q if scaled else np.r_[q[slot == 1], carried][trade]
    side = np.sign(q) if scaled else np.where(q0 > 0.0, 1.0, -1.0) * np.where(slot == 1, 1.0, -1.0)
    whole = q0
    if split is not None and (np.asarray(split) != 1.0).any() and not scaled:
        opened = np.r_[t[slot == 1], -1][trade]
        whole = np.array([held_units(x, split, int(a), int(z)) for x, a, z in zip(q0, opened, t)], dtype=float)
    q = np.where(np.isnan(q), -whole, q)  # an exit without a quantity closes the whole position
    reason = (np.array([x.reason for x in fs_], dtype=float) if scaled
              else np.where(slot == 2, f["exit2_reason"][t], f["exit_reason"][t]))
    money = np.zeros(len(t))  # design 0021's impact of each fill, without percent costs
    if cap and not pct:
        if prices is None:
            raise ValueError("res.costs() of a strategy with capacity= and no percent costs needs the open and close "
                             "its backtest kept: this result has none (it wasn't made by `backtest()` or `warmup()`)")
        cols = {k: np.asarray(b[k], dtype=float) if k in b else np.full(n, math.nan)
                for k in ("stop", "target", "entry_limit", "entry_stop", "liq_price", "volume", "open_volume",
                          "impact", "position", "avg_price", "cash", "next_entry", "equity")}
        impacts = _Impacts(params, cols, prices, tick, _margin_constants(strategy.ir), split,
                           dividend)
        starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]) if len(t) else np.array([], dtype=np.int64)
        for k0, k1 in zip(starts, np.r_[starts[1:], len(t)]):
            money[k0:k1] = impacts.bar(int(t[k0]), [(int(slot[i]), reason[i], px[i], q[i], side[i])
                                                     for i in range(k0, k1)])
    # the fills of a position the warmup started with replay above; its trade began before these bars: no row
    keep = trade >= 0
    t, slot, trade, px, q, a_col, i_col, side, reason, money = (x[keep] for x in (t, slot, trade, px, q, a_col, i_col,
                                                                                 side, reason, money))
    is_entry = slot == 1
    entries = np.flatnonzero(is_entry)
    if scaled:  # each trade's first entry
        entries = entries[np.unique(trade[entries], return_index=True)[1]]
    q0 = q[entries]
    if pct:  # the price before costs: the fill's price less its adverse move, in whole ticks on a grid
        if tick is None:
            r = np.abs(px - side * a_col)
        else:
            p_, q_ = bc["tick"]
            ticks_raw = np.round(px * q_ / p_) - side * np.round(a_col * q_ / p_)
            r = np.abs(np.array([engine_py.ticks_to_price(x, p_, q_) for x in ticks_raw]))
    else:
        r = np.zeros(len(t))
    sv = _series_parts(params, b, t, reason, slot, times)  # (S, H, fs, fh) per fill, scaled
    n_tr = len(entries)
    exits = ~is_entry
    last_exit = np.full(n_tr, -1, dtype=np.int64)
    np.maximum.at(last_exit, trade[exits], t[exits])
    is_open = np.zeros(n_tr, dtype=bool)
    if n_tr:  # only the last trade can still be open: no exit, or (capacity) exits that left part of it
        mine = np.flatnonzero(trade == n_tr - 1)[1:] if scaled else np.flatnonzero((trade == n_tr - 1) & exits)
        left, at = q0[-1], int(t[entries[-1]])
        for i in mine:
            left, at = held_units(left, split, at, int(t[i])) + q[i], int(t[i])
        is_open[-1] = not len(mine) or ((cap or scaled) and left != 0.0)
    if len(unknown):
        last_exit[unknown], is_open[unknown] = unknown_at, False
    order = np.r_[np.flatnonzero(~is_open), np.flatnonzero(is_open)]
    names = COST_PARTS
    if "roll_cost" in b:  # design 0038: a trade's rolls are those after its entry's bar, up to its exit's
        names += (ROLL_PART,)
        paid_to_roll = np.asarray(b["roll_cost"], dtype=float)
        spans = [paid_to_roll[int(t[e]) + 1:n if live else int(x) + 1]
                 for e, x, live in zip(entries, last_exit, is_open)]
        rolled = [[x for x in s.tolist() if x == x] for s in spans]
    if exact:
        rows = [dict.fromkeys(COST_PARTS, Fraction(0)) for _ in range(n_tr)]
        s_amt, h_amt, fs, fh, pv = amounts[0], amounts[1], Fraction(bc["fs"]), Fraction(bc["fh"]), Fraction(bc["pv"])
        for i in range(len(t)):
            aq = abs(q[i])
            w = Fraction(aq) * pv
            comm = Fraction(((aq * bc["pv"]) * abs(px[i])) * bc["rate"] + aq * bc["unit"] + bc["order"])
            if pct:
                imp = w * Fraction(i_col[i]) if cap else Fraction(0)
                paid, rr = w * Fraction(a_col[i]), Fraction(r[i])
            else:
                imp = Fraction(money[i])
                paid, rr = w * adv + imp, Fraction(0)
            if sv is None:
                slip, spread = w * (s_amt + rr * fs), w * (h_amt + rr * fh)
            else:
                v = [Fraction(x[i]) for x in sv]
                slip, spread = w * ((s_amt + v[0]) + rr * (fs + v[2])), w * ((h_amt + v[1]) + rr * (fh + v[3]))
            row = rows[trade[i]]
            for p_name, v in (("commission", comm), ("slippage", slip), ("spread", spread), ("impact", imp),
                              ("rounding", paid - slip - spread - imp)):
                row[p_name] += v
        if ROLL_PART in names:
            for row, costs in zip(rows, rolled):
                row[ROLL_PART] = sum(map(Fraction, costs), Fraction(0))
        parts = {p_name: [rows[k][p_name] for k in order] for p_name in names}
        parts["total"] = [sum((rows[k][p_name] for p_name in names), Fraction(0)) for k in order]
        values = {k: pd.Series(v, dtype=object) for k, v in parts.items()}
    else:
        aq = np.abs(q)
        w = aq * bc["pv"]
        comm = ((aq * bc["pv"]) * np.abs(px)) * bc["rate"] + aq * bc["unit"] + bc["order"]  # the broker's float
        if pct:
            imp = w * i_col if cap else np.zeros(len(t))
            paid = w * a_col
        else:
            imp, paid = money, w * float(adv) + money
        if sv is None:
            slip = w * (float(amounts[0]) + r * bc["fs"])
            spread = w * (float(amounts[1]) + r * bc["fh"])
        else:
            slip = w * ((float(amounts[0]) + sv[0]) + r * (bc["fs"] + sv[2]))
            spread = w * ((float(amounts[1]) + sv[1]) + r * (bc["fh"] + sv[3]))
        per = {"commission": comm, "slippage": slip, "spread": spread, "impact": imp,
               "rounding": paid - slip - spread - imp}
        values = {k: np.bincount(trade, weights=v, minlength=n_tr)[order] for k, v in per.items()}
        if ROLL_PART in names:
            values[ROLL_PART] = np.array([float(sum(rolled[k])) for k in order], dtype=float)
        values["total"] = sum(values[k] for k in names)
    out = pd.DataFrame({"entry_bar": t[entries][order].astype(np.int64),
                        "exit_bar": np.where(is_open, -1, last_exit)[order].astype(np.int64),
                        "open": is_open[order]})
    for k in names + ("total",):
        out[k] = values[k]
    if len(unknown):
        out.loc[np.isin(order, unknown), [*names, "total"]] = math.nan
    return out


def _at_close(b, t, reason, slot) -> np.ndarray:
    """Which fills are made at their bar's close: a market-on-close, and account rules' flat-by close (design 0037,
    D6), unless it is the one at the open after a gap (``flat_gap``, on a bar without an entry)."""
    late = np.asarray(b["flat_gap"], dtype=float)[t] != 0.0 if "flat_gap" in b else np.zeros(len(t), dtype=bool)
    at_open = late & np.isnan(np.asarray(b["entry_price"], dtype=float)[t])
    return (slot != 1) & ((reason == engine_py.CLOSE) | ((reason == engine_py.FLAT_TIME) & ~at_open))


def _series_parts(params, b, t, reason, slot, times):
    """Design 0039, phase 2: each fill's scaled series and timetable values ``(S, H, fs, fh)`` (prices, then
    fractions; 0 for a constant field), from its bar's ``cost_*`` columns; a fill at the bar's close priced at the
    bar's end by a timetable with ``bar=`` from the timetable at ``times``. None without cost series."""
    if not engine_py.broker_cost_series(params):
        return None
    from .calendars import get_timetable
    at = engine_py.broker_blocks(params)[engine_py.FLAG_COST_SERIES][0]
    k = float(params[at])
    out = []
    for j, (name, (kind, tid)) in enumerate(zip(engine_py.COST_VALUE_NAMES, engine_py.series_kinds(params))):
        if kind == 0.0:
            out.append(np.zeros(len(t)))
            continue
        v = np.asarray(b[name], dtype=float)[t]
        if kind == engine_py.SERIES_TIMETABLE and get_timetable(tid).bar_us:
            moc = _at_close(b, t, reason, slot)
            if moc.any():
                if times is None:
                    raise ValueError("res.costs(): a fill at a bar's close priced by a timetable with `bar=` needs the "
                                     "bars' times (a result indexed by time)")
                tt = get_timetable(tid)
                v = v.copy()
                v[moc] = tt.value(np.asarray(times, dtype=float)[t[moc]] + (tt.bar_us - 1.0))
        out.append(k * (v / 100.0 if j >= 2 else v))
    return out


class _Kept:
    """What ``res.costs()`` keeps of a run's inputs for a capacity strategy without percent costs (``_Impacts``):
    copies of the open and close, in the broker's units (tick counts on a grid); with a margin series, the
    broker's margin args as it read them (initial, maintenance) and whether it stepped each bar; and for a live
    warmup, the live state it started from (``_Seed``); with design 0026's worst fill, the high and low too. One
    instrument's rows, or a panel's long rows."""

    __slots__ = ("open", "close", "high", "low", "initial", "maintenance", "stepped", "seed", "stale", "replay", "_replayed")

    def __init__(self, open_, close, margin=None, seed=None, stale=False, replay=None):
        self.open, self.close = open_, close
        self.high = self.low = None
        self.initial, self.maintenance, self.stepped = margin if margin is not None else (None, None, None)
        self.seed = seed
        # a margin series computed with an operator with memory, on a warmup that continues another: the args
        # computed from this warmup's rows alone aren't the live broker's; ``replay`` gives the live ones
        self.stale = stale
        self.replay, self._replayed = replay, None

    def margin_args(self) -> tuple:
        """(initial, maintenance) as the live broker read them: the replayed ones on a stale warmup (computed
        once, when first needed)."""
        if not self.stale:
            return self.initial, self.maintenance
        if self._replayed is None:
            self._replayed = self.replay()
        return self._replayed

    def take(self, rows, name=None) -> "_Kept":
        """One instrument's part of a panel's: its rows, and its lane's state."""
        cut = (lambda x: None if x is None else x[rows])
        replay = None if self.replay is None else (lambda: self._lane_args(name))
        out = _Kept(cut(self.open), cut(self.close), None, None if self.seed is None else self.seed.lane(name),
                    self.stale, replay)
        out.high, out.low = cut(self.high), cut(self.low)
        out.initial, out.maintenance, out.stepped = cut(self.initial), cut(self.maintenance), cut(self.stepped)
        return out

    def _lane_args(self, name) -> tuple:
        if self._replayed is None:
            self._replayed = self.replay()  # a panel's: instrument -> (initial, maintenance), in its time order
        return self._replayed[name]


class _Seed:
    """The live state a warmup started from: a snapshot of the live stream (the same bytes from either engine),
    read only when ``res.costs()`` or ``res.excursions()`` needs it, on the Python engine (``row``). ``lanes``: a
    live panel's lane per instrument; ``name``: this instrument's (None for one instrument)."""

    def __init__(self, strategy, data, lanes=None, name=None, universe=None, rust=False, listing=(), equity=math.nan):
        self.strategy, self.data, self.lanes, self.name = strategy, data, lanes, name
        self.equity = equity  # one instrument's equity then, as the live object saw it; NaN when it didn't
        self.universe, self.rust = universe, rust  # a live panel's universe; whether the live stream is Rust's
        self.listing = listing  # a live panel's instruments with events queued before they reported
        self._kernels = {}  # the restored kernels, by lane (None: one instrument), shared by a panel's lanes
        self._row = None

    @staticmethod
    def of(strategy, stream, lanes=None, universe=None, listing=(), equity=math.nan):
        """The state ``stream`` holds now, or None while it holds nothing (no tick yet)."""
        from . import snapshot
        data = stream.snapshot()
        if not snapshot.header_of(data)["ticks"]:
            return None
        return _Seed(strategy, data, dict(lanes) if lanes is not None else None, None,
                     list(universe) if universe is not None else None, _stream_engine(stream) is not None,
                     list(listing), equity)

    def lane(self, name):
        if self.lanes is None or name not in self.lanes:
            return None  # an instrument the warmup listed: a fresh lane
        out = _Seed(self.strategy, self.data, self.lanes, name, self.universe, self.rust, self.listing)
        out._kernels = self._kernels
        return out

    def kernels(self):
        """This instrument's kernels in that state, one per node (the snapshot is read once for all lanes)."""
        if not self._kernels:
            program = self.strategy._program(None)
            if self.lanes is None:
                self._kernels[None] = program.restore(self.data).rows.fns
            else:
                stream = program.restore_panel(self.data)
                self._kernels.update((j, lane.kernels) for j, lane in enumerate(stream._lanes))
                self._kernels["equity"] = next(iter(stream._held.values()), [])  # each sleeve's latest (`cs_account`)
        return self._kernels[None if self.lanes is None else self.lanes[self.name]]

    def opening(self) -> float:
        """The equity the warmup began with: this instrument's, or a panel's account (no ``name``). NaN when it isn't
        known: one instrument's position, right after ``load_state`` (the state has no last close to value it at)."""
        if self.lanes is None:
            if self.equity == self.equity:
                return self.equity
            row = self.row()
            return row["cash"] if row["position"] == 0.0 else math.nan
        if self.name is None:
            some = next(iter(self.lanes), None)
            held = [] if some is None else (self.lane(some).kernels() and self._kernels["equity"])
            return engine_py.account_sum(held, self.strategy.sleeves, self.strategy.sleeve)
        self.kernels()
        held = self._kernels["equity"][self.lanes[self.name]]
        return self.strategy.sleeve if held != held else held

    def held(self) -> float:
        """The units this instrument held."""
        return self.broker().qty

    def broker(self):
        """This instrument's broker in that state."""
        return self.kernels()[next(i for i, n in enumerate(self.strategy.ir.nodes) if n.op == "broker")]

    def replay(self, feed):
        """The broker's margin args (initial, maintenance) on each row a warmup fed (``broker_args``). One instrument:
        two arrays; a panel: instrument -> (initial, maintenance), each in the instrument's time order."""
        a = _broker_blocks(self.strategy.ir)[engine_py.FLAG_MARGIN][1]
        out = self.broker_args(feed, (a, a + 1))
        return tuple(out) if self.lanes is None else {name: tuple(x) for name, x in out.items()}

    def broker_args(self, feed, positions):
        """The broker's args at ``positions`` on each row a warmup fed, as the live stream computed them: the program
        restored from this state on the Python engine, ``feed(live)`` feeding it the warmup's rows the way the
        warmup did. One instrument: an array with a row per position; a panel: instrument -> such an array, in the
        instrument's time order."""
        s = self.strategy
        br = next(n for n in s.ir.nodes if n.op == "broker")
        at = [br.args[j] for j in positions]
        program = s._program(None)
        if self.lanes is None:
            live = s.live(engine="python")
            live._stream = stream = program.restore(self.data)
            live._row = int(stream.ticks)
            got, run = [], stream._run

            def step(inputs, ends):
                vals = run(inputs, ends)
                got.append([vals[i] for i in at])
                return vals
            stream._run = step
            feed(live)
            return np.array(got, dtype=float).reshape(-1, len(at)).T.copy()
        order = sorted(self.lanes, key=self.lanes.get)
        live = s.live(universe=list(dict.fromkeys([*self.universe, *order, *self.listing])), engine="python")
        live._stream = stream = program.restore_panel(self.data)
        live._restored(order, None, self.listing)
        got, update = {}, stream.update

        def cross_section(values, presence, listings=None):
            out = update(values, presence, listings)
            for j, here in enumerate(presence):
                if here:
                    v = stream._lanes[j].vals
                    got.setdefault(j, []).append([v[i] for i in at])
            return out
        stream.update = cross_section
        feed(live)
        return {inst: np.array(got.get(j, []), dtype=float).reshape(-1, len(at)).T.copy()
                for j, inst in enumerate(live._lanes)}

    def row(self) -> dict:
        """The broker's state at the last close before the warmup, as ``_Impacts`` and ``excursions`` read a bar
        before the first: the position, average price, cash and resting levels (in the broker's units), the
        liquidation level, the waiting entry's stop and target values and its age (None without ``expire=``: the
        broker doesn't count it), the open reference latched at that close (with ``capacity``), and the margin rates read there."""
        if self._row is None:
            s = self.strategy
            kernels = self.kernels()
            nodes = s.ir.nodes
            bi = next(i for i, n in enumerate(nodes) if n.op == "broker")
            br = kernels[bi]
            row = {"position": br.qty, "avg_price": br.avg, "cash": br.cash, "stop": br.stop, "target": br.target,
                   "entry_limit": br.pend_limit, "entry_stop": br.pend_trigger if br.entry_orders else math.nan,
                   "liq_price": br._liq_check(br.m_l, br.m_s) if br.margin else math.nan, "next_entry": br.pend, "ref_q": br.ref_q,
                   "pend_stop": br.pend_stop, "pend_target": br.pend_target,
                   "age": br.age if br.expire != 0.0 else None,
                   "rates": (br.i_l, br.m_l, br.i_s, br.m_s) if br.margin else None}
            if "open_volume" not in s.output_names:
                self._row = row
                return row
            # the open reference latched at the last close: `_open_reference`'s scan holds (NaN flag, value)
            latch = nodes[s.ir.outputs[list(s.output_names).index("open_volume")]]
            scans = [j if nodes[j].op == "scan" else nodes[j].args[0] for j in latch.args
                     if nodes[j].op == "scan" or (nodes[j].op == "slot" and nodes[nodes[j].args[0]].op == "scan")]
            missing, value = kernels[scans[0]].state[:2]
            row["open_volume"] = math.nan if missing != 0.0 else value
            self._row = row
        return self._row


def kept_prices(strategy, columns, layout=None, engine=None, seed=None, feed=None):
    """What ``res.costs()`` keeps of a backtest's or warmup's inputs (``_Kept``), for a capacity strategy without
    percent costs; None for any other. ``columns``: name -> values, in the broker's units; with a margin series,
    its args come from ``layout`` (the ``Layout`` the program ran on, or a function that makes it), computed on
    ``engine`` (``_margin_values``); ``seed``: a warmup's starting state; ``feed()``, called only when a replay
    may be needed (``_Seed.replay``), copies the warmup's inputs and returns a function that feeds a live object
    those copies the way the warmup fed it."""
    if not _keeps_prices(strategy):
        return None
    kept = _kept_prices(strategy, columns, layout, engine, seed, feed)
    if strategy._worst_fill:
        kept.high, kept.low = (np.array(columns[k], dtype=float) for k in ("high", "low"))
    return kept


def _kept_prices(strategy, columns, layout, engine, seed, feed) -> _Kept:
    o, c = (np.array(columns[k], dtype=float) for k in ("open", "close"))
    if _margin_constants(strategy.ir) is not None or engine_py.FLAG_MARGIN not in _broker_blocks(strategy.ir):
        return _Kept(o, c, seed=seed)
    margin, sub = _margin_values(strategy.ir, layout() if callable(layout) else layout, engine)
    if seed is None or not _stateful(sub):
        return _Kept(o, c, margin, seed)
    # the live state's memory is what the args read: replay the warmup from it, unless the live stream was Rust's
    # and the args use exp, log or pow, whose libm results the Python engine may not reproduce bit for bit
    libm = seed.rust and any(n.op in ("exp", "log", "pow") for n in sub.nodes)
    if libm or feed is None:
        return _Kept(o, c, margin, seed, stale=True)
    run = feed()  # copies of the warmup's inputs, made now: never the caller's data, which may change later
    return _Kept(o, c, margin, seed, stale=True, replay=lambda: seed.replay(run))


def _replay_feed(strategy, arrays, cols):
    """For ``_Seed.replay`` of one instrument's warmup: copies of the columns the stream was fed (and of the event
    tables), and a function feeding them to a live object's stream."""
    import copy
    columns = [np.array(a, dtype=np.float64, copy=True) for a in arrays]
    tables = None
    if strategy.event_inputs:
        tables = [("global", tb) for tb in copy.deepcopy(strategy._split_events(cols, single=True)[1])]
    return lambda live: live._stream.feed(columns) if tables is None else live._stream.feed(columns, tables)


def _stream_engine(stream):
    """The engine module a live stream runs on (None: Python)."""
    from . import engine_rust
    return engine_rust if type(stream).__module__ == engine_rust.__name__ else None


def _keeps_prices(strategy) -> bool:
    params = next(n for n in strategy.ir.nodes if n.op == "broker").params
    return engine_py.broker_capacity(params) and not engine_py.broker_cost_bits(params)


def long_prices(strategy, long, layout=None, engine=None, seed=None, feed=None):
    """``kept_prices`` from a panel's long frame (its rows' order), ticked inputs as tick counts."""
    from . import ticks
    if not _keeps_prices(strategy):
        return None
    types = dict(strategy.inputs)
    cols = {}
    for k in ("open", "close") + (("high", "low") if strategy._worst_fill else ()):
        a = np.asarray(long.src[k], dtype=float)
        cols[k] = ticks.tick_counts(a, types[k].tick, k) if types[k].tick is not None else a
    return kept_prices(strategy, cols, layout, engine, seed, feed)


def _quietly(fn, *args):
    """``fn(*args)`` with its warnings dropped: a layout made again for ``kept_prices``, already warned about."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args)


def _excursion_inputs(strategy, layout, bars, seed=None, feed=None) -> dict:
    """What ``excursions.table`` reads of the data a result ran on, made again from ``layout``, in its rows' order:
    the open, high, low and close the broker read (``ohlc``, in its units), its order args (``excursions.ARGS``:
    the entry, the exit, the stop, the entry's limit and stop levels; NaN for one the broker hasn't), with a
    margin series its margin args (``margin``, else None), and for a futures strategy the chain stage's columns the
    broker rolls by (``roll``, else None). Refuses data whose rows aren't the result's ``bars``'.
    For a live warmup that continues another, args computed from its rows alone aren't what the live broker read when
    an operator with memory made them: ``seed`` is the state it started from and ``feed()`` gives the function that
    feeds its rows to a live object (``_Seed.broker_args``)."""
    from . import excursions
    ir = strategy.ir
    blocks = _broker_blocks(ir)
    series = engine_py.FLAG_MARGIN in blocks and _margin_constants(ir) is None
    positions = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # open, high, low, close, entry, exit, stop, target, limit (``step``)
    if engine_py.FLAG_ENTRY_ORDERS in blocks:
        positions.append(blocks[engine_py.FLAG_ENTRY_ORDERS][1])  # the entry's stop level (design 0036)
    if series:
        a = blocks[engine_py.FLAG_MARGIN][1]
        positions += [a, a + 1]
    n_own = len(positions)
    if engine_py.FLAG_ROLL in blocks:  # design 0038: the roll's factor, the old contract's open, the expiry flag
        a = blocks[engine_py.FLAG_ROLL][1]
        positions += [a, a + 1, a + 2]
    n_rolled = len(positions)
    delay = engine_py.FLAG_DELAY in blocks
    if delay:  # design 0026: the order args as the rules give them, and the split the waiting ones cross
        params = next(n for n in ir.nodes if n.op == "broker").params
        waits = (0, 1, 2, 3) + engine_py.broker_order_args(params) + ((blocks[engine_py.FLAG_SPLIT][1],)
                                                                      if engine_py.FLAG_SPLIT in blocks else ())
        positions += waits
    cols, sub = _broker_arg_values(ir, layout, tuple(positions))
    index = layout.index if layout.long is None else layout.long.index
    if cols.shape[1] != len(bars):
        raise ValueError(f"excursions need the data the backtest ran on: this data has {cols.shape[1]} rows, the "
                         f"result {len(bars)}")
    if index is not None and not index.equals(bars.index):
        raise ValueError("excursions need the data the backtest ran on: this data's index isn't the result's")
    if seed is not None and _stateful(sub):
        got = _quietly(seed.broker_args, feed(), positions)
        if layout.long is None:
            cols = got
        else:
            cols = np.empty_like(cols)
            for j, name in enumerate(layout.g.lanes):
                cols[:, layout.g.lane_rows(j)] = got[name]
    if delay:
        cols = np.array(cols, dtype=float)
        lanes = ([(None, slice(None))] if layout.long is None
                 else [(name, layout.g.lane_rows(j)) for j, name in enumerate(layout.g.lanes)])
        for name, rows in lanes:
            start = seed if seed is None or name is None else seed.lane(name)
            late = _delayed_args(ir, cols[n_rolled:, rows], waits, bars.iloc[rows], start)
            for k, p in enumerate(positions[:n_own]):
                if p in late:
                    cols[k, rows] = late[p]
        cols = cols[:n_rolled]
    out = dict(zip(excursions.ARGS[:5], cols[4:9]), ohlc=cols[:4],
               margin=(cols[n_own - 2], cols[n_own - 1]) if series else None,
               roll=tuple(cols[n_own:]) if engine_py.FLAG_ROLL in blocks else None)
    out["stop_level"] = cols[9] if engine_py.FLAG_ENTRY_ORDERS in blocks else np.full(cols.shape[1], math.nan)
    return out


def _delayed_args(ir, values, positions, bars, seed) -> dict:
    """The order args a delayed broker (design 0026, §3.2) read on each row of one instrument, by their position in
    its arg list, from what the rules gave (``values``, a row per one of ``positions``): the broker's own delay line,
    from the state a warmup started from (``seed``). ``bars``: the instrument's result, whose position and orders at
    each close say on which side a waiting level goes back on a tick grid after a split."""
    bi = next(i for i, n in enumerate(ir.nodes) if n.op == "broker")
    br = engine_py.Broker(ir.nodes[bi].params, overflow=engine_py._Overflow())
    if seed is not None:
        was = seed.kernels()[bi]
        br.line, br.d_at = [list(row) for row in was.line], was.d_at
        br.qty, br.pend, br.pend_exit = was.qty, was.pend, was.pend_exit
        br.pend_limit, br.pend_trigger = was.pend_limit, was.pend_trigger
    qty, pend, out_next, limit_, trigger = (
        bars[k].to_numpy(dtype=float) if k in bars else np.full(len(bars), math.nan)
        for k in ("position", "next_entry", "next_exit", "entry_limit", "entry_stop"))
    args = [math.nan] * (max(positions) + 1)
    out = {p: np.empty(values.shape[1]) for p in br.d_pos}
    for t in range(values.shape[1]):
        for p, v in zip(positions, values[:, t]):
            args[p] = v
        if br.split:
            q = engine_py.split_ratio(args[br.q_arg])
            if q != 1.0:
                br._split_line(q)
        read = br._delayed(args)
        for p, column in out.items():
            column[t] = read[p]
        br.qty, br.pend, br.pend_exit = qty[t], pend[t], out_next[t] != 0.0
        br.pend_limit, br.pend_trigger = limit_[t], trigger[t]
    return out


def _stateful(sub) -> bool:
    """Whether a sub-program (``_sub_ir``, or None) has an operator with memory: its value on a row depends on the
    rows before."""
    return sub is not None and any(n.gate is not None or hasattr(getattr(fn, "__self__", fn), "save")
                                   for n, fn in zip(sub.nodes, engine_py._Rows(sub.nodes).fns) if fn is not None)


def _broker_blocks(ir) -> dict:
    return engine_py.broker_blocks(next(n for n in ir.nodes if n.op == "broker").params)


def _margin_constants(ir):
    """The broker's margin series args ``(initial, maintenance)`` when both are constants, else None."""
    br = next(n for n in ir.nodes if n.op == "broker")
    blocks = engine_py.broker_blocks(br.params)
    if engine_py.FLAG_MARGIN not in blocks:
        return None
    a = blocks[engine_py.FLAG_MARGIN][1]
    nodes = [ir.nodes[br.args[a + j]] for j in (0, 1)]
    return tuple(float(x.params[0]) for x in nodes) if all(x.op == "const" for x in nodes) else None


def _margin_values(ir, layout, engine=None) -> tuple:
    """((the broker's initial and maintenance margin args, each bar's; True where it stepped the bar, all of
    its open, high, low and close given), the sub-program that computed them, or None), as the program computed them
    on ``layout``, in its rows' order (a panel's long rows). A constant or an input is read as it is; anything
    else runs the part of the program it reads (``_sub_ir``) on ``engine``, the engine the run used (the module,
    or None for Python), so its values are the ones the broker read."""
    br = next(n for n in ir.nodes if n.op == "broker")
    a = engine_py.broker_blocks(br.params)[engine_py.FLAG_MARGIN][1]
    cols, sub = _broker_arg_values(ir, layout, (0, 1, 2, 3, a, a + 1), engine)
    stepped = np.all(~np.isnan(cols[:4]), axis=0)
    return (cols[4].copy(), cols[5].copy(), stepped), sub


def _broker_arg_values(ir, layout, positions, engine=None) -> tuple:
    """(the broker's args at ``positions`` (indices into its arg list), one row each, every bar's, in ``layout``'s
    rows' order (a panel's long rows); the sub-program that computed them, or None). A constant or an input is
    read as it is; anything else runs the part of the program it reads (``_sub_ir``) on ``engine`` (the module, or
    None for Python). Args 0 to 3 are the open, high, low and close the broker read, in its units."""
    from . import panel
    br = next(n for n in ir.nodes if n.op == "broker")
    want = [br.args[j] for j in positions]
    cells = None if layout.kind is None else layout.engine[2]
    n = len(layout.arrays[0])
    values, run = {}, []
    for i in want:
        node = ir.nodes[i]
        if node.op == "const":
            values[i] = np.full(n, float(node.params[0]))
        elif node.op == "input":
            values[i] = np.asarray(layout.arrays[int(node.params[0])], dtype=float)
        elif i not in run:
            run.append(i)
    sub = None
    if run:
        sub = _sub_ir(ir, run)
        ev = {} if layout.events is None else {"events": layout.events}
        program = engine.RustProgram(sub, sub.to_text()) if engine and not ev else engine_py.PyProgram(sub)
        if layout.kind is None:
            out = program.batch(layout.arrays, **ev)
        else:
            t, lane, _ = layout.engine
            T, N = layout.g.shape
            out = program.batch_panel_long(layout.arrays, t, lane, N, T, None, **ev)
        values.update(zip(run, np.asarray(out, dtype=float)))
    return panel.from_engine(np.vstack([values[i] for i in want]), cells), sub


def _sub_ir(ir, outputs):
    """The part of ``ir`` that ``outputs`` (node indices) read, as a program whose outputs they are: the same
    inputs, its nodes renumbered in order."""
    import dataclasses
    keep, todo = set(), list(outputs)
    while todo:
        i = todo.pop()
        if i in keep:
            continue
        keep.add(i)
        node = ir.nodes[i]
        todo += list(node.args) + ([node.gate] if node.gate is not None else [])
        todo += range(i + 1, i + node.n_out)  # a node with several outputs keeps its slots after it
        if node.op == engine_py.TRADE:  # a trade is half of its broker's step (design 0036, phase 4): the whole region
            todo.append(next(j for j, x in enumerate(ir.nodes) if x.op == "broker"
                             and engine_py.broker_trade(x.params)))
    order = sorted(keep)
    new = {old: k for k, old in enumerate(order)}
    nodes = []
    for old in order:
        node = ir.nodes[old]
        nodes.append(dataclasses.replace(node, args=tuple(new[x] for x in node.args),
                                         gate=None if node.gate is None else new[node.gate]))
    return dataclasses.replace(ir, nodes=nodes, outputs=[new[i] for i in outputs])


# --- design 0021: the capacity summary (D14) -------------------------------------
def _usable(w):
    return w > 0.0  # False for NaN, zero and negative (D3)


def _instrument_capacity(b, cap, open_from) -> dict:
    """The capacity counts of one instrument's bars (``b``: column -> array, in time order)."""
    f = {c: np.asarray(b[c], dtype=float) for c in ("entry_req", "entry_qty", "entry_price", "exit_price",
                                                     "exit_reason", "exit_qty", "exit2_price", "exit2_reason",
                                                     "exit2_qty", "impact", "volume", "open_volume")}
    T = len(f["volume"])
    w_bar = f["volume"]
    w_open = w_bar if open_from == 1.0 else np.r_[math.nan, f["open_volume"][:-1]] if T else w_bar
    req, got = f["entry_req"], f["entry_qty"]
    due = ~np.isnan(req) & (req != 0.0)
    filled = np.where(np.isnan(got), 0.0, np.abs(got))
    capped = due & (filled < np.abs(req))
    out = {"entries": int(due.sum()), "entries_capped": int(capped.sum()),
           "requested": float(np.abs(req[due]).sum()), "filled": float(filled[due].sum()),
           "impact": float(np.nansum(f["impact"])), "starved": 0, "over_cap": 0, "participation": []}
    for t in range(T):
        # the bar's fills in the broker's order: an exit at the open or intrabar, the entry, a market-on-close
        slots = [(f["exit_price"][t], f["exit_reason"][t], f["exit_qty"][t]),
                 (f["exit2_price"][t], f["exit2_reason"][t], f["exit2_qty"][t])]
        entry = abs(got[t]) if not math.isnan(got[t]) else 0.0
        zero = (not math.isnan(req[t]) and req[t] != 0.0 and entry == 0.0) or any(
            q == 0.0 and math.isnan(px) for px, _, q in slots)
        if zero and not (_usable(w_open[t]) and _usable(w_bar[t])):
            out["starved"] += 1
        u = 0.0
        late = engine_py.after_entry(slots[0][1])  # a market-on-close or a liquidation (0022): after the entry
        if not late:
            u = u + (abs(slots[0][2]) if not math.isnan(slots[0][0]) else 0.0)
        u = u + entry
        for px, why, q in (slots if late else slots[1:]):
            if engine_py.after_entry(why) and not math.isnan(px):
                # a forced fill (a delisting, D7, or a liquidation, design 0022) is the only one that can fill
                # past what is left of the budget (a liquidation's is the bar's own volume here)
                budget = (math.inf if w_bar[t] == math.inf else cap * w_bar[t]) if _usable(w_bar[t]) else 0.0
                room = budget - u
                # (a close the cap would have left only rounding of fills whole: not past it)
                if abs(q) * (1.0 - engine_py.LEVEL_SNAP) > (room if room > 0.0 else 0.0):
                    out["over_cap"] += 1
            u = u + (abs(q) if not math.isnan(px) else 0.0)
        if u > 0.0 and _usable(w_bar[t]):
            out["participation"].append(0.0 if w_bar[t] == math.inf else u / w_bar[t])
    return out


def capacity_summary(instruments, trades, strategy) -> dict:
    """``res.capacity`` (design 0021, D14) from the bars of each instrument
    and the trade list. ``fill_rate`` is filled over requested entry units
    (the requested size of an entry that filled nothing has no fill price);
    ``carried`` counts the trades whose exit took several fills, and
    ``exit_fills_max`` the most fills one took; ``participation_mean`` / ``participation_max`` are each bar's filled
    units over its own volume, on bars with fills; ``impact_share`` is the
    impact over the closed trades' P&L before impact (NaN unless positive);
    ``starved`` counts bars where an order filled nothing and a reference
    volume was NaN, zero or negative (W0912); ``over_cap`` counts forced
    fills (delistings and liquidations) past the cap (W0913)."""
    cap, _k, open_from = strategy._capacity_params
    parts = [_instrument_capacity(b, cap, open_from) for b in instruments]
    total = {k: sum(p[k] for p in parts) for k in ("entries", "entries_capped", "requested", "filled", "impact",
                                                    "starved", "over_cap")}
    part = [x for p in parts for x in p["participation"]]
    multi = trades[trades["exit_fills"] > 1] if "exit_fills" in trades else trades.iloc[:0]
    gross = float(trades["pnl"].sum()) + total["impact"] if len(trades) else math.nan
    return {
        "entries": total["entries"], "entries_capped": total["entries_capped"],
        "capped_share": total["entries_capped"] / total["entries"] if total["entries"] else math.nan,
        "fill_rate": total["filled"] / total["requested"] if total["requested"] else math.nan,
        "carried": len(multi), "exit_fills_max": int((multi["exit_fills"]).max()) if len(multi) else 0,
        "participation_mean": float(np.mean(part)) if part else math.nan,
        "participation_max": float(np.max(part)) if part else math.nan,
        "impact": total["impact"], "impact_share": total["impact"] / gross if gross > 0.0 else math.nan,
        "starved": total["starved"], "over_cap": total["over_cap"]}


def _warn_capacity(strategy, summary, stacklevel=3) -> None:
    """W0912 and W0913, each once per backtest (design 0021, D14)."""
    import warnings

    from .diagnostics import WeirWarning
    if summary["starved"]:
        warnings.warn(f"W0912: `{strategy.name}` had {summary['starved']} bar(s) where an order was due and its "
                      "reference volume was NaN, zero or negative: nothing filled there (design 0021, D3). Check "
                      "the `volume` data, or pass `+inf` on bars that should fill without a cap",
                      WeirWarning, stacklevel=stacklevel)
    if summary["over_cap"]:
        warnings.warn(f"W0913: `{strategy.name}` had {summary['over_cap']} forced fill(s) (delisting closes, "
                      "liquidations) past the participation cap: they fill in full, with impact at their real "
                      "participation (design 0021, D7)", WeirWarning, stacklevel=stacklevel)


# --- design 0022: the margin summary and its warnings ----------------------------------
MARGIN_CAPPED_CODE, MARGIN_CLAMPED_CODE = "W0914", "W0916"
BAR_SPACING_CODE = "W0951"  # allocated by the wave-1 coordinator: design 0022 names no code for `bar=`'s check


def _first(times, flags):
    hit = np.flatnonzero(np.asarray(flags, dtype=float) != 0.0)
    if not len(hit):
        return None
    return times[hit[0]] if times is not None else int(hit[0])


def margin_summary(instruments, times=None) -> dict:
    """``res.margin`` (design 0022) from each instrument's bars (``b``: column ->
    array, in time order; ``times``: each one's bar labels, or None for
    positions). Counts: ``liquidations`` (exits with reason ``liquidation``),
    ``capped`` (entries cut by initial margin beyond the commission's room, or
    placed on an equity at or below 0: W0914), ``clamped`` (bars where a margin
    series value was out of range, so the constant applied: W0916), ``refused`` (short entries
    refused for a NaN borrow rate), ``forgiven`` (the deficits forgiven, in
    money); ``first_capped`` / ``first_clamped`` (the first bar of each, the
    earliest instrument's); and the financing totals ``funding``, ``borrow``,
    ``carry`` (costs positive: a short collecting funding drives ``funding``
    negative), each instrument's last value summed in lane order."""
    out = {"liquidations": 0, "capped": 0, "clamped": 0, "refused": 0, "forgiven": 0.0,
           "funding": 0.0, "borrow": 0.0, "carry": 0.0, "first_capped": None, "first_clamped": None}
    for j, b in enumerate(instruments):
        at = None if times is None else times[j]
        for slot in ("exit_reason", "exit2_reason"):
            out["liquidations"] += int(np.sum(np.asarray(b[slot], dtype=float) == engine_py.LIQUIDATION))
        for key, col in (("capped", "margin_capped"), ("clamped", "margin_clamped"), ("refused", "borrow_refused")):
            out[key] += int(np.sum(np.asarray(b[col], dtype=float) != 0.0))
        out["forgiven"] = out["forgiven"] + float(np.sum(np.asarray(b["forgiven"], dtype=float)))
        for key in ("funding", "borrow", "carry"):
            col = np.asarray(b[key], dtype=float)
            if len(col):
                out[key] = out[key] + float(col[-1])
        for key, col in (("first_capped", "margin_capped"), ("first_clamped", "margin_clamped")):
            first = _first(at, b[col])
            if first is not None and (out[key] is None or first < out[key]):
                out[key] = first
    return out


def _warn_margin(strategy, summary, stacklevel=3) -> None:
    """W0914 and W0916, each once per backtest with the count and the first bar (design 0022, D3 and §3.1)."""
    import warnings

    from .diagnostics import WeirWarning
    if summary["capped"]:
        warnings.warn(f"{MARGIN_CAPPED_CODE}: `{strategy.name}` had {summary['capped']} entr"
                      f"{'y' if summary['capped'] == 1 else 'ies'} cut by initial margin (the first at "
                      f"{summary['first_capped']}): the equity didn't support the size asked for, so each was cut "
                      "to the largest quantity it did (or placed nothing on an equity at or below 0; design 0022, "
                      "D3)", WeirWarning, stacklevel=stacklevel)
    if summary["clamped"]:
        warnings.warn(f"{MARGIN_CLAMPED_CODE}: `{strategy.name}` had {summary['clamped']} bar(s) where a margin "
                      f"series value was out of range (the first at {summary['first_clamped']}): the side's Margin "
                      "constant applied on those bars instead (initial must be at least 1e-6, maintenance in "
                      "[0, initial] and below 1; design 0022, §3.1)",
                      WeirWarning, stacklevel=stacklevel)


def _warn_bar_spacing(strategy, times_us_per_instrument, stacklevel=3) -> None:
    """``bar=`` against the data's spacing: the most common gap between consecutive bars of any instrument
    (design 0022, §4: "a mismatch warns")."""
    if strategy.bar is None or not strategy._funding_used:  # only funding reads `bar=` (D10)
        return
    gaps = [np.diff(np.asarray(t, dtype=np.int64)) for t in times_us_per_instrument if len(t) > 1]
    gaps = np.concatenate(gaps) if gaps else np.array([], dtype=np.int64)
    _say_bar_spacing(strategy, *np.unique(gaps[gaps > 0], return_counts=True), stacklevel + 1)


def _say_bar_spacing(strategy, values, counts, stacklevel) -> None:
    """``_warn_bar_spacing`` from the gaps between bars (``values``, sorted) and how often each comes."""
    if not len(values):
        return
    spacing = int(values[np.argmax(counts)])
    bar = int(strategy._financing_params[4])
    if spacing != bar:
        import warnings

        from .diagnostics import WeirWarning
        warnings.warn(f"{BAR_SPACING_CODE}: `{strategy.name}` declares bar={strategy.bar!r} ({bar} µs), but its "
                      f"data's bars are most often {spacing} µs apart: funding settlements are assigned to bars by "
                      "the declared length (a settlement at known_at belongs to the bar at t with t + bar >= "
                      "known_at; design 0022, D10), so check `bar=`", WeirWarning, stacklevel=stacklevel)


STOP_LIMIT_REFUSED_CODE = "W0955"  # design 0036, §5.3


def _warn_stop_limits(strategy, bars, stacklevel=3) -> None:
    """W0955 once per backtest: stop-limit requests whose limit was on the wrong side of their stop, so they placed
    nothing (design 0036, D2), with the count and the first bar."""
    flags = bars["stop_limit_refused"].to_numpy(dtype=float)
    hit = np.flatnonzero(flags != 0.0)
    if len(hit):
        index = bars.index
        _say_stop_limits(strategy, len(hit), index[hit[0]] if index is not None and type(index).__name__ != "RangeIndex"
                         else int(hit[0]), stacklevel + 1)


def _say_stop_limits(strategy, count, first, stacklevel) -> None:
    """``_warn_stop_limits`` from the number of requests refused and the first one's bar."""
    import warnings

    from .diagnostics import WeirWarning
    warnings.warn(f"{STOP_LIMIT_REFUSED_CODE}: `{strategy.name}` had {count} stop-limit request(s) with the limit "
                  f"on the wrong side of the stop (the first at {first}): each placed nothing. A buy stop-limit's "
                  "limit must be at or above its stop, a sell's at or below it (design 0036, D2)",
                  WeirWarning, stacklevel=stacklevel)


# W0952 to W0954 (design 0036, phase 3): the broker's column that counts each, its code and what it says
SIZING_WARNINGS = {
    "size_invalid": ("W0952", "not placed because the size was NaN, zero, negative or infinite, or the lot wasn't a "
                              "positive decimal, when it was decided (design 0036, D4)"),
    "size_zero": ("W0953", "whose size rounded to 0 lots: each placed nothing (design 0036, D5)"),
    "cash_short": ("W0954", "sized at the decision that cost more at the fill than the account's cash: the price moved "
                            "up after the size was fixed, or the size is larger than the account (design 0036, D5)")}


def _warn_sizing(strategy, bars, stacklevel=3) -> None:
    """Design 0036, phase 3's runtime warnings, each once per backtest with the count and the first bar: W0952 (entries
    not placed because their size was NaN, 0, negative or infinite), W0953 (entries rounded to 0 lots), W0954
    (decision-sized buys that cost more than the cash)."""
    index = bars.index
    for col in SIZING_WARNINGS:
        hit = np.flatnonzero(bars[col].to_numpy(dtype=float) != 0.0)
        if len(hit):
            first = index[hit[0]] if index is not None and type(index).__name__ != "RangeIndex" else int(hit[0])
            _say_sizing(strategy, col, len(hit), first, stacklevel + 1)


def _say_sizing(strategy, col, count, first, stacklevel) -> None:
    """One of ``_warn_sizing``'s, from the number of entries and the first one's bar."""
    import warnings

    from .diagnostics import WeirWarning
    code, text = SIZING_WARNINGS[col]
    warnings.warn(f"{code}: `{strategy.name}` had {count} entr{'y' if count == 1 else 'ies'} (the first at {first}) {text}",
                  WeirWarning, stacklevel=stacklevel)


def _held_runs(held) -> tuple:
    """(bars held, the first, the longest run of consecutive ones) of a 0/1 array."""
    hit = np.flatnonzero(held)
    if not len(hit):
        return 0, None, 0
    breaks = np.flatnonzero(np.diff(hit) != 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(hit) - 1]
    return len(hit), int(hit[0]), int((ends - starts).max() + 1)


def _warn_cost_series(strategy, res, stacklevel=3) -> None:
    """Design 0039, phase 2's runtime warnings, each once per backtest: W0970 (invalid series values held at the
    last valid one: the bars, the first, the longest run), W0971 (entries refused before a series had a valid
    value), W0972 (entries refused by ``max_age``), W0973 (a timetable none of whose windows holds any row's
    start), W0974 (a percent series whose valid values are all positive and below 0.001)."""
    from .calendars import get_timetable
    params = next(n for n in strategy.ir.nodes if n.op == "broker").params
    kinds = engine_py.series_kinds(params)
    parts = [res[n].bars for n in res.instruments] if isinstance(res, PanelResult) else [res.bars]
    held = [_held_runs(b["cost_held"].to_numpy(dtype=float) > 0.0) for b in parts]
    facts = {"held": sum(h[0] for h in held), "longest": max((h[2] for h in held), default=0)}
    if facts["held"]:
        k = next(i for i, h in enumerate(held) if h[0])
        facts["first"] = parts[k].index[held[k][1]]
        facts["where"] = f" of `{res.instruments[k]}`" if len(parts) > 1 else ""
    for key, col in (("unseen", "cost_unseen"), ("stale", "cost_stale")):
        facts[key] = int(sum((b[col].to_numpy(dtype=float) != 0.0).sum() for b in parts))
    times = res._times_us()
    facts["missed"], facts["small"] = [], []  # the timetables no row falls in, the percent series that look small
    for j, (kind, tid) in enumerate(kinds):
        if kind == engine_py.SERIES_TIMETABLE and times:
            us = np.concatenate([np.asarray(x, dtype=float) for x in times])
            if len(us) and not get_timetable(tid).index(us).any():
                facts["missed"].append(j)
        if kind == 1.0 and j >= 2:
            v = np.concatenate([b[engine_py.COST_VALUE_NAMES[j]].to_numpy(dtype=float) for b in parts])
            v = v[~np.isnan(v)]
            if len(v) and ((v > 0.0) & (v < SMALL_PERCENT)).all():
                facts["small"].append(j)
    _say_cost_series(strategy, facts, stacklevel + 1)


def _say_cost_series(strategy, facts, stacklevel) -> None:
    """``_warn_cost_series`` from what the bars showed (``facts``)."""
    import warnings

    from .diagnostics import WeirWarning
    say = lambda msg: warnings.warn(msg, WeirWarning, stacklevel=stacklevel + 1)  # noqa: E731
    if facts["held"]:
        say(f"W0970: `{strategy.name}`'s cost series held an invalid value (NaN, negative, infinite, or a percent of "
            f"100 or more) at its last valid one on {facts['held']} bar(s), the first at {facts['first']}"
            f"{facts['where']}, the longest run {facts['longest']} bar(s): fills there paid the last valid cost "
            "(design 0039, D4)")
    n = facts["unseen"]
    if n:
        say(f"W0971: `{strategy.name}` refused {n} entr{'y' if n == 1 else 'ies'} because a cost series had no "
            "valid value yet (warm-up); exits always fill (design 0039, D4)")
    n = facts["stale"]
    if n:
        say(f"W0972: on {n} bar(s) of `{strategy.name}`, a new entry was refused or a resting one held back because "
            "a cost series' value was older than max_age; exits always fill (design 0039, D4)")
    for j, name in enumerate(engine_py.COST_SERIES_FIELDS):
        if j in facts["missed"]:
            say(f"W0973: no row's start falls in any window of `{name}`'s timetable, so every fill paid its "
                "default: daily bars stamped at midnight, or bars stamped at their close? Stamp each bar at "
                "its start (design 0039, D5; design 0018, §3.6)")
        if j in facts["small"]:
            say(f"W0974: every valid value of the `{name}` series is positive and below 0.001 percent: it "
                f"looks like a fraction given as a percent ({name} is in percent: 0.1 means 0.1%, 1 basis "
                "point is 0.01; design 0039, D1)")


def _warn_fill_bar(strategy, stacklevel=3) -> None:
    """``Capacity(open_from="fill_bar")`` warns at every backtest (design 0021, D1)."""
    if strategy.capacity is None or strategy.capacity.open_from != "fill_bar":
        return
    import warnings

    from .diagnostics import WeirWarning
    warnings.warn(f"{FILL_BAR_CODE}: `{strategy.name}` caps fills at the open by the fill bar's own volume "
                  "(open_from=\"fill_bar\"): that volume trades after the open, so this is a lookahead inside the "
                  "bar, kept to measure how much it flatters the strategy; no live process can trade it. The "
                  "default, open_from=\"decision\", reads a volume known at the decision close",
                  WeirWarning, stacklevel=stacklevel)


FILL_BAR_CODE = "W0950"  # allocated by the wave-1 coordinator: design 0021 names no code for D1's warning


RESTATED_NOTE = "not point in time: computed from a restated event table (design 0023, D6)"


def _point_in_time(strategy, out: dict) -> dict:
    """``stats()`` of a restated strategy say so above their numbers (design 0023, D6)."""
    return {"note": RESTATED_NOTE, **out} if strategy.restated else out


class Result(Tables):
    """A backtest: ``bars`` (every broker column per bar), ``equity``, ``trades``."""

    def __init__(self, bars, strategy: Strategy, capital: float | None = None, prices=None, split=None, seed=None,
                 dividend=None):
        self.bars = bars
        self.strategy = strategy
        # design 0020: each bar's split (`_split`), for a broker that rescales across them; the trades' split_ratio
        self._split = None if split is None else np.asarray(split, dtype=float)
        # phase 4: each bar's dividend per share (`_cash`), for a broker paid them: what it adds to the cash
        self._dividend = None if dividend is None else np.asarray(dividend, dtype=float)
        self.capital = strategy.sleeve if capital is None else capital
        self._prices = prices  # what res.costs() needs of the inputs (``kept_prices``): None for most strategies
        self._seed = seed  # the state a live warmup that continues another started from (``_Seed``)
        # the calls as before design 0020's phase 3 when nothing splits (tests patch `trades_from_bars`)
        if self._split is not None:
            self.trades, self.open_trade = trades_from_bars(bars, capacity=strategy.capacity is not None,
                                                            split=self._split)
        else:
            self.trades, self.open_trade = (trades_from_bars(bars, capacity=True) if strategy.capacity is not None
                                            else trades_from_bars(bars))
        if self._dividend is not None:
            add_dividends(self.trades, self.open_trade, dividends_paid(
                bars["position"].to_numpy(dtype=float), self._split, self._dividend, float(strategy.size_used.point_value)))

    @property
    def equity(self):
        return self.bars["equity"]

    @property
    def carried_in(self):
        """For a live ``warmup`` that continues an earlier one, the position it began with, which is in neither
        ``trades`` nor ``open_trade`` (``carried_table``): ``units`` (short below 0) and, once it ended, ``exit_bar``,
        ``exit_time``, ``exit_price`` and ``reason``. No rows when it began with none, as every backtest does."""
        if not hasattr(self, "_carried_in"):
            index = self.bars.index
            times = None if index is None or type(index).__name__ == "RangeIndex" else index
            end = self._carried_end()
            self._carried_in = carried_table([] if end is None else [(None, *end)], times, bars=True, named=False)
        return self._carried_in

    def _carried_end(self):
        """(The units held when a warmup began, how that position ended or None), or None without one."""
        units = 0.0 if self._seed is None else self._seed.held()
        if units == 0.0:
            return None
        end = carried_exit(lambda c: self.bars[c].to_numpy() if c in self.bars else None, units, self._split)
        if end is not None:
            end["exit_time"] = None if self.bars.index is None else self.bars.index[end["exit_bar"]]
        return units, end

    @property
    def capacity(self) -> dict | None:
        """Design 0021's summary for a strategy with ``capacity=``
        (``capacity_summary``), else None."""
        if self.strategy.capacity is None:
            return None
        if not hasattr(self, "_capacity"):
            self._capacity = capacity_summary([self.bars], self.trades, self.strategy)
        return self._capacity

    def costs(self, exact: bool = False):
        """What each trade paid in costs (design 0039, §4): a row per trade, the closed ones in exit order and
        then the one still open (``open``), with ``commission``, ``slippage``, ``spread``, ``impact`` (design
        0021), ``rounding`` (a tick grid's round-up of each fill's cost), on a futures strategy ``roll`` (what the
        trade paid to roll, both legs together), and their ``total``, in money.
        ``exact=True`` gives them as Fractions, which sum exactly (``cost_table``), and is slow on long runs (tens
        of seconds at a million bars, where floats take a fraction of a second). They come from the bars (and,
        for a capacity strategy without percent costs, the open and close the backtest kept). 0022's liquidation
        fee isn't among them: ``res.margin`` reports it."""
        times = self._times_us()
        return cost_table(self.bars, self.strategy, self._prices, exact, times[0] if times else None,
                          self._split, self._dividend)

    def trades_by_entry(self):
        """The trades of a strategy with ``pyramiding=``, ``part()`` or several target legs, split by entry: each
        exit's units are matched to the entries first in, first out, as TradingView lists trades. One row per piece:
        ``trade`` (its row in ``trades``), its entry and exit, its units and its ``pnl``. The money is the same as in
        ``trades``, where a trade is one position from flat to flat; only the split differs. Financing, futures
        rolls and cash dividends belong to no entry and are left out (design 0036, D13)."""
        if not self.strategy.ir.scaling:
            raise ValueError(f"`{self.strategy.name}` has one entry and one exit per trade: read `trades`")
        import pandas as pd
        b = self.bars
        at = None if b.index is None or isinstance(b.index, pd.RangeIndex) else b.index.__getitem__
        params = next(n for n in self.strategy.ir.nodes if n.op == "broker").params
        return scaling.by_entry(lambda c: b[c].to_numpy(), b, params, at, self._split)

    def excursions(self, data=None, **cols):
        """How far each closed trade went against the position and in its favour (LUC-118): a row per row of
        ``trades``, with the same index, giving the trade (``entry_bar``, ``exit_bar``, their times when the bars
        have them, ``side``, ``entry_price``, ``pnl``), then:

        - ``fill_price``: the entry's fill price before costs (the open, or the level a limit or stop filled at);
        - ``mae`` and ``mfe``: the worst and best prices the trade reached while it was open (prices before
          costs, as the bars traded them);
        - ``mae_pct`` and ``mfe_pct``: the moves from ``fill_price`` to them, as a percent of it, positive in the
          trade's favour, so ``mae_pct`` is at most 0;
        - ``stop_distance``: the trade's initial risk per unit, the distance from ``entry_price`` to the stop it
          had when it filled, priced from the fill (design 0036, D9's R): with ``frozen=True`` the level the broker
          froze, else the stop read at the last close before the fill; a stop that later trails or moves doesn't
          change it. NaN without a stop then; ``mae_r`` and ``mfe_r``: the moves from
          ``entry_price`` in multiples of it (``mae_r`` at most 0);
        - ``mae_bar`` and ``mfe_bar``: the bars each was first reached on.

        The prices are design 0036, §3.5's worst and best since the fill: on the fill bar, the extremes of the
        intrabar path (open, the extreme nearer the open, the other, close) from the fill on; on later bars, the
        high and low; on the exit bar, the path up to the exit (nothing after an exit at the open, the path up to
        the level for a stop, target or liquidation, the whole bar for a market-on-close; a liquidation on the fill
        bar that fired on an extreme from before the fill adds its level). A short's worst is its highest price.
        Across a split (design 0020) they are in the shares the trade was entered in, as ``entry_price`` is: a
        price after a split of ``q`` counts as ``q`` times itself. Across a futures roll (design 0038) they are in the
        contract the trade was entered in: a price of the next contract is divided by the roll's factor or, at a roll
        with none (no closes above 0 to compare), moved by the gap between the two contracts' opens; what closes the
        position at the roll's open does so at the old contract's. Give it ``res.futures.frame``, the rows it read.
        A trade with the reason ``unknown`` (``roll_fills``) has no ``mae`` or ``mfe``.
        ``data`` (and ``**cols``) is the data the backtest ran on, since a result keeps no highs or lows. Data that
        clearly doesn't match the result (its closes don't mark the positions at the result's equity, a bar it
        traded has no prices, or a fill falls outside its bar) is refused; other differences, such as a held bar
        made wider with the same close, can't be caught."""
        from . import excursions
        if self.strategy.futures is not None:
            from .futures import Chain, rows_layout
            if isinstance(data, Chain):
                raise TypeError(f"`{self.strategy.name}`: pass `res.futures.frame`, the rows the strategy traded, not "
                                "the chain: `res.excursions(res.futures.frame)`")
        if self.strategy.futures is not None and _has_column(data, "_roll_old_open"):
            layout = _quietly(rows_layout, self.strategy, self, data, cols)
        else:
            layout = _quietly(self.strategy._prepare_single, data, cols)
        inputs = _excursion_inputs(self.strategy, layout, self.bars, self._seed,
                                   lambda: _replay_feed(self.strategy, self._fed(layout), cols))
        b = {k: self.bars[k].to_numpy() for k in self.bars.columns}
        return excursions.table(b, inputs, self.strategy, self.trades, self._split, self._seed, self._dividend)

    def _fed(self, layout) -> list:
        """The columns of ``layout`` as this warmup fed them: with its own ``_split`` and ``_cash``, which may come from
        an action pushed before it, and the calendar's after the inputs."""
        inputs = self.strategy.inputs
        own = {SPLIT_INPUT: self._split, CASH_INPUT: self._dividend}
        return [a if own.get(n) is None else own[n]
                for (n, _), a in zip(inputs, layout.arrays)] + list(layout.arrays[len(inputs):])

    def excursion_summary(self, data=None, **cols):
        """The medians of ``excursions()`` for all trades, the winners and the losers (``weir.excursions.summary``):
        how far winners typically went against the trade, and losers in its favour."""
        from . import excursions
        return excursions.summary(self.excursions(data, **cols))

    @property
    def margin(self) -> dict | None:
        """Design 0022's counts and financing totals for a strategy with margin or financing
        (``margin_summary``), else None."""
        if self.strategy.margin is None and self.strategy._financing_params is None:
            return None
        if not hasattr(self, "_margin"):
            index = self.bars.index
            times = None if index is None or type(index).__name__ == "RangeIndex" else [index]
            self._margin = margin_summary([self.bars], times)
        return self._margin

    @property
    def evaluation(self):
        """Design 0037's report for a strategy with account rules (``weir.account_rules.EvaluationReport``): the
        verdict, its day, date, rule and bar, and ``days``, one row per trading day; None without account rules."""
        if self.strategy._account_params is None:
            return None
        if not hasattr(self, "_evaluation"):
            from .account_rules import EvaluationReport
            self._evaluation = EvaluationReport(self.bars, self.strategy, self.strategy._account_params)
        return self._evaluation

    def _times_us(self) -> list:
        import pandas as pd
        index = self.bars.index
        if isinstance(index, pd.DatetimeIndex):
            return [index.as_unit("us").asi8]
        return []

    def stats(self, periods=252, freq="B", benchmark=None, rf=0.0) -> dict:
        """Sharpe (with a 95% CI), return, max drawdown, trade count, win rate,
        profit factor, the Sharpe of each half, and ``ruined``: the first bar
        whose equity is zero or below (None if none), after which nothing
        counts (W0910); see ``weir.research.stats``. ``max_drawdown_pct`` counts
        from the opening equity, unlike there. With ``benchmark=`` (a
        value series, a result, or ``weir.Returns``), the same keys followed
        by beta, alpha, correlation (beta, alpha and correlation on returns
        in excess of ``rf=``), tracking error, the information ratio, capture
        and the benchmark's own numbers. ``rf=`` (an annual rate, or a
        series of them) moves alpha; a constant rate leaves beta and
        correlation as they are, and one that varies (a series, or merged
        periods) moves them slightly. Design 0025, ``weir.relative``."""
        base = stats(self.equity, self.trades["pnl"].to_numpy(), self.capital, periods=periods, freq=freq)
        base = from_opening(base, self.equity, self.capital if self._seed is None else self._seed.opening(), freq)
        return _point_in_time(self.strategy, extend(base, self.equity, benchmark, periods, freq, rf))

    @property
    def restated(self) -> bool:
        """True when the rules read a restated event table (``restated="allow"``, design 0023, D6): the results
        are not point in time."""
        return self.strategy.restated

    def __repr__(self) -> str:
        eq = self.equity.to_numpy()
        last = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
        note = " (restated: not point in time)" if self.restated else ""
        return f"<weir result {self.strategy.name}: {len(self.trades)} trades, final equity {last:,.2f}{note}>"


class PanelResult(Tables):
    """A backtest on many instruments (design 0004, D7): one broker and one
    sleeve (``capital / sleeves``) per instrument, the account summed.

    ``bars``: every broker column per (timestamp, instrument) row, in the
    input's row order, plus ``account_equity`` / ``account_cash``.
    ``equity`` / ``cash``: the account per timestamp: each sleeve's latest
    value (a sleeve no instrument has used yet counts as its cash), summed in
    lane order. ``instruments``: in lane order (first timestamp, then name).
    ``res[name]`` (or ``res.instrument(name)``): that instrument's ``Result``,
    its bars indexed by timestamp, with its sleeve as capital. ``trades``:
    every instrument's closed trades, with an ``instrument`` column; their
    ``entry_bar`` / ``exit_bar`` count that instrument's own bars.
    ``open_trades``: the trades still open at the end, by instrument.
    ``carried_in``: the positions a live warmup began with, in neither."""

    def __init__(self, bars, strategy: Strategy, long, g, prices=None, split=None, seed=None, dividend=None):
        import pandas as pd

        self.strategy = strategy
        self._split = None if split is None else np.asarray(split, dtype=float)  # per long row (design 0020)
        self._dividend = None if dividend is None else np.asarray(dividend, dtype=float)  # and the dividends
        self._prices = prices  # ``kept_prices`` over the long rows, for res.costs()
        self._seed = seed  # the state a live warmup that continues another started from (``_Seed``)
        self.capital = strategy.capital
        self.sleeve = strategy.sleeve
        self.instruments = list(g.lanes)
        self.bars = bars
        r = g.first_rows  # the long row of each grid row's lowest present lane (every row has one)
        # a pandas Index is kept as one: np.asarray of a tz-aware DatetimeIndex builds a Timestamp per row
        level0 = long.level0 if isinstance(long.level0, pd.Index) else np.asarray(long.level0)
        times = pd.Index(level0[r], name=getattr(long.index, "names", [None])[0])
        self.equity = pd.Series(bars["account_equity"].to_numpy()[r], index=times, name="equity")
        self.cash = pd.Series(bars["account_cash"].to_numpy()[r], index=times, name="cash")
        self._rows = {name: g.lane_rows(j) for j, name in enumerate(g.lanes)}  # each one's long rows, in time order
        self._times = level0
        self._cache: dict = {}
        frames, empty, self.open_trades = [], None, {}
        # each instrument's trades straight from the columns: res[name] (a copy of its bars) is built on demand
        capacity = strategy.capacity is not None
        columns = [bars[c].to_numpy() for c in _TRADE_COLUMNS + (_EXIT_QTY_COLUMNS if capacity else ())]
        table = _capacity_trade_table if capacity else _trade_table
        scaled = scaling.is_scaled(bars)
        if scaled:  # design 0036, phase 5
            names = [c for c in SCALED_FILL_COLUMNS if c in bars]
            columns = [bars[c].to_numpy() for c in names]

            def table(*cols, at, split):
                return scaling.trade_table(dict(zip(names, cols)).__getitem__, names, at, split)
        for name in self.instruments:
            rows = self._rows[name]
            trades, open_trade = table(*(c[rows] for c in columns),
                                       at=lambda p, rows=rows: pd.Index(level0[rows[p]], name=times.name),
                                       split=None if self._split is None else self._split[rows])
            if self._dividend is not None:
                add_dividends(trades, open_trade, dividends_paid(
                    bars["position"].to_numpy(dtype=float)[rows], None if self._split is None else self._split[rows],
                    self._dividend[rows], float(strategy.size_used.point_value)))
            if len(trades):
                frames.append(panel.with_instrument(trades, name))
            elif empty is None:
                empty = panel.with_instrument(trades, name)
                # an empty column doesn't show the names' type; one row does
                one = panel.with_instrument(pd.DataFrame(index=[0]), name)["instrument"]
                empty["instrument"] = empty["instrument"].astype(one.dtype)
            if open_trade is not None:
                self.open_trades[name] = open_trade
        cols = ["instrument", "entry_bar", "entry_time", "exit_bar", "exit_time", "side", "qty", "entry_price",
                "exit_price", "reason", "pnl"] + (["entries", "exit_fills"] if scaled else
                                                    ["exit_fills"] if capacity else []) + (
                    ["split_ratio"] if self._split is not None else []) + (
                    ["dividends"] if self._dividend is not None else [])
        if frames:
            trades = pd.concat(frames, ignore_index=True)
            lane = {n: j for j, n in enumerate(self.instruments)}
            trades["_lane"] = trades["instrument"].map(lane)
            trades = trades.sort_values(["entry_time", "_lane", "entry_bar"], kind="stable").drop(columns="_lane")
            self.trades = trades[[c for c in cols if c in trades.columns]].reset_index(drop=True)
        elif empty is not None:  # no trades: an instrument's empty table, which has the types of a full one
            self.trades = empty[[c for c in cols if c in empty.columns]].reset_index(drop=True)
        else:
            self.trades = pd.DataFrame({c: pd.Series(dtype=object if c in ("instrument", "reason") else
                                                     np.int64 if c in ("entries", "exit_fills") else float) for c in cols})

    @property
    def carried_in(self):
        """``Result.carried_in`` for every instrument, with an ``instrument`` column: the positions a live ``warmup``
        that continues an earlier one began with, in lane order, those without a row in it included. They are in
        neither ``trades`` nor ``open_trades``."""
        if not hasattr(self, "_carried_in"):
            rows = []
            for name in self._seed.lanes if self._seed is not None else ():
                if name in self._rows:
                    end = self.instrument(name)._carried_end()
                else:
                    units = self._seed.lane(name).held()
                    end = (units, None) if units != 0.0 else None
                if end is not None:
                    rows.append((name, *end))
            self._carried_in = carried_table(rows, self.equity.index, bars=True)
        return self._carried_in

    def instrument(self, name) -> Result:
        """One instrument's sleeve: its bars (indexed by timestamp) and trades."""
        if name not in self._cache:
            if name not in self._rows:
                raise KeyError(f"no instrument {name!r}; the panel has {self.instruments}")
            import pandas as pd
            rows = self._rows[name]
            bars = self.bars.iloc[rows].drop(columns=list(ACCOUNT_OUTPUTS))
            bars.index = pd.Index(self._times[rows], name=self.equity.index.name)
            prices = None if self._prices is None else self._prices.take(rows, name)
            split, paid = (None if x is None else x[rows] for x in (self._split, self._dividend))
            self._cache[name] = Result(bars, self.strategy, capital=self.sleeve, prices=prices, split=split,
                                       seed=None if self._seed is None else self._seed.lane(name), dividend=paid)
        return self._cache[name]

    def __getitem__(self, name) -> Result:
        return self.instrument(name)

    def costs(self, exact: bool = False):
        """``Result.costs()`` for every instrument, with an ``instrument`` column, in lane order."""
        import pandas as pd

        frames = [panel.with_instrument(self.instrument(n).costs(exact), n) for n in self.instruments]
        out = pd.concat(frames, ignore_index=True)
        return out[["instrument"] + [c for c in out.columns if c != "instrument"]]

    def trades_by_entry(self):
        """``Result.trades_by_entry()`` for every instrument, with an ``instrument`` column; ``trade`` is the row in that
        instrument's own ``trades``."""
        import pandas as pd
        parts = [self.instrument(name).trades_by_entry() for name in self.instruments]
        for name, part in zip(self.instruments, parts):
            part.insert(0, "instrument", pd.Series([name] * len(part), dtype=object))
        kept = [p for p in parts if len(p)] or parts[:1]
        return pd.concat(kept, ignore_index=True)

    def excursions(self, data=None, **cols):
        """``Result.excursions()`` for every instrument's closed trades, a row per row of ``trades`` (with its
        ``instrument``), from the panel the backtest ran on (``data``)."""
        import pandas as pd
        from . import excursions
        s = self.strategy
        kind = panel.kind(data, s._bar_cols(cols))
        if kind is None:
            raise TypeError(f"`{s.name}`: a panel result's excursions need the panel the backtest ran on")
        layout = _quietly(s._prepare_panel, kind, data, cols)
        inputs = _excursion_inputs(s, layout, self.bars, self._seed, lambda: self._feed_again(layout, data, cols))
        names = self.trades["instrument"].to_numpy()
        frames = []
        for name in self.instruments:
            rows = self._rows[name]
            b = {k: self.bars[k].to_numpy()[rows] for k in self.bars.columns if k not in ACCOUNT_OUTPUTS}
            lane = {k: None if v is None else (tuple(x[rows] for x in v) if k == "margin" else v[..., rows])
                    for k, v in inputs.items()}
            split, paid = (None if x is None else x[rows] for x in (self._split, self._dividend))
            frames.append(excursions.table(b, lane, s, self.trades[panel.named(names, name)], split,
                                           None if self._seed is None else self._seed.lane(name), paid))
        return pd.concat(frames).sort_index()  # every instrument's rows, back in the trade table's order

    def _feed_again(self, layout, data, cols):
        """What feeds this warmup's rows to a live panel again (``live._replay_feed``), from the data given to
        ``excursions``: its inputs in long form, with the warmup's own ``_split`` and delisting flags."""
        import pandas as pd

        from .live import _replay_feed as again
        s = self.strategy
        src = {n: layout.long.src[n] for n, _ in s.inputs if n in layout.long.src}
        if self._split is not None:
            src[SPLIT_INPUT] = self._split
        if self._dividend is not None:
            src[CASH_INPUT] = self._dividend
        if not (_has_column(data, Strategy.DELIST_INPUT) or Strategy.DELIST_INPUT in cols):
            src[Strategy.DELIST_INPUT] = np.zeros(len(layout.long.index))  # what a row without the flag is fed
        names = {n for n, _ in s.inputs}
        frame = pd.DataFrame({n: np.asarray(v) for n, v in src.items()}, index=layout.long.index)
        return again(s, frame, {k: v for k, v in cols.items() if k not in names})

    def excursion_summary(self, data=None, **cols):
        """``Result.excursion_summary()`` over every instrument's trades."""
        from . import excursions
        return excursions.summary(self.excursions(data, **cols))

    @property
    def capacity(self) -> dict | None:
        """Design 0021's summary over every instrument, else None (see ``Result.capacity``)."""
        if self.strategy.capacity is None:
            return None
        if not hasattr(self, "_capacity"):
            cols = {c: self.bars[c].to_numpy() for c in self.bars.columns if c not in ACCOUNT_OUTPUTS}
            per = [{c: v[self._rows[n]] for c, v in cols.items()} for n in self.instruments]
            self._capacity = capacity_summary(per, self.trades, self.strategy)
        return self._capacity

    @property
    def margin(self) -> dict | None:
        """Design 0022's counts and financing totals over every instrument (``margin_summary``; first bars are
        timestamps), else None."""
        if self.strategy.margin is None and self.strategy._financing_params is None:
            return None
        if not hasattr(self, "_margin"):
            cols = {c: self.bars[c].to_numpy() for c in self.bars.columns if c not in ACCOUNT_OUTPUTS}
            per = [{c: v[self._rows[n]] for c, v in cols.items()} for n in self.instruments]
            self._margin = margin_summary(per, [self._times[self._rows[n]] for n in self.instruments])
        return self._margin

    def _times_us(self) -> list:
        from .clock import times_us
        return [times_us(self._times[rows], "the index") for rows in (self._rows[n] for n in self.instruments)
                if len(rows)]

    def stats(self, periods=252, freq="B", benchmark=None, rf=0.0) -> dict:
        """``Result.stats`` for the whole account: the account's equity, every
        instrument's closed trades, and ``capital``. ``ruined`` is the account's;
        a sleeve's own is in ``res[name].stats()``. ``max_drawdown_pct`` counts
        from the opening equity. ``benchmark=`` and ``rf=``
        compare the account with a benchmark, as in ``Result.stats``."""
        base = stats(self.equity, self.trades["pnl"].to_numpy(dtype=float), self.capital, periods=periods, freq=freq)
        base = from_opening(base, self.equity, self.capital if self._seed is None else self._seed.opening(), freq)
        return _point_in_time(self.strategy, extend(base, self.equity, benchmark, periods, freq, rf))

    @property
    def restated(self) -> bool:
        """See ``Result.restated``."""
        return self.strategy.restated

    def __repr__(self) -> str:
        eq = self.equity.to_numpy()
        last = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
        return (f"<weir panel result {self.strategy.name}: {len(self.instruments)} instruments, {len(self.trades)} "
                f"trades, final equity {last:,.2f}>")


@dataclass
class Step:
    """One live bar: the broker's columns, the orders to send now (for the next
    bar), the fills the backtest makes on this bar, and the market-on-close
    order this bar's close needed (``exit_on_close`` is decided from the clock
    and earlier bars only, so a live trader can compute it before the close).
    With ``capacity=`` (design 0021, D12), ``unfilled`` lists the orders the
    model cut on this bar, with the part cut; else it is empty. The rest of an
    exit cut here may have been liquidated on the same bar: ``position`` in
    ``values`` says what is still held. With ``margin=`` (design 0022, §6), ``margin`` is ``{equity, maintenance,
    level, ratio}``: the equity and the requirement at this close, the
    liquidation level for the next bar, and ``equity / maintenance`` (the
    "margin ratio" a venue shows; NaN when flat); else None. A liquidation
    is an expected fill of kind ``"liquidation"``. With ``account_rules=``
    (design 0037, D12), ``evaluation`` is ``{state, day, day_pnl,
    daily_floor, dd_threshold, level, entries, flat_at, trades_left}`` at
    this close (the state's name, the day number, the day's P&L, the two
    thresholds in force, the account level for the next bar, whether an
    entry can fill on the next bar, today's flat-by instant as a UTC
    timestamp, and today's entries left; None for a rule not set); else
    None. ``entries`` is decided at this close for a next bar that starts
    when this one ends: while it is False the intents list no entry. On a
    later next bar in the same day, an entry fills only if that bar ends by
    ``flat_at``. An account rule's flatten is an expected fill of kind
    ``"account"``, the flat-by flatten of kind ``"flat_time"``, and a breach
    at the close an intent to flatten at the next open with reason
    ``"account"``.

    When the bars' time is known (a live panel's always; a single
    instrument's when the strategy has a ``Time`` input), every intent,
    expected fill and market-on-close has an ``id``, the client order id to
    send the order under (design 0031, D3): the same in
    ``backtest(live.log)``, and what ``weir.reconcile`` matches fills by. It
    is None for an order that was already working when ``load_state``
    restored the strategy: a snapshot doesn't hold the time it was decided.
    A single instrument's have its name with ``live(instrument=...)``, else
    the strategy's."""
    values: dict
    intents: list
    expected_fills: list
    on_close: list
    unfilled: list = field(default_factory=list)
    margin: dict | None = None
    evaluation: dict | None = None
    _waiting = ()  # not a field: the entry that waits for a newer cost, which a paper run's record still lists

    def __getitem__(self, k):
        return self.values[k]


@dataclass
class FuturesStep(Step):
    """A futures strategy's live bar (design 0038, phase 2): a ``Step`` whose intents and fills each name their
    ``contract``, with ``roll`` (None, or the roll decided or waiting, with its legs) and ``contract``, the one held
    on this bar.

    ``intents`` are good whichever contract opens. While a roll waits, the orders good in one case only are in
    ``roll["orders"]``, a list for each case:

    - ``"both_open"``: only if both contracts open on the next bar (the roll's legs, and an entry in the new contract);
    - ``"only_old_open"``: only if the old contract opens and the new one doesn't (the same entry in the old contract,
      and on the old contract's last bar a market close with reason ``"expiry"``);
    - ``"after_roll"``: the stop, target and account level in the new contract, once the legs have filled. The same three
      in the old contract are intents, with ``valid: "until_roll"``: cancel them then. Of several targets (design 0036,
      phase 5), one that filled in the old contract, at the open, is done: leave its order in the new one out.

    Compare your own position and contract with ``values["position"]`` and ``contract`` on every step, and stop if they
    differ: a program that doesn't send ``roll["orders"]`` stays in the old contract. The account level after the roll has ``estimate: True``, and a
    ``price`` of None after a roll with no factor: the old level + the new open - the old open. ``margin["level"]`` is
    the held contract's until the roll has filled."""
    roll: dict | None = None
    contract: str | None = None


def intents(v: dict, cap=None, pyramiding=1) -> list:
    """Orders to have working at the broker from the next bar, from one bar's columns.

    With ``capacity=`` (``cap``: the max participation, design 0021, D12), an
    order filling at the next open carries ``max_qty``, the model's budget
    there (``cap`` times the open reference read at this close; 0 when it is
    NaN, zero or negative): send ``min(qty, max_qty)``, the rest is cancelled
    (an entry) or carried (an exit). An exit at the open also carries ``qty``,
    the position. Brackets and limits, which fill inside the bar against its
    own volume, carry ``participation=cap``.

    A resting entry (design 0036) is ``"limit"`` (``price``), ``"stop"``
    (``price``: the stop level) or ``"stop_limit"`` (``price``: the stop,
    ``limit``: the limit); with ``expire=`` it carries ``expires_after``, the
    bars it may still fill on. An entry the model cancels or lets expire is
    simply no longer listed: the runner cancels what the model no longer
    wants. With ``size_at="decision"`` (design 0036, D5) an entry carries
    ``qty``, the quantity decided for it (``entry_size``), the one to send.
    With ``lot=`` and ``capacity=``, ``Step.intents`` has a market entry's
    ``qty`` and ``max_qty`` after the cap, in whole lots (``whole_lots``).
    ``Step.intents`` also leaves out one that waits for a newer cost
    (``too_old``). With account rules (design 0037), no entry is listed while the rules block
    entries on the next bar (``entry_blocked``): a resting entry stays in the
    model and is listed again once entries are allowed.

    With ``pyramiding=``, ``part()`` or several target legs (design 0036,
    phase 5), the levels of a position held stay listed beside an add, whose
    reason is ``"add"``. A part carries ``qty``, and the targets beside it are
    for what it leaves; the stop and the account level stay for the whole
    position, so that no unit is without one if the part fills late, or not
    at all. Each leg is a target
    with its number, ``leg``, and the ``qty`` it sells when the price gets
    there, the nearer legs first; one with nothing left to sell isn't listed.
    When an add fills, the model's stop and legs cover the larger position
    from that fill on: raise their quantities as soon as it fills, not at the
    bar's close.

    Send every exit as reduce-only (it can close the position, never open
    another), on a venue that trims an order larger than the position instead
    of refusing it: the exits are for the same units, so whichever fills
    leaves the others with more than is held. Without reduce-only, keep the
    old stop until a part's sale is confirmed, then cut it to what is held.
    After every fill, resize the exits to the real position; when flat, cancel
    them all.
    ``pyramiding`` is the strategy's: a resting entry on a full position's
    side waits until flat, as any entry."""
    side = int(v["next_entry"])
    extra = {}
    if cap is not None:
        w = v["open_volume"]
        extra = {"max_qty": (math.inf if w == math.inf else cap * w) if w > 0.0 else 0.0}
    level = {} if cap is None else {"participation": cap}
    lim, trig = v["entry_limit"], v["entry_stop"]
    if v.get("entry_blocked", 0.0) != 0.0:
        side = 0  # design 0037: no entry can fill on the next bar (a resting one stays in the model, unlisted)
    decided = v.get("entry_size", math.nan)
    sized = {} if math.isnan(decided) else {"qty": abs(decided)}  # design 0036, D5
    scaled = scaling.is_scaled(v)
    adding = scaled and side * v["position"] > 0.0 and v["entries"] < pyramiding
    if side and math.isnan(lim) and math.isnan(trig) and not adding:
        return [{"type": "market", "side": side, "reason": "entry", **sized, **extra}]
    out = []
    if adding and math.isnan(lim) and math.isnan(trig):
        out, side = [{"type": "market", "side": side, "reason": "add", **sized}], 0
    if side:  # a resting entry: it can fill only while flat
        if math.isnan(trig):
            order = {"type": "limit", "side": side, "price": lim}
        elif math.isnan(lim):
            order = {"type": "stop", "side": side, "price": trig}
        else:
            order = {"type": "stop_limit", "side": side, "price": trig, "limit": lim}
        if not math.isnan(v["entry_bars_left"]):
            order["expires_after"] = int(v["entry_bars_left"])
        out.append({**order, "reason": "add" if adding else "entry", **sized, **level})
    flatten = account_close(v)
    if flatten:  # design 0037: a breach at a close (financing) flattens at the next open, before anything else
        out.append({"type": "market", "side": -1 if v["position"] > 0 else 1, "qty": abs(v["position"]),
                    "reason": "account"})
    elif v["next_exit"] == 1.0:
        more = {} if cap is None else {"qty": abs(v["position"]), **extra}
        if scaled and not math.isnan(v["exit_size"]):
            more = {"qty": v["exit_size"]}
        out.append({"type": "market", "side": -1 if v["position"] > 0 else 1, "reason": "exit", **more})
    if v["position"] != 0.0 and not flatten and (v["next_exit"] != 1.0 or (scaled and not math.isnan(v["exit_size"]))):
        close_side = -1 if v["position"] > 0 else 1
        held = abs(v["position"])
        if scaled and not math.isnan(v["exit_size"]):
            held -= v["exit_size"]  # the targets are for what the part leaves; a stop, for all until that is sold
        legs = scaling.legs(v, held) if scaled else []
        whole = abs(v["position"])
        for kind in ("stop", "target"):
            if kind == "target" and legs:
                out += [{"type": "limit", "side": close_side, "price": px, "qty": q, "reason": "target", "leg": i}
                        for i, px, q in legs]
            elif not math.isnan(v[kind]):
                out.append({"type": "stop" if kind == "stop" else "limit", "side": close_side, "price": v[kind],
                            "qty": whole if kind == "stop" else held, "reason": kind, **level})
        if not math.isnan(v.get("rule_level", math.nan)):  # design 0037: the account level, an always-active stop
            out.append({"type": "stop", "side": close_side, "price": v["rule_level"], "qty": whole,
                        "reason": "account"})
    return out


def too_old(out, v: dict, old) -> list:
    """The resting entry (or add: design 0036, phase 5) among the orders ``out`` (``intents``) of a strategy with ``Costs(max_age=n)``, if a cost is
    too old for it (design 0039, D4), as a list. The broker looks at the age of the last close with prices, before it
    reads the next bar's own cost, so the entry can't fill on the next bar whatever comes. It stays in the model, and is
    listed again at the close that has a valid cost. ``old()``: whether a cost is too old after this bar, asked only
    when needed: no output has the age. A market entry isn't placed at such a close, and one placed before fills at the
    next open."""
    entry = [it for it in out if it["reason"] in ("entry", "add") and it["type"] != "market"]
    if not entry or (v["cost_held"] == 0.0 and not math.isnan(v["equity"])):
        return []  # nothing rests, or a close with prices where every cost was valid: none has an age
    return entry if old() else []


def whole_lots(out, v: dict, lot) -> list:
    """The orders ``out`` (``intents``) of a strategy with ``capacity=`` and ``lot=``, a market entry's quantities in
    whole lots, as the model fills them at the next open (design 0036, §18). The budget there, less what a reversal
    sells first to close, goes down to whole lots: ``max_qty`` is that and the units to close, and ``qty`` (with
    ``size_at="decision"``) the new position's units, at most that. An entry with no lot left isn't listed, but for a
    reversal, which still closes. An order that fills inside the bar is cut by a volume nobody knows yet."""
    entry = next((it for it in out if it["type"] == "market" and it["reason"] == "entry"), None)
    if entry is None:
        return out
    budget = entry["max_qty"]
    close = abs(v["position"]) if v["position"] * entry["side"] < 0.0 else 0.0
    room = budget - close
    if not room > close * engine_py.LEVEL_SNAP:  # as the broker's own cap reads what is left (``Broker._capped``)
        room = 0.0
    if room < math.inf:
        room = engine_py.lot_units(room, lot)
    cut = {**entry, "max_qty": min(budget, close + room)}
    if "qty" in entry:
        cut["qty"] = min(entry["qty"], room)
    return [cut if it is entry else it for it in out if it is not entry or close > 0.0 or room > 0.0]


def account_close(v: dict) -> bool:
    """Whether an account rule's close waits for the next open (design 0037, D5): a rule was broken and a position is
    still held. It waits over rows without prices, and over an open where its price overflowed the tick grid."""
    return v["position"] != 0.0 and v.get("eval_state") in (engine_py.S_PAUSED, engine_py.S_FAILED)


def flat_intents(out, v: dict, bar, t) -> list:
    """The orders ``out`` (``intents``) after a bar, for a strategy with account rules (design 0037, D6). After a row
    without prices (at ``t``, µs) so late that the next bar ends past the flat-by time, or starts another day, the
    flat-by rule closes a position held at the next open whatever comes: one market order, reason ``"flat_time"``,
    in place of the others. A reversal the rules allow stays: it closes the position itself."""
    if not math.isnan(v["equity"]) or v["position"] == 0.0 or t is None or math.isnan(v["flat_at"]) \
            or not t + 2.0 * bar > v["flat_at"]:
        return out
    if any(it["type"] == "market" and it["reason"] in ("entry", "account") for it in out):
        return [it for it in out if it["type"] == "market"]
    return [{"type": "market", "side": -1 if v["position"] > 0 else 1, "qty": abs(v["position"]),
             "reason": "flat_time"}]


def hidden_flat(v: dict, close, t, bar) -> bool:
    """Whether the flat-by rule closed a position at this bar's close in an exit that no column shows: at a futures
    roll's open the old position's exit took the only slot, and an entry then filled. ``rule_fill`` then holds the
    bar's ``close``, which the rule filled at. A stop or an account rule's level inside the bar leaves another price
    there, or none, and the clock (the bar's time ``t`` and length ``bar``, µs) says whether the rule was due.
    An account limit can close a position at that same price. Then the limit is broken, so this says no: a flat-by
    close that breaks one itself looks the same, and an order too many is worse than one too few."""
    if close is None or t is None or math.isnan(v["entry_price"]) or v["position"] != 0.0:
        return False
    if not t + 2.0 * bar > v["flat_at"]:  # NaN: no `flat_by`
        return False
    at = v.get("rule_fill", math.nan)
    shown = (v["exit_reason"], v.get("exit2_reason"))
    if math.isnan(at) or engine_py.FLAT_TIME in shown or engine_py.ACCOUNT_EXIT in shown \
            or v["eval_state"] in (engine_py.S_PAUSED, engine_py.S_FAILED):
        return False
    return math.isclose(at, close, rel_tol=1e-12)


def on_close(v: dict, close=None, t=None, bar=None) -> list:
    """The market-on-close order for this bar's close: flatten any position. With account rules (design 0037,
    D6), the flat-by flatten at this close (decided from the clock: the next bar would end after the flat-by
    time) is one too, with reason ``"flat_time"``. ``close``, ``t`` and ``bar``:
    ``hidden_flat``'s."""
    out = [{"type": "market_on_close", "reason": "close"}] if v["on_close"] == 1.0 else []
    scaled = scaling.is_scaled(v)  # which has a column set for every exit: none is hidden
    flat = scaling.flat_time(v) if scaled else (
        v.get("exit_reason") == engine_py.FLAT_TIME or v.get("exit2_reason") == engine_py.FLAT_TIME)
    # not the flatten at the open after a gap (W0962): no entry fills on that one's bar, but a late reversal's does
    if flat and (v.get("flat_gap") == 0.0 or not math.isnan(v["entry_price"])) \
            or not scaled and hidden_flat(v, close, t, bar):
        out.append({"type": "market_on_close", "reason": "flat_time"})
    return out


def fills(v: dict, capacity=False, adverse=False) -> list:
    """The fills on this bar, as the backtest makes them, in time order (design
    0016, §3.3): up to three, a reversal, the entry and a market-on-close.

    With ``capacity`` (design 0021, D12) each fill has ``qty`` (signed) and
    ``requested`` (an entry's requested size; an exit's, the position it
    was to close). The bar's impact, in money, is ``values["impact"]``; each
    fill's is in its price. With ``adverse`` (a broker with percent costs,
    design 0039, D13) each fill has ``adverse``, its adverse move per unit as
    charged (impact included), in price units. A strategy that adds or
    closes in parts (design 0036, phase 5) can have more, each with ``qty``;
    an entry that adds to a position has the kind ``"add"``, and a target the
    number of its ``leg`` when there are several."""
    if scaling.is_scaled(v):
        return scaling.step_fills(v, adverse)
    exit_ = []
    if not math.isnan(v["exit_price"]):
        exit_ = [{"kind": EXIT_REASONS.get(v["exit_reason"], "?"), "price": v["exit_price"], "pnl": v["trade_pnl"]}]
    entry = []
    if not math.isnan(v["entry_price"]):
        entry = [{"kind": "entry", "price": v["entry_price"], "qty": v["entry_qty"]}]
    exit2 = []
    if not math.isnan(v.get("exit2_price", math.nan)):
        exit2 = [{"kind": EXIT_REASONS.get(v["exit2_reason"], "?"), "price": v["exit2_price"], "pnl": v["exit2_pnl"]}]
    if adverse:
        for f, col in ((exit_, "exit_adverse"), (entry, "entry_adverse"), (exit2, "exit2_adverse")):
            if f:
                f[0]["adverse"] = v[col]
    if capacity:
        if exit_:
            exit_[0]["qty"] = v["exit_qty"]
        if entry:
            entry[0]["requested"] = v["entry_req"]
        if exit2:
            exit2[0]["qty"] = v["exit2_qty"]
    out = (entry + exit_ if engine_py.after_entry(v["exit_reason"]) else exit_ + entry) + exit2
    if capacity:
        for f, left in zip(out, _left(out, v["position"])):
            if f["kind"] != "entry":
                f["requested"] = f["qty"] - left
    return out


def account_fills(fs, v: dict, held=math.nan) -> list:
    """The fills ``fs`` (``fills``) of a strategy with account rules, in time order: an account rule can close a
    position at the open and an entry fill after it (``roll_fills``). ``held``: the position before the bar (NaN: not
    known; one after it, or a second exit, tells too)."""
    if len(fs) < 2 or fs[0]["kind"] != "entry":
        return fs
    if len(fs) == 2 and v["position"] == 0.0 and (math.isnan(held) or held == 0.0):
        return fs  # flat before: the exit is the new position's
    out = [fs[1], fs[0], *fs[2:]]
    if len(fs) == 2 and v["position"] == 0.0:  # the new position closed too, in an exit that no output shows
        out.append({"kind": "unknown", "price": math.nan, "pnl": math.nan})
    return out


def _left(fs, position) -> list:
    """The position after each of a bar's fills ``fs`` (with ``qty``), from the position after the bar. An entry fills
    only when flat, so it is exactly 0 before one: rounding never leaves a crumb of an exit that filled whole."""
    out, pos = [], position
    for f in reversed(fs):
        out.append(pos)
        pos = 0.0 if f["kind"] == "entry" else pos - f["qty"]
    return out[::-1]


def unfilled(v: dict) -> list:
    """The orders the capacity model cut on this bar (design 0021, D12): an
    entry's cancelled part, and an exit's part carried to the next open (all
    of it for a due exit that filled nothing), or liquidated later on this bar
    (with ``margin=``: then a ``"liquidation"`` is among its fills). ``requested`` and ``filled``
    are signed; ``cut`` is what the model did not fill."""
    out = []
    req, got = v["entry_req"], v["entry_qty"]
    got = 0.0 if math.isnan(got) else got
    if not math.isnan(req) and req != 0.0 and abs(got) < abs(req):
        out.append({"kind": "entry", "requested": req, "filled": got, "cut": req - got})
    fs = fills(v, capacity=True)
    after = _left(fs, v["position"])
    # the position at the start of the bar
    pos0 = v["position"] if not fs else 0.0 if fs[0]["kind"] == "entry" else after[0] - fs[0]["qty"]
    for f, left in zip(fs, after):
        if f["kind"] != "entry" and left != 0.0:  # what the broker still holds after it, which it carries
            out.append({"kind": f["kind"], "requested": f["requested"], "filled": f["qty"], "cut": -left})
    for px, why, q in ((v["exit_price"], v["exit_reason"], v["exit_qty"]),
                       (v["exit2_price"], v["exit2_reason"], v["exit2_qty"])):
        if q == 0.0 and math.isnan(px):  # due, but nothing filled
            # a market-on-close is the bar's last fill (in slot 1 too, after an entry): the position after the bar;
            # a fill-bar stop or target (design 0036, D6) comes right after the entry
            if why == engine_py.CLOSE:
                held = v["position"]
            elif why in (engine_py.STOP, engine_py.TARGET) and got != 0.0:
                held = pos0 + got
            else:
                held = pos0
            out.append({"kind": EXIT_REASONS.get(why, "?"), "requested": -held, "filled": 0.0, "cut": -held})
    return out


def margin_view(v: dict) -> dict:
    """``Step.margin`` (design 0022, §6) from one bar's columns."""
    req = v["maintenance"]
    ratio = v["equity"] / req if req > 0.0 else math.nan
    return {"equity": v["equity"], "maintenance": req, "level": v["liq_price"], "ratio": ratio}


def evaluation_view(v: dict) -> dict:
    """``Step.evaluation`` (design 0037, D12) from one bar's columns."""
    import pandas as pd
    flat_at = None if math.isnan(v["flat_at"]) else pd.Timestamp(int(v["flat_at"]), unit="us", tz="UTC")
    left = None if math.isnan(v["trades_left"]) else int(v["trades_left"])
    return {"state": engine_py.ACCOUNT_STATES.get(v["eval_state"], "?"), "day": int(v["eval_day"]),
            "day_pnl": v["day_pnl"], "daily_floor": v["daily_floor"], "dd_threshold": v["dd_threshold"],
            "level": v["rule_level"], "entries": v["entry_blocked"] == 0.0, "flat_at": flat_at, "trades_left": left}


def _step(strategy, v: dict, held=math.nan, t=None, old=None, close=None) -> "Step":
    """A ``Step`` from one bar's padded columns. ``held``: ``account_fills``'; ``t``: the bar's time in µs; ``old``:
    ``too_old``'s (None: a step rebuilt from columns, which lists the entry); ``close``: the bar's close, for a futures
    strategy with account rules."""
    m = margin_view(v) if strategy.margin is not None else None
    adverse = strategy.ir.percent_costs or strategy.ir.cost_series
    cap = None if strategy.capacity is None or strategy._account_params is not None else strategy._capacity_params[0]
    orders = intents(v, cap, scaling.max_entries(strategy.ir) if strategy.ir.scaling else 1)
    if strategy._account_params is not None and strategy.futures is None:
        # a futures position can still roll at an open without its other prices
        orders = flat_intents(orders, v, strategy._account_params[-1], t)
    if cap is not None and strategy.lot is not None:
        orders = whole_lots(orders, v, v["lot"] if isinstance(strategy.lot, str) else float(strategy.lot))
    waiting = [] if old is None or strategy.costs_used.max_age is None else too_old(orders, v, old)
    if waiting:
        orders = [it for it in orders if it not in waiting]
    if strategy._account_params is not None:
        done = fills(v, adverse=adverse)  # a scaling broker's say their order (``entry_after``)
        out = Step(v, orders, done if strategy.ir.scaling else account_fills(done, v, held),
                   on_close(v, close, t, strategy._account_params[-1]), margin=m, evaluation=evaluation_view(v))
    elif cap is None:
        out = Step(v, orders, fills(v, adverse=adverse), on_close(v), margin=m)
    else:
        out = Step(v, orders, fills(v, capacity=True, adverse=adverse), on_close(v), unfilled(v), margin=m)
    out._waiting = waiting
    return out


class LiveStrategy(LiveSignal):
    """A strategy running live. ``capped``, ``clamped`` and ``liquidations`` are private."""
    _instrument = None  # the market it trades, in its orders' ids
    _ids = None    # design 0031, D3: an `order_ids.StrategyIds`, made on first use
    capped = 0     # design 0022: entries cut by initial margin on the bars fed so far (W0914)
    clamped = 0    # bars with a margin series value out of range (W0916)
    liquidations = 0
    _equity = math.nan  # the last bar's equity: a warmup's opening one
    _held = None  # with account rules, the position after the last bar (None: ask the stream)

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self._log_t: list = []   # a strategy whose broker splits: each logged row's time (NaN: not given)
        self._log_when: list = []  # that time as it was given
        self._log_of: list = []  # and its `_split_of`
        self._log_cash_of: list = []  # and with dividends its `_cash_of`

    def update(self, *values, **named) -> Step:
        """Feed one finished bar; returns a ``Step``. A strategy with sleeves
        takes ``_delist=True`` on the instrument's last bar (default False). A
        strategy with financing and no ``Time`` input of its own takes the
        bar's time as ``t=`` (its hidden ``_t``)."""
        when = named.get("t", named.get(Strategy.TIME_INPUT))
        if named and self.signal.sleeves and Strategy.DELIST_INPUT not in named:
            named = {**named, Strategy.DELIST_INPUT: 0.0}
        if named and self.signal._time_name == Strategy.TIME_INPUT and Strategy.TIME_INPUT not in named \
                and "t" in named and "t" not in [n for n, _ in self.signal.inputs]:  # an input of its own wins
            named = {**named, Strategy.TIME_INPUT: named["t"]}
            named.pop("t")
        t_split = None
        missing = [n for n in action_inputs(self.signal) if n not in named] if named else ()
        if missing:  # design 0020: derived from pushed actions
            t_split = live_split_time(self.signal, named)
            named = {**named, **{n: live_splits(self).derive(n, None, t_split, self._row, self._row > 0)
                                 for n in missing}}
        time = self._ids_time
        if time is not None:  # its time, read once: the engine and the ids both use it
            at = self._names.index(time)
            if named:
                t_us = clock.scalar_us(named[time], time) if time in named else math.inf
            else:
                t_us = clock.scalar_us(values[at], time) if len(values) == len(self._names) else math.inf
            if abs(t_us) <= clock.MAX_US:  # a datetime past the year 2255 is taken only as a datetime
                if named:
                    named = {**named, time: t_us}
                else:
                    values = (*values[:at], t_us, *values[at + 1:])
        done = False
        held = self._position()
        row, splits, equity, self._equity = self._row, self._splits, self._equity, math.nan
        if self.signal.splits:
            live_splits(self)  # a restored memo is read before the row counts: afterwards it would look behind
        try:
            out = super().update(*values, **named)
            done = True
        finally:  # the row was taken: also when a warning made an error is raised after it
            if self._row == row:
                self._equity = equity
            if self.signal.splits and self._row != row:
                if t_split is None:  # positional values too: a `Time` input is among them
                    t_split = live_split_time(self.signal, named or dict(zip(self._names, values)), required=False)
                of = paid = ""  # NOT_SAID
                if t_split is not None:
                    live_splits(self).catch_up(row, (None,) if row else ())
                    live_splits(self).took(self._row)
                    q = named.get(SPLIT_INPUT) if named else dict(zip(self._names, values)).get(SPLIT_INPUT)
                    d = None if CASH_INPUT in missing else (named or dict(zip(self._names, values))).get(CASH_INPUT)
                    of = live_splits(self).commit(None, t_split, None if q is None else float(q),
                                                  cash=None if d is None else float(d))
                    paid = "" if self.signal.dividends is None else live_splits(self).cash.said
                self._log_t.append(math.nan if t_split is None else t_split)
                self._log_when.append(when)
                self._log_of.append(of)
                self._log_cash_of.append(paid)
            elif self.signal.splits:
                self._splits = splits  # a refused row changes nothing
            if not done and self._row != row:
                self._order_ids(lost=True)
        v = self.signal._pad_values(out)
        self._equity = equity if math.isnan(v["equity"]) else v["equity"]  # NaN on a bar without prices
        self.capped += int(v["margin_capped"] != 0.0)
        self.clamped += int(v["margin_clamped"] != 0.0)
        self.liquidations += int(v["exit_reason"] == engine_py.LIQUIDATION) + int(
            v["exit2_reason"] == engine_py.LIQUIDATION)
        self._held = v["position"]
        t = close = None
        if self.signal._account_params is not None:
            given = named or dict(zip(self._names, values))
            if self.signal.futures is not None:  # only a roll's bar can hide a flat-by close
                close = None if math.isnan(v["equity"]) else float(given["close"])
            if close is not None or math.isnan(v["equity"]) and v["position"] != 0.0:
                t = live_split_time(self.signal, given, required=False)
        step = _step(self.signal, v, held, t, self._old_cost, close)
        if time is not None:
            ids = self._order_ids(fresh=row == 0)
            ids.step(int(t_us), step, lambda: {n: math.nan if x is None else x for n, x in
                                            zip(self._names, values or map(named.get, self._names))})
        return step

    @functools.cached_property
    def _ids_time(self):
        """The input that is a bar's time, by which its orders are named; None when they aren't: bars without a time, or
        a futures chain's (not named yet)."""
        if self.signal.futures is not None or not self._times:
            return None
        return self.signal._time_name or self._names[self._times[0]]

    def _order_ids(self, fresh=False, lost=False):
        """The ids of its orders, or None without a time. ``fresh``: no bar went before, so none is working yet.
        ``lost``: it took a bar whose step wasn't seen."""
        if self._ids_time is None:
            return None
        if self._ids is None or lost:
            from .order_ids import StrategyIds, program_fingerprint
            fp = program_fingerprint(self.signal) if self._ids is None else self._ids.fp
            self._ids = StrategyIds(self.signal, fp, self._instrument or self.signal.name, known=fresh and not lost)
        return self._ids

    def _old_cost(self) -> bool:
        """Whether a cost is too old after the last bar (``too_old``), from the broker's state on either engine."""
        ir, stream = self.signal.ir, self._stream
        rows = getattr(stream, "rows", None)  # the Python engine's own; a Rust stream's are in its snapshot
        kernels = rows.fns if rows is not None else engine_py.PyStream.kernels_in(ir, stream.snapshot())
        return kernels[next(i for i, n in enumerate(ir.nodes) if n.op == "broker")]._stale()

    def _position(self) -> float:
        """The position before the next bar, for a strategy with account rules (else NaN: nothing needs it, and a live
        futures strategy orders its fills itself)."""
        if self.signal._account_params is None or self.signal.futures is not None:
            return math.nan
        if self._held is None:  # after a warmup or ``load_state``: read once from the stream's state
            seed = _Seed.of(self.signal, self._stream)
            self._held = 0.0 if seed is None else seed.held()
        return self._held

    def event(self, name, /, *, known_at, period=None, revision=None, **fields) -> None:
        """``LiveSignal.event``; for a strategy whose broker splits (design 0020), an ``"actions"`` push is also kept
        to derive ``_split`` (and ``_cash``) when an update leaves it out (``weir.live.LiveSplits``), and is accepted
        even when the strategy doesn't adjust prices (then only they read it)."""
        if name != "actions" or not self.signal.splits:
            return super().event(name, known_at=known_at, period=period, revision=revision, **fields)
        adjusted = self.signal.ir.adjusted
        if live_splits(self).duplicate(None, fields.get("effective"), fields.get("split", 1.0), "actions",
                                       fields.get("cash", 0.0)):
            return  # W0219: not pushed to the event input either, so `event_log` replays what live did
        live_splits(self).contradicts(None, fields.get("effective"), fields.get("split", 1.0), "actions",
                                      fields.get("cash", 0.0))
        if adjusted:
            self._events.parse(name, None, known_at, period, revision, fields)  # its checks come first
            if live_splits(self).absorbed(None, fields.get("effective"), fields.get("split", 1.0), self, "actions",
                                          fields.get("cash", 0.0)):
                return
            super().event(name, known_at=known_at, period=period, revision=revision, **fields)
        from .actions import DEFAULTS, GAP_DEFAULT
        f = {**DEFAULTS, **(GAP_DEFAULT if self.signal.ir.gaps else {}), **fields}
        # (a back-adjusting program's difference roll has a `gap`, which the event input has checked)
        if set(f) - {"effective", "split", "cash", "roll", *(["gap"] if self.signal.ir.gaps else [])} or "effective" not in f:
            raise TypeError(f"an action has the fields `effective`, `split`, `cash` and `roll`, not {sorted(f)}")
        pushed = live_splits(self).push(None, known_at, f["effective"], f["split"], f["cash"], f["roll"], "actions",
                                        checked=adjusted, gap=f.get("gap"))
        from .live import _only_splits
        if _only_splits(self.signal):
            self._events.aside(self._events.input(name), float(self._stream.event_end), [pushed])

    def _stream_used(self) -> bool:
        """Whether the stream has had a row, or a push."""
        from .live import used
        return used(self)

    def _warmup_splits(self, data, cols) -> dict:
        """``cols`` for a warmup of a strategy whose broker splits (design 0020): the data's ``_split`` if it has one;
        else each row's from the actions table, through this live object's ``LiveSplits`` (its pending actions
        first, then the table's, as ``weir.actions.split_rows`` derives a backtest's: the first row absorbs, an
        action on a missing bar folds into the next row), whose state then continues after the last row: the
        table's later actions stay pending. A strategy that doesn't adjust takes the table only for this."""
        s = self.signal
        told = cols.get("actions")  # with the dividends the engine has been told of: the account may not have been
        if s.ir.adjusted and told is not None and self._stream_used():
            from .live import untold
            cols = {**cols, "actions": untold(self, _quiet_events(told))}
        table = cols.get("actions")
        out = split_bar_cols(s, cols)
        if table is not None and not s.ir.takes_actions:
            from . import actions
            actions.of_one(actions.events(table))  # the checks and W0911, once
        live_splits(self).catch_up(self._row, (None,) if self._row else ())
        missing = _not_given(s, data, cols)
        if missing and table is None:
            raise _missing_actions(s, missing[0])
        from .actions import effective_us
        from .live import NONE, NOT_SAID, cash_of, known_us, names_in, split_of
        t = _bar_times_us(s, data, cols, required=bool(missing))
        sp = live_splits(self)
        split, cash = (None if n in missing or n not in action_inputs(s) else
                       np.asarray(cols[n] if n in cols else data[n], dtype=np.float64)
                       for n in (SPLIT_INPUT, CASH_INPUT))
        ev = None if table is None else _quiet_events(table)
        acts = ([], []) if ev is None else (effective_us(ev), np.asarray(ev["split"], dtype=np.float64))

        def dividends() -> None:
            if sp.cash is not None and told is not None:
                ev = _quiet_events(told)
                sp.cash.seed(None, effective_us(ev), np.asarray(ev["cash"], dtype=np.float64), known_us(ev))
        n = len(split) if t is None else len(t)
        of = [None] * n
        if split is not None and _has_column(data, SPLIT_OF):
            of = [split_of(v) for v in data[SPLIT_OF]]
        paid = [None] * n
        if cash is not None and _has_column(data, CASH_OF):
            paid = [cash_of(v) for v in data[CASH_OF]]
        if t is None and n:
            sp.replay_untimed(of, *acts)
            dividends()
            if sp.cash is not None:
                sp.cash.replay_untimed(paid)
            of, paid = ([NOT_SAID if words is None else words or NONE for words in v] for v in (of, paid))
            sp.took(self._row + n)
        elif n or missing:  # each row's `_split_of`, or its `_split`, says which splits it applied, if it gives them
            sp.named = {None: names_in(of)}
            if sp.cash is not None:
                sp.cash.named = {None: names_in(paid)}
            if not s.ir.adjusted:  # `untold` did, for one that adjusts prices
                sp.check_table(None, *acts, "actions")
            sp.seed(None, *acts, None if ev is None else known_us(ev))
            dividends()
            derived = {name: np.empty(n) for name in missing}
            stream, sp._stream = sp._stream, None  # written once, after the last row
            sp.replaying = split is not None
            if cash is not None:
                sp.cash.replaying = True
            try:
                for i, ti in enumerate(map(float, t)):
                    for name, column in derived.items():
                        column[i] = sp.derive(name, None, ti, sp.rows, False, warmup=True)
                    of[i] = sp.commit(None, ti, None if split is None else float(split[i]), of[i],
                                      None if cash is None else float(cash[i]), paid[i])
                    paid[i] = NOT_SAID if sp.cash is None else sp.cash.said
            finally:
                sp.named, sp.replaying, sp._stream = {}, False, stream
                if sp.cash is not None:
                    sp.cash.replaying, sp.cash.named = False, {}
            if split is not None:
                sp.replayed(None)
            if cash is not None:
                sp.cash.replayed(None)
            sp._dump()
            out = {**out, **derived}
        self._logged(t, data, of, paid)
        return out

    def _logged(self, t, data, of, paid) -> None:
        """The times (None: not known), as given and in µs, and `_split_of` (``of``) and `_cash_of` (``paid``) of a
        warmup's rows, for ``log``."""
        import pandas as pd

        from .clock import time_index
        self._log_t += [math.nan] * len(of) if t is None else list(map(float, t))
        index = time_index(getattr(data, "index", None))
        self._log_when += list(index) if t is not None and isinstance(index, pd.DatetimeIndex) else [None] * len(of)
        self._log_of += of
        self._log_cash_of += paid

    def _warmup_state(self) -> tuple:
        logs, fields = super()._warmup_state()
        return ([*logs, self._log_t, self._log_when, self._log_of, self._log_cash_of] if self.signal.splits else logs), fields

    @property
    def log(self):
        """``LiveSignal.log``. For a strategy whose broker splits, indexed by the rows' times when every update gave its
        time and no input holds it (as they were given, or in UTC), and with a column `_split_of` that names the splits each row applied (with
        dividends also `_cash_of`, those each row paid), so that ``warmup(live.log, actions=...)`` needn't guess. A
        backtest doesn't read them."""
        out = super().log
        if not self.signal.splits:
            return out
        t = np.asarray(self._log_t, dtype=np.float64)
        if len(t) and not np.isnan(t).any() and (np.diff(t) > 0).all() and not any(
                ty is not None and ty.is_time and not n.startswith("_") for n, ty in self.signal.inputs):
            import pandas as pd

            from .actions import _times_us
            from .live import _us_times
            index = None
            if not any(v is None or isinstance(v, (int, float, np.number)) for v in self._log_when):
                try:
                    index = pd.Index(self._log_when)
                except (TypeError, ValueError):  # some with a time zone and some without
                    pass
            same = isinstance(index, pd.DatetimeIndex) and np.array_equal(_times_us(index), t)
            out.index = index if same else _us_times(t)
        if len(self._log_of) == len(out):
            out[SPLIT_OF] = np.array(self._log_of, dtype=object)
            if self.signal.dividends is not None:
                out[CASH_OF] = np.array(self._log_cash_of, dtype=object)
        return out

    def warmup(self, data=None, **cols) -> Result:
        """Feed history bar by bar; returns the same ``Result`` a backtest would. A position held when it begins (this
        warmup continues another, or follows ``load_state``) isn't among its trades: ``carried_in`` lists it."""
        s = self.signal
        with self._undone_if_refused():
            if s.splits:  # design 0020: `_split` from `actions=`, as a backtest derives it, continuing this live object
                cols = self._warmup_splits(data, cols)
            seed = _Seed.of(s, self._stream, equity=self._equity)  # the state this warmup starts from
            self._held = None
            ids = self._order_ids(fresh=self._row == 0)
            out, index, arrays = self._feed(data, cols)
            if s.splits and _bar_times_us(s, data, cols, required=False) is not None:  # its rows' times are kept
                live_splits(self).took(self._row)
            prices = kept_prices(s, dict(zip([n for n, _ in s.inputs], arrays)),
                                 lambda: _quietly(s._prepare_single, data, cols), _stream_engine(self._stream), seed,
                                 lambda: _replay_feed(s, arrays, cols))
            fed = dict(zip([n for n, _ in s.inputs], arrays))
            res = Result(s._shape(out, index, native=False), s, prices=prices, split=fed.get(Strategy.SPLIT_INPUT),
                         seed=seed, dividend=fed.get(Strategy.CASH_INPUT))
            known = res.equity.dropna()
            if len(known):
                self._equity = float(known.iloc[-1])
            if ids is not None:
                fed = {n: ticks.prices(a, ty.tick) if ty.tick is not None else a
                       for (n, ty), a in zip(s.inputs, arrays)}
                ids.feed(fed[self._ids_time], {c: res.bars[c].to_numpy() for c in s.bar_columns}, fed)
            return res
