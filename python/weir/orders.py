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
"""

from __future__ import annotations

import inspect
import math
import sys
from dataclasses import dataclass

import numpy as np

from . import engine_py, frames, panel
from .compiler import _STATE, MULTI_OUT, LiveSignal, Signal, _ast_loc, _engine
from .diagnostics import Diagnostic, WeirError
from .expr import Expr, report
from .ticks import MAX_TICKS
from .units import Bool, Category, Notional, Price, Ratio, Volume, decimal_fraction, tick_text

BROKER_OUTPUTS = engine_py.BROKER_OUTPUTS
BROKER_TYPES = (Volume, Price, Notional, Notional, Price, Price, Ratio, Notional, Ratio, Bool, Price, Price,
                Volume, Price, Bool, Price, Ratio, Notional)
# 15 outputs, or 18 for a broker with a second exit slot (design 0016, D3)
MULTI_OUT["broker"] = engine_py.broker_outputs
ONE_EXIT = engine_py.ONE_EXIT_OUTPUTS
# the second exit slot's values on a bar without a second exit, and on every bar of a 15-output broker
EXIT2_EMPTY = {"exit2_price": math.nan, "exit2_reason": 0.0, "exit2_pnl": math.nan}
# a strategy with sleeves (design 0004, phase 5) adds the account's totals: output -> broker output summed
ACCOUNT_OUTPUTS = {"account_equity": "equity", "account_cash": "cash"}
# cash, qty, avg, entry commission, pending side/limit/exit/stop/target, stop, target, pinned
_STATE["broker"] = lambda params: 12
EXIT_REASONS = {1.0: "stop", 2.0: "target", 3.0: "exit", 4.0: "reverse", 5.0: "close"}
OHLC = ("open", "high", "low", "close")


# --- what a strategy returns --------------------------------------------------
@dataclass(frozen=True)
class FromEntry:
    """A bracket level relative to the fill price: ``fill * (1 + side * r)``."""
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


def from_entry(r) -> FromEntry:
    """A stop or target relative to the entry fill, signed by side: for a long,
    ``from_entry(-0.02)`` is 2% below the fill, ``from_entry(0.03)`` 3% above;
    for a short the signs flip, so the same rule works both ways."""
    return FromEntry(r)


class Orders:
    """Order requests, read at each bar's close and acted on from the next bar.

    entry
        +1 (be long), -1 (be short), 0 or NaN (nothing). Fills at the next open,
        or rests at a limit price with ``entry_type=limit(price)``.
    entry_type
        ``"market"`` (default), or ``limit(price)``: a resting limit entry. A
        request whose limit price is NaN places nothing. Unlike a market entry,
        a limit is placed even while in a position; it fills only once flat.
    exit
        Bool: close the position at the next open.
    stop, target
        Bracket levels: a price series, or ``from_entry(r)``. Re-read every bar
        while in a position (a NaN keeps the old levels), unless ``frozen``.
    when_in_position
        ``"ignore"``: entries are ignored while in a position. ``"reverse"``: an
        opposite entry closes the position and opens the new one at the same open.
    frozen
        Keep the stop and target read at the entry signal's bar for the whole trade.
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
        entry price for the rest of the trade.

    With ticked prices (``Price(tick=...)``), a float level goes on the grid
    when it is placed, as TradingView's broker does: a level reached by a rise
    (a buy stop, a sell limit, a short's break-even trigger) rounds up, one
    reached by a fall (a buy limit, a sell stop, a long's trigger) rounds down,
    so the order fills only where the unrounded one would have. A level a few
    ulps off the grid snaps to it (``ticks.level_to_ticks``). A ticked level is
    used as it is.
    """

    def __init__(self, entry, *, exit=None, stop=None, target=None, when_in_position="ignore", frozen=False,
                 entry_type="market", exit_on_close=None, breakeven=None):
        self.entry, self.exit, self.stop, self.target = entry, exit, stop, target
        self.when_in_position, self.frozen = when_in_position, frozen
        self.entry_type, self.exit_on_close, self.breakeven = entry_type, exit_on_close, breakeven

    def replace(self, **kw) -> "Orders":
        f = dict(exit=self.exit, stop=self.stop, target=self.target, when_in_position=self.when_in_position,
                 frozen=self.frozen, entry_type=self.entry_type, exit_on_close=self.exit_on_close,
                 breakeven=self.breakeven)
        f.update(kw)
        return Orders(kw.get("entry", self.entry), **{k: v for k, v in f.items() if k != "entry"})

    def __repr__(self) -> str:
        return f"Orders(when_in_position={self.when_in_position!r}, frozen={self.frozen})"


# --- sizing and costs -------------------------------------------------------------
@dataclass(frozen=True)
class Size:
    mode: float       # see engine_py.Broker
    value: float
    point_value: float = 1.0


def units(n) -> Size:
    """A fixed quantity (shares, coins)."""
    return Size(0.0, float(n))


def contracts(n, point_value=1.0) -> Size:
    """A fixed number of futures contracts; P&L is ``qty * point_value * move``."""
    return Size(0.0, float(n), float(point_value))


def notional(x) -> Size:
    """A fixed amount of money per entry: ``qty = x / fill``."""
    return Size(1.0, float(x))


def percent_of_equity(p) -> Size:
    """``p`` percent of equity at the fill: ``qty = (p / 100) * equity / fill``."""
    return Size(2.0, float(p) / 100.0)


def risk(amount) -> Size:
    """Size so that hitting the stop loses ``amount``: ``qty = amount / |fill - stop|``.
    Needs a stop."""
    return Size(3.0, float(amount))


@dataclass(frozen=True)
class Costs:
    """Every fill moves ``slippage + half_spread`` against the trader. Commission
    per fill: ``commission_pct`` percent of notional, plus ``commission_per_unit``
    per unit, plus ``commission_per_order``. With ticked OHLC, use whole
    ``slippage_ticks`` and ``half_spread_ticks`` or on-grid price amounts."""
    commission_pct: float = 0.0
    commission_per_unit: float = 0.0
    commission_per_order: float = 0.0
    slippage: float = 0.0
    half_spread: float = 0.0
    slippage_ticks: int = 0
    half_spread_ticks: int = 0


def _reads_the_bar(e: Expr, open_: Expr, names: dict) -> str | None:
    """The first input whose current value ``e`` reads that is not known before
    the bar closes, or None. Known before the close: constants, the timestamp
    and calendar fields, this bar's open, and anything lagged by a bar or more."""
    memo: dict[int, str | None] = {}
    stack = [(e, False)]
    while stack:
        x, ready = stack.pop()
        if id(x) in memo:
            continue
        if x.op == "lag" or x.op == "cal" or x.op == "const" or x is open_:
            memo[id(x)] = None
        elif x.op == "input":
            memo[id(x)] = None if x.ty.is_time else names.get(id(x), "input")
        elif not ready:
            stack.append((x, True))
            stack.extend((a, False) for a in x.args if id(a) not in memo)
        else:
            memo[id(x)] = next((memo[id(a)] for a in x.args if memo[id(a)] is not None), None)
    return memo[id(e)]


# --- the strategy -------------------------------------------------------------------
def _diag(msg, loc, label, hints):
    return Diagnostic("W0405", msg, loc, label, hints)


def _adverse_cost(costs, tick, loc):
    if tick is None:
        if costs.slippage_ticks or costs.half_spread_ticks:
            report(_diag("tick-based costs need ticked strategy prices", loc, "costs",
                         ["annotate OHLC with one `Price(tick=...)`, or give the costs in price units"]))
            return None
        return costs.slippage + costs.half_spread
    total = 0
    for name in ("slippage", "half_spread"):
        value, count = getattr(costs, name), getattr(costs, f"{name}_ticks")
        try:
            count = decimal_fraction(count)
            amount = decimal_fraction(value) / tick
        except (ValueError, ZeroDivisionError):
            count, amount = None, None
        if (count is None or count.denominator != 1 or amount.denominator != 1 or (count and amount)):
            report(_diag(f"`{name}` and `{name}_ticks` must specify one whole-tick cost", loc,
                         f"tick is {tick_text(tick)}",
                         [f"use `{name}_ticks=<integer>` or an on-grid `{name}` amount"]))
            return None
        total += int(count + amount)
    if abs(total) > MAX_TICKS:
        report(_diag("combined slippage and half-spread exceed ±2^53 ticks", loc, "costs",
                     ["use costs within the representable tick range"]))
        return None
    return float(total)


class Strategy(Signal):
    """A compiled strategy. ``.backtest(...)`` returns a ``Result``; ``.live()``
    gives per-bar intents and expected fills."""

    ENTRY_INPUT = "_entry"
    DELIST_INPUT = "_delist"

    def __init__(self, fn, name=None, *, fills="tradingview", size=None, costs=None, capital=10_000.0,
                 sleeves=None, annotation_locals=None, _entries_from_data=False, _resolved_signature=None):
        self._entries_from_data = _entries_from_data
        self._resolved_signature = _resolved_signature
        if sleeves is not None:
            if isinstance(sleeves, bool) or not isinstance(sleeves, (int, np.integer)) or not 1 <= sleeves < 10**9:
                raise ValueError(f"sleeves must be a whole number of at least 1, not {sleeves!r}")
            sleeves = int(sleeves)
        self.sleeves = sleeves
        if fills != "tradingview":
            raise ValueError(f"unknown fill model {fills!r}; only 'tradingview' exists so far")
        self.fills = fills
        self.size = size if size is not None else units(1)
        if not isinstance(self.size, Size):
            raise TypeError("size must be units(n), contracts(n, point_value=), notional(x), "
                            "percent_of_equity(p) or risk(amount)")
        self.costs = costs if costs is not None else Costs()
        self.capital = float(capital)
        super().__init__(fn, name, annotation_locals=annotation_locals)

    @property
    def bar_columns(self) -> list:
        """The columns of ``Result.bars``, ``PanelResult.bars`` and ``Step.values``:
        the broker's 18, then the account's (with sleeves). A broker that can't
        exit twice in a bar has 15 outputs; its second exit slot is filled in
        empty (NaN, reason 0), so every strategy has one schema (design 0016, D3)."""
        return list(BROKER_OUTPUTS) + list(self.output_names[self._broker_outputs:])

    @property
    def _broker_outputs(self) -> int:
        return len(BROKER_OUTPUTS) if self.ir.two_exits else ONE_EXIT

    def _pad(self, out: np.ndarray) -> np.ndarray:
        """Engine outputs (k, ...) -> the rows of ``bar_columns``."""
        if self.ir.two_exits:
            return out
        empty = np.empty((len(EXIT2_EMPTY),) + out.shape[1:])
        empty[:] = np.array(list(EXIT2_EMPTY.values())).reshape((-1,) + (1,) * (out.ndim - 1))
        return np.concatenate([out[:ONE_EXIT], empty, out[ONE_EXIT:]])

    def _pad_values(self, v: dict) -> dict:
        """One bar's outputs by name -> ``bar_columns`` order."""
        if self.ir.two_exits:
            return v
        items = list(v.items())
        return dict(items[:ONE_EXIT] + list(EXIT2_EMPTY.items()) + items[ONE_EXIT:])

    def _shape(self, out: np.ndarray, index, native: bool = False):
        """(k, T) engine output -> the ``bars`` frame (always pandas)."""
        import pandas as pd
        if isinstance(index, frames.Native):
            index = None
        return pd.DataFrame(dict(zip(self.bar_columns, self._pad(out))), index=index)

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

    def _run_fn(self, args):
        given = delist = None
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
        price = ohlc[0].ty
        for n, a in zip(OHLC, ohlc):
            if a.ty != Price and a.ty.tick is None:
                report(_diag(f"input `{n}` must be a `Price`, not `{a.ty.name}`", self._input_loc(n),
                             "wrong unit", []))
                return None
            if a.ty != price:
                report(_diag(f"input `{n}` is `{a.ty.name}` but `open` is `{price.name}`", self._input_loc(n),
                             "different price types", ["give open, high, low and close the same price annotation"]))
                return None
        adv = _adverse_cost(self.costs, price.tick, self._input_loc("open"))
        if adv is None:
            return None
        out = self.fn(*args)
        if not isinstance(out, Orders):
            report(_diag(f"strategy `{self.name}` must return `Orders(...)`, not `{type(out).__name__}`", None,
                         "not Orders", ["return Orders(entry=..., stop=..., target=...)"]))
            return None
        if given is not None:
            out = out.replace(entry=given)
        return self._broker(ohlc, out, price, adv, delist)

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
        ok = v.ty == ty or (ty == Ratio and v.ty == Bool and what == "entry")
        if not ok:
            report(_diag(f"`{what}` must be {ty.name}, but is {v.ty.name}", v.loc, f"this is {v.ty.name}",
                         {"entry": ["use +1 for long, -1 for short, 0 for nothing, e.g. `where(up, 1.0, 0.0)`"],
                          "exit": ["use a condition such as `close < stop_line`"]}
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

    def _broker(self, ohlc, o: Orders, price, adv, delist=None):
        policy = {"ignore": 0.0, "reverse": 1.0}.get(o.when_in_position)
        if policy is None:
            report(_diag(f"unknown when_in_position={o.when_in_position!r}", None, "policy",
                         ['use "ignore" or "reverse"']))
            return None
        entry = self._series(o.entry, "entry", Ratio, 0.0)
        exit_ = self._series(o.exit, "exit", Bool, 0.0)
        stop_mode, stop = self._level(o.stop, "stop", price)
        target_mode, target = self._level(o.target, "target", price)
        be_mode, be = self._level(o.breakeven, "breakeven", price)
        if isinstance(o.entry_type, Limit):
            mode, lim = self._level(o.entry_type.price, "limit()", price, relative=False)
            entry_type = 2.0 if mode == 3.0 else 1.0
        elif o.entry_type == "market":
            entry_type, lim = 0.0, Expr("const", (), (math.nan,), Price, None)
        else:
            report(_diag(f"unknown entry_type={o.entry_type!r}", None, "entry type",
                         ['use "market" (the default) or `limit(price)`']))
            return None
        moc = self._series(o.exit_on_close, "exit_on_close", Bool, 0.0)
        moc_given = o.exit_on_close is not None
        if moc is not None and o.exit_on_close is not None and not isinstance(o.exit_on_close, bool):
            late = _reads_the_bar(moc, ohlc[0], self._arg_names)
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
        if any(x is None for x in (entry, exit_, stop, target, be, lim, moc)):
            return None
        if policy != 0.0 and entry_type != 0.0:
            report(_diag("a reversing limit entry is not supported", None, "policy",
                         ["use when_in_position=\"ignore\", or a market entry",
                          "a reversing limit would close the position and open the other side intrabar, which needs "
                          "a fill rule for the bracket and the limit in one bar (design 0016, §3.4)"]))
            return None
        if self.size.mode == 3.0 and stop_mode == 0.0:
            report(_diag("risk() sizing needs a stop", None, "no stop", ["add `stop=` to the Orders"]))
            return None
        if delist is not None:
            # a delisting (the instrument's last bar) closes the position at that bar's close, whatever the
            # rule says, NaN included (LUC-64)
            moc = delist if not moc_given else delisting_wins(delist, moc)
            moc_given = True
        c, s = self.costs, self.size
        params = (policy, s.mode, s.value, s.point_value, self.sleeve, adv,
                  c.commission_pct / 100.0, c.commission_per_unit, c.commission_per_order,
                  stop_mode, target_mode, 1.0 if o.frozen else 0.0, entry_type, be_mode,
                  1.0 if moc_given else 0.0)
        if price.tick is not None:
            params += (price.tick.numerator, price.tick.denominator)
        # "reverse" with a market-on-close argument: a second exit slot (design 0016, D3)
        types = tuple(price if ty == Price else ty for ty in BROKER_TYPES[:engine_py.broker_outputs(params)])
        node = Expr("broker", (*ohlc, entry, exit_, stop, target, lim, moc, be), params, types[0], None)
        node.out_types = types
        outs = [node] + [Expr("slot", (node,), (float(j),), ty, None) for j, ty in enumerate(types) if j]
        out = dict(zip(BROKER_OUTPUTS, outs))
        if delist is not None:
            # the account: every sleeve's latest equity / cash, summed in lane order (design 0004, D7)
            nan = (Expr("const", (), (math.nan,), Category, None), Expr("const", (), (math.nan,), Bool, None))
            for name, src in ACCOUNT_OUTPUTS.items():
                out[name] = Expr("cs_account", (out[src], *nan), (float(self.sleeves), self.sleeve), Notional, None)
        return out

    def _signature(self, annotation_locals=None):
        if self._resolved_signature is None:
            self._resolved_signature = super()._signature(annotation_locals)
        inputs, _ret, diags, where = self._resolved_signature
        if self._entries_from_data:
            inputs = inputs + [(self.ENTRY_INPUT, Ratio)]
        if self.sleeves:
            inputs = inputs + [(self.DELIST_INPUT, Bool)]
        return inputs, None, diags, where  # the return annotation is `Orders`

    def with_entries(self) -> "Strategy":
        """The same strategy (exits, levels, sizing, costs) with its entries
        replaced by an extra input column, ``_entry`` (+1, -1, 0). Used by
        ``weir.research.random_entry_control``."""
        return Strategy(self.fn, f"{self.name}_entries", fills=self.fills, size=self.size, costs=self.costs,
                        capital=self.capital, sleeves=self.sleeves, _entries_from_data=True,
                        _resolved_signature=self._resolved_signature)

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
        kind = panel.kind(data, cols)
        if kind is not None:
            return self._backtest_strategy_panel(kind, data, cols, engine)
        arrays, index = self._columns(data, cols)
        bars = self._shape(self._program(_engine(engine, self.ir)).batch(arrays), index, native=False)
        return Result(bars, self)

    def _columns(self, data, cols):
        if self.sleeves and self.DELIST_INPUT not in cols and not _has_column(data, self.DELIST_INPUT):
            cols = {**cols, self.DELIST_INPUT: np.zeros(_length(data, cols))}  # one instrument: it never delists
        return super()._columns(data, cols)

    def _panel_defaults(self, long, g) -> None:
        """The delisting flags, unless given: an instrument whose last row comes
        before the panel's last timestamp delists on that row."""
        if not self.sleeves or self.DELIST_INPUT in long.src:
            return
        long.src[self.DELIST_INPUT] = delist_flags(g)

    def _backtest_strategy_panel(self, kind, data, cols, engine) -> "PanelResult":
        if not self.sleeves:
            raise ValueError(f"`{self.name}` got several instruments (a panel), but has no sleeves: give the "
                             f"strategy `sleeves=n` (each instrument trades capital / n with its own broker; "
                             f"design 0004, D7), e.g. `@strategy(..., sleeves=<number of instruments>)`")
        res, long, g = self._run_panel(kind, data, cols, engine)
        if len(g.lanes) > self.sleeves:
            raise ValueError(f"`{self.name}` has {self.sleeves} sleeves, but the panel has {len(g.lanes)} instruments; "
                             f"each instrument needs a sleeve of its own: use `sleeves={len(g.lanes)}` or more")
        import pandas as pd
        bars = pd.DataFrame(self._pad(res).T, columns=self.bar_columns, index=long.index, copy=False)
        return PanelResult(bars, self, long, g)

    def live(self, *, universe=None, engine: str | None = None):
        """Per-bar intents and expected fills, one bar per ``update``.

        With ``universe=[...]`` (a strategy with ``sleeves=``), a live panel:
        ``update(t, {instrument: bar})`` takes one cross-section of finished
        bars and returns a ``PanelStep`` (a ``Step`` per instrument, and the
        account). See :class:`weir.live.LivePanelStrategy`."""
        program = self._program(_engine(engine, self.ir))
        if universe is not None:
            if not self.sleeves:
                raise ValueError(f"`{self.name}` has no sleeves: a live panel (several instruments) needs "
                                 f"`@strategy(..., sleeves=n)`; each instrument trades capital / n with its own "
                                 "broker (design 0004, D7)")
            from .live import LivePanelStrategy
            return LivePanelStrategy(self, program.panel_stream(), universe)
        return LiveStrategy(self, program.stream())

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir strategy {self.name}({ins}), {len(self.ir.nodes)} nodes>"


def strategy(fn=None, *, name=None, fills="tradingview", size=None, costs=None, capital=10_000.0, sleeves=None):
    """Compile a function returning ``Orders`` into a strategy.

    ``size``: ``units(n)`` (default 1), ``contracts(n, point_value=)``,
    ``notional(x)``, ``percent_of_equity(p)`` or ``risk(amount)``.
    ``costs``: a ``Costs``. ``capital``: starting cash.

    ``sleeves``: run on many instruments (design 0004, D7). Each instrument
    gets its own broker and a fixed sleeve of ``capital / sleeves``; the
    account is the sum of the sleeves. Needed for a panel (several
    instruments); at most ``sleeves`` instruments may appear."""
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Strategy(f, name, fills=fills, size=size, costs=costs, capital=capital, sleeves=sleeves,
                            annotation_locals=annotation_locals)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)


# --- results ----------------------------------------------------------------------
def trades_from_bars(bars) -> tuple:
    """(trades, open_trade), derived from the broker's per-bar columns. A trade still
    open at the end is left out (``Result.open_trade`` has it)."""
    import pandas as pd

    index = bars.index
    at = None if index is None or isinstance(index, pd.RangeIndex) else index.__getitem__
    n = len(bars)
    # bars without the second exit slot (a frame built elsewhere) have an empty one
    cols = [bars[c].to_numpy() if c in bars else np.full(n, _EMPTY_EXIT2.get(c, math.nan)) for c in _TRADE_COLUMNS]
    return _trade_table(*cols, at)


_TRADE_COLUMNS = ("entry_price", "exit_price", "entry_qty", "exit_reason", "trade_pnl",
                  "exit2_price", "exit2_reason", "exit2_pnl")
_EMPTY_EXIT2 = {"exit2_reason": 0.0}


def _trade_table(entry_px, exit_px, qty, reason, pnl, exit2_px, reason2, pnl2, at=None) -> tuple:
    """``trades_from_bars`` on the columns themselves; ``at(positions)`` gives the
    times of bar positions (None: no time columns).

    Each fill bar makes up to four events, in time order (design 0016, §3.3): an
    exit at the open (a plain exit, or the exit half of a reversal), an entry, a
    market-on-close exit after that entry, and the second exit slot (a
    market-on-close after a reversal). An exit closes the open trade, if any; an
    entry opens a new one (replacing any still open). So an entry's trade closes
    at the next event if that event is an exit, and is the open trade if it is
    the last event."""
    import pandas as pd

    entry_px = np.asarray(entry_px, dtype=float)
    exit_px = np.asarray(exit_px, dtype=float)
    exit2_px = np.asarray(exit2_px, dtype=float)
    has_exit2 = ~np.isnan(exit2_px)
    fill = np.flatnonzero(~(np.isnan(entry_px) & np.isnan(exit_px)) | has_exit2)
    has_entry = ~np.isnan(entry_px[fill])
    on_close = reason[fill] == engine_py.CLOSE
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
    if at is not None and len(df):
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


def delisting_wins(delist: Expr, rule: Expr) -> Expr:
    """``delist``, or else ``rule``: true where the instrument delists, whatever
    the rule says there (NaN included), the rule elsewhere. Not ``rule | delist``,
    which is NaN wherever the rule is, a delisting bar included (LUC-64). Built
    from existing ops (``where``, a constant), so no IR version changes."""
    return Expr("where", (delist, Expr("const", (), (1.0,), Bool, None), rule), (), Bool, None)


def delist_flags(g) -> np.ndarray:
    """(R,) 1.0 on each instrument's last row when it comes before the
    panel's last timestamp (the instrument delisted there), else 0.0."""
    T = g.presence.shape[0]
    last = T - 1 - np.argmax(g.presence[::-1], axis=0) if T else np.zeros(0, dtype=np.int64)
    flags = np.zeros(len(g.t))
    if len(g.t):
        flags[(g.t == last[g.lane]) & (last[g.lane] < T - 1)] = 1.0
    return flags


class Result:
    """A backtest: ``bars`` (every broker column per bar), ``equity``, ``trades``."""

    def __init__(self, bars, strategy: Strategy, capital: float | None = None):
        self.bars = bars
        self.strategy = strategy
        self.capital = strategy.sleeve if capital is None else capital
        self.trades, self.open_trade = trades_from_bars(bars)

    @property
    def equity(self):
        return self.bars["equity"]

    def stats(self, periods=252, freq="B") -> dict:
        """Sharpe (with a 95% CI), return, max drawdown, trade count, win rate,
        profit factor, the Sharpe of each half, and ``ruined``: the first bar
        whose equity is zero or below (None if none), after which nothing
        counts (W0910); see ``weir.research.stats``."""
        from .research import stats
        return stats(self.equity, self.trades["pnl"].to_numpy(), self.capital, periods=periods, freq=freq)

    def __repr__(self) -> str:
        eq = self.equity.to_numpy()
        last = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
        return f"<weir result {self.strategy.name}: {len(self.trades)} trades, final equity {last:,.2f}>"


class PanelResult:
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
    ``open_trades``: the trades still open at the end, by instrument."""

    def __init__(self, bars, strategy: Strategy, long, g):
        import pandas as pd

        self.strategy = strategy
        self.capital = strategy.capital
        self.sleeve = strategy.sleeve
        self.instruments = list(g.lanes)
        self.bars = bars
        T = g.presence.shape[0]
        first = np.argmax(g.presence, axis=1)  # a present lane of each grid row (every row has one)
        r = g.rows[np.arange(T), first] if T else np.zeros(0, dtype=np.int64)
        # a pandas Index is kept as one: np.asarray of a tz-aware DatetimeIndex builds a Timestamp per row
        level0 = long.level0 if isinstance(long.level0, pd.Index) else np.asarray(long.level0)
        times = pd.Index(level0[r], name=getattr(long.index, "names", [None])[0])
        self.equity = pd.Series(bars["account_equity"].to_numpy()[r], index=times, name="equity")
        self.cash = pd.Series(bars["account_cash"].to_numpy()[r], index=times, name="cash")
        self._rows = {name: g.rows[g.presence[:, j], j] for j, name in enumerate(g.lanes)}
        self._times = level0
        self._cache: dict = {}
        frames, self.open_trades = [], {}
        # each instrument's trades straight from the columns: res[name] (a copy of its bars) is built on demand
        columns = [bars[c].to_numpy() for c in _TRADE_COLUMNS]
        for name in self.instruments:
            rows = self._rows[name]
            trades, open_trade = _trade_table(*(c[rows] for c in columns),
                                              lambda p, rows=rows: pd.Index(level0[rows[p]], name=times.name))
            if len(trades):
                frames.append(trades.assign(instrument=name))
            if open_trade is not None:
                self.open_trades[name] = open_trade
        cols = ["instrument", "entry_bar", "entry_time", "exit_bar", "exit_time", "side", "qty", "entry_price",
                "exit_price", "reason", "pnl"]
        if frames:
            trades = pd.concat(frames, ignore_index=True)
            lane = {n: j for j, n in enumerate(self.instruments)}
            trades["_lane"] = trades["instrument"].map(lane)
            trades = trades.sort_values(["entry_time", "_lane", "entry_bar"], kind="stable").drop(columns="_lane")
            self.trades = trades[[c for c in cols if c in trades.columns]].reset_index(drop=True)
        else:
            self.trades = pd.DataFrame({c: pd.Series(dtype=object if c in ("instrument", "reason") else float)
                                        for c in cols})

    def instrument(self, name) -> Result:
        """One instrument's sleeve: its bars (indexed by timestamp) and trades."""
        if name not in self._cache:
            if name not in self._rows:
                raise KeyError(f"no instrument {name!r}; the panel has {self.instruments}")
            import pandas as pd
            rows = self._rows[name]
            bars = self.bars.iloc[rows].drop(columns=list(ACCOUNT_OUTPUTS))
            bars.index = pd.Index(self._times[rows], name=self.equity.index.name)
            self._cache[name] = Result(bars, self.strategy, capital=self.sleeve)
        return self._cache[name]

    def __getitem__(self, name) -> Result:
        return self.instrument(name)

    def stats(self, periods=252, freq="B") -> dict:
        """``Result.stats`` for the whole account: the account's equity, every
        instrument's closed trades, and ``capital``. ``ruined`` is the account's;
        a sleeve's own is in ``res[name].stats()``."""
        from .research import stats
        return stats(self.equity, self.trades["pnl"].to_numpy(dtype=float), self.capital, periods=periods, freq=freq)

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
    and earlier bars only, so a live trader can compute it before the close)."""
    values: dict
    intents: list
    expected_fills: list
    on_close: list

    def __getitem__(self, k):
        return self.values[k]


def intents(v: dict) -> list:
    """Orders to have working at the broker from the next bar, from one bar's columns."""
    side = int(v["next_entry"])
    if side and math.isnan(v["entry_limit"]):
        return [{"type": "market", "side": side, "reason": "entry"}]
    out = []
    if side:  # a resting limit entry: it can fill only while flat
        out.append({"type": "limit", "side": side, "price": v["entry_limit"], "reason": "entry"})
    if v["next_exit"] == 1.0:
        out.append({"type": "market", "side": -1 if v["position"] > 0 else 1, "reason": "exit"})
    elif v["position"] != 0.0:
        close_side = -1 if v["position"] > 0 else 1
        for kind in ("stop", "target"):
            if not math.isnan(v[kind]):
                out.append({"type": "stop" if kind == "stop" else "limit", "side": close_side, "price": v[kind],
                            "qty": abs(v["position"]), "reason": kind})
    return out


def on_close(v: dict) -> list:
    """The market-on-close order for this bar's close: flatten any position."""
    return [{"type": "market_on_close", "reason": "close"}] if v["on_close"] == 1.0 else []


def fills(v: dict) -> list:
    """The fills on this bar, as the backtest makes them, in time order (design
    0016, §3.3): up to three, a reversal, the entry and a market-on-close."""
    exit_ = []
    if not math.isnan(v["exit_price"]):
        exit_ = [{"kind": EXIT_REASONS.get(v["exit_reason"], "?"), "price": v["exit_price"], "pnl": v["trade_pnl"]}]
    entry = []
    if not math.isnan(v["entry_price"]):
        entry = [{"kind": "entry", "price": v["entry_price"], "qty": v["entry_qty"]}]
    exit2 = []
    if not math.isnan(v.get("exit2_price", math.nan)):
        exit2 = [{"kind": EXIT_REASONS.get(v["exit2_reason"], "?"), "price": v["exit2_price"], "pnl": v["exit2_pnl"]}]
    return (entry + exit_ if v["exit_reason"] == engine_py.CLOSE else exit_ + entry) + exit2


class LiveStrategy(LiveSignal):
    def update(self, *values, **named) -> Step:
        """Feed one finished bar; returns a ``Step``. A strategy with sleeves
        takes ``_delist=True`` on the instrument's last bar (default False)."""
        if named and self.signal.sleeves and Strategy.DELIST_INPUT not in named:
            named = {**named, Strategy.DELIST_INPUT: 0.0}
        v = self.signal._pad_values(super().update(*values, **named))
        return Step(v, intents(v), fills(v), on_close(v))

    def warmup(self, data=None, **cols) -> Result:
        """Feed history bar by bar; returns the same ``Result`` a backtest would."""
        out, index = self._feed(data, cols)
        return Result(self.signal._shape(out, index, native=False), self.signal)
