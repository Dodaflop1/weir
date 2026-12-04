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

from . import engine_py
from .compiler import _STATE, MULTI_OUT, LiveSignal, Signal, _ast_loc, _engine
from .diagnostics import Diagnostic, WeirError
from .expr import Expr, report
from .ticks import MAX_TICKS
from .units import Bool, Notional, Price, Ratio, Volume, decimal_fraction, tick_text

BROKER_OUTPUTS = engine_py.BROKER_OUTPUTS
BROKER_TYPES = (Volume, Price, Notional, Notional, Price, Price, Ratio, Notional, Ratio, Bool, Price, Price,
                Volume, Price, Bool)
MULTI_OUT["broker"] = len(BROKER_OUTPUTS)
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
        high, low, close or other inputs (W0106). Needs ``when_in_position="ignore"``.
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

    def __init__(self, fn, name=None, *, fills="tradingview", size=None, costs=None, capital=10_000.0,
                 annotation_locals=None, _entries_from_data=False, _resolved_signature=None):
        self._entries_from_data = _entries_from_data
        self._resolved_signature = _resolved_signature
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

    def _input_loc(self, name):
        _, _, _, (fnode, start, indent, filename) = self._resolved_signature
        if fnode is not None:
            for arg in fnode.args.args:
                if arg.arg == name:
                    return _ast_loc(arg.annotation or arg, start, indent, filename)
        return None

    def _run_fn(self, args):
        given = None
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
        return self._broker(ohlc, out, price, adv)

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

    def _broker(self, ohlc, o: Orders, price, adv):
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
        if policy != 0.0 and (entry_type != 0.0 or o.exit_on_close is not None):
            what = "limit entries" if entry_type != 0.0 else "exit_on_close"
            report(_diag(f"{what} need when_in_position=\"ignore\"", None, "policy",
                         ["with \"reverse\" a bar could hold two exits; this is not supported yet"]))
            return None
        if self.size.mode == 3.0 and stop_mode == 0.0:
            report(_diag("risk() sizing needs a stop", None, "no stop", ["add `stop=` to the Orders"]))
            return None
        c, s = self.costs, self.size
        params = (policy, s.mode, s.value, s.point_value, self.capital, adv,
                  c.commission_pct / 100.0, c.commission_per_unit, c.commission_per_order,
                  stop_mode, target_mode, 1.0 if o.frozen else 0.0, entry_type, be_mode,
                  0.0 if o.exit_on_close is None else 1.0)
        if price.tick is not None:
            params += (price.tick.numerator, price.tick.denominator)
        types = tuple(price if ty == Price else ty for ty in BROKER_TYPES)
        node = Expr("broker", (*ohlc, entry, exit_, stop, target, lim, moc, be), params, types[0], None)
        node.out_types = types
        outs = [node] + [Expr("slot", (node,), (float(j),), ty, None) for j, ty in enumerate(types) if j]
        return dict(zip(BROKER_OUTPUTS, outs))

    def _signature(self, annotation_locals=None):
        if self._resolved_signature is None:
            self._resolved_signature = super()._signature(annotation_locals)
        inputs, _ret, diags, where = self._resolved_signature
        if self._entries_from_data:
            inputs = inputs + [(self.ENTRY_INPUT, Ratio)]
        return inputs, None, diags, where  # the return annotation is `Orders`

    def with_entries(self) -> "Strategy":
        """The same strategy (exits, levels, sizing, costs) with its entries
        replaced by an extra input column, ``_entry`` (+1, -1, 0). Used by
        ``weir.research.random_entry_control``."""
        return Strategy(self.fn, f"{self.name}_entries", fills=self.fills, size=self.size, costs=self.costs,
                        capital=self.capital, _entries_from_data=True, _resolved_signature=self._resolved_signature)

    def _trace(self, args, ret_ty, where):
        out, diags = super()._trace(args, ret_ty, where)
        if out is None and not diags:  # _run_fn reported nothing but failed: should not happen
            diags.append(_diag(f"strategy `{self.name}` could not be compiled", None, "", []))
        return out, diags

    def __call__(self, *args):
        raise TypeError(f"`{self.name}` is a strategy; use `{self.name}.backtest(data)` or `{self.name}.live()`")

    def backtest(self, data=None, *, engine: str | None = None, **cols) -> "Result":
        """Run over full history. ``data`` is a pandas, Polars or Arrow frame, or a dict
        of columns. Returns a ``Result``, whose tables are always pandas."""
        arrays, index = self._columns(data, cols)
        bars = self._shape(self._program(_engine(engine, self.ir)).batch(arrays), index, native=False)
        return Result(bars, self)

    def live(self, *, engine: str | None = None) -> "LiveStrategy":
        return LiveStrategy(self, self._program(_engine(engine, self.ir)).stream())

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir strategy {self.name}({ins}), {len(self.ir.nodes)} nodes>"


def strategy(fn=None, *, name=None, fills="tradingview", size=None, costs=None, capital=10_000.0):
    """Compile a function returning ``Orders`` into a strategy.

    ``size``: ``units(n)`` (default 1), ``contracts(n, point_value=)``,
    ``notional(x)``, ``percent_of_equity(p)`` or ``risk(amount)``.
    ``costs``: a ``Costs``. ``capital``: starting cash."""
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Strategy(f, name, fills=fills, size=size, costs=costs, capital=capital,
                            annotation_locals=annotation_locals)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)


# --- results ----------------------------------------------------------------------
def trades_from_bars(bars) -> tuple:
    """(trades, open_trade), derived from the broker's per-bar columns. A trade still
    open at the end is left out (``Result.open_trade`` has it)."""
    import pandas as pd

    rows, cur = [], None
    entry_px, exit_px = bars["entry_price"].to_numpy(), bars["exit_price"].to_numpy()
    qty, reason, pnl = bars["entry_qty"].to_numpy(), bars["exit_reason"].to_numpy(), bars["trade_pnl"].to_numpy()

    def close(t):
        cur.update(exit_bar=t, exit_price=exit_px[t], reason=EXIT_REASONS.get(reason[t], "?"), pnl=pnl[t])
        rows.append(cur)

    for t in range(len(bars)):
        # a reversal exits, then enters, at the open; a market-on-close exits after the bar's entry
        on_close = reason[t] == engine_py.CLOSE
        if not math.isnan(exit_px[t]) and cur is not None and not (on_close and not math.isnan(entry_px[t])):
            close(t)
            cur = None
        if not math.isnan(entry_px[t]):
            cur = {"entry_bar": t, "side": 1 if qty[t] > 0 else -1, "qty": abs(qty[t]), "entry_price": entry_px[t]}
            if on_close:
                close(t)
                cur = None
    cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "reason", "pnl"]
    df = pd.DataFrame(rows, columns=cols).astype({"entry_bar": np.int64, "exit_bar": np.int64, "side": np.int64,
                                                   "qty": float, "entry_price": float, "exit_price": float,
                                                   "pnl": float})
    if bars.index is not None and len(df) and not isinstance(bars.index, pd.RangeIndex):
        df.insert(1, "entry_time", bars.index[df["entry_bar"].to_numpy()])
        df.insert(3, "exit_time", bars.index[df["exit_bar"].to_numpy()])
    return df, cur


class Result:
    """A backtest: ``bars`` (every broker column per bar), ``equity``, ``trades``."""

    def __init__(self, bars, strategy: Strategy):
        self.bars = bars
        self.strategy = strategy
        self.capital = strategy.capital
        self.trades, self.open_trade = trades_from_bars(bars)

    @property
    def equity(self):
        return self.bars["equity"]

    def stats(self, periods=252, freq="B") -> dict:
        """Sharpe (with a 95% CI), return, max drawdown, trade count, win rate,
        profit factor, and the Sharpe of each half; see ``weir.research.stats``."""
        from .research import stats
        return stats(self.equity, self.trades["pnl"].to_numpy(), self.capital, periods=periods, freq=freq)

    def __repr__(self) -> str:
        eq = self.equity.to_numpy()
        last = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
        return f"<weir result {self.strategy.name}: {len(self.trades)} trades, final equity {last:,.2f}>"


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
    """The fills on this bar, as the backtest makes them, in order."""
    exit_ = []
    if not math.isnan(v["exit_price"]):
        exit_ = [{"kind": EXIT_REASONS.get(v["exit_reason"], "?"), "price": v["exit_price"], "pnl": v["trade_pnl"]}]
    entry = []
    if not math.isnan(v["entry_price"]):
        entry = [{"kind": "entry", "price": v["entry_price"], "qty": v["entry_qty"]}]
    return entry + exit_ if v["exit_reason"] == engine_py.CLOSE else exit_ + entry


class LiveStrategy(LiveSignal):
    def update(self, *values, **named) -> Step:
        """Feed one finished bar; returns a ``Step``."""
        v = super().update(*values, **named)
        return Step(v, intents(v), fills(v), on_close(v))

    def warmup(self, data=None, **cols) -> Result:
        """Feed history bar by bar; returns the same ``Result`` a backtest would."""
        out, index = self._feed(data, cols)
        return Result(self.signal._shape(out, index, native=False), self.signal)
