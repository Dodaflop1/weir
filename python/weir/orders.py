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
from dataclasses import dataclass

import numpy as np

from . import engine_py
from .compiler import _STATE, MULTI_OUT, LiveSignal, Signal, _engine
from .diagnostics import Diagnostic, WeirError
from .expr import Expr, report
from .units import Bool, Notional, Price, Ratio, Volume

BROKER_OUTPUTS = engine_py.BROKER_OUTPUTS
BROKER_TYPES = (Volume, Price, Notional, Notional, Price, Price, Ratio, Notional, Ratio, Bool, Price, Price)
MULTI_OUT["broker"] = len(BROKER_OUTPUTS)
_STATE["broker"] = lambda params: 10  # cash, qty, avg, entry commission, pending side/exit/stop/target, stop, target
EXIT_REASONS = {1.0: "stop", 2.0: "target", 3.0: "exit", 4.0: "reverse"}
OHLC = ("open", "high", "low", "close")


# --- what a strategy returns --------------------------------------------------
@dataclass(frozen=True)
class FromEntry:
    """A bracket level relative to the fill price: ``fill * (1 + side * r)``."""
    r: object


def from_entry(r) -> FromEntry:
    """A stop or target relative to the entry fill, signed by side: for a long,
    ``from_entry(-0.02)`` is 2% below the fill, ``from_entry(0.03)`` 3% above;
    for a short the signs flip, so the same rule works both ways."""
    return FromEntry(r)


class Orders:
    """Order requests, read at each bar's close and acted on from the next bar.

    entry
        +1 (be long), -1 (be short), 0 or NaN (nothing). Fills at the next open.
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
    """

    def __init__(self, entry, *, exit=None, stop=None, target=None, when_in_position="ignore", frozen=False):
        self.entry, self.exit, self.stop, self.target = entry, exit, stop, target
        self.when_in_position, self.frozen = when_in_position, frozen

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
    per unit, plus ``commission_per_order``."""
    commission_pct: float = 0.0
    commission_per_unit: float = 0.0
    commission_per_order: float = 0.0
    slippage: float = 0.0
    half_spread: float = 0.0


# --- the strategy -------------------------------------------------------------------
def _diag(msg, loc, label, hints):
    return Diagnostic("W0405", msg, loc, label, hints)


class Strategy(Signal):
    """A compiled strategy. ``.backtest(...)`` returns a ``Result``; ``.live()``
    gives per-bar intents and expected fills."""

    ENTRY_INPUT = "_entry"

    def __init__(self, fn, name=None, *, fills="tradingview", size=None, costs=None, capital=10_000.0,
                 _entries_from_data=False):
        self._entries_from_data = _entries_from_data
        if fills != "tradingview":
            raise ValueError(f"unknown fill model {fills!r}; only 'tradingview' exists so far")
        self.fills = fills
        self.size = size if size is not None else units(1)
        if not isinstance(self.size, Size):
            raise TypeError("size must be units(n), contracts(n, point_value=), notional(x), "
                            "percent_of_equity(p) or risk(amount)")
        self.costs = costs if costs is not None else Costs()
        self.capital = float(capital)
        super().__init__(fn, name)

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
        for n, a in zip(OHLC, ohlc):
            if a.ty != Price:
                report(_diag(f"input `{n}` must be a `Price`, not `{a.ty.name}`", None, "wrong unit", []))
                return None
        out = self.fn(*args)
        if not isinstance(out, Orders):
            report(_diag(f"strategy `{self.name}` must return `Orders(...)`, not `{type(out).__name__}`", None,
                         "not Orders", ["return Orders(entry=..., stop=..., target=...)"]))
            return None
        if given is not None:
            out = Orders(given, exit=out.exit, stop=out.stop, target=out.target,
                         when_in_position=out.when_in_position, frozen=out.frozen)
        return self._broker(ohlc, out)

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

    def _level(self, v, what):
        """(mode, series): 0 none, 1 absolute price, 2 relative to the fill."""
        if v is None:
            return 0.0, Expr("const", (), (math.nan,), Price, None)
        if isinstance(v, FromEntry):
            return 2.0, self._series(v.r, f"from_entry() in `{what}`", Ratio, math.nan)
        return 1.0, self._series(v, what, Price, math.nan)

    def _broker(self, ohlc, o: Orders):
        policy = {"ignore": 0.0, "reverse": 1.0}.get(o.when_in_position)
        if policy is None:
            report(_diag(f"unknown when_in_position={o.when_in_position!r}", None, "policy",
                         ['use "ignore" or "reverse"']))
            return None
        entry = self._series(o.entry, "entry", Ratio, 0.0)
        exit_ = self._series(o.exit, "exit", Bool, 0.0)
        stop_mode, stop = self._level(o.stop, "stop")
        target_mode, target = self._level(o.target, "target")
        if any(x is None for x in (entry, exit_, stop, target)):
            return None
        if self.size.mode == 3.0 and stop_mode == 0.0:
            report(_diag("risk() sizing needs a stop", None, "no stop", ["add `stop=` to the Orders"]))
            return None
        c, s = self.costs, self.size
        params = (policy, s.mode, s.value, s.point_value, self.capital, c.slippage + c.half_spread,
                  c.commission_pct / 100.0, c.commission_per_unit, c.commission_per_order,
                  stop_mode, target_mode, 1.0 if o.frozen else 0.0)
        node = Expr("broker", (*ohlc, entry, exit_, stop, target), params, BROKER_TYPES[0], None)
        node.out_types = BROKER_TYPES
        outs = [node] + [Expr("slot", (node,), (float(j),), ty, None) for j, ty in enumerate(BROKER_TYPES) if j]
        return dict(zip(BROKER_OUTPUTS, outs))

    def _signature(self):
        inputs, _ret, diags, where = super()._signature()
        if self._entries_from_data:
            inputs = inputs + [(self.ENTRY_INPUT, Ratio)]
        return inputs, None, diags, where  # the return annotation is `Orders`

    def with_entries(self) -> "Strategy":
        """The same strategy (exits, levels, sizing, costs) with its entries
        replaced by an extra input column, ``_entry`` (+1, -1, 0). Used by
        ``weir.research.random_entry_control``."""
        return Strategy(self.fn, f"{self.name}_entries", fills=self.fills, size=self.size, costs=self.costs,
                        capital=self.capital, _entries_from_data=True)

    def _trace(self, args, ret_ty, where):
        out, diags = super()._trace(args, ret_ty, where)
        if out is None and not diags:  # _run_fn reported nothing but failed: should not happen
            diags.append(_diag(f"strategy `{self.name}` could not be compiled", None, "", []))
        return out, diags

    def __call__(self, *args):
        raise TypeError(f"`{self.name}` is a strategy; use `{self.name}.backtest(data)` or `{self.name}.live()`")

    def backtest(self, data=None, *, engine: str | None = None, **cols) -> "Result":
        """Run over full history. Returns a ``Result``."""
        arrays, index = self._columns(data, cols)
        bars = self._shape(self._program(_engine(engine)).batch(arrays), index)
        return Result(bars, self)

    def live(self, *, engine: str | None = None) -> "LiveStrategy":
        return LiveStrategy(self, self._program(_engine(engine)).stream())

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir strategy {self.name}({ins}), {len(self.ir.nodes)} nodes>"


def strategy(fn=None, *, name=None, fills="tradingview", size=None, costs=None, capital=10_000.0):
    """Compile a function returning ``Orders`` into a strategy.

    ``size``: ``units(n)`` (default 1), ``contracts(n, point_value=)``,
    ``notional(x)``, ``percent_of_equity(p)`` or ``risk(amount)``.
    ``costs``: a ``Costs``. ``capital``: starting cash."""
    def build(f):
        try:
            return Strategy(f, name, fills=fills, size=size, costs=costs, capital=capital)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn)


# --- results ----------------------------------------------------------------------
def trades_from_bars(bars) -> tuple:
    """(trades, open_trade), derived from the broker's per-bar columns. A trade still
    open at the end is left out (``Result.open_trade`` has it)."""
    import pandas as pd

    rows, cur = [], None
    entry_px, exit_px = bars["entry_price"].to_numpy(), bars["exit_price"].to_numpy()
    pos, reason, pnl = bars["position"].to_numpy(), bars["exit_reason"].to_numpy(), bars["trade_pnl"].to_numpy()
    for t in range(len(bars)):
        if not math.isnan(exit_px[t]) and cur is not None:  # an exit comes first (a reversal does both)
            cur.update(exit_bar=t, exit_price=exit_px[t], reason=EXIT_REASONS.get(reason[t], "?"), pnl=pnl[t])
            rows.append(cur)
            cur = None
        if not math.isnan(entry_px[t]):
            cur = {"entry_bar": t, "side": 1 if pos[t] > 0 else -1, "qty": abs(pos[t]), "entry_price": entry_px[t]}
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
    bar), and the fills the backtest makes on this bar."""
    values: dict
    intents: list
    expected_fills: list

    def __getitem__(self, k):
        return self.values[k]


def intents(v: dict) -> list:
    """Orders to have working at the broker from the next bar, from one bar's columns."""
    out = []
    if v["next_entry"] != 0.0:
        out.append({"type": "market", "side": int(v["next_entry"]), "reason": "entry"})
    elif v["next_exit"] == 1.0:
        out.append({"type": "market", "side": -1 if v["position"] > 0 else 1, "reason": "exit"})
    elif v["position"] != 0.0:
        side = -1 if v["position"] > 0 else 1
        for kind in ("stop", "target"):
            if not math.isnan(v[kind]):
                out.append({"type": "stop" if kind == "stop" else "limit", "side": side, "price": v[kind],
                            "qty": abs(v["position"]), "reason": kind})
    return out


def fills(v: dict) -> list:
    """The fills on this bar, as the backtest makes them."""
    out = []
    if not math.isnan(v["exit_price"]):
        out.append({"kind": EXIT_REASONS.get(v["exit_reason"], "?"), "price": v["exit_price"], "pnl": v["trade_pnl"]})
    if not math.isnan(v["entry_price"]):
        out.append({"kind": "entry", "price": v["entry_price"], "qty": v["position"]})
    return out


class LiveStrategy(LiveSignal):
    def update(self, *values, **named) -> Step:
        """Feed one finished bar; returns a ``Step``."""
        v = super().update(*values, **named)
        return Step(v, intents(v), fills(v))

    def warmup(self, data=None, **cols) -> Result:
        """Feed history bar by bar; returns the same ``Result`` a backtest would."""
        arrays, index = self.signal._columns(data, cols)
        self._check_history(arrays)
        return Result(self.signal._shape(self._stream.feed(arrays), index), self.signal)
