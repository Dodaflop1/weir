"""The portfolio broker (design 0015): target weights per instrument, one
shared cash account.

    from weir import portfolio, Weights, Costs, Price, Time, cs_rank, cs_sum, lag, log, where, weekday

    @portfolio(capital=100_000.0, costs=Costs(commission_pct=0.1))
    def top_quintile(t: Time, open: Price, close: Price) -> Weights:
        mom = log(lag(close, 1) / lag(close, 8))
        top = where(cs_rank(mom, pct=True) > 0.8, 1.0, 0.0)
        return Weights(top / cs_sum(top), rebalance=weekday(t, "UTC") == 0)

    res = top_quintile.backtest(panel)    # PortfolioResult: .equity, .weights, .fills, .turnover, .stats()

A portfolio is a signal whose function returns ``Weights``: a signed fraction
of the account's equity per instrument. At each rebalancing close the broker
works out the orders that bring the (drifted) holdings back to the targets,
after costs, and fills them at the next open (or, as a deliberately optimistic
baseline, at the same close). The broker is one cross-lane node of the
program (``portfolio``); ``engine_py.Portfolio`` is its specification.

Phases 1 to 4 of design 0015: the Python reference engine and the Rust
engine (``engine/src/portfolio.rs``), bit for bit; ``engine="auto"`` runs
portfolios in Rust, ``save()`` writes them as IR 9 (IR 11 on a tick grid),
and ``live(universe=...)`` runs them live (``weir.live.LivePortfolio``:
intents, expected fills, delisting closes, snapshots). Phase 3 (D8): whole
lots (``Weights(lot=...)``), a minimum order (``min_notional=``) and open and
close on a tick grid (``Price(tick=...)``).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import inspect
import math
import sys
import warnings
from typing import NamedTuple

import numpy as np

from . import checks, engine_py, frames, ledger, orders, panel
from .compiler import _STATE, MULTI_OUT, PORTFOLIO_OP, Signal, _ast_loc, _engine
from .diagnostics import Diagnostic, WeirError, WeirWarning
from .expr import Expr, report
from .orders import Costs, _adverse_cost, _percent_costs, delist_flags
from .relative import Tables, extend, from_opening, stats
from .units import Bool, Notional, Price, Ratio, Time, Volume

OUTPUTS = engine_py.PORTFOLIO_OUTPUTS
LANE_OUTPUTS = engine_py.PORTFOLIO_LANE_OUTPUTS
_TYPES = {"units": Volume, "mark": Price, "weight": Ratio, "target": Ratio, "order": Volume, "fill_qty": Volume,
          "fill_price": Price, "fill_cost": Notional, "fill_reason": Ratio, "delist_qty": Volume,
          "delist_price": Price, "delist_cost": Notional, "missed": Ratio, "equity": Notional, "cash": Notional,
          "gross": Notional, "net": Notional, "turnover": Ratio, "costs": Notional, "borrow": Notional,
          "rebalanced": Bool, "scaled": Ratio, "clipped": Ratio, "shortfalls": Ratio, "stopped": Bool}
TYPES = tuple(_TYPES[n] for n in OUTPUTS)
MULTI_OUT[PORTFOLIO_OP] = len(OUTPUTS)
# account state (cash, last timestamp, flags, totals, counters); each lane adds 5 floats more
_STATE[PORTFOLIO_OP] = lambda params: 11
FILLS = {"tradingview": 0.0, "close": 1.0}
COST_BASIS = {"solve": 0.0, "pre_trade": 1.0}
ABSENT = {"hold": engine_py.HOLD_WHOLE, "last_close": 1.0}


class Weights:
    """What a portfolio returns: the target weight of each instrument.

    w
        A ``Ratio`` series: a signed fraction of the account's equity. NaN
        means 0 (flat). Composes with ``cs_*`` ops, e.g. ``top / cs_sum(top)``.
    rebalance
        A ``Bool`` series (default: every bar). The portfolio trades to the
        targets at a close where it is true in any present instrument;
        between rebalances it holds its units and the weights drift.
    lot
        The lot size (design 0015, D8): a positive number, or a ``Volume``
        series (per instrument, e.g. an input column). Every target position
        is rounded toward zero to a whole number of lots, the lot read as an
        exact decimal (``0.001`` is 1/1000), so a long buys less and sells
        more and never spends cash it doesn't have. ``None`` or ``0`` (the
        default): fractional units. In a series, NaN or 0 is fractional on
        that row; a value that isn't a positive decimal with at most 15
        places (negative, infinite) gives that instrument no order there,
        counted with the fixed-point overflows (the backtest warns).
    delist
        A ``Bool`` series: more delistings, where the derived ``_delist`` input
        (an instrument's last row in a backtest) is false. Where ``_delist`` is
        true the instrument delists whatever this says, NaN included.
    """

    def __init__(self, w, *, rebalance=True, lot=None, delist=None):
        self.w, self.rebalance, self.lot, self.delist = w, rebalance, lot, delist

    def __repr__(self) -> str:
        return "Weights(...)"


def _diag(msg, loc, label, hints):
    return Diagnostic("W0405", msg, loc, label, hints)


def _choice(name, value, options) -> float:
    if value not in options:
        raise ValueError(f"{name}={value!r}: use one of {', '.join(repr(o) for o in options)}")
    return options[value]


def _number(name, value, *, low, low_ok=True, high=None) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, not {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v) or (v < low if low_ok else v <= low) or (
            high is not None and v >= high):
        bound = f"{'at least' if low_ok else 'above'} {low:g}" + (f" and below {high:g}" if high is not None else "")
        raise ValueError(f"{name} must be a finite number {bound}, not {value!r}")
    return v


class Portfolio(Signal):
    """A compiled portfolio. ``.backtest(panel)`` returns a ``PortfolioResult``.

    ``fn``, ``event_inputs``, ``output_type`` and the upper-case constants are private."""

    _decorator = "@portfolio"  # how W0220 names the opt-in
    _fills_bars = True  # design 0028: W0930-W0933 on the open and close it fills on (and high, low if read)
    DELIST_INPUT = "_delist"
    TIME_INPUT = "_t"

    @property
    def _EXPOSED(self) -> tuple:
        """Design 0020, W0217: the units held, and the order waiting for the next open, sized at the close in the
        shares before a split or roll that takes effect on that bar (with ``fills="close"`` the order fills at
        its own close, so nothing waits)."""
        return ("units",) if self.fills == "close" else ("units", "order")

    def __init__(self, fn, name=None, *, capital=100_000.0, costs=None, fills="tradingview", long_only=True,
                 max_gross=1.0, cash_buffer=0.01, borrow_pct=0.0, min_notional=0.0, cost_basis="solve",
                 absent="hold", annotation_locals=None, restated=None, splits=False, dividends=None):
        self.capital = _number("capital", capital, low=0.0, low_ok=False)
        if not isinstance(splits, (bool, np.bool_)):
            raise TypeError(f"splits must be True or False, not {splits!r}")
        self.dividends = orders.checked_dividends(dividends)
        # design 0020, phase 3: each lane reads `_split` (flag bit 1); one paid dividends is given the same table
        self.splits = bool(splits) or self.dividends is not None
        self.costs = costs if costs is not None else Costs()
        if not isinstance(self.costs, Costs):
            raise TypeError("costs must be a weir.Costs(...)")
        self.fills = fills
        self._fills = _choice("fills", fills, FILLS)
        if not isinstance(long_only, bool):
            raise ValueError(f"long_only must be True or False, not {long_only!r}")
        self.long_only = long_only
        self.max_gross = _number("max_gross", max_gross, low=0.0, low_ok=False)
        self.cash_buffer = _number("cash_buffer", cash_buffer, low=0.0, high=1.0)
        self.borrow_pct = _number("borrow_pct", borrow_pct, low=0.0)
        self.min_notional = _number("min_notional", min_notional, low=0.0)
        self.cost_basis = cost_basis
        self._cost_basis = _choice("cost_basis", cost_basis, COST_BASIS)
        self.absent = absent
        self._absent = _choice("absent", absent, ABSENT)
        self._time_name = None  # the Time input the borrow accrues on
        super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated)
        if self.ir.adjusted and not self.splits:
            # design 0020, phase 3 (D10): a portfolio that adjusts prices always gets `actions=`, so it rescales its
            # lanes across the splits in them (flag bit 1)
            self.splits = True
            super().__init__(fn, name, annotation_locals=annotation_locals, restated=restated)

    # --- compilation ------------------------------------------------------------------
    def _signature(self, annotation_locals=None):
        inputs, _ret, diags, where = super()._signature(annotation_locals)
        inputs = inputs + [(self.DELIST_INPUT, Bool)]
        if self.borrow_pct > 0.0:
            own = [n for n, ty in inputs if ty is not None and ty.is_time]
            if own:
                self._time_name = own[0]
            else:  # the borrow needs the clock: the panel's timestamps, or a frame's DatetimeIndex
                inputs = inputs + [(self.TIME_INPUT, Time)]
                self._time_name = self.TIME_INPUT
        if self.splits:
            orders.check_split_of(self.name, inputs)
            inputs = inputs + [(self.SPLIT_INPUT, Ratio)]  # last: `_run_fn` takes it first
        if self.dividends is not None:
            orders.check_cash_of(self.name, inputs)
            inputs = inputs + [(self.CASH_INPUT, Price)]  # and with dividends, this one
        self._where = where
        return inputs, None, diags, where  # the return annotation is `Weights`

    def _input_loc(self, name):
        fnode, start, indent, filename = self._where
        if fnode is not None:
            for arg in fnode.args.args:
                if arg.arg == name:
                    return _ast_loc(arg.annotation or arg, start, indent, filename)
        return None

    def _run_fn(self, args):
        names = list(inspect.signature(self.fn).parameters)
        split = cash = None
        if self.dividends is not None:
            args, cash = args[:-1], args[-1]
        if self.splits:
            args, split = args[:-1], args[-1]
        hidden = args[len(names):]
        args = args[:len(names)]
        delist = hidden[0]
        missing = [n for n in ("open", "close") if n not in names]
        if missing:
            report(_diag(f"portfolio `{self.name}` needs `open` and `close` inputs (missing {', '.join(missing)})",
                         None, "missing inputs",
                         ["orders are decided at a close and fill at the next open (or at the close with "
                          "fills=\"close\")"]))
            return None
        by_name = dict(zip(names, args))
        price = by_name["open"].ty
        for n in ("open", "close"):
            ty = by_name[n].ty
            if ty != Price and ty.tick is None:
                report(_diag(f"input `{n}` must be a `Price`, not `{ty.name}`", self._input_loc(n), "wrong unit",
                             []))
                return None
            if ty != price:
                report(_diag(f"input `{n}` is `{ty.name}` but `open` is `{price.name}`", self._input_loc(n),
                             "different price types", ["give open and close the same price annotation"]))
                return None
        # on a tick grid, slippage and half spread are whole ticks (design 0015, D8; 0002 §4.3)
        loc = self._input_loc("open")
        costs_loc = lambda: self._arg_loc("costs")  # noqa: E731 (LUC-150: W0245 and W0247 at the `costs=` given)
        if self.costs._over_time() or self.costs.max_age is not None:  # design 0039, D11: W0247 until phase 4
            report(Diagnostic("W0247", "costs as series or timetables (and `max_age=`) aren't supported on a "
                                       "`@portfolio` yet", costs_loc(), "costs",
                              ["the portfolio broker gets them in a later phase (design 0039, D11); give its "
                               "slippage and half spread as numbers for now"]))
            return None
        if _percent_costs(self.costs, costs_loc, self._decorator) is None:  # design 0039, D11: W0247 until phase 4
            return None
        costs = _adverse_cost(self.costs, price.tick, loc)
        if costs is None:
            return None
        adv = costs[0]
        t = by_name.get(self._time_name) if self._time_name in by_name else (
            hidden[1] if self._time_name == self.TIME_INPUT else None)
        out = self.fn(*args)
        if not isinstance(out, Weights):
            report(_diag(f"portfolio `{self.name}` must return `Weights(...)`, not `{type(out).__name__}`", None,
                         "not Weights", ["return Weights(w, rebalance=...), with `w` a ratio per instrument"]))
            return None
        return self._node(by_name["open"], by_name["close"], out, delist, t, price, adv, split, cash)

    def _series(self, v, what, ty, default):
        if v is None:
            return Expr("const", (), (default,), ty, None)
        if isinstance(v, bool):
            return Expr("const", (), (1.0 if v else 0.0,), Bool, None) if ty == Bool else None
        if isinstance(v, (int, float)) and ty != Bool:
            return Expr("const", (), (float(v),), ty, None)
        if not isinstance(v, Expr):
            report(_diag(f"`{what}` of Weights must be a series, not `{type(v).__name__}`", None, what, []))
            return None
        if v.ty.is_error:
            return None
        if v.ty != ty:
            hint = {"w": ["a weight is a fraction of the account's equity, a `Ratio`: divide a price or a notional "
                          "by a reference in the same unit, e.g. `x / cs_sum(x)`"],
                    "rebalance": ["use a condition, e.g. `weekday(t, \"UTC\") == 0`"],
                    "delist": ["use a condition"]}[what]
            report(Diagnostic("W0403", f"`{what}` of Weights must be {ty.name}, but is {v.ty.name}", v.loc,
                              f"this is {v.ty.name}", hint))
            return None
        return v

    def _lot(self, lot):
        """The lot slot: a constant NaN for fractional units (``None`` or 0; the
        IR phase 2 wrote), a checked constant, or a ``Volume`` series."""
        if lot is None or (isinstance(lot, (int, float)) and not isinstance(lot, bool) and lot == 0):
            return Expr("const", (), (math.nan,), Volume, None)
        if isinstance(lot, (int, float)) and not isinstance(lot, bool):
            if engine_py.lot_scale(float(lot)) is None:
                report(_diag(f"lot={lot!r} is not a positive decimal with at most {engine_py.LOT_DECIMALS} places",
                             None, "lot", ["give the exchange's lot size, e.g. `lot=0.001`, or 0 for fractional "
                                           "units"]))
                return None
            return Expr("const", (), (float(lot),), Volume, None)
        if not isinstance(lot, Expr):
            report(_diag(f"`lot` of Weights must be a number or a `Volume` series, not `{type(lot).__name__}`",
                         None, "lot", []))
            return None
        if lot.ty.is_error:
            return None
        if lot.ty != Volume:
            report(Diagnostic("W0403", f"`lot` of Weights must be volume, but is {lot.ty.name}", lot.loc,
                              f"this is {lot.ty.name}", ["a lot is a number of units: annotate the input `Volume`"]))
            return None
        return lot

    def _node(self, open_, close, wts: Weights, delist, t, price=Price, adv=0.0, split=None, cash=None):
        w = self._series(wts.w, "w", Ratio, math.nan)
        reb = self._series(wts.rebalance, "rebalance", Bool, 1.0)
        lot = self._lot(wts.lot)
        if lot is None:
            return None
        if wts.delist is not None:
            extra = self._series(wts.delist, "delist", Bool, 0.0)
            if extra is None:
                return None
            # the instrument's own delisting wins over the strategy's flag, NaN included (LUC-64)
            delist = orders.delisting_wins(delist, extra)
        if w is None or reb is None:
            return None
        t = t if t is not None else Expr("const", (), (math.nan,), Time, None)
        c = self.costs
        params = (self.capital, self._fills, adv, c.commission_pct / 100.0,
                  c.commission_per_unit, c.commission_per_order, 1.0 if self.long_only else 0.0, self.max_gross,
                  self.cash_buffer, self.borrow_pct / 100.0, self.min_notional, self._cost_basis, self._absent)
        if price.tick is not None:  # IR 11: mark, fill_price and delist_price are tick counts, converted at the outputs
            params += (price.tick.numerator, price.tick.denominator)
        extra = ()
        if split is not None:  # design 0020, phase 3: the tick pair (0 0 off a grid), the flag word, then `_split`
            if price.tick is None:
                params += (0, 0)
            params += (engine_py.FLAG_SPLIT | (engine_py.FLAG_DIVIDEND if cash is not None else 0),)
            extra = (split,) if cash is None else (split, cash)  # phase 4: then `_cash`
        types = tuple(price if ty == Price else ty for ty in TYPES)
        node = Expr(PORTFOLIO_OP, (open_, close, w, reb, delist, lot, t, *extra), params, types[0], None)
        node.out_types = types
        outs = [node] + [Expr("slot", (node,), (float(j),), ty, None) for j, ty in enumerate(types) if j]
        return dict(zip(OUTPUTS, outs))

    def _trace(self, args, ret_ty, where):
        out, diags = super()._trace(args, ret_ty, where)
        if out is None and not diags:
            diags.append(_diag(f"portfolio `{self.name}` could not be compiled", None, "", []))
        return out, diags

    def __call__(self, *args):
        raise TypeError(f"`{self.name}` is a portfolio; use `{self.name}.backtest(data)`")

    # --- running -------------------------------------------------------------------------
    def _panel_defaults(self, long, g) -> None:
        """The delisting flags, unless given: an instrument whose last row comes
        before the panel's last timestamp delists on that row (design 0004, §10).
        With splits, each instrument's ``_split`` (and, with dividends, ``_cash``) from ``actions=`` (design 0020),
        unless given."""
        orders.split_defaults(self, long, g)
        if self.DELIST_INPUT not in long.src:
            long.src[self.DELIST_INPUT] = delist_flags(g)

    # --- design 0020, phase 3: each lane's `_split` (``orders.split_single`` and friends) -----------------------
    SPLIT_INPUT, CASH_INPUT = orders.SPLIT_INPUT, orders.CASH_INPUT
    _split_table = None

    def _bar_cols(self, cols) -> dict:
        return super()._bar_cols(orders.split_bar_cols(self, cols))

    def _prepare_single(self, data, cols):
        cols = orders.split_single(self, data, cols)
        layout = super()._prepare_single(data, cols)
        orders.check_split(self, layout)
        return layout

    def _prepare_panel(self, kind, data, cols, warn_level: int = 4):
        cols = orders.split_panel(self, data, cols)
        try:
            layout = super()._prepare_panel(kind, data, cols, warn_level)
        finally:
            self._split_table = None
        orders.check_split(self, layout)
        return layout

    def _split_inputs(self, columns) -> dict:
        """What a ``PortfolioResult`` reads of a run's inputs (``columns``: name -> values, in its rows' order): each
        row's split and open, for a portfolio that splits, and its dividend, for one paid them; nothing for any
        other."""
        if not self.splits:
            return {}
        out = {"split": np.asarray(columns[self.SPLIT_INPUT], dtype=float),
               "open_": np.asarray(columns["open"], dtype=float)}
        if self.dividends is not None:
            out["dividend"] = np.asarray(columns[self.CASH_INPUT], dtype=float)
        return out

    def _split_inputs_single(self, layout) -> dict:
        """``_split_inputs`` of one instrument's layout, whose ticked open is in tick counts (a panel's long table
        has prices)."""
        out = self._split_inputs(dict(zip([n for n, _ in self.inputs], layout.arrays)))
        tick = dict(self.inputs)["open"].tick
        if out and tick is not None:
            out["open_"] = np.array([engine_py.ticks_to_price(x, tick.numerator, tick.denominator)
                                     for x in out["open_"]], dtype=float)
        return out

    def _absent_fills(self) -> list | None:
        """The list an engine's run puts the fills in that no row shows: with ``absent="last_close"`` an instrument
        trades at its last close on a timestamp it has no row for. ``(grid row, lane, qty, price, cost, reason code)``,
        by row, then lane. None for any other portfolio, which makes none."""
        return [] if self.absent == "last_close" else None

    @property
    def _lots(self) -> bool:
        """Whether orders are in whole lots (``Weights(lot=)``), so that a split may leave cash in lieu."""
        node = next(n for n in self.ir.nodes if n.op == PORTFOLIO_OP)
        lot = self.ir.nodes[node.args[5]]
        return not (lot.op == "const" and math.isnan(lot.params[0]))

    def backtest(self, data=None, *, engine: str | None = None, **cols) -> "PortfolioResult":
        """Run over full history. ``data`` is a panel (a long frame indexed by
        (timestamp, instrument), or one wide frame per input, as for signals),
        or one instrument's frame. Returns a ``PortfolioResult``.

        Runtime warnings: W0907 for ``fills="close"`` (every time), and W0904
        (weights scaled to ``max_gross``), W0905 (negative weights clipped in a
        long-only portfolio) and W0906 (buys scaled for a cash shortfall), each
        once with the first timestamp and the count."""
        self._reject_universe(cols)
        if (res := self._chunked_backtest(data, engine, cols)) is not None:
            return res
        if self.fills == "close":
            warnings.warn(f"W0907: `{self.name}` fills at the close its weights read (fills=\"close\"): an "
                          "optimistic baseline no live process can trade; the default fills at the next open",
                          WeirWarning, stacklevel=2)
        data, recorder = ledger.enter(self, data, cols)  # a tracked dataset (design 0027)
        kind = panel.kind(data, self._bar_cols(cols))
        if kind is not None:
            absent = self._absent_fills()
            res, layout = self._run_panel(kind, data, cols, engine, absent)
            import pandas as pd
            long, g = layout.long, layout.g
            bars = pd.DataFrame(res.T, columns=list(self.output_names), index=long.index, copy=False)
            out = PortfolioResult(bars, self, g.t, g.lane, list(g.lanes), long.level0, absent_fills=absent or (),
                                  **self._split_inputs(long.src))
        else:
            out, layout = self._backtest_one(data, cols, engine)
        out._events_later = self._event_rows_later(layout)
        out._warn()
        checks.warn(checks.portfolio_fills(out.bars, layout.cache.get("checks")))  # W0934 (design 0028, D6)
        return ledger.done(recorder, out)

    def _read(self, data, cols):
        """One instrument never delists, unless the data says so."""
        if self.DELIST_INPUT not in cols and not _has(data, self.DELIST_INPUT):
            cols = {**cols, self.DELIST_INPUT: np.zeros(_length(data, cols))}
        return super()._read(data, cols)

    def _backtest_one(self, data, cols, engine) -> tuple:
        """One instrument: ``(PortfolioResult, layout)``."""
        import pandas as pd
        eng = _engine(engine, self.ir)
        layout = self._prepare_single(data, cols)
        out = self._run(layout, eng)
        self._data_warnings(layout)
        self._adjust_warnings(layout, out)
        T = out.shape[1]
        index = layout.index
        times = index if index is not None and not isinstance(index, frames.Native) else pd.RangeIndex(T)
        bars = pd.DataFrame(out.T, columns=list(self.output_names),
                            index=pd.MultiIndex.from_arrays([times, [self.name] * T]), copy=False)
        return PortfolioResult(bars, self, np.arange(T), np.zeros(T, dtype=np.int64), [self.name], times,
                               **self._split_inputs_single(layout)), layout

    def live(self, *, universe=None, engine: str | None = None, clock=None):
        """Run live on many instruments (design 0015, D13): ``update(t,
        {instrument: bar})`` takes one cross-section of finished bars and
        returns a ``PortfolioStep`` with the intents to send for the next
        open, the fills the backtest expects for the previous step's, and the
        delisting closes. ``backtest(live.log)`` reproduces every step bit for
        bit. See :class:`weir.live.LivePortfolio`.

        Refused with a ``ValueError``: ``fills="close"`` (it fills at the
        close its weights read, which no live process can) and
        ``absent="last_close"`` (it trades an instrument with no bar at its
        stale close). Both are backtest-only parity switches.

        ``clock`` (design 0023, D3): for a signal with an event input, a
        function returning the time now (seconds since the epoch, as
        ``time.time``, the default, or a datetime); an ``update(t)`` it says
        came before the row's end warns W0919, once."""
        if self.fills == "close":
            raise ValueError(f"`{self.name}` has fills=\"close\": it fills at the same close its weights read, which "
                             "no live process can do; live() needs fills=\"tradingview\" (decided at the close, "
                             "filled at the next open)")
        if self.absent == "last_close":
            raise ValueError(f"`{self.name}` has absent=\"last_close\": it trades an instrument with no bar at its "
                             "last close, a stale price no live process can trade at; live() needs absent=\"hold\"")
        if universe is None:
            raise ValueError(f"`{self.name}` is a portfolio: live() needs `universe=[...]`, the instruments it may "
                             f"trade (one instrument: universe=[\"{self.name}\"])")
        program = self._program(_engine(engine, self.ir))
        from .live import LivePortfolio
        return LivePortfolio(self, program.panel_stream(), universe, clock)

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir portfolio {self.name}({ins}), {len(self.ir.nodes)} nodes>"


def portfolio(fn=None, *, name=None, capital=100_000.0, costs=None, fills="tradingview", long_only=True,
              max_gross=1.0, cash_buffer=0.01, borrow_pct=0.0, min_notional=0.0, cost_basis="solve",
              absent="hold", restated=None, splits=False, dividends=None):
    """Compile a function returning ``Weights`` into a portfolio (design 0015).

    ``capital``: starting cash. ``costs``: 0014's ``Costs`` (commission,
    slippage, half spread) on every fill.
    ``fills``: ``"tradingview"`` (default): decided at the close, filled at
    the next open; ``"close"``: filled at the decision's own close, an
    optimistic baseline (W0907).
    ``long_only`` (default True): a cash account; negative weights are
    clipped to 0 (W0905). ``max_gross`` (default 1): the cap on the sum of
    absolute weights; above it every weight of that rebalance is scaled down
    by one factor (W0904). ``cash_buffer`` (default 0.01): every weight is
    multiplied by ``1 - cash_buffer``, so that share of equity stays in cash
    for the move from the decision's close to the fill's open.
    ``borrow_pct``: interest per year on short notional and negative cash.
    ``restated="allow"``: the weights may read a ``vintage="restated"`` event
    table (design 0023, D6), for research only: results are marked and
    ``save()`` refuses it (W0221).

    ``cost_basis``: ``"solve"`` (default): orders are sized from the equity
    left after this rebalance's own costs; ``"pre_trade"``: the costs are
    estimated on the pre-trade equity (the crypto study's rule).
    ``absent``: ``"hold"`` (default): an instrument with no bar at a
    decision or fill doesn't trade. A holding of it is kept, and the others
    are sized on the whole account; together they get at most ``max_gross``
    less the size of what is kept, and a target of 0 closes unless
    ``min_notional`` skips it (LUC-176). At a rebalance where a price in use
    is 0 or below, the kept holding's value comes off the account first, as
    before. ``"last_close"``: it trades at its last
    close, as a forward-filled frame does (backtests only). Such a fill is
    in the result's ``fills`` and trades, though ``bars`` has no row for it.
    ``min_notional`` (default 0): an order whose notional at the decision's
    close is below it is skipped, and the instrument keeps its units; the
    forced closes (a delisting, a liquidation) always trade. With
    ``Weights(lot=...)`` it is checked after the rounding to lots. Open and
    close may be on a tick grid (``Price(tick=...)``, both the same): fills are
    on the grid, ``Costs(slippage_ticks=, half_spread_ticks=)`` are whole
    ticks, and money follows design 0002 §4.4.

    ``splits=True`` (design 0020, phase 3): each instrument's units and its
    waiting order are multiplied by ``q`` on the bar where a split of ``q``
    new shares per old takes effect, and its last close divided by it; with
    ``Weights(lot=)`` both are rounded toward zero to whole lots and the
    remainder is paid in cash at the bar's open (cash in lieu). The bar's
    ``q`` is the input ``_split``, read or derived as for ``@strategy``. A
    portfolio that uses ``adjusted()`` always has it.

    ``dividends="cash"`` (design 0020, phase 4): on the bar of a dividend's
    ex-date, before the open's fills, each instrument's units (after a split
    on the bar) are paid the dividend per share in cash, a short paying it.
    The bar's dividend is the input ``_cash``, read or derived as for
    ``@strategy``. It turns ``splits=True`` on. Without it (the default),
    dividends pay nothing."""
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Portfolio(f, name, capital=capital, costs=costs, fills=fills, long_only=long_only,
                             max_gross=max_gross, cash_buffer=cash_buffer, borrow_pct=borrow_pct,
                             min_notional=min_notional, cost_basis=cost_basis, absent=absent,
                             annotation_locals=annotation_locals, restated=restated, splits=splits, dividends=dividends)
        except WeirError as e:
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)


def snapshot_state(data: bytes, lanes: int) -> dict:
    """The portfolio's state in a live panel's snapshot (design 0015 §12): the
    last portfolio node's bytes, just before the checksum, for a stream of
    ``lanes`` lanes. Returns ``units``, ``mark`` and ``pending`` per lane (lists), and
    the ``stopped`` and ``liquidating`` flags. The snapshot is read as
    written, so check it (``load_state``) before calling this. The layout is
    ``engine_py.Portfolio.save``'s (and Rust's ``Portfolio::save``, the same
    bytes); ``tests/test_portfolio_live.py`` ties the two together."""
    import struct
    size = 8 + 40 * lanes + 32 + 2 + 24
    end = len(data) - 8  # the checksum
    start = end - size
    flags = start + 8 + 40 * lanes + 32
    if start < 0 or struct.unpack_from("<Q", data, start)[0] != lanes or data[flags] > 1 or data[flags + 1] > 1:
        raise ValueError("not a live portfolio's snapshot: the portfolio's state isn't at its end")
    per = [struct.unpack_from("<5d", data, start + 8 + 40 * j) for j in range(lanes)]
    return {"units": [p[0] for p in per], "mark": [p[1] for p in per], "pending": [p[2] for p in per],
            "stopped": data[flags] == 1, "liquidating": data[flags + 1] == 1}


def opening_equity(pf, data: bytes) -> float:
    """The account's equity in a live portfolio's snapshot ``data``."""
    stream = pf._program(None).restore_panel(data)
    return stream._portfolios[max(stream._portfolios)]._account()


def _has(data, name) -> bool:
    if isinstance(data, dict):
        return name in data
    names = getattr(data, "column_names", None) or getattr(data, "columns", None)
    return names is not None and name in list(names)


def _length(data, cols) -> int:
    from .orders import _length as length
    return length(data, cols)


# --- results -------------------------------------------------------------------------------
class Split(NamedTuple):
    """An instrument's split on one bar, for ``Episodes.step``: ``q`` new shares per old. With ``Weights(lot=)`` the
    engine rounds the holding to whole lots and pays the remainder in cash (design 0020, §6.3), which no output
    reports: ``units``, the bar's ``units`` output (held after all its fills), says what was left, and ``price`` is
    what the remainder was paid at: the bar's open or, without one, the last ``mark`` before the bar over ``q``.
    Without a lot, leave both out."""
    instrument: object
    q: float
    units: float | None = None
    price: float = math.nan


class Episodes:
    """A portfolio's trades, from leaving flat to returning to flat, one cross-section at a time: what
    ``PortfolioResult.trades`` and ``open_trades`` are made of.

    ``open``: the episodes still open, by instrument: ``entry_time``, ``side``, ``entry_price``, ``units`` (held
    now), ``pnl`` (cash in minus cash out so far, costs included), ``n_fills`` and ``split_ratio`` (the product of
    the splits held across so far, as in a strategy's trades), and once it was paid one, ``dividends`` (those in ``pnl``,
    below 0 for a short's).

    ``held``: what was held before the first step (instrument -> units). How those positions were entered isn't
    known, so they are no episodes (LUC-171): they are followed in ``carried`` until they end, and are then in
    ``ended``: instrument -> ``exit_time``, ``exit_price`` and ``reason``. A fill that flips one opens an episode."""

    def __init__(self, held=None):
        self.open: dict = {}
        self.carried = {name: self._opened(None, u, math.nan, u) for name, u in (held or {}).items() if u != 0.0}
        self.ended: dict = {}

    @staticmethod
    def _opened(time, q, price, units=0.0) -> dict:
        return {"entry_time": time, "side": 1 if q > 0 else -1, "entry_price": price, "units": units, "pnl": 0.0,
                "n_fills": 0, "split_ratio": 1.0}

    def _held(self, name):
        """The instrument's open episode, or the position it was carried in with, or None."""
        return self.open.get(name) or self.carried.get(name)

    def step(self, time, fills, splits=(), dividends=()) -> list:
        """One cross-section at ``time``: ``splits`` (``Split``), which the engine applies before anything trades,
        then ``dividends``, ``(instrument, cash per share)``, paid on what is held then (design 0020, phase 4), then
        ``fills``, ``(instrument, fill)`` in the order they happened, a fill having ``qty``, ``price``,
        ``cost`` and ``reason``. Returns the episodes that closed, in order: those of ``open`` with
        ``instrument``, ``exit_time``, ``exit_price`` and ``reason``."""
        closed = []
        for s in splits:
            if s.q != 1.0 and self._held(s.instrument) is not None:
                self._split(time, s, [f.qty for name, f in fills if name == s.instrument], closed)
        for name, d in dividends:
            e = self._held(name)
            if e is not None:
                paid = e["units"] * d
                e["pnl"] += paid
                e["dividends"] = e.get("dividends", 0.0) + paid
        for name, f in fills:
            self._fill(time, name, f, closed)
        return closed

    def _close(self, name, closed, **end) -> None:
        if self.carried.pop(name, None) is not None:
            self.ended[name] = end
            return
        closed.append({"instrument": name, **self.open.pop(name), **end})

    def _split(self, time, s, traded, closed) -> None:
        e = self._held(s.instrument)
        u = held = e["units"] * s.q
        e["split_ratio"] *= s.q
        if s.units is not None:
            # back from the bar's last holding through its fills to what the split left; each step is exact but the
            # first fill's, so a holding the split didn't round is recognised by that fill leading on from it
            after = s.units
            for q in traded[:0:-1]:
                after = after - q
            if not traded:
                held = after
            elif u + traded[0] != after:
                held = after - traded[0]
        e["units"] = held
        if held != u:
            e["pnl"] += (u - held) * s.price
        if held == 0.0:  # every share was paid in cash: closed without a fill
            self._close(s.instrument, closed, exit_time=time, exit_price=s.price, reason="cash_in_lieu")

    def _fill(self, time, name, f, closed) -> None:
        """A fill that flips the side closes one episode and opens the next; its quantity and cost are split
        between them in proportion."""
        e = self._held(name)
        q, px, cost = f.qty, f.price, f.cost
        if e is not None and (e["units"] + q == 0.0 or (e["units"] > 0) != (e["units"] + q > 0)):
            close_q = -e["units"]
            part = close_q / q
            e["pnl"] += -close_q * px - cost * part
            e["n_fills"] += 1
            self._close(name, closed, exit_time=time, exit_price=px, reason=f.reason)
            q, cost = q - close_q, cost * (1.0 - part)
            e = None
            if q == 0.0:
                return
        if e is None:
            e = self.open[name] = self._opened(time, q, px)
        e["units"] += q
        e["pnl"] += -q * px - cost
        e["n_fills"] += 1


class PortfolioResult(Tables):
    """A portfolio backtest (design 0015).

    ``bars``: every output per (timestamp, instrument) row, in the input's row
    order: per instrument ``units``, ``mark``, ``weight`` (drifted:
    ``units * mark / equity``), ``target`` (the target weight at a rebalance,
    after the cap, the long-only clip and the cash buffer; NaN between
    rebalances), ``order`` (the order waiting for the next open), the fill of
    this row's order (``fill_qty``, ``fill_price``, ``fill_cost``,
    ``fill_reason``), a delisting's close (``delist_qty``, ``delist_price``,
    ``delist_cost``) and ``missed`` (orders dropped because the instrument
    had no bar to fill on); and the account, the same in every instrument of
    a row: ``equity``, ``cash``, ``gross``, ``net``, ``turnover``, ``costs``,
    ``borrow``, ``rebalanced``, the counters ``scaled``, ``clipped``,
    ``shortfalls``, and ``stopped``.

    ``equity`` / ``cash``: the account per timestamp. ``weights``: the drifted
    weight per (timestamp, instrument). ``fills``: one row per fill, in the
    order they happened. ``turnover``: per rebalance, the traded notional the
    costs were computed on over the equity before it. ``trades``: each
    instrument's closed *episodes*, from leaving flat to returning to flat,
    with their P&L (cash in minus cash out, costs included); ``open_trades``
    the episodes still open. ``carried_in``: for a live ``warmup`` that
    continues an earlier one, the positions it began with, which are in
    neither (``orders.carried_table``). A portfolio that splits (design 0020) gives both a
    ``split_ratio``, as a strategy's trades have: the product of the splits
    the episode was held across. Prices and quantities are in the shares
    trading at each fill, and the cash paid for part of a lot after a split
    is in the P&L; an episode it ends has the reason ``cash_in_lieu``.
    One paid cash dividends gives both their ``dividends`` too, the part
    of the P&L they are.
    ``stats()``: the account's statistics.

    ``split`` and ``open_``: each row's ``_split`` and open, for a portfolio
    that splits (``Portfolio._split_inputs``); ``dividend``: each row's ``_cash``, for one paid dividends, which
    are in the episodes' P&L. ``absent_fills``: the fills in
    instruments without a row (``Portfolio._absent_fills``). ``held``: what a
    live warmup began with, instrument -> (units, mark). ``opening``: what gives its equity then."""

    def __init__(self, bars, pf: Portfolio, t, lane, instruments, level0, split=None, open_=None, absent_fills=(),
                 held=None, opening=None, dividend=None):
        import pandas as pd

        self.portfolio = pf
        self.bars = bars
        self.capital = pf.capital
        self._opening = opening  # what gives the equity a live warmup that continues another began with, or None
        self.instruments = list(instruments)
        t = np.asarray(t, dtype=np.int64)
        lane = np.asarray(lane, dtype=np.int64)
        self._t, self._lane = t, lane
        T = int(t.max()) + 1 if len(t) else 0
        _, first = np.unique(t, return_index=True)  # a long row of each grid row
        level0 = level0 if isinstance(level0, pd.Index) else pd.Index(np.asarray(level0))
        name = bars.index.names[0] if isinstance(bars.index, pd.MultiIndex) else None
        self._times = pd.Index(level0[first], name=name)
        self._first = first
        col = {c: bars[c].to_numpy() for c in ("equity", "cash", "turnover", "rebalanced", "scaled", "clipped",
                                                "shortfalls")}
        self.equity = pd.Series(col["equity"][first], index=self._times, name="equity")
        self.cash = pd.Series(col["cash"][first], index=self._times, name="cash")
        reb = col["rebalanced"][first] == 1.0
        self.turnover = pd.Series(col["turnover"][first][reb], index=self._times[reb], name="turnover")
        self.weights = bars["weight"].rename("weight")
        self.counts = {k: int(col[k][first][-1]) if T else 0 for k in ("scaled", "clipped", "shortfalls")}
        self._first_rows = {}
        for k in ("scaled", "clipped", "shortfalls"):
            series = col[k][first]
            hit = np.flatnonzero(np.diff(np.concatenate([[0.0], series])) > 0)
            self._first_rows[k] = self._times[hit[0]] if len(hit) else None
        self.fills = self._fills(absent_fills)
        self._held = {name: v for name, v in (held or {}).items() if v[0] != 0.0}
        self.trades, self.open_trades, self.carried_in = self._episodes(split, open_, dividend)

    def _fills(self, absent=()):
        """One row per fill, those of ``absent`` (instruments without a row) included, ordered as they happened: by
        timestamp; at the open
        (``fills="tradingview"``) the rebalance or liquidation fills, sells
        before buys, each in lane order, then the delisting closes; at the
        close (``fills="close"``) the delisting closes, then the fills."""
        import pandas as pd

        b = self.bars
        at_close = self.portfolio.fills == "close"
        rows = []
        self._fill_t = np.zeros(0, dtype=np.int64)  # each fill's grid row
        for kind, (q, p, c) in (("order", ("fill_qty", "fill_price", "fill_cost")),
                                ("delist", ("delist_qty", "delist_price", "delist_cost"))):
            qty = b[q].to_numpy()
            r = np.flatnonzero(~np.isnan(qty))
            if not len(r):
                continue
            phase = (0 if kind == "order" else 1) if not at_close else (1 if kind == "order" else 0)
            reason = (np.vectorize(lambda x: engine_py.FILL_REASONS.get(x, "?"), otypes=[object])(
                b["fill_reason"].to_numpy()[r]) if kind == "order" else np.full(len(r), "delist", dtype=object))
            rows.append(pd.DataFrame({
                "_t": self._t[r], "_phase": phase, "_side": np.where(qty[r] < 0, 0, 1), "_lane": self._lane[r],
                "time": b.index.get_level_values(0)[r] if isinstance(b.index, pd.MultiIndex) else r,
                "instrument": panel.labels_array(self.instruments)[self._lane[r]],
                "qty": qty[r], "price": b[p].to_numpy()[r], "cost": b[c].to_numpy()[r], "reason": reason}))
        if len(absent):
            t, lane, qty, price, cost, reason = zip(*absent)
            rows.append(pd.DataFrame({
                "_t": np.array(t, dtype=np.int64), "_phase": 1 if at_close else 0,
                "_side": np.where(np.array(qty) < 0, 0, 1), "_lane": np.array(lane, dtype=np.int64),
                "time": self._times[list(t)], "instrument": panel.labels_array(self.instruments)[list(lane)],
                "qty": qty, "price": price, "cost": cost,
                "reason": np.array([engine_py.FILL_REASONS.get(x, "?") for x in reason], dtype=object)}))
        cols = ["time", "instrument", "qty", "price", "cost", "reason"]
        if not rows:
            when = self._times if isinstance(b.index, pd.MultiIndex) else np.zeros(0, dtype=np.int64)
            none = {"time": when, "instrument": panel.labels_array(self.instruments),  # the types of a table with fills
                    "reason": np.array(["delist"], dtype=object)}
            return pd.DataFrame({c: pd.Series(none.get(c, [0.0])).iloc[:0].reset_index(drop=True) for c in cols})
        df = pd.concat(rows, ignore_index=True)
        # delistings and liquidations: the sell/buy split only orders the fills of one phase
        df = df.sort_values(["_t", "_phase", "_side", "_lane"], kind="stable")
        self._fill_t = df["_t"].to_numpy()
        return df[cols].reset_index(drop=True)

    def _episodes(self, split, open_, dividend=None):
        """Each instrument's episodes (``Episodes``), from the fills in the order they happened and, for a portfolio
        that splits, the splits of what it held, and for one paid dividends, those."""
        import pandas as pd

        book = Episodes({name: units for name, (units, _) in self._held.items()})
        steps: dict = {}  # grid row -> (its splits, its fills, its dividends)
        if split is not None:
            for r in np.flatnonzero(np.asarray(split, dtype=float) != 1.0):
                steps.setdefault(int(self._t[r]), ([], [], []))[0].append(self._split_of(r, split, open_))
        if dividend is not None:
            for r in np.flatnonzero(np.asarray(dividend, dtype=float) != 0.0):
                steps.setdefault(int(self._t[r]), ([], [], []))[2].append(
                    (self.instruments[self._lane[r]], engine_py.dividend_cash(float(dividend[r]))))
        for t, f in zip(self._fill_t.tolist(), self.fills.itertuples(index=False)):
            steps.setdefault(t, ([], [], []))[1].append((f.instrument, f))
        rows = []
        for t in sorted(steps):
            splits, fills, paid = steps[t]
            rows += book.step(fills[0][1].time if fills else self._times[t], fills, splits, paid)
        cols = ["instrument", "entry_time", "exit_time", "side", "entry_price", "exit_price", "reason", "n_fills",
                "pnl"] + (["split_ratio"] if split is not None else []) + (["dividends"] if dividend is not None else [])
        if rows:
            trades = pd.DataFrame([{c: r.get(c, 0.0) if c == "dividends" else r[c] for c in cols} for r in rows])
        else:  # a row that isn't one, cut off again: the types of a table with trades
            when = self._times[0] if len(self._times) else pd.NaT
            none = {"instrument": self.instruments[0] if len(self.instruments) else "", "entry_time": when,
                    "exit_time": when, "side": 1, "reason": "delist", "n_fills": 1}
            trades = pd.DataFrame([{c: none.get(c, 0.0) for c in cols}]).iloc[:0]
        keep = ["entry_time", "side", "entry_price", "units", "pnl", "n_fills"] + cols[9:]
        carried = orders.carried_table([(name, units, book.ended.get(name)) for name, (units, _) in self._held.items()],
                                       times=self._times)
        return trades, {name: {k: e.get(k, 0.0) if k == "dividends" else e[k] for k in keep}
                        for name, e in book.open.items()}, carried

    def _split_of(self, r, split, open_) -> "Split":
        """The split on long row ``r``, as ``Episodes.step`` takes it."""
        name, q = self.instruments[self._lane[r]], engine_py.split_ratio(float(split[r]))
        if not self.portfolio._lots:
            return Split(name, q)
        price = float(open_[r])
        if math.isnan(price):  # no open: the lane's last mark before this bar, in the new shares
            before = np.flatnonzero((self._lane == self._lane[r]) & (self._t < self._t[r]))
            if len(before):
                price = float(self.bars["mark"].iat[before[np.argmax(self._t[before])]]) / q
            elif name in self._held:
                price = self._held[name][1] / q
        return Split(name, q, float(self.bars["units"].iat[r]), price)

    def instrument(self, name):
        """One instrument's rows, indexed by timestamp."""
        import pandas as pd
        if name not in self.instruments:
            raise KeyError(f"no instrument {name!r}; the portfolio traded {self.instruments}")
        j = self.instruments.index(name)
        r = np.flatnonzero(self._lane == j)
        r = r[np.argsort(self._t[r], kind="stable")]
        out = self.bars.iloc[r][list(LANE_OUTPUTS)]
        out.index = pd.Index(self.bars.index.get_level_values(0)[r], name=self._times.name)
        return out

    def __getitem__(self, name):
        return self.instrument(name)

    def stats(self, periods=252, freq="B", benchmark=None, rf=0.0) -> dict:
        """``weir.research.stats`` for the account: its equity, the closed
        episodes' P&L (trade count, win rate, profit factor) and ``capital``.
        ``ruined``: the bar the account's equity reached zero, where it is
        liquidated (None if it never does). ``max_drawdown_pct`` counts from
        the opening equity, unlike there. ``benchmark=`` and ``rf=``
        compare the account with a benchmark, as in ``Result.stats``."""
        from .orders import _point_in_time
        base = stats(self.equity, self.trades["pnl"].to_numpy(dtype=float), self.capital, periods=periods, freq=freq)
        base = from_opening(base, self.equity, self.capital if self._opening is None else self._opening(), freq)
        return _point_in_time(self.portfolio, extend(base, self.equity, benchmark, periods, freq, rf))

    @property
    def restated(self) -> bool:
        """True when the weights read a restated event table (``restated="allow"``, design 0023, D6)."""
        return self.portfolio.restated

    def _warn(self) -> None:
        name = self.portfolio.name
        texts = {
            "scaled": ("W0904", "weights summing above max_gross={g:g} were scaled down to it at {n} rebalance{s}, "
                       "first at {t}"),
            "clipped": ("W0905", "negative weights in a long-only portfolio were clipped to 0 at {n} rebalance{s}, "
                        "first at {t}; use long_only=False to allow shorts"),
            "shortfalls": ("W0906", "the cash couldn't pay for every buy at {n} fill{s}, first at {t}: the buys "
                           "were scaled down (cash_buffer={b:g})"),
        }
        for key, (code, text) in texts.items():
            n = self.counts[key]
            if n:
                msg = text.format(g=self.portfolio.max_gross, n=n, s="" if n == 1 else "s", t=self._first_rows[key],
                                  b=self.portfolio.cash_buffer)
                warnings.warn(f"{code}: `{name}`: {msg}", WeirWarning, stacklevel=3)

    def __repr__(self) -> str:
        eq = self.equity.to_numpy()
        last = eq[~np.isnan(eq)][-1] if np.any(~np.isnan(eq)) else math.nan
        return (f"<weir portfolio result {self.portfolio.name}: {len(self.instruments)} instruments, "
                f"{len(self.fills)} fills, final equity {last:,.2f}>")
