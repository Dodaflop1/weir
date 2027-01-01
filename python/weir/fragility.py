"""A fragility report (design 0026): ``weir.research.fragility``.

A backtest makes assumptions it never states: costs are what the user typed,
bars start where the vendor started them, every trade happened. The report
reruns a strategy under small, realistic stresses and says which ones break
it::

    from weir.research import fragility

    rep = fragility(strategy, data, base=minute_bars)
    print(rep)              # the header verdicts and one row per stress
    rep.table, rep.breaks, rep.worst, rep.best_share
    rep.result("costs_x2"), rep.program("costs_x2"), rep.curve("drop_best_1")

Every stress leaves the user's rules alone. A stress on costs, the delay, the
worst fill and the volume cap are broker options (``Strategy._stressed``: the stressed
program's rule nodes are the baseline's, node for node); a shift rebuilds the bars from finer data
(``base=``) on a grid moved by a fraction of a bar; dropping the best trades
rebuilds the baseline's finished equity curve without them.

The rows that change the program run through ``weir.sweep``, so each
is its program run alone, bit for bit, on either engine.

``research.py`` doesn't import this module and doesn't change: ``weir/__init__``
sets ``weir.research.fragility`` (design 0026, D1), so the bull-flag shadow
run's hash of ``research.py`` holds.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.research import ...``.
"""

from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np

from . import engine_py, index_order, ledger, panel
from .clock import time_index
from .diagnostics import WeirError, WeirWarning
from .frames import one_column

STATUS_RAN, STATUS_NO_EFFECT, STATUS_NOT_RUN = "ran", "no effect", "not run"
COLUMNS = ("status", "note", "sharpe", "sharpe_lo", "sharpe_hi", "trades", "return_pct", "max_drawdown_pct",
           "ruined", "d_sharpe", "kept", "verdict", "control_pct", "control_median")
_STAT_KEYS = ("sharpe", "sharpe_lo", "sharpe_hi", "trades", "return_pct", "max_drawdown_pct", "ruined")
# the first bar column of the default aggregation: first open, highest high, lowest low, last close, summed volume
OHLCV_RULES = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
RULES = ("first", "last", "sum", "max", "min")
NEEDS_VOLUME = "no `volume` input: add `volume: Volume`, in the instrument's units (design 0021, D2)"
_DAY = 86_400_000_000  # µs


# ----------------------------------------------------------------------------- names
def _number(x) -> str:
    x = float(x)
    return str(int(x)) if x == int(x) else repr(x)


def _fraction(f) -> str:
    """The fraction ``f`` was written as (1/3, 7/10 for 0.7), or its digits if none has a denominator up to a million.
    Two different numbers never have the same text."""
    q = Fraction(float(f)).limit_denominator(10 ** 6)
    return str(q) if float(q) == float(f) else repr(float(f))


def costs_name(k) -> str:
    return f"costs_x{_number(k)}"


def shift_name(f) -> str:
    return f"shift_{_fraction(f)}"


def drop_name(k) -> str:
    return f"drop_best_{int(k)}"


# ----------------------------------------------------------------------------- verdicts (§3.5)
def verdict(s0, l0, s, lo, ruined=False) -> str:
    """``breaks``, ``weakens``, ``holds`` or ``n/a``, from the row's baseline Sharpe ``s0`` and lower bound ``l0``
    and the row's own ``s`` and ``lo`` (design 0026, §3.5). A ruined row breaks; a row with no Sharpe (NaN) and
    no ruin is ``n/a``."""
    if not s0 > 0:  # NaN or <= 0: nothing to break
        return "n/a"
    if ruined:
        return "breaks"
    if math.isnan(s):
        return "n/a"
    if s <= 0:
        return "breaks"
    if l0 > 0 >= lo:
        return "weakens"
    return "holds"


# ----------------------------------------------------------------------------- drop-best (§3.4)
def _filled(equity, capital):
    """``equity`` with each blank bar at the last value before it (``capital`` before the first), and which bars have
    one. A blank bar then changes nothing, and the next bar with an equity takes the whole change since."""
    eq = np.asarray(equity, dtype=float)
    ok = np.isfinite(eq)
    if ok.all():
        return eq, ok
    last = np.maximum.accumulate(np.where(ok, np.arange(len(eq)), -1))
    return np.where(last < 0, capital, eq[last]), ok


def attribute(equity, capital, entry_bar, exit_bar, pnl) -> list:
    """Each closed trade's share of each bar's equity change (design 0026, §3.4, step 2): a list, per trade, of
    (first bar, increments over its bars). ``Δ[t] = equity[t] - equity[t-1]`` (capital before bar 0). A bar's
    change belongs to the trade open on it. On a bar where trades close, each gets its P&L less what it has
    earned so far, and the trade that opens there (and stays open) gets the rest; a trade that opens and closes
    on one bar gets its P&L. So each trade's increments sum to its P&L, and every bar's parts sum to ``Δ``.

    A bar with no equity (no close) changes nothing: what happened there is in the next bar that has one, and so is a
    trade that opened or closed there. A trade that closed after the last such bar keeps only what it had earned by
    then, which is all the equity shows of it."""
    eq, ok = _filled(equity, capital)
    prev = np.r_[capital, eq[:-1]]
    delta = eq - prev
    e = np.asarray(entry_bar, dtype=np.int64)
    x = np.asarray(exit_bar, dtype=np.int64)
    p = np.asarray(pnl, dtype=float)
    shown = np.ones(len(e), dtype=bool)  # the trade's close is in the equity
    if not ok.all():
        at = np.r_[np.flatnonzero(ok), len(eq)]  # each bar's place: itself, or the next bar with an equity
        e, x = at[np.searchsorted(at, e)], at[np.searchsorted(at, x)]
        shown = x < len(eq)
        e, x = np.minimum(e, len(eq) - 1), np.minimum(x, len(eq) - 1)
    order = np.lexsort((x, e))  # by entry bar, then exit bar
    closing: dict = {}  # bar -> what the trades closing there take of its change
    out: list = [None] * len(e)
    for j in order:
        a, b = int(e[j]), int(x[j])
        if not shown[j]:
            parts = delta[a:b + 1].copy()
            parts[0] = delta[a] - closing.get(a, 0.0)
            out[j] = (a, parts)
            continue
        if a == b:
            parts = np.array([p[j]])
        else:
            parts = delta[a:b + 1].copy()
            parts[0] = delta[a] - closing.get(a, 0.0)
            parts[-1] = p[j] - parts[:-1].sum()
        closing[b] = closing.get(b, 0.0) + parts[-1]
        out[j] = (a, parts)
    return out


def best(pnl, k, order=None) -> np.ndarray:
    """The positions of the ``k`` trades with the highest P&L, ties to the earlier trade (``order``: the trades'
    rank in time; their position by default)."""
    p = np.asarray(pnl, dtype=float)
    rank = np.arange(len(p)) if order is None else np.asarray(order)
    idx = np.lexsort((rank, -p))
    return np.sort(idx[:min(int(k), len(p))])


def rebuild(equity, capital, drop, compounding) -> np.ndarray:
    """The equity without the dropped parts (design 0026, §3.4, steps 4 and 5): with compounding sizing each
    bar's return becomes ``(Δ - drop) / prev``, else the money is subtracted. It stops at the first bar where the
    baseline or the rebuilt equity is at or below zero, and later bars keep that value. A bar with no equity has
    none here either, and doesn't stop the bars after it."""
    eq, ok = _filled(equity, capital)
    prev = np.r_[capital, eq[:-1]]
    d = (eq - prev) - drop
    if compounding:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.cumprod(np.r_[capital, 1.0 + d / prev])[1:]
    else:
        out = np.cumsum(np.r_[capital, d])[1:]
    stop = np.flatnonzero((eq <= 0.0) | (out <= 0.0))
    if len(stop) and stop[0] + 1 < len(out):
        out[stop[0] + 1:] = out[stop[0]]
    if not ok.all():
        out[~ok] = np.nan
    return out


def _lane_drop(equity, capital, trades, drop_rows):
    """One lane's per-bar dropped parts, for the rows ``drop_rows`` of its trade table."""
    drop = np.zeros(len(equity))
    if not len(drop_rows):
        return drop
    parts = attribute(equity, capital, trades["entry_bar"].to_numpy(), trades["exit_bar"].to_numpy(),
                      trades["pnl"].to_numpy(dtype=float))
    for j in drop_rows:
        a, v = parts[j]
        drop[a:a + len(v)] += v
    return drop


def without_best(res, k, periods=252, freq="B"):
    """(the equity rebuilt without the ``k`` best closed trades, ``stats()`` of it): design 0026, §3.4. ``res`` is
    a ``Result`` or a ``PanelResult`` with sleeves; ``k = 0`` is the baseline's own statistics."""
    from .orders import PanelResult
    from .relative import from_opening, stats

    compounding = res.strategy.size_used.mode == 2.0  # percent_of_equity
    pnl = res.trades["pnl"].to_numpy(dtype=float)
    if k == 0:
        return res.equity, from_opening(stats(res.equity, pnl, res.capital, periods=periods, freq=freq), res.equity,
                                        res.capital, freq)
    if not isinstance(res, PanelResult):
        rows = best(pnl, k)
        drop = _lane_drop(res.equity.to_numpy(), res.capital, res.trades, rows)
        import pandas as pd
        e = pd.Series(rebuild(res.equity.to_numpy(), res.capital, drop, compounding), index=res.equity.index,
                      name="equity")
    else:
        e, rows = _panel_drop(res, k, compounding)
    keep = np.ones(len(pnl), dtype=bool)
    keep[rows] = False
    return e, from_opening(stats(e, pnl[keep], res.capital, periods=periods, freq=freq), e, res.capital, freq)


def _panel_drop(res, k, compounding):
    """A panel with sleeves: the best ``k`` of every instrument's trades, each lane rebuilt and the account
    summed again (each lane's latest value, its sleeve before its first row)."""
    import pandas as pd

    trades = res.trades
    rows = best(trades["pnl"].to_numpy(dtype=float), k)
    account = res.equity.to_numpy(dtype=float).copy()
    for name in pd.unique(trades["instrument"].iloc[rows]):
        lane = res[name]
        own = np.flatnonzero(panel.named(trades["instrument"].to_numpy(), name))
        # the lane's trade table is in the same order as its rows of the panel's (entry time, then lane)
        lt = lane.trades
        key = list(zip(lt["entry_bar"].to_numpy(), lt["exit_bar"].to_numpy()))
        at = {kv: i for i, kv in enumerate(key)}
        mine = [at[(int(trades["entry_bar"].iat[j]), int(trades["exit_bar"].iat[j]))] for j in rows if j in own]
        eq = lane.equity.to_numpy(dtype=float)
        drop = _lane_drop(eq, lane.capital, lt, np.array(mine, dtype=np.int64))
        new = rebuild(eq, lane.capital, drop, compounding)
        old_ff = pd.Series(eq, index=lane.equity.index).reindex(res.equity.index, method="ffill").ffill()
        new_ff = pd.Series(new, index=lane.equity.index).reindex(res.equity.index, method="ffill").ffill()
        account = account - (old_ff.fillna(lane.capital).to_numpy() - new_ff.fillna(lane.capital).to_numpy())
    return pd.Series(account, index=res.equity.index, name="equity"), rows


def best_share(pnl) -> dict:
    """The best trade's and the best three's share of the net P&L of the closed trades (NaN when it isn't
    positive)."""
    p = np.sort(np.asarray(pnl, dtype=float))[::-1]
    net = p.sum()
    if not net > 0:
        return {"best_1": math.nan, "best_3": math.nan}
    return {"best_1": float(p[:1].sum() / net), "best_3": float(p[:3].sum() / net)}


# ----------------------------------------------------------------------------- shifts (D7)
def _mode_step(index):
    import pandas as pd
    t = pd.DatetimeIndex(index).unique().sort_values()
    if len(t) < 2:
        raise ValueError("need at least two bars to know their length")
    d = np.diff(t.as_unit("us").asi8)
    vals, counts = np.unique(d, return_counts=True)
    return int(vals[np.argmax(counts)])


def _aggregate(values, starts, rule):
    if rule == "first":
        return values[starts]
    if rule == "last":
        return values[np.r_[starts[1:], len(values)] - 1]
    if rule == "sum":
        return np.add.reduceat(values, starts)
    if rule == "max":
        return np.maximum.reduceat(values, starts)
    return np.minimum.reduceat(values, starts)


def rebuild_bars(base, bar_us, offset_us, origin, rules):
    """``base``'s rows (one instrument, a DatetimeIndex at a finer step) cut into bars of ``bar_us`` starting at
    ``origin + offset_us + n * bar_us``, each labelled by its start. ``rules``: column -> ``first``, ``last``,
    ``sum``, ``max`` or ``min``. Only whole buckets (every base step present) are kept."""
    import pandas as pd

    idx = pd.DatetimeIndex(base.index)
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError("base= must be in time order with one row per timestamp")
    us = idx.as_unit("us").asi8
    step = _mode_step(idx)
    o = int(pd.DatetimeIndex([origin]).as_unit("us").asi8[0]) + offset_us  # a Timestamp's `.value` is always in ns
    key = np.floor_divide(us - o, bar_us)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    counts = np.diff(np.r_[starts, len(us)])
    whole = counts == bar_us // step
    label = pd.to_datetime(key[starts] * bar_us + o, unit="us", utc=idx.tz is not None)
    if idx.tz is not None:
        label = label.tz_convert(idx.tz)
    label = label.as_unit(idx.unit) if hasattr(label, "as_unit") else label
    cols = {c: _aggregate(base[c].to_numpy(dtype=float), starts, rule)[whole] for c, rule in rules.items()}
    return pd.DataFrame(cols, index=pd.DatetimeIndex(label[whole], name=idx.name))


def _no_gaps(index, step) -> bool:
    import pandas as pd
    us = pd.DatetimeIndex(index).as_unit("us").asi8
    return len(us) < 2 or bool((np.diff(us) == step).all())


# ----------------------------------------------------------------------------- the report
def _importable(strategy):
    """(``(module, qualname)``, None) where a worker process can import ``strategy``, else (None, why not)."""
    import sys
    fn = strategy.fn
    mod, qual = getattr(fn, "__module__", None), getattr(fn, "__qualname__", "")
    if mod is None or "<locals>" in qual or mod not in sys.modules:
        return None, f"`{strategy.name}` isn't defined at the top level of a module"
    module = sys.modules[mod]
    if mod == "__main__" and getattr(module, "__file__", None) is None:
        return None, (f"`{strategy.name}` is defined in `__main__` without a file (a notebook, or `python -c`), "
                      "which a worker process can't import")
    obj = module
    for part in qual.split("."):
        obj = getattr(obj, part, None)
    if obj is not strategy:
        return None, f"the name `{mod}.{qual}` now refers to a different object than `{strategy.name}`"
    return (mod, qual), None


def _signature(strategy) -> tuple:
    """What a worker checks the strategy it imports against: its program's text and its input names (two
    programs can have the same text and read their inputs from columns of other names)."""
    return strategy.ir.to_text(), [n for n, _ in strategy.inputs]


class _Programs:
    """``make`` for the sweeps: a stress name (and a run of the control) -> its program (and its entry column).

    ``recipes``: stress name -> (``_stressed``'s arguments, empty for the strategy itself, whether it is the control's
    ``with_entries()`` probe).
    Forked and threaded workers use the programs built here. A program can't be pickled (its function is
    replaced by the strategy at its module's top level), so a spawned worker (the default on Windows and macOS)
    gets the strategy's module and name and rebuilds each program from the recipe: ``_stressed(...)``,
    then ``with_entries()``, the same programs bit for bit (checked by their text)."""

    def __init__(self, strategy, recipes, programs=None, columns=None):
        self.strategy, self.recipes, self.columns = strategy, recipes, columns
        self.programs = dict(programs or {})

    def _program(self, stress):
        prog = self.programs.get(stress)
        if prog is None:
            stressed, probe = self.recipes[stress]
            prog = self.strategy._stressed(**stressed) if stressed else self.strategy
            prog = prog.with_entries() if probe else prog
            self.programs[stress] = prog
        return prog

    def __call__(self, stress, run=None):
        prog = self._program(stress)
        if run is None:
            return prog
        return prog, {prog.ENTRY_INPUT: self.columns[run]}

    def __getstate__(self):
        ref, why = _importable(self.strategy)
        if ref is None:
            raise TypeError(f"{why}, so worker processes started with spawn can't import it: define it at a "
                            "module's top level, or run fragility() with workers=1 or workers=\"threads:n\"")
        return {"ref": ref, "signature": _signature(self.strategy), "recipes": self.recipes,
                "columns": self.columns}

    def __setstate__(self, state):
        import importlib
        mod, qual = state["ref"]
        obj = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
        if _signature(obj) != state["signature"]:
            raise RuntimeError(f"`{qual}` in module {mod!r} compiles to another program (or reads other input "
                               "columns) in this worker process than in the parent: was the module edited while "
                               "the report ran?")
        self.strategy, self.recipes, self.columns, self.programs = obj, state["recipes"], state["columns"], {}


class FragilityReport:
    """``weir.research.fragility``'s result (design 0026, §4).

    ``table``: one row per stress, indexed by its name, in the report's order: ``status`` (``ran``, ``no effect``
    or ``not run``), ``note`` (why it wasn't run, or had no effect), ``stats()``'s ``sharpe``, ``sharpe_lo``,
    ``sharpe_hi``, ``trades``, ``return_pct``, ``max_drawdown_pct`` and ``ruined``, ``d_sharpe`` and ``kept``
    (the change from the row's baseline Sharpe and the share of it kept), ``verdict`` and, with ``control=``,
    ``control_pct`` and ``control_median``. ``breaks``: the stresses whose Sharpe crosses zero. ``worst``: the row
    with the lowest Sharpe. ``best_share``: the best trade's and best three's share of net P&L.
    ``result(name)``, ``program(name)``, ``curve(name)``, ``sweep``.

    ``header()`` is private."""

    def __init__(self):
        raise TypeError("FragilityReport is made by weir.research.fragility(...)")

    @property
    def breaks(self) -> list:
        t = self.table
        return [n for n in t.index if t.at[n, "verdict"] == "breaks"]

    @property
    def weakens(self) -> list:
        t = self.table
        return [n for n in t.index if t.at[n, "verdict"] == "weakens"]

    @property
    def not_run(self) -> dict:
        t = self.table
        return {n: t.at[n, "note"] for n in t.index if t.at[n, "status"] == STATUS_NOT_RUN}

    @property
    def worst(self):
        t = self.table[self.table["status"] != STATUS_NOT_RUN]
        s = t["sharpe"].astype(float)
        if s.isna().all():
            return None
        return t.loc[s.idxmin()]

    def program(self, name):
        """The stressed program of row ``name`` (the baseline's for the shift and drop rows)."""
        self._check(name)
        if self.table.at[name, "status"] == STATUS_NOT_RUN:
            raise ValueError(f"row {name!r} was not run: {self.table.at[name, 'note']}")
        return self._programs.get(name, self._strategy)

    def result(self, name):
        """Row ``name``'s program run alone on its data: a full result (the sweep's bits, design 0017 D13). A
        drop row isn't a run: ``curve(name)`` gives its rebuilt equity."""
        self._check(name)
        if name in self._drops:
            raise ValueError(f"row {name!r} rebuilds the baseline's equity without its best trades; it is not a "
                             "run: use curve(name), or result('baseline')")
        prog = self.program(name)
        data, cols = self._shift_data.get(name, (self._data, self._cols))
        with ledger.inside():  # a rerun (design 0027)
            return prog.backtest(data, engine=self._engine, **cols)

    def curve(self, name):
        """Row ``name``'s equity: the rebuilt curve of a drop row, else ``result(name).equity``."""
        self._check(name)
        if name in self._drops:
            return self._drops[name]
        return self.result(name).equity

    def _check(self, name):
        if name not in self.table.index:
            raise KeyError(f"no row {name!r}; the report has {list(self.table.index)}")

    def header(self) -> str:
        t = self.table
        b = t.loc["baseline"]
        out = [f"Fragility of `{self._strategy.name}` ({self.periods} periods a year, freq {self.freq!r})."]
        line = f"Baseline Sharpe {_signed(b['sharpe'])} ({_signed(b['sharpe_lo'])} to {_signed(b['sharpe_hi'])})."
        if not b["sharpe"] > 0:
            line += " The baseline Sharpe isn't positive: nothing to break (verdicts n/a)."
        else:
            line += f" Breaks under: {', '.join(self.breaks) or 'none'}."
            line += f" Weakens under: {', '.join(self.weakens) or 'none'}."
        nr = self.not_run
        if nr:
            line += " Not run: " + ", ".join(f"{n} ({why})" for n, why in nr.items()) + "."
        out.append(line)
        if b["sharpe"] > 0 and not b["sharpe_lo"] > 0:
            out.append("The baseline's interval already includes zero: \"holds\" only means the point estimate "
                       "stays positive, and no row can make the result more credible than it was.")
        if self._selected is not None:
            n, row = self._selected
            out.append(f"This setting (row {row} of a sweep) was selected among {n}: its baseline is biased upward.")
        out.append("The worst row is biased downward, the conservative direction for a fragility test.")
        bs = self.best_share
        if not math.isnan(bs["best_1"]):
            out.append(f"Best trade: {bs['best_1'] * 100:.0f}% of net P&L; best three: {bs['best_3'] * 100:.0f}%.")
        return "\n".join(out)

    def __str__(self) -> str:
        t = self.table
        wide = max(18, max(map(len, t.index)) + 2)
        head = f"{'stress':<{wide}}{'status':<10}{'sharpe':>8}  {'95% CI':<18}{'trades':>7}{'return%':>9}" \
               f"{'maxDD%':>8}{'kept':>7}  {'verdict':<8}"
        control = t["control_pct"].notna().any()
        if control:
            head += f"{'control':>9}"
        lines = [self.header(), "", head]
        for name, r in t.iterrows():
            if r["status"] == STATUS_NOT_RUN:
                lines.append(f"{name:<{wide}}{'not run':<10}{r['note']}")
                continue
            ci = f"{_signed(r['sharpe_lo'])} to {_signed(r['sharpe_hi'])}"
            kept = "" if r["kept"] is None or math.isnan(r["kept"]) else f"{r['kept'] * 100:.0f}%"
            row = (f"{name:<{wide}}{r['status']:<10}{_signed(r['sharpe']):>8}  {ci:<18}{_count(r['trades']):>7}"
                   f"{r['return_pct']:>9.2f}{r['max_drawdown_pct']:>8.2f}{kept:>7}  {r['verdict'] or '':<8}")
            if control and not math.isnan(r["control_pct"]):
                row += f"{r['control_pct']:>8.0f}%"
            if r["ruined"] is not None:
                row += "  ruined"
            lines.append(row)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"<weir fragility report {self._strategy.name}: breaks under {self.breaks or 'none'}, "
                f"{len(self.not_run)} not run>")


def _signed(x) -> str:
    return "nan" if x is None or math.isnan(x) else f"{x:+.2f}"


def _count(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(int(x))


def _check_strategy(strategy):
    from .orders import Strategy
    from .portfolio import Portfolio
    if isinstance(strategy, Portfolio):
        raise TypeError(f"fragility() takes a @strategy; `{strategy.name}` is a @portfolio, which design 0026 "
                        "leaves for a later phase (D16)")
    if not isinstance(strategy, Strategy):
        raise TypeError("fragility() takes a @strategy (a signal has no trades to stress, design 0026 D16), not "
                        f"{type(strategy).__name__}")
    if getattr(strategy, "futures", None) is not None:
        raise TypeError(f"fragility() doesn't take futures strategies: `{strategy.name}` trades a futures chain, and "
                        "the report's data stresses (shifted and resampled bars) aren't defined on a chain's contract "
                        "bars (design 0026, §12; design 0038, phase 3)")
    if strategy.event_inputs:
        names = ", ".join(f"`{n}`" for n, _ in strategy.event_inputs)
        raise TypeError(f"fragility() doesn't take programs with event inputs yet: `{strategy.name}` reads {names}, "
                        "and the report's rows run through weir.sweep, which doesn't take them yet (design 0026, "
                        "§12)")
    if strategy._entries_from_data:
        raise TypeError("fragility() takes the strategy itself, not its with_entries() probe")


def _multipliers(costs) -> list:
    out = []
    for k in costs:
        if isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)) or not 0 < k < math.inf:
            raise ValueError(f"costs= must hold finite multipliers above 0, not {k!r}")
        if float(k) != 1.0:
            out.append(float(k))
    return list(dict.fromkeys(out))  # the same multiplier twice is one row


def _reason(e) -> str:
    """Why a stressed program doesn't compile, in one line."""
    if isinstance(e, WeirError):
        return "; ".join(f"{d.code}: {d.message}" for d in e.diagnostics)
    return f"{type(e).__name__}: {e}"


def _cap(strategy, max_participation, impact):
    """The volume-cap row's ``Capacity`` (design 0026, D9), and what it is when the strategy has its own: half its
    ``max_participation``, with its impact and open reference. A strategy with impact and no cap gets the row's."""
    from dataclasses import replace

    from .orders import Capacity
    own = strategy.capacity
    if own is None:
        return Capacity(max_participation, impact), None
    if own.max_participation is None:
        return replace(own, max_participation=max_participation), "with the strategy's own impact"
    half = own.max_participation / 2
    return replace(own, max_participation=half), (f"half the strategy's own cap: at most {half:.3g} of each bar's "
                                                  "volume")


def _data_inputs(strategy) -> list:
    """The input columns a backtest reads from the data (not hidden columns, not times read from the index)."""
    return [n for n, ty in strategy.inputs if not n.startswith("_") and not ty.is_time]


def fragility(strategy, data=None, *, base=None, prepare=None, periods: int = 252, freq: str | None = "B",
              delay: int = 1, costs=(2, 3), worst_fill: bool = True, shifts=(1 / 3, 2 / 3), drop_best=(1, 3),
              max_participation: float | None = 0.10, impact: float = 0.0, combined: bool = True, control: int = 0,
              seed: int = 0, start: int = 0, aggregate: dict | None = None, workers=None,
              start_method: str | None = None, engine: str | None = None, **cols) -> FragilityReport:
    """Rerun ``strategy`` under small, realistic stresses and say which ones break it (design 0026).

    ``strategy``: a ``@strategy``, one instrument or a panel with sleeves (portfolios, signals, futures
    strategies and programs with event inputs are refused). ``data`` and ``**cols``: what ``backtest`` takes.

    The rows, in order: ``baseline``; ``delay_1`` (every order reaches the broker one bar later, a market entry
    filling at the open after next; a market-on-close and a delisting aren't late: ``delay=``, 0 turns it off, and
    one over 64 bars, the most the broker keeps, is listed as not run); ``costs_x2`` and
    ``costs_x3`` (every constant cost multiplied, whole ticks kept whole, and cost series through the broker's
    scale: ``costs=``, ``()`` turns them off); ``worst_fill`` (every market order and stop fills at the bar's worst
    price, its high for a buy and its low for a sell, and a bar that reaches both the stop and the target fills
    the stop: a bound, for a backtest only); ``volume_cap_10pct`` (each bar's fills capped at 10% of its volume,
    ``Capacity(max_participation, impact)``: ``max_participation=``, None turns it off, and ``impact=``; a strategy
    with its own ``capacity=`` has its cap halved instead and keeps its impact; without a ``volume`` input the row
    is not run); ``combined`` (one bar of delay with costs x2, and the volume cap when it can run); with
    ``base=`` (finer bars of the same instrument, or a long panel of them), ``shift_0`` (the bars rebuilt from
    ``base`` at offset 0, the shift rows' baseline) and ``shift_1/3``, ``shift_2/3`` (the bar boundaries moved
    by those fractions of a bar, rounded down to whole base steps: ``shifts=``); ``drop_best_1`` and
    ``drop_best_3`` (the baseline's equity rebuilt without its best trades: ``drop_best=``). A value given twice
    is one row.

    On a shift, OHLCV is aggregated as first open, highest high, lowest low, last close and summed volume;
    another input needs ``aggregate={"col": "first" | "last" | "sum" | "max" | "min"}`` (a column of ``base``) or
    ``prepare``, a function from the rebuilt bars (a DataFrame) to the extra input columns (a dict or a
    DataFrame), applied to ``shift_0`` too. Without them the shifts are not run (W0923); so are daily or longer
    bars when ``base`` has missing steps (a market with sessions). ``**cols`` are not carried onto the rebuilt
    bars.

    Each row: ``stats(periods, freq)``'s Sharpe with Lo's 95% interval, trades, return, drawdown and ruin, the
    change from its baseline (``baseline``; ``shift_0`` for the shift rows) and a verdict: ``breaks`` (Sharpe at
    or below zero, or ruined), ``weakens`` (still positive, but its interval now includes zero while its
    baseline's didn't), ``holds``, or ``n/a`` when the baseline's Sharpe isn't positive.

    ``control=R`` (default 0) runs ``weir.research.random_entry_control`` under the baseline and every stress
    that changes the program or drops trades, with the same ``R`` random entry columns (from ``seed``, after
    ``start``) for every row: the baseline row equals ``random_entry_control(strategy, data, runs=R, seed=,
    start=)``. ``workers``, ``start_method`` and ``engine`` go to ``weir.sweep``; under ``"spawn"`` (the
    default on Windows and macOS) the strategy must be defined at a module's top level, since each worker imports
    it and rebuilds the stressed programs.

    Warnings: W0923 (once, listing every stress not run or with no effect), W0924 (``shift_0`` doesn't
    reproduce ``data``'s backtest), one W0910 naming every ruined row, W0908 with ``control=`` on a setting
    taken from a sweep."""
    import pandas as pd

    from .evaluation import entry_plan
    from .research import _entry_column, _ranked, _warn_selected
    from .sweep import sweep

    _check_strategy(strategy)
    data, recorder = ledger.enter(strategy, data, cols)
    multipliers = _multipliers(costs)
    drops = []
    for k in drop_best:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError(f"drop_best= must hold whole numbers of trades, at least 0, not {k!r}")
        drops.append(int(k))
    drops = list(dict.fromkeys(drops))
    fractions = []
    for f in shifts:
        if isinstance(f, bool) or not isinstance(f, (int, float, np.integer, np.floating)) or not 0 < f < 1:
            raise ValueError(f"shifts= must hold fractions of a bar between 0 and 1, not {f!r}")
        fractions.append(float(f))
    fractions = list(dict.fromkeys(fractions))
    if isinstance(control, bool) or not isinstance(control, (int, np.integer)) or control < 0:
        raise ValueError(f"control= must be a whole number of runs, at least 0, not {control!r}")
    if delay is not None and (isinstance(delay, bool) or not isinstance(delay, (int, np.integer)) or delay < 0):
        raise ValueError(f"delay= must be a whole number of bars, at least 0, not {delay!r}")
    if aggregate is not None:
        bad = {c: r for c, r in aggregate.items() if r not in RULES}
        if bad:
            raise ValueError(f"aggregate= rules must be one of {RULES}, not {bad}")
    if max_participation is not None:
        from .orders import Capacity
        Capacity(max_participation, impact).params()  # their ranges
    selected = getattr(strategy, "_selected_among", None)
    if selected is not None and control:
        _warn_selected(selected)

    order: list = ["baseline"]
    notes: dict = {}
    status: dict = {"baseline": STATUS_RAN}
    programs = {"baseline": strategy}
    recipes: dict = {"baseline": {}}  # row -> `_stressed`'s arguments (design 0026, §3.1)

    def stress(name, **how):
        order.append(name)
        recipes[name] = how
        try:
            programs[name] = strategy._stressed(**how)
            status[name] = STATUS_RAN
        except Exception as e:  # noqa: BLE001 - a tick count that isn't whole, a percent at 100, a compile error
            status[name], notes[name] = STATUS_NOT_RUN, _reason(e)

    if delay:
        stress(f"delay_{int(delay)}", delay=int(delay))
    for k in multipliers:
        stress(costs_name(k), costs_x=k)
    if worst_fill:
        stress("worst_fill", worst_fill=True)
    cap, no_cap = None, None  # the cap of `combined`, or why it runs without one
    if max_participation is not None:
        name = f"volume_cap_{_number(Fraction(repr(float(max_participation))) * 100)}pct"  # 0.07 is 7, not 7.000000000000001
        if "volume" not in _data_inputs(strategy):
            order.append(name)
            status[name], notes[name] = STATUS_NOT_RUN, NEEDS_VOLUME
        else:
            cap, note = _cap(strategy, max_participation, impact)
            stress(name, capacity=cap)
            if note is not None and status[name] == STATUS_RAN:
                notes[name] = note
        if status[name] == STATUS_NOT_RUN:
            cap, no_cap = None, f"without the volume cap: {notes[name]}"
    if combined:
        stress("combined", delay=1, costs_x=2, **({} if cap is None else {"capacity": cap}))
        if no_cap is not None and status["combined"] == STATUS_RAN:
            notes["combined"] = no_cap

    caught: list = []
    with ledger.inside(), warnings.catch_warnings(record=True) as caught:  # on a tracked dataset (design 0027)
        warnings.simplefilter("always")
        # the rows that change the program, as one sweep (design 0026, D11)
        names = [n for n in order if status[n] == STATUS_RAN]
        make = _Programs(strategy, {n: (recipes[n], False) for n in names}, programs)
        sw = sweep(make, data, settings=[{"stress": n} for n in names], periods=periods, freq=freq,
                   workers=workers, start_method=start_method, engine=engine, columns=cols, keep=0)
        stats: dict = {}
        for i, n in enumerate(names):
            r = sw.table.iloc[i]
            if isinstance(r["error"], str):
                if n == "baseline":
                    raise RuntimeError(f"the baseline failed: {r['error']}")
                status[n], notes[n] = STATUS_NOT_RUN, r["error"]
                continue
            stats[n] = {c: r[c] for c in _STAT_KEYS}
            if not pd.isna(r["same_as"]):
                same = names[int(r["same_as"])]
                if same == "baseline":
                    status[n] = STATUS_NO_EFFECT
                why = f"the same program as {same}" + (": the strategy has no costs" if "costs_x" in recipes[n] else "")
                notes[n] = why if notes.get(n) is None else f"{why}; {notes[n]}"
        res0 = sw.result(0)

        # shifts (D7)
        shift_data: dict = {}
        if fractions:
            shift_rows = ["shift_0"] + [shift_name(f) for f in fractions]
            why, rebuilt = _shifts(strategy, data, cols, base, prepare, aggregate, fractions)
            order += shift_rows
            for n in shift_rows:
                if n not in rebuilt:
                    status[n], notes[n] = STATUS_NOT_RUN, why.get(n, why.get("*", "not run"))
                    continue
                one = _Programs(strategy, {"baseline": ({}, False)}, {"baseline": strategy})
                s1 = sweep(one, rebuilt[n], settings=[{"stress": "baseline"}], periods=periods, freq=freq,
                           workers=1, engine=engine, keep=0)
                r = s1.table.iloc[0]
                if isinstance(r["error"], str):
                    status[n], notes[n] = STATUS_NOT_RUN, r["error"]
                    continue
                status[n] = STATUS_RAN
                stats[n] = {c: r[c] for c in _STAT_KEYS}
                shift_data[n] = (rebuilt[n], {})
            if status.get("shift_0") != STATUS_RAN:
                for n in shift_rows[1:]:
                    if status[n] == STATUS_RAN:
                        status[n], notes[n] = STATUS_NOT_RUN, "its baseline, shift_0, was not run"

        # dropped trades (D8)
        curves: dict = {}
        for k in drops:
            n = drop_name(k)
            order.append(n)
            if k and not len(res0.trades):
                status[n], notes[n] = STATUS_NO_EFFECT, "the baseline has no closed trades"
            e, st = without_best(res0, k, periods, freq)
            stats[n] = {c: st[c] for c in _STAT_KEYS}
            curves[n] = e
            status.setdefault(n, STATUS_RAN)

        # the control under stress (D13)
        control_cols: dict = {}
        if control:
            plan, _ = entry_plan(res0, start)
            rng = np.random.default_rng(seed)
            columns = [_entry_column(plan, rng, res0, data, cols) for _ in range(control)]
            probe = strategy.with_entries()
            base_runs = np.empty(control)
            drop_runs = {k: np.empty(control) for k in drops}
            for j, column in enumerate(columns):  # random_entry_control's own loop: the baseline row equals it
                r = probe.backtest(data, engine=engine, **{**cols, probe.ENTRY_INPUT: column})
                base_runs[j] = r.stats(periods=periods, freq=freq)["sharpe"]
                for k in drops:
                    drop_runs[k][j] = base_runs[j] if k == 0 else without_best(r, k, periods, freq)[1]["sharpe"]
            runs = {"baseline": base_runs}
            for k in drops:
                runs[drop_name(k)] = drop_runs[k]
            stressed = [n for n in names[1:] if status[n] == STATUS_RAN]
            if stressed:
                probes = {n: programs[n].with_entries() for n in stressed}
                sc = sweep(_Programs(strategy, {n: (recipes[n], True) for n in stressed}, probes, columns), data,
                           settings=[{"stress": n, "run": j} for n in stressed for j in range(control)],
                           periods=periods, freq=freq, workers=workers, start_method=start_method, engine=engine,
                           columns=cols, keep=0)
                sh = sc.table["sharpe"].to_numpy(dtype=float)
                for i, n in enumerate(stressed):
                    runs[n] = sh[i * control:(i + 1) * control]
            for n in order:
                if status[n] == STATUS_NO_EFFECT and n in recipes:
                    runs[n] = runs["baseline"]
            for n, v in runs.items():
                if n in stats:
                    control_cols[n] = _ranked(stats[n]["sharpe"], v)
            control_runs = runs
        else:
            control_runs = {}

    # the table
    rows = []
    for n in order:
        row = {"status": status[n], "note": notes.get(n)}
        row.update({c: (stats[n][c] if n in stats else (None if c == "ruined" else math.nan)) for c in _STAT_KEYS})
        ref = "shift_0" if n.startswith("shift_") and n != "shift_0" else "baseline"
        if n in stats and ref in stats and n not in ("baseline", "shift_0"):
            s0, l0 = stats[ref]["sharpe"], stats[ref]["sharpe_lo"]
            s, lo = stats[n]["sharpe"], stats[n]["sharpe_lo"]
            row["d_sharpe"] = s - s0
            row["kept"] = s / s0 if s0 > 0 else math.nan
            row["verdict"] = (verdict(s0, l0, s, lo, stats[n]["ruined"] is not None)
                              if status[n] == STATUS_RAN else None)
        else:
            row["d_sharpe"], row["kept"], row["verdict"] = math.nan, math.nan, None
        c = control_cols.get(n)
        row["control_pct"] = c["percentile"] if c else math.nan
        row["control_median"] = c["median"] if c else math.nan
        rows.append(row)
    table = pd.DataFrame(rows, index=pd.Index(order, name="stress"), columns=list(COLUMNS))
    for c in ("note", "verdict", "ruined"):  # object columns: pandas would turn a None ruin into NaT or NaN
        table[c] = pd.Series([r[c] for r in rows], index=table.index, dtype=object)
    table["trades"] = pd.array([None if (isinstance(v, float) and math.isnan(v)) else int(v)
                                for v in table["trades"]], dtype="Int64")

    ledger.done(recorder, res0)  # the baseline is a trial; its stresses choose nothing, so they are not

    rep = object.__new__(FragilityReport)
    rep.table, rep.sweep, rep.periods, rep.freq = table, sw, periods, freq
    rep.best_share = best_share(res0.trades["pnl"].to_numpy(dtype=float))
    rep.control = control_runs
    rep._strategy, rep._data, rep._cols, rep._engine = strategy, data, cols, engine
    rep._programs = {n: p for n, p in programs.items() if n != "baseline"}
    rep._drops, rep._shift_data, rep._selected = curves, shift_data, selected

    # warnings: everything the rows gave except W0910, then the report's own (D14)
    seen = set()  # each distinct warning once, though every row and every control run may have given it
    for w in caught:
        key = (w.category, str(w.message))
        if str(w.message).startswith("W0910") or key in seen:
            continue
        seen.add(key)
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    level = engine_py._user_stacklevel()
    skipped = [(n, notes[n]) for n in order if status[n] in (STATUS_NOT_RUN, STATUS_NO_EFFECT)]
    if skipped:
        warnings.warn("W0923: stresses of the fragility report not run or with no effect: "
                      + "; ".join(f"{n} ({'no effect: ' if status[n] == STATUS_NO_EFFECT else ''}{why})"
                                  for n, why in skipped)
                      + ". A stress that wasn't run hasn't been passed", WeirWarning, stacklevel=level)
    if "shift_0" in stats and any(stats["shift_0"][c] != stats["baseline"][c] and not
                                  (_nan(stats["shift_0"][c]) and _nan(stats["baseline"][c]))
                                  for c in _STAT_KEYS):
        a, b = stats["baseline"], stats["shift_0"]
        warnings.warn(f"W0924: the bars rebuilt from base= at offset 0 don't reproduce data's backtest: shift_0 has "
                      f"Sharpe {_signed(b['sharpe'])} over {_count(b['trades'])} trades, baseline "
                      f"{_signed(a['sharpe'])} over {_count(a['trades'])}. The shift rows are compared with "
                      "shift_0", WeirWarning, stacklevel=level)
    ruined = [n for n in order if n in stats and stats[n]["ruined"] is not None]
    if ruined:
        warnings.warn(f"W0910: the account was ruined (equity at or below zero) in fragility row(s) "
                      f"{', '.join(ruined)}: their Sharpe, halves and max drawdown count up to the ruin (the "
                      "`ruined` column)", WeirWarning, stacklevel=level)
    return rep


def _nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


def _offset(f, bar: int, step: int) -> int:
    """``f`` of a bar, in µs, rounded down to whole base steps. ``f`` is read as the fraction it was written as (0.7 is
    7/10, 1/3 a third): the float itself can be a hair below it, and so could its product, a whole step short. At most
    a bar less one step: a fraction read as 1 would give the bars that weren't moved."""
    return min(math.floor(Fraction(f).limit_denominator(10 ** 6) * bar) // step * step, bar - step)


def _shifts(strategy, data, cols, base, prepare, aggregate, fractions):
    """(why each shift row isn't run: {row or "*": reason}, the rebuilt data of each row that can run)."""
    import pandas as pd

    names = ["shift_0"] + [shift_name(f) for f in fractions]
    if base is None:
        return {"*": "no base= (finer bars to rebuild from)"}, {}
    kind = panel.kind(data, cols)
    if kind == panel.WIDE:
        return {"*": "shifts take data and base= as one frame or a long panel, not wide frames"}, {}
    if isinstance(data, pd.DataFrame) and kind is None and isinstance(base.index, pd.MultiIndex):
        raise ValueError("base= is a long panel but data is one instrument's frame")
    if kind == panel.LONG and not isinstance(base.index, pd.MultiIndex):
        raise ValueError("data is a long panel: give base= as a long panel of the same instruments")
    if kind == panel.LONG and base.index.nlevels == 2:
        index_order.refuse(base.index, "`base=`", "base")
    if isinstance(data, pd.DataFrame):
        data, base = (x.set_axis(panel.timed(x.index) if isinstance(x.index, pd.MultiIndex) else time_index(x.index))
                      for x in (data, base))
    times = data.index.get_level_values(0) if kind == panel.LONG else data.index
    btimes = base.index.get_level_values(0) if kind == panel.LONG else base.index
    if not isinstance(times, pd.DatetimeIndex) or not isinstance(btimes, pd.DatetimeIndex):
        raise TypeError("shifts need data and base= indexed by timestamps")
    bar = _mode_step(times)
    if kind == panel.LONG:
        groups = {k: g.droplevel(1) for k, g in base.groupby(level=1, sort=False)}
    else:
        groups = {None: base}
    step = min(_mode_step(g.index) for g in groups.values())
    if step >= bar or bar % step:
        raise ValueError(f"base= must be finer than data's bars and divide them: its step is {step} µs, the bars "
                         f"{bar} µs")
    if bar >= _DAY and not all(_no_gaps(g.index, step) for g in groups.values()):
        return {"*": "daily or longer bars, and base= has missing steps (a market with sessions): moving the "
                     "boundary would change which auction the close is"}, {}
    need = _data_inputs(strategy)
    rules = {c: r for c, r in OHLCV_RULES.items() if c in need}
    for c, r in (aggregate or {}).items():
        rules[c] = r
    missing_base = [c for c in rules if any(c not in g.columns for g in groups.values())]
    if missing_base:
        raise ValueError(f"base= has no column {missing_base[0]!r} to aggregate")
    for g in groups.values():
        for c in rules:
            one_column(g[c], c, "base=")
    origin = times.min()
    why, out = {}, {}
    for f, n in zip([0.0] + fractions, names):
        off = _offset(f, bar, step)
        if f and off == 0:
            why[n] = f"a {_fraction(f)} bar rounds to 0 steps of base="
            continue
        if kind == panel.LONG:
            parts = []
            for k, g in groups.items():
                b = rebuild_bars(g, bar, off, origin, rules)
                each = pd.Index(panel.labels_array([k] * len(b)), dtype=object, tupleize_cols=False)
                b.index = pd.MultiIndex.from_arrays([b.index, each], names=data.index.names)
                parts.append(b)
            frame = pd.concat(parts).sort_index(level=0, kind="stable")
        else:
            frame = rebuild_bars(base, bar, off, origin, rules)
        if prepare is not None:
            extra = prepare(frame)
            if isinstance(extra, pd.DataFrame):
                if not extra.index.equals(frame.index):
                    raise ValueError("prepare= must return columns on the rebuilt bars' own index")
                extra = {c: extra[c] for c in extra.columns}
            for c, v in dict(extra).items():
                frame[c] = np.asarray(v)
        absent = [c for c in need if c not in frame.columns]
        if absent:
            return {"*": f"input `{absent[0]}` has no aggregation rule (aggregate= or prepare=)"}, {}
        out[n] = frame
    return why, out
