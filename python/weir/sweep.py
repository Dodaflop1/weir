"""Parameter sweeps (design 0017, phase 2): ``weir.sweep``.

A parameter is an argument of a factory (D1): ``make(**setting)`` returns a
``@strategy``, ``@portfolio`` or ``@signal``, and each setting compiles to
the ordinary program it would be deployed as. The sweep runs every distinct
program through the same prepare and run steps as ``backtest``, reduces the
engine's raw outputs at once to what the statistics need (D16: the
``stats()`` row, the per-period returns, the closed trades' exit periods and
P&L), and drops the rest. So each row is bit for bit its setting run alone
(D13), whatever the number of workers or the order they finish in.

    sw = weir.sweep(make, data, grid={"key": [0.5, 1.0, 2.0], "atr_period": [10, 14]},
                    reference={"key": 1.0, "atr_period": 10}, periods=365, freq="D")
    sw.table, sw.returns, sw.best(), sw.result(3), sw.program(3), sw.curve(3), sw.report()

Settings run in worker processes (D2): forked where ``fork`` is the
platform's safe default (Linux), spawned elsewhere (Windows, macOS), where
``make`` and ``score`` must be importable functions. ``workers="threads:n"``
runs threads instead, for small sweeps and the Python engine's tests;
``workers=1`` runs in this process.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import math
import os
import pickle
import sys
import threading
import time
import uuid
import warnings
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from . import categories, checks, engine_py, frames, ledger
from .compiler import Layout, Signal, _engine
from .diagnostics import WeirWarning
from .labels import LabelsNotLive, TrainingSet, live_error
from .orders import EXIT2_EMPTY, SCALED_FILL_COLUMNS, Strategy, roll_fills
from .scaling import closed_positions, is_scaled, slot_count
from .portfolio import Portfolio, PortfolioResult
from .relative import from_opening, resampled
from .snapshot import fingerprint as _ir_fingerprint

STATS = ("sharpe", "sharpe_lo", "sharpe_hi", "return_pct", "max_drawdown_pct", "trades", "win_rate_pct",
         "profit_factor", "halves", "ruined")
SCORE_STATS = ("sharpe", "sharpe_lo", "sharpe_hi", "score_mean", "periods")
META = ("fingerprint", "same_as", "error")
# the portfolio outputs `PortfolioResult` reads (its account, its fills and its episodes)
_PORTFOLIO_COLUMNS = ("equity", "cash", "turnover", "rebalanced", "scaled", "clipped", "shortfalls", "weight",
                      "fill_qty", "fill_price", "fill_cost", "fill_reason", "delist_qty", "delist_price",
                      "delist_cost")
_PORTFOLIO_SPLIT_COLUMNS = ("units", "mark")  # and, across a split (design 0020), what its lots left
_LAYOUT_CAP = 4  # layouts kept per process: settings with their own columns each have one


# ----------------------------------------------------------------------------- settings
def _expand(grid, settings) -> tuple[list[dict], list]:
    """(settings in row order, parameter names). A grid is the Cartesian
    product in the dict's key order, the last key varying fastest (§4.1)."""
    if (grid is None) == (settings is None):
        raise TypeError("give the settings as grid={name: [values]} or settings=[{...}, ...] (or a DataFrame), "
                        "one of the two")
    if grid is not None:
        if not isinstance(grid, dict) or not grid:
            raise TypeError("grid= must be a non-empty dict of parameter name -> list of values")
        names = list(grid)
        values = []
        for name, v in grid.items():
            if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
                raise TypeError(f"grid[{name!r}] must be a list of values, not {type(v).__name__}")
            values.append(list(v))
        return [dict(zip(names, combo)) for combo in itertools.product(*values)], names
    if hasattr(settings, "to_dict") and hasattr(settings, "columns"):  # a DataFrame, e.g. random_settings(...)
        return [dict(r) for r in settings.to_dict("records")], list(settings.columns)
    rows, names = [], []
    for s in settings:
        if not isinstance(s, dict):
            raise TypeError(f"settings= must hold dicts of parameter name -> value, not {type(s).__name__}")
        rows.append(dict(s))
        names += [k for k in s if k not in names]
    return rows, names


_NUMBERS = (int, float, np.integer, np.floating)


def _same_value(x, y) -> bool:
    """Whether two parameters are equal, with ``0.0`` and ``-0.0`` told apart (LUC-188): as numbers, and inside
    tuples, lists, dicts and arrays. Any other object is compared by its own ``==``."""
    if x is y:
        return True
    if not bool(x == y):
        return False
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        x, y = x.tolist(), y.tolist()  # one element: a larger array's == has no single answer
    if isinstance(x, _NUMBERS) and isinstance(y, _NUMBERS):
        return x != 0 or math.copysign(1.0, x) == math.copysign(1.0, y)
    if isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
        return all(map(_same_value, x, y))
    if isinstance(x, dict) and isinstance(y, dict):
        return all(_same_value(v, y[k]) for k, v in x.items())
    return True


def _same_setting(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        try:
            if _same_value(a[k], b[k]):
                continue
        except Exception:  # noqa: BLE001 - values that don't compare (arrays): different
            return False
        return False
    return True


def _build(make, setting, recorded: bool = False) -> tuple:
    """``make(**setting)`` as (program, extra columns). ``recorded``: for a sweep in a dataset's ledger (design 0027),
    so a backtest the factory makes is part of it."""
    with ledger.inside(recorded):
        out = make(**setting)
    extra = {}
    if isinstance(out, tuple):
        if len(out) != 2 or not isinstance(out[1], dict):
            raise TypeError("make(**setting) must return a program, or (program, {column name: values})")
        out, extra = out
    if isinstance(out, TrainingSet):
        raise live_error(out.name, "`weir.sweep`")
    if not isinstance(out, Signal):
        raise TypeError(f"make(**setting) must return a @strategy, @portfolio or @signal (or (program, columns)), "
                        f"not {type(out).__name__}")
    return out, extra


def _events_refused(prog):
    """W0501: a sweep of a program with an event input (design 0023) isn't supported yet."""
    from .diagnostics import Diagnostic, WeirError
    names = ", ".join(f"`{n}`" for n, _ in prog.event_inputs)
    return WeirError([Diagnostic(
        "W0501", f"`weir.sweep` doesn't take event inputs yet: `{prog.name}` has {names}",
        prog.event_inputs[0][1].loc,
        "event input", ["design 0023's phase 1 runs event inputs in a program's own `backtest(data, name=table)`; "
                        "a sweep doesn't pass event tables to its settings yet",
                        "run the settings one by one: `make(**setting).backtest(data, name=table)`"])])


def _kind(prog) -> str:
    return "portfolio" if isinstance(prog, Portfolio) else "strategy" if isinstance(prog, Strategy) else "signal"


def _digest(extra: dict) -> bytes:
    """The identity of a setting's own columns (§3, per-setting inputs)."""
    if not extra:
        return b""
    h = hashlib.sha256()
    try:
        for k in sorted(extra, key=str):
            h.update(repr(k).encode())
            h.update(pickle.dumps(extra[k], protocol=4))
    except Exception:  # noqa: BLE001 - unpicklable columns: never shared with another setting
        return os.urandom(16)
    return h.digest()


def _program_key(prog, extra) -> tuple:
    """(dedupe key or None, fingerprint or None). Equal keys mean the same
    program text (compared through its SHA-256, so a collision of the 64-bit
    fingerprint never merges two programs), the same settings outside the
    text that the results read, and the same per-setting columns."""
    text = prog.program_text()
    if text is None:  # a timeframe (design 0018, phase 1): no IR text, no fingerprint; never merged
        return None, None
    fp = _ir_fingerprint(text)
    meta = (_kind(prog), getattr(prog, "capital", None), getattr(prog, "sleeves", None), getattr(prog, "fills", None))
    h = hashlib.sha256(text.encode())
    h.update(repr(meta).encode())
    h.update(_digest(extra))
    return (fp, h.digest()), fp


# ----------------------------------------------------------------------------- the layout
_LAYOUTS: OrderedDict = OrderedDict()
_LAYOUT_LOCK = threading.Lock()


def _input_key(prog) -> tuple:
    """What a layout depends on besides the data: the inputs' names, kinds and
    ticks, the calendar fields, and the class (its defaults: a strategy's or
    portfolio's delisting flags)."""
    return (type(prog).__name__, tuple((n, ty.kind, ty.tick) for n, ty in prog.inputs),
            tuple(map(repr, prog.ir.derived)), categories.uses_of(prog).key())


def _layout(ctx, prog, extra: dict, digest: bytes) -> Layout:
    """The layout for this program's inputs and this setting's columns, laid
    out once per process and shared by every setting with the same ones."""
    fut = getattr(prog, "futures", None)  # design 0038, phase 3: the chain stage's rows depend on the chain's rule
    key = (ctx.token, _input_key(prog), digest,
           None if fut is None else (fut.spec.root, fut.roll.key(), fut.bar_us, repr(fut.calendar)))
    with _LAYOUT_LOCK:
        layout = _LAYOUTS.get(key)
        if layout is not None:
            _LAYOUTS.move_to_end(key)
    if layout is not None:
        if layout.kind is not None:  # W0901 / W0902 read the program too: each program checks, as alone
            prog._panel_warnings(layout.g)
        return layout
    if fut is not None:
        from .futures import sweep_layout
        layout = sweep_layout(prog, ctx.data, {**ctx.cols, **extra}, ctx.engine)
    else:
        layout = prog._prepare(ctx.data, {**ctx.cols, **extra})
    with _LAYOUT_LOCK:
        _LAYOUTS[key] = layout
        while len(_LAYOUTS) > _LAYOUT_CAP:
            _LAYOUTS.popitem(last=False)
    return layout


def _forget(token) -> None:
    with _LAYOUT_LOCK:
        for key in [k for k in _LAYOUTS if k[0] == token]:
            del _LAYOUTS[key]


# ----------------------------------------------------------------------------- the reduction
def closed_trades(entry_px, exit_px, reason, pnl, exit2_px, pnl2, group=None, first=None) -> tuple:
    """(entry positions, exit positions, P&L) of the closed trades, in the
    order ``trades_from_bars`` lists them: the same events, paired the same
    way (an entry's trade closes at the next event if that is an exit), from
    the raw columns. ``group`` (one label per position) keeps events of
    different instruments apart: the columns are then every instrument's rows
    one after the other, and a trade closes only within its instrument.
    ``first``: ``orders.roll_fills.first``."""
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
    present = np.stack([~np.isnan(exit_px[fill]) & ~(on_close & has_entry), has_entry, has_entry & on_close,
                        has_exit2[fill]], axis=1)
    slot = np.broadcast_to(np.arange(4), present.shape)[present]
    bar = np.broadcast_to(fill[:, None], present.shape)[present]
    is_entry = slot == 1
    entries = np.flatnonzero(is_entry)
    nxt = entries + 1
    closed = nxt < len(slot)
    at = np.flatnonzero(closed)
    ok = ~is_entry[nxt[at]]
    if group is not None:
        ok &= group[bar[nxt[at]]] == group[bar[entries[at]]]
    closed[at] = ok
    e, x = bar[entries[closed]], bar[nxt[closed]]
    second = slot[nxt[closed]] == 3
    p = np.where(second, np.asarray(pnl2, dtype=float)[x], np.asarray(pnl, dtype=float)[x])
    return e, x, p


def _period_map(index, freq) -> np.ndarray:
    """Each bar's period: its position on the grid ``resample(freq)`` makes."""
    import pandas as pd

    T = len(index)
    if not (isinstance(index, pd.DatetimeIndex) and freq):
        return np.arange(T, dtype=np.int64)
    order = np.argsort(index.asi8, kind="stable")
    first = resampled(pd.Series(np.arange(T, dtype=float), index=index[order]), freq, "min").to_numpy()
    ok = ~np.isnan(first)
    pos, starts = np.flatnonzero(ok), first[ok].astype(np.int64)
    out = np.empty(T, dtype=np.int64)
    out[order] = pos[np.searchsorted(starts, np.arange(T), side="right") - 1]
    return out


class _Last:
    """``e.resample(freq).last()`` with the bins worked out once per index.

    Every setting's equity has the same index, and pandas spends most of a
    resample building its bins (for business days, one date at a time). The
    bins of each index seen (the whole history, and ``stats()``'s two halves)
    come from pandas once; after that, each bin's value is the same element
    ``last()`` picks, its last non-NaN value, so the result is the same series
    bit for bit. An index out of time order goes to pandas every time."""

    def __init__(self, freq, resample=None):
        self.freq = freq
        self.binned = resample or (lambda e, how: resampled(e, freq, how))  # a dataset's grid has its own (design 0027)
        self.bins: OrderedDict = OrderedDict()

    def __call__(self, e):
        import pandas as pd

        idx = e.index
        n = len(idx)
        if n == 0 or not idx.is_monotonic_increasing:
            return self.binned(e, "last")
        key = (n, idx.asi8[0], idx.asi8[-1])
        got = self.bins.get(key)
        if got is not None:
            self.bins.move_to_end(key)
        else:
            pos = pd.Series(np.arange(n, dtype=np.float64), index=idx)
            first, last = self.binned(pos, "min"), self.binned(pos, "max")
            ok = np.flatnonzero(first.notna().to_numpy())
            got = self.bins[key] = (first.index, ok, first.to_numpy()[ok].astype(np.int64),
                                    last.to_numpy()[ok].astype(np.int64))
            while len(self.bins) > 16:  # a ruined setting's equity stops early: an index of its own
                self.bins.popitem(last=False)
        labels, ok, starts, ends = got
        v = e.to_numpy(dtype=np.float64)
        latest = np.maximum.accumulate(np.where(np.isnan(v), -1, np.arange(n)))
        p = latest[ends]
        hit = p >= starts
        out = np.full(len(labels), np.nan)
        out[ok[hit]] = v[p[hit]]
        return pd.Series(out, index=labels, name=e.name)


def _ruin_returns(r, equity, pm):
    """A ruined account's returns (``stats()``'s ``ruined``): -100% in the
    period of the first bar whose equity is zero or below, and 0 in every
    later period (the account is gone and earns nothing)."""
    k = np.flatnonzero(equity.to_numpy() <= 0.0)
    if not len(k):
        return r
    p = int(pm[k[0]])
    r = r.copy()
    r.iloc[p] = -1.0
    r.iloc[p + 1:] = 0.0
    return r


def period_returns(equity, freq, last=None):
    """§4.1: ``equity.resample(freq).last().ffill().pct_change()``, the series
    ``stats()`` takes its Sharpe ratio from (per bar without a DatetimeIndex)."""
    import pandas as pd

    e = equity
    if isinstance(e.index, pd.DatetimeIndex) and freq:
        e = resampled(e, freq, "last") if last is None else last(e)
    return e.ffill().pct_change()


def _score_overlap(score) -> tuple:
    """A score's ``(horizon, overlap)`` (design 0030 D12): the attributes
    ``ic_series`` sets, or a score function of the user's own; ``(None,
    "hansen_hodrick")`` without them."""
    from .overfitting import OVERLAPS, _check_horizon

    h = _check_horizon(getattr(score, "horizon", None))
    ov = getattr(score, "overlap", "hansen_hodrick")
    if ov not in OVERLAPS:
        raise ValueError(f"the score's overlap must be one of {', '.join(map(repr, OVERLAPS))}, not {ov!r}")
    if ov == "skip" and h is None:
        raise ValueError("the score's overlap is \"skip\", which needs a horizon")
    return h, ov


def _overlap_warning(score) -> str | None:
    """W0977's text when this score's interval assumes independent periods it may not have, else None."""
    h, ov = _score_overlap(score)
    if ov == "iid" and (h is None or h > 1):
        return ("W0977: the score's interval is forced to treat its periods as independent (overlap=\"iid\")"
                + ("" if h is None else f", but each reads {h} periods ahead, so consecutive periods overlap")
                + "; the interval is too narrow. Drop overlap=\"iid\" for the Hansen–Hodrick interval")
    if h is None and getattr(score, "_ic_series", False):
        return ("W0977: the score's horizon is unknown, so its interval assumes independent periods; ICs "
                "against forward returns of more than one period overlap, and that interval then excludes zero "
                "far more often than it says. Give ic_series(fwd, horizon=h), h the periods fwd looks ahead "
                "(horizon=1 if they don't overlap)")
    return None


def _skip_periods(full, horizon: int):
    """``overlap="skip"``'s periods: every ``horizon``-th one, from the first finite one."""
    ok = np.flatnonzero(np.isfinite(full))
    return full[ok[0]::horizon] if len(ok) else full[:0]


def _score_short(series, horizon=None, overlap: str = "hansen_hodrick") -> bool:
    """Whether a score is too short for an interval at its horizon (design 0030
    §14): fewer than two horizons of finite periods, or, with ``"skip"``,
    fewer than two finite periods to skip to. Exactly the rows whose interval
    ``_score_stats`` makes NaN for it, and the rows W0977 counts."""
    if horizon is None or horizon == 1 or overlap == "iid":
        return False
    full = np.asarray(series, dtype=np.float64)
    if int(np.isfinite(full).sum()) < 2 * horizon:
        return True
    return overlap == "skip" and int(np.isfinite(_skip_periods(full, horizon)).sum()) < 2


def _score_stats(series, periods: int, horizon=None, overlap: str = "hansen_hodrick") -> dict:
    """A signal's row: its score treated as a return series (§3). With a
    ``horizon`` (design 0030 D12), the interval reads the overlap: the
    first term of the Sharpe ratio's variance scaled by the Hansen–Hodrick
    ratio, corrected for the sample's length, with Student's t critical
    value (``overlap="hansen_hodrick"``; ``_overlap_se``), NaN below two
    horizons of periods; or the interval from every ``horizon``-th period
    alone, counted from the first finite one (``"skip"``: the whole row, its
    Sharpe ratio, mean and period count included, comes from those periods).
    The interval is NaN exactly where ``_score_short`` says so."""
    import pandas as pd

    from .overfitting import _overlap_se

    r = pd.Series(series).astype(float)
    full = r.to_numpy()
    r = r[np.isfinite(r)]
    n = len(r)
    sd = r.std(ddof=1) if n > 1 else 0.0
    sr = r.mean() / sd if sd > 0 else math.nan
    crit = 1.96
    if horizon is None or horizon == 1 or overlap == "iid":
        se = math.sqrt((1 + 0.5 * sr ** 2) / max(1, n))
    elif overlap == "skip":  # the row from every horizon-th period alone: independent periods, fewer of them
        row = _score_stats(pd.Series(_skip_periods(full, horizon)), periods)
        if _score_short(full, horizon, overlap):
            row["sharpe_lo"] = row["sharpe_hi"] = math.nan
        return row
    else:  # NaN below two horizons of periods (the sweep warns W0977 once)
        se, crit = _overlap_se(full, sr, horizon)
    k = math.sqrt(periods)
    return {"sharpe": float(sr * k), "sharpe_lo": float((sr - crit * se) * k),
            "sharpe_hi": float((sr + crit * se) * k), "score_mean": float(r.mean()) if n else math.nan,
            "periods": int(n)}


def _panel_frame(layout: Layout):
    """What every panel strategy's reduction reads from the (sparse) grid, once
    per layout: the long row of each timestamp's lowest present lane and the
    account's time index (as ``PanelResult.equity`` has them), and the long
    rows lane by lane in time order, with each one's lane and grid row."""
    import pandas as pd

    got = layout.cache.get("panel")
    if got is None:
        g, long = layout.g, layout.long
        r = g.first_rows
        level0 = long.level0 if isinstance(long.level0, pd.Index) else np.asarray(long.level0)
        times = pd.Index(level0[r], name=getattr(long.index, "names", [None])[0])
        rank = np.empty(len(g.t), dtype=np.intp)  # each long row's position lane by lane, in time order
        rank[g.by_lane] = np.arange(len(g.t))
        got = layout.cache["panel"] = (r, times, rank)
    return got


def _single_index(layout: Layout, T: int):
    import pandas as pd

    idx = layout.index
    return pd.RangeIndex(T) if idx is None or isinstance(idx, frames.Native) else idx


def _sampler(layout: Layout, freq) -> _Last:
    got = layout.cache.get(("last", freq))
    if got is None:
        got = layout.cache[("last", freq)] = _Last(freq)
    return got


def _pmap(layout: Layout, index, freq):
    pm = layout.cache.get(("pmap", freq))
    if pm is None or len(pm) != len(index):
        pm = layout.cache[("pmap", freq)] = _period_map(index, freq)
    return pm


# the strategy outputs a panel's reduction reads (the account's equity and the trade columns); the second exit's
# only where the broker has one (design 0016)
_PANEL_STRATEGY_COLUMNS = ("account_equity", "entry_price", "exit_price", "exit_reason", "trade_pnl")
_EXIT2_COLUMNS = ("exit2_price", "exit2_pnl", "exit2_reason")  # the reason: W0934 names the fill (design 0028)
# a capacity broker's trades close only when flat (design 0021, §3.3): the walk reads these too
_CAPACITY_TRADE_COLUMNS = ("entry_qty", "exit_qty", "exit2_qty")


def capacity_closed_trades(col, group=None, split=None) -> tuple:
    """``closed_trades`` for a capacity broker (design 0021, §3.3): the same
    walk as ``Result.trades`` (``orders.walk_trades``), whose trades close
    only when flat. ``col(name)`` gives a column; ``split``, for a broker
    that rescales across splits (design 0020), each position's split."""
    from .orders import _summary, walk_trades

    cols = [np.asarray(col(n), dtype=float) for n in ("entry_price", "exit_price", "entry_qty", "exit_reason",
                                                      "trade_pnl", "exit2_price", "exit2_reason", "exit2_pnl",
                                                      "exit_qty", "exit2_qty")]
    closed, _ = walk_trades(*cols, group=group, split=split)
    rows = [_summary(tr, cols[2]) for tr in closed]
    e = np.array([r["entry_bar"] for r in rows], dtype=np.int64)
    x = np.array([r["exit_bar"] for r in rows], dtype=np.int64)
    p = np.array([r["pnl"] for r in rows], dtype=float)
    return e, x, p


def _portfolio_columns(prog) -> tuple:
    return _PORTFOLIO_COLUMNS + (_PORTFOLIO_SPLIT_COLUMNS if prog.splits else ())


def _outputs(prog, layout: Layout):
    """The outputs ``reduce_outputs`` reads, as indices for the long entry
    point's output selection (design 0017, phase 5), or None for every
    output: a panel strategy's account equity and trade columns, a panel
    portfolio's ``PortfolioResult`` columns. The engine computes the others
    but doesn't store them. One instrument, and a signal (its score reads
    the whole output), store every output, as a backtest does."""
    if layout.kind is None or prog.output_names is None:
        return None
    pos = {n: j for j, n in enumerate(prog.output_names)}
    if isinstance(prog, Portfolio):
        names = _portfolio_columns(prog)
    elif isinstance(prog, Strategy):
        names = _PANEL_STRATEGY_COLUMNS + tuple(n for n in _EXIT2_COLUMNS if n in pos)
        if getattr(prog, "capacity", None) is not None:  # design 0021: partial exits (§3.3)
            names += _CAPACITY_TRADE_COLUMNS
        if is_scaled(pos):  # design 0036, phase 5
            names += tuple(n for n in SCALED_FILL_COLUMNS if n in pos and n not in names)
    else:
        return None
    if not all(n in pos for n in names):  # e.g. a strategy without sleeves: the reduction says why it can't run
        return None
    return [pos[n] for n in names]


def _positions(prog, outputs) -> dict:
    """Each output's row in the engine's outputs: by index, or, for an output
    selection, by place in it."""
    if outputs is None:
        return {n: j for j, n in enumerate(prog.output_names)}
    return {prog.output_names[j]: m for m, j in enumerate(outputs)}


def reduce_outputs(prog, layout: Layout, out: np.ndarray, *, periods=252, freq="B", score=None,
                   outputs=None, absent_fills=None) -> dict:
    """§4.1 step 4: from the engine's raw outputs to the setting's row,
    without a ``Result`` or ``PanelResult``: ``stats`` (``stats()``'s own dict,
    by ``weir.research.stats`` on the same equity and trade P&L), ``returns``
    (per period), ``exit_period`` of the closed trades (a position on the
    returns' grid; their P&L goes into ``stats`` and is not kept), and
    ``equity`` (the per-bar curve). ``outputs``: the output selection ``out``
    was run with (``_outputs``), None when it holds every output.
    ``absent_fills``: a portfolio's fills in instruments without a row."""
    import pandas as pd

    from .research import _stats

    if isinstance(prog, Portfolio):
        pos = _positions(prog, outputs)
        names = list(_portfolio_columns(prog))
        sel = [pos[n] for n in names]
        if layout.kind is None:
            T = out.shape[1]
            times = _single_index(layout, T)
            mi = layout.cache.get("pf_index")
            if mi is None:
                mi = layout.cache["pf_index"] = pd.MultiIndex.from_arrays([times, [prog.name] * T])
            bars = pd.DataFrame(out[sel].T, columns=names, index=mi, copy=False)
            res = PortfolioResult(bars, prog, np.arange(T), np.zeros(T, dtype=np.int64), [prog.name], times,
                                  **prog._split_inputs_single(layout))
        else:
            g, long = layout.g, layout.long
            bars = pd.DataFrame(out[sel].T, columns=names, index=long.index,
                                copy=False)
            res = PortfolioResult(bars, prog, g.t, g.lane, list(g.lanes), long.level0, absent_fills=absent_fills or (),
                                  **prog._split_inputs(long.src))
        equity = res.equity
        pnl = res.trades["pnl"].to_numpy(dtype=float)
        rows = res._times.get_indexer(pd.Index(res.trades["exit_time"])) if len(pnl) else np.zeros(0, np.int64)
        last = _sampler(layout, freq)
        if prog.fills == "close":  # Portfolio.backtest's warning (its text, kept in step by hand)
            warnings.warn(f"W0907: `{prog.name}` fills at the close its weights read (fills=\"close\"): an "
                          "optimistic baseline no live process can trade; the default fills at the next open",
                          WeirWarning, stacklevel=2)
        res._warn()  # W0904-W0906
        checks.warn(checks.portfolio_fills(res.bars, layout.cache.get("checks")))  # W0934
        # PortfolioResult.stats(), with the bins cached
        st = from_opening(_stats(equity, pnl, res.capital, periods=periods, freq=freq, last=last), equity, res.capital,
                          freq, last)
        pm = _pmap(layout, equity.index, freq)
        r = period_returns(equity, freq, last)
        if st.get("ruined") is not None:
            r = _ruin_returns(r, equity, pm)
        return {"stats": st, "returns": r, "exit_period": pm[rows].astype(np.int32), "equity": equity}

    if not isinstance(prog, Strategy):  # a signal: the score is its performance series
        if layout.kind is None:
            value = prog._shape(out, layout.cache["labels"])
        else:
            res = out
            if prog.output_names is None:
                value = pd.Series(res[0], index=layout.long.own_index, name=prog.name)
            else:
                value = pd.DataFrame(res.T, columns=list(prog.output_names), index=layout.long.own_index, copy=False)
        series = pd.Series(score(value))
        h, ov = _score_overlap(score)
        return {"stats": _score_stats(series, periods, h, ov), "returns": series.astype(float),
                "short": _score_short(series.astype(float).to_numpy(), h, ov),
                "exit_period": np.zeros(0, np.int32), "equity": None}

    pos = _positions(prog, outputs)
    # what a capacity broker holds changes on a split's bar too (design 0020)
    split = (np.asarray(layout.arrays[[n for n, _ in prog.inputs].index(prog.SPLIT_INPUT)] if layout.kind is None
                        else layout.long.src[prog.SPLIT_INPUT], dtype=float)
             if prog.splits and (prog.capacity is not None or is_scaled(pos)) else None)
    if layout.kind is None:
        T = out.shape[1]

        def col(n):
            j = pos.get(n)
            return out[j] if j is not None else np.full(T, EXIT2_EMPTY[n])

        index = _single_index(layout, T)
        equity = pd.Series(out[pos["equity"]], index=index, name="equity")
        checks.warn(checks.strategy_fills(col, layout.cache.get("checks"), prog.capacity,  # W0934
                                          slots=slot_count(pos)))
        if is_scaled(pos):  # design 0036, phase 5: a trade is a position, from flat to flat
            _, x, pnl = closed_positions(col, pos, split=split)
        elif prog.capacity is not None:
            _, x, pnl = capacity_closed_trades(col, split=split)
        else:
            rolls = roll_fills(lambda n: out[pos[n]] if n in pos else None)  # a futures strategy's (design 0038)
            exit2 = (col("exit2_price"), col("exit2_pnl")) if rolls is None else rolls.exit2[::2]
            _, x, pnl = closed_trades(col("entry_price"), col("exit_price"), col("exit_reason"), col("trade_pnl"),
                                      *exit2, first=None if rolls is None else rolls.first)
        capital = prog.sleeve
        rows = x
    else:
        if not prog.sleeves:
            raise ValueError(f"`{prog.name}` got several instruments (a panel), but has no sleeves")
        g = layout.g
        if len(g.lanes) > prog.sleeves:
            raise ValueError(f"`{prog.name}` has {prog.sleeves} sleeves, but the panel has {len(g.lanes)} "
                             f"instruments; each instrument needs a sleeve of its own")
        first, times, rank = _panel_frame(layout)
        equity = pd.Series(out[pos["account_equity"]][first], index=times, name="equity")
        # only the rows with a fill make events: those rows, lane by lane in time order (closed_trades pairs
        # the same events as on every row, and a panel has far fewer fills than rows)
        fill = ~(np.isnan(out[pos["entry_price"]]) & np.isnan(out[pos["exit_price"]]))
        if "exit2_price" in pos:
            fill |= ~np.isnan(out[pos["exit2_price"]])
        if split is not None:
            fill |= split != 1.0
        at = np.flatnonzero(fill)
        at = at[np.argsort(rank[at], kind="stable")]
        lane_lm, t_lm = g.lane[at], g.t[at]

        def col(name):
            j = pos.get(name)
            return out[j][at] if j is not None else np.full(len(at), EXIT2_EMPTY[name])

        checks.warn(checks.strategy_fills(col, layout.cache.get("checks"), prog.capacity, at,  # W0934
                                          slots=slot_count(pos)))
        if is_scaled(pos):
            e, x, pnl = closed_positions(col, pos, group=lane_lm, split=None if split is None else split[at])
        elif prog.capacity is not None:
            e, x, pnl = capacity_closed_trades(col, group=lane_lm, split=None if split is None else split[at])
        else:
            e, x, pnl = closed_trades(col("entry_price"), col("exit_price"), col("exit_reason"), col("trade_pnl"),
                                      col("exit2_price"), col("exit2_pnl"), group=lane_lm)
        order = np.lexsort((e, lane_lm[e], t_lm[e]))  # PanelResult.trades: by entry time, then lane
        pnl, x = pnl[order], x[order]
        capital = prog.capital
        rows = t_lm[x]
    last = _sampler(layout, freq)
    st = from_opening(_stats(equity, pnl, capital, periods=periods, freq=freq, last=last), equity, capital, freq, last)
    pm = _pmap(layout, equity.index, freq)
    r = period_returns(equity, freq, last)
    if st.get("ruined") is not None:
        r = _ruin_returns(r, equity, pm)
    return {"stats": st, "returns": r, "exit_period": pm[rows].astype(np.int32), "equity": equity}


# ----------------------------------------------------------------------------- workers
class _Context:
    """What every worker needs for one sweep. Under ``spawn`` it is pickled
    once per worker process (the pool's initializer), not once per task."""

    def __init__(self, token, make, data, cols, engine, score, periods, freq, keep, local_top):
        self.token, self.make, self.data, self.cols, self.engine = token, make, data, cols, engine
        self.score, self.periods, self.freq, self.keep, self.local_top = score, periods, freq, keep, local_top
        self.recorded = False  # on a tracked dataset (design 0027)
        self.ledger = None  # and its grid, when its periods aren't the sweep's


_CONTEXTS: dict = {}
_LOCAL_TOP: dict = {}  # token -> min-heap of the best (sharpe, -row) keys this process has run


def _quiet_engine_warning() -> None:
    """A worker never repeats the parent's warning that the Rust engine didn't load (the parent gave it)."""
    from . import engine_rust
    engine_rust._warned = True


def _init_worker(ctx) -> None:
    _quiet_engine_warning()
    _CONTEXTS[ctx.token] = ctx


def _init_worker_from_file(path) -> None:
    """A spawned worker's context, read from the file the parent wrote it to.

    Not sent as the pool's initializer argument: that goes into the pipe a new
    worker is started through, before the worker imports the main script, and
    on Windows and Python 3.11 the parent holds that pipe's read end while it
    writes. A context larger than the pipe's buffer (the data is in it) then
    blocks the parent for ever if the worker dies first (an unguarded script)."""
    _quiet_engine_warning()
    with open(path, "rb") as f:
        ctx = pickle.load(f)
    _CONTEXTS[ctx.token] = ctx


def _key(sharpe, row):
    return None if sharpe is None or math.isnan(sharpe) else (float(sharpe), -row)


def _run_one(ctx, row, setting, built, threshold) -> dict:
    """One setting: build (unless given), lay out (shared), run, reduce."""
    try:
        prog, extra = built if built is not None else _build(ctx.make, setting, ctx.recorded)
        layout = _layout(ctx, prog, extra, _digest(extra))
        sel = _outputs(prog, layout)  # a panel stores only the columns the reduction reads (phase 5)
        absent = prog._absent_fills() if isinstance(prog, Portfolio) else None
        out = prog._run(layout, _engine(ctx.engine, prog.ir), outputs=sel, absent_fills=absent)
        prog._data_warnings(layout)  # W0930-W0933: checked once per layout, warned as each setting alone would
        red = reduce_outputs(prog, layout, out, periods=ctx.periods, freq=ctx.freq, score=ctx.score, outputs=sel,
                             absent_fills=absent)
    except Exception as e:  # noqa: BLE001 - reported in the row's `error` column
        return {"row": row, "error": f"{type(e).__name__}: {e}"}
    r = red["returns"]
    res = {"row": row, "stats": red["stats"], "ret_index": r.index, "ret": r.to_numpy(dtype=np.float64),
           "exits": _counts(red["exit_period"]), "short": bool(red.get("short", False))}
    key = _key(red["stats"]["sharpe"], row)
    eq = red["equity"]
    if ctx.ledger is not None and eq is not None:
        res["ledger"] = ctx.ledger.returns(eq)
    if ctx.keep and eq is not None and key is not None and (threshold is None or key > threshold):
        send = True
        if ctx.local_top:  # a bounded heap per worker process: only a curve in its own top `keep` can be kept
            heap = _LOCAL_TOP.setdefault(ctx.token, [])
            if len(heap) < ctx.keep:
                heapq.heappush(heap, key)
            else:
                send = heapq.heappushpop(heap, key) != key
        if send:
            res["curve"] = (eq.to_numpy(dtype=np.float64), eq.index)
    return res


def _counts(exit_period) -> tuple:
    """The trades closed per period, sparse: (periods, counts), int32 each.
    Walk-forward's ``min_trades`` reads nothing else, and a setting can close
    tens of thousands of trades, so the trades themselves are not kept."""
    p, c = np.unique(exit_period, return_counts=True)
    return p.astype(np.int32), c.astype(np.int32)


def _gathered(row, capture, fn, *args) -> tuple:
    """``(fn(*args), [(row, category, message)])``: the warnings it gave. On
    threads (``capture`` False) only the data checks' (design 0028) are
    gathered, through their own per-thread list: ``warnings.catch_warnings``
    changes process-wide state, so the others are left to Python's filters."""
    if capture:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fn(*args)
        return out, [(row, w.category, str(w.message)) for w in caught]
    with checks.collecting() as found:
        out = fn(*args)
    return out, [(row, WeirWarning, m) for m in found]


def _run_chunk(token, items, threshold, capture):
    """A worker's task: a few settings, with each setting's warnings as (row, category, message)."""
    ctx = _CONTEXTS[token]
    out = []
    seen = {}
    for row, setting, built in items:
        res, warned = _gathered(row, capture, _run_one, ctx, row, setting, built, threshold)
        out.append(res)
        seen.update(dict.fromkeys(warned))
    return out, list(seen)


class _Warnings:
    """The settings' warnings, shown once per code at the end of the sweep
    (a message without a code: once per text), with the first setting that
    gave it and how many did."""

    def __init__(self):
        self.by_code: dict = {}

    def update(self, warned) -> None:
        import re

        for row, category, message in warned:
            m = re.match(r"(W\d{4})\b", message)
            key = (category, m.group(1) if m else message)
            got = self.by_code.get(key)
            if got is None:
                self.by_code[key] = [row, message, {row}]
            else:
                got[2].add(row)
                if row < got[0]:
                    got[0], got[1] = row, message

    def emit(self, stacklevel: int) -> None:
        for (category, _), (row, message, rows) in self.by_code.items():
            n = len(rows)
            where = f"setting {row}" if n == 1 else f"setting {row}, and {n - 1} more of the sweep's settings"
            warnings.warn(f"{message} [{where}]", category, stacklevel=stacklevel + 1)


def _workers(workers) -> tuple[str, int]:
    """("inline" | "threads" | "processes", n)."""
    if workers is None:
        return "processes", max(1, os.cpu_count() or 1)
    if isinstance(workers, str):
        name, _, n = workers.partition(":")
        if name != "threads":
            raise ValueError(f"workers={workers!r}: give a number of processes, or \"threads:n\"")
        n = int(n) if n else max(1, os.cpu_count() or 1)
        if n < 1:
            raise ValueError("workers= needs at least one worker")
        return "threads", n
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError(f"workers= must be a whole number of at least 1, or \"threads:n\", not {workers!r}")
    return ("inline", 1) if workers == 1 else ("processes", int(workers))


def _start_method(method) -> str:
    import multiprocessing as mp

    if method is None:
        # fork shares the parent's layout copy-on-write; it is the safe default only on Linux
        # (macOS's system libraries are not fork-safe, and Windows has no fork)
        return "fork" if sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods() else "spawn"
    if method not in mp.get_all_start_methods():
        raise ValueError(f"start_method={method!r} is not available here; use one of {mp.get_all_start_methods()}")
    return method


# ----------------------------------------------------------------------------- the sweep
def sweep(make, data=None, *, grid=None, settings=None, reference=None, score=None, periods: int = 252,
          freq: str | None = "B", workers=None, start_method: str | None = None, chunk: int | None = None,
          keep: int = 20, engine: str | None = None, errors: str = "record", columns: dict | None = None
          ) -> "SweepResult":
    """Run ``make(**setting)`` for every setting on ``data`` (design 0017, D1–D6, D13, D16).

    ``make``: a function whose arguments are the parameters, returning a
    ``@strategy``, a ``@portfolio`` or a ``@signal``, or ``(program,
    columns)`` when a setting needs columns computed in Python (added to that
    setting's data). ``data``: what ``backtest`` takes (one instrument's
    frame, or a long or wide panel); ``columns``: extra columns for every
    setting, as ``backtest``'s keywords.

    ``grid``: a dict of lists, run as their Cartesian product (the last key
    varies fastest); or ``settings``: a list of dicts or a DataFrame (e.g.
    ``weir.research.random_settings(space, n, seed)``). ``reference``: the
    published setting, reported with its percentile; a reference that is not
    among the settings is added as the last row.

    ``periods`` and ``freq`` are ``stats()``'s: each row is the setting's
    ``stats(periods, freq)``, and ``returns`` its equity resampled to
    ``freq`` (D6). A signal needs ``score``: a function from its
    ``backtest`` output to a per-period series (e.g. ``ic_series(fwd)``).

    ``workers``: a number of processes (default: one per CPU; 1 runs in this
    process), or ``"threads:n"``. ``start_method``: ``"fork"`` (default on
    Linux) or ``"spawn"`` (default elsewhere, where ``make`` and ``score``
    must be importable module-level functions). ``chunk``: settings per task
    (default: up to 10). ``keep``: the per-bar equity curves kept, of the
    best settings by Sharpe (D16). ``errors``: ``"record"`` (a failing
    setting gets an ``error`` and no statistics) or ``"raise"``.

    Returns a :class:`SweepResult`. Every row equals its setting run alone,
    ``make(**s).backtest(data).stats(periods, freq)``, bit for bit (D13)."""
    frames.whole_table(data, "a sweep")
    import pandas as pd

    if errors not in ("record", "raise"):
        raise ValueError(f"errors= must be \"record\" or \"raise\", not {errors!r}")
    if not callable(make):
        raise TypeError("make must be a function of the parameters returning a program")
    if keep is None or isinstance(keep, bool) or not isinstance(keep, (int, np.integer)) or keep < 0:
        raise ValueError(f"keep= must be a whole number of at least 0, not {keep!r}")
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1):
        raise ValueError(f"chunk= must be a whole number of at least 1, not {chunk!r}")
    if isinstance(make, TrainingSet):
        raise live_error(make.name, "`weir.sweep`")
    rows, names = _expand(grid, settings)
    ref_row = None
    if reference is not None:
        if not isinstance(reference, dict):
            raise TypeError("reference= must be a dict of parameter name -> value")
        ref_row = next((i for i, s in enumerate(rows) if _same_setting(s, reference)), None)
        if ref_row is None:
            rows.append(dict(reference))
            ref_row = len(rows) - 1
            names += [k for k in reference if k not in names]
    if not rows:
        raise ValueError("no settings to run")
    clash = [n for n in names if n in STATS + SCORE_STATS + META]
    if clash:
        raise ValueError(f"parameter name {clash[0]!r} is also a column of the sweep's table; rename the argument")
    mode, n_workers = _workers(workers)
    method = _start_method(start_method) if mode == "processes" else None
    cols = dict(columns or {})
    token = uuid.uuid4().hex
    data, recorder = ledger.enter(None, data, cols)
    ctx = _Context(token, make, data, cols, engine, score, periods, freq, keep, mode == "processes")
    if recorder is not None:
        ctx.recorded, ctx.ledger = True, recorder.reducer(freq)
    n = len(rows)
    errs: list = [None] * n
    same_as: list = [None] * n
    fps: list = [None] * n
    results: list = [None] * n
    keys: list = [(None, None)] * n  # each distinct setting's fingerprint and hash, for a dataset's ledger
    kind = None
    assembly = _Assembly(n, keep)
    msgs = _Warnings()

    def failed(i, e):
        if errors == "raise":
            raise e
        errs[i] = f"{type(e).__name__}: {e}"

    # each setting is built here (D1), so equal programs run once (§4.1 step 2); the distinct ones go to
    # the workers as they are found, so building overlaps running
    seen: dict = {}
    _CONTEXTS[token] = ctx
    runner = _Dispatcher(ctx, mode, n_workers, method, chunk, n, assembly, results, errs, errors, rows, msgs)
    try:
        for i, s in enumerate(rows):
            try:
                built = _build(make, s, ctx.recorded)
            except LabelsNotLive:  # a training set (design 0030): what is swept is wrong, not this setting
                raise
            except Exception as e:  # noqa: BLE001
                failed(i, e)
                continue
            own = [n for n, d in built[0].event_inputs  # a futures chain's rolls are its own (design 0038, phase 3)
                   if not (getattr(built[0], "futures", None) is not None and getattr(d, "actions", False))]
            if own:  # the sweep's own limits, not this setting's: raised, never recorded
                raise _events_refused(built[0])
            try:
                k = _kind(built[0])
                if kind is not None and k != kind:
                    raise TypeError(f"setting {i} gives a {k}, but the sweep's first setting a {kind}")
                key, fps[i] = _program_key(*built)
                if recorder is not None:
                    keys[i] = ledger.setting_key(key, fps[i], built, cols)
            except Exception as e:  # noqa: BLE001
                failed(i, e)
                continue
            if kind is None:
                kind = k
                if k == "signal" and score is None:  # the sweep's own arguments, not this setting: raised
                    raise TypeError("a sweep of a signal needs score=: a function from the signal's values to a "
                                    "per-period series, e.g. weir.research.ic_series(forward_returns)")
                if k == "signal":
                    text = _overlap_warning(score)  # once per sweep (design 0030 D12)
                    if text is not None:
                        warnings.warn(text, WeirWarning, stacklevel=2)
            if key is not None and key in seen:
                same_as[i] = seen[key]
                continue
            if key is not None:
                seen[key] = i
            runner.add(i, s, built)
        runner.finish()
    except BaseException:
        runner.close(failed=True)  # don't wait on workers that may be dead or half started
        raise
    finally:
        runner.close()
        _CONTEXTS.pop(token, None)
        _LOCAL_TOP.pop(token, None)
        _forget(token)
    msgs.emit(stacklevel=2)
    res = SweepResult._assemble(make, data, cols, engine, score, periods, freq, kind or "strategy", rows, names,
                                ref_row, results, errs, same_as, fps, assembly)
    if res.horizon is not None and res.horizon > 1 and res.overlap != "iid":
        from .overfitting import _short_score_warning
        short = sum(res._short)  # the rows whose interval _score_stats made NaN as too short (_score_short)
        if short:
            warnings.warn(_short_score_warning(short, res.horizon, "the score"), WeirWarning, stacklevel=2)
    if recorder is not None:
        recorder.sweep(res, results, keys)
        res._recorder = recorder
    return res


def _take(ctx, got, assembly, results, errs, errors, rows):
    for res in got:
        i = res["row"]
        if "error" in res:
            if errors == "raise":  # the setting alone, here, raises the real exception
                prog, extra = _build(ctx.make, rows[i], ctx.recorded)
                with ledger.inside():
                    prog.backtest(ctx.data, engine=ctx.engine, **{**ctx.cols, **extra})
                raise RuntimeError(f"setting {i} {rows[i]} failed: {res['error']}")
            errs[i] = res["error"]
            continue
        curve = res.pop("curve", None)
        assembly.place(i, res)  # row i is setting i, whatever order the workers finish in
        results[i] = res
        assembly.offer(i, res["stats"]["sharpe"], curve)


_MAIN_GUARD = ("Under start_method=\"spawn\" (the default on Windows and macOS) each worker imports the main "
               "script, so a script that starts the sweep at its top level must guard it with "
               "`if __name__ == \"__main__\":`.")


def _remove_file(path) -> None:
    try:
        os.remove(path)
    except OSError:  # still open somewhere (Windows), or already gone: left in the temporary directory
        pass


_STOP_SECONDS = 10.0  # how long a pool's ended workers have to go before they are killed


def _stop_pool(pool) -> None:
    """Stop a process pool after a failure without waiting for its queued
    tasks: cancel them, end the live workers, then wait for the workers and
    the pool's management thread to finish, so neither outlives the call.

    ``shutdown(wait=False)`` alone leaves the management thread running, and
    a later ``fork`` can copy a lock that thread holds: the next forked pool's
    worker then deadlocks at start and the parent waits for ever. It also
    leaves the workers to be reaped by that thread, so they can still be
    listed as alive when the call returns. The thread is taken before the
    shutdown, which forgets it. The workers are dead, so the joins are quick;
    their timeouts only bound a worker that ignores ``terminate``, which is
    then killed (a worker that died while starting can leave
    ``shutdown(wait=True)`` waiting for ever on Windows, which is why the pool
    isn't shut down waiting).

    A worker ended while it was sending a result leaves part of a message in
    the results pipe, and the management thread waits for the rest. This
    process holds the pipe's sending end too, so that read would never end:
    the thread would stay, and Python joins it at exit, so the program would
    never exit. Closing our sending end once the workers are gone ends the
    read; only workers send on it."""
    processes = list((getattr(pool, "_processes", None) or {}).values())
    thread = getattr(pool, "_executor_manager_thread", None)
    sender = getattr(getattr(pool, "_result_queue", None), "_writer", None)
    pool.shutdown(wait=False, cancel_futures=True)
    for p in processes:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:  # noqa: BLE001 - already gone
            pass
    deadline = time.monotonic() + _STOP_SECONDS  # for all of them together
    for p in processes:
        try:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
            if p.is_alive():  # it handles or ignores SIGTERM (a handler inherited by fork)
                p.kill()
                p.join(timeout=10)
        except Exception:  # noqa: BLE001 - already gone
            pass
    if sender is not None:
        try:
            sender.close()
        except OSError:  # already closed
            pass
    if thread is not None:
        thread.join(timeout=30)


class _Dispatcher:
    """Runs the distinct settings as the parent finds them.

    ``workers=1``: each setting runs here at once. A pool: settings are
    buffered into windows of a few tasks per worker, and each window is cut
    into tasks strided over it (task k holds the window's k-th, (k + m)-th,
    ... settings), so slow and fast regions of a grid spread over the
    workers. At most two tasks per worker are in flight; each carries the
    current threshold for a kept curve. The pool starts with the first task:
    under ``fork``, after the first layout is made here, so every worker
    shares it copy-on-write."""

    def __init__(self, ctx, mode, n, method, chunk, total, assembly, results, errs, errors, rows, msgs):
        self.ctx, self.mode, self.n, self.method = ctx, mode, n, method
        self.size = chunk or max(1, min(10, total // (4 * n) or 1))
        self.window = self.size * n * 4
        self.assembly, self.results, self.errs, self.errors, self.rows, self.msgs = (
            assembly, results, errs, errors, rows, msgs)
        self.ctx_file = None  # under spawn: the context, pickled once for the workers to read
        self._file_finalizer = None  # removes ctx_file if the dispatcher is collected without close()
        self.buffer: list = []
        self.queue: list = []
        self.pending: dict = {}
        self.seq = itertools.count()
        self.pool = None

    def add(self, i, setting, built) -> None:
        if self.mode == "inline":  # build, run and drop, one setting at a time
            self._take(_run_chunk(self.ctx.token, [(i, setting, built)], self.assembly.threshold(), True))
            return
        if self.pool is None and self.mode == "processes" and self.method == "fork" and not self.buffer:
            with warnings.catch_warnings():  # each setting warns from the shared layout in its worker
                warnings.simplefilter("ignore", WeirWarning)
                _layout(self.ctx, built[0], built[1], _digest(built[1]))
        self.buffer.append((i, setting, built if self.mode == "threads" else None))
        if len(self.buffer) >= self.window:
            self._flush()
        self._pump(block=False)

    def finish(self) -> None:
        self._flush()
        while self.queue or self.pending:
            self._pump(block=True)

    def close(self, failed: bool = False) -> None:
        """Shut the pool down: waiting for the workers normally; on a failure,
        without waiting, and ending any worker still alive (a worker that died
        while starting can leave ``shutdown(wait=True)`` waiting for ever on
        Windows)."""
        pool, self.pool = self.pool, None
        try:
            if pool is None:
                return
            if not failed:
                pool.shutdown(wait=True, cancel_futures=True)
                return
            _stop_pool(pool)
        finally:
            self._drop_file()

    def _drop_file(self) -> None:
        """Remove the context file. Each worker closes it as soon as it has read
        it (in the pool's initializer), so by now nothing holds it open. If
        removal still fails (a handle still open on Windows), the file stays in
        the temporary directory: Windows doesn't clean that directory itself."""
        finalizer, self._file_finalizer = self._file_finalizer, None
        self.ctx_file = None
        if finalizer is not None:
            finalizer()  # runs _remove_file once, and never again at collection

    def _flush(self) -> None:
        if self.buffer:
            m = math.ceil(len(self.buffer) / self.size)
            self.queue += [self.buffer[k::m] for k in range(m)]
            self.buffer = []

    def _start(self):
        import multiprocessing as mp

        ctx = self.ctx
        if self.mode == "threads":
            self.capture = False  # warnings.catch_warnings is process-wide: threads leave them to the filters
            return ThreadPoolExecutor(self.n)
        if getattr(mp.current_process(), "_inheriting", False):
            # this process is a spawned worker still importing the main script, which started a sweep at its
            # top level: refuse before making a pool of its own (on Windows that pool's shutdown hangs, and the
            # parent never learns why). multiprocessing's own check (spawn._check_not_importing_main) reads the
            # same flag.
            raise RuntimeError(f"a sweep was started while a worker process was importing the main script. "
                               f"{_MAIN_GUARD}")
        if self.method != "fork":
            _check_picklable(ctx, self.method)
        if ctx.engine in (None, "auto"):
            from . import engine_rust
            engine_rust.available()  # the fallback warning, once, here in the parent: the workers don't repeat it
        self.capture = True
        if self.method == "fork":  # inherited, never pickled
            return ProcessPoolExecutor(self.n, mp_context=mp.get_context(self.method), initializer=_init_worker,
                                       initargs=(ctx,))
        import tempfile
        import weakref
        fd, self.ctx_file = tempfile.mkstemp(prefix="weir-sweep-", suffix=".pickle")
        self._file_finalizer = weakref.finalize(self, _remove_file, self.ctx_file)
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
            return ProcessPoolExecutor(self.n, mp_context=mp.get_context(self.method),
                                       initializer=_init_worker_from_file, initargs=(self.ctx_file,))
        except BaseException:  # no pool to close later (e.g. more than 61 workers on Windows): remove it now
            self._drop_file()
            raise

    def _pump(self, block: bool) -> None:
        while self.queue and len(self.pending) < 2 * self.n:
            if self.pool is None:
                self.pool = self._start()
            task = self.queue.pop(0)
            try:
                f = self.pool.submit(_run_chunk, self.ctx.token, task, self.assembly.threshold(), self.capture)
            except (BrokenProcessPool, OSError) as e:  # Windows: a pipe to a worker that died while starting
                raise self._died(e) from e
            self.pending[f] = next(self.seq)
        if not self.pending:
            return
        done, _ = wait(self.pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for f in sorted(done, key=self.pending.get):
            del self.pending[f]
            try:
                result = f.result()
            except BrokenProcessPool as e:
                raise self._died(e) from e
            self._take(result)

    def _died(self, e) -> RuntimeError:
        hint = (f"{_MAIN_GUARD} Otherwise the worker may have run out of memory." if self.method != "fork"
                else "The worker may have run out of memory.")
        return RuntimeError(f"a sweep worker process died ({e}). {hint}")

    def _take(self, result) -> None:
        got, warned = result
        self.msgs.update(warned)
        _take(self.ctx, got, self.assembly, self.results, self.errs, self.errors, self.rows)


class _Assembly:
    """The parent's side of D16: each row's returns written into the returns
    matrix as it arrives, and the top-``keep`` curves by Sharpe (ties to the
    first row), merged from the workers' offers."""

    def __init__(self, n, keep):
        self.n, self.keep = n, keep
        self.heap: list = []  # min-heap of (sharpe, -row)
        self.curves: dict = {}
        self.index = None  # the period grid
        self.M = None  # periods x settings, column-major: one setting's returns are contiguous
        self.odd: dict = {}  # rows on another grid (a setting's own columns changed the timestamps)
        self.remap: dict = {}  # row -> each of its periods' position on the final grid (odd rows only)

    def place(self, i, res) -> None:
        ri, r = res.pop("ret_index"), res.pop("ret")
        if self.index is None:
            self.index = ri
            self.M = np.full((len(ri), self.n), np.nan, order="F")
        if ri is self.index or ri.equals(self.index):
            self.M[:, i] = r
        else:
            self.odd[i] = (ri, r)

    def returns(self, same_as):
        """The returns frame, a repeated program's column copied from its original's."""
        import pandas as pd

        cols = pd.RangeIndex(self.n, name="setting")
        if self.index is None:
            return pd.DataFrame(np.full((0, self.n), np.nan), columns=cols)
        index, M = self.index, self.M
        if self.odd:
            for ri, _ in self.odd.values():
                index = index.union(ri)
            M = np.full((len(index), self.n), np.nan, order="F")
            pos = index.get_indexer(self.index)
            M[pos] = self.M
            for i, (ri, r) in self.odd.items():
                M[:, i] = np.nan
                self.remap[i] = index.get_indexer(ri)
                M[self.remap[i], i] = r
        for i, j in enumerate(same_as):
            if j is not None:
                M[:, i] = M[:, j]
        return pd.DataFrame(M, index=index, columns=cols, copy=False)

    def threshold(self):
        return self.heap[0] if self.keep and len(self.heap) >= self.keep else None

    def offer(self, row, sharpe, curve) -> None:
        key = _key(sharpe, row)
        if not self.keep or key is None or curve is None:
            return
        if len(self.heap) < self.keep:
            heapq.heappush(self.heap, key)
        elif key > self.heap[0]:
            out = heapq.heappushpop(self.heap, key)
            self.curves.pop(-out[1], None)
        else:
            return
        self.curves[row] = curve


# ----------------------------------------------------------------------------- phase 3: holdings
def _cost_spec(prog) -> dict:
    """The numbers a switch's cost reads, from the compiled program's own
    broker (or portfolio) node: the point value, the adverse move per unit
    (slippage + half spread, as a price), and the commission's rate, per unit
    and per order (0014); with percent costs (design 0039, D11) the percent
    fractions' sum, and on a tick grid the off-grid constant costs and the
    tick pair they round on. Exactly what the engine charges a fill with."""
    fsum, off, series = 0.0, 0.0, None
    if isinstance(prog, Portfolio):
        node = next(n for n in prog.ir.nodes if n.op == "portfolio")
        p = node.params
        pv, adv, rate, unit, order, tick = 1.0, p[2], p[3], p[4], p[5], tuple(int(x) for x in p[13:15])
        if tick == (0, 0):  # no tick grid: how a portfolio with a flag word writes it (`splits=True`, design 0020)
            tick = ()
    else:
        c = engine_py.broker_costs(next(n for n in prog.ir.nodes if n.op == "broker").params)
        pv, adv, rate, unit, order, tick = c["pv"], c["adv"], c["rate"], c["unit"], c["order"], c["tick"]
        fsum, off = c["fs"] + c["fh"], c["off"]
        node = next(n for n in prog.ir.nodes if n.op == "broker")
        if engine_py.broker_cost_series(node.params):  # design 0039, phase 2: the series' scale
            series = float(node.params[engine_py.broker_blocks(node.params)[engine_py.FLAG_COST_SERIES][0]])
    scale = (tick[0] / tick[1]) if tick else None
    return {"pv": float(pv), "adv": float(adv) * scale if scale else float(adv), "rate": float(rate),
            "unit": float(unit), "order": float(order), "tick": scale, "fsum": fsum, "off": off, "pq": tick,
            "adv_ticks": float(adv), "series": series,
            # a sign change: the strategy broker fills a reversal as a close and an open; the portfolio broker
            # fills each instrument once per row (engine_py's _fill_orders), whatever the sign
            "reversal_orders": 1 if isinstance(prog, Portfolio) else 2}


class _Holdings:
    """One setting's holdings over its whole run, rerun alone from its raw
    outputs (§4.5: "the holdings come from rerunning the selected settings"):
    per engine row, the units held after the row's close and the close itself;
    per timestamp, the account's equity and its period's label on the returns'
    grid. ``at(label)`` reads them at the close of the last bar before the
    period ``label`` starts: the boundary close a switch trades at."""

    def __init__(self, sw, row):
        import pandas as pd

        prog, extra = sw._built(row)
        self.spec = _cost_spec(prog)
        with warnings.catch_warnings():  # the sweep already showed this setting's warnings
            warnings.simplefilter("ignore", WeirWarning)
            layout = prog._prepare(sw._data, {**sw._cols, **extra})
            is_pf = isinstance(prog, Portfolio)
            # fills in instruments without a row (``absent="last_close"``): what is held after a lane's last row
            self.absent_fills = prog._absent_fills() if is_pf else None
            out = prog._run(layout, _engine(sw._engine, prog.ir), absent_fills=self.absent_fills)
        names = list(prog.output_names)
        pos = {n: j for j, n in enumerate(names)}
        units, eq = ("units", "equity") if is_pf else ("position", "account_equity" if layout.kind else "equity")
        if layout.kind is None:
            T = out.shape[1]
            times = _single_index(layout, T)
            self.lane = np.zeros(T, dtype=np.int64)
            self.t = np.arange(T, dtype=np.int64)
            equity = out[pos[eq]]
        else:
            first, times, _ = _panel_frame(layout)
            self.lane, self.t = np.asarray(layout.g.lane, dtype=np.int64), np.asarray(layout.g.t, dtype=np.int64)
            equity = out[pos[eq]][first]
        self.lanes = int(self.lane.max()) + 1 if len(self.lane) else 0
        self.units = np.asarray(out[pos[units]], dtype=np.float64)
        # design 0039, phase 2: the values each row's fills read, per cost field (0 for a constant one)
        self.costv = None
        if self.spec.get("series") is not None:
            self.costv = np.stack([np.asarray(out[pos[n]], dtype=np.float64) if n in pos else np.zeros(len(self.units))
                                   for n in engine_py.COST_VALUE_NAMES], axis=1)
        # the price per row, with its own rows: the outputs are in the long table's order (g.t, g.lane), the
        # input columns in the engine's (layout.engine's t and lane, timestamp-major)
        self.price_lane, self.price_t = self.lane, self.t
        if is_pf:  # the mark: the last close, as a price (the program converts tick counts at its outputs)
            self.price = np.asarray(out[pos["mark"]], dtype=np.float64)
        else:  # the close the broker read, as a price
            j = [n for n, _ in prog.inputs].index("close")
            close = np.asarray(layout.arrays[j], dtype=np.float64)
            self.price = close * self.spec["tick"] if self.spec["tick"] else close
            if layout.kind is not None:
                t_e, lane_e, _ = layout.engine
                self.price_t, self.price_lane = np.asarray(t_e, dtype=np.int64), np.asarray(lane_e, dtype=np.int64)
        e = pd.Series(np.asarray(equity, dtype=np.float64), index=times)
        self.equity = e.to_numpy()
        self.labels = period_returns(e, sw.freq).index[_period_map(times, sw.freq)]  # each timestamp's period

    def at(self, label):
        """(equity, units per lane, price per lane) at the boundary close before
        period ``label``: the last timestamp of an earlier period; for each
        instrument its last row up to then (its last finite close). Units are
        zero and the equity NaN before the first timestamp. An account that was ever at or below zero is ruined for
        good, whatever its equity is later: at most 0."""
        b = int(self.labels.searchsorted(label, side="left")) - 1  # the periods' labels are in time order
        u = np.zeros(self.lanes)
        px = np.full(self.lanes, np.nan)
        if b < 0:
            return math.nan, u, px
        ok = np.flatnonzero(~np.isnan(self.equity[:b + 1]))
        equity = float(self.equity[ok[-1]]) if len(ok) else math.nan
        if (self.equity[ok] <= 0.0).any():  # ruined, for good: as `_ruin_returns` and `stats()` count it
            equity = min(equity, 0.0)
        upto = np.flatnonzero(self.t <= b)
        upto = upto[np.argsort(self.t[upto], kind="stable")]  # in time order within each lane
        last = np.full(self.lanes, -1)
        last[self.lane[upto]] = upto  # the last assignment per lane wins: its latest row
        has = last >= 0
        u[has] = self.units[last[has]]
        for t, lane, qty, *_ in self.absent_fills or ():
            if t <= b and has[lane] and t > self.t[last[lane]]:  # filled at its last close since that row
                u[lane] = u[lane] + qty
        fin = np.flatnonzero((self.price_t <= b) & np.isfinite(self.price))
        fin = fin[np.argsort(self.price_t[fin], kind="stable")]  # in time order within each lane
        lastp = np.full(self.lanes, -1)
        lastp[self.price_lane[fin]] = fin  # the last assignment per lane wins: its latest row
        px[lastp >= 0] = self.price[lastp[lastp >= 0]]
        return equity, u, px

    def costs_after(self, label):
        """Design 0039, D11: per lane, the cost values (S, H, fs, fh) that period ``label``'s first row's fills
        read: a series' value latched at the boundary close, a timetable's at that row's start (the bar a switch
        would trade on); the lane's last row's when it has none after the boundary. A series with no value there
        (its warm-up) takes its last valid one before (D4: never NaN, never 0); NaN only if it never had one."""
        b = int(self.labels.searchsorted(label, side="left")) - 1
        out = np.full((self.lanes, 4), np.nan)
        for lane in range(self.lanes):
            rows = np.flatnonzero(self.lane == lane)
            rows = rows[np.argsort(self.t[rows], kind="stable")]
            after = rows[self.t[rows] > b]
            pick = after[0] if len(after) else (rows[-1] if len(rows) else -1)
            if pick < 0:
                continue
            upto = rows[:int(np.flatnonzero(rows == pick)[0]) + 1]
            for j in range(4):
                v = self.costv[upto, j]
                ok = np.flatnonzero(~np.isnan(v))
                out[lane, j] = v[ok[-1]] if len(ok) else np.nan
        return out


def _switch_adverse(spec, px, cv=None):
    """The adverse move per unit of a switch at the boundary closes ``px`` (prices, per instrument) under percent
    costs (design 0039, D11): a market fill whose price before costs is the close, so the broker's §3.2 rule:
    ``adv + |px| * fsum`` off a grid, and on one ``adv``'s whole ticks plus the float part rounded up once (D9),
    as a price. With cost series, ``cv`` holds each instrument's (S, H, fs, fh) as the next row's fills read them
    (percents in percent), scaled by the series' ``k``."""
    if cv is None:
        a = [engine_py.percent_adverse(spec["adv_ticks"], spec["off"], spec["fsum"], abs(x), spec["pq"]) if x == x
             else math.nan for x in px]
    else:
        k = spec["series"]
        a = [engine_py.series_adverse(spec["adv_ticks"], spec["off"], k * (v[0] + v[1]),
                                      spec["fsum"] + k * (v[2] / 100.0 + v[3] / 100.0), abs(x), spec["pq"])
             if x == x else math.nan for x, v in zip(px, cv)]
    return np.asarray(a, dtype=float) * (spec["tick"] or 1.0)


class _SwitchCost:
    """§4.5's switching cost, as ``walk_forward``'s ``switch_cost(k, old, new,
    boundary)``: the strategy's own costs on the units traded at the boundary
    close from the old pick's holdings to the new one's, as a fraction of the
    account's equity there.

    The account that switches is the old pick's (the spliced series is its
    returns up to the boundary). The new pick's holdings are scaled to that
    account's equity, ``u_new * E_old / E_new``, because the series after the
    boundary is the new pick's returns, which an account of any size earns by
    holding the new pick's units per unit of equity. From cash, the account is
    the new pick's own; to cash, the old pick's units are sold. An account at
    or below zero equity then or before (ruined) holds nothing. Each instrument whose units
    change by more than float noise is one order; when the position crosses zero, a strategy's is two
    (a close and an open, as its broker fills a reversal) and a portfolio's
    one (its broker fills each instrument once per row). The costs are the new pick's
    (the strategy deployed at the boundary), the old one's when switching to
    cash: commission at the fill price (the close moved by the adverse move
    against the trade), plus the adverse move on every unit. With cost series
    (design 0039, D11) each side pays its own: the units the old pick closes at
    the old pick's costs, those the new pick opens at the new pick's."""

    def __init__(self, sw):
        self.sw = sw
        self.held: dict = {}  # row -> _Holdings: at most one rerun per selected setting
        self.log: dict = {}  # k -> what was traded

    def holdings(self, row):
        got = self.held.get(row)
        if got is None:
            got = self.held[row] = _Holdings(self.sw, int(row))
        return got

    def __call__(self, k, old, new, boundary) -> float:
        side = {}
        for name, row in (("old", old), ("new", new)):
            if row is None:
                continue
            h = self.holdings(row)
            e, u, px = h.at(boundary)
            if not (e > 0.0):  # ruined (or not started): the account holds nothing
                u = np.zeros_like(u)
            side[name] = (h, e, u * h.spec["pv"], px)  # exposure: units times point value
        if not side:
            self.log[k] = {"traded": 0.0, "orders": 0}
            return 0.0
        h_old = side.get("old")
        h_new = side.get("new")
        acct = h_old[1] if h_old is not None and h_old[1] > 0.0 else (h_new[1] if h_new is not None else math.nan)
        if not (acct > 0.0):
            self.log[k] = {"traded": 0.0, "orders": 0}
            return 0.0
        lanes = max(len(s[2]) for s in side.values())

        def pad(x, fill):
            return np.concatenate([x, np.full(lanes - len(x), fill)]) if len(x) < lanes else x

        x_old = pad(h_old[2], 0.0) if h_old is not None else np.zeros(lanes)
        x_new = (pad(h_new[2], 0.0) * (acct / h_new[1]) if h_new is not None and h_new[1] > 0.0
                 else np.zeros(lanes))
        px = pad(h_new[3], np.nan) if h_new is not None else pad(h_old[3], np.nan)
        if h_old is not None:  # an instrument the new pick hasn't seen yet: the old one's close
            px = np.where(np.isnan(px), pad(h_old[3], np.nan), px)
        # the same holdings per unit of equity, reached by different paths, differ by the rounding of the two accounts'
        # sums: nothing to trade, and no commission per order. Opening from 0 and closing to 0 always trade.
        gap, tiny = np.abs(x_new - x_old), engine_py.ORDER_NOISE
        noise = ((gap <= tiny * np.maximum(np.abs(x_old), np.abs(x_new)))
                 | ((px != 0.0) & (gap * np.abs(px) <= tiny * acct)))
        x_new = np.where(noise & (x_old != 0.0) & (x_new != 0.0), x_old, x_new)
        spec = (h_new if h_new is not None else h_old)[0].spec
        d = x_new - x_old
        q = np.abs(d) / spec["pv"]  # units of the strategy deployed at the boundary
        trade = q > 0.0
        if np.isnan(px[trade]).any():
            raise ValueError(f"window {k}: a switch trades an instrument with no close before {boundary}")
        sgn = np.sign(d)
        orders = np.where(trade, np.where((x_old != 0.0) & (x_new != 0.0) & (np.sign(x_old) != np.sign(x_new)),
                                          spec["reversal_orders"], 1), 0)
        if any(s_[0].spec.get("series") is not None for s_ in side.values()):
            money = np.where(trade, self._legs(k, boundary, side, x_old, x_new, px, lanes), 0.0)
        else:
            adv = _switch_adverse(spec, px) if spec["fsum"] else spec["adv"]
            fill = px + sgn * adv
            money = np.where(trade, q * spec["pv"] * np.abs(fill) * spec["rate"] + q * spec["unit"] + orders * spec["order"]
                             + q * spec["pv"] * adv, 0.0)
        cost = float(money.sum()) / acct
        self.log[k] = {"traded": float(np.where(trade, q * spec["pv"] * np.abs(px), 0.0).sum()) / acct,
                       "orders": int(orders.sum())}
        return cost


    @staticmethod
    def _legs(k, boundary, side, x_old, x_new, px, lanes):
        """Design 0039, D11 with cost series: a switch as two legs per instrument, each priced by the pick that
        trades it. The part of the old pick's position that is closed pays the old pick's costs (its series
        latched at the boundary close, held through a gap or warm-up as D4 holds them; its timetables, commission
        and point value), the part of the new pick's that is opened the new pick's: commission at the leg's fill
        price, plus its adverse move on every unit, plus one order (a reversal is two: a close and an open; cost
        series aren't on portfolios, W0247). Per instrument, where both legs cost the same per unit they are one
        trade, priced as a switch without series is."""
        same = (x_old != 0.0) & (x_new != 0.0) & (np.sign(x_old) == np.sign(x_new))
        legs = []
        for name, x, sgn in (("old", np.where(same, np.maximum(np.abs(x_old) - np.abs(x_new), 0.0), np.abs(x_old)),
                              -np.sign(x_old)),
                             ("new", np.where(same, np.maximum(np.abs(x_new) - np.abs(x_old), 0.0), np.abs(x_new)),
                              np.sign(x_new))):
            if name not in side or not (x > 0.0).any():
                legs.append((np.zeros(lanes), sgn, np.zeros(lanes), 1.0, 0.0, 0.0, 0.0))
                continue
            h = side[name][0]
            spec = h.spec
            if spec.get("series") is not None:
                cv = h.costs_after(boundary)
                cv = np.concatenate([cv, np.full((lanes - len(cv), 4), np.nan)]) if len(cv) < lanes else cv
                adv = _switch_adverse(spec, px, cv)
            else:
                adv = _switch_adverse(spec, px) if spec["fsum"] else np.full(lanes, float(spec["adv"]))
            if np.isnan(adv[x > 0.0]).any():
                raise ValueError(f"window {k}: the {name} pick's cost series has no valid value before {boundary}, "
                                 "so its side of the switch can't be priced (design 0039, D4)")
            legs.append((x, sgn, adv, spec["pv"], spec["rate"], spec["unit"], spec["order"]))

        def price(x, sgn, adv, pv, rate, unit, fee=0.0):
            q = x / pv
            return np.where(x > 0.0, q * pv * np.abs(px + sgn * adv) * rate + q * unit + fee + q * pv * adv, fee)

        (xo, so, ao, *po, fo), (xn, sn, an, *pn, fn) = legs
        fees = np.where(xo > 0.0, fo, 0.0) + np.where(xn > 0.0, fn, 0.0)
        one = (xo == 0.0) | (xn == 0.0) | ((ao == an) & (tuple(po) == tuple(pn)))
        new = xn > 0.0  # per instrument, the merged trade is priced by the pick that trades it (the new, if both)
        merged = price(xo + xn, np.where(new, sn, so), np.where(new, an, ao),
                       *(np.where(new, n_, o_) for o_, n_ in zip(po, pn)), fees)
        return np.where(one, merged, price(xo, so, ao, *po) + price(xn, sn, an, *pn) + fees)


_DEFAULT = object()  # walk_forward's switch_cost: holdings, or none for a signal


# ----------------------------------------------------------------------------- phase 3: best vs best
@ledger.inside()
def _control_one(token, row, setting, runs, seed, start, capture=True):
    """One sampled setting's control runs (§4.6, §17): the Sharpe of its
    unshifted rerun, and its Sharpe in each run ``j``, its real entries moved
    by run ``j``'s shift (drawn from (seed, j) alone, so the runs depend on
    neither the worker nor the other settings). None when the setting has no
    entries.

    ``capture``: gather the setting's warnings as (row, category, message).
    Never on threads: ``warnings.catch_warnings`` changes process-wide state,
    and threads entering and leaving it at once leave a filter behind and
    the warning machinery pointing at a dead list. Threads gather only the
    data checks' and leave the others to Python's filters, as the sweep's own
    threads do (``_gathered``)."""
    (row, out), warned = _gathered(row, capture, _control_runs, token, row, setting, runs, seed, start)
    return row, out, list(dict.fromkeys(warned))


def _shift_plan(res, start: int, runs: int) -> list:
    """The setting's real entries, rebuilt from its fills (§17.3): per
    instrument that had a fill, ``(rows, room, at, offsets, sides)``. ``rows``
    are the instrument's own rows in time order (all of them for one
    instrument; a panel's long-table rows); ``room`` those from ``start`` on
    that have prices, but for the last of them, *R* in all (an entry on a row
    without prices would be lost); ``at`` the entries' real rows (one per
    fill, on the bar whose decision the fill executes: the instrument's last
    bar before the fill that had prices, since a bar without them, whose
    equity is NaN, makes no decision); ``offsets`` their places in the room,
    counted in rows with prices, mod *R*, so an entry before ``start`` wraps to the end of
    the room; ``sides`` the fills' sides, from the sign of the quantity
    filled (not the position after the fill, which is 0 when the trade also
    closes on that bar). Raises when an instrument with entries has room for
    fewer than ``runs`` distinct shifts (*R* − 1)."""
    qty = res.bars["entry_qty"].to_numpy(dtype=float)
    filled = ~np.isnan(res.bars["entry_price"].to_numpy(dtype=float))
    from .evaluation import decides
    priced = decides(res)
    lanes = ([(None, np.arange(len(res.bars)))] if not hasattr(res, "instruments")
             else [(name, res._rows[name]) for name in res.instruments])
    plan = []
    for name, rows in lanes:
        k = np.flatnonzero(filled[rows])  # the fills' bars, counted in the instrument's own bars
        if not len(k):
            continue
        where = "" if name is None else f"instrument {name!r}: "
        ok = np.flatnonzero(priced[rows])  # the instrument's own bars that had prices
        i = np.searchsorted(ok, k) - 1     # the last of them before each fill
        if i[0] < 0:
            raise ValueError(f"{where}a fill on bar {int(k[0])} has no bar with prices before it to place its "
                             f"entry on")
        b = ok[i]
        first = int(np.searchsorted(ok, start))
        room = rows[ok[first:len(ok) - 1]]
        R = len(room)
        if R - 1 < runs:
            raise ValueError(f"{where}the room after bar {start} has {R} bars, so it allows {max(R - 1, 0)} "
                             f"distinct shifts of the entries, fewer than runs={runs} (each run is one shift, "
                             f"and a shift of 0 would be the real entries)")
        plan.append((rows, room, rows[b], (i - first) % R, np.sign(qty[rows[k]])))
    return plan


def _shift_draw(seed, j) -> int:
    """Run ``j``'s draw *u*, shared by every sampled setting and instrument (§17.3)."""
    return int(np.random.default_rng([seed, j]).integers(2 ** 62))


def _shifted(plan, n: int, u: int | None) -> np.ndarray:
    """The entry column (+1, -1, 0 over the result's ``n`` rows): the real
    entries when ``u`` is None, otherwise each instrument's entries moved from
    offset *k* to (*k* + *s*) mod *R* in its room, with *s* = 1 + (*u* mod
    (*R* − 1)). Entries are written in time order, so when two land on one
    row (an entry wrapped from before ``start`` onto a later real one's
    place) the later one is kept."""
    entry = np.zeros(n)
    for _, room, at, offsets, sides in plan:
        if u is None:
            entry[at] = sides
        else:
            R = len(room)
            to = room[(offsets + 1 + u % (R - 1)) % R]
            _, last = np.unique(to[::-1], return_index=True)  # each row's last entry in time order
            keep = len(to) - 1 - last
            entry[to[keep]] = sides[keep]
    return entry


def _entry_input(entry, res, data, cols):
    """An entry column as ``with_entries()`` reads it: the array for one
    instrument, a long Series or a wide frame for a panel, matching the data
    (as ``weir.research._entry_column`` shapes it)."""
    if not hasattr(res, "instruments"):
        return entry
    import pandas as pd

    from . import panel

    column = pd.Series(entry, index=res.bars.index)
    if panel.kind(data, cols) == panel.WIDE:
        column = column.unstack(level=1).sort_index()
    return column


def _control_column(plan, res, data, cols, seed, j, row):
    """Run ``j``'s entries for one setting: its real ones under run ``j``'s shared shift. (``row`` is unused:
    the shift is the same for every setting; it is here so a test can plant the as-built per-setting draw.)"""
    return _entry_input(_shifted(plan, len(res.bars), _shift_draw(seed, j)), res, data, cols)


def _control_runs(token, row, setting, runs, seed, start):
    """``(row, None)`` for a setting without entries, otherwise ``(row, (own,
    out))``: ``own`` the Sharpe of its unshifted rerun, ``out`` its Sharpe in
    each run."""
    ctx = _CONTEXTS[token]
    prog, extra = _build(ctx.make, setting)
    cols = {**ctx.cols, **extra}
    with checks.collecting():  # the sweep already showed this setting's data checks (design 0028)
        res = prog.backtest(ctx.data, engine=ctx.engine, **cols)
    if not np.isfinite(res.bars["entry_price"].to_numpy(dtype=float)).any():
        return row, None
    try:
        plan = _shift_plan(res, start, runs)
    except ValueError as e:
        raise ValueError(f"setting {row} {setting}: {e}") from None
    probe = prog.with_entries()

    def sharpe(column):
        r = probe.backtest(ctx.data, engine=ctx.engine, **{**cols, probe.ENTRY_INPUT: column})
        return r.stats(periods=ctx.periods, freq=ctx.freq)["sharpe"]

    own = sharpe(_entry_input(_shifted(plan, len(res.bars), None), res, ctx.data, cols))
    out = np.empty(runs)
    for j in range(runs):
        out[j] = sharpe(_control_column(plan, res, ctx.data, cols, seed, j, row))
    return row, (own, out)


def _check_picklable(ctx, method) -> None:
    for what, obj in (("make", ctx.make), ("score", ctx.score), ("data", ctx.data), ("columns", ctx.cols)):
        try:
            pickle.dumps(obj)
        except Exception as e:  # noqa: BLE001
            raise TypeError(f"with start_method={method!r} (the default on {sys.platform}), `{what}` "
                            f"is sent to the worker processes, so it must be picklable, and a function "
                            f"importable: defined at the top level of a module, not inside another "
                            f"function or a notebook cell. Or run workers=\"threads:n\" or workers=1 "
                            f"({type(e).__name__}: {e})") from None


def _control_map(ctx, mode, n, method, tasks) -> list:
    """``_control_one`` over the tasks: here, on threads, or on worker
    processes (as the sweep's: forked, or spawned with the context in a file).
    The first failure stops the rest: queued tasks are cancelled and worker
    processes still running are ended, as the sweep's dispatcher does."""
    if mode == "inline":
        return [_control_one(ctx.token, *t) for t in tasks]
    if mode == "threads":
        pool = ThreadPoolExecutor(n)
        try:
            futures = [pool.submit(_control_one, ctx.token, *t, False) for t in tasks]
            out = [f.result() for f in futures]
        except BaseException:
            # no queued task starts; the running ones finish their setting (a thread can't be stopped), and are
            # waited for, so no thread outlives the call (a later fork would copy the locks it holds)
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return out
    import multiprocessing as mp

    if getattr(mp.current_process(), "_inheriting", False):
        raise RuntimeError(f"a random-entry control was started while a worker process was importing the main "
                           f"script. {_MAIN_GUARD}")
    path = None
    pool = None
    try:
        if method == "fork":
            pool = ProcessPoolExecutor(n, mp_context=mp.get_context(method), initializer=_init_worker,
                                       initargs=(ctx,))
        else:
            import tempfile

            _check_picklable(ctx, method)
            fd, path = tempfile.mkstemp(prefix="weir-sweep-", suffix=".pickle")
            with os.fdopen(fd, "wb") as f:
                pickle.dump(ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
            pool = ProcessPoolExecutor(n, mp_context=mp.get_context(method), initializer=_init_worker_from_file,
                                       initargs=(path,))
        try:
            futures = [pool.submit(_control_one, ctx.token, *t) for t in tasks]
            out = [f.result() for f in futures]
        except BrokenProcessPool as e:
            raise RuntimeError(f"a random-entry control worker process died ({e}). "
                               + (_MAIN_GUARD if method != "fork" else "It may have run out of memory.")) from e
        pool.shutdown(wait=True)
        pool = None
        return out
    finally:
        if pool is not None:  # a failure: don't wait for the other tasks
            _stop_pool(pool)
        if path is not None:
            _remove_file(path)


# ----------------------------------------------------------------------------- the result
class SweepResult:
    """A sweep's results (design 0017, §3).

    ``table``: one row per setting, in the order given: its parameters,
    ``stats()``'s columns (labelled as they are: not adjusted for selection),
    its program's ``fingerprint``, ``same_as`` (the row whose program it
    repeats, which ran in its place) and ``error``. ``returns``: per-period
    returns, one column per setting (§4.1). A ruined setting (``stats()``'s
    ``ruined``: equity at or below zero) returns -100% in the period of its
    ruin and 0 in every later one, since the account is gone; a Sharpe ratio
    computed from that column can differ from the table's, which stops at the
    ruin. ``result(i)``: setting *i* rerun alone,
    a full result. ``program(i)``: its compiled program. ``curve(i)``: the
    per-bar equity of a kept setting. ``best()``, ``report()``, and the
    statistics of ``weir.research`` as methods.

    ``kind``, ``freq``, ``periods``, ``horizon`` and ``overlap`` are private."""

    def __init__(self):
        raise TypeError("SweepResult is made by weir.sweep(...)")

    @classmethod
    def _assemble(cls, make, data, cols, engine, score, periods, freq, kind, rows, names, ref_row, results, errs,
                  same_as, fps, assembly) -> "SweepResult":
        import pandas as pd

        self = object.__new__(cls)
        self._make, self._data, self._cols, self._engine, self._score = make, data, cols, engine, score
        self.periods, self.freq, self.kind, self.settings, self.parameters = periods, freq, kind, rows, names
        self.reference = ref_row
        # a signal's score horizon (design 0030 D12): its statistics read the overlap of its periods
        self.horizon, self.overlap = _score_overlap(score) if kind == "signal" else (None, "hansen_hodrick")
        n = len(rows)
        self.returns = assembly.returns(same_as)
        for i, pos in assembly.remap.items():  # a row on its own grid: its trades' periods on the final one
            p, c = results[i]["exits"]
            results[i]["exits"] = (pos[p].astype(np.int32), c)
        for i in range(n):  # a repeated program's row is its original's
            if same_as[i] is not None:
                j = same_as[i]
                results[i] = results[j]
                if results[j] is None and errs[j] is not None:
                    errs[i] = errs[j]
        # stats()'s own keys, in its order, so a key it gains appears here too
        first = next((r for r in results if r is not None), None)
        stat_names = tuple(first["stats"]) if first is not None else SCORE_STATS if kind == "signal" else STATS
        table = {p: [s.get(p, math.nan) for s in rows] for p in names}
        for c in stat_names:
            col = [math.nan if r is None else r["stats"][c] for r in results]
            if c == "ruined":  # the ruin bar's label (a timestamp or a position), or None
                col = pd.Series([None if r is None else r["stats"][c] for r in results], dtype=object)
            elif c == "trades" or c == "periods":
                col = pd.array([None if r is None else r["stats"][c] for r in results], dtype="Int64")
            elif c == "halves":
                col = pd.Series([(math.nan, math.nan) if r is None else r["stats"][c] for r in results], dtype=object)
            table[c] = col
        table["fingerprint"] = pd.Series([None if f is None else f"{f:016x}" for f in fps], dtype=object)
        table["same_as"] = pd.array(same_as, dtype="Int64")
        table["error"] = pd.Series(errs, dtype=object)
        self.table = pd.DataFrame(table, index=pd.RangeIndex(n, name="setting"))
        self._exits = [None if r is None else r["exits"] for r in results]
        self._short = [r is not None and bool(r.get("short", False)) for r in results]  # W0977's rows (design 0030)
        self._same_as = same_as
        self._curves = assembly.curves
        self.keep = assembly.keep
        self._recorder = None  # on a tracked dataset (design 0027): its line in the ledger
        return self

    # --- rows -------------------------------------------------------------------------------
    def _built(self, i):
        if not 0 <= i < len(self.settings):
            raise IndexError(f"no setting {i}; the sweep has {len(self.settings)}")
        return _build(self._make, self.settings[i], self._recorder is not None)

    def program(self, i):
        """Setting *i*'s compiled program: ``.save(path)``, ``.live()``, ``.backtest(other_data)``.

        It remembers that it was picked from this sweep: ``weir.research.
        random_entry_control`` on it warns W0908 (its percentile is biased
        upward; use ``sw.random_entry_control``). The ``reference=`` setting,
        fixed before the sweep, doesn't warn."""
        prog = self._built(i)[0]
        n = self._trials()
        if n > 1 and i != self.reference:
            prog._selected_among = (n, i)
        return prog

    def _trials(self) -> int:
        """The distinct programs that ran: the N W0908 names."""
        t = self.table
        return int((t["error"].isna() & t["same_as"].isna()).sum())

    def result(self, i):
        """Setting *i* rerun alone: ``make(**setting).backtest(data)``, the
        sweep's bits (D13). A strategy gives a ``Result`` or ``PanelResult``, a
        portfolio a ``PortfolioResult``, a signal its ``backtest`` output."""
        prog, extra = self._built(i)
        with ledger.inside():  # a rerun of a setting the sweep has recorded
            return prog.backtest(self._data, engine=self._engine, **{**self._cols, **extra})

    def curve(self, i):
        """The per-bar equity of setting *i*, if it is among the ``keep``
        best by Sharpe (D16); equal to ``result(i).equity``. Any other
        setting's curve is ``result(i).equity``."""
        import pandas as pd

        j = self._same_as[i] if 0 <= i < len(self._same_as) and self._same_as[i] is not None else i
        if j not in self._curves:
            raise KeyError(f"setting {i}'s equity was not kept (the sweep keeps the {self.keep} best by Sharpe: "
                           f"{sorted(self.kept)}); rerun it with sw.result({i}).equity")
        values, index = self._curves[j]
        return pd.Series(values, index=index, name="equity")

    @property
    def kept(self) -> list:
        """The rows whose per-bar equity is kept, best first."""
        rows = sorted(self._curves, key=lambda r: (-self.table.at[r, "sharpe"], r))
        return rows + [i for i, j in enumerate(self._same_as) if j is not None and j in self._curves]

    def best(self):
        """The row with the highest Sharpe ratio (ties: the first in the table)."""
        s = self.table["sharpe"].astype(float)
        if s.notna().sum() == 0:
            raise ValueError("no setting has a Sharpe ratio")
        from .overfitting import _first_best
        return self.table.iloc[_first_best(s.to_numpy() / math.sqrt(self.periods))]

    def trade_counts(self):
        """Trades closed per period, one column per setting (``walk_forward``'s
        ``trades=``). The trades themselves are ``result(i).trades``."""
        import pandas as pd

        out = np.zeros(self.returns.shape, dtype=np.int64)
        for j, ex in enumerate(self._exits):
            if ex is not None:
                out[ex[0], j] = ex[1]
        return pd.DataFrame(out, index=self.returns.index, columns=self.returns.columns)

    # --- statistics ---------------------------------------------------------------------------
    def _valid(self):
        ok = [i for i in range(len(self.settings)) if self._exits[i] is not None]
        return self.returns if len(ok) == len(self.settings) else self.returns[ok]  # no copy when every row ran

    def deflated_sharpe(self, **kw) -> dict:
        """``weir.research.deflated_sharpe`` on the settings' returns (D7–D9).
        For a score with a horizon (design 0030 D12), ``block`` defaults to
        three horizons, so ``p_max``, ``n_eff`` and ``dsr_serial`` read the
        overlap of its periods; ``dsr`` stays the published, i.i.d. one.
        Under overlap ``p_max`` reads about 8% (6–10%) at a nominal 5% on
        no-edge settings, against 40–60% at ``block=1``, and ``dsr_serial`` is
        the conservative reading (design 0030 §14). With fewer than ten
        blocks, so fewer than 30 horizons of periods, these are NaN, with
        W0977; with just ten, ``p_max`` reads about 12%."""
        from .overfitting import _overlap_block, deflated_sharpe
        if self._recorder is not None:
            self._recorder.warn_more()  # W0929
        if self.horizon is not None:
            kw.setdefault("block", _overlap_block(self.horizon))
        return deflated_sharpe(self._valid(), **kw)

    def pbo(self, **kw) -> dict:
        """``weir.research.pbo`` on the settings' returns (D10), with the
        score's ``horizon`` (design 0030 D12) unless given."""
        from .overfitting import pbo
        if self.horizon is not None:
            kw.setdefault("horizon", self.horizon)
        return pbo(self._valid(), **kw)

    def walk_forward(self, *, train, test, min_trades: int = 0, switch_cost=_DEFAULT, **kw) -> dict:
        """``weir.research.walk_forward`` on the settings' returns (D11), with
        the trade counts for ``min_trades`` and the reference setting.

        ``switch_cost="holdings"`` (the default for strategies and
        portfolios): where the pick changes, the strategy's own costs on the
        units traded from the old pick's holdings to the new one's at the
        boundary close, as a fraction of equity (§4.5). The picks are rerun
        alone to read their holdings, once each. A number or a function
        ``(k, old, new, boundary)`` is used as given, and None charges nothing,
        as in ``weir.research.walk_forward``. A signal's outputs are scores,
        not returns: its walk-forward runs with ``score=True`` and the
        score's ``overlap``, so its ``stats`` are the table's row for the
        spliced scores, never a compounded equity curve, and it charges no
        switching cost (a score has no equity: anything but None is refused).

        The result says which was used: ``switch_cost_model`` is
        ``"holdings"``, ``"given"`` or ``"none"``. With holdings, ``windows``
        also has ``switch_traded`` (the notional traded at the boundary, as a
        fraction of equity) and ``switch_orders``."""
        from .overfitting import walk_forward
        R = self._valid()
        if min_trades:
            kw.setdefault("trades", self.trade_counts()[list(R.columns)])
        if self.reference is not None and self.reference in R.columns:
            kw.setdefault("reference", self.reference)
        kw.setdefault("periods", self.periods)
        if self.horizon is not None:
            kw.setdefault("horizon", self.horizon)  # design 0030 D9: train only on the periods known at the start
        if self.kind == "signal":  # scores, not returns (design 0030 §15): nothing to compound, no equity to charge
            if switch_cost is not _DEFAULT and switch_cost is not None:
                raise ValueError("switch_cost: a signal's outputs are scores, which have no equity to charge a "
                                 "switching cost to; give None")
            kw.setdefault("overlap", self.overlap)
            return walk_forward(R, train=train, test=test, min_trades=min_trades, score=True, **kw)
        if switch_cost is _DEFAULT:
            switch_cost = "holdings"
        if isinstance(switch_cost, str):
            if switch_cost != "holdings":
                raise ValueError(f"switch_cost={switch_cost!r}: give \"holdings\", a fraction of equity, a function "
                                 f"(k, old, new, boundary) -> fraction, or None")
            switch_cost = _SwitchCost(self)
            model = "holdings"
        else:
            model = "none" if switch_cost is None else "given"
        out = walk_forward(R, train=train, test=test, min_trades=min_trades, switch_cost=switch_cost, **kw)
        out["switch_cost_model"] = model
        if model == "holdings":
            log = switch_cost.log
            w = out["windows"]
            w["switch_traded"] = [log.get(k, {}).get("traded", 0.0) for k in range(len(w))]
            w["switch_orders"] = [log.get(k, {}).get("orders", 0) for k in range(len(w))]
        return out

    def random_entry_control(self, runs: int = 100, sample: int | None = 200, *, seed: int = 0, start: int = 0,
                             workers=None, start_method: str | None = None) -> dict:
        """The best-vs-best random-entry control (D12, §4.6, amended by §17).

        Draws ``sample`` of the distinct settings that ran (seeded by ``seed``;
        all of them when there are fewer, or with ``sample=None``). Each
        sampled setting's entries are rebuilt from its backtest: one per fill,
        on the bar whose decision the fill executes (the instrument's last bar
        with prices before the fill), with the side of the quantity filled,
        rerun with ``with_entries()``. In each of ``runs`` runs, **one shared circular
        shift** moves every sampled setting's entries forward by the same
        number of bars with prices, wrapping round in the room (per instrument,
        the bars from ``start`` on that have prices, but for the last of them,
        *R* in all; an entry before ``start`` wraps to the end). ``start``
        counts all rows, blank ones included. Run *j* draws one number *u* from
        (``seed``, *j*) and the shift is 1 + (*u* mod (*R* − 1)), never 0. So the
        random settings keep their real entries' number (less the rare entry
        wrapped onto a later one's bar), sides, spacing and
        overlap with each other, and only lose their link to the prices; each
        run records the best Sharpe among them. The real best is the best
        **unshifted rerun among the same sample**, ranked against those
        maxima: both sides are a maximum over the same, equally correlated,
        settings. On a panel, instruments with the same room get the same
        shift. More ``runs`` than *R* − 1 (the distinct shifts) are refused.

        The rerun is usually the setting's backtest exactly; it can differ
        where an entry rests (a limit entry, whose level depends on the bar it
        was placed on). The result gives both: ``sharpe`` is the
        rerun's, the one that is ranked, and ``table_sharpe`` the table's.
        The percentile is weaker evidence for a strategy that is always in
        the market on volatility-clustered prices: there the shift is
        somewhat generous to it (design 0017, §17.4).

        It costs ``runs`` + 1 backtests per sampled setting with entries
        (§4.6 estimates their time); ``backtests`` in the result counts them.
        ``workers`` and ``start_method`` are the sweep's: the result doesn't
        depend on them, nor on which other settings were sampled.

        Returns ``sharpe`` (the real best's rerun), ``table_sharpe`` (its
        table Sharpe), ``best`` (its row), ``sample`` (the rows drawn),
        ``with_entries`` (how many of them had entries), ``runs`` (each run's
        maximum), ``percentile`` (of the runs' maxima the real best beats),
        ``median``, ``p5``, ``p95`` and ``backtests``. Portfolios and signals
        have no entries to replace, and are refused."""
        if self.kind != "strategy":
            raise ValueError(f"a sweep of a {self.kind} has no entries to replace (only a @strategy has "
                             f"with_entries()), so the random-entry control doesn't apply to it")
        if isinstance(runs, bool) or not isinstance(runs, (int, np.integer)) or runs < 1:
            raise ValueError(f"runs= must be a whole number of at least 1, not {runs!r}")
        if sample is not None and (isinstance(sample, bool) or not isinstance(sample, (int, np.integer))
                                   or sample < 1):
            raise ValueError(f"sample= must be a whole number of at least 1, or None for every setting, "
                             f"not {sample!r}")
        t = self.table
        distinct = np.flatnonzero((t["error"].isna() & t["same_as"].isna()).to_numpy())
        if not len(distinct):
            raise ValueError("no setting ran")
        if sample is None or sample >= len(distinct):
            chosen = [int(i) for i in distinct]
        else:
            rng = np.random.default_rng(seed)
            chosen = sorted(int(i) for i in rng.choice(distinct, size=int(sample), replace=False))
        if np.isnan(t["sharpe"].astype(float).to_numpy()[chosen]).all():
            raise ValueError("no sampled setting has a Sharpe ratio (none of them trades)")
        mode, n = _workers(workers)
        method = _start_method(start_method) if mode == "processes" else None
        token = uuid.uuid4().hex
        ctx = _Context(token, self._make, self._data, self._cols, self._engine, None, self.periods, self.freq,
                       0, False)
        _CONTEXTS[token] = ctx
        tasks = [(i, self.settings[i], int(runs), seed, start) for i in chosen]
        try:
            got = _control_map(ctx, mode, min(n, len(tasks)), method, tasks)
        finally:
            _CONTEXTS.pop(token, None)
        msgs = _Warnings()
        per = {}
        for row, out, warned in got:
            msgs.update(warned)
            if out is not None:
                per[row] = out
        if not per:
            raise ValueError("no sampled setting has an entry")
        rows = sorted(per)
        reruns = np.array([per[r][0] for r in rows])
        if np.isnan(reruns).all():
            raise ValueError("no sampled setting's rerun has a Sharpe ratio")
        from .overfitting import _first_best
        best = rows[_first_best(reruns / math.sqrt(self.periods))]  # the first of ties
        own = float(per[best][0])
        M = np.vstack([per[r][1] for r in rows])  # sampled settings x runs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a run where every Sharpe is NaN: NaN
            maxima = np.nanmax(np.where(np.isnan(M), -np.inf, M), axis=0)
        maxima[np.isneginf(maxima)] = np.nan
        msgs.emit(stacklevel=2)
        from .research import _ranked
        return {"sharpe": own, "table_sharpe": float(t.at[best, "sharpe"]), "best": best, "sample": chosen,
                "with_entries": len(per), "runs": maxima, "backtests": (int(runs) + 1) * len(per),
                **_ranked(own, maxima)}

    def percentile(self, i) -> float:
        """The share of the other settings (with a Sharpe ratio) that setting *i* beats, in percent."""
        s = self.table["sharpe"].astype(float)
        own = s.iloc[i]
        others = s.drop(index=i).dropna()
        return float((others < own).mean() * 100) if len(others) and not math.isnan(own) else math.nan

    def report(self, *, train=None, test=None, min_trades: int = 0, draws: int = 10_000, block: int | None = None,
               blocks: int = 16, seed: int = 0, switch_cost=_DEFAULT, control_runs: int | None = None,
               control_sample: int | None = 200, workers=None):
        """One table (D5): the number of settings, distinct programs and trials,
        N_eff, the best setting and its naive interval, the reference's
        percentile, DSR, ``dsr_eff``, the max-statistic p, PBO; given
        ``train`` and ``test``, walk-forward's out-of-sample Sharpe, with the
        switching cost from the picks' holdings unless ``switch_cost=`` says
        otherwise (``walk_forward_switch_cost`` names the model); and, given
        ``control_runs``, the best-vs-best random-entry control on a sample
        of ``control_sample`` settings, with the real best's rerun and table
        Sharpe ratios and a note when they differ (it runs ``control_runs`` + 1 backtests per
        sampled setting, so it is off by default). A statistic that can't be
        computed (too few periods, every setting flat) is NaN, with the reason
        under ``notes``.

        For a signal whose score has a horizon (design 0030 D12), the
        interval is Hansen–Hodrick's, ``block`` defaults to three horizons,
        PBO and walk-forward leave out the periods not yet known, and the
        report adds ``horizon`` and ``dsr_serial``. Otherwise ``block``
        defaults to 1."""
        import pandas as pd

        out: dict = {}
        notes = []
        t = self.table
        out["settings"] = len(t)
        out["errors"] = int(t["error"].notna().sum())
        out["programs"] = int((t["error"].isna() & t["same_as"].isna()).sum())
        try:
            b = self.best()
            out["best"] = int(b.name)
            out["best_setting"] = {p: b[p] for p in self.parameters}
            out["best_sharpe"] = float(b["sharpe"])
            out["best_sharpe_ci"] = (float(b["sharpe_lo"]), float(b["sharpe_hi"]))
        except ValueError as e:
            notes.append(f"best: {e}")
        if self.reference is not None:
            out["reference"] = int(self.reference)
            out["reference_sharpe"] = float(t.at[self.reference, "sharpe"])
            out["reference_percentile"] = self.percentile(self.reference)
        out["median_sharpe"] = float(t["sharpe"].astype(float).median())
        if self.horizon is not None:
            out["horizon"] = self.horizon
        try:
            d = self.deflated_sharpe(draws=draws, seed=seed, **({} if block is None else {"block": block}))
            out.update(trials=d["n"], n_eff=d["n_eff"], dsr=d["dsr"], dsr_eff=d["dsr_eff"], p_max=d["p_max"])
            if self.horizon is not None:
                out["dsr_serial"] = d["dsr_serial"]
        except ValueError as e:
            out.update(trials=math.nan, n_eff=math.nan, dsr=math.nan, dsr_eff=math.nan, p_max=math.nan)
            if self.horizon is not None:
                out["dsr_serial"] = math.nan
            notes.append(f"deflated_sharpe: {e}")
        if self._recorder is not None:
            try:
                got = self._recorder.report(out.get("best"))
                out.update(got)
                notes.append(f"ledger: p_max_ledger is valid for one look; the ledger has {got['looks']} so far")
            except ValueError as e:
                notes.append(f"ledger: {e}")
        try:
            out["pbo"] = self.pbo(blocks=blocks)["pbo"]
        except ValueError as e:
            out["pbo"] = math.nan
            notes.append(f"pbo: {e}")
        if train is not None and test is not None:
            try:
                wf = self.walk_forward(train=train, test=test, min_trades=min_trades, switch_cost=switch_cost)
                st = wf["stats"]
                out["walk_forward_sharpe"] = st["sharpe"]
                out["walk_forward_ci"] = (st["sharpe_lo"], st["sharpe_hi"])
                out["walk_forward_picks"] = wf["picks"]
                out["walk_forward_switch_cost"] = wf["switch_cost_model"]
                out["walk_forward_switch_costs"] = float(wf["windows"]["switch_cost"].sum())
                if wf["kind"] == "score":
                    out["walk_forward_score_mean"] = wf["stats"]["score_mean"]
            except ValueError as e:
                notes.append(f"walk_forward: {e}")
        if control_runs:
            try:
                c = self.random_entry_control(runs=control_runs, sample=control_sample, seed=seed, workers=workers)
                out["control_sample"] = len(c["sample"])
                out["control_best"] = c["best"]
                out["control_best_sharpe"] = c["sharpe"]
                out["control_best_table_sharpe"] = c["table_sharpe"]
                if not (c["sharpe"] == c["table_sharpe"]
                        or (math.isnan(c["sharpe"]) and math.isnan(c["table_sharpe"]))):
                    notes.append(f"random_entry_control: the real best (row {c['best']}) rerun on its rebuilt "
                                 f"entries has a Sharpe of {c['sharpe']:.4f}, its backtest {c['table_sharpe']:.4f} "
                                 f"(a limit entry rested, for example); the rerun's is ranked")
                out["control_percentile"] = c["percentile"]
                out["control_median"] = c["median"]
            except ValueError as e:
                notes.append(f"random_entry_control: {e}")
        out["notes"] = notes
        return pd.Series(out, dtype=object, name="sweep")

    def __len__(self) -> int:
        return len(self.settings)

    def __repr__(self) -> str:
        ok = int(self.table["error"].isna().sum())
        return (f"<weir sweep: {len(self.settings)} settings of a {self.kind}, {ok} run, "
                f"{int(self.table['same_as'].notna().sum())} repeated programs, "
                f"{len(self.returns.index)} periods>")
