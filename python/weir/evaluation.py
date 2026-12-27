"""Three functions of ``weir.research``, corrected outside ``research.py``.

``research.py`` stays byte for byte as it is while the bull-flag shadow run hashes it (design 0042, D2), so
``weir/__init__`` sets ``weir.research.forward_returns``, ``weir.research.information_coefficient`` and
``weir.research.random_entry_control`` to the functions here, as it sets ``weir.research.fragility`` (design 0026,
D1). When the shadow run has stopped, they can move into ``research.py`` in place of the ones there. After reloading
``weir.research``, reload ``weir`` too, or its old functions come back.

* ``forward_returns`` divided one instrument's price by another's on a panel indexed by (time, instrument).
* ``information_coefficient`` gave equal values different ranks, in the order of their rows.
* ``random_entry_control`` took an entry's side from the position after the fill, which is 0 when the trade also
  closed on that bar, so its random runs left those entries out (design 0017, §17.7, on the sweep's control).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.research import ...``.
"""

from __future__ import annotations

import datetime as _dt
import re

import numpy as np

from . import research

# research.py's own function, whose "pearson" is the plain correlation: kept here because only that file may call
# np.corrcoef (tests/test_memory_layout.py). If this module is reloaded, research has the one below by then.
_correlation = getattr(research.information_coefficient, "_original", research.information_coefficient)
_forward_returns = getattr(research.forward_returns, "_original", research.forward_returns)


def forward_returns(prices, k: int = 1) -> np.ndarray:
    """Simple return over the *next* ``k`` ticks: ``p[t+k] / p[t] - 1`` (NaN for the last ``k``).

    On a panel, indexed by (time, instrument), each instrument's next ``k`` ticks are its own, in time order, and its
    last ``k`` are NaN; the returns are in the order of the rows. A wide table, with a column per instrument, works
    too, and so do one instrument's prices indexed by (date, time of day). If the second
    level holds numbers such as 930, its name has to say what they are (``time`` or ``instrument``). Hours as numbers (9,
    10, ...), as ``groupby([index.date, index.hour])`` gives, are read as instruments: name that level ``hour`` (or
    ``minute``). A table by symbol, then time of day, is the wrong way round. That is noticed only if both levels are
    named, such as ``symbol`` and ``time``; else it counts as one instrument. An array has no index: give a panel's
    prices as a pandas Series."""
    index = getattr(prices, "index", None)
    levels = getattr(index, "nlevels", 1)
    if levels == 1:
        return _forward_returns(prices, k)
    if levels != 2:
        raise ValueError(f"`forward_returns` takes the prices of one instrument, or of a panel indexed by (time, "
                         f"instrument); this index has {levels} levels: {list(index.names)}")
    from . import checks, index_order
    level = index.levels[1][np.unique(index.codes[1][index.codes[1] >= 0])]
    clock = _clock_times(level)
    if not clock or index_order._says(index.names[0], index_order._INSTRUMENT):  # else no order to doubt
        checks.index_way(index, "prices")
    if clock or _named_a_time(level, index.names[1]):  # one instrument's, in the order of its rows
        return _forward_returns(np.asarray(prices), k)
    p = np.asarray(prices, dtype=np.float64)
    out = np.full_like(p, np.nan)
    when = np.argsort(index.get_level_values(0), kind="stable")
    lane = np.asarray(index.codes[1])
    rows = when[np.argsort(lane[when], kind="stable")]  # each instrument's rows together, in time order
    for own in np.split(rows, np.flatnonzero(np.diff(lane[rows])) + 1):
        out[own] = _forward_returns(p[own], k)
    return out


def _clock_times(level) -> bool:
    """Whether an index's second level holds times of day, which no instrument is named after: ``datetime.time``,
    durations within a day, or text such as 9:30, 09:30:00 or 9:30 AM."""
    if level.dtype.kind == "m":
        return bool(len(level)) and bool(((level >= _dt.timedelta(0)) & (level < _dt.timedelta(days=1))).all())
    values = level.tolist()
    return bool(values) and (all(isinstance(v, _dt.time) for v in values) or
                             all(isinstance(v, str) and _CLOCK.fullmatch(v) for v in values))


def _named_a_time(level, name) -> bool:
    """Whether the second level's name says it is a time, an hour or a minute, and not an instrument's, as
    ``expiry_time`` does.
    Whole numbers such as 930, which can be times or ids, are refused unless the name says which."""
    from . import index_order
    if index_order._says(name, index_order._INSTRUMENT):
        return False
    if index_order._says(name, _CLOCK_NAME):
        return True
    values = level.tolist()
    if values and _clock_numbers(values):
        some = " and ".join(repr(v) for v in (values[0], values[-1]))
        raise ValueError("`forward_returns` can't tell what the second level of the index holds: numbers such as "
                         f"{some} can be times of day or instruments. Name the levels: `prices.index.names = "
                         "[\"date\", \"time\"]` for one instrument's prices, or `[\"date\", \"instrument\"]` for a panel's")
    return False


def _clock_numbers(values) -> bool:
    """Whether whole numbers, or text of them, can all be times of day: HHMM, or HHMMSS with whole minutes. Numbers
    below 100 alone (0, 1, 2, ...) aren't taken for minutes past midnight."""
    try:
        x = np.array([float(v) for v in values])
    except (TypeError, ValueError):
        return False
    if not np.all((x >= 0) & (x == np.floor(x))) or x.max() < 100:
        return False
    if x.max() >= 10_000:
        if np.any(x % 100):
            return False
        x = x // 100
    return bool(np.all((x <= 2400) & (x % 100 < 60)))


_CLOCK_NAME = re.compile(r"time|hour|minute")
_CLOCK = re.compile(r"\s*(([01]?\d|2[0-4]):[0-5]\d(:[0-5]\d(\.\d+)?)?\s*([AaPp]\.?[Mm]\.?|Z|[+-]\d\d:?\d\d)?"
                    r"|(0?\d|1[0-2])\s*[AaPp]\.?[Mm]\.?)\s*")

forward_returns._original = _forward_returns


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 0, equal values sharing the average of the places they take. Without equal values they are
    ``argsort(argsort(x))``, so a correlation of them keeps its bits."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts) - 1
    return ((last - counts + 1 + last) / 2.0)[inverse]


def information_coefficient(signal_values, fwd_returns, method: str = "spearman") -> float:
    """Correlation between a signal and forward returns over rows where both are finite.

    ``method="spearman"`` correlates their ranks, equal values sharing their average rank, as ``ic_series`` does;
    ``"pearson"`` correlates the values. NaN with fewer than 3 such rows, or when the signal or the returns are
    the same on all of them."""
    s = np.asarray(signal_values, dtype=np.float64)
    r = np.asarray(fwd_returns, dtype=np.float64)
    m = np.isfinite(s) & np.isfinite(r)
    if m.sum() < 3:
        return float("nan")
    s, r = s[m], r[m]
    if (s == s[0]).all() or (r == r[0]).all():
        return float("nan")
    if method == "spearman":
        s, r = _average_ranks(s), _average_ranks(r)
        method = "pearson"
    return _correlation(s, r, method)


information_coefficient._original = _correlation


def decides(res) -> np.ndarray:
    """Whether each row of a result has prices, so that the strategy decides on it. A row without has no equity, but for
    a futures position closed on it (its contract's expiry, or an exit where it rolls), whose equity is the cash."""
    out = np.isfinite(res.bars["equity"].to_numpy(dtype=float))
    chain = getattr(res, "futures", None)
    if chain is not None:
        out &= np.isfinite(chain.frame[["open", "high", "low", "close"]].to_numpy(dtype=float)).all(axis=1)
    return out


def entry_plan(res, start: int) -> tuple[list, int]:
    """``research._entry_plan`` with two corrections. Each entry's side is taken from the quantity filled, which a
    trade that closes on its entry's bar has too. And an entry may go only on a row that has prices, up to the last
    but one of them: the strategy decides nothing on a row without, so an entry there would be lost. The order and
    the errors are the same, so where every row has prices and no trade closes on its entry's bar, the same seed
    draws the same random entries."""
    plan, total = research._entry_plan(res, start)
    filled = ~np.isnan(res.bars["entry_price"].to_numpy(dtype=float))
    priced = decides(res)
    side = np.sign(res.bars["entry_qty"].to_numpy(dtype=float))
    if not hasattr(res, "instruments"):
        lanes = [(None, np.arange(len(res.bars)))]
    else:
        lanes = [(name, rows) for name, rows in ((n, res._rows[n]) for n in res.instruments) if filled[rows].any()]
    out = []
    for (name, rows), (room, _) in zip(lanes, plan, strict=True):
        if len(room) and not priced[rows].all():
            room = rows[start:][priced[rows[start:]]][:-1]
        sides = side[rows[filled[rows]]]
        if len(room) < len(sides):
            where = "" if name is None else f"instrument {name!r}: "
            raise ValueError(f"{where}need room for {len(sides)} random entries after bar {start}, but only "
                             f"{len(room)} rows with prices can take one")
        out.append((room, sides))
    return out, total


def random_entry_control(strategy, data=None, *, runs: int = 300, seed: int = 0, start: int = 0,
                         periods: int = 252, freq: str | None = "B", engine: str | None = None, **cols) -> dict:
    """Is the strategy's *timing* worth anything? Keep its exits, levels, sizing
    and costs, and give it as many entry signals as it really had (with the
    same sides, a trade that closed on its entry's own bar included) at random bars that have prices, ``runs`` times.

    Returns the strategy's Sharpe, the Sharpe of every random run, and the
    percentage of runs the strategy beats. A strategy whose edge is in its
    entries should beat most of them; one that sits in the middle is mostly
    exits, costs and market drift. Random signals that arrive while in a
    position follow the strategy's ``when_in_position`` policy, as real ones do.
    ``start`` skips a warm-up period when placing random entries.

    A strategy taken from a sweep (``SweepResult.program(i)``) warns W0908:
    it was selected among the sweep's settings, so its percentile against
    single random runs is biased upward. ``SweepResult.random_entry_control``
    compares the best setting with the best of random runs (design 0017, D12).
    """
    among = getattr(strategy, "_selected_among", None)
    if among is not None:
        research._warn_selected(among)
    res = strategy.backtest(data, engine=engine, **cols)
    plan, total = entry_plan(res, start)
    probe = strategy.with_entries()
    rng = np.random.default_rng(seed)
    sharpes = np.empty(runs)
    for k in range(runs):
        column = research._entry_column(plan, rng, res, data, cols)
        r = probe.backtest(data, engine=engine, **{**cols, probe.ENTRY_INPUT: column})
        sharpes[k] = r.stats(periods=periods, freq=freq)["sharpe"]
    own = res.stats(periods=periods, freq=freq)["sharpe"]
    return {"sharpe": own, "runs": sharpes, "entries": total, **research._ranked(own, sharpes)}
