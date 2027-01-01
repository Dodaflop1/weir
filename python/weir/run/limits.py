"""Fuses on a run (design 0034, D11 and §3.4): what trips them, as pure functions of the steps.

A limit never changes an order. It halts the run, so a replay of the bars trips it at the same step. The dead man's
timer and the operator's halt depend on the clock and are read from the record.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from .. import calendars, durations, engine_py
from .errors import Refused
from .journal import day_of
from .sources import DAY_US, iso

PURE = ("max_order", "max_order_notional", "max_loss", "max_session_loss")  # what a replay finds again


@dataclass(frozen=True)
class Trip:
    """A limit that a step reached: its name, the step's time, the value, and why in words."""
    t: object
    limit: str
    value: float
    detail: str


def _number(name, x, what):
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        raise ValueError(f"`{name}` is {what}, not {x!r}")
    return float(x)


class Limits:
    """Fuses that halt a run. None has a default, and none ever changes an order: a strategy that should trade smaller
    says so in its sizing.

    * ``max_order``: the largest quantity that one order may open; ``max_order_notional``: the largest value, at the
      close it is decided on. Every order of a step is checked before any is sent. One that only closes a position is
      never held up.
    * ``max_loss``: how far the strategy's equity may fall from where the run began, and ``max_session_loss`` from
      where the session began (a UTC day without a calendar). Below 1 it is a fraction of that equity, above 1 an
      amount of money.
    * ``dead_man``: the longest time without a finished bar while the market is open (``"5min"``). It needs the run's
      ``calendar=``.

    ``check(backtest)`` says where the limits would have halted a run over the same bars."""

    def __init__(self, *, max_order=None, max_order_notional=None, max_loss=None, max_session_loss=None,
                 dead_man=None):
        self.max_order = _number("max_order", max_order, "a quantity above 0")
        self.max_order_notional = _number("max_order_notional", max_order_notional, "an amount of money above 0")
        self.max_loss = self._loss("max_loss", max_loss)
        self.max_session_loss = self._loss("max_session_loss", max_session_loss)
        self.dead_man = dead_man
        self._dead_man_us = None if dead_man is None else durations.parse(dead_man)

    @staticmethod
    def _loss(name, x):
        x = _number(name, x, "a fraction below 1, such as 0.1, or an amount of money above 1")
        if x == 1.0:
            raise ValueError(f"`{name}=1` could be all of the equity or 1 of its currency: give a fraction below 1 or "
                             "an amount above 1")
        return x

    def _table(self) -> dict:
        """As ``run.toml`` keeps them."""
        return {**{n: getattr(self, n) for n in PURE}, "dead_man_us": self._dead_man_us}

    @classmethod
    def _of(cls, table) -> "Limits":
        out = cls(**{n: table.get(n) for n in PURE})
        out._dead_man_us = table.get("dead_man_us")
        out.dead_man = None if out._dead_man_us is None else f"{out._dead_man_us // 1000}ms"
        return out

    def _missing(self) -> list:
        """Of the three limits, those that aren't set."""
        return [name for name, x in (("max_order", self.max_order or self.max_order_notional),
                                     ("max_loss", self.max_loss or self.max_session_loss),
                                     ("dead_man", self._dead_man_us)) if x is None]

    def _fit(self, program) -> None:
        """Refuse a limit that can't be checked on ``program`` before its orders are sent."""
        size = getattr(program, "size_used", None)  # the rules' `Orders(size=)`, or the decorator's
        if not (self.max_order or self.max_order_notional) or size is None or program.size_at == "decision":
            return  # one decided at the close is in the order (design 0036, phase 3)
        if not isinstance(size.value, (int, float)):
            given = [f"`{n}`" for n in ("max_order", "max_order_notional") if getattr(self, n)]
            raise Refused(f"`{program.name}` has a size that changes from bar to bar (`Orders(size=)`) and is worked out "
                          f"at the fill, so {' and '.join(given)} can't be checked before the order is sent: leave "
                          f"{'it' if len(given) == 1 else 'them'} out, or run it on paper with `size_at=\"decision\"` "
                          "(a run at a real broker needs a fixed size)")
        if size.mode == 3.0:
            raise Refused(f"`{program.name}` sizes with `risk()`, so an entry's quantity isn't known until it fills, and "
                          "`max_order` can't be checked before the order is sent: leave it out, or size another way")

    def check(self, result, data=None, *, calendar=None) -> list:
        """Where the limits would have halted a run over the bars of ``result``, a backtest: a ``Trip`` for each limit
        reached, at the first step that reached it, in the order of time. A run halts at the first one. ``data``, the
        bars of the backtest, is needed for ``max_order`` and ``max_order_notional`` on a strategy: they are checked
        at each bar's close. ``calendar`` is the run's. The dead man's timer isn't checked: a backtest has no clock."""
        from .book import Rebuild
        program = getattr(result, "portfolio", None) or result.strategy
        self._fit(program)
        bars = _utc(result.bars).sort_index(level=0, kind="stable", sort_remaining=False)
        panel = bars.index.nlevels == 2
        portfolio = hasattr(program, "long_only")
        closes = {}
        if (self.max_order or self.max_order_notional) and not portfolio:
            if data is None:
                raise ValueError("`max_order` is checked at each bar's close, which a backtest doesn't keep: give its "
                                 "bars too, `check(result, data)`")
            frame = _utc(data)
            if len(frame) != len(bars) or not frame.index.sort_values().equals(bars.index.sort_values()):
                raise ValueError("`data` isn't the bars of this backtest")
            times = _us(frame.index.get_level_values(0))
            names = frame.index.get_level_values(1) if panel else [program.name] * len(frame)
            closes = {(t, i): float(c) for t, i, c in zip(times, names, frame["close"].to_numpy(dtype=float))}
        watch = Watch(self, program, float(program.capital), Sessions(calendar))
        first = {}
        for t, step in Rebuild(program, None if panel else program.name).steps(bars, 0, len(bars)):
            equity = step.account["equity"] if portfolio else step[1]
            present = step.values if portfolio else step[0]
            now = {i: v["mark"] for i, v in step.values.items()} if portfolio else {
                i: closes.get((t, i), math.nan) for i in present}
            for trip in watch.step(t, step, now, equity):
                first.setdefault(trip.limit, trip)
        import pandas as pd
        return [Trip(pd.Timestamp(x.t, unit="us", tz="UTC"), x.limit, x.value, x.detail)
                for x in sorted(first.values(), key=lambda x: x.t)]

    def __eq__(self, other) -> bool:
        return isinstance(other, Limits) and self._table() == other._table()

    __hash__ = None

    def __repr__(self) -> str:
        given = [f"{n}={getattr(self, n)!r}" for n in (*PURE, "dead_man") if getattr(self, n) is not None]
        return f"Limits({', '.join(given)})"


def _us(index) -> list:
    return index.tz_localize(None).to_numpy().astype("datetime64[us]").astype("int64").tolist()


def _utc(frame):
    """The frame with its times in UTC, as a run reads them."""
    import pandas as pd
    index = frame.index
    times = index.get_level_values(0)
    if not isinstance(times, pd.DatetimeIndex):
        raise ValueError("the bars need times: a DatetimeIndex, or an index of (timestamp, instrument)")
    times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
    if index.nlevels == 2:
        times = pd.MultiIndex.from_arrays([times, index.get_level_values(1)])
    return frame.set_axis(times)


class Sessions:
    """The trading sessions of a calendar; UTC days without one."""

    def __init__(self, calendar=None):
        self.table = None if calendar is None else calendars.table_for(calendars.resolve(calendar), "1D",
                                                                       float(DAY_US))

    def _near(self, t):
        year = 1970 + int(t // DAY_US / 365.2425)
        return [self.table.piece(k) for k in (year - 1, year, year + 1)
                if self.table.first_year <= k <= self.table.last_year]

    def of(self, t: int):
        """What tells the session of a bar stamped ``t`` from others: its date."""
        if self.table is None:
            return day_of(t)
        before = None
        for starts, ends, dates in self._near(t):
            i = bisect.bisect_right(starts, t) - 1
            if i >= 0 and t < ends[i]:
                return int(dates[i])
            before = int(dates[i]) if i >= 0 else before
        return t // DAY_US if t % DAY_US == 0 or before is None else before  # a daily bar, stamped with its date

    def due(self, since: float, span: int) -> float:
        """When the market will have been open for ``span`` µs after ``since``; infinity past the calendar's end."""
        if self.table is None:
            return since + span
        for k in range(self.table.first_year, self.table.last_year + 1):
            if (k - 1969) * 366 * DAY_US < since:
                continue
            for start, end, _ in zip(*self.table.piece(k)):
                if end <= since:
                    continue
                start = max(float(start), since)
                if start + span <= end:
                    return start + span
                span -= end - start
        return math.inf

    def longest_bar(self, bar_us: int, near: int) -> float:
        """How long the market is open during one bar, at most."""
        if self.table is None or bar_us < DAY_US:
            return bar_us
        return max((float(e - s) for p in self._near(near) for s, e, _ in zip(*p)), default=bar_us)


class Watch:
    """The pure limits over the steps of a run, in order. ``step`` gives the ``Trip``s of one."""

    def __init__(self, limits: Limits, program, start: float, sessions: Sessions):
        self.limits, self.program, self.start, self.sessions = limits, program, start, sessions
        self.portfolio = hasattr(program, "long_only")
        self.last = self.session_start = start  # the equity at the step before, and as the session began
        self.session = None
        self.closes: dict = {}  # instrument -> its last close that is a number

    def saw(self, closes: dict) -> None:
        self.closes.update({i: c for i, c in closes.items() if not math.isnan(c)})

    def step(self, t: int, step, closes: dict, equity: float) -> list:
        limits, out = self.limits, []
        self.saw(closes)
        if limits.max_order or limits.max_order_notional:
            for inst, reason, q, close in self._orders(step, closes):
                for name, x, most in (("max_order", q, limits.max_order),
                                      ("max_order_notional", q * abs(close) * self._point_value(),
                                       limits.max_order_notional)):
                    # an order without any price so far can't be checked, so it isn't let through
                    if most is not None and not x <= most and not any(o.limit == name for o in out):
                        out.append(Trip(t, name, x, f"{name}: the {reason} order of {inst} decided at {iso(t)} is "
                                                    f"{x!r}, above {most!r}"))
        self._session(t)
        if not math.isnan(equity):
            for name, most, start, since in (("max_loss", limits.max_loss, self.start, "the run"),
                                             ("max_session_loss", limits.max_session_loss, self.session_start,
                                              "the session")):
                if most is not None and lost(start, equity, most):
                    out.append(Trip(t, name, start - equity, f"{name}: the equity at {iso(t)} is {equity!r}, "
                                    f"{start - equity!r} below the {start!r} that {since} began with; the limit is "
                                    f"{most!r}"))
            self.last = equity
        return out

    def begun_at(self, equity: float) -> "Watch":
        """The same limits, counted from here on: a run begins at the end of its warm-up. The last step may have no
        equity (a bar without a close): then from the last one that had."""
        out = Watch(self.limits, self.program, self.last if math.isnan(equity) else equity, self.sessions)
        out.closes = self.closes
        return out

    def _session(self, t) -> None:
        session = self.sessions.of(t)
        if session != self.session:
            self.session, self.session_start = session, self.last

    def note(self, t: int, equity: float) -> None:
        """A step that was checked before: only where the equity went."""
        self._session(t)
        self.last = self.last if math.isnan(equity) else equity

    def _point_value(self) -> float:
        return 1.0 if self.portfolio else self.program.size_used.point_value

    def _rounded(self, q: float) -> float:
        """In whole lots, where the lot is a number."""
        lot = self.program.lot
        return q if lot is None or isinstance(lot, str) else engine_py.lot_units(q, lot)

    def _orders(self, step, closes):
        """``(instrument, reason, quantity, close)`` of what each order of a step opens, by the instrument's name: a
        backtest has them in another order than a run. What only closes a position isn't here: no limit holds it up."""
        if self.portfolio:
            for inst, it in sorted(step.intents.items()):
                held = step.values[inst]["units"] if inst in step.values else 0.0
                after = held + it.qty
                q = abs(it.qty) if held * it.qty >= 0.0 else abs(after) if after * it.qty > 0.0 else 0.0
                if it.reason != "liquidation" and not q <= 0.0:
                    yield inst, it.reason, q, self.closes.get(inst, math.nan)
            return
        for inst, s in sorted(step[0].items()):
            close = self.closes.get(inst, math.nan)
            # an entry that waits for a newer cost counts: a backtest's columns don't say that it waits
            for it in [*getattr(s, "_waiting", ()), *s.intents]:
                if it["reason"] not in ("entry", "add"):
                    continue
                q = it["qty"] if "qty" in it else self._rounded(
                    entry_quantity(self.program.size_used, s.values["equity"], close))
                if it["type"] == "market":  # a reversal closes the old position first, out of the same capacity
                    held = abs(s.values["position"]) if it["reason"] == "entry" else 0.0
                    q = min(q, it.get("max_qty", math.inf) - held)
                if q > 0.0 or math.isnan(q):
                    yield inst, it["reason"], q, close


def lost(start: float, equity: float, most: float) -> bool:
    """Whether the fall from ``start`` to ``equity`` has reached a limit: a fraction of ``start`` below 1, else money."""
    return start - equity >= (most * start if most < 1.0 else most)


def entry_quantity(size, equity: float, price: float) -> float:
    """An entry's quantity by its sizing rule, at ``price``: the broker sizes it at the fill, which isn't known yet."""
    if size.mode == 0.0:
        return abs(size.value)
    if not price > 0.0:
        return math.nan
    money = size.value if size.mode == 1.0 else size.value * equity
    return max(money, 0.0) / (price * size.point_value)
