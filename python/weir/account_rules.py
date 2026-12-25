"""Account rules for prop-firm evaluations (design 0037, phase 1: one strategy on one instrument).

A prop firm's evaluation is a test with rules on the account: lose too much in a day and you stop for the day;
let the account fall too far below its best level and you fail; reach the profit target and you pass. These rules
act on the path of the equity, which only the broker knows, so they live in the broker (``engine_py.Broker``'s
account block, flag bit 11), next to margin and liquidation:

    from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close

    rules = AccountRules(calendar=cme, daily_loss=DailyLoss(1_000), max_drawdown=MaxDrawdown(2_000),
                         max_contracts=5, flat_by=before_close("50min"), target=3_000, min_days=2)

    @strategy(size=contracts(1, point_value=2.0), capital=50_000, account_rules=rules, bar="1h")
    def mom(open: Price, high: Price, low: Price, close: Price) -> Orders: ...

    res = mom.backtest(data)
    print(res.evaluation)          # failed on day 12 (2025-03-14, trailing drawdown): ...
    res.evaluation.days            # one row per trading day

A day is a session of the rule set's calendar (design 0018's tables), labelled by its trading date. Every check is
the broker's, on the same path the brackets use, so a backtest and a live run give the same verdict on the same bars.
Phase 1 runs on the Python engine only (``engine="auto"`` picks it); the Rust broker and the IR are phase 2.

**Public** (design 0042): ``AccountRules``, ``DailyLoss``, ``MaxDrawdown`` and ``before_close``.
Everything else in this module is private and may change in any release.
"""

from __future__ import annotations

import math

import numpy as np

from . import engine_py
from .diagnostics import Diagnostic
from .engine_py import EV_DAILY, EV_DRAWDOWN, EV_PASS, FLAT_TIME

__all__ = ["AccountRules", "DailyLoss", "MaxDrawdown", "before_close"]

TRAILS = {"none": 0.0, "eod": 1.0, "intraday": 2.0}
PATHS = {"tradingview": 0.0, "worst": 1.0}


class DailyLoss:
    """The daily loss limit: the day's loss reaching ``amount`` (in the account's currency) flattens the position,
    cancels resting entries and refuses entries until the next trading day. ``basis="equity"`` (the default)
    counts open trades, measured from the equity at the previous day's close; ``basis="realized"`` counts closed
    trades only, checked at exit fills. ``fails=True``: reaching it fails the evaluation instead of pausing it."""

    def __init__(self, amount, *, basis="equity", fails=False):
        self.amount, self.basis, self.fails = amount, basis, fails

    def __repr__(self) -> str:
        return f"DailyLoss({self.amount!r}, basis={self.basis!r}, fails={self.fails!r})"


class MaxDrawdown:
    """The maximum drawdown: equity (open trades included) reaching the threshold fails the evaluation.
    ``trail="eod"`` (the default): the threshold is the highest balance at a day's close less ``amount``;
    ``"intraday"``: the highest equity seen anywhere, open profit included, less ``amount``; ``"none"``: the
    starting balance less ``amount``. ``lock_at="start"`` (the default) stops the trail once the threshold reaches
    the starting balance, ``None`` trails for ever, a number stops it at that balance."""

    def __init__(self, amount, *, trail="eod", lock_at="start"):
        self.amount, self.trail, self.lock_at = amount, trail, lock_at

    def __repr__(self) -> str:
        return f"MaxDrawdown({self.amount!r}, trail={self.trail!r}, lock_at={self.lock_at!r})"


class before_close:
    """A flat-by time relative to each session's close: ``before_close("50min")`` is 15:10 on a 16:00 close and
    11:10 on a 12:00 half day."""

    def __init__(self, duration):
        self.duration = duration

    def __repr__(self) -> str:
        return f"before_close({self.duration!r})"


class AccountRules:
    """A prop firm's rule set for one evaluation account (design 0037, D1-D10). Every field is optional except
    ``calendar`` (W0236 without it), and at least one rule is needed (W0237).

    * ``calendar``: what "a day" is: an exchange code (``"CMES"``, with ``weir-signals[calendars]``), ``"FX"``,
      a :class:`weir.Calendar` (e.g. ``Calendar.session("America/Chicago", "17:00", "16:00")`` for CME), or
      ``"24/7"`` with ``tz=`` (days from midnight to midnight in that zone).
    * ``daily_loss``: a :class:`DailyLoss`; ``max_drawdown``: a :class:`MaxDrawdown`.
    * ``max_contracts``: the largest position, in the strategy's own units; a larger entry is cut to it (W0960).
    * ``max_trades_per_day``: entry fills per trading day; further entries are refused (W0959).
    * ``flat_by``: ``"HH:MM"`` in the calendar's zone, or :class:`before_close`: the position is flattened at the
      close of the last bar that ends by then, and no entry fills until the next session.
    * ``target`` (with ``min_days`` trading days and an optional ``max_day_share``, the best day's share of the
      profit at most): the evaluation passes at a day's close when the account is flat and the balance has gained
      ``target``. ``on_pass="stop"`` (the default) stops trading then; ``"continue"`` keeps trading under the
      rules.
    * ``path``: ``"tradingview"`` (the default: within a bar, the extreme nearer the open comes first) or
      ``"worst"`` (on each bar, the order that reaches a rule if either does).
    * ``start``: a timestamp; before it the broker places no orders (indicators warm up), and the evaluation's
      starting balance is the equity there.

    The strategy needs ``bar=`` (the bar's length: a day closes on the first bar whose end reaches the session's
    end, and the flat-by rule reads it; W0239)."""

    def __init__(self, calendar=None, *, tz="UTC", daily_loss=None, max_drawdown=None, max_contracts=None,
                 max_trades_per_day=None, flat_by=None, target=None, min_days=0, max_day_share=None,
                 on_pass="stop", path="tradingview", start=None):
        self.calendar, self.tz = calendar, tz
        self.daily_loss, self.max_drawdown = daily_loss, max_drawdown
        self.max_contracts, self.max_trades_per_day, self.flat_by = max_contracts, max_trades_per_day, flat_by
        self.target, self.min_days, self.max_day_share = target, min_days, max_day_share
        self.on_pass, self.path, self.start = on_pass, path, start

    def __repr__(self) -> str:
        fields = [f"calendar={self.calendar!r}"]
        for k in ("daily_loss", "max_drawdown", "max_contracts", "max_trades_per_day", "flat_by", "target"):
            if getattr(self, k) is not None:
                fields.append(f"{k}={getattr(self, k)!r}")
        return f"AccountRules({', '.join(fields)})"


# --- compilation: the broker's account block (§5.1) -----------------------------------------
def _number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _w(code, msg, label, hints) -> Diagnostic:
    return Diagnostic(code, msg, None, label, hints)


def _amount(x, what, out) -> float:
    """A positive finite amount, else NaN after a W0237."""
    if _number(x) and 0.0 < float(x) < math.inf:
        return float(x)
    out.append(_w("W0237", f"{what} must be a positive amount, not {x!r}", what,
                  ["amounts are in the account's currency, e.g. `DailyLoss(1_000)` for $1,000 (design 0037, §4)"]))
    return math.nan


def _tod_us(text) -> float | None:
    """A ``"HH:MM"`` time of day in microseconds, or None."""
    import datetime as dt

    from .calendars import CalendarError, _tod
    try:
        return float(_tod(text, "flat_by") // dt.timedelta(microseconds=1))
    except (CalendarError, ValueError, TypeError):
        return None


def _start_us(x) -> float | None:
    import pandas as pd
    try:
        ts = pd.Timestamp(x)
    except (TypeError, ValueError):
        return None
    if ts is pd.NaT:
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return float(ts.value // 1000)


def _sample_sessions(table, n=40):
    """The table's first ``n`` sessions ``[(start, end)]``: what the compile-time checks look at."""
    out = []
    for k in range(table.first_year, table.last_year + 1):
        s, e, _ = table.piece(k)
        out += list(zip(s.tolist(), e.tolist()))
        if len(out) >= n:
            break
    return out[:n]


def compile_rules(rules, capital, bar, sleeves) -> tuple:
    """``(params, diagnostics)``: the broker's account block (``engine_py.ACCOUNT_PARAMS``) for ``rules``, or
    None with the compile-time diagnostics of §4 (W0236-W0239)."""
    from . import calendars as cals
    from . import durations
    from .orders import _duration_us

    out: list = []
    if not isinstance(rules, AccountRules):
        return None, [_w("W0237", f"account_rules must be an AccountRules(...), not {type(rules).__name__}",
                         "account_rules", ["from weir.account_rules import AccountRules (design 0037, §4)"])]
    if sleeves is not None:
        return None, [_w("W0238", "account rules apply to one strategy on one instrument in this version",
                         "sleeves", ["each sleeve as its own evaluation is phase 3 of design 0037, and one evaluation "
                                     "across instruments a later phase (D8): drop `sleeves=` and run one "
                                     "instrument"])]
    if rules.calendar is None:
        out.append(_w("W0236", "account rules need `calendar=`: what a trading day is", "calendar",
                      ["a firm resets its daily numbers at the exchange's session roll: for CME futures, "
                       "`calendar=\"CMES\"` or `Calendar.session(\"America/Chicago\", \"17:00\", \"16:00\")`",
                       "for crypto, `calendar=\"24/7\"` with `tz=` (days from midnight to midnight there; design "
                       "0037, D1)"]))
        return None, out
    try:
        cal = cals.resolve(rules.calendar, rules.tz)
        table = cals.table_for(cal, "1D", 0.0)
        table.bounds()
    except cals.CalendarError as e:
        return None, [_w("W0236", f"account rules: {e}", "calendar", list(e.hints))]
    if bar is None:
        out.append(_w("W0239", "account rules need `bar=` on the strategy: the bar's length", "bar",
                      ["a day closes on the first bar whose end reaches the session's end, and the flat-by rule "
                       "flattens at the close of the last bar that ends by then: both need the bar's length, e.g. "
                       "`@strategy(..., bar=\"1h\")` (design 0037, D1 and D6)"]))
        return None, out
    bar_us = float(_duration_us(bar, "bar"))
    any_rule = any(getattr(rules, k) is not None for k in ("daily_loss", "max_drawdown", "max_contracts",
                                                         "max_trades_per_day", "flat_by", "target"))
    if not any_rule:
        out.append(_w("W0237", "an AccountRules with no rule", "account_rules",
                      ["give at least one of daily_loss=, max_drawdown=, max_contracts=, max_trades_per_day=, "
                       "flat_by= or target= (design 0037, §4)"]))
    daily, basis, dfails = math.nan, 0.0, 0.0
    d = rules.daily_loss
    if d is not None:
        if not isinstance(d, DailyLoss):
            out.append(_w("W0237", f"daily_loss must be a DailyLoss(...), not {type(d).__name__}", "daily_loss", []))
        else:
            daily = _amount(d.amount, "DailyLoss's amount", out)
            if d.basis not in ("equity", "realized"):
                out.append(_w("W0237", f"DailyLoss(basis={d.basis!r}) is not an option", "daily_loss",
                              ['`basis="equity"` counts open trades (the default), `"realized"` closed trades only']))
            if not isinstance(d.fails, (bool, np.bool_)):
                out.append(_w("W0237", f"DailyLoss(fails={d.fails!r}) must be True or False", "daily_loss", []))
            basis, dfails = float(d.basis == "realized"), float(bool(d.fails))
    dd, trail, lock = math.nan, 0.0, math.inf
    m = rules.max_drawdown
    if m is not None:
        if not isinstance(m, MaxDrawdown):
            out.append(_w("W0237", f"max_drawdown must be a MaxDrawdown(...), not {type(m).__name__}",
                          "max_drawdown", []))
        else:
            dd = _amount(m.amount, "MaxDrawdown's amount", out)
            if m.trail not in TRAILS:
                out.append(_w("W0237", f"MaxDrawdown(trail={m.trail!r}) is not an option", "max_drawdown",
                              ['`trail="eod"` (the default), `"intraday"` or `"none"` (design 0037, D4)']))
            trail = TRAILS.get(m.trail, 0.0)
            if m.lock_at == "start":
                lock = float(capital)
            elif m.lock_at is None:
                lock = math.inf
            elif _number(m.lock_at) and abs(float(m.lock_at)) < math.inf:
                lock = float(m.lock_at)
                if not math.isnan(dd) and lock < float(capital) - dd:
                    out.append(_w("W0237", f"MaxDrawdown(lock_at={m.lock_at!r}) is below the starting threshold "
                                           f"{float(capital) - dd!r}", "max_drawdown",
                                  ["the trail stops once the threshold reaches `lock_at`, so it can't be below "
                                   "the starting balance less the amount (design 0037, D4)"]))
            else:
                out.append(_w("W0237", f"MaxDrawdown(lock_at={m.lock_at!r}) is not an option", "max_drawdown",
                              ['`lock_at="start"` (the default), `None` or a balance (design 0037, D4)']))
    if not math.isnan(daily) and not math.isnan(dd) and daily >= dd:
        out.append(_w("W0237", f"the daily loss limit ({daily!r}) is at or above the drawdown ({dd!r})",
                      "account_rules", ["a daily limit that large never acts before the drawdown fails the "
                                        "evaluation: check the firm's numbers (design 0037, §4)"]))
    target = math.nan
    if rules.target is not None:
        target = _amount(rules.target, "target", out)
    min_days = rules.min_days
    if not (_number(min_days) and float(min_days) >= 0.0 and float(min_days).is_integer()):
        out.append(_w("W0237", f"min_days={min_days!r} must be a whole number of days, at least 0", "min_days", []))
        min_days = 0
    share = math.nan
    if rules.max_day_share is not None:
        if _number(rules.max_day_share) and 0.0 < float(rules.max_day_share) <= 1.0:
            share = float(rules.max_day_share)
        else:
            out.append(_w("W0237", f"max_day_share={rules.max_day_share!r} must be a fraction above 0 and at most 1",
                          "max_day_share", ["e.g. 0.5: the best day is at most half the total profit"]))
    trades = 0.0
    if rules.max_trades_per_day is not None:
        n = rules.max_trades_per_day
        if _number(n) and float(n) >= 1.0 and float(n).is_integer() and float(n) < 2.0 ** 53:
            trades = float(n)
        else:
            out.append(_w("W0237", f"max_trades_per_day={n!r} must be a whole number, at least 1",
                          "max_trades_per_day", []))
    contracts = math.inf
    if rules.max_contracts is not None:
        contracts = _amount(rules.max_contracts, "max_contracts", out)
        if math.isnan(contracts):
            contracts = math.inf
    if rules.on_pass not in ("stop", "continue"):
        out.append(_w("W0237", f"on_pass={rules.on_pass!r} is not an option", "on_pass",
                      ['`on_pass="stop"` (the default) or `"continue"` (design 0037, D5)']))
    if rules.path not in PATHS:
        out.append(_w("W0237", f"path={rules.path!r} is not an option", "path",
                      ['`path="tradingview"` (the default) or `"worst"` (design 0037, §3.4)']))
    start = -math.inf
    if rules.start is not None:
        start = _start_us(rules.start)
        if start is None:
            out.append(_w("W0237", f"start={rules.start!r} is not a timestamp", "start", []))
            start = -math.inf
    flat_kind, flat_value = 0.0, 0.0
    sample = _sample_sessions(table)
    if rules.flat_by is not None:
        f, hint = rules.flat_by, []
        if isinstance(f, before_close):
            try:
                flat_kind, flat_value = 2.0, float(durations.parse(f.duration))
            except durations.DurationError as e:  # reported below
                flat_kind, hint = -1.0, [f"before_close's duration: {e.hint}"]
        elif isinstance(f, str):
            v = _tod_us(f)
            flat_kind, flat_value = (1.0, v) if v is not None else (-1.0, 0.0)
        else:
            flat_kind = -1.0
        if flat_kind < 0.0:
            out.append(_w("W0237", f"flat_by={f!r} is not a time", "flat_by",
                          hint +
                          ['`flat_by="15:10"` (in the calendar\'s zone) or `flat_by=before_close("50min")` '
                           "(design 0037, D6)"]))
            flat_kind = 0.0
        elif flat_kind == 1.0 and not _inside_some_session(table, sample, flat_value):
            out.append(_w("W0237", f"flat_by={f!r} is outside every session of the calendar", "flat_by",
                          ["the flat-by time must fall inside the trading sessions, in the calendar's own zone "
                           f"({cal.tz})"]))
        if flat_kind != 0.0 and sample:
            shortest = min(e - s for s, e in sample)
            if bar_us > shortest:
                out.append(_w("W0239", f"bar={bar!r} is longer than the calendar's shortest session", "bar",
                              ["the flat-by rule flattens at the close of the last bar that ends by the flat-by "
                               "time, which needs bars shorter than a session (design 0037, D6)"]))
    if out:
        return None, out
    params = (start, float(table.id), flat_kind, flat_value, daily, basis, dfails, dd, trail, lock,
              PATHS[rules.path], target, float(min_days), share, trades, contracts,
              float(rules.on_pass == "continue"), bar_us)
    return params, []


def _inside_some_session(table, sample, tod_us) -> bool:
    """Whether the local time of day ``tod_us`` (in the calendar's zone) falls inside one of the ``sample``
    sessions."""
    from .calendars import next_local_time, zone
    z = zone(table.calendar.tz)
    return any(next_local_time(s, tod_us, z) < e for s, e in sample)


# --- the report (D9) ------------------------------------------------------------------------
class EvaluationReport:
    """``res.evaluation``: the verdict, one row per day, and the bars it came from (design 0037, D9).

    ``verdict`` is ``"passed"``, ``"failed"``, ``"open"`` (the data ended first) or ``"not started"``; ``day``,
    ``date``, ``rule`` and ``bar`` say when and why (None while open). ``days`` is a DataFrame with one row per
    trading day of the evaluation: its trading date, the balance at the start and end (equity, open trades
    included), the day's P&L, the lowest equity marked on its bars, the entries filled, the daily floor and the
    drawdown threshold at its end, the state at its end, and the flags: entries refused, entries cut, flat-by
    flattens, ambiguous bars and bars where the bar's path missed a rule the other order reaches (W0961).

    A day whose last bar is missing (or a session that ends inside a bar) is closed when the next bar arrives, on the
    equity it ended with (design 0037, §3.2). An evaluation that passes then passed on the day that closed: ``day``,
    ``date``, ``equity`` and ``days`` say so, and ``bar`` is the day's last bar with prices. The columns of
    ``res.bars`` and a live ``step.evaluation`` show it on the bar that closed the day, which already belongs to the
    next one. In a live warmup that continues another (``seed``: the state it started from), ``bar`` is None when the
    day's last bar came before it.

    ``strategy`` is private."""

    def __init__(self, bars, strategy, rules_params, seed=None):
        self._bars = bars
        self.strategy = strategy
        p = dict(zip(engine_py.ACCOUNT_PARAMS, rules_params))
        self._p = p
        from .calendars import get_table
        self._table = get_table(int(p["table"]))
        b = {k: bars[k].to_numpy(dtype=float) for k in engine_py.ACCOUNT_OUTPUT_NAMES}
        b["equity"] = bars["equity"].to_numpy(dtype=float)
        b["entry_price"] = bars["entry_price"].to_numpy(dtype=float)
        b["exit_reason"] = bars["exit_reason"].to_numpy(dtype=float)
        b["exit2_reason"] = bars["exit2_reason"].to_numpy(dtype=float)
        self._b = b
        self.verdict, self.day, self.date, self.rule, self.bar = "not started", None, None, None, None
        self.equity = self.threshold = None
        self._late = None  # a pass on a day that a later day's first bar closed: (its last bar, None before the bars)
        state = b["eval_state"]
        if not len(state) or not (state > 0).any():
            return
        self.verdict = "open"
        ev = b["eval_event"]
        fails = p["daily_fails"] == 1.0
        decisive = (ev == EV_DRAWDOWN) | (ev == EV_PASS) | ((ev == EV_DAILY) & fails)
        hit = np.flatnonzero(decisive)
        late = (self._passed_late(bars, None if seed is None else seed.account(), int(hit[0]))
                if len(hit) and ev[hit[0]] == EV_PASS else None)
        if late is not None:
            last, self.day, t_last, cash = late
            self._late = (last,)
            self.verdict, self.rule, self.equity = "passed", self._rule_name(EV_PASS), cash
            self.date = self._date_at(t_last)
            self.bar = None if last is None else bars.index[last]
        elif len(hit):
            i = int(hit[0])
            self.verdict = "passed" if ev[i] == EV_PASS else "failed"
            self.day = int(b["eval_day"][i])
            self.date = self._trading_date(i)
            self.rule = self._rule_name(ev[i])
            self.bar = bars.index[i]
            self._i = i
            if ev[i] == EV_PASS:
                self.equity, self.threshold = float(bars["cash"].iat[i]), None
            else:
                self.equity = float(b["eval_low"][i])
                self.threshold = float(b["dd_threshold" if ev[i] == EV_DRAWDOWN else "daily_floor"][i])

    def _passed_late(self, bars, begun, i):
        """Whether the pass on bar ``i`` is of the day before its own, whose last bar is missing and which ``i`` closed:
        ``(that day's last bar with prices, the day, its time in µs, its closing balance)``, else None. A day closed by
        its own last bar passes there, so it is the pass's day exactly when the conditions already held at the last bar
        before ``i`` (``Broker._close_day``). ``begun``: the broker a warmup started from, whose last bar stands for
        the one before the bars."""
        p, b = self._p, self._b
        day, equity, cash = b["eval_day"], b["equity"], bars["cash"].to_numpy(dtype=float)
        stepped = np.flatnonzero(~np.isnan(equity[:i]))
        last = int(stepped[-1]) if len(stepped) else None
        started = begun is not None and begun._started()
        if last is None:
            if not started or day[i] == begun.ev_day:
                return None
            ended, held = begun.ev_day, begun.qty
        else:
            ended, held = day[last], float(bars["position"].iat[last])
            if ended == 0.0 or day[i] == ended:
                return None
        if held != 0.0:
            return None
        # what the broker carries from day to day: the starting balance, the days traded and the best closed day
        if started:
            start, traded, best, opened = begun.a_S, begun.tdays, begun.best_day, begun.day_start
            today, counted = begun.ev_day, begun.filled_today
        else:
            first = int(np.flatnonzero(day > 0.0)[0])
            before = np.flatnonzero(~np.isnan(equity[:first]))
            start = (float(cash[before[-1]]) if len(before) else float(self.strategy.sleeve) if begun is None
                     else begun.cash)
            traded, best, opened, today, counted = 0.0, -math.inf, start, day[first], False
        at = begun.last_eq if started else start
        # any fill makes its day a trading day, a futures roll's too
        filled = np.zeros(len(equity), dtype=bool)
        for name in ("entry_price", "exit_price", "exit2_price", "roll_old_price"):
            if name in bars:
                filled |= ~np.isnan(bars[name].to_numpy(dtype=float))
        for j in stepped[day[stepped] > 0.0].tolist():
            if day[j] != today:
                best, opened, today, counted = max(best, at - opened), at, day[j], False
            if filled[j] and not counted:
                traded, counted = traded + 1.0, True
            at = float(equity[j])
        best = max(best, at - opened)
        balance = float(cash[last]) if last is not None else begun.cash
        profit = balance - start
        if not (profit >= p["target"] and traded >= p["min_days"]):
            return None
        if not math.isnan(p["max_share"]) and not best <= p["max_share"] * profit:
            return None
        times = self._times()
        t = begun.last_t if last is None else None if times is None else times[last]
        return last, int(ended), t, balance

    def _trading_date(self, i):
        """The trading date of bar ``i``'s day (the calendar table's label), as a ``datetime.date``; None without
        the bars' times."""
        times = self._times()
        return self._date_at(None if times is None else times[i])

    def _date_at(self, t):
        import datetime as dt
        if t is None:
            return None
        cur = self._table.locate(t)
        if cur is None:
            return None
        return dt.date(1970, 1, 1) + dt.timedelta(days=int(self._table.bucket(cur)[2]))

    def _times(self):
        """The bars' times in µs (a frame with a DatetimeIndex), else None."""
        import pandas as pd
        idx = self._bars.index
        if not isinstance(idx, pd.DatetimeIndex):
            return None
        idx = idx if idx.tz is not None else idx.tz_localize("UTC")
        return idx.as_unit("us").asi8.astype(float)

    def _rule_name(self, code) -> str:
        if code == EV_PASS:
            return "profit target"
        if code == EV_DAILY:
            return "daily loss"
        trail = self._p["trail"]
        return {0.0: "maximum drawdown", 1.0: "trailing drawdown", 2.0: "intraday trailing drawdown"}[trail]

    @property
    def days(self):
        """One row per trading day of the evaluation (see the class)."""
        import pandas as pd
        b = self._b
        day = b["eval_day"]
        rows = []
        for d in np.unique(day[day > 0]):
            at = np.flatnonzero(day == d)
            stepped = at[~np.isnan(b["equity"][at])]
            i0, i1 = int(at[0]), int(stepped[-1]) if len(stepped) else int(at[-1])
            end = float(b["equity"][i1])
            lows = b["eval_low"][at]
            rows.append({
                "day": int(d), "date": self._trading_date(i0), "start_balance": end - float(b["day_pnl"][i1]),
                "end_balance": end, "pnl": float(b["day_pnl"][i1]),
                "low": float(np.nanmin(lows)) if (~np.isnan(lows)).any() else math.nan,
                "trades": int(np.sum(~np.isnan(b["entry_price"][at]))), "daily_floor": float(b["daily_floor"][i1]),
                "dd_threshold": float(b["dd_threshold"][i1]),
                "state": engine_py.ACCOUNT_STATES[float(b["eval_state"][i1])],
                "refused": int(np.sum(b["rule_refused"][at] != 0)), "cut": int(np.sum(b["rule_cut"][at] != 0)),
                "flat_time": int(np.sum((b["exit_reason"][at] == FLAT_TIME)
                                        | (b["exit2_reason"][at] == FLAT_TIME))),
                "ambiguous": int(np.sum(b["rule_ambiguous"][at] != 0)),
                "missed": int(np.sum(b["rule_ambiguous"][at] == 2)),
            })
        if self._late is not None and self._late[0] is not None and self._p["on_pass"] == 0.0:
            for row in rows:
                if row["day"] == self.day:
                    row["state"] = engine_py.ACCOUNT_STATES[engine_py.S_PASSED]
        cols = ["day", "date", "start_balance", "end_balance", "pnl", "low", "trades", "daily_floor", "dd_threshold",
                "state", "refused", "cut", "flat_time", "ambiguous", "missed"]
        return pd.DataFrame(rows, columns=cols).set_index("day")

    def __str__(self) -> str:
        if self.verdict == "not started":
            return "not started: the data ended before the evaluation's start"
        if self.verdict == "open":
            last = int(np.max(self._b["eval_day"]))
            return f"open after day {last}: no rule decided the evaluation before the data ended"
        when = f"day {self.day} ({self.date}, {self.rule})"
        if self.verdict == "passed":
            return f"passed on {when}: balance {self.equity:,.2f} at the day's close"
        return (f"failed on {when}: equity {self.equity:,.2f} reached the threshold {self.threshold:,.2f} on the "
                f"{self.bar} bar")

    def __repr__(self) -> str:
        return f"<EvaluationReport {self}>"


# --- runtime warnings (§4), once per backtest -------------------------------------------------
def _first(index, hits):
    """The first hit's label in the bars' index, or its row number for a default (range) index."""
    import pandas as pd
    i = int(hits[0])
    return i if isinstance(index, pd.RangeIndex) else index[i]


def warn(res, stacklevel=4) -> None:
    """W0958-W0963 for one backtest ``res`` of a strategy with account rules, each with the count and the first
    bar."""
    import warnings

    from .diagnostics import WeirWarning
    bars, report = res.bars, res.evaluation
    name, index = res.strategy.name, bars.index

    def say(code, text):
        warnings.warn(f"{code}: `{name}` {text}", WeirWarning, stacklevel=stacklevel + 1)

    if report.verdict == "failed":
        say("W0958", f"failed its evaluation: {report} (design 0037, D5)")
    for code, col, one, many, why in (
            ("W0959", "rule_refused", "entry", "entries", "refused by the account rules (paused by the daily loss "
                                                          "limit, in the flat-by window, or past max_trades_per_day; "
                                                          "design 0037, D6)"),
            ("W0960", "rule_cut", "entry", "entries", "cut to max_contracts (design 0037, D6)"),
            ("W0962", "flat_gap", "position", "positions", "flattened at the open by the flat-by rule because the "
                                                           "data had no bar ending at the flat-by time before it "
                                                           "(design 0037, D6)")):
        hits = np.flatnonzero(bars[col].to_numpy(dtype=float) != 0.0)
        if len(hits):
            n = len(hits)
            say(code, f"had {n} bar(s) with {one if n == 1 else many} {why}; the first at {_first(index, hits)}")
    amb = bars["rule_ambiguous"].to_numpy(dtype=float)
    hits = np.flatnonzero(amb != 0.0)
    if len(hits):
        missed = int(np.sum(amb == 2.0))
        say("W0961", f"had {len(hits)} bar(s) where the other order of the high and low would change whether an "
                     f"account rule is reached (the first at {_first(index, hits)}); on {missed} of them the bar's "
                     "path missed a breach the other order reaches, where a firm may say \"failed\": "
                     "`path=\"worst\"` takes the order that reaches a rule (design 0037, §3.4)")
    if report.verdict == "open":
        say("W0963", f"ended its data with the evaluation open: {report} (design 0037, D10)")
