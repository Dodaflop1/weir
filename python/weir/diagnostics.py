"""Compiler diagnostics: rustc-style error messages that point at your source.

Every error has a stable code (``W0101`` ...), a one-line message, the exact
span of Python source that caused it (underlined with carets), a short label,
and ``help`` lines that say how to fix it.  Run ``weir.explain_error("W0101")``
for the long-form explanation of any code.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import inspect
import linecache
import os
import sys
from dataclasses import dataclass, field

_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


@dataclass
class Loc:
    filename: str
    lineno: int
    end_lineno: int | None = None
    col: int | None = None
    end_col: int | None = None


@dataclass
class Diagnostic:
    code: str
    message: str
    loc: Loc | None
    label: str = ""
    help: list[str] = field(default_factory=list)


class WeirError(Exception):
    """Raised when a signal fails to compile. ``str(err)`` is the rendered report."""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        super().__init__(render_all(diagnostics))

    @property
    def codes(self) -> list[str]:
        return [d.code for d in self.diagnostics]


def caller_loc(skip: tuple = ()) -> Loc | None:
    """Source location of the innermost frame outside the weir package, and outside the files whose names start with
    one of ``skip``.

    On Python 3.11+ this includes the column span of the exact expression
    being evaluated (``close + vol``, ``lag(close, -1)``), so errors can
    underline it precisely.
    """
    f = sys._getframe(1)
    while f is not None and (os.path.abspath(f.f_code.co_filename).startswith(_PKG_DIR)
                             or (skip and f.f_code.co_filename.startswith(skip))):
        f = f.f_back
    if f is None:
        return None
    pos = None
    try:
        pos = inspect.getframeinfo(f, context=0).positions  # type: ignore[attr-defined]
    except Exception:
        pass
    if pos is not None and pos.lineno is not None:
        return Loc(f.f_code.co_filename, pos.lineno, pos.end_lineno, pos.col_offset, pos.end_col_offset)
    return Loc(f.f_code.co_filename, f.f_lineno)


def _display_path(filename: str) -> str:
    try:
        rel = os.path.relpath(filename)
        return rel if not rel.startswith("..") else filename
    except ValueError:  # different drive on Windows
        return filename


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("WEIR_COLOR") or os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


def render(d: Diagnostic, color: bool | None = None) -> str:
    color = _use_color() if color is None else color
    red, blue, bold, cyan, reset = ("\x1b[31m", "\x1b[34m", "\x1b[1m", "\x1b[36m", "\x1b[0m") if color else ("",) * 5

    out = [f"{bold}{red}error[{d.code}]{reset}{bold}: {d.message}{reset}"]
    if d.loc is None:
        for h in d.help:
            out.append(f"  {blue}={reset} {bold}help{reset}: {h}")
        return "\n".join(out)

    loc = d.loc
    src = linecache.getline(loc.filename, loc.lineno).rstrip("\n")
    gutter = " " * len(str(loc.lineno))
    col_txt = f":{loc.col + 1}" if loc.col is not None else ""
    out.append(f"{gutter}{blue}-->{reset} {_display_path(loc.filename)}:{loc.lineno}{col_txt}")
    out.append(f"{gutter} {blue}|{reset}")
    if src:
        out.append(f"{blue}{loc.lineno} |{reset} {src}")
        if loc.col is not None:
            end = loc.end_col if (loc.end_lineno in (None, loc.lineno) and loc.end_col) else len(src)
            width = max(1, end - loc.col)
            carets = " " * loc.col + "^" * width
        else:
            stripped = len(src) - len(src.lstrip())
            carets = " " * stripped + "^" * max(1, len(src.strip()))
        label = f" {d.label}" if d.label else ""
        out.append(f"{gutter} {blue}|{reset} {red}{carets}{label}{reset}")
    out.append(f"{gutter} {blue}|{reset}")
    for i, h in enumerate(d.help):
        prefix = f"{gutter} {blue}={reset} {bold}help{reset}: " if i == 0 else f"{gutter}         "
        out.append(prefix + h)
    return "\n".join(out)


def render_all(diags: list[Diagnostic], color: bool | None = None) -> str:
    body = "\n\n".join(render(d, color) for d in diags)
    n = len(diags)
    tail = f"\n\nweir: signal failed to compile ({n} error{'s' if n != 1 else ''})"
    return "\n" + body + tail


# --------------------------------------------------------------------------
# Long-form explanations, like `rustc --explain`.
# --------------------------------------------------------------------------
EXPLANATIONS = {
    "W0101": """Lookahead bias: reading a future value.

A negative lag (or `shift(-k)`, or `lead`) makes the value at time t depend on
data from time t+k. In a backtest this silently uses information you would not
have had when trading, so the strategy looks better than it is. In live trading
the value does not exist yet. Build signals from past data only; compare them to
future returns only when *evaluating* the signal, outside the signal itself.""",
    "W0102": """Lookahead bias: a statistic over the whole sample.

`x.mean()`, `x.std()`, `x.max()` etc. summarise the entire history, including
the future. Normalising by a full-sample mean is one of the most common hidden
lookahead bugs in pandas research code. Use a causal statistic instead:
`rolling_mean(x, n)` (last n ticks) or `expanding_mean(x)` (everything so far).
`x.median()`, `x.rank()` and `x.quantile(q)` have causal versions too:
`rolling_median(x, n)`, `rolling_rank(x, n)` (`pct=True` for a percentile rank)
and `rolling_quantile(x, n, q)`.""",
    "W0103": """Lookahead bias: back-filling missing data.

Back-fill copies the *next* valid value backwards in time. Use `ffill(x)`
(carry the last known value forward) or handle gaps explicitly with
`fillna(x, value)` / `where(...)`.""",
    "W0104": """Lookahead bias: a centred window.

A centred rolling window uses n/2 future ticks. Weir windows always end at the
current tick.""",
    "W0105": """Lookahead bias: reading the next row's date or time.

"The last bar of the day is the one where the next row starts a new day" is
the usual way to find a session's last bar in pandas (`date.shift(-1) !=
date`). It reads the next row, which live trading never has: when the last
bar closes you do not know yet that no bar follows today. Ask the clock
instead, which knows when the session ends:

    session_close(t, "16:00", "America/New_York", bar="1h")

is true on the first bar of each day whose end (its start plus the bar
length) reaches 16:00, so it is known when that bar opens. Its counterpart
`session_open(t, "09:30", tz)` marks the first bar at or after the open. A
day that closes early has no bar reaching 16:00, so its session close does
not fire. `session_close(t, bar="1h", calendar="XNYS")` takes each session's
close from an exchange calendar instead, half days included.""",
    "W0106": """Lookahead bias: a market-on-close exit decided from the bar's own data.

`Orders(exit_on_close=...)` fills at this bar's close, so the order has to
reach the broker before the close, when the bar's high, low and close are not
known yet. The rule may read the timestamp and calendar fields (`session_close`,
`weekday`, ...), this bar's open, and anything from earlier bars (`lag(x, 1)`).
To act on the close itself, use `exit=`, which fills at the next open.

An event input's plain values (design 0023, D9) are the events known by the
bar's end, so one may have come out after the open: `exit_on_close=eps.arrived`
is this error. Read `eps.at_open.arrived` and `eps.at_open.<field>`, the events
known when the bar opened.""",
    "W0107": """Lookahead bias along the instrument axis: survivorship.

"Keep the instruments that are still trading at the end" (or that have a
next row, or that never delist) selects the universe with knowledge of the
future. The instruments that went bust are exactly the ones such a filter
drops, so the backtest looks better than any live run could. It is the
instrument-axis twin of W0105: whether an instrument has a next row is only
known once that row arrives.

In Weir the universe is data. An instrument is in a cross-section only at the
timestamps where it has a row, so listings and delistings take care of
themselves. To narrow the universe, pass a causal condition as `among=`:

    liquid = rolling_mean(close * volume, 20) > 1e6
    cs_rank(momentum, among=liquid)""",
    "W0201": """Unit mismatch in addition, subtraction or min/max.

Only quantities with the same unit can be added. A price plus a volume has no
meaning. Multiply to combine units (price * volume = notional) or divide to make
a dimensionless ratio (close / open).""",
    "W0202": """Unit mismatch in a comparison.

Comparing a price to a volume is almost always a bug (often the wrong column).
Compare like with like, or compare dimensionless ratios.""",
    "W0203": """A function that needs a dimensionless input got a unit.

log, exp and powers with fractional exponents are only meaningful on pure
numbers. `log(close)` depends on the currency you quote in; `log(close /
lag(close, 1))` (the log return) does not.""",
    "W0204": """The step of a `scan` changes the unit of the state.

A `scan` state keeps one unit for its whole life: the step receives the
previous state and must return a value with the same unit. The state's unit
comes from `unit=` (Bool for a True/False initial value, Ratio otherwise), so a
trailing stop in price needs `scan(0.0, step, unit=Price)`.""",
    "W0205": """Invalid arithmetic on a timestamp.

A `Time` input is an instant, not a number. Only these make sense:
time - time = duration, time +/- duration = time, and comparing two times.
Adding two times, multiplying a time, or `rolling_mean(t, 5)` has no meaning.
Write durations with `seconds(30)`, `minutes(5)`, `hours(1)` or `days(1)`: a
bare `t + 300` is ambiguous (seconds? microseconds?) and is rejected.""",
    "W0206": """Invalid calendar field.

`weekday`, `hour`, `local_date` and the other calendar fields read the
timestamp input directly (`weekday(t, "America/New_York")`), not an expression
built from it, and take an IANA time zone name such as "Europe/London" or
"UTC". Fixed offsets like "+02:00" ignore daylight saving time, so they are
rejected.""",
    "W0207": """A time window without a timestamp.

`rolling_mean(x, "5min")`, the other rolling functions with a duration, and
`ema(x, halflife="30s")` measure elapsed time, so they need the signal's
timestamps. Declare an input annotated `Time` (a DataFrame's DatetimeIndex
fills it): the window reads it. If the signal has several `Time` inputs, say
which one with `t=`: `rolling_mean(x, "5min", t=t)`. `t=` must be the input
itself, not an expression built from it, and only applies to time windows; a
window given as a whole number counts ticks and needs no timestamp.""",
    "W0208": """Incompatible fixed-point prices or an off-grid value.

Different tick sizes cannot be combined implicitly. Use `retick(x, tick)` when
the new tick divides the old one, or specify `rounding="nearest"` explicitly.
A literal used as a ticked price must be a whole number of ticks. Use a grid
multiple or convert with `as_float(x)` before operating on fractional prices.""",
    "W0209": """A `Category` used as a number.

A `Category` input holds group codes, such as a sector or a country, as
integer codes or labels. The codes are names, not quantities: adding,
averaging or lagging them has no meaning. A Category can be compared with
`==` and `!=` (with another Category or a whole-number code) and passed as
`by=` to a cross-sectional operator, e.g. `cs_demean(x, by=sector)`. If the
values really are numbers, declare the input as `Ratio`.

A column compared with a number, or returned as an output, must hold codes:
map text labels to whole numbers of your own first. Two columns compared with
each other must both hold codes, or both labels. Grouping takes any column.""",
    "W0210": """A fixed-point tick size out of range.

`Price(tick=...)` takes a tick that is a fraction p/q in lowest terms with p
and q at most 2^53 (9007199254740992): 0.01, 0.25, 5 or 1/3, say, but not
1e-30 or 10**20. Both engines then convert between prices and tick counts in
fixed-size integers, with no allocation per tick. The check applies wherever
a tick appears: input and return annotations, `retick(x, tick)` and a
`scan`'s `unit=`. For a grid outside this range, use plain `Price`.""",
    "W0211": """Mixed clocks: a stateful operator reads a higher timeframe and other clocks.

Every value has a clock (design 0018, D7): the base rows, or a timeframe such
as `day = timeframe("1D", bar="15min")`. `day.last(close)` ticks once per
completed day, and a stateful operator (`lag`, `rolling_*`, `ema`, `scan`,
`bars_since`, time windows ...) whose inputs all tick on `day` steps only when
`day` ticks: `rolling_mean(day.last(close), 20)` is a 20-day SMA.

When the inputs mix `day` with the base rows (or another timeframe), "20 of
what?" has no safe default, so it is an error. Say which clock it steps on:
`on=day` steps once per day, reading the base values at the day's closing row;
`on="bar"` steps on every base row, reading the held daily value. Also raised
for a timeframe accessor whose input is already on a higher timeframe
(`week.last(day.last(close))`: aggregate the base rows instead) or that reads a
`scan`'s state inside its step, and for an `on=` that is not a timeframe or
"bar".""",
    "W0212": """An invalid or unsupported timeframe.

`timeframe(spec, bar=..., calendar=..., tz=..., hours=...)` takes a duration
that divides a day evenly ("1min" to "12h"), "1D", "1W" or "month", and
`bar=`, the base bars' length: a bucket closes on the first row whose end
reaches the bucket's end, which needs the bar length (it can't be inferred
without reading ahead). The spec must be longer than `bar`; on "24/7" a fixed
spec must also be a whole number of bars.

The calendar is "24/7" (the default; `tz=` sets its zone, UTC by default),
"FX", an exchange code read through the optional `exchange_calendars` package
(`pip install "weir-signals[calendars]"`), or a `weir.Calendar`. `tz=` applies to
"24/7" only: other calendars carry their own zone. `hours="extended"` needs a
calendar that defines extended hours (`Calendar(..., extended=...)`).

Refused: multi-day periods ("3D"), which need an origin that pandas, exchanges
and charting tools all choose differently; "1M" (write "month"); an unknown
time zone or exchange code; a calendar whose sessions overlap.""",
    "W0213": """A developing bar (`so_far`) where a completed bar is meant.

`day.so_far.last(close)` is today's close so far, including the current row:
causal, but the bar is still open. A stateful operator on the daily clock
(`rolling_mean(x, 20, on=day)`, or one whose inputs tick on `day`) steps on the
rows where a day closes. On such a row the `so_far` value equals the completed
one, but after a gap (the day's last bar missing) it is already the next day's,
so the operator would read the wrong bar. Use the completed accessor,
`day.last(close)`.""",
    "W0214": """An adjusted quantity meets a fixed level (design 0020).

An adjusted price is not a price that traded. Weir's `adjusted(close)` is
`close / M(t)`, where `M(t)` is the product of the adjustment factors (splits,
dividends, rolls) that have taken effect by the row: causal, but its scale
depends on where the data starts, so the same rule gives different answers on
a backtest from 2015 and one from 2020. A vendor's adjusted series
(`close: AdjustedPrice`) is worse: its scale is the product of the splits
*after* each day, which is lookahead. SXTC traded between $1.87 and $9.59 on 7
October 2026; after its 1-for-100 reverse split on 26 October a vendor shows
that day as $187 to $959, so `close <= 20` on adjusted prices skips the stock
using an event 19 days later.

What an adjusted value may do: anything whose result has the same adjustment
on both sides, or none (a ratio). `adjusted(close) / lag(adjusted(close), 20)`,
`adjusted(close) > ema(adjusted(close), 50)`, `ta.atr(...) / adjusted(close)`
and `ta.macd(adjusted(close), 12, 26, 9).hist > 0` all compile: 0, NaN and
±inf are scale-free.

This error is when it meets something with another scale:

- a number other than 0, NaN or ±inf (`adjusted(close) > 5`);
- a raw price or volume (`adjusted(close) - close`), or a division that leaves
  only the adjustment (`adjusted(close) / close` is `1 / M`, not a price ratio);
- a different adjustment (`adjusted(close, dividends=True) / adjusted(close)`
  is the cumulative dividend factor since the data started);
- a `cs_*` operator across instruments: each instrument has its own `M`.

Fix: compare the price that traded (`close > 5`), turn the adjusted value
into the shares trading on that row first
(`as_traded(ema(adjusted(close), 20)) > 5`), or use a ratio
(`cs_rank(adjusted(close) / lag(adjusted(close), 252))`). For a vendor's
series, load raw prices and an actions table (`weir.actions.unadjust`).

A back-adjusted futures price (`adjusted(close, method="difference")`, or a
vendor's `close: BackAdjustedPrice`) is a price moved by the sum of the rolls'
gaps, an offset that depends on where the data starts (a vendor's: on later
rolls). Two of them subtract to a price and compare, a price shifts one, and
an average (`ema`, `rolling_mean`, `vwap`) is one again. This error is
anything whose answer changes with the offset: a ratio or return, `log`, a
multiple, a sum, and every fixed level, 0 included. Use a difference
(`p - lag(p, 1)`), divide it by a price that traded
(`(p - lag(p, 20)) / close`), or adjust by ratio (`adjusted(close)`).""",
    "W0215": """An adjusted quantity where a price that traded is needed (design 0020).

The broker trades real prices and real share counts. An adjusted level is in
no traded shares: `notional(10_000)` at an adjusted $600 buys 16 shares where
the stock really traded at $6 and the order would have bought 1,666, and a stop
at an adjusted level fills at a price that never traded. Refused:

- a strategy's `open`, `high`, `low` and `close` inputs (and `volume` with
  `capacity=`) annotated `AdjustedPrice` / `AdjustedVolume`;
- `stop=`, `target=`, `breakeven=` and `Breakeven(offset=)` as a price, a
  `trail()` distance or `activate=` level in price, the levels of `limit()`,
  `stop()` and `stop_limit()`, `open_volume=` and `Orders(funding=)` (an
  amount per unit), and any other order field whose unit is a price or a
  volume;
- `retick` and a ticked annotation (`AdjustedPrice(tick=0.01)`): an adjusted
  price is on no grid;
- a signal's output (each output of a signal with several): its level depends
  on where the data starts;
- `as_traded(x)` of a vendor's series (`AdjustedPrice` as supplied): Weir
  doesn't know its factors; give raw prices and `actions=` instead.

A back-adjusted futures price (`adjusted(close, method="difference")`, or a
vendor's `BackAdjustedPrice`) is refused in the same places.

Allowed: ratios built from adjusted values, which have no scale, anywhere a
ratio is taken: `from_entry(r)`, `trail(from_entry(r))`, `entry=`.

Fix: `as_traded(x)` is the level in the shares trading on that row (a 20-day EMA
across a split, as a chart drawn that day shows it), causal because the factor
is known at the row; or set the level relative to the fill, `from_entry(-0.02)`.""",
    "W0216": """`adjusted()`, `as_traded()` or the `actions` input used in a way design 0020 doesn't define.

- `adjusted(x)` takes a raw `Price` (ticked or not) or a `Volume`: not a
  ratio, a value already adjusted, or a vendor's `AdjustedPrice`.
- `dividends=` is `True` or `False`, and only for prices (a dividend doesn't
  change the share count). `adjusted(x, dividends=True)` needs the signal's
  raw `close: Price` input: a dividend's factor is `1 - D / previous close`.
- `method=` is `"ratio"` (the default) or `"difference"`, which moves futures
  prices by their rolls' gaps: not for a volume, with `dividends=True` or in a
  program that trades a futures chain. One program uses one method: its
  actions table holds one kind of roll.
- `as_traded(x)` needs a value derived with `adjusted()`.
- A signal that adjusts needs exactly one `Time` input (an action is applied on
  the first row at or after its effective time), and none of its inputs may be
  named `actions`: Weir adds the `actions` event input itself, fed by
  `backtest(..., actions=table)` and `live.event("actions", ...)`.""",
    "W0220": """Lookahead along the revision axis: a `Restated` value in an output or `Orders`.

An event table declared `vintage="restated"` (design 0023, D6) holds a
vendor's final figures stamped with the time of the first print: numbers that
didn't exist yet when the backtest trades on them. Every value computed from
its fields is `Restated`, through every operator. Such a value may be computed
with and inspected, but reaching a signal's output or a strategy's orders is
this error.

Use a point-in-time table (`vintage="pit"`: every row was known at its
`known_at`, a revision is a later row for the same period). For research on
restated data only, opt in with `Signal(fn, restated="allow")`,
`@strategy(..., restated="allow")` or `@portfolio(..., restated="allow")`:
results are marked (`attrs["restated"]`, `Result.restated`, a note in
`stats()`, a line in `explain()`), and `save()` refuses the program (W0221).
An event's timing (`age`, `count`, `arrived`, `known_at`) is not restated.""",
    "W0221": """A signal built on a restated event table can't be saved.

`restated="allow"` (on `Signal(...)`, `@strategy` or `@portfolio`) lets a
backtest read a `vintage="restated"` table (design 0023, D6). Live never sees
restated values (they are published later, stamped with an earlier time), so a
saved program would trade on numbers that don't exist yet. Save the version built on a point-in-time table.""",
    "W0222": """An invalid event input declaration.

An event input (design 0023, §3.1) is declared in the signature,
`eps: Events(actual=Price, bar="1D")`. It needs:

- `bar=`, the length of the signal's rows (`"1h"`, `"1D"`), or
  `bar="session", calendar="XNYS"`: an event is visible on the first row whose
  end reaches its time, which needs the row's end. Every event input and
  every timeframe of a signal must give the same `bar`.
- a `Time` input in the signal (`t: Time`, which a DataFrame's
  DatetimeIndex fills), named with `t="..."` when there are several (W0207).
- at least one field with a unit, none named like a column or an accessor
  (`known_at`, `period`, `count`, `age`, ...).
- `scope="instrument"` or `"global"`; `dates="end"` with `tz=`;
  `revision=True` only with `period=True`.""",
    "W0223": """An event table with periods but no vintage.

With `period=True` (each event describes a period, such as a quarter), the
table must say what it holds (design 0023, D6): `vintage="pit"` (point in time:
every row was known at its `known_at`; a revision is a later row for the same
period) or `vintage="restated"` (a vendor's "latest" table: final values
stamped with the first print's time). The two look the same in the data, so
there is no default.""",
    "W0224": """An event-clock operator reading a value from another clock.

A stateful operator on an event input's clock (design 0023, D4) steps once
per event: `lag(eps.actual, 4)` is four reports ago. It may read only that
input's fields: `rolling_mean(eps.actual / close, 4, on=eps)` asks for "the
price when?", which the engine can't replay. Compute it from the event's
fields, or step on the bars with `on="bar"`, reading the value after the last
visible event. `new_sum(x)`, `first(x)`, `latest(x)` and `period_ago(x, n)`
take a value on the input's own clock (`eps.at_open`'s for `eps.at_open.*`).""",
    "W0225": """A per-period accessor on a table without periods.

`eps.first(x)`, `eps.latest(x)`, `eps.period_ago(x, n)` and `eps.period`
(design 0023, §3.5) need a point-in-time table with a `period` column:
`Events(..., period=True, vintage="pit")`. A `vintage="restated"` table has
no first print to recover.""",
    "W0230": """An order that fills with the bar, decided from the trade.

A strategy's rules can read their own trade (`trade: Trade`, design 0036,
phase 4): its fields are as of the bar's close, after every fill of that bar.
`exit_on_close=`, `open_volume=`, `funding=` and `borrow=` are used while the
bar's orders fill, so they can't depend on what the trade looks like
afterwards. A `lag` doesn't change that: it still reads the trade. Use
`exit=` with the same condition. It is decided at the close and fills at the
next open. Everything else in `Orders` may read the trade.""",
    "W0231": """A `Trade` where there is none, or read in a way that can't run.

Only a `@strategy`'s rules have a trade of their own, and one is enough: a
second `Trade` parameter, or one in a `@signal` or a `@portfolio`, is
refused. `trade.open_r` needs a stop, since R is the distance from the entry
to the stop the trade started with. And a `cs_*` function (`cs_rank`, ...)
can't sit between the trade and the orders: each instrument's trade is
followed on its own, bar by bar, so its orders can't wait for every other
instrument's trade. Rank the prices or signals instead, and read the trade
outside the ranking.""",
    "W0232": """An order option out of range.

Design 0036's order options are checked when the strategy compiles:
`Orders(expire=n)` is a whole number of bars from 1 to 2^16 (65536), a
constant (`expire=1`: good for the next bar only); `expire=` and `cancel=`
need a resting entry (`limit(price)`, `stop(price)` or `stop_limit(stop,
limit)`), since a market entry fills at the next open and never rests; and a
`stop_limit(stop, limit)` whose levels and entry side are constants must have
its limit on the right side of its stop (at or above it for a buy, at or
below it for a sell). With series, a stop-limit on the wrong side is caught
bar by bar instead (W0955).

Phase 2's options are checked the same way: `exits_on_fill_bar=` is `True`
or `False`; a `trail(distance)` given as a constant (or `from_entry(r)` with
a constant `r`) has a distance of at least 0; `Breakeven(moves=)` is
`"stop"` or `"target"`, and `moves="target"` (today's `breakeven=level`,
which pins the target) takes no offset.

So are phase 5's: `pyramiding=` is a whole number from 1 (no adds) to 16; a
list of targets has 1 to 3 legs; a fraction given as a constant, in
`part(x)` or `leg(level, x)`, is above 0 and at most 1. A series of fractions
is read bar by bar instead: `part(x)` closes nothing where `x` is NaN or not
above 0, and everything where it is 1 or more. The last target closes whatever
is left, so it takes no fraction (or `1.0`): `target=[leg(a, 0.5), leg(b)]`. A condition
isn't a fraction: `part(where(cond, 0.5, 0.0))`.""",
    "W0233": """A `lot=` that isn't a lot.

`@strategy(lot=...)` (design 0036, D5) is the smallest quantity the venue
trades: `lot=1` for whole shares, `lot=0.001` for a coin. Every entry's size
is rounded toward zero to whole lots. It is a positive decimal with at most
15 places, or the name of a `Volume` input that holds each instrument's lot.
0, a negative number, NaN and 1/3 aren't lots; leave `lot=` out to trade
fractions. A strategy on a futures chain trades whole contracts already, so
its lot is a whole number.""",
    "W0226": """Regression exposures that are collinear whatever the data.

`cs_regression(y, x)` and `cs_residual(y, x)` fit a slope for each exposure and
an intercept. That has no single answer when an exposure is a constant (the
intercept already takes it up), or the same series given twice, and regressing
`y` on itself always leaves 0. Leave the exposure out. Exposures that turn out
collinear only on some data are W0922, a warning at run time.""",
    "W0227": """A cross-sectional regression on more than 16 exposures.

`cs_regression` and `cs_residual` take at most 16 exposures, so that a live
update never allocates memory. Many exposures are often one 0/1 column per
sector or country: `absorb=sector` gives each group its own intercept instead,
for any number of groups.""",
    "W0228": """A bucket used as a number, or compared with a label it never has.

`cs_bucket(x, k)` numbers the instruments' quantile buckets from 1 (the lowest
values) to k (the highest). A bucket is a label, a `Category` whose labels are
ordered: compare it with a whole number from 1 to k (`== 5`, `>= 4`), or pass it
as `by=`. `== 0` never holds, because Weir counts from 1 where pandas'
`qcut(labels=False)` counts from 0. Arithmetic on a label has no meaning
(`bucket * 0.2`): use `cs_rank(x, pct=True)` for a number, or
`where(bucket == 5, 1.0, 0.0)` to turn a bucket into weights.""",
    "W0229": """The same groups given as both `by=` and `absorb=`.

`by=sector` fits a separate regression in each sector, with its own intercept
and slopes. `absorb=sector` gives each sector its own intercept and shares the
slopes. Within one sector there is only one group to absorb, so both together
are `by=` alone: keep the one you mean.""",
    "W0301": """Invalid window or lag, or a function that takes no series.

Windows and lags must be constants known at compile time: a whole number of
ticks, or for a time window a duration such as "5min", "30s", "250ms" or
`minutes(5)` (at least one microsecond). A count window's live state then has a
fixed size; a time window's holds the ticks inside it. `rolling_count`,
`rolling_meandev`, `rolling_weighted`, `rolling_skew`, `rolling_kurt`,
`bars_since_highest` and `bars_since_lowest` take a whole number of ticks
only.

Also raised for the other constant arguments of the rolling operators (design
0019): a `q` of `rolling_quantile` outside 0 to 1 or given as a series, an
unknown `interpolation=` or rank `method=` (`"first"` and `"dense"` aren't
supported), an `ascending=` or `pct=` that isn't True or False, a covariance,
correlation or regression window of fewer than 2 ticks, and weights of
`rolling_weighted` that aren't a non-empty list of finite numbers.

And for a NumPy function that doesn't work on a series, such as
`np.where(close > open, close, open)`, `np.round(close)` or `np.cumsum(close)`.
A series has no data when the program is compiled, so NumPy can't compute with
it. Use the function the error names: `where(cond, a, b)`,
`round(x, decimals)`, `cumsum(x)`. A NumPy function that reads the whole
history, such as `np.median(close)`, is W0102.""",
    "W0302": """Boolean used as a number, or number used as a condition.

Comparisons produce boolean series. Use `where(cond, a, b)` to choose between
values, or `where(cond, 1.0, 0.0)` to turn a condition into a 0/1 series.
`where`, `bars_since` and `rolling_count` take a condition, not a number:
write `rolling_count(close > open, 20)`, not `rolling_count(close, 20)`.""",
    "W0303": """Unsupported value inside a signal.

Signals are compiled before they see any data, so they can only combine their
inputs, other expressions, and plain numbers. Pass data when you call
`.backtest()` or `.live().update()`.""",
    "W0304": """Python control flow on a series.

`if`, `and`, `or`, `not` and `while` would need the value of a series at
compile time. Use `where(cond, a, b)` and the operators `&`, `|`, `~` instead.""",
    "W0305": """Invalid use of `scan`.

`scan(init, step)` needs a constant initial value (a number or bool, or a tuple
of them for several state variables) and a step function that takes the
previous state and returns the new one, with one value per state variable. The
state placeholder the step receives only exists inside the step: use the value
that `scan` returns everywhere else.""",
    "W0306": """A cross-sectional operator inside a `scan` step.

A `scan` keeps its state per instrument, and each instrument steps on its own
rows. A `cs_*` operator on the state would need every instrument to step
together, which is not supported yet. Apply the `cs_*` operator to the value
`scan` returns, outside the step; a `cs_*` value computed outside the step can
be read inside it.""",
    "W0401": """A signal must return a series expression, or a dict of them for several outputs.""",
    "W0402": """Every signal input needs a unit annotation (Price, Volume, Notional,
Ratio, Bool, Time for timestamps, or Category for group labels), so the
compiler can check how the inputs are combined.""",
    "W0403": """The returned series does not have the declared unit.""",
    "W0404": """A signal called inside another signal with the wrong arguments.

The arguments must match the called signal's inputs in number and unit. A
signal with an event input (design 0023) can't be called inside another
signal yet: phase 1 runs event inputs only in a signal's own signature, so
copy its body into the calling signal and declare the event input there.""",
    "W0405": """Invalid strategy or orders.

A `@strategy` takes `open`, `high`, `low` and `close` inputs (all `Price`) and
returns `Orders(...)`. `entry` is a ratio (+1 long, -1 short, 0 nothing), `exit`
is a condition, and `stop` / `target` / `breakeven` are prices or
`from_entry(r)` with a ratio `r`. `risk()` sizing needs a stop. `entry_type` is
"market", `limit(price)`, `stop(price)` or `stop_limit(stop, limit)` (design
0036); resting entries need `when_in_position="ignore"`: a reversing limit
would close the position and open the other side intrabar, which needs a fill
rule for the bracket and the limit in one bar (design 0016, §3.4), and a
reversing stop would put the old position's bracket and the new entry on one
intrabar path (design 0036, D1). Use a market entry to reverse.
`stop=trail(distance)` is a trailing stop (design 0036, D7); `trail()` is
never a target, and `risk()` sizing can't use a trail with `activate=`,
which has no stop until it activates. `exits_on_fill_bar=True` with
`"reverse"` is refused with `capacity=` (a reversal, a capped stop of the new
position and a market-on-close for its rest would be three exits in a bar).

`when_in_position="reverse"` works with `exit_on_close=` and with sleeves (a
delisting is a market-on-close exit): a bar can then reverse at the open and
close the new position at the close, and the second exit is reported in
`exit2_price`, `exit2_reason` and `exit2_pnl` (design 0016).

`capacity=Capacity(...)` (design 0021) caps each bar's fills by its traded
volume, so the strategy needs an input named `volume` of type `Volume`, in the
instrument's units (shares, coins or contracts); convert a notional (quote)
volume in the data first (`quote_volume / close`). `Orders(open_volume=...)`,
the volume that caps fills at the next open, is a `Volume` series and needs
`capacity=`.

Design 0022's `Orders` fields need their settings on the strategy:
`initial_margin=` and `maintenance_margin=` (`Ratio` series) need
`margin=Margin(...)`; `borrow=` (percent a year, NaN = not borrowable) needs
`borrow_pct=`, the rate a short already open accrues at where the series is
NaN; `funding=` (a `Price`: the funding per unit held on the bar) needs
`bar=`, the bar length that assigns settlements to bars.

Adding to a position and closing it in parts (`pyramiding=`, `part()`, a
`target=` of several `leg()`s; design 0036, D13 to D16) are refused with
`capacity=`, where volume could fill only part of a leg, and with `margin=`,
whose initial margin is checked on an account without a position. Several
targets are refused with `breakeven=level`, which moves the one target to the
entry price: `Breakeven(trigger, moves="stop")` moves the stop instead. In a
list, each target is a `leg(level, fraction)`, and the last a `leg(level)`.""",
}


EXPLANATIONS["W0501"] = """A program that can't be saved for the Rust engine, or that a sweep can't take.

`signal.save(path)` writes a file that Rust's `weir_signals::Program::load`
runs with no Python in the process. A strategy with
`Capacity(open_from="fill_bar")` (design 0021, D1) can't be saved: it caps
fills at the open by the fill bar's own volume, which trades after the open.
That lookahead is for backtests that measure it; `live()` refuses it, and a
saved file would run live from Rust or C, where nothing could. Save the
strategy with the default `open_from="decision"`.

Until IR 24 this code also refused calendar fields (`hour(t, tz)`,
`weekday`, `local_date`, `session_open`, `session_close`, ...). Since LUC-119
(design 0003, §8) they save: Python still resolves time zones, and the file
carries each zone's UTC offsets over 1970 to 2099 and each
`session_close(..., calendar=)` calendar's sessions, from which the Rust
engine computes the fields bit for bit as Python does. A row outside that
range is refused in Rust (`TickError::CalendarRange`); the Python engine has
no such limit.

A program with an event input (design 0023, `Events(...)` in its signature)
couldn't be saved in phases 1 and 2, when event inputs ran on the Python
engine only; since phase 3 it saves as IR 17 and runs on both engines.
`weir.sweep` doesn't take event inputs yet, and refuses them with this code.

A program with adjusted prices (`adjusted()`, `as_traded()`, design 0020)
couldn't be saved in that design's phase 1, when they ran on the Python
engine only; since phase 2 it saves as IR 18 or later and runs on both engines.
`weir.sweep` refuses it, as it refuses every program with an event input."""

EXPLANATIONS["W0503"] = """No longer raised: signals with a timeframe save like any other.

In phases 1 and 2 of design 0018, higher timeframes ran on the Python engine
only, and `save()` refused them. Since phase 3 the `tf` operator, its gates
(`on <node>`) and the calendar tables are part of the IR (IR 12): `save()`
writes the calendar over its whole stated range, compressed into runs of
evenly spaced buckets, the Rust engine runs the program, and `engine="auto"`
picks Rust for it. A row outside the calendar's range is an error in both
engines (a `ValueError` in a backtest, a rejected update live)."""

EXPLANATIONS["W0504"] = """No longer raised: signals with an operator of design 0019 save like any other.

`rolling_median`, `rolling_quantile`, `rolling_rank`, `rolling_cov`,
`rolling_corr`, `rolling_regression`, `rolling_meandev` and `rolling_weighted`
came first to the Python engine only (phase 1 of design 0019), and `save()`
refused a signal that used them. Phase 2 added their Rust kernels and their IR
(IR 14): such a signal now saves as IR 14, `Program::load` runs it in Rust,
`engine="auto"` picks Rust for it, and live snapshots taken in phase 1 restore
in both engines."""

EXPLANATIONS["W0502"] = """No longer raised: cross-sectional (panel) signals save like any other.

Before phase 3 of design 0004, `save()` refused signals that compare
instruments (`cs_rank`, `cs_demean`, ... and `Category` inputs for `by=`),
because only the Python engine ran them. The Rust engine runs them now
(`Program::backtest_panel` and `PanelStream` in `weir-signals`), so they save
as IR 7 with IR 6's `lanes 1` line."""

EXPLANATIONS["W0901"] = """Runtime warning: probably survivor-only data.

A panel backtest checks, cheaply, whether any instrument delists. With at least
50 instruments over at least 3 years and none whose last row comes before the
final 1% of the timestamps, the data was most likely filtered to today's
survivors (today's index members, or instruments with a complete history).
That is lookahead along the instrument axis and cannot be caught at compile
time. Include the delisted instruments; an instrument then simply leaves the
cross-section when its rows end."""
EXPLANATIONS["W0902"] = """Runtime warning: cross-sections with fewer than 2 instruments.

`cs_*` operators compare the instruments present at exactly the same
timestamp (same microsecond). If the instruments are on different clocks
(ticks, or bars stamped at different times), most cross-sections hold a single
instrument: ranks are all 1 and z-scores NaN. Put the data on a common clock
first (resampling is a data step outside the signal)."""


EXPLANATIONS["W0903"] = """Runtime warning: a late tick was dropped.

A live panel's Assembler (design 0004, D6) closes a timestamp when every
expected instrument has reported it, when any instrument reports a later
timestamp, or when its deadline passes. A tick that arrives after its
timestamp closed is late: it is dropped, so its instrument is absent at that
timestamp, for its own state (`lag`, windows, its broker) too, exactly as the
log records it. `backtest(live.log)` therefore still equals live.

A tick is also late when the live panel already had its timestamp, from a
`warmup` or a restore (`load_state` with `t=`): the feed repeated a bar, and
the row isn't used again.

Each late tick is in `Assembler.late`, in the next closed step's `late`, and
passed to `on_late`. If ticks are often late, raise the deadline, or check the
feed's clocks: the watermark rule closes a timestamp as soon as any
instrument reports a later one."""


EXPLANATIONS["W0904"] = """Runtime warning: portfolio weights were scaled down to `max_gross`.

At a rebalance, a `@portfolio` (design 0015, D4) caps the sum of absolute
target weights at `max_gross` (default 1): above it, every weight of that
rebalance is multiplied by the same factor `max_gross / sum(|w|)`. That is a
cap, not an error, and a sum below the cap is never scaled up (cash is a
position). The warning gives the first timestamp and how many rebalances were
scaled. Normalise the weights in the signal (`x / cs_sum(abs(x))`), or allow
leverage with `max_gross=2` (a 100/100 long/short book)."""

EXPLANATIONS["W0905"] = """Runtime warning: negative weights in a long-only portfolio were clipped to 0.

A `@portfolio` is a cash account by default (`long_only=True`, design 0015,
D6): it can't sell what it doesn't hold, so a negative target weight is
treated as 0. Use `long_only=False` (with `max_gross=2` for a 100/100 book)
to allow shorts, or produce non-negative weights."""

EXPLANATIONS["W0906"] = """Runtime warning: a cash shortfall scaled a portfolio's buys.

A portfolio's quantities are fixed at the decision's close and filled at the
next open (design 0015, D3, D5). In a cash account (long only, `max_gross` at
most 1), when the buys open higher, relative to the close, than the sells, the
cash after the sells may not pay for every buy: every buy of that fill is then
scaled by one factor, `available / needed`, and the event is counted. Sells
are never scaled. The default `cash_buffer=0.01` keeps 1% of equity in cash at
each rebalance to absorb that move (D15); raise it if the warning is frequent,
or set it to 0 for a fully invested book that accepts the scaling."""

EXPLANATIONS["W0907"] = """Runtime warning: a portfolio filled at the close its weights read.

`@portfolio(fills="close")` fills each rebalance at the same close the weights
were computed from (design 0015, D3). No live process can do that: the close is
known only once the market has closed (the lookahead W0106 catches in orders).
It is a deliberately optimistic baseline, kept for comparisons such as the
crypto study's parity test; the default, `fills="tradingview"`, decides at the
close and fills at the next open. Live portfolios refuse it."""


EXPLANATIONS["W0908"] = """Runtime warning: a random-entry control on a setting selected from a sweep.

`weir.research.random_entry_control(strategy, ...)` ranks one strategy's
Sharpe ratio among single random-entry runs. A strategy taken from a sweep
(`sw.program(i)`) was chosen among the sweep's N settings, usually because it
did best, so its rank against single random runs is biased upward: the
comparison sets a maximum against single draws (design 0017, D12). Use
`sw.random_entry_control(runs=100, sample=200)`, which ranks the best of a
seeded sample of settings against the best of the same settings' random-entry
runs, so both sides are a maximum over the same settings. The published
(`reference=`) setting was fixed before the sweep, so `sw.program(reference)`
doesn't warn. A program built again by calling the factory isn't known to come
from a sweep and doesn't warn either."""


EXPLANATIONS["W0244"] = """Runtime warning: `session_close(..., calendar=)` never fires on these rows.

`session_close(t, bar=, calendar=)` is true on the first bar of a session
whose end, its start plus `bar=`, reaches that session's close. A backtest
whose rows span at least one of the calendar's closes warns once when no row
can do that: none is inside a session (daily bars stamped at midnight, or at
the close), or none reaches the close (`bar=` shorter than the rows'
spacing). A row's timestamp is its bar's start; check it, and `bar=`. A
slice that spans no close (one morning) doesn't warn, and live updates
don't either."""


EXPLANATIONS["W0245"] = """A percent cost out of range.

`Costs(slippage_pct=, half_spread_pct=)` (design 0039, D1) are percents of
each fill's price before costs (D2: the open of a market fill or of a gap
through a level, the stop or limit level inside the bar, the close of a
market-on-close), per unit and per fill, added to the absolute `slippage`
and `half_spread`: 0.1 means 0.1%, and 1 basis point is 0.01. Each must be a
finite number at least 0 and below 100. Today's fields (`slippage`,
`half_spread`, their `_ticks`) are not judged by this code: a negative
`slippage` is accepted and keeps meaning what it means.

With costs over time (design 0039, phase 2) it also refuses a series of the
wrong unit (an absolute field takes a `Price` series on the strategy's
prices, a percent field a `Ratio` in percent), a series or timetable given
together with the same field's `_ticks`, and a `max_age` that isn't a whole
number of bars from 1 to 2^32, or is given without a cost series."""

EXPLANATIONS["W0247"] = """A cost combination not supported yet.

A `@portfolio` refuses `slippage_pct=` and `half_spread_pct=`, costs as
series or timetables and `max_age=` until its broker gets them (design 0039,
D11, phase 4): its cost solve prices every rebalance at once, and a cost that
depends on the fill's price needs its own proof that the solve still
converges. Give the portfolio's slippage and half spread as amounts for now."""

EXPLANATIONS["W0248"] = """Warning: a percent cost that looks like a fraction.

`slippage_pct` and `half_spread_pct` are in percent (design 0039, D1):
`slippage_pct=0.1` is 0.1% of the price. A positive value below 0.001 (a
tenth of a basis point) is more likely a fraction typed into a percent field
(`0.0005` meant as 5 basis points, which is `0.05`). The strategy compiles
and charges what was written; check the unit."""

EXPLANATIONS["W0246"] = """An invalid cost timetable.

`by_time(windows, default, tz=, calendar=, bar=)` (design 0039, D5) prices a
cost by local time of day: `windows` is a list of `("HH:MM", "HH:MM", value)`
or `("HH:MM", "HH:MM", value, "Mon-Fri")`, in the calendar's zone (or `tz=`),
`[start, end)`, an end before the start crossing midnight. Windows may not
overlap, every value and the default are finite and at least 0 (a percent
field's below 100), and exactly one of `tz=` and `calendar=` is given. A
timetable has at most 256 windows, and its calendar's range must lie within
1970-01-01 to 2100-12-31 (`tz=` alone uses 1970 to 2099)."""

EXPLANATIONS["W0249"] = """Costs given in the wrong place.

A cost series exists only inside a strategy's rules, so a `Costs` holding one
is returned as `Orders(costs=Costs(...))` (design 0039, D3). That `Costs`
replaces the strategy's `costs=` whole, so the two can't both be given: put
every cost (commission included) in `Orders(costs=)`."""

EXPLANATIONS["W0970"] = """Runtime warning: invalid cost series values were held.

A cost series value that is NaN, negative, infinite, or (for a percent field)
100 or more, is invalid (design 0039, D4). The broker keeps the last valid
value and counts the bar: the warning gives the number of bars held, the first
one and the longest run. A missing cost is never treated as zero. Values
before a series' first valid one are warm-up, not held (W0971)."""

EXPLANATIONS["W0971"] = """Runtime warning: entries refused while a cost series had no value yet.

No entry is placed until every cost series has had a valid value (design
0039, D4): a `rolling_*` cost is NaN for its first bars. Exits always fill."""

EXPLANATIONS["W0972"] = """Runtime warning: entries refused by `max_age`.

`Costs(max_age=n)` opens no new trade while any cost series' latched value is
more than `n` bars old (design 0039, D4), for a feed that may stop updating:
a new entry is refused, and a resting entry placed earlier doesn't fill. It
keeps resting (its `expire=` still counts) and can fill once the cost is
fresh again. The warning counts the bars. Exits still fill, at the held
value."""

EXPLANATIONS["W0973"] = """Runtime warning: a cost timetable never matched a row.

A timetable (design 0039, D5) prices each fill by its bar's start. No row's
start fell in any window, so every fill paid the default: usually daily bars
stamped at midnight, or bars stamped at their close. Stamp each bar at its
start (design 0018, §3.6)."""

EXPLANATIONS["W0974"] = """Runtime warning: a percent cost series that looks like a fraction.

Every valid value of a `slippage_pct` or `half_spread_pct` series was
positive and below 0.001 percent (a tenth of a basis point): more likely a
fraction given as a percent. The fields are in percent: 0.1 means 0.1%, and 1
basis point is 0.01 (design 0039, D1)."""

EXPLANATIONS["W0909"] = """Runtime warning: base bars straddle a timeframe's bucket boundary.

A timeframe (design 0018) puts each base row in the bucket containing its
start, and closes a bucket on the first row whose end (`t + bar`) reaches the
bucket's end. A row with `t < end < t + bar` starts in one bucket and ends in
the next: it counts in the first and closes it, though part of it lies after
the boundary. On "24/7" data this means the bars aren't aligned with the
buckets (15-minute bars stamped at :07), or `bar=` is wrong. On a calendar it
also catches a bar that starts out of hours and ends inside a session (hourly
bars at :00 on a 09:30 open: the 09:00 bar is in no bucket), and one that runs
past a close (1-hour bars from 09:30 cut by a 16:00 close are fine; from 09:00
they aren't). Align the bars (resample them so they start on the bar grid) or
fix `bar=`. The warning names the first such row."""


EXPLANATIONS["W0910"] = """Runtime warning: an account was ruined (its equity reached zero or below).

Without `margin=`, a strategy's broker has no margin call or liquidation, so
equity can go below zero: a short with no stop on a coin that keeps rising, or
a fixed-size entry larger than what is left. Returns stop meaning anything
there (from -$10,000 to -$20,000 would read as +100%), so `stats()` counts the
account as ruined at the first bar at or below zero: that bar's return is
-100%, nothing after it counts, the max drawdown is -100%, and
`stats()["ruined"]` names the bar. `return_pct` is still the true final
equity. A real broker would have liquidated the position earlier.

With `margin=Margin(...)` (design 0022) the broker does that: it liquidates a
position when its equity reaches the maintenance requirement (exit reason
`liquidation`). With the default `deficit="owe"` an account can still go below
zero: on a gap that opens past the bankruptcy price, or from a liquidated
position's funding for the rest of its bar. `deficit="forgive"` floors the
equity at zero at the liquidation. Size entries from equity,
add a stop, or add `margin=`, if the account should not be able to go below
zero."""


EXPLANATIONS["W0911"] = """Runtime warning: a corporate action announced after it took effect.

An action (design 0020: a split, dividend or roll) whose `announced` time is
after its `effective` time. Weir applies it on the first row at or after both
(the known-at rule of design 0023), so a backtest sees it when live trading
could have, late: rows between the effective time and the announcement keep the
old factor. That is what live trading would also have computed. The warning
counts such actions: on a vendor's table they often mean a correction or a
wrongly entered date. `weir.actions.events()`, `backtest(..., actions=)` (a
table in the event input's form too) and `live.event("actions", ...)` check it.
A live push after its row was processed is design 0023's W0917, not this
warning."""

EXPLANATIONS["W0217"] = """Runtime warning: a position or a waiting order held across a split or roll.

Since design 0020's phase 3 the broker of a program that adjusts prices
rescales across a split on the bar it takes effect (its `_split`): the
position becomes q times as many shares, and its prices and levels are
divided by q. It doesn't roll a futures position (a roll moves a position
into another contract, an order-layer feature of its own), so a roll (a
factor other than 1) taking effect on a bar finds the broker in the old
contract's units. It warns when, at the end of the bar before, the program
- held a position (a strategy's `position`, a portfolio's `units`): the
  broker keeps the old quantity and its stop and target at the old levels
  against the new contract's prices, so a roll of 1.1 shows a fake 10% move,
  and a stop computed the bar before can fill at once;
- or had an order waiting for the bar: a strategy's entry (`next_entry`: a
  market entry at the open, or a resting limit, stop or stop-limit entry,
  placed and priced in the old units), or a portfolio's rebalance order
  (`order`, sized at the close; with `fills="close"` nothing waits).
Only rolls warn, read from the product of the rolls: every strategy and
portfolio that adjusts prices has the split bit, so a split doesn't warn, nor
does one announced late (applied by the signal on a later row). The backtest warns once with the count and the first row; live
warns on each bar it happens, and a restored live object keeps the check's
memory, so the two name the same bars. Flatten and cancel before the action
takes effect, or leave the instrument out of the run. A futures strategy
(design 0038) never warns: since that design's phase 2 its broker rolls the
position and its orders into the next contract itself. (Code from design
0020's W0214-W0219.)"""

EXPLANATIONS["W0218"] = """Runtime warning: a dividend that can't be applied.

`adjusted(close, dividends=True)` divides by the product of each dividend's
factor `1 - D / previous close`, with `D` the cash per share trading on the
dividend's row and the previous close in those shares (after a split on the same
row). A dividend at or above the previous close, or with no previous close,
has no positive factor: it is left out, and warned. Only the return over that
row is off (by the dividend); the rows after it are as they would be without
it, never infinite or NaN. Usually the table has the wrong value, units or
instrument. The backtest warns once with the count and the first row; live
warns on each row it happens. (Code from design 0020's W0214-W0219.)"""


EXPLANATIONS["W0219"] = """Runtime warning: a split or dividend pushed live that is already pending or applied.

A strategy or portfolio whose broker rescales across splits (design 0020's
phase 3) derives each bar's `_split` live from the actions pushed with
`live.event("actions", ...)` when an update leaves it out. A push that
repeats a split it already holds (the same instrument, effective time and
q), pending or already applied, would split the position twice: it is
ignored, and this warns. It happens when an action is pushed again after
`load_state` (a snapshot keeps the actions pushed before it), or after a
`warmup(..., actions=table)` whose table had it. Push each action once. A
backtest's table is not affected: a row it gives twice applies twice, as
before, and so does a warmup with that table.

With `dividends="cash"`, a dividend pushed again (the same instrument,
effective time and cash) is ignored in the same way: it would be paid twice.
Push two equal dividends on one date as one, of their sum. A dividend of
another amount for the same date isn't a repeat: both are paid, with no
warning, because a company can pay two on one day. So don't correct an
amount by pushing the right one: give the right `_cash=` on the ex-date's own
`update`, which is then what is paid. (Code from design 0020's W0214-W0219.)"""


EXPLANATIONS["W0977"] = """Runtime warning: a statistic needs more periods, or periods that don't overlap.

A sweep of a signal treats its score, such as `ic_series(fwd)`, as a return
series and gives its Sharpe ratio a 95% interval (design 0017, §3). That
interval assumes each period is independent of the others. An IC against
20-period forward returns isn't: consecutive ICs share 19 of their 20
returns. On a signal with no edge, the independent interval then excludes
zero more than half the time instead of 5% (design 0030, D12 and §10.3).

The sweep doesn't know how far the score looks ahead. Tell it with
`ic_series(fwd, horizon=20)`, the number of periods `fwd` looks ahead
(`weir.research.forward_returns(p, 20)` is 20), or `horizon=1` if the
periods don't overlap. With a horizon, the interval is Hansen and Hodrick's
(the autocovariances up to `horizon` - 1 lags; Newey and West's if that
comes out negative), corrected for the sample's length, with Student's t
critical value, walk-forward trains only on the periods known at each
window's start, PBO leaves out the periods next to its block boundaries, and
`deflated_sharpe`'s multiplier draws come in blocks of three horizons.
`overlap="skip"` instead computes the row from every `horizon`-th period.

The warning also appears when the interval is forced to `overlap="iid"`
with a horizon above 1, or with none, and when a score has fewer than two
horizons of periods. Its periods then overlap too much for an interval to be
estimated (at `horizon` or fewer, every period overlaps every other), so
`sharpe_lo` and `sharpe_hi` are NaN, as is walk-forward's interval when its
out-of-sample series is that short.

`deflated_sharpe` and `effective_trials` give it too when the periods hold
fewer than ten blocks (`block=`, three horizons in a sweep of scores). So few
blocks call noise significant: with no edge, `p_max` was below 5% in 6 to 46%
of simulated tests on two to eight blocks. `p_max`, `n_eff`, `dsr_eff` and
`dsr_serial` are then NaN. Use more periods: at a horizon of 20, at least 600.
On overlapping scores `p_max` is still too small on ten blocks, where it was
below 5% in about 12% of the tests, and less so on more.

A score function of your own can set
`score.horizon = h` to say the same. (The design's working code was W0944;
design 0025 uses that.)"""


EXPLANATIONS["W0978"] = """Runtime warning: `bar=` looks too short for the data.

`my_set.frame(data, bar="1h")` reads from `bar=` when each row, and so each
label, is known. With daily bars and `bar="1h"`, a label counts as known 23
hours too early, and a model can train on it before anyone could.

**The rule.** Weir warns, once per call, when for one instrument
- at least 90% of its rows, and at least 10, are followed by a gap longer than
  the bar, and
- one length of gap is usual: at least 20% of its gaps are exactly that long.

So nights, weekends, holidays and half days don't warn, nor does a stock that
trades in few of its minutes: its gaps are of many lengths. Daily bars stamped
when the session opens, with the session's length (`bar="390min"`), don't
either: a bar of 3 to 24 hours, rows a day apart, and none at midnight in the
data's own time zone (in UTC without one, where Tokyo's open is midnight).

**What it misses.** A bar that is a little short (`"30D"` for months of 31
days); a few long bars among many short ones; irregular data, such as ticks;
a wrong length of 3 hours or more for daily bars stamped at the open.

**When it is wrong.** If every short bar really has a break after it, nothing
in the data tells it from a wrong `bar=`: one closing auction a day given as
`"1min"`, a morning and an afternoon bar with lunch between them (Shanghai's two
bars of two hours, at 09:30 and 13:00), or weekly bars of five days. Then `bar=` is right: silence this code.

The bar can also come from a timeframe or an event input that declares it.
Give the real length, the longest one where lengths differ."""


EXPLANATIONS["W0979"] = """Runtime warning: a label waits for an instrument that stopped.

A label that compares instruments, such as `cs_rank(fwd_return(close, 5))`, is
known at a timestamp only when the label of every instrument compared there is.
Until then more data can change it, and a model refitted live would train on
other ranks than a backtest does.

When an instrument's rows stop before the data does, its last labels never
come. The data doesn't say why: it delisted, it is halted, or the download
missed it. So the ranks it takes part in stay unknown, for every instrument, at
the last timestamps where it has rows: as many as the label looks ahead. The
warning says how many instruments stop, which one stopped first, and at how many
timestamps each label is lost.

**A label computed from such a rank** can lose more:
- `rolling_mean(rank, 3)` is lost while its window holds an unknown rank. So are
  `rolling_sum`, `rolling_max`, `rolling_min`, `rolling_median`, `rolling_rank`,
  `rolling_skew` and `rolling_count`;
- `ffill(rank)` is lost until the next rank that is known;
- `ema`, `cumsum`, `scan`, the expanding statistics, `rolling_std`,
  `rolling_var`, `zscore`, `rolling_corr`, `rolling_cov` and
  `rolling_regression` are lost from the first unknown rank to the end of the
  data. The first four carry every rank before. The others are updated from row
  to row and keep a trace of older ranks in their last digits, enough to turn a
  tie into a place in another rank. Smooth with one of the first list instead,
  or say what happened to the instrument.

`ts.X` and `ts.y` hold the rows where every label is known, so one lost label
costs the others their rows too. `cross_validate(label=)` and
`walk_forward_predict(label=)` use all the rows of the label they are given.

A label that is known doesn't change when more data comes. One exception is
left: a `rolling_sum` or `rolling_mean` can move in its last digits if values a
billion times larger have left its window.

**What to do.**

- **It delisted:** add a `_delist` column that is 1 on its last row and 0 on
  every other. Its last labels then end at that row's close, and the ranks are
  known.
- **Rows are missing:** add them.
- **It left a universe** that you chose by data: keep its rows, and leave it out
  of the comparison with `among=`. An instrument left out isn't waited for.

It warns once per `frame()` call, and only if a label compares instruments. An
instrument counts as stopped when the data goes on after its last row for longer
than it usually pauses: Weir takes the longest gap that ends on each day, and
of these the 99th percentile. So a stock doesn't warn over a night, a weekend or
a holiday while coins trade on, if its data holds a pause as long."""


EXPLANATIONS["W0925"] = """Runtime warning: a tracked dataset's rows changed since they were last recorded.

A dataset opened with `weir.dataset(path, track=True)` keeps the fingerprint
of its rows in its ledger (design 0027, §4.1). The file now holds other rows:
a vendor revised a value, a column was added or renamed, or the file was
written in a format that rounds. The dataset opens all the same, and the
ledger records the new fingerprint. Trials made on either version count,
since they were tries at the same question.

If the change is a surprise, find out what changed before you run anything.
Rows added after the last one are not a revision and don't warn. A change of
file format that keeps every value keeps the fingerprint. A file whose rows
change fewer than 64 times has no fingerprint in the ledger, which would give
its values away: there, only another number of rows or time range shows."""


EXPLANATIONS["W0926"] = """Runtime warning: a dataset's ledger is damaged.

Each line of a ledger holds the hash of the line before it, and of the
files it speaks of (design 0027, D10). They no longer agree, or the last line
was cut off, as when a process is killed or a disk fills up. The message says
which: a line that was edited, removed or moved, a line cut off, the pooled
maxima, the manifest, a sweep's file under `runs/`, or a file that no line
names, which means lines were removed. `ledger-last.json` holds the number of
the last line, so lines cut from the end show too, and so does that file's
absence. A file open under two ledgers also
gives it when a run could be written in one of them and not in the other.

What was lost can't be counted, so the ledger's figures may be too
favourable: they count fewer trials than were made. Restore the files from a
backup or from git if you can. Otherwise `ds.ledger.acknowledge(reason=...)`
writes down that you have seen it, and why it happened, and the warning stops
until something else changes. The reason stays in the ledger."""


EXPLANATIONS["W0927"] = """Runtime warning: a plain frame holds rows of a locked holdout.

This process has a tracked dataset open whose holdout is locked, and the
frame passed to `backtest` or `weir.sweep` holds rows of it: usually the same
file read with pandas, instead of through `weir.dataset` (design 0027, §4.7).
The run goes on, and its result has seen the holdout. So the ledger records it
as an untracked look, and `ds.ledger.stats()` and `sw.report()` count those
under `untracked` from now on.

Pass the dataset itself, `strategy.backtest(ds)`: its rows end before the
holdout. When you have chosen the program to test on it, use
`ds.unlock(program, reason=...)`, which is what the holdout is for. If this
look was an accident and nothing was decided from it, say so where you report
the result; the ledger can't know. `weir.ledger.recognise(False)` turns the
check off, and writes that in the ledger too."""


EXPLANATIONS["W0928"] = """Runtime warning: a run read a holdout that has been unlocked.

The dataset had a holdout, rows that no run could read until
`ds.unlock(program, reason=...)` tested one program on them, once (design
0027, §4.4). That has happened, so the rows are part of `ds.frame()` again.
Whatever is chosen from now on was chosen by someone who could have seen
them: results over those periods are in sample, like the rest.

This is expected when you deploy the program and want its indicators warm, or
study what went wrong. It is not a second test. For one, call
`ds.declare_next_holdout()`, which locks the rows still to come. To research
without reading the old holdout, use `ds.between(start, end)`. The warning is
given once per process, and the ledger marks each such run."""


EXPLANATIONS["W0929"] = """Runtime warning: the sweep's own statistics count only its settings.

The sweep ran on a tracked dataset (`weir.dataset`), whose ledger holds more
trials than this sweep made: earlier sweeps, or single backtests. The sweep's
deflated Sharpe ratio, effective number of trials and max-statistic p-value
count its own settings alone, as they always have, so they don't know about
the rest of the search (design 0027, §1). In a simulation of ten sweeps on
returns with no edge, stopping at the first one that looked good, 41% found a
p-value below 0.05.

`sw.report()` also gives the figures that count every trial on the data:
`dsr_ledger`, `n_eff_ledger` and `p_max_ledger`. `ds.ledger.stats()` gives
them for the best trial of all. They are valid for one look: a p-value read
after every sweep, to decide when to stop, is still too favourable."""


EXPLANATIONS["W0980"] = """Runtime warning: an old `exchange_calendars` ends the CME day an hour late.

A `CMES` calendar (or `CME`, `CBOT`, `COMEX` or `NYMEX`, which are the same
one) comes from the `exchange_calendars` package. Before version 4.13.3 that
package ends the CME day at 17:00 Chicago time. The market closes at 16:00.
So a daily bar doesn't close on the day's last bar: its close appears one bar
late, on the first bar of the next session. Weeks and months close late too.
Results are what they were before this warning existed; it only tells you.

Upgrade with `pip install -U "weir-signals[calendars]"`. Upgrading Weir
without `[calendars]` leaves the old package in place. The new one needs
numpy 1.26.4 or later. The calendar is part of a program's identity, so live
state saved before the upgrade is refused after it: restart those streams by
replaying their history. The warning is given once per process."""


EXPLANATIONS["W0940"] = """Runtime warning: the benchmark doesn't cover the whole strategy.

`stats(benchmark=)`, `by_year(benchmark=)` and `by_month(benchmark=)` compare
the strategy with the benchmark only over the periods both have (design 0025,
D3). The benchmark starts after the strategy's first period, or ends before
its last, so the stretch the warning names is left out of the relative
statistics (beta, alpha, the information ratio, capture and the benchmark's
own numbers). `stats()`'s own keys, such as the Sharpe ratio and the
drawdown, still cover the whole strategy. Give a benchmark that spans the
strategy, or backtest over the benchmark's range, if the two should
match."""


EXPLANATIONS["W0941"] = """Runtime warning: some of the strategy's periods have no benchmark print paired with them.

`stats(benchmark=)` pairs each benchmark print with the strategy's value as of
that print, and files the pair under the strategy's period of the bar it came
from (design 0025, §14). Some of the strategy's own periods, those where it has
a bar, got no pair. The usual cause is another calendar, such as a weekday
index against a strategy that trades every day: the weekend has no print. It
can also be a benchmark that prints at another time of day, so a day's print
is paired with the day before. Each such period is merged into the next one
that has a pair, so both sides' moves over it land in one return. Nothing is
forward-filled, which would give the benchmark a zero return every weekend and
bias beta down. The relative statistics use the periods the warning counts,
annualised by the periods of `stats()`'s grid each return covers;
`stats()`'s own keys keep all of the strategy's periods."""


EXPLANATIONS["W0942"] = """Runtime warning: some of the benchmark's periods have none of their prints in the comparison.

A benchmark print is paired with the strategy only when the strategy has a new
bar since the print before, and each of the strategy's periods keeps its last
pair (design 0025, §14). In some of the benchmark's periods every print was
left out: it shared the strategy's bar, or its period, with another print that
was used. The usual causes are a strategy that trades on weekdays against a
benchmark that prints every day (bitcoin), two exchanges with different
holidays, gaps in the strategy's data, or prints at another time of day. Each
such period is merged into the next one that is used, so both sides' moves
over it land in one return. Filling the strategy forward instead would give it
zero returns on those days and bias beta toward zero. The relative statistics
use the periods the warning counts."""


EXPLANATIONS["W0943"] = """Runtime warning: the benchmark is stamped at midnight, the strategy later in the day.

Every benchmark print is at 00:00, and the strategy has bars at other times of
day. Daily closes are often stamped with their date alone, which reads as
midnight at the start of the day. The alignment samples the strategy as of
each print, so it compares each day's close with the strategy's value at the
start of that day, a day early, and beta comes out near zero. Stamp the
benchmark at the time it was taken, for example
`close.index = close.index + pd.Timedelta(hours=16)` before localizing it to
the exchange's time zone."""


EXPLANATIONS["W0944"] = """Runtime warning: a `Returns` benchmark's first return is not compared.

`weir.Returns(series)` compounds returns into a value from 1. A return is the
move from the previous print to its own, and the first one has no previous
print in the series, so its move can't be placed against the strategy. It is
left out. `pct_change()` marks the start with a NaN in its first row; give the
series that row (or a NaN at the start) and the warning goes away."""


EXPLANATIONS["W0912"] = """Runtime warning: an order was due on a bar with no usable volume.

With `capacity=` (design 0021), each bar's fills are capped by a reference
volume: a volume known at the decision close for fills at the open
(`Orders(open_volume=)`, by default the decision bar's `volume`), the bar's own
`volume` for fills inside it or at its close. A reference that is NaN, zero or
negative gives a budget of 0, even with `max_participation=None`: no traded
volume means no fill (D3). An entry due there is cancelled; an exit's whole
position carries to the next open (reason `rest`). `res.capacity["starved"]`
counts the bars; the warning comes once per backtest. Check the `volume`
column (pre-market bars often have 0), or pass `+inf` on bars that should fill
without a cap."""


EXPLANATIONS["W0913"] = """Runtime warning: a forced fill went past the participation cap.

With `capacity=` (design 0021, D7), a sleeve's delisting close and a liquidation
(`margin=`, design 0022) are never capped and never carried: the instrument has
no more bars, or the account can't hold the position. They fill in full, the
delisting at the close and the liquidation at its level, also when it takes what
the cap left of a stop or target on the same bar. They pay impact at their real
participation, which can exceed 1 (with no usable volume, at a participation of
1: `impact = k * price`).
`res.capacity["over_cap"]` counts these fills; the warning comes once per
backtest. A user's own `exit_on_close=` is not forced: it is capped like any
exit."""


EXPLANATIONS["W0914"] = """Runtime warning: entries were cut by initial margin.

With `margin=Margin(initial=..., ...)` (design 0022, D3), an entry needs
`equity - commission >= initial * |q| * price` at the price before impact,
with `equity` the account just before it (after a reversal's close). A larger
entry is cut to the largest quantity that fits; an entry on an equity at or
below 0 places nothing. A cut that only makes room for the entry's own
commission (the request fit before it) is not counted, so
`percent_of_equity(100)` at `initial=1` is silent. `res.margin["capped"]`
counts the cut entries, `margin_capped` marks their bars, and the warning
comes once per backtest with the count and the first bar."""


EXPLANATIONS["W0916"] = """Runtime warning: margin series values were out of range.

`Orders(initial_margin=..., maintenance_margin=...)` (design 0022, §3.1) must
keep `initial >= 1e-6`, `0 <= maintenance <= initial` and `maintenance < 1`
on every bar. A value out of range is treated as missing on that bar: the
side's `Margin` constant applies (rather than raising on the tick path), and
the bar is counted apart from fixed-point overflows: `res.margin["clamped"]`,
`margin_clamped` per bar, `live().clamped`. A NaN is not counted: it falls back
to the constants silently. An explicit `initial_short` or
`maintenance_short` wins over the series for shorts."""


EXPLANATIONS["W0952"] = """Runtime warning: entries not placed because they had no valid size.

A size given as a series (`Orders(size=risk(x))`, design 0036, D4) is read at
the close that decides the entry. Where it is NaN (often a warm-up), zero,
negative or infinite, no order is placed; an entry already resting stays, and
a reversal keeps the position it would have closed. With
`size_at="decision"` the quantity itself is worked out there, so the same
goes for a `percent_of_equity` size on an account with no equity, a `risk`
size whose stop is at the entry price, and a lot input that isn't a positive
decimal. `size_invalid` marks the bars; the warning comes once per backtest
with the count and the first bar."""


EXPLANATIONS["W0953"] = """Runtime warning: entries whose size rounded to 0 lots.

With `lot=` (design 0036, D5) every size is rounded toward zero to whole lots:
$50 of a $60 share in lots of 1 is 0 shares, so nothing is bought. With
`size_at="decision"` the order is never placed; sized at the fill, it goes out
and buys nothing. So is an entry that a volume cap or the initial margin cuts
to less than one lot at the fill. Size larger, or use the venue's own, smaller
lot. `size_zero`
marks the bars; the warning comes once per backtest with the count and the
first bar."""


EXPLANATIONS["W0954"] = """Runtime warning: buys that cost more than the account's cash.

`size_at="decision"` (design 0036, D5) fixes the quantity at the decision
close. If the price is higher when the order fills, that quantity costs more:
100% of a $1,000 account at a close of $40 is 25 shares, which cost $1,250 at
an open of $50. The backtest fills it, as if the account could borrow; a cash
account's broker would refuse it. It is also counted when the size is larger
than the account to begin with. Size below 100% (`percent_of_equity(95)`), or
give the strategy `margin=`, which cuts the entry at the fill. Shorts, and
contracts with a point value, aren't counted. `cash_short` marks the bars; the
warning comes once per backtest with the count and the first bar."""


EXPLANATIONS["W0956"] = """Runtime warning: entries with a target leg of 0 units.

`target=[leg(level, x), ...]` (design 0036, D14) fixes how many units each leg
closes when the position opens, and again when it adds: the fraction `x` of
the position, rounded toward zero to whole lots. A quarter of 3 shares is 0,
so that leg would sell nothing. Its fraction goes to the next leg instead: a
quarter and a half of 3 shares become one leg of 2, at the second level. The
same happens where a series of fractions is NaN, zero or negative at the close
that decides the entry. Use larger positions, fewer legs, or a smaller lot.
`leg_merged` marks the bars; the warning comes once per backtest with the
count and the first bar."""


EXPLANATIONS["W0955"] = """Runtime warning: stop-limit requests with the limit on the wrong side of the stop.

A buy `stop_limit(stop, limit)` (design 0036, D2) caps the price paid, so its
limit must be at or above its stop; a sell's at or below it. A request whose
limit was on the wrong side, before the levels went on the tick grid, placed
nothing (any entry already resting stays). If only the rounding put the limit
past the stop (`stop_limit(10.005, 10.005)` on a 0.01 grid: a stop of 10.01,
a limit of 10.00), the limit is set to the rounded stop and the order is
placed. `stop_limit_refused` marks the bars; the warning comes once per
backtest with the count and the first bar."""


EXPLANATIONS["W0951"] = """Runtime warning: `bar=` doesn't match the data's bar spacing.

Funding settlements are assigned to bars by the declared bar length (design
0022, D10, with design 0023's rule): a settlement at `known_at` is charged on
the first bar whose `t + bar >= known_at`. A `bar=` that differs from the
data's most common spacing puts settlements on the wrong bars. Give the
strategy the length of its bars (`bar="1h"`, `bar="1D"`)."""


EXPLANATIONS["W0945"] = """Too few fills to estimate a cost.

`Reconciliation.costs()` (`weir.reconcile`, design 0031) turns the slippage
measured on real fills into a new `Costs`. It refuses below 20 sessions or 30
fills. The fills of one day share its liquidity and its volatility, so a few
days say little however many fills they have, and a cost that is too low makes
every later backtest too good.

Reconcile again when the record is longer. `costs(force=True)` gives the
estimate anyway: it then warns with this code, and the comment to paste above
the new `Costs` says that it was forced. `min_sessions=` and `min_fills=` set
other limits. One session alone is always refused: it has no interval."""


EXPLANATIONS["W0946"] = """Runtime warning: the account isn't trading the model.

A reconciliation of real fills with a strategy's own (`weir.reconcile`, design
0031) found one or both of these:

- executions that match no order of the model: a trade made by hand, another
  program on the same account, or an order sent without the client order id its
  intent carries (`intent["id"]`);
- a position that isn't the model's at a bar's close, by more than one lot: an
  order the broker filled in part, didn't fill, or filled when the model didn't.

The warning gives how many, and the first of each. It is raised once per
reconciliation. When none of the record's order ids is the model's, it says so:
the orders were probably sent under another name (`live(instrument=...)`), by
another version of the strategy, or on other bars.

Weir changes nothing: the model goes on as if its own fills had happened, so
its backtest still equals its live run. But from the first such bar on, the
account trades another position than the one the numbers are about. Look at
`rec.unexpected` for the executions, at `rec.divergence` for the first bar each
instrument differs on and why, and at `rec.gap` for what it cost. Bringing the
account back to the model's position is up to you."""


EXPLANATIONS["W0947"] = """Runtime warning: a run was halted.

A limit of the run was reached (`Limits`; design 0034, §3.4), or someone asked
with `weir halt`. The warning names the limit, the step and the value:

- `max_order`, `max_order_notional`: an order would have opened more than is
  allowed, and wasn't sent;
- `max_loss`, `max_session_loss`: the equity fell too far since the run, or the
  session, began;
- `dead_man`: the market was open for too long without a finished bar;
- `operator`: `weir halt`;
- `divergence`: with `on_divergence="halt"`, the account no longer held what the
  strategy holds; or it held something in the run's instruments that isn't the
  run's;
- `unprotected`: the broker didn't take a position's stop (W0985), so that
  position is closed;
- `executions`: the broker reported an execution that can't be true: more than
  was ordered, on the wrong side, without a proper quantity or price, or twice
  with different values.

Nothing more is opened. At a broker the run's entries are cancelled, stops and
targets are left working, and a stop that is missing is placed. After a loss
limit, or `weir halt --flatten`, every position is closed. On paper there is nothing to
close: `events.csv` lists the positions the strategy had.

The run stays halted until you continue it with `--clear-halt`
(`clear_halt=True`), which is recorded. A loss is counted from where the run
began, so a run that has reached `max_loss` halts again at its next step: start
a new run instead. `Limits.check(result)` shows beforehand where a backtest
would have been halted."""


EXPLANATIONS["W0985"] = """Runtime warning: a position at the broker has no stop.

The strategy gives the position a stop, and the broker doesn't have it. Either
the broker refused the stop, or ended it four times within one bar, or its list
of open orders lacked the stop, or a part of it, for five seconds and placing it
again didn't help. The run then halts (W0947) and closes that position. Or the
run halted for another reason and couldn't place the stop.

An entry that fills while the run halts has no stop yet, and is closed at once.
It is left open, with this warning, only if the broker refuses to close it, or
if the run halted because the broker's reports or the account don't add up.

The strategy may also have ended a position before it gave it a stop, and the
order that closes it hasn't filled within five seconds, or the broker refused
it. No level is known for a stop then. The run says so once and goes on: the
closing order is still waiting, or is sent again at the next bar.

With other positions on the account (`dedicated=False`) the run can't tell a stop
that filled from one that is gone. It then says that the position *may* be
without its stop, and goes on.

The warning names the position, and says what the broker did. Look at the
account now: if the position is still open, close it or place a stop yourself.
`weir.run.halt(run_dir, flatten=True, broker=...)` closes all of the run's
positions. A broker often refuses a stop because the price has already passed
it."""


EXPLANATIONS["W0986"] = """Runtime warning: the broker's position isn't the record's.

As a run ended, by a stop or a halt, it compared the position the broker reports
with the sum of the executions it was told of, and they differ. Or the broker
couldn't be asked.

- A report may still be on its way, such as that of an order that filled in the
  last second. The next start takes it up, and the difference is gone.
- Something else may trade the same instrument on the account. Give the run an
  account, or at least its instruments, of its own.

The warning names both quantities. `events.csv` has the same line, `differs`."""


EXPLANATIONS["W0948"] = """Runtime warning: a paper run went on without bars that never came.

With `bar=` and `calendar=`, a run (`weir run`, `weir.run.Runner`; design 0034,
§3.7) knows which bars to expect. This session had fewer: the warning gives how
many never came, and the first one. It is raised once per session, when the
session is over or the run stops, and `events.csv` has it too.

Nothing was made up for them. The strategy didn't step on a bar that wasn't
there, exactly as in a backtest of data with the same gap, so the run still
equals its backtest. An order that was waiting for a missing bar filled on the
next one that came; a portfolio's order is dropped instead.

Thin stocks have minutes without a trade, and many vendors send no bar for
them: then there is nothing to do. Otherwise look at the feed, or at the
calendar if whole hours or days are missing. A bar that comes after a later one
was used is late, not missing twice: it is dropped, with W0903."""


EXPLANATIONS["W0949"] = """Runtime warning: trades that never had the stop the strategy sets.

The strategy gives `stop=`, but some trades ran without a stop from their
first bar to their last. A live account would have had no protection either.

The usual causes:

- The stop is given only on the signal's bar, `stop=where(signal, level,
  nan)`. It is read again at every close of the trade, where it is NaN. Use
  `frozen=True`, which reads it once, at the close that decides the entry.
- The target is NaN there. The two are set together, so a blank target keeps
  the stop out too.
- The stop reads the trade before there is one. `stop=where(trade.open_r >
  1.0, a, b)` is NaN when the entry is decided, so the trade opens without a
  stop, its R is NaN, and the stop stays NaN. Say what holds without a
  position: `where(both(trade.in_position, trade.open_r > 1.0), a, b)`.
- The stop needs history, or a column, that isn't there yet.

A stop that is missing on some bars of a trade, but not on all, isn't counted.
Neither is a trail that waits for its `activate=` price, a trade that opened
and closed before any close, one already open when the data begin, nor one
still open when they end: its stop may not have been due yet. If some trades
are meant to have no stop, the warning can be ignored. It comes once per
backtest, with the count and the first such trade."""


EXPLANATIONS["W0957"] = """Runtime warning: an entry that can never open a trade.

The entry reads the strategy's own trade in a way that never holds without
one, so the first trade never comes. Without a position, `trade.bars`, the
prices and the profits are NaN, and a comparison with NaN is NaN, not false:
`entry=~(trade.bars >= 3.0)` is NaN, and buys nothing. An entry that asks for
`trade.in_position` waits for a position too. The same goes for a size or an
entry price that is NaN without a position, and for `size=risk(...)` when the
stop is: there is no distance to work out the size from.

Say what holds without a position: `either(~trade.in_position, trade.bars <
3.0)`, or `where(both(trade.in_position, trade.open_profit < 0.0), 0.0, 1.0)`.

Weir works this out from the rules, not from the data, so a strategy that
merely found no entry isn't warned about. It comes once per backtest that
made no trade."""


EXPLANATIONS["W0950"] = """Runtime warning: fills at the open capped by the fill bar's own volume.

`Capacity(open_from="fill_bar")` caps a fill at the open by the volume of the
bar it fills on, which trades after the open. On a gapper that volume
correlates with the bar's move, so this is a lookahead inside the bar (design
0021, D1). It exists to measure how much that lookahead flatters a strategy
against the default, `open_from="decision"`, which reads a volume known at the
decision close. Every backtest with it warns, and `live()` refuses it."""


_DATA_CHECKS = """A strategy or portfolio backtest checks the bars it fills on once, when it
lays out its data (a sweep: once per data layout), and warns once per code
with the count and the first bar. Signal backtests skip these checks.
`weir.check_data(data)` runs the same checks and returns a report instead
(design 0028). A warning never changes a result. Silence a code with
`warnings.filterwarnings("ignore", message="{code}")`."""


EXPLANATIONS["W0923"] = """Runtime warning: a stress of the fragility report was not run, or had no effect.

`weir.research.fragility` (design 0026) reruns a strategy under small,
realistic stresses. A report with a silent gap would read as a pass, so the
report warns once, listing every stress it couldn't test and why:

- `volume_cap_10pct` needs a `volume: Volume` input, in the instrument's units
  (design 0021), and `combined` then runs without the cap; the cap is also not
  run where `capacity=` can't be used, such as with account rules;
- `costs_x2`, `costs_x3` have no effect on a strategy with no costs (the
  stressed program is the baseline's), and aren't run when a multiplier would
  leave a tick count that isn't whole, or a percent at 100 or more;
- the shift rows need `base=` (finer bars to rebuild from), a rule for every
  input other than OHLCV (`aggregate=` or `prepare=`), and, for daily or longer
  bars, a `base=` with no missing steps (a 24/7 market): moving a session's
  daily bar would change which auction the close is;
- `drop_best_k` has no effect when the baseline has no closed trades.

A stress that wasn't run hasn't been passed. Give what the reason asks for, or
turn the row off (`delay=0`, `costs=()`, `worst_fill=False`, `shifts=()`,
`max_participation=None`, `combined=False`, `drop_best=()`)."""


EXPLANATIONS["W0924"] = """Runtime warning: the fragility report's offset-0 rebuild doesn't reproduce the backtest on `data`.

The shift stresses of `weir.research.fragility` (design 0026, D7) rebuild the
bars from `base=` with their start moved by a fraction of a bar. The rebuild
at offset 0, row `shift_0`, should be `data`'s own bars. When its statistics
differ from `baseline`'s, the two series of bars differ: `base=` covers a
shorter window, the vendor's bars follow another convention (a partial bar at
a session's open or close, a session filter), or an input derived from the
bars was aggregated with a first or last rule where `prepare=` should
recompute it.

The shift rows are then compared with `shift_0`, not with `baseline`, so the
verdicts still measure only the shift. The warning gives both baselines'
Sharpe ratios and trade counts."""


EXPLANATIONS["W0930"] = """Runtime warning: two bars of one instrument at the same timestamp.

Bars are intervals: two bars at one time are usually a file appended twice,
or bars stamped in local time across a daylight-saving change (the hour
repeats when the clocks go back). Ticks may share a microsecond (design 0003),
so only programs that fill on bars check this, and only one instrument's
data: a panel already refuses a duplicate (timestamp, instrument) pair. A
training set's `frame()` gives it for one instrument's rows that repeat a
whole earlier row, its time and every value. Drop the duplicates, or stamp
the bars in UTC.

""" + _DATA_CHECKS.format(code="W0930")


EXPLANATIONS["W0931"] = """Runtime warning: bars whose high is below their low.

No trade can print such a bar, so a stop or limit filled "inside" it is
meaningless. Usually the columns are swapped, or the bar was assembled from two
sources. Fix or drop these bars.

""" + _DATA_CHECKS.format(code="W0931")


EXPLANATIONS["W0932"] = """Runtime warning: an open or close outside the bar's [low, high].

The open and close are trades inside the bar, so they lie between its low and
high (equal is fine: a close at the high, a flat bar). Usually the high and
low come from a different session or source than the open and close (regular
hours against extended, one vendor against another). Rebuild the bars from one
source. A bar whose high is below its low is W0931's, not this one's.

""" + _DATA_CHECKS.format(code="W0932")


EXPLANATIONS["W0933"] = """Runtime warning: a price that isn't positive and finite.

An open, high, low or close of zero, below zero, or infinite: usually a
vendor's placeholder for a missing bar. A missing price (NaN) is not flagged:
the engines already treat it as a missing bar. Some series really go to zero
or below (spreads, rates, difference-adjusted futures, WTI in April 2020): for
those, silence this code.

""" + _DATA_CHECKS.format(code="W0933")


EXPLANATIONS["W0934"] = """Runtime warning: fills on bars with zero or missing volume.

After a strategy or portfolio backtest on data with a `volume` column, every
fill that happened (entries, exits, second exits, rebalances, delisting
closes, liquidations) on a bar whose own volume is NaN, zero or negative is
counted: nothing traded there, so the fill price is a vendor's placeholder,
often the previous close. The warning gives the count, the share of all fills,
how many were forced (delisting closes and liquidations) and the first one.
It reads the fill bar's volume after the run, as a report, never as a fill
rule, so it is not lookahead.

Without `capacity=`, pass `capacity=Capacity(...)` to refuse such fills inside
a bar or at its close, though not at the open (design 0021). With it, they are
refused (W0912) and never counted here: what is left are open fills,
sized by the decision bar's volume (0021 D1), and forced closes, which
`capacity=` doesn't refuse. Drop the bars if no trade could have happened
there. Pre-market bars with volume 0 are normal; they matter only when a fill
lands on one. Once per backtest; in a sweep, once per code with the settings
that gave it. Silence it with
`warnings.filterwarnings("ignore", message="W0934")`."""


_CALENDAR_CHECKS = """Only `weir.check_data(data, bar=..., calendar=...)` reports this, in the report it
returns (design 0028); a backtest doesn't check the calendar. `ignore={{"{code}"}}`
leaves it out, and `strict=True` raises a `ValueError` listing every finding."""


EXPLANATIONS["W0935"] = """Data check: bars missing against the calendar.

The calendar says which bars to expect: every `bar=` from each session's open
until its close (13:00 in New York on a half day), none in a break, on a
holiday or at the weekend, and on "24/7" every one. An instrument is missing
the expected bars it has no row for, between its first row and its last: the
time before a listing or after a delisting is not a gap. A row whose prices are
all missing (NaN) is still a row.

`report.gaps` lists every run of missing bars, the longest first, with its
first and last bar, how many bars it is and how many whole sessions. A session
that every instrument is missing is usually a holiday that the calendar doesn't
know; one that only some are missing is a hole in their data, or a day they
didn't trade. Bars missing inside a session mean that nothing traded (thin
stocks have such minutes, and many vendors send no bar for them) or that the
data has a hole.

""" + _CALENDAR_CHECKS.format(code="W0935")


EXPLANATIONS["W0936"] = """Data check: rows that are not a bar of the calendar.

A bar is stamped with its start, so on a calendar with sessions a row belongs
at the open or a whole number of bars after it, before the close. The usual
mistakes:

- **Local times without a time zone.** Weir reads them as UTC, so 09:30 in New
  York becomes 04:30 or 05:30 there. Give them their zone first:
  `data.tz_localize("America/New_York")`.
- **Bars stamped with their end.** A session's last bar is then at the close,
  where no bar starts. Move the timestamps back by one bar.
- **Bars on the clock hour.** Hourly bars at 10:00, 11:00, ... are not on New
  York's grid, which starts at the open: 09:30, 10:30, ... Such bars are all
  reported. Build them again from the open, or from shorter bars.

The finding counts three kinds of rows:

- **outside every session:** bars from before the open or after the close, on a
  holiday, or after an early close. Data with pre- and post-market bars needs a
  `Calendar` that has `extended=` sessions, and `hours="extended"`. Bars all
  one hour off for part of the year were stamped with a fixed UTC offset, not
  in the exchange's time zone.
- **not on the bar grid:** 15-minute bars stamped at :07, or a `bar=` that isn't
  the data's.
- **a second row for a session:** daily bars only, one stamped with the date and
  another with the open. Two rows at the same time are W0930's.

A daily bar may be stamped with its session's open or with its date (midnight,
UTC or in the calendar's time zone), but not with its close. On "24/7", daily
bars start at midnight in `tz=`, which is UTC unless given.

""" + _CALENDAR_CHECKS.format(code="W0936")


EXPLANATIONS["W0917"] = """Runtime warning: an event or a split pushed live too late for its row.

A live signal or strategy uses an event (design 0023) at the first row that
ends at or after the time it became known. This one was pushed after `update`
had already run that row, or, for a strategy that reads `at_open`, after the
row had opened. It isn't dropped: it is applied at the next row, and that
row's end is its time from then on. `live.late_events` lists it and
`live.event_log` records it, so a backtest of the live log gives the same
results. A backtest of the original table sees the event on the row it belongs
to.

Push each event as soon as you have it, before the `update` of the row it
belongs to. If your source publishes with a delay, say so with `delay=` on the
event input, and the backtest will wait for it too.

A split (`live.event("actions", ...)`) pushed after the row it takes effect on
gives the same warning. The broker then splits on the next row, and
`live.log`'s `_split` says so; pass `_split=` on the split's own `update` to
split on its bar."""

EXPLANATIONS["W0919"] = """Runtime warning: `update` was called before its row had ended.

A row of a program with event inputs (design 0023) sees every event known by
the row's end: its start plus `bar=`, or the session's close. Live, the clock
said that the row hadn't ended yet when `update` was called. An event published
between the two is visible on that row in a backtest and wasn't live, so the
two can differ.

Call `update` once the bar has closed. For daily bars of a market with
sessions, declare `bar="session", calendar="XNYS"` (or your exchange), so that
a day ends at the market's close and not at midnight. The warning is given once
per live object."""

EXPLANATIONS["W0937"] = """Runtime warning: some rows go back in time.

Weir reads one instrument's rows from top to bottom. After a row that is
earlier than the one before it, an average or a signal can use data from its
own future. The warning gives the count and the first such row. Sort the data
by time before the backtest, for example with `data.sort_index(kind="stable")`,
which keeps rows with equal times in order. If the table holds several
instruments, sorting isn't enough: index it by time and instrument
(`weir explain W0939`).

Bars stamped in local time go back one hour when the clocks do. Use UTC times,
or an index with a time zone.

If the times never increase from row to row, the data is newest first, as some
vendors send it. A backtest refuses such data with a `ValueError`, when it has
more than two different times. `weir.check_data` reports it under this code. A
program with a `Time` input refuses any step back, and so does a panel.

An index of dates written as text is checked too, if they are all written like
2024-01-31 or 2024-01-31 09:30. A plain date column, or data without a pandas
index (Polars, Arrow, a dict), can't be checked: Weir doesn't know which column
is the time.

Any backtest makes this check, a signal's too, and so does a live `warmup`. It
warns once per backtest and never changes a result. Silence it with
`warnings.filterwarnings("ignore", message="W0937")`."""


EXPLANATIONS["W0938"] = """Runtime warning: a program for several instruments was given only one.

`cs_rank`, `cs_mean` and the other `cs_*` operators compare instruments at the
same time. With one instrument they compare it with itself, so its rank is
always 1. A strategy with `sleeves=n` gives each instrument its share of the
capital, `capital / n`, so with one instrument the rest is never used.

Usually the data holds several instruments, but as an ordinary table. Weir
takes several instruments as a pandas DataFrame indexed by time and instrument:
`data.set_index(["timestamp", "instrument"])`, with the names of your own
columns, or `data.set_index("instrument", append=True)` when the times are the
index already. If you meant to run one instrument, nothing is wrong.

Any backtest makes this check, a signal's too, and so does a live `warmup`. It
warns once per backtest, and once per live object. It never changes a result.
Silence it with `warnings.filterwarnings("ignore", message="W0938")`."""


EXPLANATIONS["W0939"] = """Runtime warning: a table with several instruments ran as one.

The data has a column named `instrument` with more than one value, and the
program doesn't read it. `reset_index()` and `read_csv` give such a table. Weir
ran its rows one after another as if they were one instrument, so an average
mixes their prices.

Index the table by time and instrument, and each instrument runs on its own:
`data.set_index(["timestamp", "instrument"])`, with the names of your own
columns, or `data.set_index("instrument", append=True)` when the times are the
index already. If the table really is one series, such as futures contracts
joined end to end with the contract's name beside each bar, nothing is wrong.

Any backtest makes this check, a signal's too, and so does a live `warmup`. It
warns once per backtest, and once per live object. It never changes a result.
Silence it with `warnings.filterwarnings("ignore", message="W0939")`."""


EXPLANATIONS["W0984"] = """Runtime warning: a panel that may be indexed by instrument, then time.

A panel's index is (time, instrument). The other way round, Weir reads each
instrument's id as a time and each date as an instrument, and the results mean
nothing. `pd.concat({10107: a, 14593: b})` gives such an index. Swap the levels
and sort: `data = data.swaplevel().sort_index()`. The dates must be timestamps:
`pd.to_datetime` makes them from text or from numbers such as 20240102.

The warning comes when whole numbers stand beside dates and the names of the
levels don't say which is which, or say what the values don't bear out. The
numbers could also count the bars, with futures named by their expiry. If that
is what you have, name the levels, for example
`data.index.names = ["t", "expiry"]`, and the warning goes away.

When it is certain, a backtest or a live `warmup` refuses the panel with a
`ValueError`: the first level can't be times (`"AAPL"`) and the second holds
dates, or the levels are named as instrument and time (`permno`, `date`).
`weir.check_data` reports that under this code, and checks the rest as if the
levels were swapped. A wide table with dates as columns is the same mistake:
transpose it with `.T`.

Any backtest makes this check, a signal's too, and so does a live `warmup`. It
warns once per backtest, and once per live object. The warning never changes a
result. Silence it with
`warnings.filterwarnings("ignore", message="W0984")`."""


EXPLANATIONS["W0983"] = """Runtime warning: times that Weir can't read as they are meant.

Weir reads a time given as a whole number as microseconds since 1970. Times in
seconds or milliseconds, or dates such as 20240101 or 202401010930, then all
fall in 1970. `year(t)` gives 1970, and a window of five days covers
everything. In an event or actions table it is worse: a `known_at` in 1970
makes every event known from the first bar. The warning names the unit the
numbers look like, and the dates Weir read. Convert the times first, with
`pd.to_datetime(t, unit="s")` or `unit="ms"`. For dates written as numbers, use
`pd.to_datetime(pd.Series(t).astype(str), format="%Y%m%d")`. Numbers given as
text are checked too, and so is the `known_at` of `live.event(...)`.

A strategy with sleeves or a portfolio that applies splits from `actions=` reads
the times of a panel's index. If they are in the wrong unit, it misses every
split, so it warns if the table has one of an instrument in the data.

It also warns when the index of a strategy's or portfolio's data holds dates
written as text, such as 2024-01-31 09:30. `stats()` then counts every bar as
one business day, which is far off for intraday, weekly and monthly bars, and
for daily bars that include weekends. It says nothing about ordinary daily bars.
Use `data.index = pd.to_datetime(data.index)` first.

Times counted from 0 are fine. The check is silent when the first is less than
a day from 0 in the unit it suspects, when it is one bar from 0 (whole seconds,
and no larger than the step to the next time), or when the last would be before
1990 in that unit. A `known_at` gets only the 1990 rule. A count that starts
higher can look the same. If yours does, nothing is wrong. Nanoseconds are too
large to be microseconds, so they are refused with an error that says so.

Any backtest makes this check, a signal's too, and so does a live `warmup`. It
warns once per backtest, and once per live object; but an event or actions
table warns at every `warmup` that is given it. It never changes a result.
Silence it with `warnings.filterwarnings("ignore", message="W0983")`."""


EXPLANATIONS["W0918"] = """Runtime warning: an event table that looks wrong.

Weir can't know whether a vendor's `known_at` is honest (design 0023, §3.6),
but it warns about the usual shapes of a wrong one:

- `known_at` before `period`: known before the period it describes ended,
  usually a vendor error or swapped columns.
- events for an instrument with no rows in the panel: they are never visible;
  check the labels.

A `known_at` whose times (two or more) are all at midnight was a W0918
warning until LUC-134; it is now refused with a `ValueError`. It usually means
dates read as 00:00, which makes a report after the close visible all day
before it came out. Declare `dates="end", tz="America/New_York"` (a date is
then the end of that local day), build the real times in pandas, or, for data
really published at midnight, `Events(..., real_midnights=True)`."""


EXPLANATIONS["W0921"] = """Runtime warning: groups of instruments too small for a cross-sectional op.

Four cases, the first two in one warning, each warned once per backtest with the number of groups and the
first timestamp:

* **Fewer members than `min_count`:** every instrument of the group gets NaN.
  `cs_bucket(x, k)` needs k instruments unless `min_count=` says otherwise,
  since fewer can't fill k buckets.
* **Too few members for a regression:** `cs_regression` needs one more
  instrument than it has exposures, or with `absorb=` as many as the exposures
  and the groups together. Every instrument of the group gets NaN.
* **`cs_winsorize` with nothing to clip:** a tail of `q` clips `floor(q * n)` of
  `n` values, which is none when `q * n` is below 1 (1% of 20 instruments). The
  values pass through unchanged.
* **A bucket that is often empty:** `weir.factor.quantile_report` warns when a
  bucket holds no instrument in more than 5% of the periods. Its mean return then
  covers the other periods only. Many equal values in the signal do this.

A few such groups at the start of the data are normal. Many mean that the
groups are too fine for the universe: use fewer buckets or a coarser `by=`, a
larger tail, or a lower `min_count=`. A live panel doesn't warn: it counts them in
`live.short_groups`."""

EXPLANATIONS["W0922"] = """Runtime warning: a cross-sectional regression with collinear exposures.

On some timestamps the exposures of `cs_regression` or `cs_residual` don't
determine their slopes: one is the same for every instrument of the group (to
about 1e-12 of its size, which is rounding), or (almost) a combination of the
others. Every instrument of the group gets NaN, rather than huge slopes fitted to
rounding errors. An infinite exposure is counted here too. The warning gives the
number of groups and the first timestamp, once per backtest; a live panel counts
them in `live.collinear`.

Typical causes are a market-wide series used as an exposure (`cs_mean(x)` is
one number for every instrument), an exposure constant within each `absorb=`
group, and a 0/1 exposure that is all 0 on some days."""

EXPLANATIONS["W0920"] = """Compile-time warning: a `weir.ta` definition found wrong.

Every indicator in `weir.ta` follows a named convention (TradingView's by
default), and its definition is frozen: its compiled program and outputs are
golden files that CI checks (design 0019, D10). A definition is never edited,
so a program's output can't change when Weir is upgraded, even through a
library function.

When a definition is found wrong, it keeps its name and its output, and the
corrected definition gets a new convention name (for example
`"tradingview-2"`). Every call that still uses the old one, by default or by
name, warns W0920 when the signal compiles, naming what differs and the
corrected convention. The default never moves: to switch, write the new name,
`ta.rsi(close, 14, convention="tradingview-2")`, and expect the outputs to
change where the definitions differ. The changelog records each fix."""


class WeirWarning(UserWarning):
    """A runtime warning from a backtest, e.g. W0901 (probably survivor-only data)."""


class EngineWarning(RuntimeWarning):
    """The Rust engine could not be loaded, so Weir runs on the Python reference
    engine. Not a `WeirWarning`: ignoring those doesn't hide it."""


def explain_error(code: str) -> str:
    from .pine.diagnostics import EXPLANATIONS as PINE  # the importer's P codes (design 0033, D16)
    return EXPLANATIONS.get(code.upper()) or PINE.get(code.upper(), f"no explanation for {code}")


# design 0037 (account rules): compile time W0236-W0239, runtime W0958-W0963
EXPLANATIONS["W0236"] = """Account rules without a calendar.

`AccountRules(calendar=...)` says what a trading day is (design 0037, D1): a
firm resets its daily loss limit and its trade count at the exchange's
session roll, not at midnight. For CME futures that is 17:00 Chicago time,
so Sunday evening already belongs to Monday: `calendar="CMES"` (with
`weir-signals[calendars]`) or `Calendar.session("America/Chicago", "17:00",
"16:00")`. For crypto, `calendar="24/7"` with `tz=` (days from midnight to
midnight in that zone). There is no default: a UTC default would be wrong for
every futures account. A calendar that can't be built is reported here too."""

EXPLANATIONS["W0237"] = """An account rule out of range, or a rule set with no rule.

Amounts (`DailyLoss`, `MaxDrawdown`, `target`, `max_contracts`) are positive
numbers in the account's currency. A daily loss limit at or above the
drawdown never acts first; a `lock_at` below the starting balance less the
drawdown can't be reached; `max_trades_per_day` and `min_days` are whole
numbers; `max_day_share` is a fraction above 0 and at most 1; `flat_by` is
`"HH:MM"` in the calendar's zone, inside its sessions, or
`before_close(duration)`; `trail`, `basis`, `on_pass` and `path` take the
values design 0037's §4 lists. A rule set needs at least one rule."""

EXPLANATIONS["W0238"] = """Account rules on several instruments.

Phase 1 of design 0037 evaluates one strategy on one instrument. Each sleeve
as its own evaluation is its phase 3; one evaluation
account across instruments needs the instruments to share one account inside
a bar, a later phase (D8). Drop `sleeves=` and run one instrument."""

EXPLANATIONS["W0239"] = """Account rules and the bar's length.

A day closes on the first bar whose end reaches the session's end, and the
flat-by rule flattens at the close of the last bar that ends by the flat-by
time (design 0037, D1 and D6): both need the bar's length, so a strategy with
account rules needs `bar=` (`bar="1h"`). With `flat_by=`, the bars must also
be shorter than the calendar's shortest session."""

EXPLANATIONS["W0958"] = """Runtime warning: the evaluation failed.

A drawdown (or a daily loss with `fails=True`) reached its threshold, so the
account was flattened and stopped for good (design 0037, D5). The warning
gives the verdict line of `res.evaluation`: the day, its trading date, the
rule and the bar. It is a warning so that a sweep over many settings can't
miss a failure."""

EXPLANATIONS["W0959"] = """Runtime warning: entries refused by the account rules.

An entry was refused while the day was paused by the daily loss limit, in
the flat-by window (from the bar that would end after the flat-by time to
the next session), or once the day's entries reached `max_trades_per_day`
(design 0037, D6). A market entry is refused at the close that decides it,
so live trading never sends it; an entry decided at the close of the day's
last bar is not refused, since the next bar starts a new day. A resting
entry is refused when it would have filled, and stays resting. Once the
evaluation has failed, or passed with `on_pass="stop"`, entries are not
counted. `rule_refused` marks the bars."""

EXPLANATIONS["W0960"] = """Runtime warning: entries cut by `max_contracts`.

An entry larger than `max_contracts` (in the strategy's own units, whatever
the sizing rule) was cut to it, toward zero, before margin's cut (design
0037, D6 and D7). It is never refused outright. `rule_cut` marks the
bars."""

EXPLANATIONS["W0961"] = """Runtime warning: bars the data can't order.

A bar gives its high and low but not which came first. Weir takes the one
nearer the open first, as TradingView does (design 0037, §3.4). On these bars
the other order would change whether an account rule is reached, for a
position held from the open or bought inside the bar by a limit or stop
entry (which fills at the same price in either order):
`rule_ambiguous` is 1 where Weir's path reaches a rule and the other order
doesn't, and 2 where Weir's path misses a breach the other order reaches:
there Weir says "survived" and the firm may say "failed". The warning counts
both, and the second kind apart. `AccountRules(path="worst")` takes, on each
bar, the order that reaches a rule if either does."""

EXPLANATIONS["W0962"] = """Runtime warning: a position flattened late by the flat-by rule.

The data had no bar ending at the flat-by time before this one (a gap), so
the position was still open on a bar that ends after it, and was flattened
at that bar's open (`flat_time`, design 0037, D6). `flat_gap` marks the
bars."""

EXPLANATIONS["W0963"] = """Runtime warning: the evaluation is still open.

The data ended before any rule decided the evaluation: no failure, and no
pass (design 0037, D10). `res.evaluation` says how far it got."""


# design 0038 (futures chains and rolls), phase 1: compile time W0240-W0241, runtime W0964-W0966, W0968, W0969;
# phase 3: W0243 (a chain that disagrees with the program's contract table);
# phase 2: W0242 (compile time) and W0967
EXPLANATIONS["W0240"] = """A raw futures price carried across rows.

A futures program (`futures=weir.futures.Futures(...)`, design 0038) reads the
bars of the contract it holds, and that contract changes at each roll: NQ's
next contract trades about 1% higher. On one row the raw `open`, `high`,
`low`, `close` and `volume` are real prices of one contract, so `close >
20000`, `close - open` and `close + (close - stop) * 1.5` are fine. A value
carried to a later row by `lag`, `diff`, a rolling or EMA indicator,
`cumsum`, `ffill`, `valuewhen`, a `scan`'s state, a timeframe accessor
(`day.last(close)`) or a `weir.ta` function (`ta.atr(high, low, close)`
compares a high with the previous close) can be the old contract's after a
roll: `stop = lag(low, 5)` would put a stop at a price of the contract no
longer held.

Carry the adjusted price instead, which has no jump at a roll, and convert at
the end: `as_traded(lag(adjusted(low), 5))` is the same level when no roll
happened in the window, and that level in today's contract when one did. It
needs an input `t: Time`.
What one row makes of its own prices can be carried: a comparison (`lag(close
< open, 5)`), a ratio (`(close - open) / open`) or a range (`high - low`),
which a roll changes by at most its factor, with no jump. For volume, use the
input `chain_volume`, the held and next contracts' volume together. Programs
without `futures=` are never checked."""

EXPLANATIONS["W0241"] = """A point value or tick that disagrees with the contract spec.

A futures program takes its point value and tick from the spec it trades
(design 0038, D6): `Futures(NQ)` is $20 a point on a 0.25 grid, `Futures(MNQ)`
$2 a point on the same grid. A `contracts(n, point_value=...)` or a
`Price(tick=...)` annotation that says otherwise would multiply every P&L by
the wrong number, or round prices to a grid the contract doesn't trade on.
Leave them out: `contracts(n)` and `Price` take the spec's, so
`with_futures(Futures(MNQ, ...))` runs the same rules on the other contract."""

EXPLANATIONS["W0242"] = """`roll_fill="spread"` without `roll_costs=`.

A futures strategy rolls its position at the next open after each roll
decision (design 0038, D5). With `roll_fill="legs"`, the default, that is two
fills, each paying the strategy's `costs` (commission per contract, slippage,
half spread). `roll_fill="spread"` fills both legs at the bar's opens and
charges one `roll_costs` for the pair, as a calendar-spread order does: CME
quotes the spread as one instrument, usually tighter than two legs. Bar data
doesn't carry the spread market's bid and ask, so Weir can't know that cost:
give it, `roll_costs=Costs(commission_per_unit=..., slippage_ticks=...)`, or
leave `roll_fill` out."""

EXPLANATIONS["W0243"] = """A futures chain whose contract table disagrees with the program's.

A futures program decides its rolls, its backstop and its expiries from its
own contract table (design 0038, D1), which is part of the program: its saved
file, its fingerprint and its live state carry it. `backtest(chain)` runs on
the chain's own table. A live program runs on the table `live(contracts=)`
gave it, or the spec's listing from 2000 to 2035 on its calendar, and a saved
file on the table `save(path, contracts=)` wrote. A chain fed to it
(`live.warmup(chain)`) must agree with that table: every contract of the chain
in it, with the same last trade and first notice. Otherwise the program would
hold, roll and expire other contracts than the chain's table says. Give the
program the chain's table, or build the chain on the program's."""

EXPLANATIONS["W0967"] = """Runtime warning: a futures position closed at expiry.

A position can't be held into its contract's deadline (its last trade, or its
first notice day). When the chain has no next contract to roll into, or a
roll's fill is still waiting for an open of both contracts (W0969), the broker
closes the position at the open of the last bar that ends by the deadline,
with exit reason `expiry` (design 0038, §3.3). From that bar until the chain
holds the next contract no entry fills: a market entry waiting for the open
is dropped, and a resting one waits. Without a next contract the strategy
can't enter again until a table with one is given. If the old contract has no
bar there, the close is at its last close. Holding to the final settlement
isn't modelled."""

EXPLANATIONS["W0964"] = """Runtime warning: a roll forced by the backstop.

Every roll rule has a backstop (design 0038, §3.3): if the rule hasn't fired
by the end of the session `exit_before` sessions (default 1) before the one
holding the contract's deadline (its last trade, or its first notice day),
the roll is decided at the last bar ending by then, and filled at the next
open. A volume or open-interest rule whose next contract never overtook the
held one rolls this way. When the held or the next contract has no positive
close at the backstop, the roll has no factor (a ratio of closes is
undefined): the adjusted series is NaN from its fill on, and the warning says
so. A strategy holding a position across such a roll is rolled with a factor
of 1: its average price, stop, target and waiting orders keep the old
contract's values against the new contract's prices, and the warning says so
too."""

EXPLANATIONS["W0965"] = """Runtime warning: open interest read from a column without publication times.

Exchanges publish a trading date's open interest the next morning, so a
vendor's column stamped with the trade date isn't known at that date's close
(design 0038, D2). `Roll.open_interest` reads each per-row value as known at
`published` (08:30 in the calendar's zone by default) on the next trading
date, so it rolls a session later than a naive read would. Give `Chain(...,
open_interest=table)` with `contract`, `known_at` and `open_interest` to use
real publication times."""

EXPLANATIONS["W0966"] = """Runtime warning: a roll decision deferred.

A roll's factor is the next contract's close over the held one's at the
decision bar (design 0038, §3.4), so the decision needs a positive close of
both. On a bar where either is missing or not positive, the decision waits
for the next bar that has both; the warning counts the bars waited. At the
backstop it no longer waits (W0964)."""

EXPLANATIONS["W0968"] = """Warning: a stitched series moves unusually near a known expiry or roll date.

`weir.futures.check_continuous(series, spec)` looks at a series you say is
stitched front-month futures data (such as Yahoo's `NQ=F`) for returns near
the spec's known expiries and roll dates that are large next to the series'
typical returns (design 0038, §5.2). A jump there is usually the price gap
between two contracts, which nobody could trade, and a backtest on the series
books it as a gain or a loss. It is a heuristic, and nothing calls it
automatically: load each contract's bars as a `weir.futures.Chain` instead."""

EXPLANATIONS["W0969"] = """Runtime warning: a roll's fill carried.

A roll decided at a bar's close fills at the first later bar where both the
held and the next contract have an open (design 0038, §3.2). On the bars in
between, the old contract is still the one held: its bars are the program's
inputs, the broker checks its stops and targets on them, and the roll stays
pending; live, the roll's legs are listed again on each of these bars. If the
wait reaches the old contract's deadline, the position is closed there
(W0967, reason `expiry`) and the chain moves on to the next contract."""


# design 0030 (labels), phase 1: compile time W0108-W0110, runtime W0981 and W0982 (the design's working codes for
# those two were W0942 and W0943, which design 0025 uses)
EXPLANATIONS["W0108"] = """Label leak: a value that must be known now is computed from a label.

A label looks ahead: `fwd_return(open, 5, skip=1)` is the return over the
next rows, known 6 rows later. In a `@weir.training_set` a label is a type of
its own, and everything computed from it is a label too. So it can't be a
feature, a signal's output, an order, a portfolio's weight, a filter
(`among=`), a clock (`on=`), or the width or side of a triple barrier. In a
pandas frame, where features and labels are columns side by side, one such
column trains the model on the answer.

`lag` is the way back: `lag(fwd, 6)` of a label known 6 rows later is the
past return, an ordinary value, and may be a feature. `lag(fwd, 5)` is still
known one row too late. A label computed across instruments (`cs_rank(fwd)`)
never becomes an ordinary value, because its rows count one instrument's
bars and it reads the others': rank a past return instead. Nor does a
triple-barrier label, which isn't computed by the engine that runs live."""

EXPLANATIONS["W0109"] = """A label whose horizon isn't a fixed number of rows.

Cross-validation drops the training rows whose labels overlap the test rows,
so it must know how many rows ahead each label looks. That number is fixed
when the training set is compiled: `lead(x, k)` takes a positive whole
number, and `triple_barrier` needs `max_bars=`. "The next event"
(`lead(eps.actual, 1)`) has no such number, and neither has a higher
timeframe's next bar, whose rows vary with gaps and sessions. A higher
timeframe can't aggregate a label either: its buckets are spans of time, and
a label's horizon counts rows. Look ahead on the base rows:
`lead(close, 5)`, `fwd_return(open, 5, skip=1)`."""

EXPLANATIONS["W0110"] = """A value that can't exist live is used where live needs it.

A training set's labels are known only after their horizon, so a training
set can't be saved, run live, warmed up, backtested, swept or called inside a
signal, and its labels (`ts.y`) can't be given to a program as data. Its
features can: `my_set.features` is an ordinary signal, the one to save and
to run live beside the model. `my_set.frame(data)` exports both, in separate
frames.

Predictions from k-fold cross-validation are refused as an event input for
the same reason: the models that made them were trained on later data. Use
`weir.ml.walk_forward_predict`, whose models are trained on the past alone."""

EXPLANATIONS["W0981"] = """Runtime warning: a splitter that leaks labels.

A 5-row label shares its prices with the labels of the rows around it. A
splitter that only looks at positions, such as scikit-learn's `KFold` and
`TimeSeriesSplit`, leaves rows in the training set whose labels overlap the
test rows, so the model is scored on answers it has partly seen. On a random
walk, shuffled k-fold reports about 75% accuracy where the truth is 50%
(design 0030, §10). The warning counts those training rows, fold by fold;
the run goes on. `weir.ml.PurgedKFold` and `weir.ml.PurgedWalkForward` drop
them, and work with scikit-learn through `.bind(ts)`."""

EXPLANATIONS["W0982"] = """Runtime warning: the embargo can't tell how far back a feature or label looks.

`PurgedKFold(embargo="auto")` drops the training rows after each test block
for as long as the features and the labels look back, which Weir reads from
their programs (a return divided by a trailing volatility looks back over it).
Some operators never forget: `ema`, `scan`, `cumsum`, the expanding
statistics, `ffill`, and what reads an event input. An `ema` counts for the
rows until a value's weight falls below 1%; the others count only what they
read on the row itself. The warning names the features and labels, and
the embargo used. Pass `embargo=` (`"30D"`, or 0 for none) to set it yourself."""
