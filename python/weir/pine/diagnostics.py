"""The importer's own codes (``P0xxx``, design 0033, D16): their long explanations, and reports that point at the
Pine source, drawn by Weir's own renderer.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import linecache
from dataclasses import dataclass, field

from ..diagnostics import Diagnostic, Loc, _use_color, render
from .lexer import Span


@dataclass
class PineDiagnostic:
    """One refusal (``severity`` "error") or warning, with where it is in the script."""
    code: str
    message: str
    span: Span | None = None
    label: str = ""
    help: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    severity: str = "error"
    _weir: str = ""                # Weir's own report, for an error in the file that was written

    @property
    def line(self) -> int | None:
        return self.span.line if self.span else None


WIDTH = 160             # characters of a script's line that a report shows
LONGEST = 600           # characters of one message


def _shown(text: str, limit: int = LONGEST) -> str:
    """Text that may hold some of the script's own: no control characters, which a terminal would act on."""
    text = "".join(c if c.isprintable() else "\ufffd" for c in text)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _window(text: str, s: Span) -> tuple[str, Span]:
    """A line as the report shows it, and the place in it: a very long one is cut around what the report is about."""
    end = s.end_col if s.end_line == s.line else len(text)
    if len(text) <= 2 * WIDTH:
        return text, s
    first = max(0, min(s.col - WIDTH // 4, len(text) - WIDTH))
    cut = ("..." if first else "") + text[first:first + WIDTH] + ("..." if first + WIDTH < len(text) else "")
    shift = first - (3 if first else 0)
    return cut, Span(s.line, s.col - shift, s.line, max(s.col - shift + 1, min(end - shift, len(cut))))


def render_pine(d: PineDiagnostic, lines: list[str], filename: str, color: bool | None = None) -> str:
    """The report, in the format of Weir's own, over the script's text (which may be no file)."""
    color = _use_color() if color is None else color
    s = d.span
    if s is not None and s.line <= len(lines):
        text, s = _window(lines[s.line - 1], s)
        lines = {s.line: "".join(c if c.isprintable() else "\ufffd" for c in text)}
    else:
        lines = {}
    loc = Loc(filename, s.line, s.end_line, s.col, s.end_col) if s else None
    before = linecache.cache.get(filename)
    shown = [lines.get(i + 1, "") + "\n" for i in range(s.line)] if lines else []
    linecache.cache[filename] = (0, None, shown, filename)
    try:
        text = render(Diagnostic(d.code, _shown(d.message), loc, _shown(d.label), [_shown(h) for h in d.help]), color)
    finally:
        if before is None:
            linecache.cache.pop(filename, None)
        else:
            linecache.cache[filename] = before
    if d.severity == "warning":
        text = text.replace(f"error[{d.code}]", f"warning[{d.code}]", 1)
    gutter = " " * len(str(s.line)) if s else " "
    return "\n".join([text, *(f"{gutter} = note: {_shown(n)}" for n in d.notes)])


EXPLANATIONS = {
    "P0001": """A Pine version the importer doesn't read.

The importer reads Pine v5 and v6. The version is the `//@version=` line at the
top of the script; a script without one is treated by TradingView as version 1.
To convert an older script, open it in TradingView's Pine Editor and use its
command that converts code to a newer version, check that it still behaves as
before, and import the result.""",
    "P0002": """The script isn't valid Pine.

The importer couldn't read the text at the place shown. Paste the whole script,
exactly as TradingView's Pine Editor holds it: blocks are indented by four
spaces (or a tab), and a line that continues the one before it is indented by a
number of spaces that isn't a multiple of four. A name that is used before it is
declared, or declared twice in one block, is reported here too.""",
    "P0003": """Not a strategy.

The importer translates strategies: scripts that call `strategy(...)` and place
orders. An indicator (`indicator(...)`) has no trades, and a library has no
output of its own.""",
    "P0005": """A web address instead of a file.

The importer never downloads anything. Open the script's page, copy its source
from the Pine Editor, save it in a file and give that file, or pass `-` and
paste the source on standard input.""",
    "P0101": """Arrays, matrices, maps, objects and drawings that reach an order.

A Weir program keeps a fixed amount of state, so that it does the same work on
every live tick. Pine's arrays, matrices, maps, user-defined types and methods
have no such bound, and Weir has nothing to translate them to. The same goes
for a value read back from a label, a line, a box or a table. Drawing code that
no order depends on is simply left out.""",
    "P0102": """A history reference Weir can't follow.

`x[n]` needs a constant `n` (a number, an input or a loop variable), because
Weir fixes the length of every buffer when a strategy compiles. A variable that
is computed from its own earlier values is also refused where the script reads
more than a few bars of it, or an indicator of it, inside that same
computation: that history doesn't exist yet when the computation runs.""",
    "P0103": """A loop or a `switch` the importer can't unroll.

A `for` loop translates when its bounds are numbers or inputs, and it neither
places orders, breaks early nor changes a variable that lives from bar to bar.
`while`, `for ... in` and `switch` don't translate. Write a `switch` as
`if` / `else if`, and a loop over a variable range with a fixed range and a
condition inside.""",
    "P0104": """A built-in the importer has no translation for.

The importer maps each Pine built-in to one Weir function with the same
definition. This one has none: `weir.ta` doesn't have it yet, or its
definition isn't settled. Nothing similar is put in its place, because the
trades would differ without a word. Where a built-in is a short formula, writing
that formula out in the script usually translates.""",
    "P0105": """Text or a colour that decides an order.

Strings and colours are fine in display code and as order names. A string input
that only picks a branch is fixed at its default, and the branch is translated.
Any other text that an order depends on has no Weir form. That includes facts
about the chart, such as `syminfo.type` or `timeframe.period`: the file is
meant to run on any chart.""",
    "P0106": """A function the importer can't write out in place.

A user function is copied into each place that calls it. That isn't possible
for a function that calls itself, keeps a `var` of its own, places orders, or is
defined more than once with other arguments, nor for a script that becomes too large when its functions and
variables are written out (5,000 statements or lines, or 20,000 parts in one
calculation).""",
    "P0107": """An imported library.

`import` brings in code from another published script. The importer doesn't
fetch it. Copy the functions you need into the script, if the library's licence
allows it.""",
    "P0108": """Values in different units are compared or combined.

Pine compares or adds any two numbers. Weir gives every value a unit and
refuses to compare a price with a volume, or to add a price to an RSI, because
such a formula is usually a mistake: it changes meaning when the price level
does. If the script means it, divide one side by a price or a volume first, so
that both sides have the same unit.""",
    "P0109": """An operation Weir doesn't have, or has with another meaning.

Some examples: `%`, whose sign rule for negative numbers differs between Pine
and Weir; `math.round`, which rounds halves differently; arithmetic on `time`
or `bar_index`; a number used as a condition; a condition tested with `na()`; a
division of two whole numbers in v5, which drops the fraction; an average over
a value that is `na` on some bars, which Pine leaves out of the window. A
division counts as such a value unless its divisor can't be 0: a price, an
average of prices (the middle of `ta.bb` too), something at least 0 with a
number above 0 added (`high - low + 0.01`), or one that the script checks.
Write `b == 0 ? 0 : a / b`, or the same as an `if` with an `else`, in the
script on TradingView too, so that both compute the same. An average of
`ta.stoch` or `ta.cci` is translated with a warning: they are `na` only while
every value in their window is equal.
A close match would give different trades on some bars, so the importer refuses
instead.""",
    "P0110": """A calculation with history that Pine runs only on some bars.

Pine runs a built-in only on the bars where the code around it runs. Inside an
`if`, a branch of `?:`, or the right-hand side of `and` or `or` in v6,
`ta.sma(close, 20)` averages the last 20 bars on which that code ran, not the
last 20 bars. Weir's operators run on every bar, so a translation would compute
a different average and silently make different trades. The same holds for a
calculation inside a loop, whose passes all share one history.

Move the call to its own line above the condition. That changes what the script
computes on TradingView too, so test it there again.""",
    "P0201": """A higher timeframe read before its bar has closed.

`request.security(..., lookahead=barmerge.lookahead_on)` without `[1]` gives a
chart bar the final value of a higher bar that is still open: in a backtest,
the day's close at its first minute. In Weir this is W0101, reading the future.
The form that doesn't look ahead asks for the last completed bar:
`request.security(syminfo.tickerid, "D", close[1], lookahead=barmerge.lookahead_on)`.""",
    "P0202": """`calc_on_order_fills`: a script run again inside the bar.

With this setting TradingView runs the script again right after a fill, with
the whole bar's high, low and close already known. In a backtest an order can
then act on prices that came later (Weir's W0101). Turn the setting off on
TradingView, look at the backtest you get, and import that script.""",
    "P0203": """`process_orders_on_close`: a fill at the price that decided it.

With this setting an order decided from a bar's close also fills at that close.
Live, the close is known only once it is too late to trade at it (Weir's
W0106). Turn the setting off on TradingView: orders then fill at the next
bar's open, as Weir's do.""",
    "P0204": """An order that knows where the data ends.

`barstate.islast`, `last_bar_index` and `last_bar_time` describe the end of the
chart. An order that depends on them uses something no bar knows when it
closes (Weir's W0105). To close the last trade of a backtest, look at the open
trade in the results instead.""",
    "P0205": """The clock on the wall.

`timenow` is the time at which the script runs, not the time of the bar. A
backtest that reads it gives another result each time it runs.""",
    "P0206": """Prices that never traded.

Heikin-Ashi, Renko, line break, Kagi and point-and-figure bars are computed
from the real ones. Orders filled at such prices get prices nobody could have
traded at. Compute the signal from the chart's own prices.""",
    "P0301": """A rule that looks at the strategy's own position.

The importer translates four forms, which Weir's broker carries out itself:

- a flat guard on an entry: `strategy.position_size == 0`;
- an in-position guard on an exit: `strategy.position_size != 0`, or `> 0`
  when the script only buys;
- the position's side: `strategy.position_size > 0 ? 1 : -1`;
- a stop or limit relative to the entry price:
  `strategy.position_avg_price * (1 - r)`, or `* (1 - side * r)` for both sides,
  with `not na(r)` as a guard.

Anything else computed from the position is refused, with everything that
depends on it: a counter of bars in the trade, a flag for "just filled", a stop
moved to the entry price, the strategy's equity or its closed trades. In Weir,
rules can read the open trade through a `trade: Trade` parameter
(`trade.bars`, `trade.filled`, `trade.entry_price`): write such a rule by hand.
Nothing gives them the strategy's equity or its closed trades.""",
    "P0302": """A broker setting that the importer doesn't translate.

It translates strategies that hold one entry at a time. `pyramiding` above 0,
`close_entries_rule = "ANY"` and `backtest_fill_limits_assumption` ask for
something else. To add to a trade in Weir, write it by hand with
`Orders(pyramiding=)`. A size in money or in percent of the equity isn't
translated either on a market whose point is worth more than 1
(`--point-value`): set a number of contracts.""",
    "P0303": """A partial exit.

`qty` or `qty_percent` on `strategy.exit` or `strategy.close` closes a part of
the position. The importer translates orders that close all of it. In Weir,
write a partial exit by hand with `exit=part(...)` or
`target=[leg(...), leg(...)]`.""",
    "P0304": """A trailing stop that moves inside the bar.

TradingView's `trail_price`, `trail_points` and `trail_offset` move the stop
along the path the price is assumed to take inside each bar. Weir's `trail()`
moves its stop only when a bar closes: it is a different order, with different
trades, so the importer doesn't put it in its place. If a stop that moves at
each close is what you want, write it with `trail()` in Weir.""",
    "P0305": """An order the importer doesn't translate.

These are stop entries (`strategy.entry(..., stop=)`), `strategy.order`,
`strategy.cancel` and `strategy.cancel_all`, a quantity given on an order
(`qty=`), `oca_name` and `oca_type`, and `strategy.risk.*`.""",
    "P0306": """An exit at a distance in ticks.

`profit=` and `loss=` on `strategy.exit` count ticks from the entry price. The
importer translates levels given as prices (`stop=`, `limit=`), and levels that
are a fraction of the entry price
(`strategy.position_avg_price * (1 - 0.02)`).""",
    "P0307": """Orders in a shape the importer doesn't recognise.

What it translates:

- Market entries on one side; or on both sides, either all of them only while
  flat (`strategy.position_size == 0`) or none of them, in which case an
  opposite entry reverses the position.
- Limit entries under one name, without a flat guard.
- `strategy.exit` in the same block as its `strategy.entry`, under a flat
  guard, with levels from that bar: they stay fixed for the trade.
- `strategy.exit` on every bar in the position, with levels relative to
  `strategy.position_avg_price`: they follow the script from bar to bar.
- `strategy.close` in a script that trades one side, and `strategy.close_all`.

Other shapes act differently on TradingView, and the importer doesn't translate
them. Some can be written by hand in Weir, such as several exits, each for a
part of the position, with `target=[leg(...), leg(...)]`.""",
    "P0401": """Another symbol's data.

`request.security` for another symbol needs that symbol's bars, and a rule for
when each of them was known. The importer translates requests for the chart's
own symbol (`syminfo.tickerid`).""",
    "P0402": """Data from inside the bar.

`request.security_lower_tf` reads bars shorter than the chart's. They aren't in
the data the strategy runs on. Run the strategy on the shorter bars instead.""",
    "P0403": """A request for other data.

`request.financial`, `request.dividends`, `request.splits`, `request.earnings`,
`request.economic`, `request.seed` and the like read data that is on
TradingView's servers and not in the chart's bars. A form of `request.security`
the importer doesn't recognise is reported here too.""",
    "P0404": """A timeframe Weir can't build from the chart's bars.

Weir builds timeframes that divide a day evenly, days, weeks and calendar
months, from bars shorter than them (Weir's W0212). Periods of several days,
weeks or months need a starting point that the script doesn't give.""",
    "P0501": """A fact about the market that the script doesn't say.

A script reads some facts from TradingView's chart: the size of a tick, the
value of a point, the exchange's time zone, the length of a bar, the exchange's
calendar. The importer doesn't guess them. Give each on the command line; the
report names the option.""",
    "P0901": """No longer raised: a value that is `na` inside a calculation that carries state.

The importer follows Pine here: a variable that is set to `na` holds `na` until
it is next set.""",
    "P0902": """A limit on the dates the script trades was left out.

A condition such as `time >= timestamp(2020, 1, 1)`, or `bar_index > 200`, says
which part of the chart to trade. In Weir that is the data you run the strategy
on, so the condition is dropped from the entries and its bounds are reported.
Give the strategy data from those dates, with enough bars before them for its
indicators to warm up.""",
    "P0903": """A setting that has no effect in Weir.

Margin, the account's currency and the risk-free rate are not translated.
TradingView closes part of a position when its margin runs out, which can give
extra rows in its list of trades. In v6 this matters even when the script sets
no margin. The default is 100%, so an order for the whole account can be cut or
refused, where Weir places it.""",
    "P0904": """An input was fixed at its default.

The input chooses which code runs (a switch, or the name of a moving average).
The importer translated the choice its default makes, and the output has no
argument for it. To get another version, change the default in the script and
import it again. An input is fixed too if some value it can be given would
bring `na` into an average, such as 0 for a divisor: give it a `minval` that
rules this out, and it stays an argument.""",
    "P0905": """A buy and a sell can come on the same bar.

The script's long and short conditions aren't exclusive. When both hold on one
bar, TradingView fills both orders at the next open, which leaves a trade of no
length. Weir takes the one that comes later in the script.""",
    "P0921": """A higher timeframe that moved while its bar was open.

On TradingView's real-time bars, `request.security` returns the value of the
higher bar that is still developing; in its backtest, the value of the last
completed one. The Weir strategy uses completed bars in both.
Unverified against TradingView: the bar on which a completed value first shows follows Pine's
documentation.""",
    "P0922": """A script that behaved differently in real time.

`calc_on_every_tick`, `varip` and `barstate.isrealtime`, `isnew`, `isconfirmed`
and `ishistory` make a script do something on real-time bars that its backtest
doesn't. On TradingView this script behaved differently on real-time bars than
in its backtest. The Weir strategy behaves the same in both: as the backtest
did.""",
    "P0923": """The bar magnifier.

With `use_bar_magnifier`, TradingView looks at shorter bars to see whether the
stop or the limit was reached first. Weir assumes a path inside the bar: from
the open to the nearer extreme, then to the other. Trades can differ on bars
that touch both levels.""",
}
REALTIME = ("On TradingView this script behaved differently on real-time bars than in its backtest. The Weir strategy "
            "behaves the same in both: as the backtest did.")
