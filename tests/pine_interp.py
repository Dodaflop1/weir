"""A slow, direct interpreter of a subset of Pine Script v5/v6 strategies: the reference for the Pine importer.

It runs the parsed script once per bar, top to bottom, with Pine's ``na`` rules, ``var`` persistence and history
buffers, and fills the script's orders with a small broker written from TradingView's rules. It shares the lexer and
the parser with the translator and nothing else (design 0033, section 9.2), and nothing at all with Weir's order layer.

Values are Python numbers, ``True``/``False``, strings, tuples, ``NA`` (a float NaN, for every type) and ``DISPLAY``
(whatever a drawing or string function returns). Each built-in with history is a live one-indicator Weir signal, one
instance per call site, so that its floats are the ones a translated script computes.

Anything outside the subset raises ``NotImplementedError``.
"""

import functools
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import weir  # noqa: E402
from weir import Ratio, signal, ta  # noqa: E402
from weir.pine import parser as P  # noqa: E402

NA = float("nan")
DISPLAY = type("Display", (), {"__repr__": lambda self: "DISPLAY"})()
ENGINE = "python"
MAX_TURNS = 100_000  # of a `while` loop, on one bar


def is_na(x) -> bool:
    return isinstance(x, float) and x != x


def unsupported(what: str, node=None):
    where = f" (line {node.span.line}, column {node.span.col})" if node is not None else ""
    raise NotImplementedError(f"{what}{where}")


# --- values ---------------------------------------------------------------------
def truth(x) -> bool:
    """A value read as a condition: na is false."""
    if x is DISPLAY or isinstance(x, (str, tuple)):
        unsupported(f"{x!r} as a condition")
    return not is_na(x) and bool(x)


def divide(a, b):
    """IEEE division: infinity or na where Python raises."""
    a, b = float(a), float(b)
    if b != 0.0:
        return a / b
    return NA if a == 0.0 or a != a else math.copysign(math.inf, a) * math.copysign(1.0, b)


def remainder(a, b):
    """The sign is the left side's, as the quotient is truncated."""
    if is_na(a) or is_na(b) or b == 0 or math.isinf(a):
        return NA
    r = math.fmod(a, b)
    return int(r) if isinstance(a, int) and isinstance(b, int) else r


def arithmetic(op, a, b):
    if op == "+" and isinstance(a, str) and isinstance(b, str):
        return a + b
    if a is DISPLAY or b is DISPLAY:
        return DISPLAY if op == "+" else unsupported(f"`{op}` on a display value")
    if isinstance(a, (str, tuple)) or isinstance(b, (str, tuple)):
        unsupported(f"`{op}` on {a!r} and {b!r}")
    if op in "+-*":
        c = a + b if op == "+" else a - b if op == "-" else a * b
        return float(c) if isinstance(c, int) and abs(c) > 1 << 53 else c      # one variable squared bar after bar
    return divide(a, b) if op == "/" else remainder(a, b)


COMPARE = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b, ">": lambda a, b: a > b,
           "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def compare(op, a, b) -> bool:
    if a is DISPLAY or b is DISPLAY or isinstance(a, tuple) or isinstance(b, tuple):
        unsupported(f"`{op}` on {a!r} and {b!r}")
    return not is_na(a) and not is_na(b) and COMPARE[op](a, b)


# --- functions without history -----------------------------------------------------
def spread(f):
    """``f`` over its arguments, na when any of them is."""
    return lambda *xs: NA if any(is_na(x) for x in xs) else f(*xs)


def whole(f):
    return spread(lambda x: x if math.isinf(x) else int(f(x)))


def power(x, k):
    try:
        return math.pow(x, k)
    except OverflowError:
        return -math.inf if x < 0 and math.fmod(k, 2) else math.inf
    except ValueError:
        return divide(1.0, x if math.fmod(k, 2) else abs(x)) if x == 0 else NA


def exponential(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def half_up(x):
    """To the nearest integer, a tie towards plus infinity."""
    if math.isinf(x):
        return x
    low = math.floor(x)
    return low + 1 if x - low >= 0.5 else low


MATH = {
    "math.max": (None, spread(lambda *xs: max(xs))),
    "math.min": (None, spread(lambda *xs: min(xs))),
    "math.avg": (None, spread(lambda *xs: divide(sum(xs), len(xs)))),
    "math.abs": (("number",), spread(abs)),
    "math.log": (("number",), spread(lambda x: math.log(x) if x > 0 else -math.inf if x == 0 else NA)),
    "math.exp": (("number",), spread(exponential)),
    "math.sqrt": (("number",), spread(lambda x: math.sqrt(x) if x >= 0 else NA)),
    "math.sign": (("number",), spread(lambda x: (x > 0) - (x < 0))),
    "math.pow": (("base", "exponent"), spread(power)),
    "math.floor": (("number",), whole(math.floor)),
    "math.ceil": (("number",), whole(math.ceil)),
    "math.round": (("number", "precision"),
                   spread(lambda x, p=None: half_up(x) if p is None else half_up(x * 10.0 ** p) / 10.0 ** p)),
    "int": (("x",), whole(math.trunc)),
    "float": (("x",), spread(float)),
}


# --- built-ins with history, computed by Weir --------------------------------------
@dataclass(frozen=True)
class Indicator:
    """``args`` are Pine's, in order; those in ``PARAMS`` are fixed for the site, the others are fed on each run after
    the chart series in ``chart``."""
    args: tuple
    build: object
    chart: tuple = ()
    defaults: dict = field(default_factory=dict)


HLC = ("high", "low", "close")
PARAMS = {"length": int, "fastlen": int, "slowlen": int, "siglen": int, "diLength": int, "adxSmoothing": int,
          "mult": float, "percentage": float, "biased": bool, "useTrueRange": bool, "handle_na": bool}
ONE = {"length": 1}
INDICATORS = {
    "ta.sma": Indicator(("source", "length"), lambda x, n: ta.sma(x, n)),
    "ta.ema": Indicator(("source", "length"), lambda x, n: ta.ema(x, n)),
    "ta.rma": Indicator(("source", "length"), lambda x, n: ta.rma(x, n)),
    "ta.wma": Indicator(("source", "length"), lambda x, n: ta.wma(x, n)),
    "ta.rsi": Indicator(("source", "length"), lambda x, n: ta.rsi(x, n)),
    "ta.cci": Indicator(("source", "length"), lambda x, n: ta.cci(x, n)),
    "ta.stdev": Indicator(("source", "length", "biased"), lambda x, n, b: ta.stdev(x, n, b), (), {"biased": True}),
    "ta.bb": Indicator(("series", "length", "mult"), lambda x, n, m: ta.bb(x, n, m)),
    "ta.macd": Indicator(("source", "fastlen", "slowlen", "siglen"), lambda x, f, s, g: ta.macd(x, f, s, g)),
    "ta.stoch": Indicator(("source", "high", "low", "length"), lambda x, h, l, n: ta.stoch(x, h, l, n)),
    "ta.percentile_nearest_rank": Indicator(("source", "length", "percentage"),
                                            lambda x, n, p: ta.percentile_nearest_rank(x, n, p)),
    "ta.atr": Indicator(("length",), lambda h, l, c, n: ta.atr(h, l, c, n), HLC),
    "ta.tr": Indicator(("handle_na",), lambda h, l, c, b: ta.tr(h, l, c, b), HLC, {"handle_na": False}),
    "ta.dmi": Indicator(("diLength", "adxSmoothing"), lambda h, l, c, n, m: ta.dmi(h, l, c, n, m), HLC),
    "ta.kc": Indicator(("series", "length", "mult", "useTrueRange"),
                       lambda h, l, c, x, n, m, r: ta.kc(h, l, c, n, m, r, series=x), HLC, {"useTrueRange": True}),
    "ta.highest": Indicator(("source", "length"), lambda x, n: weir.rolling_max(x, n)),
    "ta.lowest": Indicator(("source", "length"), lambda x, n: weir.rolling_min(x, n)),
    "ta.change": Indicator(("source", "length"), lambda x, n: weir.diff(x, n), (), ONE),
    "ta.mom": Indicator(("source", "length"), lambda x, n: weir.diff(x, n)),
    "ta.roc": Indicator(("source", "length"), lambda x, n: 100.0 * weir.diff(x, n) / weir.lag(x, n)),
    "ta.cum": Indicator(("source",), lambda x: weir.cumsum(x)),
    "ta.dev": Indicator(("source", "length"), lambda x, n: weir.rolling_meandev(x, n)),
    "math.sum": Indicator(("source", "length"), lambda x, n: weir.rolling_sum(x, n)),
}
LATCHES = {"ta.crossover": ("source1", "source2"), "ta.crossunder": ("source1", "source2"),
           "ta.cross": ("source1", "source2"), "ta.barssince": ("condition",),
           "ta.valuewhen": ("condition", "source", "occurrence"), "fixnan": ("source",)}


@functools.lru_cache(maxsize=None)
def compiled(name: str, params: tuple):
    """The one-indicator signal of a function and its fixed parameters; all its inputs are plain ratios."""
    ind = INDICATORS[name]
    count = len(ind.chart) + sum(a not in PARAMS for a in ind.args)

    def build(*series):
        out = ind.build(*series, *params)
        return out._asdict() if isinstance(out, tuple) else out

    if count == 1:
        def f(a: Ratio): return build(a)
    elif count == 3:
        def f(a: Ratio, b: Ratio, c: Ratio): return build(a, b, c)
    else:
        def f(a: Ratio, b: Ratio, c: Ratio, d: Ratio): return build(a, b, c, d)
    return signal(f)


def parameter(name, value):
    kind = PARAMS[name]
    if kind is bool:
        return truth(value)
    if isinstance(value, (bool, str)) or value is DISPLAY or is_na(value) or (kind is int and value != int(value)):
        unsupported(f"`{name}` = {value!r}")
    return kind(value)


class IndicatorSite:
    """One call site's instance: steps once each time the site runs."""

    def __init__(self, name):
        self.name, self.params, self.live = name, None, None

    def step(self, series, params):
        if self.live is None:
            self.params, self.live = params, compiled(self.name, params).live(engine=ENGINE)
        if params != self.params:
            unsupported(f"`{self.name}` with a length that changes from {self.params} to {params}")
        out = self.live.update(*(float(x) for x in series))
        return tuple(out.values()) if isinstance(out, dict) else float(out)


class LatchSite:
    """The functions written out from the manual."""

    def __init__(self, name):
        self.name, self.prev, self.since, self.held = name, (NA, NA), NA, []

    def step(self, *args):
        if self.name == "ta.barssince":
            self.since = 0 if truth(args[0]) else self.since + 1  # na + 1 is na
            return self.since
        if self.name == "ta.valuewhen":
            cond, source, k = args
            if truth(cond):
                self.held.append(source)
            return self.held[-1 - k] if k < len(self.held) else NA
        if self.name == "fixnan":
            if not is_na(args[0]):
                self.held = [args[0]]
            return self.held[0] if self.held else NA
        (a, b), (pa, pb), self.prev = args, self.prev, args
        over = compare(">", a, b) and compare("<=", pa, pb)
        under = compare("<", a, b) and compare(">=", pa, pb)
        return {"ta.crossover": over, "ta.crossunder": under, "ta.cross": over or under}[self.name]


# --- the broker -------------------------------------------------------------------
@dataclass
class Entry:
    id: str
    side: int
    bar: int
    limit: float = NA


@dataclass
class Position:
    id: str
    side: int
    bar: int
    price: float


@dataclass
class Bracket:
    """One ``strategy.exit``: a stop and a target, either of which may be na (not placed)."""
    id: str
    from_entry: str | None
    stop: float
    limit: float


def first_touch(path, levels):
    """The first of ``levels`` (reason, price, from_above) that the price reaches on its way along ``path``, as
    (segment, fill price, reason), or None. A level already passed at the start fills at the start's price."""
    def reached(level, price):
        return price <= level[1] if level[2] else price >= level[1]

    for level in levels:
        if reached(level, path[0]):
            return 0, path[0], level[0]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        crossed = [x for x in levels if reached(x, b)]
        if crossed:
            nearest = min(crossed, key=lambda x: abs(x[1] - a))
            return i, nearest[1], nearest[0]
    return None


class Broker:
    """One position of size 1. The script's calls at a bar's close only record orders; ``bar`` fills them on the
    next bar with prices."""

    def __init__(self):
        self.trades: list[tuple] = []
        self.position: Position | None = None
        self.market: Entry | None = None
        self.resting: Entry | None = None
        self.bracket: Bracket | None = None  # on the open position
        self.waiting: dict[str, Bracket] = {}  # for an entry that has not filled, by exit id
        self.closing = self.closing_now = False
        self.now = -1

    # the script's calls
    def entry(self, id, side, limit):
        if not is_na(limit):
            self.resting = Entry(id, side, self.now, limit)
            if self.market and self.market.id == id:
                self.market = None
        elif self.position and self.position.side == side:  # ignored, but still the bar's last word
            if self.market and self.market.bar == self.now:
                self.market = None
        else:
            self.market = Entry(id, side, self.now)
            if self.resting and self.resting.id == id:
                self.resting = None

    def exit(self, id, from_entry, stop, limit):
        if is_na(stop) and is_na(limit):
            return
        order, pos = Bracket(id, from_entry or None, stop, limit), self.position
        if pos and order.from_entry in (None, pos.id):
            if self.bracket and self.bracket.id != id:
                unsupported(f"two exits, `{self.bracket.id}` and `{id}`, on one position")
            self.bracket = order
        if self.market and order.from_entry in (None, self.market.id):
            self.waiting[id] = order
        elif self.resting and order.from_entry in (None, self.resting.id) and (
                pos is None or order.from_entry not in (None, pos.id)):
            self.waiting[id] = order

    def close(self, id, immediately):
        """``id`` None closes whatever is open."""
        if self.position and id in (None, self.position.id):
            self.closing, self.closing_now = self.closing or not immediately, self.closing_now or immediately

    # fills
    def _open(self, t, order, price):
        self.position = Position(order.id, order.side, t, price)
        mine = [b for b in self.waiting.values() if b.from_entry in (None, order.id)]
        if len(mine) > 1:
            unsupported(f"two exits, `{mine[0].id}` and `{mine[1].id}`, on one position")
        self.bracket = mine[0] if mine else None
        for b in mine:
            del self.waiting[b.id]

    def _close(self, t, price, reason):
        p = self.position
        self.trades.append((p.bar, p.side, p.price, t, price, reason))
        self.position = self.bracket = None
        self.closing = self.closing_now = False

    def bar(self, t, o, h, l, c):
        """The fills of one bar, from the orders made up to the previous bar's close."""
        self.now = t
        if any(is_na(x) for x in (o, h, l, c)):
            return
        path = [o, h, l, c] if h - o < o - l else [o, l, h, c]
        if self.market:
            order, self.market = self.market, None
            if self.position:
                self._close(t, o, "reverse")
            self._open(t, order, o)
        elif self.position and self.closing:
            return self._close(t, o, "exit")
        elif self.position is None:
            if self.resting is None:
                return
            order = self.resting
            hit = first_touch(path, [("entry", order.limit, order.side > 0)])
            if hit is None:
                return
            self.resting = None
            path = [hit[1], *path[hit[0] + 1:]]
            self._open(t, order, hit[1])
        side, levels = self.position.side, []
        if self.bracket and not is_na(self.bracket.stop):
            levels.append(("stop", self.bracket.stop, side > 0))
        if self.bracket and not is_na(self.bracket.limit):
            levels.append(("target", self.bracket.limit, side < 0))
        if self.resting and self.resting.side != side:
            levels.append(("entry", self.resting.limit, side < 0))
        hit = first_touch(path, levels)
        if hit and hit[2] == "entry":
            unsupported(f"the limit entry `{self.resting.id}` reached on bar {t} while the opposite position is open")
        if hit:
            self._close(t, hit[1], hit[2])

    def after_script(self, t, prices):
        if self.closing_now and self.position:
            if any(is_na(x) for x in prices):
                self.closing, self.closing_now = True, False
            else:
                self._close(t, prices[3], "close")
        pending = [e.id for e in (self.market, self.resting) if e]
        self.waiting = {k: b for k, b in self.waiting.items() if pending and b.from_entry in (None, *pending)}


# --- the script's names ------------------------------------------------------------
DISPLAY_CALLS = {"plot", "plotshape", "plotchar", "plotarrow", "plotcandle", "plotbar", "bgcolor", "barcolor", "fill",
                 "hline", "alert", "alertcondition", "color", "label", "line", "box", "table"}
DISPLAY_SPACES = ("label", "line", "box", "table", "color", "log", "str", "linefill")
DISPLAY_CONSTANTS = (*DISPLAY_SPACES, "shape", "location", "size", "position", "plot", "display", "format", "hline",
                     "text", "extend", "xloc", "yloc", "alert", "font")
ORDER_ARGS = {"strategy.entry": ("id", "direction", "qty", "limit", "stop"),
              "strategy.exit": ("id", "from_entry", "qty", "qty_percent", "profit", "limit", "loss", "stop"),
              "strategy.close": ("id",), "strategy.close_all": ()}
ORDER_READ = {"strategy.entry": {"id", "direction", "limit", "when"},
              "strategy.exit": {"id", "from_entry", "limit", "stop", "when"},
              "strategy.close": {"id", "immediately", "when"}, "strategy.close_all": {"immediately", "when"}}
ORDER_IGNORED = {"comment", "alert_message", "disable_alert", "comment_profit", "comment_loss", "alert_profit",
                 "alert_loss"}
INPUTS = {"input", "input.int", "input.float", "input.bool", "input.source", "input.string", "input.color",
          "input.price", "input.text_area", "input.timeframe", "input.session", "input.symbol"}
CONSTANTS = {"na": NA, "strategy.long": 1, "strategy.short": -1, "math.pi": math.pi, "math.e": math.e,
             "barstate.isconfirmed": True, "barstate.ishistory": True, "barstate.isnew": True,
             "barstate.isrealtime": False}


def is_display(name: str) -> bool:
    return name in DISPLAY_CALLS or name.partition(".")[0] in DISPLAY_SPACES and "." in name


def bind(call, names, required=0) -> dict:
    """A call's argument nodes by Pine's parameter names."""
    if len(call.args) > len(names):
        unsupported(f"`{call.func.id}` with {len(call.args)} positional arguments", call)
    out = {**dict(zip(names, call.args)), **call.kwargs}
    missing = [n for n in names[:required] if n not in out]
    if missing or len(out) < len(call.args) + len(call.kwargs):
        unsupported(f"the arguments of `{call.func.id}`", call)
    return out


def order_args(call) -> dict:
    name = call.func.id
    got = {k: v for k, v in bind(call, ORDER_ARGS[name]).items() if k not in ORDER_IGNORED}
    if extra := set(got) - ORDER_READ[name]:
        unsupported(f"`{name}({', '.join(sorted(extra))}=)`", call)
    return got


def indicator_args(call) -> dict:
    """The argument nodes of a function of ``INDICATORS``; ``source`` is missing from ``ta.highest(n)``."""
    name = call.func.id
    ind = INDICATORS[name]
    if name in ("ta.highest", "ta.lowest") and len(call.args) + len(call.kwargs) == 1 and "source" not in call.kwargs:
        return bind(call, ("length",))
    got = bind(call, ind.args)
    if set(got) | set(ind.defaults) != set(ind.args):
        unsupported(f"the arguments of `{name}`", call)
    return got


def blocks(node) -> list:
    """The blocks directly inside a structure."""
    if isinstance(node, P.If):
        return [b for _, b in node.branches] + ([node.other] if node.other else [])
    if isinstance(node, P.Switch):
        return [b for _, b in node.cases]
    return [node.body] if isinstance(node, (P.For, P.ForIn, P.While, P.FuncDef)) else []


def statements(body):
    """Every statement of a block, those of nested blocks and functions included."""
    for s in body:
        yield s
        inner = s.value if isinstance(s, (P.Decl, P.TupleDecl, P.Assign)) else s
        for b in blocks(inner):
            yield from statements(b)


def constant_ints(script) -> set:
    """The globals that are integer constants: declared once from integer literals, never reassigned."""
    seen: dict[str, int] = {}
    for s in statements(script.body):
        names = ([s.name] if isinstance(s, (P.Decl, P.Assign)) else [n for n, _ in s.names]
                 if isinstance(s, P.TupleDecl) else [p.name for p in s.params] if isinstance(s, P.FuncDef) else [])
        loop = s.value if isinstance(s, (P.Decl, P.TupleDecl, P.Assign)) else s
        for n in [*names, *([loop.var] if isinstance(loop, P.For) else [])]:
            seen[n] = seen.get(n, 0) + 1
    out: set = set()
    for s in script.body:
        if isinstance(s, P.Decl) and not s.mode and seen[s.name] == 1 and is_constant_int(s.value, out) and (
                s.type is None or s.type.split()[-1] == "int"):
            out.add(s.name)
    return out


def is_constant_int(node, names) -> bool:
    if isinstance(node, P.Num):
        return node.is_int
    if isinstance(node, P.Name):
        return node.id in names
    if isinstance(node, P.Unary):
        return node.op != "not" and is_constant_int(node.value, names)
    return isinstance(node, P.Binary) and node.op in "+-*/%" and is_constant_int(node.left, names) and (
        is_constant_int(node.right, names))


# --- the interpreter ----------------------------------------------------------------
@dataclass
class Run:
    trades: list
    open: tuple | None
    values: dict
    skipped: set
    orders: list


@dataclass
class Scope:
    """One run of a block. ``key`` (the chain of calls, the block) names the instance its history belongs to."""
    key: tuple
    names: dict = field(default_factory=dict)
    kept: set = field(default_factory=set)  # the `var` ones


class Jump(Exception):
    def __init__(self, word):
        super().__init__(word)
        self.word = word


class Interpreter:
    def __init__(self, script, data, inputs, mintick, pointvalue):
        if script.version not in (5, 6):
            unsupported(f"version {script.version}")
        self.script, self.version = script, script.version
        self.columns = {k: np.asarray(data[k], dtype=float).tolist() for k in ("open", *HLC, "volume") if k in data}
        self.bars = len(self.columns["close"])
        self.inputs, self.known = dict(inputs or {}), {"syminfo.mintick": mintick, "syminfo.pointvalue": pointvalue}
        declared = {s.name for s in script.body if isinstance(s, P.Decl) and isinstance(s.value, P.Call)
                    and isinstance(s.value.func, P.Name) and s.value.func.id in INPUTS}
        if missing := set(self.inputs) - declared:
            raise ValueError(f"not inputs of the script: {sorted(missing)}")
        self.funcs = {}
        for s in script.body:
            if isinstance(s, P.FuncDef):
                if s.name in self.funcs or s.method:
                    unsupported(f"the overload or method `{s.name}`", s)
                self.funcs[s.name] = s
        self.constants = constant_ints(script) if self.version == 5 else set()
        self.broker = Broker()
        self.t = -1
        self.chain: tuple = ()  # the user-function calls we are inside
        self.scopes: list[Scope] = []  # the blocks we are inside, in this function
        self.globals: dict = {}
        self.history: dict = {}  # a variable's committed values, by global name or (scope key, name)
        self.persistent: dict = {}  # `var` variables of blocks and functions, by (scope key, name)
        self.instances: dict = {}  # a call site's state, by (chain, node)
        self.ran: dict = {}  # (last bar, number of bars) on which a site or scope ran
        self.positions: list[tuple] = []  # what the script saw on each bar: size, average price
        self.orders: list[list] = []

    def run(self) -> Run:
        sites = Sites(self).find()
        for self.t in range(self.bars):
            prices = [self.columns[k][self.t] for k in ("open", *HLC)]
            self.broker.bar(self.t, *prices)
            pos = self.broker.position
            self.positions.append((pos.side, pos.price) if pos else (0, NA))
            self.orders.append([])
            for s in self.script.body:
                self.execute(s)
            for name, value in self.globals.items():
                self.history.setdefault(name, [NA] * self.t).append(value)
            self.broker.after_script(self.t, prices)
        pos = self.broker.position
        skipped = {(span.line, span.col) for key, span in sites if self.ran.get(key, (0, 0))[1] < self.bars}
        values = {k: np.array([float(x) for x in v]) for k, v in self.history.items()
                  if isinstance(k, str) and k != "_" and all(isinstance(x, (int, float)) for x in v)}
        return Run(self.broker.trades, (pos.bar, pos.side, pos.price) if pos else None, values, skipped, self.orders)

    def mark(self, key):
        last, count = self.ran.get(key, (-1, 0))
        if last != self.t:
            self.ran[key] = (self.t, count + 1)

    # statements
    def execute(self, s):
        """Runs a statement; its value is the block's when it is the last one."""
        if isinstance(s, P.ExprStmt):
            return self.value(s.value)
        if isinstance(s, P.Decl):
            return self.declare(s)
        if isinstance(s, P.TupleDecl):
            v = self.value(s.value)
            v = v if isinstance(v, tuple) else (NA,) * len(s.names) if is_na(v) else unsupported("this tuple", s)
            for (name, _), x in zip(s.names, v, strict=True):
                self.names()[name] = x
            return v
        if isinstance(s, P.Assign):
            return self.assign(s)
        if isinstance(s, P.Jump):
            raise Jump(s.word)
        if isinstance(s, P.FuncDef):
            return NA
        if isinstance(s, (P.If, P.For, P.While, P.Switch)):
            return self.structure(s)
        return unsupported(type(s).__name__, s)

    def names(self) -> dict:
        return self.scopes[-1].names if self.scopes else self.globals

    def declare(self, s):
        if s.mode and self.scopes:
            scope = self.scopes[-1]
            key = (scope.key, s.name)
            scope.names[s.name] = self.persistent[key] if key in self.persistent else self.value(s.value)
            scope.kept.add(s.name)
        elif not (s.mode and s.name in self.globals):
            source = not self.scopes and s.name in self.inputs
            self.names()[s.name] = self.overridden(s) if source else self.value(s.value)
        return self.names()[s.name]

    def overridden(self, s):
        v = self.inputs[s.name]
        series = isinstance(v, str) and s.value.func.id in ("input.source", "input") and v in SERIES
        return self.builtin(v, self.t) if series else v

    def assign(self, s):
        home = next((x.names for x in reversed(self.scopes) if s.name in x.names), None)
        if home is None:
            if s.name not in self.globals or self.chain:
                unsupported(f"assigning to `{s.name}`", s)
            home = self.globals
        v = self.value(s.value)
        home[s.name] = v if s.op == ":=" else arithmetic(s.op[0], home[s.name], v)
        return home[s.name]

    def block(self, body, **names):
        """Runs a block in a scope of its own, and commits its variables' history at the end."""
        scope = Scope((self.chain, id(body)), names)
        self.scopes.append(scope)
        value = NA
        try:
            for s in body:
                value = self.execute(s)
        finally:
            self.scopes.pop()
            self.mark(scope.key)
            for name, v in scope.names.items():
                self.history.setdefault((scope.key, name), []).append(v)
                if name in scope.kept:
                    self.persistent[scope.key, name] = v
        return value

    def structure(self, s):
        if isinstance(s, P.If):
            for cond, body in s.branches:
                if truth(self.value(cond)):
                    return self.block(body)
            return self.block(s.other) if s.other else NA
        if isinstance(s, P.Switch):
            subject = None if s.subject is None else self.value(s.subject)
            for case, body in s.cases:
                if case is None or (truth(self.value(case)) if s.subject is None else
                                    compare("==", subject, self.value(case))):
                    return self.block(body)
            return NA
        return self.loop(s.body, self.counter(s) if isinstance(s, P.For) else self.turns(s))

    def counter(self, s):
        i, stop = self.value(s.start), self.value(s.stop)
        step = 1 if s.step is None else self.value(s.step)
        if is_na(i) or is_na(stop):
            return
        if not step > 0:
            unsupported(f"a loop step of {step}", s)
        down = i > stop
        while i >= stop if down else i <= stop:
            yield {s.var: i}
            i = i - step if down else i + step

    def turns(self, s):
        for _ in range(MAX_TURNS):
            if not truth(self.value(s.cond)):
                return
            yield {}
        raise RuntimeError(f"the loop on line {s.span.line} does not end")

    def loop(self, body, turns):
        value = NA
        for names in turns:
            try:
                value = self.block(body, **names)
            except Jump as j:
                if j.word == "break":
                    break
        return value

    # expressions
    def value(self, e):
        if isinstance(e, P.Num):
            return e.value
        if isinstance(e, (P.Str, P.Bool)):
            return e.value
        if isinstance(e, P.Color):
            return DISPLAY
        if isinstance(e, P.Name):
            home = self.home(e.id)
            return self.builtin(e.id, self.t, e) if home is None else home[0][e.id]
        if isinstance(e, P.Call):
            return self.call(e)
        if isinstance(e, P.Hist):
            return self.past(e)
        if isinstance(e, P.Unary):
            v = self.value(e.value)
            return not truth(v) if e.op == "not" else v if e.op == "+" else arithmetic("*", -1, v)
        if isinstance(e, P.Binary):
            return self.binary(e)
        if isinstance(e, P.Ternary):
            return self.value(e.then if truth(self.value(e.cond)) else e.other)
        if isinstance(e, P.Tuple):
            return tuple(self.value(x) for x in e.items)
        if isinstance(e, (P.If, P.For, P.While, P.Switch)):
            return self.structure(e)
        return unsupported(type(e).__name__, e)

    def home(self, name):
        """(the names a variable is in, the prefix of its history's key), or None when it isn't a variable."""
        for scope in reversed(self.scopes):
            if name in scope.names:
                return scope.names, scope.key
        return (self.globals, None) if name in self.globals else None

    def binary(self, e):
        a = self.value(e.left)
        if e.op in ("and", "or"):
            a = truth(a)
            if self.version == 6 and a == (e.op == "or"):
                return a
            b = truth(self.value(e.right))
            return a and b if e.op == "and" else a or b
        b = self.value(e.right)
        if e.op in COMPARE:
            return compare(e.op, a, b)
        if e.op == "/" and b != 0 and self.version == 5 and is_constant_int(e, self.constants):
            return abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        return arithmetic(e.op, a, b)

    def past(self, e):
        k = self.value(e.offset)
        if isinstance(k, (bool, str)) or k is DISPLAY or is_na(k) or k != int(k) or k < 0:
            unsupported(f"the history offset {k!r}", e)
        k = int(k)
        if isinstance(e.value, P.Name):
            name, home = e.value.id, self.home(e.value.id)
            if home is None:
                return self.builtin(name, self.t - k, e) if k <= self.t else NA
            if k == 0:
                return home[0][name]
            seen = self.history.get(name if home[1] is None else (home[1], name), [])
        else:
            key = (self.chain, id(e))
            self.mark(key)
            seen = self.instances.setdefault(key, [])
            now = self.value(e.value)
            seen.append(now)
            k += 1
        return seen[-k] if k <= len(seen) else NA

    def builtin(self, name, t, node=None):
        """A built-in variable's value on bar ``t``."""
        if name in CONSTANTS:
            return CONSTANTS[name]
        if name in SERIES:
            prices = [self.columns[k] for k in SERIES[name]]
            return prices[0][t] if len(prices) == 1 else sum(p[t] for p in prices) / len(prices)
        if name == "ta.tr":
            if name not in self.instances:  # a variable: it has a value on every bar, wherever it is read
                live = compiled(name, (False,)).live(engine=ENGINE)
                self.instances[name] = [live.update(*x) for x in zip(*(self.columns[k] for k in HLC))]
            return float(self.instances[name][t])
        if name == "bar_index":
            return t
        if name in ("barstate.isfirst", "barstate.islast"):
            return t == (0 if name.endswith("first") else self.bars - 1)
        if name in ("strategy.position_size", "strategy.position_avg_price", "strategy.opentrades"):
            size, price = self.positions[t]
            return {"position_size": size, "position_avg_price": price, "opentrades": abs(size)}[name.split(".")[1]]
        if self.known.get(name) is not None:
            return self.known[name]
        if "." in name and name.partition(".")[0] in DISPLAY_CONSTANTS:
            return DISPLAY
        return unsupported(f"`{name}`", node)

    # calls
    def call(self, e):
        if not isinstance(e.func, P.Name):
            unsupported("a method call", e)
        name = e.func.id
        if is_display(name):
            return DISPLAY
        if name in self.funcs:
            return self.user_call(self.funcs[name], e)
        if name in ORDER_ARGS:
            return self.order(name, order_args(e))
        if name in ("strategy", "indicator"):
            return self.declaration(e)
        if name in INPUTS:
            v = self.value(bind(e, ("defval",), 1)["defval"]) if len(e.args) < 2 else self.value(e.args[0])
            return v if name != "input.color" else DISPLAY
        if name in INDICATORS:
            return self.indicator(name, e)
        if name in LATCHES:
            names = LATCHES[name]
            got = bind(e, names, len(names))
            args = [self.value(got[n]) for n in names]
            if name == "ta.valuewhen" and not (isinstance(args[2], int) and args[2] >= 0):
                unsupported(f"the occurrence {args[2]!r}", e)
            return self.site(e, LatchSite).step(*args)
        if name == "na":
            return is_na(self.value(bind(e, ("x",), 1)["x"]))
        if name == "nz":
            got = {k: self.value(v) for k, v in bind(e, ("source", "replacement"), 1).items()}
            return got.get("replacement", 0) if is_na(got["source"]) else got["source"]
        if name == "bool":
            v = self.value(bind(e, ("x",), 1)["x"])
            return v if is_na(v) and self.version == 5 else truth(v)
        if name in MATH:
            names, f = MATH[name]
            got = [self.value(a) for a in e.args] if names is None else None
            if names is None and (e.kwargs or not got):
                unsupported(f"the arguments of `{name}`", e)
            if names is not None:
                args = bind(e, names, len(names) - (name == "math.round"))
                got = [self.value(args[n]) for n in names if n in args]
            if any(isinstance(x, (str, tuple)) or x is DISPLAY for x in got):
                unsupported(f"the arguments of `{name}`", e)
            return f(*got)
        return unsupported(f"`{name}()`", e)

    def declaration(self, e):
        """``strategy(...)``: only the settings that would change the fills matter, and none is supported."""
        for k in ("pyramiding", "process_orders_on_close", "calc_on_order_fills", "calc_on_every_tick"):
            if k in e.kwargs and truth(self.value(e.kwargs[k])):
                unsupported(f"`{e.func.id}({k}=)`", e)
        return NA

    def site(self, e, make):
        key = (self.chain, id(e))
        self.mark(key)
        if key not in self.instances:
            self.instances[key] = make(e.func.id)
        return self.instances[key]

    def indicator(self, name, e):
        ind, nodes = INDICATORS[name], indicator_args(e)
        got = {**ind.defaults, **{k: self.value(v) for k, v in nodes.items()}}
        if "source" in ind.args and "source" not in got:
            got["source"] = self.columns["high" if name == "ta.highest" else "low"][self.t]
        series = [self.columns[k][self.t] for k in ind.chart] + [got[a] for a in ind.args if a not in PARAMS]
        if any(isinstance(x, (bool, str, tuple)) or x is DISPLAY for x in series):
            unsupported(f"`{name}` of something other than a number", e)
        return self.site(e, IndicatorSite).step(series, tuple(parameter(a, got[a]) for a in ind.args if a in PARAMS))

    def user_call(self, f, e):
        got = bind(e, tuple(p.name for p in f.params))
        if set(got) - {p.name for p in f.params}:
            unsupported(f"the arguments of `{f.name}`", e)
        args = {k: self.value(v) for k, v in got.items()}
        for p in f.params:
            if p.name not in args:
                args[p.name] = unsupported(f"`{f.name}` without `{p.name}`", e) if p.default is None else (
                    self.value(p.default))
        self.mark((self.chain, id(e)))
        outer = self.chain, self.scopes
        self.chain, self.scopes = (*self.chain, id(e)), []
        try:
            return self.block(f.body, **args)
        finally:
            self.chain, self.scopes = outer

    def order(self, name, nodes):
        if self.version == 6 and "when" in nodes:
            unsupported(f"`{name}(when=)` in version 6")
        got = {k: self.value(v) for k, v in nodes.items()}
        id, from_entry = got.get("id"), got.get("from_entry", "")
        if not isinstance(from_entry, str) or not isinstance(id, str) and name != "strategy.close_all":
            unsupported(f"`{name}` with the id {id!r}, from {from_entry!r}")
        if not truth(got.pop("when", True)):
            return NA
        self.orders[-1].append((name.split(".")[1], got))
        if any(is_na(self.columns[k][self.t]) for k in ("open", *HLC)):
            return NA  # design 0014's rule: nothing is decided on a bar without prices (a chart has no such bar)
        if name == "strategy.entry":
            if got.get("direction") not in (1, -1):
                unsupported(f"the direction {got.get('direction')!r}")
            self.broker.entry(id, got["direction"], got.get("limit", NA))
        elif name == "strategy.exit":
            self.broker.exit(id, from_entry, got.get("stop", NA), got.get("limit", NA))
        else:
            self.broker.close(id, truth(got.get("immediately", False)))
        return NA


SERIES = {"open": ("open",), "high": ("high",), "low": ("low",), "close": ("close",), "volume": ("volume",),
          "hl2": ("high", "low"), "hlc3": HLC, "ohlc4": ("open", *HLC), "hlcc4": (*HLC, "close")}


class Sites:
    """Every call site with history that the script could reach, once per chain of calls, without running it: a list
    of (what must run for it to advance, its span). A user function whose body holds one is one too."""

    def __init__(self, interpreter):
        self.script, self.funcs = interpreter.script, interpreter.funcs
        self.found: list[tuple] = []
        self.inside: list[str] = []

    def find(self) -> list:
        self.block(self.script.body, (), [], None)
        return self.found

    def block(self, body, chain, scopes, names):
        """``names`` are the block's own at its start, None for the script's top level."""
        if names is not None:
            scopes = [*scopes, ((chain, id(body)), set(names))]
        for s in body:
            if isinstance(s, (P.Decl, P.TupleDecl, P.Assign, P.ExprStmt)):
                self.visit(s.value, chain, scopes)
            elif isinstance(s, P.STRUCTURES):
                self.visit(s, chain, scopes)
            if scopes and isinstance(s, (P.Decl, P.TupleDecl)):
                scopes[-1][1].update([s.name] if isinstance(s, P.Decl) else [n for n, _ in s.names])

    def visit(self, e, chain, scopes):
        if isinstance(e, P.Call):
            return self.call(e, chain, scopes)
        if isinstance(e, P.STRUCTURES):
            heads = {P.If: lambda: [c for c, _ in e.branches], P.For: lambda: [e.start, e.stop, e.step],
                     P.While: lambda: [e.cond], P.ForIn: lambda: [e.value],
                     P.Switch: lambda: [e.subject, *(c for c, _ in e.cases)]}[type(e)]()
            for x in heads:
                if x is not None:
                    self.visit(x, chain, scopes)
            for b in blocks(e):
                self.block(b, chain, scopes, [e.var] if isinstance(e, P.For) else [])
            return None
        if isinstance(e, P.Hist) and not (isinstance(e.offset, P.Num) and e.offset.value == 0):
            if not isinstance(e.value, P.Name):
                self.found.append(((chain, id(e)), e.span))
            else:
                scope = next((key for key, names in reversed(scopes) if e.value.id in names), None)
                if scope is not None:
                    self.found.append((scope, e.span))
        for x in P.children(e):
            self.visit(x, chain, scopes)
        return None

    def call(self, e, chain, scopes):
        name = e.func.id if isinstance(e.func, P.Name) else ""
        if is_display(name) or name in INPUTS or name in ("strategy", "indicator"):
            return
        nodes = order_args(e).values() if name in ORDER_ARGS else [*e.args, *e.kwargs.values()]
        for x in nodes:
            self.visit(x, chain, scopes)
        if name in INDICATORS or name in LATCHES:
            self.found.append(((chain, id(e)), e.span))
        elif name in self.funcs:
            if name in self.inside:
                unsupported(f"the recursion of `{name}`", e)
            f, before = self.funcs[name], len(self.found)
            self.inside.append(name)
            self.block(f.body, (*chain, id(e)), [], [p.name for p in f.params])
            self.inside.pop()
            if len(self.found) > before:
                self.found.append(((chain, id(e)), e.span))


def run(script, data, *, inputs=None, mintick=None, pointvalue=None) -> Run:
    """Runs ``script`` (its text or its tree) over ``data`` (open, high, low, close and volume by name).

    ``inputs`` overrides the defaults of ``input.*`` calls by variable name; a source takes a series' name.
    """
    script = P.parse(script) if isinstance(script, str) else script
    return Interpreter(script, data, inputs, mintick, pointvalue).run()
