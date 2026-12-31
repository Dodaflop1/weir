"""The script's orders as one Weir ``Orders`` (design 0033, §3.4, §4.6 and D9): entries, the two forms of
``strategy.exit``, the recognised looks at the position, and ``strategy(...)``'s settings.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from . import parser as P
from . import tables as T
from .analysis import Analyzer, E, Fold, Order, Set, Stamp, Var, bad, bads, inputs_of, nan, num, variables, walk, writes
from .diagnostics import REALTIME, PineDiagnostic
from .lexer import Span

FLAT, IN, LONG, SHORT, NOT_LONG, NOT_SHORT = "flat", "in a position", "long", "short", "not long", "not short"
OPPOSITE = {FLAT: IN, IN: FLAT, LONG: NOT_LONG, NOT_LONG: LONG, SHORT: NOT_SHORT, NOT_SHORT: SHORT}
MIRROR = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
SIZE, AVERAGE, OPEN = "strategy.position_size", "strategy.position_avg_price", "strategy.opentrades"
CLOCK = ("time", "bar_index")
FORMS = ["the importer recognises a flat or in-position guard on an order, the position's side, and exit levels relative",
         "to the entry price. To write other rules by hand, give the strategy a `Trade` parameter"]
MARGIN = "v6 asks for 100% margin by default: TradingView cuts or refuses what the account can't cover, Weir doesn't"


class Refusal(Exception):
    def __init__(self, e: E):
        super().__init__(e.data.message)
        self.diagnostic = e.data


@dataclass
class Settings:
    size: str = "units(1)"
    size_note: str = "TradingView's default: 1 unit"
    costs: dict = field(default_factory=dict)
    capital: float = 1_000_000.0
    capital_note: str = "TradingView's default"
    title: str = "strategy"
    diagnostics: list = field(default_factory=list)


@dataclass
class Plan:
    """What the orders come to. Conditions and levels are variables, set where the script reads them."""
    entries: list = field(default_factory=list)       # (condition, side) in script order
    policy: str = "ignore"
    exits: list = field(default_factory=list)         # conditions
    on_close: list = field(default_factory=list)      # conditions
    limit: list = field(default_factory=list)         # (condition, level) in script order
    stop: list = field(default_factory=list)          # the same, for levels placed with the entry
    target: list = field(default_factory=list)
    stop_r: Var | None = None                         # for levels relative to the entry price
    target_r: Var | None = None
    statements: list = field(default_factory=list)    # the script's, with the orders' conditions and levels
    warnings: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)   # (diagnostic, order)

    @property
    def roots(self) -> list:
        out = [c for c, _ in self.entries] + self.exits + self.on_close
        for pairs in (self.limit, self.stop, self.target):
            out += [x for pair in pairs for x in pair if x is not None]
        return out + [r for r in (self.stop_r, self.target_r) if r is not None]


def key(e: E):
    """Two expressions with one key are the same calculation (of the same variables)."""
    if e.op == "var":
        return ("var", id(e.data), str(e.ver))
    if e.op == "num":
        return ("num", type(e.data).__name__, repr(e.data))
    if e.op == "hist":
        return ("hist", key(e.args[0]), key(e.data))
    data = (e.data[0], e.data[1].timeframe) if e.op == "fn" else id(e) if e.op == "bad" else e.data
    return (e.op, data, *(key(a) for a in e.args))


def tainted(e: E) -> bool:
    return any(x.op == "pos" or x.op == "src" and x.data in CLOCK for x in walk(e))


# --- strategy(...) ----------------------------------------------------------------------------
def settings(an: Analyzer) -> Settings:
    """``SIZE``, ``COSTS`` and ``CAPITAL``, with TradingView's defaults where the script sets none."""
    c, out = an.declaration, Settings()

    def refuse(code, message, span, label="", help_=()):
        out.diagnostics.append(PineDiagnostic(code, message, span, label, list(help_)))

    if len(c.args) > 3:
        refuse("P0307", "`strategy` with more than 3 unnamed arguments", c.args[3].span, "name this argument",
               ["their order differs between Pine versions"])
    given = dict(zip(T.STRATEGY_ARGS, c.args[:3]))
    for k, v in c.kwargs.items():
        if k not in T.STRATEGY_ARGS:
            refuse("P0002", f"`strategy` has no argument `{k}`", v.span, "unknown argument")
        given[k] = v
    title = given.get("title")
    if isinstance(title, P.Str):
        out.title = title.value

    def value(name, kinds, default=None):
        node = given.get(name)
        if node is None:
            return default
        e = an.ex(node)
        if e.op == "bad":
            out.diagnostics.append(e.data)
            return default
        if e.cls != "lit" and e.cls != "input" or isinstance(e.val, bool) != (kinds is bool) \
                or not isinstance(e.val, kinds) or isinstance(e.val, Stamp):
            refuse("P0307", f"`{name}` must be a constant of the right type", node.span, "here")
            return default
        found = inputs_of(e)
        if found:                                   # fixed at its default: `make` can't change a setting
            an.folds.append(Fold(found, None, [], True, node.span))
        return e.val

    def flag(name, code, message, help_=(), default=False):
        if value(name, bool, default):
            refuse(code, message, given[name].span, "", help_)

    number = (int, float)
    if value("pyramiding", number, 0) > 0:
        refuse("P0302", "`pyramiding` adds to an open position, which the importer doesn't translate",
               given["pyramiding"].span, "more than one entry")
    if value("close_entries_rule", str, "FIFO") != "FIFO":
        refuse("P0302", "`close_entries_rule` other than \"FIFO\"", given["close_entries_rule"].span, "this rule")
    if value("backtest_fill_limits_assumption", number, 0) > 0:
        refuse("P0302", "`backtest_fill_limits_assumption` fills limits later than their price",
               given["backtest_fill_limits_assumption"].span, "this setting")
    flag("calc_on_order_fills", "P0202", "`calc_on_order_fills` runs the script again inside the bar",
         ["this is Weir's W0101: the script can act on the rest of the bar"])
    flag("process_orders_on_close", "P0203", "`process_orders_on_close` fills an order at the close that decided it",
         ["this is Weir's W0106; without the setting, orders fill at the next open"])
    if value("calc_on_every_tick", bool, False):
        an.warn("P0922", "`calc_on_every_tick` made the script act inside real-time bars",
                given["calc_on_every_tick"].span, "", [REALTIME])
    if value("use_bar_magnifier", bool, False):
        an.warn("P0923", "with the bar magnifier, fills on bars that touch both levels may differ",
                given["use_bar_magnifier"].span)
    for name in ("margin_long", "margin_short", "currency", "risk_free_rate"):
        if name in given and not (name.startswith("margin") and value(name, (int, float)) == 0):     # 0: no margin rule
            value(name, str if name == "currency" else (int, float))
            an.warn("P0903", f"`{name}` has no effect in Weir", given[name].span, "ignored")

    if value("calc_bars_count", number, 0) > 0:
        an.warn("P0902", "`calc_bars_count` is left out: TradingView runs the script on the last bars only",
                given["calc_bars_count"].span, "run the strategy on those bars")

    kind = value("default_qty_type", str, "strategy.fixed")
    if kind not in ("strategy.fixed", "strategy.cash", "strategy.percent_of_equity"):
        refuse("P0307", "`default_qty_type` isn't one of Pine's", given["default_qty_type"].span, "here")
    qty = value("default_qty_value", number, 1)
    if not qty > 0:
        refuse("P0307", "`default_qty_value` must be above 0", given["default_qty_value"].span, "here")
    point = an.options.point_value
    if point not in (None, 1.0) and kind in ("strategy.cash", "strategy.percent_of_equity"):
        refuse("P0302", f"a size in money, with a point worth {point:g}", given["default_qty_type"].span, "this size",
               ["TradingView divides by the value of a contract; Weir's sizes in money count one unit as its price",
                "set a fixed number of contracts (`strategy.fixed`)"])
    if kind == "strategy.percent_of_equity":
        out.size = f"percent_of_equity({qty!r})"
    elif kind == "strategy.cash":
        out.size = f"notional({qty!r})"
    else:
        out.size = f"contracts({qty!r}, point_value=POINT_VALUE)" if point is not None else f"units({qty!r})"
    if "default_qty_type" in given or "default_qty_value" in given:
        out.size_note = "default_qty_type, default_qty_value"

    kind = value("commission_type", str, "strategy.commission.percent")
    fee = value("commission_value", number, 0)
    names = {"strategy.commission.percent": "commission_pct", "strategy.commission.cash_per_contract":
             "commission_per_unit", "strategy.commission.cash_per_order": "commission_per_order"}
    if kind not in names:
        refuse("P0307", "`commission_type` isn't one of Pine's", given["commission_type"].span, "here")
    elif fee < 0:
        refuse("P0307", "`commission_value` is below 0", given["commission_value"].span, "here")
    elif fee:
        out.costs[names[kind]] = repr(fee)
    slip = value("slippage", number, 0)
    if slip:
        if an.options.tick is None:
            out.diagnostics.append(an.missing("slippage", "--tick", given["slippage"].span).data)
        elif not isinstance(slip, int) or slip < 0:
            refuse("P0307", "`slippage` must be a whole number of ticks", given["slippage"].span, "here")
        else:
            out.costs["slippage"] = f"{slip} * TICK" if slip != 1 else "TICK"
    capital = value("initial_capital", number, None)
    if capital is not None:
        if capital > 0:
            out.capital, out.capital_note = float(capital), "initial_capital"
        else:
            refuse("P0307", "`initial_capital` must be above 0", given["initial_capital"].span, "here")
    if an.version == 6 and not {"margin_long", "margin_short"} <= set(given):
        an.warn("P0903", MARGIN, c.func.span, "sets no margin", [
            "add `margin_long = 0, margin_short = 0` to compare the two without it"])
    return out


# --- the orders ---------------------------------------------------------------------------------
@dataclass
class _Read:
    """An order's conditions: what is left of them, and the guards and date limits taken out."""
    order: Order
    conds: list                    # (expression, negated)
    guards: list                   # (kind, span)
    gates: list                    # (span, key)
    at: int = 0                    # its place among the orders


class Orders:
    """Reads the needed statements' orders into a ``Plan``."""

    def __init__(self, statements: list, lines: list):
        self.statements, self.lines = statements, lines
        self.plan = Plan()
        self.sets: dict[int, list] = {}
        self.last: dict[int, int] = {}          # where each variable is last assigned
        for i, s in enumerate(statements):
            for v in writes(s):                 # a loop's assignments count too
                self.sets.setdefault(id(v), []).append(s)
                self.last[id(v)] = i
        self.before: dict[int, list] = {}       # id of an order -> the assignments that replace it
        self.after: dict[int, Set] = {}         # a condition variable -> its condition without the guards
        self.splits: dict[int, tuple] = {}
        self.made = 0

    # what a variable stands for, when it is computed from the position or the clock
    def alias(self, v: Var) -> E | None:
        sets = self.sets.get(id(v), ())
        if len(sets) != 1 or v.mode or sets[0].path and not v.is_cond or v.is_input:
            return None
        if not isinstance(sets[0], Set):
            return None
        e = self.expand(sets[0].expr)
        if not tainted(e) or any(self.last.get(id(x), -1) > self.last[id(v)] for x in variables(sets[0].expr)):
            return None                         # something it reads changes later: it isn't what it was
        return e

    def expand(self, e: E, depth: int = 0) -> E:
        """``e`` with every such variable replaced by its expression."""
        if depth > 200:
            return bad("P0301", "a calculation on the position", e.span, "here", FORMS)
        if e.op == "var":
            found = self.alias_of(e.data, depth)
            return found if found is not None else e
        if not e.args:
            return e
        args = tuple(self.expand(a, depth + 1) for a in e.args)
        if all(a is b for a, b in zip(args, e.args)):
            return e
        return E(e.op, args, e.data, e.span, e.cls, e.val, e.ver)

    def alias_of(self, v: Var, depth: int) -> E | None:
        memo = self.__dict__.setdefault("_aliases", {})
        if id(v) not in memo:
            memo[id(v)] = None                  # a variable computed from itself is no alias
            e = self.alias(v)
            memo[id(v)] = e if e is None or v.made else E(e.op, e.args, e.data, e.span, e.cls, e.val, v)
        return memo[id(v)]

    def why(self, e: E, span: Span) -> E:
        """The refusal for an expression that still reads the position, the time or the bar's number. An alias keeps
        the variable it stands for in ``ver``."""
        for x in walk(e):
            if x.op == "pos":
                e, span = self.culprit(e) or (e, span)
                return bad("P0301", "a variable is computed from the strategy's own position", span or x.span,
                           self.about(e), FORMS)
        for x in walk(e):
            if x.op == "src" and x.data in CLOCK:
                return bad("P0109", f"arithmetic on `{x.data}`", span or x.span, f"`{x.data}` decides an order",
                           ["only a limit on the dates of the entries is read, such as `time >= timestamp(...)`"])
        raise AssertionError("not tainted")

    def culprit(self, e: E) -> tuple | None:
        """The innermost variable that makes something else of the position than a guard, a side or a level."""
        for x in walk(e):
            if isinstance(x.ver, Var) and any(y.op == "pos" for y in walk(x)):
                inner = E(x.op, x.args, x.data, x.span, x.cls, x.val)
                if deeper := self.culprit(inner):
                    return deeper
                if self.guard(inner, False) is None and not self.side(inner) and inner.op != "*":
                    return inner, x.span
        return None

    def about(self, e: E) -> str:
        for x in walk(e):
            if isinstance(x.ver, Var) and x is not e and any(y.op == "pos" for y in walk(x)):
                s = x.span
                text = self.lines[s.line - 1][s.col:s.end_col if s.end_line == s.line else None]
                return f"`{x.ver.pine}` is `{text}` (line {s.line})"
        x = next(x for x in walk(e) if x.op == "pos")
        return f"`{x.data}` is the position"

    # --- conditions ---
    def guard(self, e: E, neg: bool) -> str | None:
        if e.op in MIRROR:
            a, b, op = e.args[0], e.args[1], e.op
            if b.op == "pos":
                a, b, op = b, a, MIRROR[op]
            if a.op == "pos" and b.op == "num" and not isinstance(b.val, bool) and b.val == 0:
                kinds = {SIZE: {"==": FLAT, "!=": IN, ">": LONG, "<": SHORT, "<=": NOT_LONG, ">=": NOT_SHORT},
                         OPEN: {"==": FLAT, "!=": IN, ">": IN}}.get(a.data, {})
                kind = kinds.get(op)
                return OPPOSITE[kind] if kind and neg else kind
        return None

    def gate(self, e: E) -> bool:
        """Whether a condition only limits the dates (or the bar numbers) a script trades."""
        if e.op == "and":
            return all(self.gate(a) for a in e.args)
        if e.op in MIRROR:
            a, b = e.args
            for x, y in ((a, b), (b, a)):
                if x.op == "src" and x.data == "time":
                    return isinstance(y.val, Stamp) and e.op not in ("==", "!=")
                if x.op == "src" and x.data == "bar_index":
                    up = e.op if x is a else MIRROR[e.op]
                    return y.cls in ("lit", "input") and up in (">", ">=")
        return False

    def split(self, e: E, neg: bool, out: tuple) -> None:
        """Takes the guards and date limits out of a conjunction."""
        conds, guards, gates = out
        if isinstance(e.ver, Var):
            inner = E(e.op, e.args, e.data, e.span, e.cls, e.val)
            try:
                self.split(inner, neg, out)
            except Refusal:                     # shown at the variable, not at a part of it
                raise Refusal(self.why(inner, e.span)) from None
        elif not tainted(e):
            conds.append((e, neg))
        elif e.op == "not":
            self.split(e.args[0], not neg, out)
        elif (kind := self.guard(e, neg)) is not None:
            guards.append((kind, e.span))
        elif not neg and self.gate(e):
            gates.append((e.span, key(e)))
        elif e.op == ("or" if neg else "and"):
            for a in e.args:
                self.split(a, neg, out)
        else:
            raise Refusal(self.why(e, e.span))

    def split_condition(self, cv: Var) -> tuple:
        """What is left of a condition without its guards, as a variable of its own (None when nothing is), with the
        guards and the date limits. The condition itself stays whole: an assignment beside the order still reads it, and
        is refused for it."""
        if id(cv) not in self.splits:
            out: tuple = ([], [], [])
            s = self.sets[id(cv)][0]
            self.split(self.alias_of(cv, 0), False, out)
            rest, left = None, None
            for e, neg in out[0]:
                e = E("not", (e,), span=e.span) if neg else e
                rest = e if rest is None else E("and", (rest, e), span=s.span)
            if rest is not None:
                left = replace(cv)
                self.after[id(cv)] = Set(left, rest, s.path, s.origin, s.span, s.declares)
                self.sets[id(left)] = [self.after[id(cv)]]
            self.splits[id(cv)] = (left, out[1], out[2])
        return self.splits[id(cv)]

    def conditions(self, o: Order) -> _Read:
        out = _Read(o, [], [], [])
        for cv, neg in o.path:
            if self.alias_of(cv, 0) is None:
                out.conds.append((E("var", data=cv, span=cv.span), neg))
                continue
            left, guards, gates = self.split_condition(cv)
            if neg:
                if left is not None or gates or len(guards) != 1:
                    raise Refusal(self.why(self.alias_of(cv, 0), cv.span))
                out.guards.append((OPPOSITE[guards[0][0]], guards[0][1]))
                continue
            if left is not None:
                out.conds.append((E("var", data=left, span=cv.span), False))
            out.guards += guards
            out.gates += gates
        if "when" in o.args:
            parts: tuple = ([], [], [])
            self.split(self.expand(o.args["when"]), False, parts)
            out.conds += parts[0]
            out.guards += parts[1]
            out.gates += parts[2]
        return out

    def make(self, name: str, e: E, o: Order) -> Var:
        """A variable for a condition or a level, set where the order stands."""
        v = Var(name, o.span, made=True)
        self.before.setdefault(id(o), []).append(Set(v, e, (), o.origin, o.span, True))
        return v

    def condition(self, name: str, conds: list, o: Order) -> Var:
        e = None
        for c, neg in conds:
            c = E("not", (c,), span=c.span) if neg else c
            e = c if e is None else E("and", (e, c), span=o.span)
        return self.make(name, e if e is not None else num(True, o.span), o)

    # --- the pass ---
    def refuse(self, o, code, message, span=None, label="", help_=()) -> None:
        raise Refusal(bad(code, message, span or o.span, label, help_))

    def text(self, o: Order, name: str, default=None):
        e = o.args.get(name)
        if e is None or e.op == "nan":
            return default
        if e.op == "bad":
            raise Refusal(e)
        if e.cls not in ("lit", "input") or not isinstance(e.val, str):
            self.refuse(o, "P0105", f"the `{name}` of an order must be fixed text", e.span, "changes from bar to bar")
        return e.val

    def run(self) -> Plan:
        plan, reads = self.plan, []
        for s in self.statements:
            if isinstance(s, Order):
                try:
                    reads.append(self.read(s))
                    reads[-1].at = len(reads)
                except Refusal as r:
                    plan.diagnostics.append((r.diagnostic, s))
        if not plan.diagnostics:
            try:
                self.shape(reads)
            except Refusal as r:
                plan.diagnostics.append((r.diagnostic, self.current))
        out = []
        for s in self.statements:
            if isinstance(s, Set):
                out.append(s)
                if id(s.var) in self.after:
                    out.append(self.after[id(s.var)])
            elif isinstance(s, Order):
                out += self.before.get(id(s), [])
            else:
                out.append(s)
        plan.statements = out
        return plan

    current: Order | None = None

    def read(self, o: Order) -> _Read:
        self.current = o
        if o.kind == "refused":
            raise Refusal(o.args["bad"])
        a = o.args
        for name, code, message in (
                ("qty_percent", "P0303", "a partial exit"), ("trail_price", "P0304", "a trailing stop inside the bar"),
                ("trail_points", "P0304", "a trailing stop inside the bar"),
                ("trail_offset", "P0304", "a trailing stop inside the bar"),
                ("profit", "P0306", "an exit at a distance in ticks"),
                ("loss", "P0306", "an exit at a distance in ticks"),
                ("oca_name", "P0305", "an order in a one-cancels-all group"),
                ("oca_type", "P0305", "an order in a one-cancels-all group")):
            if name in a and not (name == "qty_percent" and a[name].cls and a[name].val == 100):
                self.refuse(o, code, message, a[name].span, f"`{name}`")
        if "qty" in a:
            entry = o.kind == "entry"
            self.refuse(o, "P0305" if entry else "P0303", "a quantity given on the order" if entry else "a partial exit",
                        a["qty"].span, "`qty`",
                        ["set `default_qty_type` and `default_qty_value` in `strategy(...)`"] if entry else ())
        if o.kind == "entry" and "stop" in a and a["stop"].op != "nan":
            self.refuse(o, "P0305", "a stop entry", a["stop"].span, "`stop`")
        for e in a.values():
            for d in bads(e):
                raise Refusal(E("bad", data=d))
        return self.conditions(o)

    def shape(self, reads: list) -> None:
        plan = self.plan
        entries = [r for r in reads if r.order.kind == "entry"]
        if not entries:
            self.refuse(reads[0].order, "P0307", "a script that never enters a position", None, "no `strategy.entry`")
        sides, ids, flat, limits = [], {}, [], []
        for r in entries:
            self.current = o = r.order
            d = o.args.get("direction")
            if d is None or d.op != "direction":
                self.refuse(o, "P0307", "an entry whose direction changes from bar to bar",
                            d.span if d else None, "must be `strategy.long` or `strategy.short`",
                            ["write one `strategy.entry` for each side"])
            sides.append(d.data)
            ids.setdefault(self.text(o, "id", ""), set()).add(d.data)
            other = [g for g in r.guards if g[0] != FLAT]
            if other:
                self.refuse(o, "P0307", f"an entry guarded by being {other[0][0]}", other[0][1], "this guard",
                            ["a flat guard (`strategy.position_size == 0`) is read"])
            flat.append(bool(r.guards))
            lim = o.args.get("limit")
            limits.append(lim is not None and lim.op != "nan")
            for g, _ in r.gates:
                plan.warnings.append(PineDiagnostic(
                    "P0902", "a limit on the dates the script trades is left out", g, "run the strategy on these dates",
                    severity="warning"))
        limited = [sorted(repr(k) for _, k in r.gates) for r in entries]
        if any(x != limited[0] for x in limited):
            r = next(r for r in entries if r.gates)
            self.refuse(r.order, "P0109", "entries with different limits on their dates", r.gates[0][0],
                        "no single run is on both")
        both = len(set(sides)) == 2
        self.current = o = entries[0].order
        if any(limits):
            if not all(limits) or len(ids) > 1 or both:
                self.refuse(o, "P0307", "limit entries under several names, or beside market ones", None,
                            "several entries could rest at once")
            if any(flat):
                self.refuse(o, "P0307", "a limit entry with a flat guard", None,
                            "Weir's limit entries are also placed in a position",
                            ["without the guard, TradingView too keeps the order until the position is closed"])
        if any(flat) and not all(flat):
            i = flat.index(False)
            self.refuse(entries[i].order, "P0307", "some entries have a flat guard and others don't", None,
                        "no flat guard here")
        plan.policy = "reverse" if both and not any(flat) else "ignore"
        entry_vars = []
        for r, side in zip(entries, sides):
            c = self.condition("enter_long" if side > 0 else "enter_short", r.conds, r.order)
            entry_vars.append(c)
            plan.entries.append((c, side))
            if any(limits):
                e = self.level(r.order, "limit")
                if not self.defined(e, self.plain(r.conds)):
                    self.refuse(r.order, "P0307", "a limit entry whose price can be na", e.span,
                                "TradingView then buys at the market",
                                ["add `not na(...)` of the price to the entry's condition"])
                plan.limit.append((c, self.make("limit_price", e, r.order)))
        self.exclusive(entries, sides)
        self.exits([r for r in reads if r.order.kind in ("close", "close_all")], sides, ids)
        self.brackets([r for r in reads if r.order.kind == "exit"], entries, entry_vars, sides, ids, flat)

    def level(self, o: Order, name: str) -> E:
        """A price level that doesn't read the position."""
        e = self.expand(o.args[name])
        if tainted(e):
            raise Refusal(self.why(e, o.args[name].span))
        return o.args[name]

    def defined(self, e: E, conds: list) -> bool:
        """Whether a price has a value on every bar that has prices, or on every bar the conditions let through."""
        checked = {key(x.args[0]) for x, neg in conds if neg and x.op == "fn" and x.data[0] == "na" and self.stable(x)}
        stack = [e]
        while stack:
            x = stack.pop()
            if key(x) in checked or x.cls is not None or x.op == "src":
                continue
            sets = self.sets.get(id(x.data), ()) if x.op == "var" else ()
            if len(sets) == 1 and isinstance(sets[0], Set) and not x.data.mode and not sets[0].path and not x.data.loop:
                stack.append(sets[0].expr)
            elif x.op in ("+", "-", "*", "neg", "minmax") or x.op == "/" and x.args[1].cls is not None:
                stack += x.args
            else:
                return False
        return True

    def exclusive(self, entries, sides) -> None:
        for i, a in enumerate(entries):
            for j in range(i + 1, len(entries)):
                b = entries[j]
                if sides[i] == sides[j]:
                    continue
                if not self.exclude(a, b):
                    self.plan.warnings.append(PineDiagnostic(
                        "P0905", "a buy and a sell can come on the same bar", b.order.span,
                        f"wins over the entry at line {a.order.span.line}", severity="warning"))
                    return

    def exclude(self, a: _Read, b: _Read) -> bool:
        return any(self.contrary(x, y) for x in self.flattened(a.conds) for y in self.flattened(b.conds))

    def flattened(self, conds) -> list:
        out, stack = [], [(e, neg, 0) for e, neg in conds]
        while stack:
            e, neg, depth = stack.pop()
            sets = self.sets.get(id(e.data), ()) if e.op == "var" else ()
            if e.op == "not":
                stack.append((e.args[0], not neg, depth))
            elif e.op == ("or" if neg else "and"):
                stack += [(a, neg, depth) for a in e.args]
            elif len(sets) == 1 and isinstance(sets[0], Set) and not e.data.mode and depth < 20:
                stack.append((sets[0].expr, neg, depth + 1))
                out.append((e, neg))
            else:
                out.append((e, neg))
        return out

    def stable(self, e: E) -> bool:
        """Whether every variable in ``e`` is set once, so that it means the same wherever it is read."""
        return all(v.is_input or len(self.sets.get(id(v), ())) == 1 and not v.mode for v in variables(e))

    def contrary(self, x, y) -> bool:
        """Whether two conditions can never hold together."""
        (a, na), (b, nb) = x, y
        if not (self.stable(a) and self.stable(b)):
            return False
        if key(a) == key(b):
            return na != nb
        if na or nb:
            return False
        if a.op == b.op == "fn" and {a.data[0], b.data[0]} == {"ta.crossover", "ta.crossunder"}:
            return [key(p) for p in a.args] == [key(p) for p in b.args]
        if a.op in MIRROR and b.op in MIRROR:
            ka, kb = [key(p) for p in a.args], [key(p) for p in b.args]
            op = b.op if ka == kb else MIRROR[b.op] if ka == kb[::-1] else None
            return op is not None and frozenset((a.op, op)) in {
                frozenset(p) for p in ((">", "<"), (">", "<="), ("<", ">="), (">", "=="), ("<", "=="), ("==", "!="))}
        return False

    def exits(self, reads, sides, ids) -> None:
        both = len(set(sides)) == 2
        for r in reads:
            self.current = o = r.order
            now = o.args.get("immediately")
            if now is not None and not isinstance(now.val, bool):
                self.refuse(o, "P0307", "`immediately` must be a constant", now.span, "here")
            if o.kind == "close":
                name = self.text(o, "id")
                if name not in ids:
                    self.refuse(o, "P0307", f"`strategy.close` of an entry named {name!r}, which the script doesn't "
                                            "place", None, "no such entry")
                if both or len(ids) > 1:
                    self.refuse(o, "P0307", "`strategy.close` of one entry in a script that has several", None,
                                "closes only that entry", ["`strategy.close_all()` closes whatever is open"])
            self.held(r, sides)
            if r.gates:
                self.refuse(o, "P0109", "a limit on the dates of an exit", r.gates[0][0], "only read on entries")
            c = self.condition("leave", r.conds, o)
            (self.plan.on_close if now is not None and now.val else self.plan.exits).append(c)

    def held(self, r: _Read, sides) -> None:
        """The guards of an exit: being in a position goes without saying."""
        for kind, span in r.guards:
            if not (kind == IN or kind == LONG and set(sides) == {1} or kind == SHORT and set(sides) == {-1}):
                self.refuse(r.order, "P0307", f"an exit only while {kind}", span, "this guard",
                            ["an exit may be guarded by being in a position"])

    # --- strategy.exit ---
    def brackets(self, reads, entries, entry_vars, sides, ids, flat) -> None:
        if not reads:
            return
        placed = [r for r in reads if self.beside(r, entries) is not None]
        if len(placed) == len(reads):
            return self.placed(reads, entries, entry_vars, flat)
        if placed:
            self.current = o = next(r for r in reads if r not in placed).order
            self.refuse(o, "P0307", "some exits are placed with their entry and others aren't", None, "not with an entry")
        self.reissued(reads, sides, ids)

    @staticmethod
    def beside(r: _Read, entries) -> int | None:
        """The entry in the same block as this exit, before it."""
        name = r.order.args.get("from_entry")
        found = None
        for i, x in enumerate(entries):
            same = x.order.block is r.order.block and x.order.path == r.order.path and x.at < r.at \
                and "when" not in x.order.args and "when" not in r.order.args and r.order.path
            if same and (name is None or name.op == "nan" or name.val == x.order.args["id"].val):
                if found is not None:
                    return None
                found = i
        return found

    def placed(self, reads, entries, entry_vars, flat) -> None:
        plan = self.plan
        for i, a in enumerate(entries):
            for b in entries[i + 1:]:
                if a.order.args["direction"].data == b.order.args["direction"].data and not self.exclude(a, b):
                    self.refuse(b.order, "P0307", "two entries on one side that can come on the same bar", None,
                                f"beside the one at line {a.order.span.line}", ["which one's exit applies isn't clear"])
        stops, targets = {}, {}
        for r in reads:
            self.current = o = r.order
            i = self.beside(r, entries)
            if not flat[i]:
                self.refuse(o, "P0307", "an exit placed with an entry that has no flat guard", None,
                            "a later signal would move these levels",
                            ["add `strategy.position_size == 0` to the entry's condition; that changes the script"])
            if i in stops:
                self.refuse(o, "P0307", "two exits for one entry", None, "a second `strategy.exit`")
            for name, into in (("stop", stops), ("limit", targets)):
                e = o.args.get(name)
                into[i] = None if e is None or e.op == "nan" else self.make(
                    f"{'stop' if name == 'stop' else 'target'}_price", self.level(o, name), o)
            if stops[i] is None and targets[i] is None:
                self.refuse(o, "P0307", "`strategy.exit` without `stop` or `limit`", None, "no level")
        for found, into in ((stops, plan.stop), (targets, plan.target)):
            if any(v is not None for v in found.values()):
                into += [(c, found.get(i)) for i, c in enumerate(entry_vars)]

    def reissued(self, reads, sides, ids) -> None:
        """Levels relative to the entry price, given again on every bar in the position."""
        found = []
        for r in reads:
            self.current = o = r.order
            name = self.text(o, "from_entry")
            if name is not None and (name not in ids or len(ids) > 1 and len(reads) == 1):
                self.refuse(o, "P0307", f"an exit for the entry {name!r} only", None, "`from_entry`")
            if r.gates:
                self.refuse(o, "P0109", "a limit on the dates of an exit", r.gates[0][0], "only read on entries")
            on = set(sides)
            if self.plan.policy == "reverse" and (name is None or not {LONG, SHORT} & {k for k, _ in r.guards}):
                self.refuse(o, "P0307", "an exit that could reach the entry that reverses the position", None,
                            "names no entry" if name is None else "not guarded by its side",
                            ["write one exit for each side: `if strategy.position_size > 0`, then `strategy.exit(..., "
                             'from_entry = "the long entry", ...)`, and the same for shorts'])
            for kind, span in r.guards:
                if kind in (LONG, SHORT):
                    on &= {1 if kind == LONG else -1}
                elif kind != IN:
                    self.refuse(o, "P0307", f"an exit only while {kind}", span, "this guard")
            if name is not None and len(ids[name]) == 1:
                on &= ids[name]
            levels = {}
            for arg in ("stop", "limit"):
                e = o.args.get(arg)
                if e is not None and e.op != "nan":
                    levels[arg] = self.relative(o, arg, on)
            if not levels:
                self.refuse(o, "P0307", "`strategy.exit` without `stop` or `limit`", None, "no level")
            checks = self.checks(r, levels)
            found.append((on, levels, checks, o))
        covered = [s for on, *_ in found for s in on]
        if sorted(covered) != sorted(set(sides)):
            self.current = o = found[-1][3]
            self.refuse(o, "P0307", "an exit for one side only, or two for the same side", None,
                        "every side needs exactly one")
        first = found[0]
        for other in found[1:]:
            if {k: (s, key(e)) for k, (s, e) in first[1].items()} != {k: (s, key(e)) for k, (s, e) in other[1].items()} \
                    or sorted(map(repr, map(key, first[2]))) != sorted(map(repr, map(key, other[2]))):
                self.current = other[3]
                self.refuse(other[3], "P0307", "exits at different distances for longs and shorts", None,
                            f"differs from line {first[3].span.line}")
        _, levels, checks, o = first
        for arg, (sign, e) in levels.items():
            e = E("neg", (e,), span=e.span) if sign < 0 else e
            guards = [c for c in checks if len(levels) > 1 or key(c) != key(levels[arg][1])]
            if guards:
                c = None
                for g in guards:
                    one = E("not", (E("fn", (g,), ("na", T.FUNCTIONS["na"][0]), g.span),), span=g.span)
                    c = one if c is None else E("and", (c, one), span=g.span)
                e = E("if", (c, e, nan()), span=e.span)
            v = self.make("stop_r" if arg == "stop" else "target_r", e, o)
            setattr(self.plan, "stop_r" if arg == "stop" else "target_r", v)

    def relative(self, o, arg, on) -> tuple:
        """(sign, r) where the level is ``entry * (1 + side * sign * r)``."""
        e, span = self.expand(o.args[arg]), o.args[arg].span
        help_ = ["a level relative to the entry price is read: `strategy.position_avg_price * (1 - r)`"]

        def no():
            if any(x.op == "pos" and x.data != AVERAGE or x.op == "src" and x.data in CLOCK
                   for x in walk(e)):
                raise Refusal(self.why(e, span))
            self.refuse(o, "P0307", "an exit that is neither placed with its entry nor relative to the entry price",
                        span, "this level", help_)

        if e.op != "*":
            no()
        a, b = e.args
        if a.op != "pos":
            a, b = b, a
        if a.op != "pos" or a.data != AVERAGE or b.op not in ("+", "-") or tainted(b.args[0]) \
                or b.args[0].op != "num" or b.args[0].val != 1:
            no()
        sign, r = 1 if b.op == "+" else -1, b.args[1]
        sided = [0]

        def strip(x):
            """The factor without the position's side in it."""
            nonlocal sign
            if self.side(x):
                sided[0] += 1
                sign *= self.side(x)
                return None
            if x.op == "neg":
                sign = -sign
                return strip(x.args[0])
            if x.op == "*" and tainted(x):
                p, q = strip(x.args[0]) if tainted(x.args[0]) else x.args[0], x.args[1]
                q = strip(q) if tainted(q) else q
                return q if p is None else p if q is None else E("*", (p, q), span=x.span)
            if x.op == "/" and tainted(x.args[0]) and not tainted(x.args[1]):
                p = strip(x.args[0])
                return E("/", (p if p is not None else num(1.0, x.span), x.args[1]), span=x.span)
            return x

        r = strip(r)
        if r is None:
            r = num(1.0, span)
        if tainted(r) or sided[0] > 1:
            no()
        if not sided[0]:
            if len(on) != 1:
                self.refuse(o, "P0307", "one distance for longs and shorts without the position's side", span,
                            "this level is on the wrong side of a short", help_)
            sign *= next(iter(on))
        return sign, r

    def side(self, e: E) -> int:
        """1 for ``position_size > 0 ? 1 : -1``, -1 for its negative, 0 for anything else."""
        if e.op == "fn" and e.data[0] == "math.sign" and e.args[0].op == "pos" and e.args[0].data == SIZE:
            return 1
        if e.op != "if" or any(x.op != "num" or isinstance(x.val, bool) for x in e.args[1:]):
            return 0
        kind = self.guard(e.args[0], False)
        a, b = e.args[1].val, e.args[2].val
        if (a, b) == (1, -1):
            return {LONG: 1, NOT_SHORT: 1, SHORT: -1, NOT_LONG: -1}.get(kind, 0)
        if (a, b) == (-1, 1):
            return {LONG: -1, NOT_SHORT: -1, SHORT: 1, NOT_LONG: 1}.get(kind, 0)
        return 0

    def checks(self, r: _Read, levels: dict) -> list:
        """The values an exit's ``not na(...)`` guards test. Any other condition is refused, and so is a level that
        can go back to na without one: TradingView would then drop the order, and Weir would keep it."""
        inside = {key(x): x for _, e in levels.values() for x in walk(e)}
        out = []
        for e, neg in self.plain(r.conds):
            x = e.args[0] if neg and e.op == "fn" and e.data[0] == "na" else None
            if x is None or key(x) not in inside or not self.stable(x):
                self.refuse(r.order, "P0307", "an exit given again only on some bars", e.span, "this condition",
                            ["only `not na(...)` of its own distance is read"])
            out.append(x)
        for arg, (_, e) in levels.items():
            free = {id(v) for x in out for v in variables(x)} | {key(x) for x in out}
            if not self.steady(e, free):
                self.refuse(r.order, "P0307", "an exit whose distance can be na", r.order.args[arg].span,
                            "TradingView drops the exit on those bars", ["guard it with `if not na(...)`"])
        return out

    def plain(self, conds) -> list:
        out, stack = [], list(conds)
        while stack:
            e, neg = stack.pop()
            if e.op == "not":
                stack.append((e.args[0], not neg))
            elif e.op == ("or" if neg else "and"):
                stack += [(a, neg) for a in e.args]
            elif e.op == "var" and e.data.is_cond:
                stack.append((self.sets[id(e.data)][0].expr, neg))
            else:
                out.append((e, neg))
        return out

    def steady(self, e: E, checked: set, depth: int = 0) -> bool:
        """Whether a value stays defined once it is, on data without gaps."""
        if key(e) in checked or e.cls is not None:
            return True
        if e.op == "var":
            sets = self.sets.get(id(e.data), ())
            if id(e.data) in checked:
                return True
            return len(sets) == 1 and isinstance(sets[0], Set) and not e.data.mode and not sets[0].path and depth < 50 and \
                self.steady(sets[0].expr, checked, depth + 1)
        if e.op in ("src", "cal", "session"):
            return True
        if e.op == "tf":
            return e.data[1] != "gaps" and self.steady(e.args[0], checked, depth)
        if e.op in ("+", "-", "*", "neg", "minmax"):
            return all(self.steady(a, checked, depth) for a in e.args)
        if e.op == "/":
            b = e.args[1]
            return self.steady(e.args[0], checked, depth) and (
                b.cls is not None or b.op == "src" and isinstance(b.data, str) and T.SERIES.get(b.data) == "Price")
        if e.op == "hist":
            return self.steady(e.args[0], checked, depth)
        return e.op == "fn" and e.data[0] in ("ta.sma", "ta.ema", "ta.rma", "ta.wma", "ta.atr", "ta.rsi", "ta.stdev",
                                             "ta.highest", "ta.lowest", "math.abs") and all(
            self.steady(a, checked, depth) for a in e.args)


__all__ = ["Orders", "Plan", "Settings", "key", "settings", "tainted"]
