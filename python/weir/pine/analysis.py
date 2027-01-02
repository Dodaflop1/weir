"""From the parsed script to a flat list of assignments and orders (design 0033, §4.1): names resolved, constants
folded, functions written out where they are called, and every construct Weir can't follow marked where it stands.

Nothing is refused here. A construct that can't be translated becomes a ``bad`` expression that holds its
diagnostic, so that one in display code costs nothing (``slice_script`` keeps only what reaches an order).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from ..durations import parse as parse_duration
from . import parser as P
from . import tables as T
from .diagnostics import REALTIME, PineDiagnostic
from .lexer import PineSyntaxError, Span

MAX_STATEMENTS = 5000   # after functions are written out
MAX_CALLS = 20000       # of the script's own functions
MAX_SIZE = 20000        # names, numbers and operators of one expression, with what it stands for written out
MAX_TEXT = 10000        # characters of one text
MAX_CHAIN = 50          # `else if`s on a loop's variable
CHAIN = 8               # conditions of an `else if` chain before they get one name
MAX_PASSES = 1000       # of one loop at the inputs' defaults, nested loops multiplied

RANK = {None: 9, "lit": 0, "input": 1, "loop": 2}


@dataclass(eq=False)
class Var:
    """A variable of the script, or one the importer makes for a condition or a block's value."""
    pine: str
    span: Span
    mode: str = ""                 # "", "var" or "varip"
    always: bool = True            # assigned on every bar, so its history has every bar
    depth: int = 0                 # how many series conditions it was declared under
    is_input: bool = False
    is_cond: bool = False          # an `if`'s condition
    title: str = ""
    default: object = None
    made: bool = False             # not in the script
    current: tuple | None = None   # (class, value) while it holds an import-time constant
    expr: object = None            # the constant's expression, for the inputs it reads
    loop: int = 0                  # how many loops it lives in
    counter: bool = False          # a loop's own variable
    fixed: bool = False            # an input that is never an argument of `make` (a name, a series)
    loop_only: bool = False        # a condition on a loop's variable: Python's own, not a series
    name: str = ""                 # its name in the output
    problem: object = None         # why an input was refused
    low: object = None             # the least and the greatest value an input can be given, or the list of them
    high: object = None
    options: tuple | None = None


@dataclass(eq=False)
class E:
    """An expression. ``cls`` is None for a series, else how constant it is; ``val`` its value at the defaults."""
    op: str
    args: tuple = ()
    data: object = None
    span: Span | None = None
    cls: str | None = None
    val: object = None
    ver: object = None             # of a variable: which assignment it reads (ssa.py)
    size: int = field(default=1, init=False, repr=False)

    def __post_init__(self):
        """Every tree is built here, so none can grow past what the passes over it can walk: a few lines that each use
        the one before twice would double it each time."""
        for a in self.args:
            self.size += a.size
        if self.op == "hist":
            self.size += self.data.size
        if self.size > MAX_SIZE:
            raise PineSyntaxError(f"a calculation of more than {MAX_SIZE:,} parts, once the functions and variables it "
                                  "uses are written out", self.span or Span(1, 0, 1, 1), "too large to write out", "P0106")


@dataclass(eq=False)
class Set:
    var: Var
    expr: E
    path: tuple                    # ((condition variable, negated), ...)
    origin: P.Node
    span: Span
    declares: bool = False


@dataclass(eq=False)
class Loop:
    var: Var
    start: E
    stop: E
    step: E | None
    body: list
    origin: P.Node
    span: Span
    writes: list = field(default_factory=list)


@dataclass(eq=False)
class Order:
    kind: str
    args: dict
    path: tuple
    origin: P.Node
    span: Span
    block: object = None           # the block it stands in: two orders of one block share it


@dataclass
class Fold:
    """A branch taken on an input's default (P0904)."""
    inputs: list
    origin: P.Node | None
    vars: list
    orders: bool
    span: Span


@dataclass
class Options:
    tick: float | None = None
    point_value: float | None = None
    bar: str | None = None
    calendar: str | None = None
    tz: str | None = None
    session: str | None = None


def bad(code, message, span, label="", help_=(), notes=()) -> E:
    return E("bad", data=PineDiagnostic(code, message, span, label, list(help_), list(notes)), span=span)


def num(value, span=None, cls="lit") -> E:
    return E("num", data=value, span=span, cls=cls, val=value)


def nan(span=None) -> E:
    return E("nan", span=span)


def walk(e: E):
    stack = [e]
    while stack:
        x = stack.pop()
        yield x
        stack.extend(reversed(x.args))
        if x.op == "hist":
            stack.append(x.data)


def bads(e: E) -> list:
    return [x.data for x in walk(e) if x.op == "bad"]


def variables(e: E) -> list:
    return [x.data for x in walk(e) if x.op == "var"]


def inputs_of(e: E) -> list:
    """The inputs a constant expression reads, through other constants."""
    out, stack, seen = [], [e], set()
    while stack:
        for v in variables(stack.pop()):
            if id(v) in seen:
                continue
            seen.add(id(v))
            if v.is_input or v.fixed:
                out.append(v)
            elif v.expr is not None:
                stack.append(v.expr)
    return out


# --- what a piece of the tree holds, without translating it --------------------------------
def blocks_of(node) -> list:
    if isinstance(node, P.If):
        return [b for _, b in node.branches] + ([node.other] if node.other is not None else [])
    if isinstance(node, (P.For, P.ForIn, P.While)):
        return [node.body]
    if isinstance(node, P.Switch):
        return [b for _, b in node.cases]
    return []


def leaves(body: list) -> list:
    """The leaf statements of a block, in order: assignments, declarations and calls, function bodies included."""
    out = []
    for s in body:
        if isinstance(s, P.STRUCTURES):
            for b in blocks_of(s):
                out += leaves(b)
        elif isinstance(s, P.FuncDef):
            out += leaves(s.body)
        elif not isinstance(s, (P.TypeDef, P.Import, P.Jump)):
            out.append(s)
            if isinstance(getattr(s, "value", None), P.STRUCTURES):
                for b in blocks_of(s.value):
                    out += leaves(b)
    return out


def assigned(body: list) -> set:
    return {s.name for s in leaves(body) if isinstance(s, P.Assign)}


def _calls(node):
    """Every call under a statement or an expression, blocks included."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, list):
            stack.extend(n)
        elif isinstance(n, P.Call):
            yield n
            stack.extend(P.children(n))
        elif isinstance(n, P.If):
            stack.extend([c for c, _ in n.branches])
            stack.extend(blocks_of(n))
        elif isinstance(n, P.Switch):
            stack.extend([n.subject] if n.subject else [])
            stack.extend([c for c, _ in n.cases if c is not None])
            stack.extend(blocks_of(n))
        elif isinstance(n, P.For):
            stack.extend([x for x in (n.start, n.stop, n.step) if x is not None])
            stack.append(n.body)
        elif isinstance(n, P.While):
            stack.extend([n.cond, n.body])
        elif isinstance(n, P.ForIn):
            stack.extend([n.value, n.body])
        elif isinstance(n, (P.Decl, P.TupleDecl, P.Assign, P.ExprStmt)):
            stack.append(n.value)
        elif isinstance(n, P.FuncDef):
            stack.append(n.body)
        elif isinstance(n, P.Node):
            stack.extend(P.children(n))


def is_order(name: str) -> bool:
    return name in T.ORDER_ARGS or name in ("strategy.order", "strategy.cancel", "strategy.cancel_all") \
        or name.startswith("strategy.risk.")


def places_orders(node, functions=None) -> bool:
    """Whether running this could place an order, through the script's own functions too."""
    seen, stack = set(), [node]
    while stack:
        for c in _calls(stack.pop()):
            if isinstance(c.func, P.Name):
                if is_order(c.func.id):
                    return True
                f = (functions or {}).get(c.func.id)
                if f is not None and c.func.id not in seen:
                    seen.add(c.func.id)
                    stack.append(f.body)
    return False


class _Fold(Exception):
    """A constant that can't be computed (a division by zero, say)."""


def _constant(op, a, b=None, truncate=False):
    try:
        if op == "+":
            if isinstance(a, str) and len(a) + len(b) > MAX_TEXT:
                raise _Fold(f"a text of more than {MAX_TEXT:,} characters")
            r = a + b
        elif op == "-":
            r = a - b
        elif op == "*":
            r = a * b
        elif op == "/":
            if b == 0:
                raise _Fold("a division by zero")
            r = a / b
            if truncate:
                q = abs(a) // abs(b)
                r = q if (a < 0) == (b < 0) else -q
        elif op == "%":
            raise _Fold("`%`")
        else:
            r = {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
    except (OverflowError, TypeError) as ex:
        raise _Fold(str(ex)) from None
    if isinstance(r, float) and not math.isfinite(r) or isinstance(r, int) and abs(r) > 2 ** 53:
        raise _Fold("a number out of range")
    return r


COMPARE = ("==", "!=", "<", ">", "<=", ">=")


class Analyzer:
    """One script. ``statements`` is the result; ``warnings`` and ``folds`` are what it noted on the way."""

    def __init__(self, script: P.Script, options: Options):
        self.script, self.options = script, options
        self.version = script.version
        self.scopes: list[dict] = [{}]
        self.functions: dict[str, P.FuncDef] = {}
        self.overloaded: set[str] = set()
        self.statements: list = []
        self.out = self.statements
        self.path: tuple = ()
        self.reason: tuple | None = None    # (words, span): why this code runs only on some bars
        self.loops = 0
        self.calls = 0
        self.uncompiled: list = []          # what Pine's own compiler refuses, whether or not an order needs it
        self.passes = 1
        self.stack: list[str] = []          # the functions being written out
        self.folds: list[Fold] = []
        self.warnings: list[PineDiagnostic] = []
        self.inputs: list[Var] = []
        self.declaration: P.Call | None = None
        self.origin: P.Node | None = None
        self.count = 0
        self.block: object = object()

    # --- statements ----------------------------------------------------------------------
    def run(self) -> None:
        defined = [s for s in self.script.body if isinstance(s, P.FuncDef)]
        for s in defined:
            if s.name in self.functions:
                self.overloaded.add(s.name)
            if not s.method:
                self.functions.setdefault(s.name, s)
        by_name = {s.name: s for s in defined}
        called = {(c.func.id.split(".")[-1] if isinstance(c.func, P.Name) else c.func.name)
                  for c in _calls(self.script.body) if isinstance(c.func, (P.Name, P.Attr))}
        for s in defined:                   # refused wherever it is called from, a plot's argument included
            if s.name in called and places_orders(s.body, by_name):
                at = Span(s.span.line, s.span.col, s.span.line, s.span.col + len(s.name))
                self.emit(Order("refused", {"bad": bad("P0106", f"the function `{s.name}` places orders", at, "defined here", [
                    "write its orders at the top level of the script"])}, (), s, s.span))
        self.body(self.script.body)

    def emit(self, stmt) -> None:
        self.count += 1
        if self.count > MAX_STATEMENTS:
            raise PineSyntaxError(f"a script of more than {MAX_STATEMENTS:,} statements, once its functions are written "
                                  "out", stmt.span, "too large to write out", "P0106")
        self.out.append(stmt)

    def body(self, body: list, wanted=False) -> E | None:
        """A block's statements; its value (what its last statement gives), for a block used as one."""
        last = None
        for i, s in enumerate(body):
            last = self.statement(s, wanted=wanted and i == len(body) - 1)
        return last

    def scoped(self, body: list, wanted=False) -> E | None:
        self.scopes.append({})
        block, self.block = self.block, object()
        try:
            return self.body(body, wanted)
        finally:
            self.scopes.pop()
            self.block = block

    def statement(self, s, wanted=False) -> E | None:
        outer = self.origin
        if not isinstance(s, (P.If, P.For, P.FuncDef)):
            self.origin = s
        try:
            return self._statement(s, wanted)
        finally:
            self.origin = outer

    def _statement(self, s, wanted):
        if isinstance(s, P.Decl):
            return self.declare(s)
        if isinstance(s, P.Assign):
            return self.assign(s)
        if isinstance(s, P.TupleDecl):
            return self.tuple(s)
        if isinstance(s, P.ExprStmt):
            return self.expression(s, wanted)
        if isinstance(s, P.If) and wanted:       # the value of the block it ends
            v = Var("block", s.span, always=self.reason is None and not self.loops, depth=len(self.path), loop=self.loops,
                    made=True)
            self.structure_value(s, v, s.span, origin=s)
            return self.read(v, s.span)
        if isinstance(s, P.If):
            return self.if_(s, None)
        if isinstance(s, P.For):
            e = self.for_(s)
            return bad("P0103", "a loop used as a value", s.span, "assign inside the loop instead") if wanted else e
        if isinstance(s, (P.While, P.ForIn, P.Switch, P.Jump)):
            return self.refused_structure(s)
        return None    # a function (written out where it is called), a type, an import

    def lookup(self, name: str) -> Var | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def new(self, name: str, span: Span, **kw) -> Var:
        v = Var(name, span, always=self.reason is None and not self.loops, depth=len(self.path), loop=self.loops, **kw)
        self.scopes[-1][name] = v
        return v

    def again(self, name: str, span: Span) -> E | None:
        """The refusal of a second declaration in one block, which Pine doesn't compile."""
        if name in self.scopes[-1]:
            e = bad("P0002", f"`{name}` is declared twice", span, f"first at line {self.scopes[-1][name].span.line}",
                    ["write `:=` to change it"])
            self.uncompiled.append(e.data)
            return e
        return None

    def set(self, var: Var, e: E, span: Span, declares=False, origin=None) -> None:
        """Emits an assignment and keeps track of whether the variable still holds a constant."""
        constant = e.cls is not None and var.mode == "" and len(self.path) == var.depth and self.loops == var.loop
        var.current = (e.cls, e.val) if constant else None
        var.expr = e if constant else None
        self.emit(Set(var, e, self.path, origin or self.origin, span, declares))

    def declare(self, s: P.Decl) -> E:
        if (e := self.again(s.name, s.name_span or s.span)) is not None:
            return e
        if isinstance(s.value, P.Call) and isinstance(s.value.func, P.Name) and s.mode == "" and (
                s.value.func.id == "input" or s.value.func.id.startswith("input.")) and not self.stack:
            return self.input(s)
        if s.mode:
            return self.persistent(s)
        if isinstance(s.value, P.STRUCTURES):
            v = Var(s.name, s.name_span or s.span, always=self.reason is None and not self.loops, depth=len(self.path),
                    loop=self.loops)
            self.structure_value(s.value, v, s.span)
            self.scopes[-1][s.name] = v
        else:
            e = self.ex(s.value)
            v = self.new(s.name, s.name_span or s.span)
            self.set(v, e, s.span, declares=True)
        return self.read(v, s.span)

    def persistent(self, s: P.Decl) -> E:
        """``var`` and ``varip``."""
        where = self.reason
        if s.mode == "varip":
            self.warn("P0922", "`varip` keeps a value between the updates of one real-time bar", s.span, "read as `var`",
                      [REALTIME])
        if isinstance(s.value, P.STRUCTURES):
            e = bad("P0103", "a `var` that starts from a block", s.value.span, "write the block out above it")
        else:
            # the first value is computed once, on the first bar
            before, self.reason = self.reason, ("a `var`'s first value, which runs once", s.span)
            e = self.ex(s.value)
            self.reason = before
        if self.stack:
            e = bad("P0106", f"the function `{self.stack[-1]}` keeps a `var` of its own", s.span,
                    f"`{s.name}` lives from bar to bar", ["declare it outside the function"])
        elif where is not None:
            e = bad("P0110", f"a `var` {where[0]} starts on the first bar that reaches it", s.span,
                    "declared where only some bars run", ["declare it at the top level"])
        elif self.loops:
            e = bad("P0103", "a `var` inside a loop", s.span, "lives from bar to bar", ["declare it above the loop"])
        v = self.new(s.name, s.name_span or s.span, mode="var")
        v.always = self.reason is None and not self.loops
        self.emit(Set(v, e, self.path, self.origin, s.span, True))
        return self.read(v, s.span)

    def assign(self, s: P.Assign) -> E:
        v = self.lookup(s.name)
        if v is None:
            e = bad("P0002", f"`{s.name}` is assigned before it is declared", s.span, "not declared")
            self.uncompiled.append(e.data)
            return e
        if v.is_input or v.counter:
            what = "an input" if v.is_input else "a loop's variable"
            self.set(v, bad("P0109", f"`{s.name}` is {what} and is assigned again", s.span, "assigned here"), s.span)
            return self.read(v, s.span)
        if isinstance(s.value, P.STRUCTURES):
            if s.op != ":=":
                self.set(v, bad("P0103", f"`{s.op}` with a block", s.span, "write the block out above it"), s.span)
            else:
                tmp = Var(s.name, s.span, always=self.reason is None and not self.loops, depth=len(self.path),
                          loop=self.loops, made=True)
                self.structure_value(s.value, tmp, s.span)
                self.set(v, self.read(tmp, s.value.span), s.span)
            return self.read(v, s.span)
        e = self.ex(s.value)
        if s.op != ":=":
            e = self.binary(s.op[0], self.read(v, s.span), e, s.span)
        self.set(v, e, s.span)
        return self.read(v, s.span)

    def tuple(self, s: P.TupleDecl) -> E:
        if isinstance(s.value, P.STRUCTURES):
            e = bad("P0103", "several values from a block", s.value.span, "assign them one by one")
        else:
            e = self.ex(s.value)
        items = [None] * len(s.names)
        if e.op == "tuple" and len(e.args) == len(items):
            items = list(e.args)
        elif e.op == "fn" and e.data[1].outputs == len(items):
            items = [E("item", (e,), i, s.span) for i in range(len(items))]
        elif e.op == "bad":
            items = [e] * len(items)
        else:
            items = [bad("P0104", "the number of names doesn't match the values", s.span, "here")] * len(items)
        for (name, span), item in zip(s.names, items):
            if name == "_":
                continue
            if self.again(name, span) is not None:
                continue
            self.set(self.new(name, span), item, s.span, declares=True)
        return e

    def expression(self, s: P.ExprStmt, wanted) -> E | None:
        c = s.value
        if isinstance(c, P.Call) and isinstance(c.func, P.Name):
            name = c.func.id
            if name in ("strategy", "indicator", "study", "library"):
                if self.declaration is None:
                    self.declaration = c
                return None
            if is_order(name):
                self.order(name, c, s)
                return None
            if self.is_display(name):
                return None
            target = None                       # a call that changes an object
            if name.split(".")[0] in T.OBJECT_NAMESPACES and c.args and isinstance(c.args[0], P.Name):
                target = self.lookup(c.args[0].id)
            elif "." in name:
                target = self.lookup(name.split(".")[0])
            if target is not None:
                self.emit(Set(target, self.no_objects(name, c.span), self.path, self.origin, s.span))
                return None
            if name == "runtime.error":
                self.emit(Order("refused", {"bad": bad("P0109", "`runtime.error` stops the script", c.span, "Weir can't stop", [
                    "remove it, or the condition around it"])}, self.path, self.origin, s.span))
                return None
            if name.startswith("strategy."):
                self.emit(Order("refused", {"bad": bad("P0305", f"`{name}` doesn't translate", c.span, "this order")},
                                self.path, self.origin, s.span))
                return None
        return self.ex(c) if wanted else None   # a value nothing takes has no effect

    def is_display(self, name: str) -> bool:
        first = name.split(".")[0]
        return (name in T.DISPLAY_CALLS or first in T.DISPLAY_NAMESPACES and "." in name) and self.lookup(first) is None

    # --- structures ----------------------------------------------------------------------
    def structure_value(self, node, var: Var, span: Span, origin=None) -> None:
        """A block used as a value: ``var`` starts as na and each branch sets it."""
        self.set(var, nan(span), span, declares=True, origin=origin)
        if isinstance(node, P.If):
            self.if_(node, var)
        else:
            e = self.refused_structure(node)
            self.set(var, e, span)

    def if_(self, node: P.If, var: Var | None) -> None:
        path, reason = self.path, self.reason
        words = "inside an `if`"

        def run(block):
            outer = self.origin
            value = self.scoped(block, wanted=var is not None)
            if var is not None:
                last = block[-1]
                self.origin = last if not isinstance(last, P.If) else outer
                self.set(var, value if value is not None else nan(node.span), last.span)
            self.origin = outer

        chain: list = []                         # the series conditions that didn't hold, since the last `otherwise`
        counters: list = []                      # those on a loop's variable: Python's own, never part of an `otherwise`
        left: Var | None = None                  # the last `otherwise`
        for i, (cond, block) in enumerate(node.branches):
            if len(chain) == CHAIN:              # one name for them, or each branch would repeat all those before it
                e = E("var", data=left, span=cond.span) if left is not None else None
                for c in chain:
                    e_ = E("not", (E("var", data=c, span=c.span),), span=c.span)
                    e = e_ if e is None else E("and", (e, e_), span=c.span)
                left = Var("otherwise", cond.span, always=chain[0].always, depth=len(path), loop=self.loops, made=True,
                           is_cond=True)
                self.set(left, e, cond.span, declares=True, origin=node)
                self.path, chain = (*path, *((c, True) for c in counters), (left, False)), []
            origin, self.origin = self.origin, node
            c = self.ex(cond)
            self.origin = origin
            if c.cls in ("lit", "input") and isinstance(c.val, bool):
                self.fold(c, node, node, var)
                if c.val:
                    run(block)
                    break
                continue
            cv = Var("cond", cond.span, always=self.reason is None and not self.loops, depth=len(self.path),
                     loop=self.loops, made=True, is_cond=True, loop_only=c.cls == "loop")
            if c.cls is not None and not isinstance(c.val, bool) and c.cls != "loop":
                c = bad("P0109", "a number used as a condition", cond.span, "compare it with a number")
            self.set(cv, c, cond.span, declares=True, origin=node)
            before = self.path
            self.path = (*before, (cv, False))
            if c.cls != "loop":
                self.reason = (words, cond.span)
            run(block)
            self.path = (*before, (cv, True))
            (counters if cv.loop_only else chain).append(cv)
            if len(counters) > MAX_CHAIN:        # each becomes Python's own, inside the one before
                raise PineSyntaxError(f"more than {MAX_CHAIN} `else if` on a loop's variable", cond.span,
                                      "too long to write out", "P0106")
        else:
            if node.other is not None:
                run(node.other)
        self.path, self.reason = path, reason

    def fold(self, c: E, node, origin, var: Var | None = None) -> None:
        """Records that a branch was chosen on inputs' defaults."""
        found = inputs_of(c)
        if not found:
            return
        names, orders = [var] if var is not None else [], False
        if isinstance(node, P.If):
            for b in blocks_of(node):
                names += [v for v in (self.lookup(n) for n in assigned(b)) if v is not None]
                orders = orders or places_orders(b, self.functions)
        self.folds.append(Fold(found, origin, names, orders, node.span))

    def for_(self, node: P.For) -> E | None:
        a, b = self.ex(node.start), self.ex(node.stop)
        step = self.ex(node.step) if node.step is not None else None
        outer = [v for v in (self.lookup(n) for n in sorted(assigned(node.body))) if v is not None]
        problem = self.loop_problem(node, a, b, step, outer)
        if problem is not None:
            self.give_up(node, problem, outer)
            return problem
        for v in outer:
            v.current = v.expr = None
        i = Var(node.var, node.span, always=False, depth=len(self.path), counter=True, loop=self.loops + 1)
        i.current = ("loop", None)
        out, self.out = self.out, []
        passes = self.passes
        if a.val is not None and b.val is not None:
            self.passes *= abs(b.val - a.val) // (step.val if step else 1) + 1
        self.loops += 1
        self.scopes.append({node.var: i})
        try:
            self.scoped(node.body)
        finally:
            self.scopes.pop()
            self.loops -= 1
            self.passes = passes
            body, self.out = self.out, out
        self.emit(Loop(i, a, b, step, body, node, node.span, outer))
        for v in outer:
            v.current = v.expr = None
        return None

    def loop_problem(self, node, a, b, step, outer) -> E | None:
        where = Span(node.span.line, node.span.col, node.span.line, node.stop.span.end_col)
        for e in (a, b, step):
            if e is not None and bads(e):
                return e
            if e is not None and (e.cls not in ("lit", "input") or not isinstance(e.val, int) or isinstance(e.val, bool)):
                return bad("P0103", "a loop whose bounds change from bar to bar" if e.cls is None else
                           "a loop whose bounds depend on the loop around it" if e.cls == "loop" else
                           "a loop whose bounds aren't whole numbers", e.span, "must be a whole number or an input")
        read = {x.id for part in (node.start, node.stop, node.step) if part is not None for x in P.walk(part)
                if isinstance(x, P.Name)}
        if read & assigned(node.body):
            return bad("P0103", f"a loop that changes its own bound `{sorted(read & assigned(node.body))[0]}`", where,
                       "v6 reads the bound again on each pass")
        if any(isinstance(s, P.Jump) for s in self._jumps(node.body)):
            return bad("P0103", "a loop that `break`s or `continue`s", where, "this loop")
        if places_orders(node.body, self.functions):
            return bad("P0103", "a loop that places orders", where, "this loop")
        held = [v.pine for v in outer if v.mode]
        if held:
            return bad("P0103", f"a loop that changes `{held[0]}`, which lives from bar to bar", where, "this loop",
                       ["sum over the loop in a plain variable, then assign it to the `var` below"])
        if step is not None and step.val is not None and step.val < 1:
            return bad("P0103", "a loop step must be at least 1", step.span, "here")
        if a.val is not None and b.val is not None:
            n = abs(b.val - a.val) // (step.val if step else 1) + 1
            if n * self.passes > MAX_PASSES:
                return bad("P0103", f"a loop of more than {MAX_PASSES} passes", where, "this loop")
        return None

    @staticmethod
    def _jumps(body):
        for s in body:
            yield s
            for b in blocks_of(s) if not isinstance(s, (P.For, P.ForIn, P.While)) else []:
                yield from Analyzer._jumps(b)

    def give_up(self, node, problem: E, outer: list) -> None:
        """A structure that can't be translated: what it assigns is refused, and so are its orders."""
        inside = leaves(node.body) if hasattr(node, "body") else [x for b in blocks_of(node) for x in leaves(b)]
        for v in outer:
            v.current = v.expr = None
            for s in [x for x in inside if isinstance(x, P.Assign) and x.name == v.pine] or [self.origin or node]:
                self.emit(Set(v, problem, self.path, s, node.span))
        if places_orders(node, self.functions):
            for s in [x for x in inside if places_orders(x, self.functions)]:
                self.emit(Order("refused", {"bad": problem}, self.path, s, s.span))

    def refused_structure(self, node) -> E:
        word = {P.While: "while", P.ForIn: "for ... in", P.Switch: "switch"}.get(type(node), "for")
        if isinstance(node, P.Jump):
            return bad("P0103", f"`{node.word}`", node.span, "here")
        if isinstance(node, P.For):
            return bad("P0103", "a loop used as a value", node.span, "assign inside the loop instead")
        first = Span(node.span.line, node.span.col, node.span.line, node.span.col + len(word.split()[0]))
        help_ = {"switch": ["write it as `if` / `else if`, or as a chain of `?:`"],
                 "while": ["a `for` loop with a fixed range translates"]}.get(word, [])
        problem = bad("P0103", f"`{word}` doesn't translate", first, "here", help_)
        names = assigned([node])
        self.give_up(node, problem, [v for v in (self.lookup(n) for n in sorted(names)) if v is not None])
        return problem

    # --- orders ----------------------------------------------------------------------------
    def order(self, name: str, c: P.Call, s) -> None:
        def refuse(e):
            self.emit(Order("refused", {"bad": e}, self.path, self.origin, s.span, self.block))

        if self.stack:
            return refuse(bad("P0106", f"the function `{self.stack[-1]}` places orders", c.span, "an order"))
        if name not in T.ORDER_ARGS:
            return refuse(bad("P0305", f"`{name}` doesn't translate", c.span, "this order"))
        names = T.ORDER_ARGS[name]
        safe = {"strategy.entry": 5, "strategy.exit": 8, "strategy.close": 1}.get(name, 0)
        if len(c.args) > safe:
            return refuse(bad("P0307", f"`{name}` with more than {safe} unnamed arguments", c.args[safe].span,
                              "name this argument", ["their order differs between Pine versions"]))
        given = dict(zip(names, c.args))
        for k, v in c.kwargs.items():
            if k in given:
                return refuse(bad("P0002", f"`{k}` is given twice", v.span, "given again"))
            if k not in names and not (k == "when" and self.version == 5):
                return refuse(bad("P0002", f"`{name}` has no argument `{k}`", v.span, "unknown argument"))
            given[k] = v
        args = {}
        for k, v in given.items():
            if k in T.NO_EFFECT[name]:
                continue
            e = self.ex(v)
            if e.op == "nan" and k not in ("id", "direction", "stop", "limit"):
                continue                       # na is Pine's "not given"
            args[k] = e
        self.emit(Order(name.split(".")[1], args, self.path, self.origin, s.span, self.block))

    # --- inputs ----------------------------------------------------------------------------
    def input(self, s: P.Decl) -> E:
        c = s.value
        e = self.input_value(c)
        v = self.new(s.name, s.name_span or s.span)
        if e.cls is not None and not isinstance(e.val, (str, Stamp)) and e.op != "bad":
            v.is_input, v.default = True, e.val
            v.low, v.high, v.options = self.limits(c)
            title = c.kwargs.get("title") or (c.args[1] if len(c.args) > 1 else None)
            v.title = title.value if isinstance(title, P.Str) else ""
            v.current = ("input", e.val)
            self.inputs.append(v)
        elif e.cls is not None:
            e.cls = "input"
            v.current, v.expr, v.fixed = ("input", e.val), e, True
        elif e.op != "bad":
            v.fixed = True
        else:
            v.problem = e
        self.emit(Set(v, e, self.path, self.origin, s.span, True))
        return self.read(v, s.span)

    def input_value(self, c: P.Call) -> E:
        kind = c.func.id.partition(".")[2]
        names = T.INPUT_ARGS.get(kind)
        if names is None:
            return bad("P0105", f"`{c.func.id}` doesn't translate", c.span, "this input")
        if len(c.args) > 2 and isinstance(c.args[2], P.Tuple) and "options" in names:
            names = tuple(n for n in names if n not in ("minval", "maxval", "step"))
        elif kind in ("int", "float"):
            names = tuple(n for n in names if n != "options" or n in c.kwargs)
        if len(c.args) > len(names):
            return bad("P0002", f"`{c.func.id}` has no more than {len(names)} arguments", c.args[len(names)].span,
                       "one too many")
        given = dict(zip(names, c.args))
        for k, v in c.kwargs.items():
            if k in given or k not in T.INPUT_ARGS[kind]:
                return bad("P0002", f"`{k}` is given twice" if k in given else f"`{c.func.id}` has no argument `{k}`",
                           v.span, "given again" if k in given else "unknown argument")
            given[k] = v
        d = given.get("defval")
        if d is None or kind in ("symbol", "enum"):
            return bad("P0105", f"`{c.func.id}` doesn't translate", c.span, "this input")
        e = self.ex(d)
        if kind in ("", "source"):
            return e
        if e.cls is None and e.op != "bad":
            return bad("P0002", "an input's default must be a constant", d.span, "changes from bar to bar")
        if e.op != "bad" and (wrong := self.outside(e, given)) is not None:
            return wrong
        if kind == "float" and isinstance(e.val, int) and not isinstance(e.val, bool):
            return num(float(e.val), e.span)
        if kind == "color":
            return bad("P0105", "a colour", c.span, "this input")
        return e

    def limits(self, c: P.Call) -> tuple:
        """(least, greatest, options) of an accepted ``input.*``; None for what it doesn't say, or another input decides."""
        names = T.INPUT_ARGS[c.func.id.partition(".")[2]]
        listed = len(c.args) > 2 and isinstance(c.args[2], P.Tuple)
        names = [n for n in names if n not in (("minval", "maxval", "step") if listed else ("options",))]
        given = dict(zip(names, c.args)) | c.kwargs
        found = {k: self.ex(given[k]) for k in ("minval", "maxval", "options") if k in given}
        low, high = (found[k].val if k in found and found[k].cls == "lit" else None for k in ("minval", "maxval"))
        x = found.get("options")
        sure = x is not None and all(y.cls == "lit" and isinstance(y.val, (int, float)) for y in x.args)
        return low, high, tuple(y.val for y in x.args) if sure else None

    def outside(self, e: E, given: dict) -> E | None:
        """The refusal of a default that the input's own limits leave out, which TradingView refuses too."""
        for name, fits in (("minval", lambda v: v <= e.val), ("maxval", lambda v: v >= e.val), ("step", lambda v: v > 0)):
            if name in given:
                x = self.ex(given[name])
                if x.op == "bad":
                    return x
                if x.cls is None or any(isinstance(v, (bool, str)) for v in (x.val, e.val)):
                    return bad("P0002", f"`{name}` must be a constant number", given[name].span, "here")
                if not fits(x.val):
                    return bad("P0002", "an input's default is outside its own limits" if name != "step" else
                               "`step` must be above 0", given[name].span, f"`{name}`")
        if "options" in given:
            x = self.ex(given["options"])
            found = [y for y in x.args if y.op == "bad"] if x.op == "tuple" else [x] if x.op == "bad" else []
            if found:
                return found[0]
            if x.op != "tuple" or any(y.cls is None for y in x.args):
                return bad("P0002", "`options` must be a list of constants", given["options"].span, "here")
            if all(y.val != e.val or isinstance(y.val, bool) != isinstance(e.val, bool) for y in x.args):
                return bad("P0002", "an input's default isn't one of its options", given["options"].span, "`options`")
        return None

    # --- expressions -----------------------------------------------------------------------
    def warn(self, code, message, span, label="", help_=()) -> None:
        self.warnings.append(PineDiagnostic(code, message, span, label, list(help_), severity="warning"))

    def read(self, v: Var, span: Span) -> E:
        if v.problem is not None:                # an input that was refused: the reason is there, not where it is read
            return v.problem
        cls, val = v.current or (None, None)
        return E("var", data=v, span=span, cls=cls, val=val)

    def ex(self, n) -> E:
        if isinstance(n, P.Num):
            return num(n.value, n.span)
        if isinstance(n, P.Bool):
            return num(n.value, n.span)
        if isinstance(n, P.Str):
            return num(n.value, n.span)
        if isinstance(n, P.Color):
            return bad("P0105", "a colour", n.span, "this colour")
        if isinstance(n, P.Name):
            return self.name(n)
        if isinstance(n, P.Unary):
            return self.unary(n)
        if isinstance(n, P.Binary):
            if n.op in ("and", "or"):
                return self.logic(n)
            return self.binary(n.op, self.ex(n.left), self.ex(n.right), n.span, self.written(n.left) and self.written(n.right))
        if isinstance(n, P.Ternary):
            return self.ternary(n)
        if isinstance(n, P.Hist):
            return self.history(n)
        if isinstance(n, P.Call):
            return self.call(n)
        if isinstance(n, P.Tuple):
            return E("tuple", tuple(self.ex(x) for x in n.items), span=n.span)
        return bad("P0101", "an object's field", n.span, "this value")

    def no_objects(self, name, span, of=()) -> E:
        """An object's method or field; ``of`` are the variables it reads, which may be what was refused first."""
        e = bad("P0101", f"`{name}` works on an object Weir has no form for", span, "this value")
        e.args = tuple(self.read(v, span) for v in of if v is not None)
        return e

    def name(self, n: P.Name) -> E:
        v = self.lookup(n.id)
        if v is not None:
            return self.read(v, n.span)
        first, _, rest = n.id.partition(".")
        if rest and self.lookup(first) is not None:
            return self.no_objects(n.id, n.span, [self.lookup(first)])
        return self.builtin(n.id, n.span)

    def builtin(self, name: str, span: Span) -> E:
        if name == "na":
            return nan(span)
        if name in T.SERIES:
            return E("src", data=name, span=span)
        if name in T.DAYS:
            return num(T.DAYS[name], span)
        if name in T.CALENDAR:
            return self.calendar(name, None, span)
        if name == "ta.tr":
            row = T.FUNCTIONS["ta.tr"][0]    # a variable of every bar, wherever it is read, unlike `ta.tr(...)`
            return E("fn", (num(False, span),), ("ta.tr", row), span)
        if name in ("strategy.long", "strategy.short"):
            return E("direction", data=1 if name == "strategy.long" else -1, span=span)
        if name in ("time", "bar_index"):
            return E("src", data=name, span=span)
        if name in ("time_close", "time_tradingday"):
            return bad("P0109", f"arithmetic on `{name}`", span, "the clock")
        if name == "timenow":
            return bad("P0205", "`timenow` is the time the script runs at, not the bar's", span, "not reproducible")
        if name in ("barstate.islast", "barstate.islastconfirmedhistory", "last_bar_index", "last_bar_time"):
            return bad("P0204", f"`{name}` knows where the data ends", span, "not known when the bar closes",
                       ["this is Weir's W0105"])
        if name in ("barstate.isconfirmed", "barstate.isnew", "barstate.ishistory", "barstate.isrealtime"):
            self.warn("P0922", f"`{name}` is read as it is in a backtest: "
                      f"{'false' if name.endswith('realtime') else 'true'}", span, "differs in real time", [REALTIME])
            return num(name != "barstate.isrealtime", span)
        if name in ("syminfo.mintick", "syminfo.pointvalue"):
            tick = name.endswith("mintick")
            given = self.options.tick if tick else self.options.point_value
            if given is None:
                return self.missing(name, "--tick" if tick else "--point-value", span)
            return E("market", data="TICK" if tick else "POINT_VALUE", span=span, cls="lit", val=given)
        if name in ("strategy.position_size", "strategy.position_avg_price", "strategy.opentrades"):
            return E("pos", data=name, span=span)
        if name.startswith("strategy."):
            if name.startswith(("strategy.commission.", "strategy.oca.")) or name in (
                    "strategy.fixed", "strategy.cash", "strategy.percent_of_equity"):
                return num(Fact(name), span)
            return bad("P0301", f"`{name}` is the strategy's own result", span, "the importer doesn't translate it")
        if name.startswith(("session.isfirstbar", "session.islastbar")):
            return self.session(name, span)
        if name.startswith("barmerge.") or name.startswith("adjustment.") or name.startswith("currency."):
            return num(Fact(name), span)
        if name.startswith("syminfo.") or name in ("timeframe.period", "timeframe.main_period"):
            return num(Fact(name), span)
        first = name.split(".")[0]
        if first in ("color", "str", "text", "size", "shape", "location", "format", "font", "position", "xloc", "yloc",
                     "extend", "display", "scale", "order", "alert"):
            return bad("P0105", f"`{name}` is text or a colour", span, "decides an order")
        if first in T.OBJECT_NAMESPACES + T.DISPLAY_NAMESPACES:
            return self.no_objects(name, span)
        if "." in name:
            return self.unknown(name, span)
        return bad("P0002", f"`{name}` is not declared", span, "unknown name")

    def unknown(self, name: str, span: Span) -> E:
        near = T.NEAREST.get(name)
        return bad("P0104", f"the importer has no translation for `{name}`", span, "this built-in",
                   [f"the nearest in Weir is {near}: not the same definition"] if near else [])

    def missing(self, name, option, span) -> E:
        return bad("P0501", f"`{name}` needs a fact the script doesn't give", span, f"give {option}",
                   [f"run it again with `{option}`: see `weir import-pine --help`"])

    def session(self, name, span) -> E:
        """The first and last bar of the regular session, from ``--session`` or the exchange's calendar."""
        first = name == "session.isfirstbar_regular"
        if not first and name != "session.islastbar_regular":
            return self.unknown(name, span)
        o = self.options
        if o.session is None and (first or o.calendar is None):
            return self.missing(name, "--session", span)
        if not first and o.bar is None:
            return self.missing(name, "--bar", span)
        return E("session", data="first" if first else "last", span=span)

    def calendar(self, name: str, tz: str | None, span: Span) -> E:
        tz = tz or self.options.tz
        if tz is None:
            return self.missing(name, "--tz", span)
        return E("cal", data=(name, tz), span=span)

    def unary(self, n: P.Unary) -> E:
        a = self.ex(n.value)
        if n.op == "not":
            if a.cls in ("lit", "input") and isinstance(a.val, bool):
                return E("not", (a,), span=n.span, cls=a.cls, val=not a.val)
            return E("not", (a,), span=n.span, cls=a.cls)
        if n.op == "+" or a.op in ("bad", "nan"):
            return a
        if a.op == "num" and a.cls == "lit" and isinstance(a.val, (int, float)) and not isinstance(a.val, bool):
            return num(-a.val, n.span)
        ok = isinstance(a.val, (int, float)) and not isinstance(a.val, bool)
        return E("neg", (a,), span=n.span, cls=a.cls, val=-a.val if ok else None)

    @staticmethod
    def written(n) -> bool:
        """Whether an expression is made of numbers written out, and nothing else."""
        return all(isinstance(x, (P.Num, P.Unary, P.Binary)) for x in P.walk(n))

    def binary(self, op: str, a: E, b: E, span: Span, written=False) -> E:
        if op == "%":
            return bad("P0109", "Pine's `%` and Weir's differ on negative numbers", span, "this remainder")
        if op == "/" and b.cls in ("lit", "input") and isinstance(b.val, (int, float)) and b.val == 0:
            return bad("P0109", "a division by zero", span, "here")
        for x in (a, b):
            if isinstance(x.val, Fact):
                return bad("P0105", f"`{x.val}` is known to the chart, not to the script", span, "decides an order",
                           ["write the choice it makes on your chart into the script"])
        if a.cls is None or b.cls is None:
            for x in (a, b):
                if isinstance(x.val, (str, Stamp)) and not (isinstance(x.val, Stamp) and op in COMPARE):
                    return bad("P0105" if isinstance(x.val, str) else "P0109",
                               "text in a calculation" if isinstance(x.val, str) else "arithmetic on `time`", span,
                               "not a number")
            return E(op, (a, b), span=span)
        cls = max((a.cls, b.cls), key=RANK.get)
        if cls == "loop":
            return E(op, (a, b), span=span, cls=cls)
        if isinstance(a.val, Stamp) or isinstance(b.val, Stamp):
            return bad("P0109", "arithmetic on `time`", span, "not a number")
        strings = isinstance(a.val, str), isinstance(b.val, str)
        if any(strings) and not (all(strings) and op in ("==", "!=", "+")):
            return bad("P0105", "text in a calculation", span, "not a number")
        ints = all(isinstance(x.val, int) and not isinstance(x.val, bool) for x in (a, b))
        truncate = op == "/" and self.version == 5 and cls == "lit" and ints
        if truncate and not written and a.val % b.val:
            return bad("P0109", "a division of whole numbers", span, "v5 drops the remainder or keeps it, by their types",
                       ["write one of them with a decimal point (`2.0`) to keep it, or `int(...)` around to drop it"])
        try:
            val = _constant(op, a.val, b.val, truncate)
        except _Fold as ex:
            return bad("P0109", f"a constant that can't be computed: {ex}", span, "here")
        return num(val, span) if truncate or isinstance(val, str) else E(op, (a, b), span=span, cls=cls, val=val)

    def logic(self, n: P.Binary) -> E:
        a = self.ex(n.left)
        before = self.reason
        known_a = a.cls in ("lit", "input") and isinstance(a.val, bool)
        if self.version == 6 and a.cls is None and self.reason is None:
            self.reason = (f"on the right of `{n.op}`, which v6 runs only when it needs it", n.left.span)
        b = self.ex(n.right)
        self.reason = before
        known_b = b.cls in ("lit", "input") and isinstance(b.val, bool)
        if known_a and known_b:
            val = (a.val and b.val) if n.op == "and" else (a.val or b.val)
            return E(n.op, (a, b), span=n.span, cls=max((a.cls, b.cls), key=RANK.get), val=val)
        absorbing = n.op == "or"
        for known, x, other in ((known_a, a, b), (known_b, b, a)):
            if known:
                self.fold(x, n, self.origin)
                return x if x.val is absorbing else other
        for x, other in ((a, b), (b, a)):
            if x.cls == "loop" and other.cls != "loop":     # Python's own condition around a series
                yes, no = (other, num(False, n.span)) if n.op == "and" else (num(True, n.span), other)
                return E("pyif", (x, yes, no), span=n.span)
        cls = "loop" if a.cls == b.cls == "loop" else None
        return E(n.op, (a, b), span=n.span, cls=cls)

    def ternary(self, n: P.Ternary) -> E:
        c = self.ex(n.cond)
        if c.cls in ("lit", "input"):
            if not isinstance(c.val, bool):
                return bad("P0109", "a number used as a condition", n.cond.span, "compare it with a number")
            self.fold(c, n, self.origin)
            return self.ex(n.then if c.val else n.other)
        before = self.reason
        if c.cls is None and self.reason is None:
            self.reason = ("in a branch of `?:`", n.cond.span)
        a, b = self.ex(n.then), self.ex(n.other)
        self.reason = before
        if c.cls == "loop":
            cls = "loop" if a.cls is not None and b.cls is not None else None
            return E("pyif", (c, a, b), span=n.span, cls=cls)
        return E("if", (c, a, b), span=n.span)

    def conditional(self, what: str, span: Span) -> E:
        """P0110 for something with history that stands where only some bars run."""
        if self.reason is None:
            return bad("P0110", f"{what} is inside a loop, whose passes share one history", span, "runs in a loop",
                       ["move it to its own line above the loop"])
        words, where = self.reason
        return bad("P0110", f"{what} runs only on some bars", span, f"{words}, at line {where.line}",
                   ["move the call to its own line above (`x = ta.crossover(...)`), as Pine's compiler also recommends; "
                    "that changes what the script computes on TradingView too"])

    def history(self, n: P.Hist) -> E:
        offset = self.ex(n.offset)
        x = self.ex(n.value)
        if x.op == "bad":
            return x
        if offset.op == "bad":
            return offset
        if offset.cls is None:
            return bad("P0102", "a history reference whose offset changes from bar to bar", n.offset.span,
                       "must be a number or an input")
        if offset.val is not None and (not isinstance(offset.val, int) or isinstance(offset.val, bool)
                                       or not 0 <= offset.val <= 5000):
            return bad("P0102", "a history offset must be a whole number from 0 to 5000", n.offset.span, "here")
        if offset.cls == "lit" and offset.val == 0:
            return x
        if x.op == "var" and not x.data.always and x.data.current is None or x.op == "var" and x.data.loop:
            return self.conditional(f"the history of `{x.data.pine}`, set only on some bars,", n.span) \
                if self.reason else bad("P0110", f"the history of `{x.data.pine}`, which is set only on some bars", n.span,
                                        "its history has only those bars", ["declare it at the top level"])
        if not isinstance(n.value, P.Name) and x.op not in ("var", "src", "cal", "pos") and (self.reason is not None or self.loops):
            return self.conditional("the history of a calculation", n.span)
        return E("hist", (x,), offset, n.span)

    # --- calls -------------------------------------------------------------------------------
    def call(self, n: P.Call) -> E:
        if not isinstance(n.func, P.Name):
            return bad("P0101", "a method of an object", n.span, "this value")
        name = n.func.id
        first = name.split(".")[0]
        if "." in name and self.lookup(first) is not None:
            return self.no_objects(name, n.span, [self.lookup(first)])
        if name in self.functions:
            return self.function(self.functions[name], n)
        if name == "input" or name.startswith("input."):
            e = self.input_value(n)
            if e.cls == "lit" and e.op != "bad":
                return replace(e, cls="input")         # no constant for v5's division
            return e
        if is_order(name):
            return bad("P0307", "an order used as a value", n.span, "here")
        if name == "timestamp":
            return self.timestamp(n)
        if name in T.CALENDAR:
            return self.calendar_call(name, n)
        if name in ("time", "time_close"):
            return bad("P0109", f"`{name}(...)` reads the clock", n.span, "arithmetic on `time`")
        if first == "ticker":
            return self.ticker(name, n)
        if first == "request":
            return self.request(name, n)
        if first in T.OBJECT_NAMESPACES or n.template:
            return self.no_objects(name, n.span, [self.lookup(a.id) for a in n.args if isinstance(a, P.Name)])
        if first in ("str", "color") or name == "string" or name == "color":
            return bad("P0105", f"`{name}` makes text or a colour", n.span, "decides an order")
        if first in T.DISPLAY_NAMESPACES or name in T.DISPLAY_CALLS:
            return self.no_objects(name, n.span)
        if name.startswith("strategy."):
            return bad("P0301", f"`{name}` is the strategy's own result", n.span, "the importer doesn't translate it")
        args = [self.ex(a) for a in n.args]
        kwargs = {k: self.ex(v) for k, v in n.kwargs.items()}
        if name in T.CONSTANT and args and not kwargs and all(a.cls is not None for a in args):
            return self.constant_call(name, args, n.span)
        if name in T.VARIADIC:
            return self.variadic(name, args, kwargs, n.span)
        if name in ("float",) and len(args) == 1 and not kwargs:
            return args[0]
        if name in T.FUNCTIONS:
            return self.table(name, args, kwargs, n.span)
        if name in ("math.round", "math.round_to_mintick", "int"):
            return bad("P0109", f"`{name}` rounds in a way Weir's functions don't", n.span, "this rounding")
        if name == "bool":
            return bad("P0109", "a number used as a condition", n.span, "compare it with 0")
        return self.unknown(name, n.span)

    def constant_call(self, name, args, span) -> E:
        cls = max((a.cls for a in args), key=RANK.get)
        val = None
        if cls != "loop":
            v = [a.val for a in args]
            if any(isinstance(x, (str, bool, Stamp)) for x in v):
                return bad("P0109", f"`{name}` of something that isn't a number", span, "here")
            try:
                val = {"math.abs": lambda: abs(v[0]), "math.max": lambda: max(v), "math.min": lambda: min(v),
                       "math.sqrt": lambda: math.sqrt(v[0]), "math.log": lambda: math.log(v[0]),
                       "math.exp": lambda: math.exp(v[0]), "math.floor": lambda: math.floor(v[0]),
                       "math.ceil": lambda: math.ceil(v[0]), "math.round": lambda: math.floor(v[0] + 0.5),
                       "math.pow": lambda: float(v[0]) ** v[1], "int": lambda: int(v[0]), "float": lambda: float(v[0]),
                       "nz": lambda: v[0]}[name]()
            except (ValueError, OverflowError, ZeroDivisionError, IndexError):
                val = None
            wanted = {"math.max": None, "math.min": None, "math.pow": 2}.get(name, 1)
            if val is None or isinstance(val, complex) or not math.isfinite(val) or wanted not in (None, len(v)):
                return bad("P0109", f"`{name}` of these numbers can't be computed", span, "here")
        elif name in ("math.round", "math.pow") or len(args) != 1 and name not in ("math.max", "math.min"):
            return bad("P0109", f"`{name}` of a loop's variable", span, "here")
        return E("cfn", tuple(args), name, span, cls, val)

    def variadic(self, name, args, kwargs, span) -> E:
        if kwargs or len(args) < 2:
            return bad("P0104", f"`{name}` in a form the importer doesn't read", span, "give two or more values")
        for a in args:
            if a.op == "bad":
                return a
        if name == "math.avg":
            total = args[0]
            for a in args[1:]:
                total = E("+", (total, a), span=span)
            return E("/", (total, num(float(len(args)), span)), span=span)
        e = args[0]
        for a in args[1:]:
            e = E("minmax", (e, a), T.VARIADIC[name][0], span)
        return e

    def table(self, name, args, kwargs, span) -> E:
        for row in T.FUNCTIONS[name]:
            bound = self.bind(row, args, kwargs)
            if bound is not None:
                break
        else:
            return bad("P0104", f"`{name}` in a form the importer doesn't read", span, "these arguments")
        for e in bound:
            if e.op == "bad":
                return e
        for (what, kind, *_), e in zip(row.args, bound):
            if kind in (T.N, T.F, T.B) and e.cls is None:
                return bad("P0102", f"the `{what}` of `{name}` changes from bar to bar", e.span or span,
                           "must be a number or an input")
            whole = isinstance(e.val, int) and not isinstance(e.val, bool)
            if kind == T.N and e.cls != "loop" and (not whole or e.val < (0 if what == "occurrence" else 1)):
                return bad("P0109", f"the `{what}` of `{name}` must be a whole number of at least 1", e.span or span,
                           "here")
            if kind == T.B and not isinstance(e.val, bool) or kind == T.F and (
                    isinstance(e.val, (bool, str, Stamp))):
                return bad("P0109", f"the `{what}` of `{name}` has the wrong type", e.span or span, "here")
        if name == "ta.valuewhen" and bound[2].val != 0:
            return bad("P0104", "`ta.valuewhen` is translated for occurrence 0 only", bound[2].span or span,
                       "an earlier occurrence")
        if name == "ta.valuewhen":
            self.fold(bound[2], P.Name(span, name), self.origin)
        if row.history and (self.reason is not None or self.loops):
            return self.conditional(f"`{name}`", span)
        return E("fn", tuple(bound), (name, row), span)

    @staticmethod
    def bind(row, args, kwargs) -> list | None:
        names = row.names
        if len(args) > len(names) or any(k not in names[len(args):] for k in kwargs):
            return None
        out = list(args)
        for a in row.args[len(args):]:
            if a[0] in kwargs:
                out.append(kwargs[a[0]])
            elif len(a) == 3:
                out.append(num(a[2]))
            else:
                return None
        return out

    def function(self, f: P.FuncDef, n: P.Call) -> E:
        if f.name in self.stack:
            return bad("P0106", f"the function `{f.name}` calls itself", n.span, "called here")
        if f.name in self.overloaded:
            return bad("P0106", f"the function `{f.name}` is defined more than once", n.span, "called here",
                       ["give each version its own name"])
        self.calls += 1
        if self.calls > MAX_CALLS:
            raise PineSyntaxError(f"more than {MAX_CALLS:,} calls of the script's functions, once they are written out",
                                  n.span, "too large to write out", "P0106")
        given = [self.ex(a) for a in n.args]
        named = {k: self.ex(v) for k, v in n.kwargs.items()}
        names = [p.name for p in f.params]
        if len(given) > len(names) or any(k not in names[len(given):] for k in named):
            return bad("P0002", f"`{f.name}` is called with arguments it doesn't have", n.span, "called here")
        scope: dict = {}
        outer, self.scopes = self.scopes, [self.scopes[0], scope]
        self.stack.append(f.name)
        try:
            for i, p in enumerate(f.params):
                e = given[i] if i < len(given) else named.get(p.name)
                if e is None:
                    if p.default is None:
                        return bad("P0002", f"`{f.name}` is called without `{p.name}`", n.span, "called here")
                    e = self.ex(p.default)
                simple = e.op == "var" and e.data.mode == "" and e.data.current is not None
                if simple:                      # the caller's constant itself
                    scope[p.name] = e.data
                else:
                    v = self.new(p.name, p.span, made=True)
                    self.set(v, e, n.span, declares=True)
            value = self.body(f.body, wanted=True)
        finally:
            self.stack.pop()
            self.scopes = outer
        return value if value is not None else bad("P0106", f"the function `{f.name}` gives no value", n.span, "here")

    def timestamp(self, n: P.Call) -> E:
        parts = [self.ex(a) for a in n.args] + [self.ex(a) for a in n.kwargs.values()]
        if any(p.cls not in ("lit", "input") for p in parts) or not parts:
            return bad("P0109", "a `timestamp` that changes from bar to bar", n.span, "arithmetic on `time`")
        text = ", ".join(str(p.val) for p in parts)
        return E("num", data=Stamp(text), span=n.span, cls="lit", val=Stamp(text))

    def calendar_call(self, name, n: P.Call) -> E:
        args = [self.ex(a) for a in n.args]
        ok = 1 <= len(args) <= 2 and not n.kwargs and args[0].op == "src" and args[0].data == "time"
        tz = args[1].val if ok and len(args) == 2 else None
        if not ok or len(args) == 2 and (not isinstance(tz, str) or tz.startswith("syminfo.") and tz != "syminfo.timezone"):
            return bad("P0109", f"`{name}(...)` of another time than the bar's", n.span, "arithmetic on `time`")
        if tz == "syminfo.timezone":
            tz = None
        if tz in ("localtime", "posixrules"):       # the machine's own, to Python
            return bad("P0002", f"{tz!r} is not a time zone", n.args[1].span, "here")
        return self.calendar(name, tz, n.span)

    def ticker(self, name, n) -> E:
        if name in ("ticker.heikinashi", "ticker.renko", "ticker.linebreak", "ticker.kagi", "ticker.pointfigure"):
            return bad("P0206", f"`{name}` makes prices that never traded", n.span, "a synthetic chart")
        return bad("P0401", f"`{name}` names another series", n.span, "not the chart's own symbol")

    def request(self, name, n) -> E:
        if name == "request.security_lower_tf":
            return bad("P0402", "`request.security_lower_tf` reads inside the bar", n.span, "not in the chart's bars")
        if name != "request.security":
            return bad("P0403", f"`{name}` reads data that isn't in the chart's bars", n.span, "this request")
        names = ("symbol", "timeframe", "expression", "gaps", "lookahead", "ignore_invalid_symbol", "currency")
        given = dict(zip(names, n.args)) | n.kwargs
        if not {"symbol", "timeframe", "expression"} <= set(given) or not set(given) <= {*names, "calc_bars_count"}:
            return bad("P0403", "`request.security` in a form the importer doesn't read", n.span, "this request")
        symbol = self.ex(given["symbol"])
        if symbol.op == "bad":
            return symbol
        if symbol.val not in ("syminfo.tickerid", "syminfo.ticker", ""):
            return bad("P0401", "`request.security` for another symbol", given["symbol"].span,
                       "not the chart's own symbol")
        look = self.ex(given["lookahead"]) if "lookahead" in given else num("barmerge.lookahead_off")
        if look.val not in ("barmerge.lookahead_off", "barmerge.lookahead_on"):
            return bad("P0403", "`lookahead` must be a constant", n.span, "this request")
        offset = isinstance(given["expression"], P.Hist)
        if look.val == "barmerge.lookahead_on" and not offset:
            return bad("P0201", "a higher timeframe's value before its bar has closed", n.span,
                       "`lookahead_on` without `[1]`",
                       ["this is Weir's W0101: the chart's bars would read a close that hasn't happened",
                        "ask for the last completed bar: `close[1]` with `lookahead_on`"])
        tf = self.ex(given["timeframe"])
        if tf.op == "bad":
            return tf
        if tf.cls not in ("lit", "input") or not isinstance(tf.val, str):
            return bad("P0404", "a timeframe that changes from bar to bar", given["timeframe"].span, "must be fixed")
        spec = "" if tf.val in ("", "timeframe.period", "timeframe.main_period") else T.timeframe(tf.val)
        if spec is None:
            return bad("P0404", f"the timeframe {tf.val!r}", given["timeframe"].span, "Weir can't build these bars",
                       ["Weir has periods that divide a day evenly, days, weeks and calendar months"])
        return self.security(given, spec, look.val, n)

    def security(self, given, spec, look, n) -> E:
        """The three forms of §4.7: completed bars, `x[1]` with lookahead on, and either with gaps."""
        gaps = self.ex(given["gaps"]) if "gaps" in given else num("barmerge.gaps_off")
        if gaps.val not in ("barmerge.gaps_off", "barmerge.gaps_on") or \
                gaps.val == "barmerge.gaps_on" and look == "barmerge.lookahead_on":
            return bad("P0403", "`request.security` in a form the importer doesn't read", n.span, "this request")
        if self.reason is not None or self.loops:
            return self.conditional("`request.security`", n.span)
        for name, ok in (("currency", lambda e: e.op == "nan" or e.val in ("currency.NONE", "syminfo.currency", "")),
                         ("ignore_invalid_symbol", lambda e: isinstance(e.val, bool)),
                         ("calc_bars_count", lambda e: isinstance(e.val, int) and not isinstance(e.val, bool))):
            if name in given:
                e = self.ex(given[name])
                if e.op == "bad":
                    return e
                if not ok(e):
                    return bad("P0403", f"`{name}` of `request.security`", given[name].span, "converts the prices" if
                               name == "currency" else "must be a constant")
                if name == "calc_bars_count":    # an invalid symbol isn't the chart's own, so that one has no effect
                    self.warn("P0902", "`calc_bars_count` is left out: TradingView computes the request on its last bars "
                                       "only", given[name].span, "Weir uses all the bars it is given")
        o = self.options
        if o.bar is None and spec:
            return self.missing("a higher timeframe", "--bar", given["timeframe"].span)
        length = lambda text: parse_duration({"1W": "7D", "month": "28D"}.get(text, text))  # noqa: E731
        if spec and spec == T.timeframe(str(length(o.bar) // 60_000_000)):
            spec = ""                               # the chart's own bars
        if not spec:
            return self.ex(given["expression"])
        if length(spec) <= length(o.bar):
            return bad("P0404", "a timeframe shorter than the chart's", given["timeframe"].span, f"the bars are {o.bar}")
        if o.calendar is None and o.session is None:
            return self.missing("a higher timeframe", "--calendar", given["timeframe"].span)
        ahead = 0
        node = given["expression"]
        if look == "barmerge.lookahead_on":
            offset = self.ex(node.offset)
            if offset.cls != "lit" or not isinstance(offset.val, int) or offset.val < 1:
                return bad("P0201", "a higher timeframe's value before its bar has closed", n.span,
                           "`lookahead_on` needs an offset of at least 1", ["ask for the last completed bar: `close[1]`"])
            node, ahead = node.value, offset.val
        inner = self.ex(node)
        parts = inner.args if inner.op == "tuple" else (inner,)
        out = []
        for x in parts:
            x = self.higher(x, spec, 0)
            if x.op != "bad":
                if ahead > 1:
                    x = E("hist", (x,), num(ahead - 1, n.span), n.span)
                x = E("tf", (x,), (spec, "ahead" if ahead else "gaps" if gaps.val.endswith("on") else ""), n.span)
            out.append(x)
        if not ahead:
            self.warn("P0921", "on TradingView's real-time bars this returned the bar that was still open", n.span,
                      "a developing value", [REALTIME])
        return E("tuple", tuple(out), span=n.span) if inner.op == "tuple" else out[0]

    def higher(self, e: E, spec: str, depth: int) -> E:
        """``e`` computed on the bars of another timeframe, as Pine does: the variables it reads are computed there too."""
        def no(what):
            return bad("P0403", f"{what} in a request for another timeframe", e.span, "computed on the chart's bars",
                       ["write the calculation inside the request"])

        if e.op in ("bad", "num", "nan", "cfn", "market") or e.op == "var" and e.cls is not None:
            return e
        if depth > 50:
            return no("a calculation this long")
        if e.op == "src":
            return E("src", data=(spec, e.data), span=e.span) if e.data in T.SERIES else no(f"`{e.data}`")
        if e.op == "var":
            sets = [s for s in self.statements if isinstance(s, Set) and s.var is e.data]
            if len(sets) != 1 or e.data.mode or sets[0].path or e.data.loop or any(
                    isinstance(s, Loop) and e.data in s.writes for s in self.statements):
                return no(f"`{e.data.pine}`, which is assigned more than once or keeps its value,")
            return self.higher(sets[0].expr, spec, depth + 1)
        if e.op in ("cal", "pos", "direction", "tuple", "tf"):
            return no("the clock, the position or another request")
        args = tuple(self.higher(a, spec, depth + 1) for a in e.args)
        found = next((a for a in args if a.op == "bad"), None)
        if found is not None:
            return found
        data = e.data
        if e.op == "fn":                            # the high, low and close it reads by itself
            name, row = data
            text = re.sub(r"(?<![\w{.])(high|low|close)(?![\w}(])", lambda m: "{bars." + m.group(1) + "}", row.weir)
            data = (name, replace(row, weir=text, timeframe=spec))
        return E(e.op, args, data, e.span, e.cls, e.val)


class Fact(str):
    """A name whose value only TradingView knows, such as ``timeframe.period``: passed on, never compared."""


class Stamp(str):
    """A ``timestamp(...)``: only compared with ``time``, to limit the dates a script trades."""


# --- what reaches an order -------------------------------------------------------------------
@dataclass
class Slice:
    needed: list                   # the statements that reach an order, in order
    vars: set                      # their variables, by id


def reads(stmt) -> list:
    """The variables a statement reads."""
    if isinstance(stmt, Set):
        return variables(stmt.expr) + ([] if stmt.declares else [c for c, _ in stmt.path])
    if isinstance(stmt, Order):
        return [v for e in stmt.args.values() for v in variables(e)] + [c for c, _ in stmt.path]
    out = [v for e in (stmt.start, stmt.stop, stmt.step) if e is not None for v in variables(e)]
    for s in stmt.body:
        out += reads(s)
    return out


def writes(stmt) -> list:
    if isinstance(stmt, Set):
        return [stmt.var]
    if isinstance(stmt, Loop):
        return stmt.writes + [w for s in stmt.body for w in writes(s)]
    return []


def slice_script(statements: list, roots: list | None = None) -> Slice:
    """Keeps what reaches an order call, through assignments and the conditions around them (§4.1, step 4). A loop
    keeps only the assignments in it that are needed. ``roots`` are the variables to start from instead of orders."""
    by_var: dict[int, list] = {}

    def index(body, loops):
        for s in body:
            if isinstance(s, Set):
                by_var.setdefault(id(s.var), []).append((s, loops))
            elif isinstance(s, Loop):
                index(s.body, (*loops, s))

    index(statements, ())
    needed, seen, stack = set(), set(), list(roots or ())
    for s in statements:
        if isinstance(s, Order):
            needed.add(id(s))
            stack += reads(s)
    while stack:
        v = stack.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        for s, loops in by_var.get(id(v), ()):
            if id(s) in needed:
                continue
            needed.add(id(s))
            stack += reads(s)
            for loop in loops:
                if id(loop) not in needed:
                    needed.add(id(loop))
                    stack += [x for e in (loop.start, loop.stop, loop.step) if e is not None for x in variables(e)]

    def keep(body):
        out = []
        for s in body:
            if id(s) in needed:
                if isinstance(s, Loop):
                    s = Loop(s.var, s.start, s.stop, s.step, keep(s.body), s.origin, s.span,
                             [v for v in s.writes if id(v) in seen])
                out.append(s)
        return out

    return Slice(keep(statements), seen)
