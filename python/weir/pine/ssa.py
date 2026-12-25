"""Which assignment each read sees, which variables are state, and every value's unit (design 0033, §4.3, §4.4, §4.9).

Each assignment makes a version of its variable. A set of assignments that depend on each other through the
previous bar is a group, and becomes one ``scan``; everything else is a plain line, in an order in which every
value is computed before it is read.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from ..units import Bool, Price, Ratio, Type, Volume
from . import tables as T
from .analysis import COMPARE, E, Loop, Set, Var, bad, num, walk
from .diagnostics import PineDiagnostic

MAX_HISTORY = 8    # bars of its own past a state variable may carry
NUMBER = "number"  # a constant: it takes the unit of what it meets
NAMED = {"Price": Price, "Volume": Volume, "Ratio": Ratio, "Bool": Bool}


@dataclass(eq=False)
class Version:
    """One assignment of a variable."""
    var: Var
    k: int
    node: "Node"
    final: bool = False
    nan_free: bool = True
    name: str = ""

    def __str__(self) -> str:
        return str(self.k)


@dataclass(eq=False)
class Node:
    """A line of the output: an assignment, a loop, a ``var``'s value at the start of a bar, or the orders."""
    kind: str                       # "set", "loop", "start", "orders"
    index: int
    stmt: object = None
    var: Var | None = None
    expr: E | None = None
    conds: list = field(default_factory=list)      # (expression, negated)
    old: Version | None = None      # what the variable keeps where the conditions don't hold
    version: Version | None = None
    exprs: dict = field(default_factory=dict)      # the orders' fields
    entering: dict = field(default_factory=dict)   # a loop's variables: id -> the version before it
    leaving: dict = field(default_factory=dict)    # id -> the version after it
    body: list = field(default_factory=list)
    group: "Group | None" = None
    reads: list = field(default_factory=list)      # versions

    def all_exprs(self) -> list:
        out = [self.expr] if self.expr is not None else []
        out += [c for c, _ in self.conds] + [e for e in self.exprs.values() if e is not None]
        for b in self.body:
            out += b.all_exprs()
        return out


@dataclass(eq=False)
class Group:
    nodes: list
    index: int = 0


class Refused(Exception):
    def __init__(self, diagnostics: list):
        super().__init__("refused")
        self.diagnostics = diagnostics


class Program:
    """The needed statements as nodes, grouped and ordered: ``units`` are nodes and groups."""

    def __init__(self, statements: list, fields: dict, columns: dict | None = None):
        self.columns = columns or {}               # a partial translation's inputs: name -> unit
        self.nodes: list[Node] = []
        self.named: set[int] = set()               # the importer's own variables that keep a line
        self.current: dict[int, Version] = {}
        self.versions: dict[int, list] = {}
        self.counts: dict[int, int] = {}
        for s in statements:
            if isinstance(s, Set):
                self.counts[id(s.var)] = self.counts.get(id(s.var), 0) + 1
            elif isinstance(s, Loop):
                for v in s.writes:
                    self.counts[id(v)] = self.counts.get(id(v), 0) + 1
        for s in statements:
            self.loop(s) if isinstance(s, Loop) else self.set(s)
        self.orders = Node("orders", len(self.nodes), exprs={k: self.at(e) for k, e in fields.items()})
        self.nodes.append(self.orders)
        for vs in self.versions.values():
            vs[-1].final = True
        self.finish_history()
        self.inline()
        read = {id(e.ver) for n in self.nodes for x in n.all_exprs() for e in walk(x) if e.op == "var"}
        read |= {id(v) for n in self.nodes for v in [n.old, *n.entering.values()] if v is not None}
        self.nodes = [n for n in self.nodes if n.kind != "start" or id(n.version) in read]
        self.link()
        self.group()
        self.types = Units(self)
        self.nan_free()
        self.slow = self.find_slow()

    # --- versions ---
    def new(self, var: Var, node: Node) -> Version:
        vs = self.versions.setdefault(id(var), [])
        v = Version(var, len(vs) + 1, node)
        vs.append(v)
        self.current[id(var)] = v
        return v

    def at(self, e: E, local=frozenset()) -> E:
        """``e`` with each variable tied to the version it reads here; history always reads the last one."""
        if e.op == "var":
            if id(e.data) in local:
                return e
            return E("var", (), e.data, e.span, e.cls, e.val, self.current[id(e.data)])
        if e.op == "hist":
            x, offset = e.args[0], self.at(e.data, local)
            if x.op == "var" and not x.data.loop:
                now = self.current.get(id(x.data)) if id(x.data) not in local else None
                return E("hist", (E("var", (), x.data, x.span, None, None, "last"),), offset, e.span, ver=now)
            return E("hist", (self.at(x, local),), offset, e.span)
        if not e.args:
            return e
        return E(e.op, tuple(self.at(a, local) for a in e.args), e.data, e.span, e.cls, e.val)

    def conditions(self, s: Set, local=frozenset()) -> list:
        return [] if s.declares else [
            (self.at(E("var", data=c, span=c.span, cls="loop" if c.loop_only else None), local), neg)
            for c, neg in s.path[s.var.depth:]]

    def set(self, s: Set) -> None:
        n = Node("set", len(self.nodes), s, s.var, self.at(s.expr), self.conditions(s))
        if s.var.mode and s.declares and (self.counts[id(s.var)] > 1 or s.expr.cls is None and s.expr.op != "nan"):
            n.kind = "start"
        elif n.conds:
            n.old = self.current[id(s.var)]
        self.nodes.append(n)
        n.version = self.new(s.var, n)

    def loop(self, s: Loop) -> None:
        n = Node("loop", len(self.nodes), s)
        n.exprs = {k: self.at(e) for k, e in (("start", s.start), ("stop", s.stop), ("step", s.step)) if e is not None}
        n.entering = {id(v): self.current[id(v)] for v in s.writes}
        self.nodes.append(n)
        for v in s.writes:
            n.leaving[id(v)] = self.new(v, n)
        n.body = self.loop_body(s, {id(s.var), *map(id, s.writes)})

    def loop_body(self, s: Loop, local: set) -> list:
        out = []
        for x in s.body:
            if isinstance(x, Loop):
                inner = Node("loop", 0, x)
                inner.exprs = {k: self.at(e, local) for k, e in
                               (("start", x.start), ("stop", x.stop), ("step", x.step)) if e is not None}
                inner.body = self.loop_body(x, local | {id(x.var)})
                out.append(inner)
            else:
                new = local | {id(x.var)}
                conds = self.conditions(x, local)
                out.append(Node("set", 0, x, x.var, self.at(x.expr, local), conds))
                local = local | new
        return out

    def rewrite(self, e: E, f) -> E:
        """``f`` on every variable read, history included (told apart by its second argument)."""
        if e.op == "var":
            return f(e, False)
        if e.op == "hist":
            x = e.args[0]
            y = f(x, True) if x.op == "var" else self.rewrite(x, f)
            return E("hist", (y,), self.rewrite(e.data, f), e.span, ver=e.ver)
        if not e.args:
            return e
        return E(e.op, tuple(self.rewrite(a, f) for a in e.args), e.data, e.span, e.cls, e.val, e.ver)

    def each(self, f) -> None:
        def one(n):
            if n.expr is not None:
                n.expr = self.rewrite(n.expr, f)
            n.conds = [(self.rewrite(c, f), neg) for c, neg in n.conds]
            n.exprs = {k: self.rewrite(e, f) for k, e in n.exprs.items()}
            for b in n.body:
                one(b)

        for n in self.nodes:
            one(n)

    def finish_history(self) -> None:
        def f(e, hist):
            if e.ver == "last":
                return E("var", (), e.data, e.span, None, None, self.versions[id(e.data)][-1])
            return e

        self.each(f)

    def inline(self) -> None:
        """Puts the importer's own variables (a condition used once, a function's argument) where they are read."""
        while True:
            uses: dict[int, int] = {}
            last: dict[int, int] = {}            # the last line that reads each version
            looped = {id(e.ver) for n in self.nodes for b in n.body for x in b.all_exprs() for e in walk(x)
                      if e.op == "var"}
            for n in self.nodes:
                for x in n.all_exprs():
                    for e in walk(x):
                        if e.op == "var" and isinstance(e.ver, Version):
                            uses[id(e.ver)] = uses.get(id(e.ver), 0) + 1
                            last[id(e.ver)] = max(last.get(id(e.ver), 0), n.index)
                if n.old is not None:
                    uses[id(n.old)] = uses.get(id(n.old), 0) + 9
                for v in n.entering.values():
                    uses[id(v)] = uses.get(id(v), 0) + 9
            take = {}
            for n in self.nodes:
                if n.kind != "set" or not n.var.made or id(n.var) in self.named or n.conds or len(self.versions[id(n.var)]) != 1:
                    continue
                e = n.expr
                simple = e.op in ("src", "num") or e.op == "var" and isinstance(e.ver, Version)
                if e.op not in ("bad", "tuple") and id(n.version) not in looped and (
                        simple or uses.get(id(n.version), 0) <= 1) and self.unchanged(e, last.get(id(n.version), 0)):
                    take[id(n.version)] = n
            if not take:
                return
            # one round replaces reads of variables that read none being replaced
            ready = {k: n for k, n in take.items() if not any(
                x.op == "var" and id(x.ver) in take for x in walk(n.expr))}
            kept = set()

            def f(e, hist):
                n = ready.get(id(e.ver))
                if n is None:
                    return e
                if hist and not (n.expr.op in ("src", "num") or n.expr.op == "var" and n.expr.ver.final):
                    kept.add(id(n.version))
                    return e
                return n.expr

            self.each(f)
            gone = {id(n) for k, n in ready.items() if k not in kept}
            self.named |= {id(ready[k].var) for k in kept}
            self.nodes = [n for n in self.nodes if id(n) not in gone]

    def unchanged(self, e: E, line: int) -> bool:
        """Whether every variable ``e`` reads still holds the same assignment at ``line``: only then can ``e`` be
        computed there instead."""
        stack = [e]
        while stack:
            x = stack.pop()
            if x.op == "hist" and x.args[0].op == "var":
                continue                         # history reads the last assignment wherever it stands
            if x.op == "var" and isinstance(x.ver, Version) and any(
                    v.k == x.ver.k + 1 and v.node.index < line for v in self.versions[id(x.data)]):
                return False
            stack += x.args
        return True

    # --- dependencies ---
    def link(self) -> None:
        for n in self.nodes:
            found = []
            for x in n.all_exprs():
                found += [e.ver for e in walk(x) if e.op == "var" and isinstance(e.ver, Version)]
            if n.old is not None:
                found.append(n.old)
            found += n.entering.values()
            if n.kind == "start":
                found.append(self.versions[id(n.var)][-1])
            n.reads = found

    def group(self) -> None:
        """Assignments that depend on each other, through the previous bar or not, form a group (strongly connected
        components); then an order of the groups and lines, as close to the script's as it can be."""
        order, low, on, stack, comps, n_seen = {}, {}, set(), [], [], 0
        for root in self.nodes:
            if id(root) in order:
                continue
            work = [(root, iter(root.reads))]
            order[id(root)] = low[id(root)] = n_seen = n_seen + 1
            stack.append(root)
            on.add(id(root))
            while work:
                n, it = work[-1]
                for v in it:
                    m = v.node
                    if id(m) not in order:
                        order[id(m)] = low[id(m)] = n_seen = n_seen + 1
                        stack.append(m)
                        on.add(id(m))
                        work.append((m, iter(m.reads)))
                        break
                    if id(m) in on:
                        low[id(n)] = min(low[id(n)], order[id(m)])
                else:
                    work.pop()
                    if work:
                        low[id(work[-1][0])] = min(low[id(work[-1][0])], low[id(n)])
                    if low[id(n)] == order[id(n)]:
                        comp = []
                        while True:
                            m = stack.pop()
                            on.discard(id(m))
                            comp.append(m)
                            if m is n:
                                break
                        comps.append(comp)
        units = []
        for comp in comps:
            alone = len(comp) == 1 and comp[0].kind != "start" and all(v.node is not comp[0] for v in comp[0].reads)
            if alone:
                units.append(comp[0])
                continue
            comp.sort(key=lambda n: n.index)
            g = Group(comp, comp[0].index)
            for n in comp:
                n.group = g
            units.append(g)
        owner = {id(n): u for u in units for n in (u.nodes if isinstance(u, Group) else [u])}
        waits = {id(u): set() for u in units}
        feeds: dict[int, list] = {id(u): [] for u in units}
        for u in units:
            for n in (u.nodes if isinstance(u, Group) else [u]):
                for v in n.reads:
                    o = owner[id(v.node)]
                    if o is not u and id(o) not in waits[id(u)]:
                        waits[id(u)].add(id(o))
                        feeds[id(o)].append(u)
        ready = [(u.index, i, u) for i, u in enumerate(units) if not waits[id(u)]]
        heapq.heapify(ready)
        self.units, i = [], len(units)
        while ready:
            _, _, u = heapq.heappop(ready)
            self.units.append(u)
            for w in feeds[id(u)]:
                waits[id(w)].discard(id(u))
                if not waits[id(w)]:
                    i += 1
                    heapq.heappush(ready, (w.index, i, w))

    def constant(self, e: E) -> bool:
        """Whether a value never changes: a number in the output, not a series."""
        if e.op != "var":
            return e.cls is not None
        n = e.ver.node if isinstance(e.ver, Version) else None
        return n is not None and n.kind == "set" and not n.conds and self.constant(n.expr)

    # --- what a group can't hold ---
    @staticmethod
    def depends(e: E, g: Group) -> bool:
        return any(x.op == "var" and isinstance(x.ver, Version) and x.ver.node.group is g for x in walk(e))

    def problems(self) -> list:
        """(diagnostic, node) for each construct that can't stand in a ``scan``'s step."""
        out = []
        for n in self.nodes:
            for x in n.all_exprs():
                for e in walk(x):
                    if e.op == "hist" and e.data.cls != "lit" and e.args[0].op == "var" and e.ver is not None \
                            and not e.ver.final:           # with an offset of 0, the value now, not the bar's last
                        out.append((bad("P0102", f"`{e.args[0].data.pine}` is assigned again after this reads its history",
                                        e.span, "an offset of 0 would read another value",
                                        ["give the later value its own name"]).data, n))
                    kinds = [a[1] for a in e.data[1].args] if e.op == "fn" and e.data[1].history else \
                        [T.S] if e.op == "hist" else []
                    fixed = [self.constant(a) for k, a in zip(kinds, e.args) if k in (T.S, T.C)]
                    crossing = e.op == "fn" and e.data[0] in ("ta.crossover", "ta.crossunder", "ta.cross")
                    if fixed and (all(fixed) if crossing else any(fixed)):
                        out.append((bad("P0109", "the history of a value that never changes", e.span,
                                        "a constant has no history in Weir").data, n))
        for g in self.units:
            if not isinstance(g, Group):
                continue
            for n in g.nodes:
                name = n.var.pine if n.var else ""
                if n.kind == "loop":
                    out.append((bad("P0103", "a loop over a variable computed from its own earlier values", n.stmt.span,
                                    "this loop").data, n))
                    continue
                for x in n.all_exprs():
                    for e in walk(x):
                        if e.op == "hist" and self.depends(e, g):
                            if e.args[0].op != "var":
                                out.append((bad("P0102", f"the history of a calculation on `{name}`'s own past", e.span,
                                                "not kept", ["give the calculation its own variable"]).data, n))
                            elif e.data.cls != "lit" or e.data.val > MAX_HISTORY:
                                out.append((bad("P0102", f"`{e.args[0].data.pine}` reads more than {MAX_HISTORY} bars of "
                                                "its own past", e.data.span or e.span, "here").data, n))
                        elif e.op == "fn" and e.data[1].history and self.depends(e, g):
                            out.append((bad("P0102", f"`{e.data[0]}` of a value computed from its own earlier values",
                                            e.span, "inside the calculation of `" + name + "`").data, n))
        return out

    def gaps(self) -> list:
        """(diagnostic, node) for each average over a value that can be ``na`` again once it has begun: Pine leaves such
        bars out of the window, and Weir's result is NaN while one is in it."""
        loose: set[int] = set()                  # versions that can go back to na

        def steady(e) -> bool:
            if e.cls is not None:
                return True
            if e.op == "nan":
                return False
            if e.op == "var":
                return not (isinstance(e.ver, Version) and id(e.ver) in loose)
            if e.op == "tf" and e.data[1] == "gaps":
                return False
            if e.op == "if" or e.op == "pyif":
                c, a, b = e.args
                if c.op == "not":
                    c, a, b = c.args[0], b, a
                if c.op == "fn" and c.data[0] == "na" and a.op == "nan":     # na(x) ? na : ..., x's own first bars
                    return steady(c.args[0]) and steady(b)
                return steady(a) and steady(b)
            if e.op == "fn" and e.data[0] in ("fixnan", "nz"):
                return e.data[0] == "fixnan" or len(e.args) == 1 or steady(e.args[1])
            if e.op == "fn":
                return all(steady(a) for a, spec in zip(e.args, e.data[1].args) if spec[1] == T.S)
            if e.op in ("and", "or", "not") or e.op in COMPARE:
                return True
            return all(steady(a) for a in e.args)

        before = -1
        while before != len(loose):
            before = len(loose)
            for n in self.nodes:
                if n.kind == "loop":
                    if not all(steady(x) for b in n.body for x in b.all_exprs()) or any(
                            id(v) in loose for v in n.entering.values()):
                        loose |= {id(v) for v in n.leaving.values()}
                elif n.kind == "start":          # na until it is first set, and then what it was last set to
                    if id(self.versions[id(n.var)][-1]) in loose:
                        loose.add(id(n.version))
                elif n.version is not None and not (steady(n.expr) and (n.old is None or id(n.old) not in loose)):
                    loose.add(id(n.version))
        out = []
        for n in self.nodes:
            for x in n.all_exprs():
                for e in walk(x):
                    if e.op == "fn" and e.data[0] in T.WINDOWS and not steady(e):
                        out.append((bad("P0109", f"`{e.data[0]}` of a value that is `na` on some bars", e.span,
                                        "Pine leaves those bars out, Weir doesn't",
                                        ["give it a value on every bar, such as `nz(x)`, if that is what you mean"]).data, n))
        return out

    # --- where a value can be NaN ---
    def nan_free(self) -> None:
        changed = True
        while changed:
            changed = False
            for n in self.nodes:
                vs = list(n.leaving.values()) if n.kind == "loop" else [n.version] if n.version else []
                for v in vs:
                    if not v.nan_free:
                        continue
                    ok = n.kind != "loop" and self.defined(n.expr, n.group) and (n.old is None or n.old.nan_free)
                    if n.kind == "start":
                        ok = ok and self.versions[id(n.var)][-1].nan_free
                    if n.kind == "set" and n.var.is_cond:
                        ok = True          # written with `known`
                    if not ok:
                        v.nan_free, changed = False, True

    def find_slow(self) -> set:
        """The variables that hold something from another timeframe, by id. On the chart, what keeps history of one steps
        on every bar (``on="bar"``): left to itself, Weir would step it once per completed higher bar."""
        slow: set[int] = set()

        def visit(n):
            for b in n.body:
                visit(b)
            if n.var is not None and id(n.var) not in slow and (
                    any(self.is_slow(x, slow) for x in n.all_exprs()) or n.old is not None and id(n.old.var) in slow):
                slow.add(id(n.var))

        before = -1
        while before != len(slow):
            before = len(slow)
            for n in self.nodes:
                visit(n)
        return slow

    def is_slow(self, e: E, slow: set | None = None) -> bool:
        slow = self.slow if slow is None else slow
        return any(x.op == "tf" or x.op == "var" and id(x.data) in slow for x in walk(e))

    def defined(self, e: E, g: Group | None = None) -> bool:
        """Whether ``e`` is never NaN. In a group, what it reads from outside has been made so if it is a condition."""
        if e.cls is not None:
            return True
        if g is not None and not self.depends(e, g) and self.types.of(e) is Bool:
            return True
        if e.op == "var":
            return isinstance(e.ver, Version) and e.ver.nan_free
        if e.op in ("not", "or"):
            return True                    # written over `known` operands
        if e.op == "and" or e.op in COMPARE:
            return all(self.defined(a, g) for a in e.args)
        if e.op in ("+", "-"):
            return all(self.defined(a, g) for a in e.args) and any(a.cls is not None for a in e.args)
        if e.op == "neg":
            return self.defined(e.args[0], g)
        if e.op == "if":
            return self.defined(e.args[1], g) and self.defined(e.args[2], g)
        if e.op == "fn":
            return e.data[0] in ("na", "ta.cross") or e.data[0] == "nz" and (
                len(e.args) == 1 or self.defined(e.args[1], g))
        return False


class Units:
    """Every variable's unit, with Weir's own algebra: ``unit[id(var)]`` is a ``Type``, ``NUMBER`` or None."""

    def __init__(self, program: Program):
        self.program = program
        self.unit: dict[int, object] = {}
        self.series: set[int] = set()
        self.problems: list = []       # (diagnostic, node)
        self.node: Node | None = None
        self.quiet, self.plain = True, NUMBER      # what a series of numbers alone counts as, for now
        for n in program.nodes:
            self.mark(n, False)
        self.settle()
        for n in program.nodes:        # a series of plain numbers is a ratio
            self.fix(n)
        self.plain = Ratio
        self.settle()
        self.quiet = False
        for n in program.nodes:
            self.visit(n)

    def mark(self, n: Node, looped: bool) -> None:
        if n.kind == "loop":
            for b in n.body:
                self.mark(b, True)
        elif n.var is not None and (n.expr.cls is None and n.expr.op != "nan" or n.kind == "start" or n.conds
                                    or n.expr.op == "nan" and n.old is None and not looped):
            self.series.add(id(n.var))

    def fix(self, n: Node) -> None:
        for x in [n, *n.body]:
            if x is not n and x.kind == "loop":
                self.fix(x)
            elif x.var is not None and id(x.var) in self.series and self.unit.get(id(x.var)) in (NUMBER, None):
                self.unit[id(x.var)] = Ratio

    def settle(self) -> None:
        for _ in range(60):
            before = dict(self.unit)
            for n in self.program.nodes:
                self.visit(n)
            if before == self.unit:
                return

    def visit(self, n: Node) -> None:
        self.node = n
        if n.kind == "loop":
            for e in n.exprs.values():
                self.of(e)
            for b in n.body:
                self.visit(b)
            return
        for c, _ in n.conds:
            self.condition(c)
        for e in n.exprs.values():
            self.of(e)
        if n.var is not None and n.expr is not None:
            u = self.of(n.expr)
            if n.var.is_cond:
                self.condition(n.expr)
            self.unit[id(n.var)] = self.join(self.unit.get(id(n.var)), u, n.stmt.span,
                                             f"`{n.var.pine}` holds", n.expr)

    def report(self, code, message, span, label="", help_=()) -> None:
        if not self.quiet:
            self.problems.append((PineDiagnostic(code, message, span, label, list(help_)), self.node))

    def join(self, a, b, span, what, e=None):
        if a is None or a == b:
            return b
        if b is None:
            return a
        if a == NUMBER and b != Bool:
            return b
        if b == NUMBER and a != Bool:
            return a
        if Bool in (a, b):
            self.report("P0109", f"{what} a condition and a number", span, "Weir keeps the two apart",
                        ["use `c ? 1 : 0` for a number"])
            return a
        self.report("P0108", f"{what} values in different units: {a.name} and {b.name}", span,
                    f"{a.name} and {b.name}", ["divide by a price (or a volume) first, so that both sides have the "
                                               "same unit"])
        return a

    def condition(self, e: E) -> None:
        u = self.of(e)
        if u is not None and u != Bool and e.op != "bad":
            self.report("P0109", "a number used as a condition", e.span, "compare it with a number, such as `x != 0`")

    def of(self, e: E):
        op = e.op
        if op == "num":
            return Bool if isinstance(e.val, bool) else NUMBER if isinstance(e.val, (int, float)) else None
        if op in ("cfn", "market", "direction"):
            return NUMBER
        if op == "var":
            if e.data.counter:
                return NUMBER
            return self.unit.get(id(e.data))
        if op == "src" and isinstance(e.data, tuple):       # on another timeframe
            return NAMED[T.SERIES[e.data[1]]]
        if op == "src":
            return self.program.columns.get(e.data) or NAMED.get(T.SERIES.get(e.data), Ratio)
        if op == "cal":
            return Ratio
        if op == "session":
            return Bool
        if op in ("hist", "tf"):
            return self.of(e.args[0])
        if op == "neg":
            return self.number(e.args[0])
        if op in ("+", "-", "minmax"):
            a, b = self.number(e.args[0]), self.number(e.args[1])
            return self.join(a, b, e.span, "this combines")
        if op in ("*", "/"):
            a, b = self.number(e.args[0]), self.number(e.args[1])
            if a is None or b is None:
                return a if b is None else b if op == "*" else None
            if a == b == NUMBER:
                return NUMBER
            a, b = (Ratio if x == NUMBER else x for x in (a, b))
            return a * b if op == "*" else a / b
        if op in COMPARE:
            if isinstance(e.args[0].val, str):
                return Bool
            self.join(self.number(e.args[0]), self.number(e.args[1]), e.span, "this compares")
            return Bool
        if op in ("and", "or", "not"):
            for a in e.args:
                self.condition(a)
            return Bool
        if op in ("if", "pyif"):
            self.condition(e.args[0])
            u = self.join(self.of(e.args[1]), self.of(e.args[2]), e.span, "the two branches are")
            return self.plain if u == NUMBER and op == "if" else u
        if op == "fn":
            return self.call(e)
        if op == "item":
            return self.of(e.args[0])
        return None

    def number(self, e: E):
        u = self.of(e)
        if u == Bool:
            self.report("P0109", "a condition used as a number", e.span, "this is true or false",
                        ["use `c ? 1 : 0` for a number"])
            return None
        return u

    def call(self, e: E):
        name, row = e.data
        got = {}
        for (what, kind, *_), a in zip(row.args, e.args):
            if kind == T.C:
                self.condition(a)
            elif kind == T.S:
                if name == "ta.valuewhen":
                    got[what] = self.of(a)
                else:
                    got[what] = self.number(a)
            else:
                got[what] = NUMBER
        if name in ("ta.crossover", "ta.crossunder", "ta.cross"):
            self.join(got["source1"], got["source2"], e.span, "this compares")
        if row.unit in NAMED:
            return NAMED[row.unit]
        if row.unit == "same":
            return self.join(got["source"], got["replacement"], e.span, "this combines")
        if row.unit == "pure":
            u = got["number"]
            if u is not None and u not in (NUMBER, Ratio):
                self.report("P0108", f"`{name}` of a {u.name}", e.span, f"this is a {u.name}",
                            ["take it of a ratio, such as `close / close[1]`"])
            return Ratio
        u = got.get("number" if row.unit == "root" else "base" if row.unit == "power" else row.unit)
        if u == NUMBER:
            return self.plain
        if u is None or row.unit not in ("root", "power"):
            return u
        return u.pow(0.5 if row.unit == "root" else e.args[1].val)


def unit_text(u) -> tuple[str, list] | None:
    """The Python text of a unit, and the names it needs; None for one that can't be written."""
    for name, t in NAMED.items():
        if u == t:
            return name, [name]
    if not isinstance(u, Type) or any(p.denominator != 1 or b not in ("price", "volume") for b, p in u.dims):
        return None
    up = [n for b, p in u.dims for n in [b.capitalize()] * int(p) if p > 0]
    down = [n for b, p in u.dims for n in [b.capitalize()] * int(-p) if p < 0]
    text = " * ".join(up) if up else "Ratio"
    return "".join([text, *(f" / {d}" for d in down)]), sorted({*up, *down, *([] if up else ["Ratio"])})


__all__ = ["Group", "Node", "Program", "Units", "Version", "num", "unit_text"]
