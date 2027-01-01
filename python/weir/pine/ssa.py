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
from .analysis import COMPARE, E, Loop, Set, Var, bad, inputs_of, num, walk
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
        self.cautions: list = []                   # warnings that `gaps` found
        self.rests: list = []                      # inputs whose default it relied on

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
        bars out of the window, and Weir's result is NaN while one is in it. An average of ``ta.stoch`` or ``ta.cci``,
        which are ``na`` only while the price stands still, is warned about instead (``cautions``).

        An input counts for every value it can be given. Where only its default makes an average safe, it is one of
        ``rests``: the output fixes it there."""
        out, self.cautions, _ = self.windows(frozenset())
        self.rests: list = []
        if out:
            better, cautions, facts = self.windows(None)
            if len(better) < len(out):
                rests = list(facts.leaned.values())
                for v in rests[:MAX_RESTS]:      # those that aren't needed for it stay arguments
                    less = frozenset(id(x) for x in rests if x is not v)
                    if len(self.windows(less)[0]) == len(better):
                        rests = [x for x in rests if x is not v]
                self.rests, out, self.cautions = rests, better, cautions
        return out

    def windows(self, trusted) -> tuple:
        """The refusals and warnings of ``gaps``, with the inputs in ``trusted`` (None: all) taken at their defaults."""
        facts = Facts(self, trusted)
        facts.solve()
        out, cautions = [], []
        for n in self.nodes:
            known = facts.of(n.conds)
            for x in n.all_exprs():
                for e in walk(x):
                    if e.op != "fn" or e.data[0] not in T.WINDOWS:
                        continue
                    over = [a for a, spec in zip(e.args, e.data[1].args) if spec[1] == T.S]
                    level, why, _ = facts.least([facts.level(a, known) for a in over])
                    if any(facts.infinite(a, known) for a in over) and level != LOOSE:
                        level, why = LOOSE, ENDLESS
                    if level == RARELY:
                        d = bad("P0109", f"`{e.data[0]}` of `{why}`, which is `na` while its values are all equal", e.span,
                                "Pine leaves those bars out, Weir doesn't",
                                ["after such bars (a halted or barely traded market), signals can come later here than on "
                                 "TradingView, or not at all; to trade the same on both, write "
                                 f"`nz({why}(...), {50 if why == 'ta.stoch' else 0})` in the script on TradingView too"]).data
                        d.severity = "warning"
                        if all(c.span != d.span for c in cautions):
                            cautions.append(d)
                    elif level == LOOSE:
                        help_ = [f"{why}: give it one, such as `nz(x)`, if that is what you mean"]
                        if why in LATE:
                            help_ = [f"{why}: give the later one a value until then, such as `nz(x, y)` with a `y` of the same kind (a price for a price, a number "
                                     "for a number)"]
                        elif why and why != EMPTY:
                            help_ = [f"{why}; choose a value for that case" + (
                                ", such as `b == 0 ? 0 : a / b`" if why in (DIVIDES, ENDLESS) else "")]
                        out.append((bad("P0109", f"`{e.data[0]}` of a value that is `na` on some bars", e.span,
                                        "Pine leaves those bars out, Weir doesn't", help_).data, n))
        return out, cautions, facts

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


MAX_RESTS = 20                     # inputs looked at one by one
SPLITS = 200                       # conditions looked at one by one for one variable
LOOSE, RARELY, SURE = 0, 1, 2      # can be na again; only while the price stands still; never, once it has begun
NOW = NOTHING = frozenset()
LATE = ("one branch has its first value later than the other", "it can be set before the value has begun",
        "the replacement in `nz` begins later", "a branch in the loop can begin later than the rest")
EMPTY = "it is `na` on the bars where the script gives it no value"
DIVIDES = "a division has no value where both sides are 0"
ENDLESS = "a division by 0, or the logarithm of 0, is infinite"
BEST = (SURE, "", NOW)
POSITIVE, AT_LEAST_0 = 2, 1        # what is known of a value's sign
KEEP_SIGN = {"ta.sma", "ta.ema", "ta.rma", "ta.wma", "ta.highest", "ta.lowest", "ta.valuewhen", "fixnan", "math.sum",
             "ta.percentile_nearest_rank", "math.floor", "math.ceil", "math.sign"}
ANY = frozenset({-1, 0, 1})
ROUNDED = ("hlc3", "ohlc4", "hlcc4")   # three or four prices added: a last digit above the high or below the low
NEVER_BELOW_0 = {"math.abs", "math.exp", "ta.atr", "ta.tr", "ta.stdev", "ta.dev", "ta.barssince", "ta.rsi"}
FLIPPED = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
OTHERWISE = {"<": ">=", ">": "<=", "<=": ">", ">=": "<", "==": "!=", "!=": "=="}


class Facts:
    """What can be said of a program's values without running it: which can go back to ``na``, which can be 0 or
    negative. Prices count as above 0. Whatever isn't certain counts as possible."""

    def __init__(self, program: Program, trusted=None):
        self.program, self.trusted = program, trusted
        self.leaned: dict[int, object] = {}      # the inputs whose default something here rests on
        self.levels: dict[int, tuple] = {}       # version -> (level, why, when it begins)
        self.signs: dict[int, int] = {}
        self.wanted = {id(e.ver) for n in program.nodes for x in n.all_exprs() for e in walk(x) if e.op == "var"} | {
            id(vs[-1]) for vs in program.versions.values()}      # not only kept by the next branch
        self.endless: dict[int, bool] = {}       # version -> whether it can be infinite

    def key(self, e: E):
        if e.op == "var":
            return "var", id(e.data), id(e.ver)
        if e.op == "num":
            return "num", repr(e.data)
        if e.op == "hist":
            return "hist", self.key(e.args[0]), self.key(e.data)
        data = (e.data[0], e.data[1].timeframe) if e.op == "fn" else e.data
        return (e.op, data, *map(self.key, e.args))

    def formula(self, e: E) -> E | None:
        """What a variable was set to, when that is all it can hold."""
        v = e.ver
        if e.op != "var" or not isinstance(v, Version) or v.node.kind != "set" or v.node.conds or e.cls is not None:
            return None
        return v.node.expr if self.program.unchanged(v.node.expr, len(self.program.nodes) + 1) else None

    # --- constants ---
    def constant(self, e: E) -> frozenset:
        """The signs a constant can have: -1, 0 and 1, for every value its inputs can be given."""
        if e.op == "var" and e.data.is_input:
            v = e.data
            if v.options is not None:
                found = frozenset(self.of_number(x) for x in v.options)
            else:
                found = frozenset(s for s in ANY if (v.low is None or s > 0 or s == 0 and v.low <= 0 or v.low < 0)
                                  and (v.high is None or s < 0 or s == 0 and v.high >= 0 or v.high > 0))
        elif e.cls == "lit":
            return frozenset({self.of_number(e.val)}) if isinstance(e.val, (int, float)) else ANY
        elif e.op == "var" and e.data.expr is not None:
            return self.constant(e.data.expr)
        else:
            a = [self.constant(x) for x in e.args]
            found = ANY
            if e.op == "neg":
                return frozenset(-s for s in a[0])
            if e.op in ("+", "-"):
                b = a[1] if e.op == "+" else frozenset(-s for s in a[1])
                if {-1, 1} <= a[0] | b:
                    found = ANY
                else:                            # of one sign: 0 only if both are
                    found = a[0] | b if 0 in a[0] & b else (a[0] | b) - {0}
            elif e.op in ("*", "/") and (e.op == "*" or 0 not in a[1]):
                found = frozenset(x * y for x in a[0] for y in a[1])
        if len(found) > 1 and e.cls == "input" and isinstance(e.val, (int, float)):
            inputs = {id(v): v for v in inputs_of(e)}
            if self.trusted is None or set(inputs) <= self.trusted:
                self.leaned.update(inputs)
                return frozenset({self.of_number(e.val)})
        return found

    @staticmethod
    def of_number(v) -> int:
        return (v > 0) - (v < 0)

    def number(self, e: E):
        """A constant's value, for a rule that needs more than its sign; None if an input could change it."""
        if e.cls == "lit":
            return e.val
        inputs = {id(v): v for v in inputs_of(e)}
        if e.cls == "input" and (self.trusted is None or set(inputs) <= self.trusted):
            self.leaned.update(inputs)
            return e.val
        return None

    # --- what a condition says ---
    def of(self, conds) -> frozenset:
        out = set()
        for c, neg in conds:
            out |= self.says(c, not neg)
        return frozenset(out)

    def says(self, c: E, holds: bool, depth=0) -> set:
        """The keys of values that aren't 0 where ``c`` holds, or where it doesn't, and ("has a value", key) of those that
        aren't na there."""
        if depth > 50:
            return set()
        if c.op == "not":
            return self.says(c.args[0], not holds, depth + 1)
        if c.op == ("and" if holds else "or"):
            return self.says(c.args[0], holds, depth + 1) | self.says(c.args[1], holds, depth + 1)
        if c.op == "var":
            e = self.formula(c)
            return self.says(e, holds, depth + 1) if e is not None else set()
        if c.op == "fn" and c.data[0] == "na" and not holds:
            return {("has a value", self.key(c.args[0]))}
        if c.op not in FLIPPED:
            return set()
        if holds:                                # a comparison with na is false
            return {("has a value", self.key(x)) for x in c.args} | self._says(c, holds)
        return self._says(c, holds)

    def _says(self, c: E, holds: bool) -> set:
        a, b = c.args
        op = c.op if holds else OTHERWISE[c.op]
        if a.cls is not None:
            a, b, op = b, a, FLIPPED[op]
        if b.cls is None:                        # hh > ll: their difference isn't 0
            return {("-", None, self.key(a), self.key(b)), ("-", None, self.key(b), self.key(a))} \
                if op in ("!=", "<", ">") else set()
        if a.cls is not None or isinstance(b.val, (bool, str)) or b.val is None:
            return set()
        v = self.constant(b)
        sure = {"!=": v == {0}, "==": 0 not in v, ">": -1 not in v, "<": 1 not in v, ">=": v == {1}, "<=": v == {-1}}[op]
        return {self.key(a)} if sure else set()

    def nonzero(self, e: E, known, depth=0) -> bool:
        if depth > 50:
            return False
        if e.cls is not None:
            return isinstance(e.val, (int, float)) and 0 not in self.constant(e)
        if self.key(e) in known or self.sign(e, known) == POSITIVE:
            return True
        if e.op in ("*", "/"):
            return self.nonzero(e.args[0], known, depth + 1) and (e.op == "/" or self.nonzero(e.args[1], known, depth + 1))
        if e.op == "neg" or e.op == "fn" and e.data[0] == "math.abs":
            return self.nonzero(e.args[0], known, depth + 1)
        f = self.formula(e)
        return f is not None and self.nonzero(f, known, depth + 1)

    def sign(self, e: E, known=frozenset(), depth=0) -> int:
        s = self._sign(e, known, depth)
        return POSITIVE if s == AT_LEAST_0 and known and self.key(e) in known else s

    def bounds(self, e: E, below: bool, depth=0) -> set:
        """The prices of the same bar that ``e`` is never below, or never above."""
        if depth > 50:
            return set()
        if e.op == "src":
            spec, name = e.data if isinstance(e.data, tuple) else ("", e.data)
            if T.SERIES.get(name) != "Price":
                return set()
            if name in ROUNDED:
                return {(spec, name)}
            names = [x for x in T.SERIES if x not in ROUNDED] if name == ("high" if below else "low") else (
                name, "low" if below else "high")
            return {(spec, x) for x in names if T.SERIES[x] == "Price"}
        if e.op == "var":
            f = self.formula(e)
            return self.bounds(f, below, depth + 1) if f is not None else set()
        if e.op == "fn" and e.data[0] == ("ta.highest" if below else "ta.lowest"):
            if len(e.args) == 1:                 # of the high or the low by itself
                return self.bounds(E("src", data=(e.data[1].timeframe, "high" if below else "low")
                                     if e.data[1].timeframe else "high" if below else "low"), below)
            return self.bounds(e.args[0], below, depth + 1)
        if e.op == "minmax" and e.data == ("maximum" if below else "minimum"):
            return self.bounds(e.args[0], below, depth + 1) | self.bounds(e.args[1], below, depth + 1)
        return set()

    def _sign(self, e: E, known, depth) -> int:
        if e.cls is not None:
            if isinstance(e.val, (bool, str)) or e.val is None:
                return 0
            v = self.constant(e)
            return POSITIVE if v == {1} else AT_LEAST_0 if -1 not in v else 0
        if depth > 50:
            return 0
        of = [self.sign(a, known, depth + 1) for a in e.args] if e.op != "var" else []
        if e.op == "src":
            unit = T.SERIES.get(e.data[1] if isinstance(e.data, tuple) else e.data)
            return POSITIVE if unit == "Price" else AT_LEAST_0 if unit == "Volume" else 0
        if e.op == "var":
            v = e.ver
            if not isinstance(v, Version) or v.node.kind != "set":
                return 0
            if id(v) not in self.signs:
                self.signs[id(v)] = 0            # while it is being worked out: one that reads itself stays unknown
                s = self.sign(v.node.expr, frozenset(), depth + 1)
                old = v.node.old
                if v.node.conds:
                    s = min(s, self.sign(E("var", data=old.var, ver=old), frozenset(), depth + 1)) if old is not None else 0
                self.signs[id(v)] = s
            return self.signs[id(v)]
        if e.op == "neg":                        # -min(x, 0)
            x = e.args[0]
            return AT_LEAST_0 if x.op == "minmax" and x.data == "minimum" and any(
                a.cls is not None and isinstance(a.val, (int, float)) and 1 not in self.constant(a) for a in x.args) else 0
        if e.op == "+":
            return max(of) if min(of) > 0 else 0
        if e.op == "*":
            return max(min(of), AT_LEAST_0 if self.key(e.args[0]) == self.key(e.args[1]) else 0)
        if e.op == "/":
            return 0 if of[1] != POSITIVE else min(of[0], AT_LEAST_0) if self.infinite(e.args[1], known) else of[0]
        if e.op == "minmax":
            return max(of) if e.data == "maximum" else min(of)
        if e.op in ("if", "pyif"):
            return min(of[1:])
        if e.op in ("hist", "tf"):
            return of[0]
        if e.op == "-":
            return AT_LEAST_0 if self.bounds(e.args[0], True) & self.bounds(e.args[1], False) else 0
        if e.op == "item":
            name = e.args[0].data[0] if e.args[0].op == "fn" else ""
            return self.sign(e.args[0].args[0], known, depth + 1) if name in ("ta.bb", "ta.kc") and e.data == 0 else \
                AT_LEAST_0 if name == "ta.dmi" else 0
        if e.op != "fn":
            return 0
        name = e.data[0]
        if name in NEVER_BELOW_0:
            return AT_LEAST_0
        if name == "ta.stoch":                   # of a source that isn't below the lows
            return AT_LEAST_0 if self.bounds(e.args[0], True) & self.bounds(e.args[2], False) or \
                self.key(e.args[0]) == self.key(e.args[2]) else 0
        if name == "math.sum" and not self.bounds(e.args[0], True):
            return 0                             # kept as a running total, which can end a last digit below 0
        if name in ("math.floor", "math.ceil", "math.sqrt") or name in KEEP_SIGN:
            s = of[1] if name == "ta.valuewhen" else of[0]
            return min(s, AT_LEAST_0) if name == "math.floor" else s
        if name == "nz":
            return min(of[0], of[1] if len(of) > 1 else AT_LEAST_0)
        if name == "math.pow":
            k = self.number(e.args[1])
            return of[0] or (AT_LEAST_0 if k is not None and k == int(k) and k % 2 == 0 else 0)
        return 0

    def infinite(self, e: E, known=NOTHING, depth=0) -> bool:
        """Whether a value can be infinite: something else than 0 divided by 0, or the logarithm of 0."""
        if e.cls is not None or e.op in ("and", "or", "not", "src", "nan") or e.op in COMPARE:
            return False
        if depth > 50:
            return True
        if e.op == "var":
            v = e.ver
            if not isinstance(v, Version):
                return False
            return self.endless.get(id(v), False)
        if e.op in ("if", "pyif"):
            c, a, b = e.args
            return self.infinite(a, known | self.says(c, True), depth + 1) or \
                self.infinite(b, known | self.says(c, False), depth + 1)
        name = e.data[0] if e.op == "fn" else ""
        if e.op == "/" and not self.nonzero(e.args[1], known) or name == "math.log" and self.sign(e.args[0], known) != POSITIVE \
                or name == "ta.roc" and not self.nonzero(e.args[0], known) \
                or name == "math.pow" and -1 in self.constant(e.args[1]) and not self.nonzero(e.args[0], known):
            return True
        return name != "na" and any(self.infinite(a, known, depth + 1) for a in e.args)

    # --- na ---
    # When a value begins is a set of atoms, the latest of which counts: (what adds to the wait, bars). An input's length
    # stays a name, so what is found holds for its other values too. An atom of ("?", ...) begins at an unknown bar.
    @staticmethod
    def later(start: frozenset, bars) -> frozenset:
        """``start`` and then ``bars`` more: a number, or a constant expression."""
        name, k = ((), bars) if isinstance(bars, int) else bars
        return frozenset((tuple(sorted((*base, *name))), n + k) for base, n in start or {((), 0)}) - {((), 0)}

    def bars(self, e: E, less=0) -> tuple:
        if e.cls == "lit" and isinstance(e.val, int):
            return (), e.val - less
        return (repr(self.key(e)),), -less

    @staticmethod
    def by(a: frozenset, b: frozenset) -> bool:
        """Whether ``a`` has begun, for certain, when ``b`` has."""
        return all(n <= 0 and not base or any(base == other and n <= k for other, k in b) for base, n in a)

    def begins(self, c: E, holds: bool, depth=0) -> frozenset:
        """No later than the first bar on which ``c`` can hold (or not hold): a comparison with na is false."""
        if depth > 50:
            return NOW
        if c.op == "not":
            return self.begins(c.args[0], not holds, depth + 1)
        if c.op == ("and" if holds else "or"):
            return self.begins(c.args[0], holds, depth + 1) | self.begins(c.args[1], holds, depth + 1)
        if c.op == "var":
            f = self.formula(c)
            return self.begins(f, holds, depth + 1) if f is not None else NOW
        if holds and (c.op in COMPARE or c.op == "fn" and c.data[0] in ("ta.crossover", "ta.crossunder")):
            return self.first(c.args[0]) | self.first(c.args[1])
        if not holds and c.op == "fn" and c.data[0] == "na":
            return self.first(c.args[0])
        return NOW

    def first(self, e: E) -> frozenset:
        """No later than the first bar on which ``e`` has a value: one that comes and goes can have it at once."""
        level, _, start = self.level(e, NOTHING)
        return NOW if level == LOOSE else start

    def level(self, e: E, known, var=None) -> tuple:
        """(LOOSE, RARELY or SURE, why, when it begins) of a value where ``known`` holds. ``var`` is what it is assigned
        to, whose last value a branch may keep."""
        if e.cls is not None or ("has a value", self.key(e)) in known:
            return SURE, "", NOW
        if e.op == "nan":
            return LOOSE, EMPTY, NOW
        if e.op == "var":
            return self.levels.get(id(e.ver), BEST)
        if e.op == "tf":
            if e.data[1] == "gaps":
                return LOOSE, "`barmerge.gaps_on` leaves the bars between empty", NOW
            level, why, start = self.level(e.args[0], known)       # on its own bars: how many is part of the name
            return level, why, frozenset({(("?", repr(e.data), repr(sorted(start))), 0)})
        if e.op in ("if", "pyif"):
            c, a, b = e.args
            yes, no = known | self.says(c, True), known | self.says(c, False)
            keeps = [var is not None and (x.op == "hist" and x.data.cls == "lit" and x.data.val == 1 and x.args[0].op == "var" and x.args[0].data is var or x.op == "var"
                                          and x.data is var and isinstance(x.ver, Version) and x.ver.node.kind == "start")
                     for x in (a, b)]
            if c.op == "fn" and c.data[0] == "na" and a.op == "nan":     # na(x) ? na : ..., x's own first bars
                return self.least([self.level(c.args[0], known), self.level(b, known)])
            if c.op == "not" and c.args[0].op == "fn" and c.args[0].data[0] == "na" and b.op == "nan":
                return self.least([self.level(c.args[0].args[0], known), self.level(a, known)])
            if any(keeps):                       # its last value, until the other branch gives another
                x, at, facts = (b, self.begins(c, False), no) if keeps[0] else (a, self.begins(c, True), yes)
                return self.kept(self.level(x, facts), at, var)
            return self.either(self.begins(c, True), self.level(a, yes), self.level(b, no), self.begins(c, False))
        if e.op in ("and", "or", "not") or e.op in COMPARE:
            return BEST
        if e.op == "hist":
            level, why, start = self.level(e.args[0], known)
            return level, why, self.later(start, self.bars(e.data))
        if e.op == "item":
            level, why, start = self.level(e.args[0], known)
            name = e.args[0].data[0] if e.args[0].op == "fn" else ""
            if name == "ta.kc" and e.data == 0:  # its middle line begins at once, the bands one bar later
                start = self.level(e.args[0].args[0], known)[2]
            elif name == "ta.dmi" and e.data < 2:
                start = self.ranges(e.args[0])
            return level, why, start
        if e.op == "fn":
            return self.function(e, known)
        found = [self.level(a, known) for a in e.args]
        if e.op == "/" and not self.nonzero(e.args[1], known):
            found.append((LOOSE, DIVIDES, NOW))
        elif e.op in ("+", "-", "*", "/") and any(self.infinite(a, known) for a in e.args) and not any(
                a.cls is not None and 0 not in self.constant(a) for a in e.args):
            found.append((LOOSE, ENDLESS, NOW))
        return self.least(found)

    def function(self, e: E, known) -> tuple:
        name, row = e.data
        found = [self.level(a, known) for a, spec in zip(e.args, row.args) if spec[1] == T.S]
        x = e.args[0] if e.args else None
        length = {spec[0]: a for a, spec in zip(e.args, row.args)}.get("length")
        if name == "nz":
            other = found[1] if len(found) > 1 else BEST
            if found[0][0] == SURE:              # the replacement counts on its first bars only
                return other if self.by(other[2], found[0][2]) else self.either(NOW, found[0], other)
            return other if not other[2] else (LOOSE, "the replacement in `nz` begins later", NOW)
        if name == "na":
            return BEST
        if name == "fixnan":
            return SURE, "", found[0][2] if found[0][0] == SURE else frozenset({(("?", repr(self.key(e))), 0)})
        if name in T.WINDOWS and any(self.infinite(a, known) for a, spec in zip(e.args, row.args) if spec[1] == T.S):
            found.append((LOOSE, ENDLESS, NOW))
        if name in ("ta.stoch", "ta.cci"):
            found.append((RARELY, name, NOW))
        elif name == "math.sqrt" and not self.sign(x, known):
            found.append((LOOSE, "`math.sqrt` of a negative number is `na`", NOW))
        elif name == "math.log" and self.sign(x, known) != POSITIVE:
            found.append((LOOSE, "`math.log` has no value at 0 or below", NOW))
        elif name == "math.pow":
            k = self.number(e.args[1])
            if not (k is not None and k == int(k) or self.sign(x, known)) or \
                    -1 in self.constant(e.args[1]) and not self.nonzero(x, known):
                found.append((LOOSE, "`math.pow` can have no value for this base and exponent", NOW))
        elif name == "ta.roc" and not self.nonzero(x, known):
            found.append((LOOSE, "`ta.roc` divides by an earlier value, which can be 0", NOW))
        level, why, start = self.least(found)
        if name in ("ta.valuewhen", "ta.barssince"):
            return level, why, frozenset({(("?", repr(self.key(e))), 0)})
        if name == "ta.rsi" or name in ("ta.change", "ta.mom", "ta.roc"):
            start = self.later(start, self.bars(length))
        elif name == "ta.dmi":
            start = self.later(self.ranges(e), self.bars(e.args[1], 1))
        elif name == "ta.tr":
            start = self.later(start, 0 if self.number(e.args[0]) else 1)
        elif name == "ta.kc":
            start = self.later(start, 1) | self.later(NOW, 1)
        elif length is not None and name != "ta.ema":
            start = self.later(start, self.bars(length, 1))
        return level, why, start

    def ranges(self, e: E) -> frozenset:
        """When ``ta.dmi``'s two lines begin: a true range above 0 has to come first."""
        return frozenset({(("?", repr(self.key(e))), 0)})

    def either(self, at, a: tuple, b: tuple, other=NOW) -> tuple:
        """``a`` on the bars where a condition that can't hold before ``at`` does, else ``b``; the condition can't fail
        before ``other``."""
        a, b = (*a[:2], NOW if self.by(a[2], at) else a[2]), (*b[:2], NOW if self.by(b[2], other) else b[2])
        low = self.least([a, b])
        if low[0] != LOOSE and not (self.by(b[2], at | a[2]) and self.by(a[2], at | b[2])):
            return LOOSE, "one branch has its first value later than the other", NOW
        return low[0], low[1], b[2]

    def kept(self, x: tuple, at, var: Var) -> tuple:
        """A variable that is set to ``x`` where a condition holds, and keeps its value elsewhere."""
        if x[0] != LOOSE and not self.by(x[2], at):
            return LOOSE, "it can be set before the value has begun", NOW
        return x[0], x[1], frozenset({(("?", str(id(var))), 0)})

    @staticmethod
    def least(found: list) -> tuple:
        low = min(found, default=BEST, key=lambda r: r[0])
        return low[0], low[1], frozenset().union(*(r[2] for r in found))

    def find_endless(self) -> None:
        """The variables that can be infinite: more of them until nothing changes."""
        more = True
        while more:
            more = False
            for n in self.program.nodes:
                made = list(n.leaving.values()) if n.kind == "loop" else [n.version] if n.version is not None else []
                if not made or self.endless.get(id(made[0])):
                    continue
                before = [*n.entering.values(), *([n.old] if n.old is not None else []),
                          *([self.program.versions[id(n.var)][-1]] if n.kind == "start" else [])]
                if any(self.endless.get(id(x)) for x in before) or (
                        any(self.infinite(x) for b in self.inside(n) for x in b.all_exprs()) if n.kind == "loop" else
                        self.infinite(n.expr, self.of(n.conds))):
                    self.endless.update((id(v), True) for v in made)
                    more = True

    def solve(self) -> None:
        """Every variable's level: from the best there is, lowered until nothing changes."""
        before = None
        while before != len(self.endless):       # 1 over an infinite value is 0, and over 0 infinite again
            before = len(self.endless)
            self.signs.clear()
            for n in self.program.nodes:         # in order, so that each finds those before it done
                if n.kind == "set" and n.version is not None:
                    self.sign(E("var", data=n.var, ver=n.version))
            self.find_endless()
        for passes in range(len(self.program.nodes) + 60):
            before = dict(self.levels)
            for n in self.program.nodes:
                self.node(n, passes > 50)
            if self.levels == before:
                return
        self.levels = {id(v): (LOOSE, "", NOW) for vs in self.program.versions.values() for v in vs}

    def node(self, n: Node, stop: bool) -> None:
        if n.kind == "loop":
            found = [self.level(x, NOTHING) for b in n.body for x in b.all_exprs()]
            found += [self.levels.get(id(v), BEST) for v in n.entering.values()]
            level = self.least(found)
            if level[2] and any(b.conds for b in self.inside(n)):
                level = LOOSE, "a branch in the loop can begin later than the rest", NOW
            made = list(n.leaving.values())
        elif n.version is None:
            return
        else:
            made = [n.version]
            if n.kind == "start":                # its first value, and then what it was last set to
                level = self.levels.get(id(self.program.versions[id(n.var)][-1]), BEST)
                if n.expr.op == "nan" and level[0] != LOOSE:
                    level = level[0], level[1], frozenset({(("?", str(id(n.var))), 0)})
            else:
                level = self.level(n.expr, self.of(n.conds), n.var)
                if n.old is not None and id(n.version) in self.wanted and (found := self.branches(n.version, {}, [SPLITS])) is not None:
                    level = found
                elif n.old is not None:
                    old, at = self.levels.get(id(n.old), BEST), NOW
                    for c, neg in n.conds:
                        at = at | self.begins(c, not neg)
                    if old[0] != LOOSE and old[2] == frozenset({(("?", str(id(n.var))), 0)}):
                        level = self.kept(level, at, n.var)
                        level = self.least([level, (*old[:2], NOW)])
                    else:
                        level = self.either(at, level, old)
        for v in made:
            old = self.levels.get(id(v), BEST)
            if level == old:
                continue
            if stop and level[2] != old[2]:      # it begins later each time it is looked at
                level = level[0], level[1], frozenset({(("?", str(id(v))), 0)})
            self.levels[id(v)] = level if level[0] <= old[0] else (*old[:2], level[2])

    def truth(self, c: E, held: dict, depth=0):
        """Whether ``c`` holds where the conditions in ``held`` do or don't; None if they don't say."""
        k = self.key(c)
        if k in held:
            return held[k][1]
        if depth > 50:
            return None
        if c.op == "not":
            t = self.truth(c.args[0], held, depth + 1)
            return None if t is None else not t
        if c.op in ("and", "or"):
            found = [self.truth(a, held, depth + 1) for a in c.args]
            absorbing = c.op == "or"
            return absorbing if absorbing in found else None if None in found else not absorbing
        f = self.formula(c) if c.op == "var" else None
        return self.truth(f, held, depth + 1) if f is not None else None

    def branches(self, v: Version, held: dict, left: list) -> tuple | None:
        """The level of a variable that some branches set, one condition at a time, so that a value no branch leaves
        isn't counted. None when that takes too long."""
        n = v.node
        while n.kind == "set" and n.old is not None and any(self.truth(c, held) is neg for c, neg in n.conds):
            v = n.old                            # this branch isn't taken
            n = v.node
        if n.kind != "set":
            return self.levels.get(id(v), BEST)
        open_ = next((c for c, neg in n.conds if self.truth(c, held) is None), None)
        if open_ is None:
            known, at = NOTHING, NOW
            for c, holds in held.values():
                known, at = known | self.says(c, holds), at | self.begins(c, holds)
            level = self.level(n.expr, known, n.var)
            return level if not self.by(level[2], at) else (*level[:2], NOW)
        left[0] -= 1
        if left[0] < 0 or open_.cls is not None:
            return None
        k = self.key(open_)
        yes, no = self.branches(v, {**held, k: (open_, True)}, left), self.branches(v, {**held, k: (open_, False)}, left)
        if yes is None or no is None:
            return None
        kept = frozenset({(("?", str(id(n.var))), 0)})
        if kept in (yes[2], no[2]):              # one keeps the last value: each other one must be there when it is set
            low = self.least([yes, no])
            return low if low[0] == LOOSE or low[2] == kept else (LOOSE, "it can be set before the value has begun", NOW)
        return self.either(self.begins(open_, True), yes, no, self.begins(open_, False))

    def inside(self, n: Node):
        for b in n.body:
            yield b
            yield from self.inside(b)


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
