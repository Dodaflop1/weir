"""The output file (design 0033, §4.2 to §4.6 and §5.3): Weir source, with the script's own names and order.

Only names the lexer accepted, numbers and the tables' own text reach the code. Text from the script (titles, the
licence lines) is written in comments only, with anything that could end a comment taken out.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import hashlib
import re

from ..units import Bool
from . import tables as T
from .analysis import COMPARE, E, Var, walk
from .orders import Plan, Settings, key
from .ssa import Group, Node, Program, Version, unit_text

IMPORTER_VERSION = "1"
WIDTH = 116
CMP, OR, AND, ADD, MUL, NEG, ATOM = 1, 2, 4, 6, 7, 8, 10
OWN = {"t", "known", "hist", "make", "math", "SIZE", "COSTS", "CAPITAL", "TICK", "POINT_VALUE", "BAR", "CALENDAR", "NAN",
       "Orders", "pine", "weir", "strategy"}
RESERVED = {*T.TAKEN.split(), *OWN, *T.SERIES}


def plain(text: str, limit: int = 200) -> str:
    """Text from the script made safe for a comment: printable, on one line."""
    return "".join(c if c.isprintable() else " " for c in text)[:limit].strip()


def file_label(name: str) -> str:
    """A file's name for the header's first line, where Python would act on ``coding:``."""
    return re.sub(r"[^\w .+-]", "_", name, flags=re.ASCII)[:100] or "script.pine"


def literal(value, series: bool) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int) and series:
        value = float(value)
    return repr(value)


def ranges(lines) -> str:
    out, lines = [], sorted(set(lines))
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j + 1] == lines[j] + 1:
            j += 1
        out.append(str(lines[i]) if i == j else f"{lines[i]}-{lines[j]}")
        i = j + 1
    return ", ".join(out)


class Writer:
    def __init__(self, program: Program, plan: Plan, settings: Settings, pinned: set, options):
        self.program, self.plan, self.settings, self.pinned, self.options = program, plan, settings, pinned, options
        self.uses: set[str] = set()              # names imported from weir
        self.helpers: set[str] = set()           # from weir.pine
        self.inputs = {"open", "high", "low", "close"}
        self.derived: set[str] = set()
        self.clock = False
        self.clocks: dict[str, str] = {}         # the timeframes declared, and their names
        self.higher = False                      # inside a request: Weir's own inference steps on its bars
        self.market: set[str] = set()            # BAR and CALENDAR, when they are read
        self.taken: set[str] = set()
        self.readers: dict | None = None         # version -> the groups that read it
        self.tried: dict[str, int] = {}          # the numbers a name already has
        self.script: set[str] = set()            # the script's own names, which no other value gets
        self.args: list[Var] = []
        self.lines: list[tuple[str, list]] = []  # (text, the script's lines it comes from)
        self.group: Group | None = None
        self.captured: dict = {}
        self.outside: list = []
        self.unpack: list = []
        self.needs_on = False
        self.inside: set[str] = set()            # the names of the step being written
        self.pasts: dict[tuple, str] = {}
        self.local: dict[int, str] = {}
        self.columns: list[tuple] = []           # (name, unit) of a partial translation's inputs
        self.comments = True                     # each line's place in the script, after it

    # --- names ---
    def fresh(self, wanted: str, script=False) -> str:
        base = wanted + "_" if wanted in RESERVED else wanted
        if base.startswith("__"):
            base = "v" + base
        name, k = base, self.tried.get(base, 2)
        if base in self.taken and k > 2:
            name = f"{base}_{k - 1}"
        while name in self.taken or name in RESERVED or name in self.inside or name in self.script and not script:
            name, k = f"{base}_{k}", k + 1
            if not self.inside:
                self.tried[base] = k
        self.taken.add(name)
        return name

    def own(self, wanted: str) -> str:
        """A name inside one step: another step may use it too, but nothing the script or the step reads has it."""
        name, k = wanted, 2
        while name in self.taken or name in RESERVED or name in self.inside:
            name, k = f"{wanted}_{k}", k + 1
        self.inside.add(name)
        return name

    def name_all(self) -> None:
        """One name per variable; an assignment that is read after the next one was made gets its own."""
        for n in self.program.nodes:
            for x in [n, *self.inner(n)]:
                if x.var is not None and not x.var.name:
                    x.var.name = self.fresh(x.var.pine, not (x.var.is_cond or x.var.made))
                if x.kind == "loop" and not x.stmt.var.name:
                    x.stmt.var.name = self.fresh(x.stmt.var.pine, True)
                    for v in x.stmt.writes:
                        v.name = v.name or self.fresh(v.pine, not (v.is_cond or v.made))
        apart: set[int] = set()                  # versions that need a name of their own
        for g in self.program.units:
            if not isinstance(g, Group):
                continue
            written = {id(n.var) for n in g.nodes}
            for n in g.nodes:                    # inside the step, the plain name is the step's own
                apart |= {id(v) for v in n.reads if v.node.group is not g and id(v.var) in written}
        for n in self.program.nodes:             # a value of the step before its last is an output of its own
            apart |= {id(v) for v in n.reads if v.node.group is not None and n.group is not v.node.group and not v.final}
        while True:                              # follow the plain names through the output, line by line
            before = len(apart)
            holds: dict[int, Version] = {}
            for u in self.program.units:
                nodes = u.nodes if isinstance(u, Group) else [u]
                for n in nodes:
                    for v in n.reads:
                        if n.group is not None and v.node.group is n.group or id(v) in apart:
                            continue
                        now = holds.get(id(v.var))
                        if now is not None and now is not v:
                            apart.add(id(v) if not v.final else id(now))
                for n in nodes:
                    made = list(n.leaving.values()) if n.kind == "loop" else [n.version] if n.version else []
                    for v in made:
                        if id(v) not in apart and (n.group is None or v.final):
                            holds[id(v.var)] = v
            for var in holds:                    # and the plain name ends as the script's last value, or isn't used
                last = self.program.versions[var][-1]
                if id(last) in apart:
                    apart |= {id(v) for v in self.program.versions[var] if v.node.group is None}
                elif holds[var] is not last:
                    apart.add(id(holds[var]))
            if len(apart) == before:
                break
        for vs in self.program.versions.values():
            for v in vs:
                v.name = self.fresh(f"{v.var.name}_{v.k}") if id(v) in apart else v.var.name

    def inner(self, n: Node):
        for b in n.body:
            yield b
            yield from self.inner(b)

    # --- expressions: (text, how tightly it binds) ---
    def wrap(self, e: E, above: int, series=True) -> str:
        text, p = self.text(e, series)
        return f"({text})" if p <= above else text

    def arg(self, e: E, series=True) -> str:
        return self.text(e, series)[0]

    def free(self, e: E) -> bool:
        return self.program.defined(e, self.group)

    def condition(self, e: E, negated=False) -> tuple[str, int]:
        """A condition as Pine reads it: na is false."""
        text, p = self.text(e, True)
        if not self.free(e) and not text.startswith("known("):
            self.helpers.add("known")
            text, p = f"known({text})", ATOM
        if negated:
            return "~" + (text if p > NEG else f"({text})"), NEG
        return text, p

    def text(self, e: E, series=True) -> tuple[str, int]:
        if self.group is not None and e.cls is None and e.op != "nan" and not self.program.depends(e, self.group):
            return self.capture(e), ATOM
        op = e.op
        if op == "num":
            s = literal(e.val, series)
            return s, NEG if s.startswith("-") else ATOM
        if op == "nan":
            self.helpers.add("NAN")
            return "NAN", ATOM
        if op == "market":
            return e.data, ATOM
        if op == "cfn":
            args = [self.arg(a, False) for a in e.args]
            form = T.CONSTANT[e.data]
            wrapped = [self.wrap(a, ADD, False) for a in e.args] if e.data in ("math.round", "math.pow") else args
            s = form.format(*wrapped, args=", ".join(args))
            return s, ADD if e.data == "math.pow" else ATOM
        if op == "var":
            return self.variable(e), ATOM
        if op == "src" and isinstance(e.data, tuple):
            return self.on_clock(*e.data), ATOM
        if op == "src":
            return self.source(e.data), ATOM
        if op == "tf":
            return self.request(e), ATOM
        if op == "session":
            return self.session(e.data), ATOM
        if op == "cal":
            name, tz = e.data
            self.clock = True
            self.uses.update(T.CALENDAR_USES[name])
            return T.CALENDAR[name].format(tz=f'"{tz}"'), ATOM
        if op == "hist":
            return self.history(e), ATOM
        if op == "neg":
            return "-" + self.wrap(e.args[0], MUL, series), NEG
        if op in ("+", "-", "*", "/"):
            series = series and e.cls is None
            p = ADD if op in "+-" else MUL
            return f"{self.wrap(e.args[0], p - 1, series)} {op} {self.wrap(e.args[1], p, series)}", p
        if op in COMPARE:
            series = e.cls is None
            return f"{self.wrap(e.args[0], AND, series)} {op} {self.wrap(e.args[1], AND, series)}", CMP
        if op == "minmax":
            self.uses.add(e.data)
            return f"{e.data}({self.arg(e.args[0])}, {self.arg(e.args[1])})", ATOM
        if op in ("and", "or", "not"):
            return self.logic(e)
        if op == "if":
            self.uses.add("where")
            boolean = self.program.types.of(e) == Bool
            a, b = ("False" if x.op == "nan" and boolean else self.arg(x) for x in e.args[1:])
            return f"where({self.condition(e.args[0])[0]}, {a}, {b})", ATOM
        if op == "pyif":
            c, a, b = (self.wrap(x, 0, x is not e.args[0]) for x in e.args)
            return f"({a} if {c} else {b})", ATOM
        if op == "fn":
            return self.call(e), ATOM
        if op == "item":
            return f"{self.call(e.args[0])}[{e.data}]", ATOM
        raise AssertionError(op)

    def logic(self, e: E) -> tuple[str, int]:
        if e.cls is not None:                       # Python's own, on constants
            if e.op == "not":
                return f"(not {self.arg(e.args[0], False)})", ATOM
            return "(" + f" {e.op} ".join(self.arg(a, False) for a in e.args) + ")", ATOM
        if e.op == "not":
            return self.condition(e.args[0], True)
        if e.op == "and":
            return f"{self.wrap(e.args[0], AND - 1)} & {self.wrap(e.args[1], AND)}", AND
        parts = []
        for a in e.args:
            s, p = self.condition(a)
            parts.append(s if p > OR or a.op == "or" and a is e.args[0] else f"({s})")
        return " | ".join(parts), OR

    def variable(self, e: E) -> str:
        v = e.ver
        if e.data.is_input and e.data not in self.args and e.data not in self.pinned:
            self.args.append(e.data)
        if id(e.data) in self.local:
            return self.local[id(e.data)]
        if isinstance(v, Version):
            return v.var.name if self.group is not None and v.node.group is self.group else v.name
        return e.data.name

    def source(self, name: str) -> str:
        if name in T.DERIVED:
            self.derived.add(name)
        else:
            self.inputs.add(name)
        return name

    def history(self, e: E) -> str:
        x, offset = e.args[0], e.data
        if self.group is not None and x.op == "var" and self.program.depends(x, self.group):
            k = offset.val
            return self.past(x.data, k)
        on = self.on(x)
        if offset.cls == "lit" and offset.op == "num":
            self.uses.add("lag")
            return f"lag({self.arg(x)}, {offset.val}{on})"
        self.helpers.add("hist")
        return f"hist({self.arg(x)}, {self.arg(offset, False)}{on})"

    # --- timeframes ---
    def on(self, *read) -> str:
        """``on="bar"`` for what keeps history of a higher timeframe's value on the chart (§4.7)."""
        return ', on="bar"' if not self.higher and any(self.program.is_slow(e) for e in read) else ""

    def clock_name(self, spec: str) -> str:
        if spec not in self.clocks:
            self.clocks[spec] = self.fresh(T.CLOCKS.get(spec, f"tf_{spec}"))
            self.uses.add("timeframe")
            self.market |= {"BAR", "CALENDAR"}
            self.clock = True
        return self.clocks[spec]

    def on_clock(self, spec: str, name: str) -> str:
        tf = self.clock_name(spec)
        for x in re.findall(r"\b(open|high|low|close|volume)\b", T.DERIVED.get(name, name)):
            self.inputs.add(x)
        if name in T.DERIVED:
            return "(" + re.sub(r"\b(open|high|low|close)\b", lambda m: T.ON_CLOCK[m.group()].format(tf),
                                T.DERIVED[name]) + ")"
        return T.ON_CLOCK[name].format(tf)

    def request(self, e: E) -> str:
        """A ``request.security``: the value of the last completed bar."""
        spec, form = e.data
        tf = self.clock_name(spec)
        before, self.higher = self.higher, True
        text = self.arg(e.args[0])
        self.higher = before
        if form == "ahead":                       # one chart bar later: the bar that completes it still shows the last
            self.uses.add("lag")
            return f'lag({text}, 1, on="bar")'
        if form == "gaps":
            self.uses.add("where")
            boolean = self.program.types.of(e) == Bool
            if not boolean:
                self.helpers.add("NAN")
            return f"where({tf}.closed, {text}, {'False' if boolean else 'NAN'})"
        return text

    def session(self, which: str) -> str:
        self.clock = True
        o = self.options
        opens, _, closes = (o.session or "").partition("-")
        if which == "first":
            self.uses.add("session_open")
            return f'session_open(t, "{opens}", "{o.tz}")'
        self.uses.add("session_close")
        self.market.add("BAR")
        if o.calendar is not None:
            self.market.add("CALENDAR")
            return "session_close(t, bar=BAR, calendar=CALENDAR)"
        return f'session_close(t, "{closes}", "{o.tz}", bar=BAR)'

    def past(self, v: Var, k: int) -> str:
        self.depth[id(v)] = max(self.depth.get(id(v), 0), k)
        for j in range(1, k + 1):
            if (id(v), j) not in self.pasts:
                self.pasts[id(v), j] = self.own(f"{v.name}_prev" + (str(j) if j > 1 else ""))
        return self.pasts[id(v), k]

    def call(self, e: E) -> str:
        name, row = e.data
        got = {}
        for (what, kind, *_), a in zip(row.args, e.args):
            if kind == T.C:
                got[what] = self.condition(a)[0]
            else:
                got[what] = self.arg(a, kind == T.S)
        for u in row.uses:
            (self.helpers if u == "known" else self.uses).add(u)
        text = row.weir
        if row.timeframe:
            got["bars"] = _Bars(self, row.timeframe)
        else:
            self.inputs.update(re.findall(r"(?<![\w{])(high|low|close)(?![\w}])", text))
        return text.format(**got, on=self.on(*e.args) if row.history else "")

    # --- lines ---
    def line(self, text: str, spans: list, indent=2) -> None:
        self.lines.append(("    " * indent + text, spans))

    def assigned(self, n: Node, indent: int, name: str) -> None:
        """One assignment, with its conditions as a ``where``."""
        spans = [n.stmt.span]
        if n.var.is_input:
            if n.var in self.pinned:
                self.line(f"{name} = {literal(n.expr.val, False)}", spans, indent)
            elif n.var not in self.args:
                self.args.append(n.var)
            return
        boolean = self.program.types.unit.get(id(n.var)) == Bool
        if n.var.is_cond and n.expr.cls is None:
            value = self.condition(n.expr)[0]
        elif n.expr.op == "nan" and boolean:
            value = "False"
        else:
            value = self.arg(n.expr, id(n.var) in self.program.types.series)
        series = [(c, neg) for c, neg in n.conds if c.cls is None]
        python = [(c, neg) for c, neg in n.conds if c.cls is not None]
        before = self.kept(n, boolean)
        if series:
            self.uses.add("where")
            parts = [self.condition(c, neg) for c, neg in series]
            test = " & ".join(s if p >= AND else f"({s})" for s, p in parts) if len(parts) > 1 else parts[0][0]
            value = f"where({test}, {value}, {before})"
            spans += [c.span for c, _ in series if c.span]
        for c, neg in python:
            test = self.arg(c, False)
            value = f"{value} if {'not ' if neg else ''}({test}) else {before}"
            value = f"({value})" if len(python) > 1 else value
        if value != name:
            self.line(f"{name} = {value}", spans, indent)

    def kept(self, n: Node, boolean: bool) -> str:
        """What a variable holds where its conditions don't hold: the assignment before this one."""
        old = n.old
        if old is None or self.group is not None and old.node.group is self.group:
            return self.local.get(id(n.var), n.var.name)
        if self.group is None:
            return old.name
        first = old.node.expr if old.node.kind == "set" and not old.node.conds else None
        if first is not None and first.op == "nan":
            return "False" if boolean else self.arg(first)
        constant = first is not None and first.cls is not None
        return self.arg(E("var", data=n.var, span=n.stmt.span, cls="lit" if constant else None, ver=old))

    def loop(self, n: Node, indent: int) -> None:
        s = n.stmt
        for k, v in n.leaving.items():
            before = n.entering[k].name
            if before != v.name:
                self.line(f"{v.name} = {before}", [s.span], indent)
        saved = dict(self.local)
        self.local.update({k: v.name for k, v in n.leaving.items()})
        a, b = s.start.val, s.stop.val
        down = a is not None and b is not None and a > b
        start, stop = self.arg(n.exprs["start"], False), n.exprs["stop"]
        step = self.arg(n.exprs["step"], False) if "step" in n.exprs else "1"
        end = literal(stop.val + (-1 if down else 1), False) if stop.op == "num" else \
            f"{self.wrap(stop, ADD - 1, False)} {'-' if down else '+'} 1"
        if s.start.cls != "lit" or s.stop.cls != "lit":
            top = self.arg(stop, False)
            word = "below" if down else "above"
            self.line(f"if {start} {'<' if down else '>'} {top}:", [s.span], indent)
            self.line(f'raise ValueError("Pine counts this loop the other way when its start is {word} its end: '
                      f'line {s.span.line}")', [s.span], indent + 1)
        extra = f", -{step}" if down else f", {step}" if step != "1" else ""
        first = [s.span.__class__(s.span.line, s.span.col, s.span.line, s.span.col + 3)]
        self.line(f"for {s.var.name} in range({start}, {end}{extra}):", first, indent)
        written = len(self.lines)
        for b in n.body:
            if b.kind == "loop":
                self.loop(b, indent + 1)
            else:
                self.assigned(b, indent + 1, self.local.get(id(b.var), b.var.name))
        if len(self.lines) == written:
            self.line("pass", [], indent + 1)
        self.local = saved

    # --- a scan ---
    def capture(self, e: E) -> str:
        """The name, inside the step, of a value from outside it: made NaN-free on the way in, and na again inside."""
        k = key(e)
        if k in self.captured:
            return self.captured[k]
        group, self.group = self.group, None
        lines, spans = self.outside, [e.span] if e.span else []
        try:
            named = e.op == "var"
            if self.program.types.of(e) == Bool:
                free = self.program.defined(e)
                text = self.condition(e)[0]
                if named and free:
                    name = text
                else:
                    name = self.fresh(f"{text[6:-1]}_now" if named else "when")
                    lines.append((f"{name} = {text}", spans))
            else:
                text, p = self.text(e)
                base = text if named or e.op == "src" else self.fresh("value")
                ok, filled, name = (self.fresh(f"{base}_{x}") for x in ("ok", "0", "in"))
                if base != text:
                    lines.append((f"{base} = {text}", spans))
                lines.append((f"{ok}, {filled} = ~isnan({base}), fillna({base}, 0.0)", spans))
                self.unpack.append((f"{name} = where({ok} & {self.on_name}, {filled}, NAN)", spans))
                self.uses.update(("isnan", "fillna", "where"))
                self.helpers.add("NAN")
                self.needs_on = True
        finally:
            self.group = group
        self.captured[k] = name
        return name

    def scan(self, g: Group) -> None:
        """One group as a ``scan``: the state's last values in, this bar's values out (§4.4)."""
        self.group, self.captured, self.outside, self.unpack = g, {}, [], []
        self.needs_on, self.depth, self.inside, self.pasts = False, {}, set(), {}
        self.on_name, begun = self.own("on"), self.own("started")
        saved, self.lines = self.lines, []
        program = self.program
        if self.readers is None:
            self.readers = {}
            for n in program.nodes:
                for v in n.reads:
                    self.readers.setdefault(id(v), set()).add(id(n.group))
        outer = {id(v) for vs in (program.versions.get(id(n.var), ()) for n in g.nodes) for v in vs
                 if self.readers.get(id(v), set()) - {id(g)}}
        starts = [n for n in g.nodes if n.kind == "start"]
        exposed = []                                     # versions read outside, the last ones apart
        body = []
        for n in g.nodes:
            if n.kind != "start":
                self.assigned(n, 3, n.var.name)
            v = n.version
            if id(v) in outer and not v.final:
                body_name = v.name
                self.line(f"{body_name} = {n.var.name}", [n.stmt.span], 3)
                exposed.append(v)
        body, self.lines = self.lines, []

        started = False
        first_lines = []
        for n in starts:
            v = n.var
            past = self.depth.get(id(v), 0)
            back = self.past(v, 1)
            self.depth[id(v)] = past
            constant = n.expr.cls is not None or n.expr.op == "nan"
            boolean = program.types.unit.get(id(v)) == Bool
            init = "False" if boolean and n.expr.op == "nan" else self.arg(n.expr)
            if constant and (not past or init in ("False", "NAN")):
                first_lines.append((f"{v.name} = {back}", [n.stmt.span], init))
            else:
                started = True
                self.uses.add("where")
                first_lines.append((f"{v.name} = where({begun}, {back}, {init})", [n.stmt.span], None))
        inits = {id(n.var): f[2] for n, f in zip(starts, first_lines)}
        names, parameters, firsts, units, returned = [], [], [], [], []

        def slot(out, parameter, first, unit, value):
            names.append(out)
            parameters.append(parameter)
            firsts.append(first)
            units.append(unit)
            returned.append(value)

        for var in dict.fromkeys(n.var for n in g.nodes):
            last = program.versions[id(var)][-1]
            inside, read = last.node.group is g, id(last) in outer
            past = self.depth.get(id(var), 0)
            carried = id(var) in inits
            if not inside and carried:           # a `var` every bar sets anew: only its last value is kept
                unit = program.types.unit.get(id(var))
                kept = self.arg(E("var", data=var, span=last.node.stmt.span, ver=last))
                slot("_", self.pasts[id(var), 1], inits[id(var)] or ("False" if unit == Bool else "NAN"), unit, kept)
                continue
            if not inside or not (read or past or carried):
                continue
            unit = program.types.unit.get(id(var))
            missing = "False" if unit == Bool else "NAN"
            first = inits.get(id(var)) or missing
            if first == "NAN":
                self.helpers.add("NAN")
            slot(last.name if read else "_", self.pasts[id(var), 1] if past or carried else self.own(f"_{var.name}"), first, unit,
                 var.name)
            for k in range(2, past + 1):
                slot("_", self.pasts[id(var), k], missing, unit, self.pasts[id(var), k - 1])
        for v in exposed:
            unit = program.types.unit.get(id(v.var))
            slot(v.name, self.own(f"_{v.name}"), "False" if unit == Bool else "NAN", unit, v.name)
            if unit != Bool:
                self.helpers.add("NAN")
        if started:
            slot("_", begun, "False", Bool, "True")
        if self.needs_on:
            slot("_", self.on_name, "True", Bool, self.on_name)
        self.group, self.lines, self.inside = None, saved, set()

        spans = [n.stmt.span for n in g.nodes]
        for text, at in self.outside:
            self.line(text, at)
        step = self.fresh("step_" + g.nodes[0].var.name)
        self.line("", [], 0)
        self.line(f"def {step}({', '.join(parameters)}):", spans)
        for text, at in self.unpack:
            self.line(text, at, 3)
        for text, at, _ in first_lines:
            self.line(text, at, 3)
        self.lines += body
        self.line(f"return {', '.join(returned)}", [], 3)
        self.line("", [], 0)
        texts = []
        for u, value in zip(units, returned):
            found = unit_text(u)
            if found is None:
                raise UnitError(u, value, spans[0])
            texts.append(found[0])
            self.uses.update(found[1])
        self.uses.add("scan")
        on = ', on="bar"' if any(id(n.var) in program.slow for n in g.nodes) else ""
        if len(names) == 1:
            self.line(f"{names[0]} = scan({firsts[0]}, {step}, unit={texts[0]}{on})", [])
        else:
            self.line(f"{', '.join(names)} = scan(({', '.join(firsts)}), {step}, unit=({', '.join(texts)}){on})", [])

    # --- the file ---
    def body(self) -> None:
        self.name_all()
        for u in self.program.units:
            if isinstance(u, Group):
                self.scan(u)
            elif u.kind == "loop":
                self.loop(u, 2)
            elif u.kind == "orders":
                self.orders(u)
            else:
                self.assigned(u, 2, u.version.name)

    def orders(self, n: Node) -> None:
        plan, fields = self.plan, []

        def where_from(*orders):
            return [s for s in orders if s is not None]

        for name, e in n.exprs.items():
            text = self.condition(e)[0] if name in ("exit", "exit_on_close") else self.arg(e)
            if name in ("stop_r", "target_r"):
                self.uses.add("from_entry")
                name, text = name[:-2], f"from_entry({text})"
            if name == "limit":
                self.uses.add("limit")
                name, text = "entry_type", f"limit({text})"
            fields.append((f"{name}={text}", where_from(*{x.span for x in walk(e) if x.span})))
            if name == "entry":
                fields.append((f'when_in_position="{plan.policy}"', []))
        if plan.stop or plan.target:                    # TradingView acts on the fill bar too (design 0036, D6)
            fields.append(("frozen=True", []))
            fields.append(("exits_on_fill_bar=True", []))
        self.uses.add("Orders")
        for i, (text, at) in enumerate(fields):
            head = "return Orders(" if i == 0 else " " * len("return Orders(")
            self.line(head + text + ("," if i + 1 < len(fields) else ")"), at)

    def function_name(self) -> str:
        name = re.sub(r"[^a-z0-9]+", "_", self.settings.title.lower()).strip("_")[:40].strip("_")
        if not name or name[0].isdigit():
            name = f"strategy_{name}".strip("_")
        return self.fresh(name)

    def file(self, header: list[str]) -> tuple[str, dict]:
        """The file's text, and its line map: line number -> the script's lines."""
        self.body()
        function = self.function_name()
        s = self.settings
        size = s.size.split("(")[0]
        self.uses.update((size, "strategy", "Costs", "Price"))
        inputs = [f"{n}: Price" for n in ("open", "high", "low", "close")]
        if "volume" in self.inputs:
            self.uses.add("Volume")
            inputs.append("volume: Volume")
        for name, unit in self.columns:
            text = unit_text(unit)
            self.uses.update(text[1])
            inputs.append(f"{name}: {text[0]}")
        if self.clock:
            self.uses.add("Time")
            inputs.insert(0, "t: Time")
        out: list[tuple[str, list]] = []

        def put(text="", at=()):
            out.append((text, list(at)))

        code = "\n".join([t for t, _ in self.lines])
        if "math." in code:
            put("import math")
            put()
        names = ", ".join(sorted(self.uses))
        if "CALENDAR" in self.market and self.options.calendar is None:
            names = ", ".join(sorted({*self.uses, "Calendar"}))
        out += [(x, []) for x in fold(f"from weir import {names}")]
        helpers = sorted(self.helpers - {"NAN"})
        if helpers:
            put(f"from weir.pine import {', '.join(helpers)}")
        put()
        if "NAN" in self.helpers:
            put('NAN = float("nan")')
        if re.search(r"\bTICK\b", code + str(s.costs)):
            put(f"TICK = {self.options.tick!r}  # --tick")
        if re.search(r"\bPOINT_VALUE\b", code + s.size):
            put(f"POINT_VALUE = {self.options.point_value!r}  # --point-value")
        o = self.options
        if "BAR" in self.market:
            put(f'BAR = "{o.bar}"  # --bar')
        if "CALENDAR" in self.market:
            opens, _, closes = (o.session or "").partition("-")
            put(f'CALENDAR = "{o.calendar}"  # --calendar' if o.calendar is not None else
                f'CALENDAR = Calendar.session("{o.tz}", "{opens}", "{closes}")  # --tz, --session')
        put(f"SIZE = {s.size}  # {s.size_note}")
        costs = ", ".join(f"{k}={v}" for k, v in s.costs.items())
        put(f"COSTS = Costs({costs})  # " + ("commission_type, commission_value, slippage" if costs else
                                             "TradingView's default: none"))
        put(f"CAPITAL = {s.capital!r}  # {s.capital_note}")
        put()
        put()
        args = [v for v in dict.fromkeys(self.args) if v not in self.pinned]
        args.sort(key=lambda v: (v.span.line, v.span.col))
        out += [(x, []) for x in fold(f"def make({', '.join(f'{v.name}={literal(v.default, False)}' for v in args)}):")]
        for v in args:
            if v.title:
                put(f"    # {v.name}: {plain(v.title, 80)}", [v.span.line])
        put("    @strategy(size=SIZE, costs=COSTS, capital=CAPITAL)")
        out += [(x, []) for x in fold(f"    def {function}({', '.join(inputs)}) -> Orders:")]
        for name in T.DERIVED:
            if name in self.derived:
                put(f"        {name} = {T.DERIVED[name]}")
        for spec, name in self.clocks.items():
            put(f'        {name} = timeframe("{spec}", bar=BAR, calendar=CALENDAR)')
        before = None
        for text, spans in self.lines:
            lines = [n for sp in spans for n in range(sp.line, sp.end_line + 1)]
            shown = ranges(lines)
            put(text + (f"  # pine:{shown}" if self.comments and shown and shown != before else ""), lines)
            before = shown or before
        put()
        put(f"    return {function}")
        text = "\n".join(t for t, _ in out) + "\n"
        head = [*header, f"# Body: sha256 {hashlib.sha256(text.encode()).hexdigest()}"]
        at = {i + len(head): sorted(set(lines)) for i, (_, lines) in enumerate(out, 1) if lines}
        return "\n".join(head) + "\n" + text, at


class _Bars:
    """``{bars.high}`` in a row of the table: the higher timeframe's."""

    def __init__(self, writer: Writer, spec: str):
        self._writer, self._spec = writer, spec

    def __getattr__(self, name: str) -> str:
        return self._writer.on_clock(self._spec, name)


class UnitError(Exception):
    def __init__(self, unit, name, span):
        super().__init__(str(unit))
        self.unit, self.name, self.span = unit, name, span


def fold(text: str) -> list[str]:
    """A long list in brackets, or an import, over several lines."""
    if len(text) <= WIDTH:
        return [text]
    if text.startswith("from "):
        head, names = text.split(" import ")
        head, tail, items = f"{head} import (", ")", names.split(", ")
    else:
        at = text.index("(") + 1
        end = text.rindex(")")
        head, tail, items = text[:at], text[end:], text[at:end].split(", ")
    out, line = [], head
    for i, item in enumerate(items):
        piece = item + ("," if i + 1 < len(items) else tail)
        if len(line) + len(piece) + 1 > WIDTH:
            out.append(line)
            line = " " * len(head) + piece
        else:
            line += piece if line == head else " " + piece
    return [*out, line]


__all__ = ["IMPORTER_VERSION", "UnitError", "Writer", "file_label", "plain", "ranges"]
