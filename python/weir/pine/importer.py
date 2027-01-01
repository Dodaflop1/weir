"""The import itself (design 0033, §4.1): parse, resolve, slice, refuse, write, compile. ``translate`` never runs the
script: it runs only the file it wrote, to put it through Weir's own checks.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import hashlib
import itertools
import linecache
import re
import types
import warnings
from dataclasses import dataclass, field, replace

from ..clock import check_timezone
from ..diagnostics import WeirError, render
from ..durations import parse as parse_duration
from ..units import Bool, Price, Ratio, Volume
from . import parser as P
from .analysis import Analyzer, E, Loop, Options, Order, Set, bads, leaves, reads, slice_script, walk, writes
from .diagnostics import PineDiagnostic, render_pine
from .emit import IMPORTER_VERSION, RESERVED, UnitError, Writer, file_label, plain, ranges
from .lexer import PineSyntaxError, Span, find_version, source_lines, normal
from .orders import Orders, settings, tainted
from .ssa import Program

LICENCE = re.compile(r"licen[cs]e|copyright|©|\(c\)|mozilla|\bMPL\b|creative commons|\bCC[ -]BY", re.IGNORECASE)
MAX_LENGTH = 1_000_000
RESTS = "another value could bring `na` into an average"
MAX_LINES = 5000        # of the output: Weir's compiler takes time with the square of them
MAX_SHOWN = 100         # diagnostics in one report
BROKEN = "the importer wrote a file that doesn't run"


@dataclass(frozen=True)
class Coverage:
    """Counts of the script's statements (declarations, assignments and calls)."""
    total: int = 0
    inputs: int = 0        # `strategy(...)` and the inputs
    display: int = 0       # reach no order: dropped
    orders: int = 0        # reach an order
    translated: int = 0
    refused: int = 0

    def __str__(self) -> str:
        return (f"{self.translated} of {self.orders} statements that reach an order translate; {self.display} display "
                "statements dropped")


@dataclass
class Translation:
    """What ``translate`` gives back."""
    source: str | None = None                          # the Weir file's text, or None if refused
    diagnostics: list = field(default_factory=list)    # refusals, then warnings
    coverage: Coverage = field(default_factory=Coverage)
    make: object = None                                # the factory, compiled from `source`
    line_map: dict = field(default_factory=dict)       # line of `source` -> lines of the script
    partial: bool = False                              # whether something was left out
    _name: str = field(default="script.pine", repr=False)
    _lines: list = field(default_factory=list, repr=False)
    _options: Options = field(default_factory=Options, repr=False)
    _ids: dict = field(default_factory=dict, repr=False)       # the script's order names, for `validate`
    _partial_helps: bool = field(default=False, repr=False)    # whether `partial=True` could write something

    @property
    def ok(self) -> bool:
        return self.source is not None

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> list:
        return [d for d in self.diagnostics if d.severity == "warning"]

    def report(self, color: bool | None = False) -> str:
        """Every diagnostic, then the coverage line."""
        out = [d._weir or render_pine(d, self._lines, self._name, color) for d in self.diagnostics[:MAX_SHOWN]]
        if len(self.diagnostics) > MAX_SHOWN:
            out.append(f"... and {len(self.diagnostics) - MAX_SHOWN:,} more")
        n = len(self.errors)
        head = ("imported in part: the file says what is missing" if self.partial else "imported") if self.ok else f"import refused ({n} error{'s' if n != 1 else ''})"
        tail = f"weir: {head}." + (f" {self.coverage}." if self.coverage.total else "")
        codes = sorted({d.code for d in self.errors if d.code.startswith("P")})
        if not self.ok and codes:
            tail += f"\n      `weir explain {codes[0]}` says more."
            if self._partial_helps:
                tail += " `--partial` writes the part that translates."
        return "\n\n".join([*out, tail])


class _Stop(Exception):
    pass


class _Import:
    def __init__(self, source: str, name: str, options: Options, partial: bool, comments: bool = True):
        self.source, self.options, self.partial, self.comments = source, options, partial, comments
        self.t = Translation(_name=name, _options=options)
        self.header_notes: list[str] = []
        self.columns: list[tuple] = []        # (variable, name, span, diagnostic)
        self.given_up: list = []              # what a partial translation leaves out

    def stop(self, diagnostics) -> None:
        seen = {(d.code, d.span) for d in self.t.diagnostics}
        for d in diagnostics:
            if (d.code, d.span) not in seen:
                seen.add((d.code, d.span))
                self.t.diagnostics.append(d)
        raise _Stop

    def run(self) -> Translation:
        t = self.t
        try:
            self.translate()
        except _Stop:
            t.source = t.make = None
        except (PineSyntaxError, RecursionError) as ex:
            t.source = t.make = None
            if isinstance(ex, RecursionError):
                ex = PineSyntaxError("a script whose lines build on each other in too long a chain", Span(1, 0, 1, 1),
                                     code="P0106")
            t.diagnostics.append(PineDiagnostic(ex.code, ex.message, ex.span, ex.label))
        except Exception as ex:                    # a fault of the importer refuses the script; it never escapes
            t.source = t.make = None
            t.diagnostics.append(PineDiagnostic("P0109", f"{BROKEN}: {type(ex).__name__}: {plain(str(ex))}", None, "", [
                "please report the script, if you may share it: this is a fault of the importer"]))
        t.diagnostics.sort(key=lambda d: d.severity == "warning")
        return t

    def translate(self) -> None:
        t, text = self.t, self.source
        if re.match(r"\s*(https?://|www\.)\S+\s*$", text):
            self.stop([PineDiagnostic("P0005", "a web address, not a script", None, "",
                                      ["the importer downloads nothing: open the script's page, copy its source and "
                                       "paste it into a file, or on standard input with `-`"])])
        t._lines = lines = source_lines(text)
        if len(text) > MAX_LENGTH:
            raise PineSyntaxError(f"the script is longer than {MAX_LENGTH:,} characters", Span(1, 0, 1, 1))
        version, line = find_version(lines)
        if version not in (5, 6):
            span = Span(line, 0, line, max(1, len(lines[line - 1])))
            older = version is None or version < 5
            self.stop([PineDiagnostic(
                "P0001", "a script without a version line is Pine v1" if version is None else f"Pine v{version} isn't "
                "read", span, "no `//@version=` in the script" if version is None else "this version",
                ["open it in TradingView's Pine Editor, convert it to a newer version there, and import the result"]
                if older else ["the importer reads v5 and v6"])])
        script = self.script = P.parse(text)
        for s in script.body:
            if isinstance(s, P.Import):
                self.stop([PineDiagnostic("P0107", "an imported library", s.span, "code from another script",
                                          ["copy the functions you need into the script"])])
        an = self.an = Analyzer(script, self.options)
        an.run()
        if an.declaration is None or an.declaration.func.id != "strategy":
            word = an.declaration.func.id if an.declaration else None
            span = an.declaration.span if an.declaration else Span(1, 0, 1, max(1, len(lines[0])))
            span = Span(span.line, span.col, span.line, span.end_col if span.end_line == span.line else
                        len(lines[span.line - 1]))
            self.stop([PineDiagnostic("P0003", f"a script that calls `{word}(...)`, not `strategy(...)`" if word else
                                      "a script with no `strategy(...)` call", span, "not a strategy")])
        if an.uncompiled:
            self.stop(an.uncompiled)
        self.needed = slice_script(an.statements)
        self.count(set())
        if not any(isinstance(s, Order) for s in self.needed.needed):
            span = an.declaration.span
            self.stop([PineDiagnostic("P0307", "a script that places no orders", Span(
                span.line, span.col, span.line, len(lines[span.line - 1])), "a strategy without `strategy.entry`")])
        s = self.settings = settings(an)
        problems = list(s.diagnostics)
        dropped: list = []
        while True:
            statements = self.apply(dropped)
            plan = self.plan = Orders(statements, lines).run()
            found, program = self.roots(statements, plan), None
            if not found:
                program, found = self.fitted(plan)
            if not found:
                break
            if problems or not self.partial or not self.leave_out(found, dropped):
                self.refuse(problems, found)
        if problems:
            self.refuse(problems, [])
        self.finish(program)

    # --- refusals ---
    def roots(self, statements: list, plan) -> list:
        """(diagnostic, statement) for each construct that can't be translated and that an order needs."""
        out = [(d, s) for d, s in plan.diagnostics]
        failed = bool(out)
        look = statements if failed else slice_script(plan.statements, plan.roots).needed

        def check(s):
            if isinstance(s, Loop):
                for e in (s.start, s.stop, s.step):
                    out.extend((d, s) for d in (bads(e) if e is not None else ()))
                for x in s.body:
                    check(x)
            elif isinstance(s, Set):
                found = bads(s.expr) + [PineDiagnostic(code, what, x.span or s.span, "used as a value") for x in walk(s.expr)
                                        for op, code, what in (("direction", "P0307", "a direction outside an entry"),
                                                               ("tuple", "P0101", "several values in one variable"))
                                        if x.op == op]
                out.extend((d, s) for d in found)
                if not found and tainted(s.expr) and (not failed or self.is_state(s, statements)):
                    out.append((Orders(statements, self.t._lines).why(
                        Orders(statements, self.t._lines).expand(s.expr), s.span).data, s))

        for s in look:
            check(s)
        return out

    @staticmethod
    def is_state(s: Set, statements: list) -> bool:
        """An assignment that can't be a plain name for something about the position."""
        return bool(s.var.mode) or bool(s.path) and not s.var.is_cond

    def fitted(self, plan) -> tuple:
        """The program, with a unit for each input column of a partial translation: the first that Weir accepts."""
        statements = slice_script(plan.statements, plan.roots).needed
        names = [name for v, name, *_ in self.columns]
        choices = [(Bool,) if v.is_cond else (Ratio, Price, Volume, Bool) for v, *_ in self.columns]
        first = None
        for units in itertools.islice(itertools.product(*choices), 64):
            program, found = self.build(statements, dict(zip(names, units)))
            if not found and (not names or self.compiles(program)):
                return program, []
            first = first or (program, found)
        return first

    def compiles(self, program: Program) -> bool:
        before = list(self.t.diagnostics)
        try:
            self.finish(program)
            return True
        except _Stop:
            return False
        finally:
            self.t.diagnostics = before

    def build(self, statements: list, columns: dict) -> tuple:
        plan = self.plan
        fields = {"entry": self.chain([(c, E("num", data=float(side), cls="lit", val=float(side)))
                                       for c, side in plan.entries], E("num", data=0.0, cls="lit", val=0.0))}
        for name, conds in (("exit", plan.exits), ("exit_on_close", plan.on_close)):
            e = None
            for c in conds:
                v = E("var", data=c, span=c.span)
                e = v if e is None else E("or", (e, v), span=c.span)
            if e is not None:
                fields[name] = e
        for name, pairs in (("limit", plan.limit), ("stop", plan.stop), ("target", plan.target)):
            if pairs:
                levels = [(c, E("var", data=v, span=v.span) if v is not None else E("nan")) for c, v in pairs]
                fields[name] = self.chain(levels[1:], levels[0][1])
        for name, v in (("stop_r", plan.stop_r), ("target_r", plan.target_r)):
            if v is not None:
                fields[name] = E("var", data=v, span=v.span)
        program = Program(statements, fields, columns)
        found = [(d, n.stmt) for d, n in program.problems() + program.gaps()]
        later: set[int] = set()                # a unit that is wrong once is wrong wherever the value goes
        for d, n in program.types.problems:
            if n.stmt is None or id(n.stmt) not in later:
                found.append((d, n.stmt))
                if n.stmt is not None:
                    later |= {id(n.stmt), *(id(x) for x in self.dependents(n.stmt))}
        return program, found

    @staticmethod
    def chain(pairs: list, last: E) -> E:
        """``where(c2, x2, where(c1, x1, last))``: a later one wins."""
        e = last
        for c, x in pairs:
            e = E("if", (E("var", data=c, span=c.span), x, e), span=c.span)
        return e

    def refuse(self, problems: list, found: list) -> None:
        """Stops with one diagnostic per root, each with the statements that depend on it."""
        out, refused, seen = list(problems), set(), set()
        found = [(d, self.locate(d, s)) for d, s in found]
        found = sorted(found, key=lambda x: (x[0].span.line, x[0].span.col) if x[0].span else (0, 0))
        # an object's method on a value that was refused for its own reason is one of its dependents
        first = {id(x) for d, s in found if s is not None and d.code != "P0101" for x in self.dependents(s)}
        found = [(d, s) for d, s in found if d.code != "P0101" or id(s) not in first]
        roots = {id(s) for _, s in found}
        for d, s in found:
            if (d.code, d.span) in seen:
                continue
            seen.add((d.code, d.span))
            if d.code == "P0501" and any(x.code == "P0501" and x.label == d.label for x in out):
                refused |= {id(s.origin), *(id(x.origin) for x in self.dependents(s))} if s is not None else set()
                continue                       # one missing option, however often it is needed
            if s is not None:
                refused.add(id(s.origin))
                later = [x for x in self.dependents(s) if id(x) not in roots]
                lines = {x.span.line for x in later if x.origin is not s.origin}
                n = len({id(x.origin) for x in later if x.origin is not s.origin})
                refused |= {id(x.origin) for x in later}
                if n:
                    d.notes = [f"{n} more statement{'s' if n != 1 else ''} depend{'s' if n == 1 else ''} on this one "
                               f"(line{'s' if len(lines) != 1 else ''} {ranges(lines)}) and "
                               f"{'are' if n != 1 else 'is'} refused with it"]
            out.append(d)
        self.count(refused)
        left = [s for s in self.needed.needed if isinstance(s, Order) and s.kind == "entry" and id(s.origin) not in refused]
        self.t._partial_helps = not problems and not self.partial and bool(left or any(
            d.code not in ("P0301",) and d.code[:3] != "P02" and isinstance(s, Set) for d, s in found))
        self.stop(out)

    def locate(self, d: PineDiagnostic, stmt):
        """The statement of the script a diagnostic stands in, when it was found in a line made from several."""
        def holds(s, exact):
            es = [s.expr] if isinstance(s, Set) else list(s.args.values()) if isinstance(s, Order) else []
            return any(x.span == d.span for e in es for x in (walk(e) if not exact else [e]))

        known = {id(s) for s in self.needed.needed}
        for exact in (True, False):
            for s in self.needed.needed:
                if d.span is not None and holds(s, exact):
                    return s
        return stmt if stmt is None or id(stmt) in known else next(
            (s for s in self.needed.needed if s.origin is stmt.origin), stmt)

    def flat(self) -> list:
        """The needed statements, those inside loops included."""
        out, stack = [], list(reversed(self.needed.needed))
        while stack:
            s = stack.pop()
            out.append(s)
            if isinstance(s, Loop):
                stack += reversed(s.body)
        return out

    def dependents(self, root) -> list:
        """The needed statements that read what ``root`` writes, directly or not."""
        flat = self.flat()
        tainted_vars, out, seen = {id(v) for v in writes(root)}, [], {id(root)}
        changed = True
        while changed:
            changed = False
            for s in flat:
                if id(s) not in seen and any(id(v) in tainted_vars for v in reads(s)):
                    seen.add(id(s))
                    out.append(s)
                    tainted_vars |= {id(v) for v in writes(s)}
                    changed = True
        return out

    def count(self, refused: set) -> None:
        body = leaves(self.script.body)
        inputs = {id(s) for s in body if self.is_input(s)}
        reaching = {id(s) for s in body} & self.origins() - inputs
        bad_ = len(reaching & refused)
        self.t.coverage = Coverage(len(body), len(inputs), len(body) - len(inputs) - len(reaching), len(reaching),
                                   len(reaching) - bad_, bad_)

    def origins(self) -> set:
        out, stack = set(), list(self.needed.needed)
        while stack:
            s = stack.pop()
            out.add(id(s.origin))
            if isinstance(s, Loop):
                stack += s.body
        return out

    @staticmethod
    def is_input(s) -> bool:
        c = s.value if isinstance(s, (P.Decl, P.ExprStmt)) else None
        if not isinstance(c, P.Call) or not isinstance(c.func, P.Name):
            return False
        name = c.func.id
        return name in ("strategy", "indicator", "library") if isinstance(s, P.ExprStmt) else \
            name == "input" or name.startswith("input.")

    # --- a partial translation ---
    def apply(self, dropped: list) -> list:
        """The needed statements, without the orders left out, and with refused values read from columns."""
        gone = {id(s) for s in dropped}
        columns = {id(v): name for v, name, *_ in self.columns}
        out, made = [], set()
        for s in self.needed.needed:
            if id(s) in gone:
                continue
            if isinstance(s, Loop) and any(id(v) in columns for v in writes(s)):
                s = self.without(s, columns)
                if not s.writes:
                    continue
            if isinstance(s, Set) and id(s.var) in columns:
                if id(s.var) not in made:
                    made.add(id(s.var))
                    s.var.mode = ""
                    out.append(Set(s.var, E("src", data=columns[id(s.var)], span=s.span), (), s.origin, s.span, True))
                continue
            out.append(s)
        return out

    def without(self, loop: Loop, columns: dict) -> Loop:
        """A loop without what it does to the values that are read from columns."""
        body = [self.without(x, columns) if isinstance(x, Loop) else x for x in loop.body
                if isinstance(x, Loop) or id(x.var) not in columns]
        return Loop(loop.var, loop.start, loop.stop, loop.step, body, loop.origin, loop.span,
                    [v for v in loop.writes if id(v) not in columns])

    def leave_out(self, found: list, dropped: list) -> bool:
        """Makes room for a partial translation: False when nothing of it would be left."""
        done = len(dropped), len(self.columns)
        self.given_up += [replace(d, severity="warning") for d, _ in found]
        refused = {id(s) for _, s in found}
        used = {id(v) for s in self.flat() if id(s) not in refused for v in reads(s)}
        for d, s in found:
            if isinstance(s, Order) or s is None:
                if s is None or id(s) in {id(x) for x in dropped}:
                    return False
                dropped.append(s)
                if all(id(x) in {id(y) for y in dropped} for x in self.needed.needed
                       if isinstance(x, Order) and x.kind in ("entry", "refused")):
                    return False
                self.header_notes.append(f"# LEFT OUT: the order at line {s.span.line} ({d.code}: {plain(d.message)}).")
            elif d.code == "P0301" or d.code.startswith("P02"):
                orders = [x for x in [s, *self.dependents(s)] if isinstance(x, Order)]
                orders = [x for x in orders if id(x) not in {id(y) for y in dropped}]
                if not orders:
                    return False
                for x in orders:
                    dropped.append(x)
                    self.header_notes.append(f"# LEFT OUT: the order at line {x.span.line}, which depends on line "
                                             f"{s.span.line} ({d.code}: {plain(d.message)}).")
            else:
                for v in dict.fromkeys(writes(s)):
                    if id(v) not in used:              # only what is refused reads it: an array, say
                        continue
                    if any(v is c[0] for c in self.columns):
                        if any(x is s for x in self.apply(dropped)):
                            return False
                        continue
                    base = f"condition_line_{s.span.line}" if v.made else v.pine + "_" * (v.pine in RESERVED)
                    name, k = base, 2
                    while name in RESERVED or any(name == c[1] for c in self.columns):
                        name, k = f"{base}_{k}", k + 1
                    self.columns.append((v, name, s.span, d))
        self.count({id(s.origin) for _, s in found if s is not None} | getattr(self, "_left", set()))
        self._left = getattr(self, "_left", set()) | {id(s.origin) for _, s in found if s is not None}
        return (len(dropped), len(self.columns)) != done

    # --- the file ---
    def finish(self, program: Program) -> None:
        t, an = self.t, self.an
        origins = self.origins()
        folds = [f for f in an.folds if id(f.origin) in origins or f.orders or any(
            id(v) in self.needed.vars for v in f.vars)]
        pinned: dict[int, tuple] = {}
        for f in folds:
            for v in f.inputs:
                pinned.setdefault(id(v), (v, f))
        for v in [v for s in an.statements if isinstance(s, Set) for v in [s.var] if v.fixed and not v.is_input]:
            if id(v) in self.needed.vars and v.current is None:
                pinned.setdefault(id(v), (v, None))
        for v in program.rests:
            pinned.setdefault(id(v), (v, RESTS))
        extra = []
        for v, f in sorted(pinned.values(), key=lambda x: (x[0].span.line, x[0].span.col)):
            extra.append(PineDiagnostic(
                "P0904", f"the input `{v.pine}` is fixed at its default", v.span, RESTS if f is RESTS else
                f"chooses the code at line {f.span.line}" if f else "the series it names",
                ["limit it in the script (`minval`, `maxval`) to values that can't, and it stays an argument"] if f is RESTS
                else ["to translate another choice, change the default in the script and import it again"],
                severity="warning"))
        for v in {id(n.var): n.var for n in program.nodes if n.var is not None}.values():
            v.name = ""
        writer = Writer(program, self.plan, self.settings, {v for v, _ in pinned.values()}, self.options)
        writer.script = {v.pine for s in an.statements if isinstance(s, Set) for v in [s.var]
                         if not v.is_cond and not v.made}
        t.diagnostics += self.given_up + self.relevant(an.warnings) + self.plan.warnings + program.cautions + extra
        columns = self.column_units(program)
        writer.columns, writer.comments = columns, self.comments
        for v, name, *_ in self.columns:           # a column's name is its variable's, and nobody else's
            v.name = name
            writer.taken.add(name)
        try:
            text, at = writer.file(self.header(columns))
        except UnitError as ex:
            self.refuse([PineDiagnostic("P0108", f"`{ex.name}` keeps a value in a unit Weir can't name: {ex.unit.name}",
                                        ex.span, "here")], [])
        if text.count("\n") > MAX_LINES:
            raise PineSyntaxError(f"a translation of more than {MAX_LINES:,} lines", self.an.declaration.span,
                                  "too large to write out", "P0106")
        t.line_map = at
        t.make = self.compile(text)
        t.source, t.partial, t._ids = text, bool(self.given_up), self.order_names()

    def order_names(self) -> dict:
        """The names the script gives its orders: entries with their sides, exits, and whether any has a comment."""
        out = {"entries": {}, "exits": [], "comments": False}
        for s in self.needed.needed:
            if not isinstance(s, Order):
                continue
            call = s.origin.value
            out["comments"] = out["comments"] or any(k.startswith("comment") for k in call.kwargs)
            name = s.args.get("id")
            if s.kind == "entry":
                out["entries"].setdefault(name.val, set()).add(s.args["direction"].data)
            elif s.kind == "exit" and name is not None:
                out["exits"].append(name.val)
        return out

    def relevant(self, found: list) -> list:
        """The warnings about code that reaches an order, or about ``strategy(...)``."""
        lines = {n for s in self.needed.needed for n in range(s.span.line, s.span.end_line + 1)}
        lines |= set(range(self.an.declaration.span.line, self.an.declaration.span.end_line + 1))
        out, seen = [], set()
        for d in found:
            if d.span.line in lines and (d.code, d.span) not in seen:
                seen.add((d.code, d.span))
                out.append(d)
        return out

    def column_units(self, program: Program) -> list:
        out = []
        for v, name, *_ in self.columns:
            out.append((name, program.columns[name]))
        return out

    def header(self, columns: list) -> list[str]:
        o, c = self.options, self.t.coverage
        given = [f"--{k.replace('_', '-')} {plain(str(v), 60)}" for k, v in vars(o).items() if v is not None]
        digest = hashlib.sha256(self.source.encode("utf-8", "surrogatepass")).hexdigest()
        out = [f"# Imported by `weir import-pine` {IMPORTER_VERSION} from {file_label(self.t._name)}",
               f"# (Pine v{self.script.version}, sha256 {digest}).",
               f"# Options: {', '.join(given) if given else 'none'}.",
               f"# Translated: {c.translated} of {c.orders} statements that reach an order; {c.display} display "
               "statements dropped.",
               "# Validated against TradingView: no (run with --bars and --trades)."]
        if self.given_up:
            out.append("# PARTIAL: this is not the whole script. Don't trade it, or judge the script by it.")
            out += self.header_notes
            for (v, name, span, d), (_, unit) in zip(self.columns, columns):
                out.append(f"# INPUT COLUMN `{name}` ({unit.name}): you supply what line {span.line} computes "
                           f"({d.code}: {plain(d.message)}).")
        out += self.licence()
        return out

    def licence(self) -> list[str]:
        """The script's own licence and author lines, copied."""
        found = []
        for line in self.t._lines:
            text = line.strip()
            if text and not text.startswith("//"):
                break
            if LICENCE.search(text):
                found.append(f"#   {plain(text.lstrip('/').strip(), 300)}")
        if not found:
            return ["# Licence: the script carries no licence line; its author holds the rights to it."]
        return ["# Licence, from the script (this file is a translation of it, and carries the same licence):", *found]

    def compile(self, text: str):
        """Runs the file that was written, as a module, and builds the strategy: Weir's own checks (§4.1, step 7)."""
        filename = f"<weir.pine {file_label(self.t._name)}>"
        linecache.cache[filename] = (len(text), None, [x + "\n" for x in text.split("\n")], filename)
        module = types.ModuleType("weir_pine_import")
        module.__file__ = filename
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(compile(text, filename, "exec"), module.__dict__)
                module.make()
        except WeirError as ex:
            out = []
            for d in ex.diagnostics:
                lines = self.t.line_map.get(d.loc.lineno, []) if d.loc and d.loc.filename == filename else []
                p = PineDiagnostic(d.code, d.message, Span(lines[0], 0, lines[0], max(1, len(
                    self.t._lines[lines[0] - 1]))) if lines else None, d.label, list(d.help))
                where = f"generated from {file_label(self.t._name)}:{ranges(lines)}" if lines else \
                    f"in the file generated from {file_label(self.t._name)}"
                p._weir = f"{render(d, False)}\n  = note: {where}"
                p.notes = [where]
                out.append(p)
            self.t.line_map = {}
            self.stop(out)
        except Exception as ex:                    # never a file that doesn't run, whatever went wrong
            self.t.line_map = {}
            self.stop([PineDiagnostic("P0109", f"{BROKEN}: {type(ex).__name__}: {plain(str(ex))}", None, "", [
                "please report the script, if you may share it: this is a fault of the importer"])])
        finally:
            linecache.cache.pop(filename, None)
        return module.make


def check_facts(bar, calendar, tz, session) -> None:
    """The market's facts, written into the file as text: only what they can be."""
    if tz is not None and (problem := check_timezone(tz)):
        raise ValueError(f"tz: {problem}")
    if bar is not None:
        try:
            parse_duration(bar)
        except Exception as ex:
            raise ValueError(f"bar: {ex}") from None
        if not isinstance(bar, str):
            raise ValueError('bar: write the length as text, such as "15min"')
    if calendar is not None and not (isinstance(calendar, str) and re.fullmatch(r"[\w/.-]{1,40}", calendar)):
        raise ValueError(f"calendar: {calendar!r} is not a calendar's name, such as \"XNYS\" or \"24/7\"")
    if session is not None:
        times = re.fullmatch(r"(\d\d:\d\d)-(\d\d:\d\d)", session) if isinstance(session, str) else None
        if times is None or any(t > "23:59" or t[3:] > "59" for t in times.groups()):
            raise ValueError(f"session: {session!r} is not a session such as \"09:30-16:00\"")
        if tz is None:
            raise ValueError("session: its times need `tz=`")
        if calendar is not None:
            raise ValueError("give `calendar=`, or `tz=` and `session=`, not both")


def translate(source, *, name="script.pine", tick=None, point_value=None, bar=None, calendar=None, tz=None, session=None,
              partial=False, line_comments=True) -> Translation:
    """Translate a Pine Script strategy (v5 or v6) into the text of a Weir one (design 0033).

    ``source`` is the script's text. ``tick``, ``point_value``, ``bar`` (the chart's timeframe, ``"15min"``),
    ``calendar``, ``tz`` and ``session`` are facts about the market that the script doesn't state; a script that needs
    one that is missing is refused (P0501). ``partial=True`` leaves out the orders that can't be translated and turns
    each refused value into an input column. ``line_comments=False`` leaves the script's line numbers out of the text;
    they are in ``.line_map`` either way.

    Returns a ``Translation``: ``.source`` (None if refused), ``.make`` (the factory it defines, compiled),
    ``.diagnostics``, ``.coverage`` and ``.report()``. The script is never executed."""
    if not isinstance(source, str):
        raise TypeError(f"source must be the script's text, not {type(source).__name__}")
    for what, v in (("tick", tick), ("point_value", point_value)):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf")):
            raise ValueError(f"{what} must be a number above 0, not {v!r}")
    check_facts(bar, calendar, tz, session)
    options = Options(float(tick) if tick is not None else None, float(point_value) if point_value is not None else None,
                      bar, calendar, tz, session)
    return _Import(normal(source), name, options, partial, line_comments).run()


__all__ = ["Coverage", "Translation", "translate"]
