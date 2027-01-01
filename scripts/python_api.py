"""The listing of Weir's public Python API, ``tests/api/python.txt`` (design 0042, §4).

One line per fact, ``name: what it is``: every public name, each argument of its signature with its default, every
public attribute, every column of a result table, every key of a result's dict, what kind of object each function
gives back, every option of the ``weir`` command and every setting of
``weir run --config``'s file. The ``api`` workflow (.github/workflows/api.yml) compares the file with the code. Something new must be added to
it; something removed or changed fails.

    python scripts/python_api.py              # compare: what is new, removed or changed
    python scripts/python_api.py --add        # add what is new (never touches a line that is there)
    python scripts/python_api.py --rerecord "weir.Result.trades[pnl]" ...   # accept these removals or changes

**Where it comes from.** What is public is decided in ``docs/_ext/weir_reference.py`` (``weir.__all__``, ``SUBMODULES``
and ``PRIVATE_ATTRIBUTES``), never here. Names and signatures are read from the code. Attributes, columns and keys are
read from real objects: ``Specimens`` runs a small backtest, a live run or a report for each feature, because some
attributes are set from outside their class (``res.futures``) and some columns exist only with an option. An
attribute that a class sets on ``self`` is listed too, even if no specimen has it. What a function gives back
(``weir.Result.stats(): gives a dict``) and the kind of a result's attribute are what the specimens saw, so a function that
no specimen calls has no such line. **Not checked:** the types of arguments, a column's dtype, what is inside a tuple or a list, the values,
and which strings an argument accepts.

**A class that ``weir`` doesn't export** (what ``strategy.live()`` returns, say) is listed by how one gets it
(``RETURNED``), since its own name is private.

**The same on every supported Python, numpy and pandas.** So annotations are left out (they are not enforced, and Python
versions print them differently), and so is everything a class inherits from Python itself.

``[provisional]`` marks futures, paper trading, reconciling fills and ``weir lint`` (design 0042, D5), which may change in a 1.x feature release.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import inspect
import os
import re
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "docs", "_ext")
FILE = os.path.join(ROOT, "tests", "api", "python.txt")
for _p in (os.path.join(ROOT, "tests"), os.path.join(ROOT, "python")):   # the specimens, and Weir
    if _p not in sys.path:
        sys.path.insert(0, _p)

HEADER = """\
# Weir's public Python API, one fact per line (design 0042, section 4). The api workflow compares it with the code.
# Don't edit it by hand:
#   python scripts/python_api.py --add                  add what is new
#   python scripts/python_api.py --rerecord "NAME" ...  accept the removal or change of NAME: this can break users' code
"""
PROVISIONAL = " [provisional]"

# Objects Weir makes for you: their attributes are public, their constructors are not listed.
MADE_BY_WEIR = {"Signal", "LiveSignal", "IR", "Expr", "Strategy", "Portfolio", "Result", "PanelResult", "PortfolioResult",
                "SweepResult", "Dataset", "CheckReport", "Timeframe", "TimeTable", "Regression", "ta.Bands", "ta.MACD",
                "ta.Stoch", "ta.DMI", "labels.TripleBarrier", "ml.TrainingFrame", "ml.CrossValidation", "ml.OutOfFold",
                "run.RunStep", "run.Replay", "run.Comparison", "reconcile.Fills", "reconcile.Gap", "reconcile.ProposedCosts",
                "reconcile.Reconciliation", "lint.Finding"}

# How one gets an object whose class `weir` doesn't export.
RETURNED = {
    "expr.CsRegression": "weir.cs_regression()",
    "pine.diagnostics.PineDiagnostic": "weir.pine.Translation.diagnostics[]",
    "pine.lexer.Span": "weir.pine.Translation.diagnostics[].span",
    "live.LateEvent": "weir.LiveSignal.late_events[]",
    "live.LivePanel": "weir.Signal.live(universe=...)",
    "live.LivePanelStrategy": "weir.Strategy.live(universe=...)",
    "live.LivePortfolio": "weir.Portfolio.live(universe=...)",
    "live.PanelStep": "weir.Strategy.live(universe=...).update()",
    "live.PortfolioStep": "weir.Portfolio.live(universe=...).update()",
    "live.Intent": "weir.Portfolio.live(universe=...).update().intents[]",
    "live.Fill": "weir.Portfolio.live(universe=...).update().expected_fills[]",
    "live.Assembler": "weir.Signal.live(universe=...).assembler()",
    "live.Closed": "weir.Signal.live(universe=...).assembler().push()[]",
    "live.LateTick": "weir.Signal.live(universe=...).assembler().late[]",
    "orders.LiveStrategy": "weir.Strategy.live()",
    "orders.Step": "weir.Strategy.live().update()",
    "orders.FuturesStep": "weir.Strategy.live(contracts=...).update()",
    "orders.Size": "weir.units()",
    "orders.FromEntry": "weir.from_entry()",
    "orders.Limit": "weir.limit()",
    "orders.Stop": "weir.stop()",
    "orders.StopLimit": "weir.stop_limit()",
    "orders.Trail": "weir.trail()",
    "scaling.Part": "weir.part()",
    "scaling.Leg": "weir.leg()",
    "orders.PerContractMargin": "weir.Margin.per_contract()",
    "futures.LiveChain": "weir.Strategy.live(contracts=...)",
    "futures.StageRun": "weir.Result.futures",
    "fragility.FragilityReport": "weir.research.fragility()",
    "account_rules.EvaluationReport": "weir.Result.evaluation",
    "ledger.Ledger": "weir.Dataset.ledger",
    "ledger.Unlock": "weir.Dataset.unlock()",
    "checks.Finding": "weir.CheckReport.findings[]",
    "ml.BoundSplits": "weir.ml.PurgedKFold.bind()",
    "diagnostics.Diagnostic": "weir.WeirError.diagnostics[]",
    "diagnostics.Loc": "weir.WeirError.diagnostics[].loc",
    "expr.Rolling": "weir.Expr.rolling()",
    "expr._Ewm": "weir.Expr.ewm()",
    "timeframes.SoFar": "weir.Timeframe.so_far",
    "events.EventInput": "weir.Events(...) in a program",
}

# Among RETURNED, what holds the values the user gave: of any kind.
SETTINGS = {"units()", "from_entry()", "limit()", "stop()", "stop_limit()", "trail()", "Margin.per_contract()"}

# The class of Price, Volume and the other units: listed as names, not as objects with attributes.
UNIT = "units.Type"

# What is provisional (design 0042, D5): these names, and everything under them.
_PROVISIONAL = re.compile(
    r"^weir\.(futures|run|reconcile|reconcile_adapters|lint)\b|^weir (run|replay|halt|lint)\b"
    r"|\.with_futures\b|\.per_contract\b"
    r"|[.(](futures|roll_costs|roll_fill)\b"              # an argument or an attribute
    r"|\((contracts)\)$|\(contracts=\.\.\.\)")            # `live(contracts=)`: a futures contract table

# The operators and protocols of `x + 1`, `res["AAPL"]`, `len(sw)`: the names Python gives them.
OPERATORS = set("""add radd sub rsub mul rmul truediv rtruediv floordiv rfloordiv mod rmod pow rpow neg pos abs invert and
    rand or ror xor rxor lt le gt ge eq ne getitem len iter contains call enter exit round floor ceil""".split())


# ------------------------------------------------------------------ the facts

class Facts(dict):
    """``name -> what it is``. A fact given twice must be the same."""

    def put(self, name: str, what: str, provisional: bool = False) -> None:
        what += PROVISIONAL if provisional or _PROVISIONAL.search(name) else ""
        if ": " in name or "\n" in name + what or re.search(r" at 0x[0-9a-f]+", what):
            raise ValueError(f"not a line of the listing: {name!r}: {what!r}")
        if self.setdefault(name, what) != what:
            raise ValueError(f"{name} is both {self[name]!r} and {what!r}")


def is_private(weir, wr, cls, name: str) -> bool:
    """By the reference's list, for the class or one it inherits from."""
    if name.startswith("_"):
        return True
    for path, names in wr.PRIVATE_ATTRIBUTES.items():
        if wr.class_of(weir, path) in cls.__mro__:
            if (name not in names[1:]) if names[0] == wr.ALL_BUT else (name in names):
                return True
    return False


def ours(cls) -> list:
    """The class and its bases, without Python's own."""
    return [c for c in cls.__mro__ if c.__module__.split(".")[0] == "weir"]


def set_on_self(cls) -> set:
    """The attributes the class's own methods set, and its fields."""
    found = set()
    for c in ours(cls):
        found |= set(vars(c).get("__annotations__", {}))
        for node in ast.walk(ast.parse(inspect.getsource(sys.modules[c.__module__]))):
            if isinstance(node, ast.ClassDef) and node.name == c.__name__:
                found |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                          and isinstance(n.value, ast.Name) and n.value.id == "self"}
    return found


def add_arguments(facts: Facts, name: str, signature, skip: int = 0) -> None:
    """One line per argument: its place or that it goes by keyword, and its default."""
    P = inspect.Parameter
    place = 0
    for p in list(signature.parameters.values())[skip:]:
        if p.name.startswith("_"):   # private, as an attribute would be
            continue
        if p.kind is P.VAR_POSITIONAL:
            facts.put(f"{name}(*{p.name})", "any more arguments")
            continue
        if p.kind is P.VAR_KEYWORD:
            facts.put(f"{name}(**{p.name})", "any more keywords")
            continue
        place += p.kind is not P.KEYWORD_ONLY
        how = "keyword" if p.kind is P.KEYWORD_ONLY else f"argument {place}"
        if p.kind is P.POSITIONAL_ONLY:
            how += ", by place only"
        default = "required" if p.default is P.empty else f"default {default_text(p.default)}"
        facts.put(f"{name}({p.name})", f"{how}, {default}")


def default_text(value) -> str:
    if type(value) is object:
        return "chosen by Weir"   # a marker for "not given"
    if repr(value) == "<factory>":
        return "a new one"        # a dataclass field's `default_factory`
    return repr(value)


def bases(weir, cls) -> str:
    """`` (ValueError)``: the public classes it is one of, for ``except`` and ``isinstance``."""
    public = [c.__name__ for c in cls.__mro__[1:] if getattr(weir, c.__name__, None) is c
              or c.__module__ == "weir.run.errors"
              or c.__module__ == "builtins" and c not in (object, BaseException, Exception)]
    return f" ({', '.join(public)})" if public else ""


class Listing:
    """Builds the facts: ``names()`` and ``command()`` from the code, ``Specimens`` from real objects."""

    def __init__(self):
        sys.path.insert(0, EXT)
        import weir_reference as wr
        self.wr, self.weir = wr, wr.import_weir()
        self.facts = Facts()
        self.first: dict = {}    # a table's name -> its columns in the first specimen that had one
        self.of_class = {}       # class -> its name in the listing
        self.seen: dict = {}     # class -> the attributes its specimens have
        self.kinds: dict = {}    # (class, attribute) -> the kinds of object its specimens hold there
        self.unnamed: set = set()   # classes a public function gives back that RETURNED doesn't name
        self.met: dict = {}      # a list of dicts, and their kind -> each different (option, keys) seen
        self.held_there: dict = {}   # a key -> the kinds of object found under it
        self.given: dict = {}    # a public function's code -> the kinds of object it gave back
        self.held: dict = {}     # (name, attribute) -> whether a table or dict found there has been listed
        for path, name in RETURNED.items():
            self.of_class[wr.class_of(self.weir, path)] = name
        self.returned = set(self.of_class)
        self.unit = wr.class_of(self.weir, UNIT)

    # --- names and signatures ---------------------------------------------------------
    def names(self) -> None:
        weir, wr = self.weir, self.wr
        self.facts.put("weir.__version__", "str")
        modules = {f"weir.{m}": importlib.import_module(f"weir.{m}") for m, _, _ in wr.SUBMODULES}
        for name in weir.__all__:
            obj = getattr(weir, name)
            if inspect.ismodule(obj):
                self.facts.put(f"weir.{name}", "module")
            else:
                self.name(f"weir.{name}", obj)
        for mod, _, names in wr.SUBMODULES:
            self.facts.setdefault(f"weir.{mod}", "module" + (PROVISIONAL if _PROVISIONAL.search(f"weir.{mod}") else ""))
            for name in wr.public_names(modules[f"weir.{mod}"], names):
                self.name(f"weir.{mod}.{name}", getattr(modules[f"weir.{mod}"], name))

    def name(self, name: str, obj) -> None:
        short = name.removeprefix("weir.")
        if inspect.isclass(obj):
            if obj in self.of_class:   # weir.futures.Margin is weir.Margin
                self.facts.put(name, f"the same as {self.of_class[obj]}")
                return
            self.of_class[obj] = name
            error = issubclass(obj, BaseException)
            self.facts.put(name, ("exception" if error else "class") + bases(self.weir, obj))
            if getattr(obj, "_is_protocol", False):   # users write these: no specimen, and nothing to construct
                self.seen[obj] = set(obj.__annotations__)
            elif short not in MADE_BY_WEIR and not error:
                add_arguments(self.facts, name, inspect.signature(obj))
        elif type(obj) is self.unit:
            self.facts.put(name, "unit")
            with contextlib.suppress(Exception):   # only a price's unit takes a tick
                obj(tick=0.25)
                add_arguments(self.facts, name, inspect.signature(obj))
        elif callable(obj):
            self.facts.put(name, "function")
            add_arguments(self.facts, name, inspect.signature(obj))
        elif isinstance(obj, dict):
            self.facts.put(name, "dict")
            self.keys(name, obj)
        elif type(obj).__module__.startswith("weir."):   # a constant, such as weir.futures.NQ
            self.facts.put(name, f"a {self.of_class[type(obj)]}")
            for attr, value in inspect.getmembers(obj, lambda v: not callable(v)):
                if not is_private(self.weir, self.wr, type(obj), attr):
                    self.facts.put(f"{name}.{attr}", f"= {value if not isinstance(value, str) else repr(value)}")
        else:
            self.facts.put(name, f"{type(obj).__name__} = {obj!r}" if not name.endswith("__version__")
                           else type(obj).__name__)

    # --- attributes -------------------------------------------------------------------
    def classes(self) -> None:
        """Every class's attributes: on the class, set by its methods, or found on a specimen."""
        for cls, name in list(self.of_class.items()):
            on_class = {n for c in ours(cls) for n in vars(c)}
            for attr in sorted(on_class | set_on_self(cls) | self.seen.get(cls, set())):
                if attr.startswith("__") and attr.strip("_") in OPERATORS:
                    self.operator(cls, name, attr)
                elif not is_private(self.weir, self.wr, cls, attr):
                    self.attribute(cls, name, attr)
            for place, field in enumerate(getattr(cls, "_fields", ()), 1):   # `slope, intercept, ... = reg`
                self.facts[f"{name}.{field}"] = f"attribute, item {place}"

    # --- what functions give back -----------------------------------------------------
    def functions(self) -> dict:
        """code object -> the listing's names of the public functions and methods that run it."""
        found: dict = {}
        def add(name, fn):
            fn = inspect.unwrap(fn)
            code = getattr(getattr(fn, "__func__", fn), "__code__", None)
            if code is not None and name in self.facts:
                found.setdefault(code, []).append((name, None))
        for name in [n for n, what in self.facts.items() if what.startswith("function")]:
            obj = self.weir
            for part in name.split(".")[1:]:
                obj = getattr(obj, part)
            add(name, obj)
        for cls, name in self.of_class.items():
            for attr in {n for c in ours(cls) for n in vars(c)}:
                raw = inspect.getattr_static(cls, attr)
                if isinstance(raw, (staticmethod, classmethod)) or inspect.isfunction(raw):
                    if not is_private(self.weir, self.wr, cls, attr):
                        fn = inspect.unwrap(getattr(cls, attr))
                        found.setdefault(getattr(fn, "__func__", fn).__code__, []).append((f"{name}.{attr}", cls))
        return found

    @contextlib.contextmanager
    def watched(self):
        """While the specimens run, note what every public function returns (an exception's None included, so None is
        only believed when nothing else was seen)."""
        functions = self.functions()

        def look(frame, event, value):
            if event == "return" and frame.f_code in functions:
                mine = frame.f_locals.get("self", frame.f_locals.get("cls"))
                kind = self.kind(value)
                for name, cls in functions[frame.f_code]:
                    # an inherited method belongs to the class it was called on
                    if cls is None or mine is None or type(mine) is cls or mine is cls:
                        self.given.setdefault(name, set()).add(kind)
        before = sys.getprofile()
        sys.setprofile(look)
        try:
            yield
        finally:
            sys.setprofile(before)

    def kind(self, value) -> str:
        """What sort of object: the same word whatever numpy or pandas calls it."""
        cls = type(value)
        if value is None:
            return "None"
        if cls in self.of_class:
            return self.of_class[cls]
        if cls is self.unit:
            return "a unit"
        if cls.__module__.split(".")[0] == "weir":
            self.unnamed.add(f"{cls.__module__}.{cls.__name__}")
            return "an object"
        for word, kinds in (("bool", (bool, "bool", "bool_")), ("number", (int, float, "number", "Number"))):
            if any(c in kinds or c.__name__ in kinds for c in cls.__mro__):
                return word
        for word in ("DataFrame", "Series", "DatetimeIndex", "Index", "Timestamp", "ndarray", "dict", "list", "tuple", "str",
                     "bytes"):
            if any(c.__name__ == word for c in cls.__mro__):
                return word
        return "function" if callable(value) else cls.__name__

    def gives(self) -> None:
        for name, kinds in self.given.items():
            kinds = sorted(kinds - {"None"}) or ["nothing"]
            if name in self.facts:   # not a private class's method
                self.facts.put(f"{name}()", f"gives {' or '.join(kinds)}")

    def operator(self, cls, name: str, attr: str) -> None:
        fn = getattr(cls, attr)
        # not a dataclass's generated `==`
        if fn is not None and getattr(getattr(fn, "__code__", None), "co_filename", "") != "<string>":
            self.facts.put(f"{name}.{attr}", "operator")

    def attribute(self, cls, name: str, attr: str) -> None:
        full = f"{name}.{attr}"
        raw = inspect.getattr_static(cls, attr, None)
        if isinstance(raw, (staticmethod, classmethod)) or inspect.isfunction(raw):
            self.facts.put(full, "method")
            add_arguments(self.facts, full, inspect.signature(getattr(cls, attr)), skip=int(inspect.isfunction(raw)))
        else:
            kinds = self.kinds.get((cls, attr), set()) - {"None"}
            fixed = issubclass(cls, BaseException) and isinstance(raw, int)   # an error's exit code
            self.facts.put(full, f"attribute = {raw}" if fixed else "attribute" + (f", {' or '.join(sorted(kinds))}" if kinds
                                                                                     else ""))

    # --- the command line -------------------------------------------------------------
    def command(self) -> None:
        from weir.__main__ import build_parser
        sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
        self.facts.put("weir", "command")
        for name, parser in sub.choices.items():
            self.facts.put(f"weir {name}", "command")
            place = 0
            for a in parser._actions:
                if isinstance(a, argparse._HelpAction):
                    continue
                place += not a.option_strings
                what = "option" if a.option_strings else "argument"
                what += ", no value" if a.nargs == 0 else ", one or more" if a.nargs == "+" else ""
                what += f", one of {', '.join(a.choices)}" if a.choices else ""
                what += ", required" if a.required else "" if a.nargs == 0 else f", default {a.default!r}"
                for spelling in a.option_strings or [f"argument {place}"]:
                    self.facts.put(f"weir {name} {spelling}", what)
        from weir.run import config
        kinds = {config.TEXT: "text", config.NAMES: "a list of names", config.FLAG: "true or false", config.NUMBER: "a number"}
        for (table, key), (_, kind) in config.SETTINGS.items():
            self.facts.put(f"weir run --config {f'{table}.' if table else ''}{key}", f"setting in the file, {kinds[kind]}")

    # --- what specimens show ----------------------------------------------------------
    def object(self, obj, **listed) -> str:
        """An object of Weir's: its attributes. A table or a dict among them must be listed too, or be named in
        ``listed`` as holding the user's own names."""
        cls = type(obj)
        if cls not in self.of_class:
            raise LookupError(f"a public object has the class {cls.__module__}.{cls.__name__}, which isn't exported and "
                              "isn't in RETURNED (scripts/python_api.py)")
        name = self.of_class[cls]
        seen = self.seen.setdefault(cls, set())
        for attr in dir(obj):
            if is_private(self.weir, self.wr, cls, attr) or not (attr in getattr(obj, "__dict__", {})
                                                                 or any(attr in vars(c) for c in ours(cls))):
                continue   # private, or Python's own (an exception's `args`)
            seen.add(attr)
            try:
                value = getattr(obj, attr)
            except (TypeError, ValueError, AttributeError):   # `live.event_log` without an event input
                continue
            full = f"{name}.{attr}"
            if self.made_by_weir(cls):   # else it holds what the user gave, of any kind
                self.kinds.setdefault((cls, attr), set()).add(self.kind(value))
            if hasattr(value, "columns") or isinstance(value, dict) and value:
                self.held.setdefault(full, attr in listed)
                self.held[full] |= attr in listed
            within = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else [value]
            for v in within:
                if type(v).__module__.split(".")[0] == "weir" and type(v) not in (*self.seen, self.unit) \
                        and not callable(v):
                    self.object(v)
        return name

    def made_by_weir(self, cls) -> bool:
        name = self.of_class[cls].removeprefix("weir.")
        return name in MADE_BY_WEIR or cls in self.returned and name not in SETTINGS

    def columns(self, name: str, table, note: str = "", index: bool = False) -> None:
        """A result table's columns. ``note`` is the option that gives the ones the first table didn't have."""
        self._entries(name, [str(c) for c in table.columns], "column", note)
        if index:
            for level in table.index.names:
                self.facts.put(f"{name}.index[{level}]", "index")

    def keys(self, name: str, d, note: str = "") -> None:
        self._entries(name, [str(k) for k in (d.index if hasattr(d, "iloc") else d)], "key", note)
        self.values_of(name, d)

    def values_of(self, name: str, d) -> None:
        """What a dict (or a Series of named values) holds under each key; a list of names holds nothing."""
        for k, v in d.items() if hasattr(d, "items") else ():
            self.held_there.setdefault(f"{name}[{k}]", set()).add(self.kind(v))

    def rows(self, name: str, dicts, note: str = "", by=("kind", "type", "reason")) -> None:
        """A list of dicts whose keys depend on what each one is: the keys of each kind, by its own word for it."""
        for d in dicts:
            kind = " ".join(str(d[k]) for k in by if k in d)
            self.met.setdefault(f"{name[:-2]}[{kind}]", {}).setdefault((note, tuple(d)))
            self.values_of(f"{name[:-2]}[{kind}]", d)

    def rows_met(self) -> None:
        """What ``rows`` saw: a key every dict of the kind has, or the option that first gave it."""
        for name, dicts in self.met.items():
            for k in dict.fromkeys(k for _, d in dicts for k in d):
                notes = [note for note, d in dicts if k in d]
                always = len(notes) == len(dicts)
                self.facts.put(f"{name}[{k}]", "key" if always else f"key, {notes[0] or 'sometimes'}",
                               all(note == "with futures=" for note, _ in dicts))
        for name, kinds in self.held_there.items():
            kinds = " or ".join(sorted(kinds - {"None"}))
            if kinds:   # ``key: number``; None alone says nothing about what it is otherwise
                what = self.facts[name]
                mark = PROVISIONAL if what.endswith(PROVISIONAL) else ""
                self.facts[name] = f"{what.removesuffix(PROVISIONAL)}: {kinds}{mark}"

    def _entries(self, name, entries, what, note) -> None:
        self.held[name] = True
        first = self.first.setdefault(name, entries)
        lost = [e for e in first if e not in entries]
        if lost:
            raise ValueError(f"{name} has no {what} {', '.join(lost)} {note or 'here'}, though its first specimen did")
        for e in entries:
            if f"{name}[{e}]" not in self.facts:
                self.facts.put(f"{name}[{e}]", what if e in first else f"{what}, {note}", note == "with futures=")

    def missed(self) -> list:
        """The tables and dicts seen on a public object whose columns or keys nothing listed."""
        return sorted(n for n, done in self.held.items() if not done)


def build() -> dict:
    """The listing of this checkout's code."""
    from api_specimens import Specimens
    listing = Listing()
    listing.names()
    listing.command()
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        warnings.simplefilter("ignore")
        specimens = Specimens(listing)
        with listing.watched():
            specimens.run()
    listing.rows_met()
    listing.classes()
    listing.gives()
    unseen = sorted(n for c, n in listing.of_class.items() if c not in listing.seen and ours(c)
                    and not issubclass(c, BaseException))
    problems = [f"no specimen of {n}: make one in tests/api_specimens.py" for n in unseen]
    problems += [f"nothing lists the columns or keys of {n}: do it in tests/api_specimens.py" for n in listing.missed()]
    problems += [f"a public function gives back a {c}, which isn't exported: name it in RETURNED" for c in
                 sorted(listing.unnamed)]
    if problems:
        raise LookupError("; ".join(problems))
    return dict(listing.facts)


# ------------------------------------------------------------------ the file

def order(name: str) -> str:
    """Alphabetical, each thing followed by its arguments, then its columns, then its attributes."""
    return name.translate(str.maketrans("([.", "\x01\x02\x03"))


def write(facts: dict, path: str = FILE, header: str = HEADER) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + "".join(f"{name}: {facts[name]}\n" for name in sorted(facts, key=order)))


def read(path: str = FILE) -> dict:
    facts = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.startswith("#") or not line.strip():
                continue
            name, colon, what = line.rstrip("\n").partition(": ")
            if not colon or name in facts:
                wrong = "listed twice" if colon else "not `name: what`"
                raise ValueError(f"{os.path.basename(path)}:{n}: {wrong}: {line!r}")
            facts[name] = what
    return facts


def compare(listed: dict, now: dict) -> tuple[list, list]:
    """(what breaks users' code, what is only new), a line of text each."""
    broken, new = [], []
    for name in sorted({*listed, *now}, key=order):
        if name not in now:
            broken.append(f"removed: {name} ({listed[name]})")
        elif name not in listed:
            # a new argument that must be given breaks every call there is, unless what takes it is new as well
            owner = re.match(r"(.+)\([^()]*\)$", name)
            owner = owner[1] if owner else " ".join(name.split(" ")[:2])   # `weir run --bars` is `weir run`'s
            if now[name].removesuffix(PROVISIONAL).endswith("required") and owner in listed:
                broken.append(f"new, and must be given: {name} ({now[name]})")
            else:
                new.append(f"new: {name} ({now[name]})")
        elif listed[name] != now[name]:
            broken.append(f"changed: {name}: was {listed[name]!r}, is {now[name]!r}")
    return broken, new


def report(broken: list, new: list) -> str:
    out = []
    if broken:
        out += [f"{len(broken)} change(s) to the public Python API that can break users' code (design 0042):",
                *("  " + b for b in broken),
                "From 1.0 on, undo them: keep the old name working beside the new one. Before 1.0, or for a "
                "[provisional] name, a change needs a changelog entry. Accept it, or a change that breaks nobody "
                "(an argument that had to be given now has a default), with",
                "  python scripts/python_api.py --rerecord NAME ..."]
    if new:
        out += [f"{len(new)} addition(s) not in the listing yet:", *("  " + n for n in new),
                "If they are meant to be public, add them with",
                "  python scripts/python_api.py --add",
                "If not, start the name with an underscore or list it in PRIVATE_ATTRIBUTES "
                "(docs/_ext/weir_reference.py)."]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare the listing of the public Python API with the code.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--add", action="store_true", help="add what is new")
    what.add_argument("--rerecord", nargs="+", metavar="NAME", help="accept the removal or change of these names, and of "
                      "their arguments, columns and attributes")
    parser.add_argument("--file", default=FILE, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    now = build()
    listed = read(args.file) if os.path.exists(args.file) else {}
    if args.rerecord:
        for given in args.rerecord:
            under = [n for n in {*listed, *now} if n == given or n.startswith((f"{given}(", f"{given}[", f"{given}.",
                                                                               f"{given} "))]
            if not under:
                parser.error(f"nothing is called {given!r}")
            for n in under:
                listed.pop(n, None)
                if n in now:
                    listed[n] = now[n]
        write(listed, args.file)
    broken, new = compare(listed, now)
    if args.add:
        added = [n for n in now if n not in listed and not any(b.startswith(f"new, and must be given: {n} (")
                                                               for b in broken)]
        write({**listed, **{n: now[n] for n in added}}, args.file)
        print(f"added {len(added)} line(s)")
        new = []
    text = report(broken, new)
    print(text or f"the listing agrees with the code: {len(now)} lines", file=sys.stderr if text else sys.stdout)
    return 1 if text else 0


if __name__ == "__main__":
    raise SystemExit(main())
