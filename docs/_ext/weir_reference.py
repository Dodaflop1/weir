"""The generated reference (design 0035, §3.3 and D4).

Four parts of the site are written from the code each time it is built, and
are not committed, so they can't go stale:

* **Diagnostics:** one page per code in ``weir.diagnostics.EXPLANATIONS``, for ``weir lint`` (design 0029) in
  ``weir.lint.EXPLANATIONS``, and for the Pine importer's ``P`` codes in
  ``weir.pine.diagnostics.EXPLANATIONS`` (their examples are scripts, ``<code>.pine``). The
  page holds the explanation verbatim (the text ``weir explain`` prints) and an
  example: the file ``docs/reference/diagnostics/<code>.py``, run as the site
  is built, with the report it produced. An example must raise ``WeirError``
  with exactly its code, or (a run-time or compile-time warning) warn with it;
  anything else fails the build. An ``L`` code's example is linted, never
  run, and must give that code and no other. A code whose explanation begins "No longer
  raised" is retired and needs no example. A live code without an example
  fails the build unless it is in ``NO_EXAMPLE`` with a reason.
* **Operators:** one entry per name in ``weir.__all__``, in the groups of
  ``GROUPS``: its signature (``inspect.signature``) and its docstring. An
  export in no group, a name in two groups, or a group naming something that
  isn't exported fails the build. Each entry has a permanent anchor, its name
  (``/reference/operators/#ema``, D14).
* **Submodules:** the public names of the public submodules
  (``SUBMODULES``), and what is private (``PRIVATE_ATTRIBUTES``; design
  0042, D1 and D2). A name that is gone, a module whose
  ``__all__`` says otherwise, or a module of the package that is neither public
  nor marked private in its docstring fails the build.
* **Command line:** the help of ``weir.__main__.build_parser()``.

Run ``python docs/_ext/weir_reference.py W0101 [W0102 ...]`` to run examples
and print their reports without building the site.

Everything that writes text is a plain function, tested without Sphinx in
``tests/test_docs.py``; ``setup()`` writes the pages when the build starts.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import inspect
import io
import linecache
import os
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
ROOT = os.path.dirname(SITE)
EXAMPLES = os.path.join(SITE, "reference", "diagnostics")

# The generated files, relative to the site's source directory. .gitignore lists them.
OPERATORS_PAGE = "reference/operators.md"
SUBMODULES_PAGE = "reference/submodules.md"
CLI_PAGE = "reference/command-line.md"
DIAGNOSTICS_DIR = "reference/diagnostics"

RETIRED = "No longer raised"
EXAMPLE_FILE = re.compile(r"[WL]\d{4}\.py|P\d{4}\.pine")

# Live codes that have no example yet, each with the reason. Empty when every code has one.
NO_EXAMPLE: dict[str, str] = {
    "W0920": "no `weir.ta` definition has been found wrong yet, so no program can produce this warning; "
             "the first entry in `weir.ta`'s table of superseded definitions brings its example.",
    "L0100": "it is never a finding.",
}

FAMILIES = [
    ("W01", "Lookahead"),
    ("W02", "Units, types and options"),
    ("W03", "Operators and windows"),
    ("W04", "Signal and strategy definitions"),
    ("W05", "Saving and sweeping"),
    ("W09", "Warnings"),
    ("L01", "`weir lint`, lookahead in pandas code"),
    ("P00", "Importing Pine Script: the source"),
    ("P01", "Importing Pine Script: the language"),
    ("P02", "Importing Pine Script: lookahead"),
    ("P03", "Importing Pine Script: orders and the position"),
    ("P04", "Importing Pine Script: requests and timeframes"),
    ("P05", "Importing Pine Script: facts about the market"),
    ("P09", "Importing Pine Script: warnings"),
]

# The operator reference's groups, in page order: (title, intro, names). Every
# name in weir.__all__ is in exactly one. A title's anchor must not be a name.
GROUPS: list[tuple[str, str, list[str]]] = [
    ("Defining signals", "The decorator, what it returns, and the program it compiles to.",
     ["signal", "Signal", "LiveSignal", "IR", "Expr", "engine", "load_state"]),
    ("Unit annotations", "The types a signal's inputs and output are annotated with.",
     ["Price", "Volume", "Notional", "Ratio", "Bool", "Category", "AdjustedPrice", "AdjustedVolume",
      "BackAdjustedPrice", "Time",
      "Duration"]),
    ("Lags and changes", "", ["lag", "lead", "diff", "pct_change", "log_return"]),
    ("Rolling windows", "Statistics over the last `n` rows, or over a time window `t`.",
     ["rolling_sum", "rolling_mean", "rolling_var", "rolling_std", "rolling_min", "rolling_max", "zscore",
      "rolling_count", "highest", "lowest", "bars_since_highest", "bars_since_lowest", "rolling_skew",
      "rolling_kurt", "rolling_median", "rolling_quantile", "rolling_rank", "rolling_cov", "rolling_corr",
      "rolling_regression", "Regression", "rolling_meandev", "rolling_weighted", "rolling_vwap"]),
    ("Recursive and cumulative", "",
     ["ema", "scan", "cumsum", "cumprod", "cummax", "cummin", "expanding_mean", "expanding_std", "vwap"]),
    ("Conditions and events", "",
     ["bars_since", "crossover", "crossunder", "either", "both", "valuewhen", "where"]),
    ("Missing values", "", ["ffill", "bfill", "fillna", "isnan"]),
    ("Element-wise math", "",
     ["minimum", "maximum", "clip", "log", "exp", "sqrt", "sign", "floor", "ceil"]),
    ("Prices, ticks and adjustments", "",
     ["adjusted", "as_traded", "as_float", "retick", "round_to_tick"]),
    ("Time and calendars", "",
     ["microseconds", "milliseconds", "seconds", "minutes", "hours", "days", "year", "month", "day_of_month",
      "weekday", "hour", "minute", "minute_of_day", "local_date", "session_open", "session_close", "Calendar",
      "TimeTable", "by_time"]),
    ("Higher timeframes", "", ["timeframe", "Timeframe"]),
    ("Event tables", "", ["Events"]),
    ("Cross-sections and survivorship", "Operators across the instruments of a panel.",
     ["cs_rank", "cs_mean", "cs_demean", "cs_zscore", "cs_count", "cs_sum", "cs_top", "cs_bottom",
      "cs_quantile", "cs_median", "cs_std", "cs_winsorize", "cs_bucket", "cs_regression",
      "cs_residual", "has_next", "is_last_bar", "will_delist"]),
    ("Strategies and orders", "",
     ["strategy", "Strategy", "Orders", "Trade", "Costs", "Capacity", "Margin", "Result", "PanelResult", "from_entry",
      "limit", "stop", "stop_limit", "trail", "Breakeven", "part", "leg"]),
    ("Position sizing", "", ["units", "contracts", "notional", "percent_of_equity", "risk"]),
    ("Portfolios", "", ["portfolio", "Portfolio", "Weights", "PortfolioResult"]),
    ("Research and data checks", "",
     ["sweep", "SweepResult", "dataset", "Dataset", "Returns", "check_data", "CheckReport", "research"]),
    ("Training sets", "Features and labels for a model, from one function that keeps them apart.",
     ["training_set", "TrainingSet"]),
    ("Data larger than memory", "Backtests that read their data in chunks.",
     ["read_parquet", "chunks", "Chunks", "ChunkedResult"]),
    ("Errors and snapshots", "",
     ["WeirError", "WeirWarning", "EngineWarning", "explain_error", "SnapshotError", "WrongProgramError",
      "WrongKindError", "UnsupportedVersionError", "CorruptSnapshotError", "TruncatedSnapshotError"]),
    ("Submodules", "Imported with the package: `from weir import ta`.", ["ta", "margin", "actions", "labels", "ml", "pine"]),
]

PROVISIONAL = "**Provisional.** "   # how a provisional submodule's intro starts

# The public submodules (design 0042, Appendix A, and those added later): (module, intro, public names).
# `None` means its `__all__`.
SUBMODULES: list[tuple[str, str, list[str] | None]] = [
    ("research", "Judging a signal or a backtest, outside `@signal`.",
     ["stats", "random_entry_control", "forward_returns", "information_coefficient", "fragility", "deflated_sharpe",
      "effective_trials", "ic_series", "pbo", "walk_forward", "random_settings", "choice", "integers", "uniform",
      "loguniform"]),
    ("factor", "What each quantile bucket of a signal earned, outside `@signal`.", None),
    ("ta", "TradingView-style indicators.", None),
    ("pine", "Strategies written in Pine Script, imported as Weir source. See [the guide](../guides/pine-import.md).", None),
    ("margin", "Perpetual funding as a column of the bars.", ["funding_per_bar"]),
    ("actions", "Splits, dividends and rolls for adjusted prices.",
     ["events", "unadjust", "split_column", "cash_column", "from_factor"]),
    ("account_rules", "A prop firm's evaluation rules, for `@strategy(account_rules=)`.",
     ["AccountRules", "DailyLoss", "MaxDrawdown", "before_close"]),
    ("labels", "Labels for a `@training_set`.", None),
    ("ml", "Training data for a model, and splits whose labels don't leak.", None),
    ("calendars", "Daily bars put on a calendar's sessions. `Calendar` itself is in `weir`.", ["restamp_daily"]),
    ("futures", PROVISIONAL + "The names below, `futures=` and what needs it (`roll_costs=`, `roll_fill=`, "
     "`contracts=`, `with_futures()`, `Margin.per_contract()`) may change in a 1.x feature release, with a changelog entry. Saved "
     "futures programs and their snapshots keep working, with the same outputs.",
     ["Futures", "Spec", "Roll", "Chain", "Margin", "NQ", "MNQ", "ES", "MES", "cme_equity_index_expiry",
      "check_continuous"]),
    ("ledger", "Tracked datasets (`weir.dataset`): whether a plain frame of their rows is recorded too.", ["recognise"]),
    ("run", PROVISIONAL + "Paper trading. The names below, `weir run`, `weir replay` and `weir halt` may change in a 1.x feature "
     "release, with a changelog entry. So may the files a run writes.", None),
    ("reconcile", PROVISIONAL + "Real fills against the model's; it may change in a 1.x feature release, with a "
     "changelog entry. `weir.reconcile` is the module: its function is "
     "`weir.reconcile.reconcile`.", None),
    ("reconcile_adapters", PROVISIONAL + "Files exported from a broker, as a fill record for `weir.reconcile`; it "
     "may change in a 1.x feature release, with a changelog entry.", None),
    ("lint", PROVISIONAL + "What `weir lint` finds in pandas code, as objects. It reads files and never runs them. The names "
     "below and `weir lint` may change in a 1.x feature release, with a changelog entry.", None),
    ("run.testing", "The checks a connector to a broker must pass. Provisional, as `weir.run` is.", None),
]

# How a private module's docstring says so.
PRIVATE_MARK = "**Private** (design 0042, D2)"

# The attributes without a leading underscore that are private all the same (design 0042, Appendix A), by class.
# ALL_BUT: every one except these.
ALL_BUT = "all but"
# A class `weir` doesn't export is given with its module, and `SHOWN_AS` says how the page names it.
_COMPILED = ("fn", "event_inputs", "output_type")
PRIVATE_ATTRIBUTES: dict[str, tuple] = {
    "IR": (ALL_BUT, "to_text"),
    "Expr": ("op", "args", "params", "ty", "coef", "level", "dev", "gate", "in_step", "clocks", "loc", "out_types",
             "restated", "scan", "horizon", "leads", "pinned"),
    "Signal": _COMPILED,
    "Strategy": (*_COMPILED, "costs_used", "CASH_INPUT", "size_used", "DELIST_INPUT", "ENTRY_INPUT", "MARGIN_CLOSE", "ROLL_INPUTS",
                 "SPLIT_INPUT", "TIME_INPUT"),
    "Portfolio": (*_COMPILED, "CASH_INPUT", "DELIST_INPUT", "SPLIT_INPUT", "TIME_INPUT"),
    "Calendar": (ALL_BUT, "session", "exchange"),   # its constructors, with Calendar(...) itself
    "TimeTable": (ALL_BUT,),                        # by_time(...) makes one
    "Capacity": ("params",),
    "Margin": ("params",),
    "orders.PerContractMargin": ("dollars", "params"),
    "orders.Size": ("mode", "named"),
    "orders.FromEntry": ("r",),
    "Events": ("real_midnights",),
    "units.Type": (ALL_BUT,),                       # Price, Volume, ...: an annotation, not an object to read
    "expr.Rolling": ("x", "window", "t", "loc"),
    "expr._Ewm": ("x", "span", "halflife", "times", "loc", "refused"),
    "live.Assembler": ("live", "clock", "on_late"),
    "live.LateEvent": ("seq",),
    "orders.LiveStrategy": ("capped", "clamped", "liquidations"),
    "SweepResult": ("kind", "freq", "periods", "horizon", "overlap"),
    "fragility.FragilityReport": ("header",),
    "account_rules.EvaluationReport": ("strategy",),
    "futures.Roll": ("KINDS", "at_us", "published_us", "key"),
    "futures.Futures": ("bar_us", "resolved_calendar"),
    "futures.Chain": ("k", "t", "times", "starts", "values", "source_row", "with_bars", "last_trade", "first_notice",
                      "oi_column", "oi_events", "row"),
    "futures.StageRun": ("names", "oi_column", "first_forced", "first_deferred", "first_carried", "first_expired"),
    "futures.LiveChain": ("stage", "program", "save_chain", "load_chain"),
    "run.Runner": ("assembler", "bar_us", "broker", "fingerprint", "grid", "inputs", "live", "name", "now", "single",
                   "source", "tolerance"),
    "run.CsvBars": ("arrived", "columns", "ended", "given", "grid", "instrument", "live", "name", "path", "poll",
                    "subscribe", "t", "time", "time_given", "torn", "unfinished", "unsure", "waits", "zone"),
    "run.FollowBars": ("ended", "files", "format", "given", "grid", "instrument", "live", "name", "path", "poll",
                       "replaced", "subscribe", "time", "time_given", "torn", "unfinished", "unsure"),
    "run.PaperBroker": (ALL_BUT,),
    "run.SimExchange": ("clock", "connected"),
    "reconcile.Fills": ("rows",),
    "reconcile.SimBroker": (ALL_BUT, "fills"),
}
SHOWN_AS = {
    "units.Type": "a unit, such as `Price` or `Price(tick=0.01)`",
    "expr.Rolling": "what `x.rolling(...)` returns",
    "expr._Ewm": "what `x.ewm(...)` returns",
    "orders.PerContractMargin": "what `Margin.per_contract(...)` returns",
    "orders.Size": "a position size, such as `units(1)`",
    "orders.FromEntry": "what `from_entry(...)` returns",
    "live.Assembler": "what `live.assembler(...)` returns",
    "live.LateEvent": "an entry of `live.late_events`",
    "orders.LiveStrategy": "a live strategy",
    "fragility.FragilityReport": "what `weir.research.fragility(...)` returns",
    "account_rules.EvaluationReport": "`res.evaluation`",
    "futures.StageRun": "`res.futures`",
    "futures.LiveChain": "a live futures program",
}


# ------------------------------------------------------------------ helpers

def import_weir():
    """``weir`` from this checkout (the site documents the code it is built from)."""
    python = os.path.join(ROOT, "python")
    if python not in sys.path:
        sys.path.insert(0, python)
    import weir
    return weir


def github_slug(title: str) -> str:
    return re.sub(r"[^\w\- ]", "", title.lower().replace(" ", "-"))


def own_doc(obj) -> str | None:
    """The object's own docstring, cleaned; a class's inherited one doesn't count."""
    doc = obj.__dict__.get("__doc__") if inspect.isclass(obj) else getattr(obj, "__doc__", None)
    return inspect.cleandoc(doc) if isinstance(doc, str) and doc.strip() else None


_ROLE = re.compile(r":[\w:]+:`~?([^`]+)`")
_UNDERLINE = re.compile(r"^\s*([-=~^])\1{2,}\s*$")
_CODE = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)")


def docstring_markdown(doc: str) -> str:
    """A docstring (reStructuredText-flavoured) as Markdown that the site's strict build accepts.

    ````x```` and ``:role:`x``` become code spans; a section title (a line
    underlined with ``---``) becomes a bold line; a line starting with ``#``
    and any ``<`` outside code are escaped. Indented lines stay indented, so
    they show as code.
    """
    lines = doc.split("\n")
    out: list[str] = []
    for i, line in enumerate(lines):
        if _UNDERLINE.match(line) and out and out[-1].strip():
            out[-1] = f"**{out[-1].strip()}**"
            continue
        out.append(line)
    text = "\n".join(out).replace("``", "`")
    text = _ROLE.sub(r"`\1`", text)

    def escape(chunk: str) -> str:
        return chunk.replace("<", "&lt;").replace("*", r"\*").replace("|", r"\|")

    escaped = []
    for line in text.split("\n"):
        if line.startswith("    ") or not line.strip():
            escaped.append(line)
            continue
        pieces, pos = [], 0
        for m in _CODE.finditer(line):
            pieces += [escape(line[pos:m.start()]), m[0]]
            pos = m.end()
        pieces.append(escape(line[pos:]))
        line = "".join(pieces)
        line = re.sub(r"^(\s*)\\\* ", r"\1* ", line)   # a bullet stays a bullet
        line = re.sub(r"\\\*\\\*(.+?)\\\*\\\*", r"**\1**", line)   # keep **bold** (section titles, emphasis)
        if line.lstrip().startswith(("#", "+ ", "- ", "= ")) and not re.match(r"\s*- \S", line):
            line = "\\" + line.lstrip()
        escaped.append(line)
    return "\n".join(escaped)


def kind_of(obj) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "exception" if issubclass(obj, BaseException) else "class"
    return "function" if callable(obj) else type(obj).__name__


class _Shown:
    """An annotation shown as written: ``Price``, not ``'Price'`` (the package uses postponed annotations)."""

    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _plain(annotation):
    return _Shown(annotation) if isinstance(annotation, str) else annotation


def signature_of(name: str, obj) -> str | None:
    """``name(params) -> ret`` as Python shows it, wrapped one parameter per line when long."""
    if inspect.ismodule(obj):
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    sig = sig.replace(parameters=[p.replace(annotation=_plain(p.annotation)) for p in sig.parameters.values()],
                      return_annotation=_plain(sig.return_annotation))
    text = f"{name}{sig}"
    if len(text) <= 88:
        return text
    params, star = [], False
    for p in sig.parameters.values():
        if p.kind is inspect.Parameter.KEYWORD_ONLY and not star:
            star = True
            if not any(q.kind is inspect.Parameter.VAR_POSITIONAL for q in sig.parameters.values()):
                params.append("*")
        params.append(str(p))
    ret = "" if sig.return_annotation is inspect.Signature.empty else \
        f" -> {inspect.formatannotation(sig.return_annotation)}"
    return name + "(\n" + "".join(f"    {p},\n" for p in params) + ")" + ret


# ------------------------------------------------------------------ operators

def check_groups(exported: list[str], groups=GROUPS) -> None:
    """Every export in exactly one group, every grouped name exported, no anchor taken twice."""
    seen: dict[str, str] = {}
    problems = []
    for title, _, names in groups:
        for n in names:
            if n in seen:
                problems.append(f"`{n}` is in two groups: {seen[n]!r} and {title!r}")
            seen[n] = title
    missing = [n for n in exported if n not in seen]
    extra = [n for n in seen if n not in exported]
    if missing:
        problems.append("exported but in no group of docs/_ext/weir_reference.py's GROUPS: " + ", ".join(missing))
    if extra:
        problems.append("in GROUPS but not in weir.__all__: " + ", ".join(extra))
    anchors = {github_slug(t) for t, _, _ in groups}
    clash = sorted(anchors & set(exported))
    if clash:
        problems.append("a group's anchor is also a name's: " + ", ".join(clash))
    if problems:
        raise ValueError("the operator reference: " + "; ".join(problems))


def operator_entry(name: str, obj, anchor: str | None = None) -> str:
    kind = kind_of(obj)
    out = [f'<span id="{anchor or name}"></span>', "", f"**`{name}`** · {kind}", ""]
    sig = signature_of(name, obj)
    if sig:
        out += ["```python", sig, "```", ""]
    doc = own_doc(obj)
    if doc and kind == "module":
        doc = doc.split("\n\n")[0]
    out += [docstring_markdown(doc) if doc else "*Not documented yet.*", ""]
    return "\n".join(out)


def operators_page(weir) -> str:
    exported = list(weir.__all__)
    check_groups(exported)
    out = ["# Operators", "",
           f"Every name `weir` exports ({len(exported)}), grouped, with its signature and docstring. "
           "Generated from the code when the site is built. An entry's address is permanent: "
           "`operators/#ema`.", ""]
    out += [f"- [{title}](#{github_slug(title)})" for title, _, _ in GROUPS] + [""]
    for title, intro, names in GROUPS:
        out += [f"## {title}", ""]
        if intro:
            out += [intro, ""]
        for n in names:
            out.append(operator_entry(n, getattr(weir, n)))
    return "\n".join(out)


# ------------------------------------------------------------------ submodules

def public_names(module, names: list[str] | None) -> list[str]:
    return list(module.__all__) if names is None else names


def package_modules(weir) -> list[str]:
    """Every module of the package but the package itself and its command: ``orders``, ``ta``, ``ta.bands``, ..."""
    root = os.path.dirname(weir.__file__)
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if os.path.exists(os.path.join(folder, d, "__init__.py"))]
        for f in files:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(folder, f[:-3]), root).replace(os.sep, ".")
                found.append(rel.removesuffix(".__init__"))
    return sorted(set(found) - {"__init__", "__main__"})


def class_of(weir, path: str):
    """``"Signal"`` in ``weir``, ``"live.Assembler"`` in ``weir.live``."""
    mod, _, name = path.rpartition(".")
    return getattr(importlib.import_module(f"weir.{mod}") if mod else weir, name)


def has_attribute(cls, name: str) -> bool:
    """On the class, or set on its objects (``x.name = ...`` or a field) in a module of the class or its bases."""
    if hasattr(cls, name):
        return True
    for base in cls.__mro__[:-1]:
        if name in vars(base).get("__annotations__", {}):
            return True
        for node in ast.walk(ast.parse(inspect.getsource(sys.modules[base.__module__]))):
            if isinstance(node, ast.Attribute) and node.attr == name and isinstance(node.ctx, ast.Store):
                return True
    return False


def check_submodules(weir, submodules=SUBMODULES, attributes=None) -> None:
    """The lists above against the code: every name exists, agrees with its module's ``__all__``, and every other
    module says it is private."""
    attributes = PRIVATE_ATTRIBUTES if attributes is None else attributes
    problems = []
    for mod, _, names in submodules:
        module = importlib.import_module(f"weir.{mod}")
        listed = getattr(module, "__all__", None)
        if listed is None and mod != "research":   # research.py isn't edited during the shadow run (design 0042, D2)
            problems.append(f"weir.{mod} has no __all__")
        elif listed is not None and names is not None and set(listed) != set(names):
            problems.append(f"weir.{mod}.__all__ and SUBMODULES differ: "
                            + ", ".join(sorted(set(listed) ^ set(names))))
        problems += [f"weir.{mod}.{n} doesn't exist" for n in public_names(module, names) if not hasattr(module, n)]
    public = {mod for mod, _, _ in submodules}
    for mod in package_modules(weir):
        if mod in public:
            continue
        if PRIVATE_MARK not in (importlib.import_module(f"weir.{mod}").__doc__ or ""):
            problems.append(f"weir.{mod} is not in SUBMODULES and its docstring doesn't say {PRIVATE_MARK!r}")
    for cls, names in attributes.items():
        problems += [f"{cls}.{n} doesn't exist" for n in names
                     if n != ALL_BUT and not has_attribute(class_of(weir, cls), n)]
    for cls in ("Strategy", "Portfolio"):
        constants = {n for n in dir(getattr(weir, cls)) if n.isupper() and not n.startswith("_")}
        listed = {n for n in attributes[cls] if n.isupper()}
        if constants != listed:
            problems.append(f"{cls}'s upper-case constants and PRIVATE_ATTRIBUTES differ: "
                            + ", ".join(sorted(constants ^ listed)))
    if problems:
        raise ValueError("the submodule reference: " + "; ".join(problems))


def data_entry(name: str, obj, anchor: str) -> str:
    """A constant: its type and value (its class's docstring isn't its own)."""
    return "\n".join([f'<span id="{anchor}"></span>', "", f"**`{name}`** · {type(obj).__name__}", "",
                      "```python", f"{name} = {obj!r}", "```", ""])


def private_section() -> list[str]:
    def attributes(names):
        if names[0] != ALL_BUT:
            return ", ".join(f"`{n}`" for n in names)
        return "everything" + (" but " + ", ".join(f"`{n}`" for n in names[1:]) if len(names) > 1 else "")

    out = ["## What is private", "",
           "The public API is the names on this page and on [Operators](operators.md), `weir.__version__`, the attributes of "
           "those classes and of the objects they return, the columns of result tables and the keys of `stats()`, and the "
           "[`weir` command](command-line.md). Tables may gain columns, so select them by name.", "",
           "Everything else is private, and may change in any release:", "",
           "- **Other modules**, such as `weir.orders` or `weir.engine_py`. Write `from weir import Costs`, not "
           "`from weir.orders import Costs`.",
           "- **Other names in the public submodules**, and any other name that starts with an underscore.",
           "- **The class of an object Weir returns, when `weir` doesn't export it** (`weir.live.LivePanel`, for one). "
           "The object's attributes are public.",
           "- **Text:** the wording of warnings and errors, `repr`, what `explain()` prints, and pickles.",
           "- **These attributes:**", "", "| Class | Private |", "|---|---|"]
    for cls, names in PRIVATE_ATTRIBUTES.items():
        shown = SHOWN_AS.get(cls) or (f"`weir.{cls}`" if "." in cls else f"`{cls}`")
        out.append(f"| {shown} | {attributes(names)} |")
    out += ["", "A `Calendar` is made with `Calendar(...)`, `Calendar.session(...)` or `Calendar.exchange(...)`, and a "
            "`TimeTable` with `by_time(...)`.", ""]
    return out


def submodules_page(weir) -> str:
    check_submodules(weir)
    out = ["# Submodules", "",
           "`weir` exports most of what you need: see [Operators](operators.md). These submodules hold the rest "
           "of the public API. Each public name is here with its signature and docstring, generated from the code when "
           "the site is built. An entry's address is permanent: `submodules/#research.stats`.", ""]
    out += [f"- [`weir.{mod}`](#weir{mod.replace('.', '')})" + (" (provisional)" if intro.startswith(PROVISIONAL) else "")
            for mod, intro, _ in SUBMODULES]
    out += ["- [What is private](#what-is-private)", ""]
    for mod, intro, names in SUBMODULES:
        module = importlib.import_module(f"weir.{mod}")
        out += [f"## `weir.{mod}`", "", intro, ""]
        for n in public_names(module, names):
            obj, anchor = getattr(module, n), f"{mod}.{n}"
            out.append(operator_entry(n, obj, anchor) if callable(obj) else data_entry(n, obj, anchor))
    return "\n".join(out + private_section())


# ------------------------------------------------------------------ command line

def cli_page() -> str:
    import_weir()
    import argparse as _argparse
    from weir import __main__ as cli

    argv0 = sys.argv[0]
    sys.argv[0] = "weir"
    try:
        parser = cli.build_parser()
    finally:
        sys.argv[0] = argv0

    def help_of(p) -> str:
        p.formatter_class = lambda prog: _argparse.HelpFormatter(prog, width=88)
        return p.format_help().rstrip()

    sub = next(a for a in parser._actions if isinstance(a, _argparse._SubParsersAction))
    out = ["# Command line", "",
           "`pip install weir-signals` installs the `weir` command (`python -m weir` is the same). "
           "This page is its help text, generated from `weir/__main__.py` when the site is built.", "",
           "```text", help_of(parser), "```", ""]
    for name, p in sub.choices.items():
        out += [f"## weir {name}", "", "```text", help_of(p), "```", ""]
    out += ["`weir explain` prints the text of the [diagnostics](diagnostics/index.md) pages.", ""]
    return "\n".join(out)


# ------------------------------------------------------------------ diagnostics

class ExampleError(Exception):
    """An example that doesn't produce its code."""


def lint_example(path: str, code: str) -> tuple[str, str]:
    """Lint an example file, without running it; return ("lint", the report)."""
    import_weir()
    from weir import lint
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        source = f.read()
    findings = lint.lint_source(source, name)
    if {f.code for f in findings} != {code}:
        raise ExampleError(f"{name} gives {', '.join(str(f.code) for f in findings) or 'nothing'}, not {code}")
    lines = source.split("\n")
    return "lint", "\n\n".join(lint._render(f, lines[f.line - 1], color=False) for f in findings)


def run_example(path: str, code: str) -> tuple[str, str]:
    """Run an example file; return ("error" | "warning" | "check", the report it produced). An ``L`` code's is linted instead.

    The file runs in this process under its own name (``W0101.py``), so a
    report's location line reads ``--> W0101.py:5:12``. Raises ``ExampleError``
    unless it raises ``WeirError`` with exactly ``code``, warns with ``code``,
    or stops at a ``weir.check_data(..., strict=True)`` that finds exactly
    ``code``. Its printed output is discarded.
    """
    if code.startswith("L"):
        return lint_example(path, code)
    weir = import_weir()
    from weir.diagnostics import WeirError, render_all

    name = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        source = f.read()
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    compiled = compile(source, name, "exec")
    env = {"__name__": "__weir_example__", "__file__": name}
    old_cwd = os.getcwd()
    try:
        os.chdir(os.path.dirname(os.path.abspath(path)))
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("always")
            try:
                exec(compiled, env)
            except WeirError as e:
                if set(e.codes) != {code}:
                    raise ExampleError(f"{name} raised {', '.join(e.codes)}, not {code}:\n{e}") from None
                return "error", render_all(e.diagnostics, color=False).strip("\n")
            except Exception as e:
                if (isinstance(e, ValueError) and str(e).startswith("weir.check_data found:")
                        and set(re.findall(r"^  (W\d{4}): ", str(e), re.M)) == {code}):
                    return "check", f"ValueError: {e}"
                raise ExampleError(f"{name} raised {type(e).__name__}, not WeirError {code}: {e}") from e
    finally:
        os.chdir(old_cwd)
        linecache.cache.pop(name, None)
    del weir
    mine = [w for w in caught if code in str(w.message)]
    if not mine:
        got = sorted({m for w in caught for m in re.findall(r"W\d{4}", str(w.message))})
        raise ExampleError(f"{name} ran without raising or warning {code}"
                           + (f" (it warned {', '.join(got)})" if got else ""))
    w = mine[0]
    where = f"{name}:{w.lineno}: " if os.path.basename(str(w.filename)) == name else ""  # not a line inside weir
    return "warning", f"{where}{w.category.__name__}: {w.message}"


def script_options(source: str) -> dict:
    line = re.search(r"^// options: (.*)$", source, re.MULTILINE)
    words = line.group(1).split() if line else []
    return {k.removeprefix("--"): v for k, v in zip(words[::2], words[1::2])}


def run_script(path: str, code: str) -> tuple[str, str]:
    """``run_example`` for a Pine script: the importer's report, which must hold exactly ``code``. A line
    ``// options: --bar 1h --calendar 24/7`` gives the options it is imported with."""
    import_weir()
    from weir import pine

    name = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        source = f.read()
    t = pine.translate(source, name=name, **script_options(source))
    got = sorted({d.code for d in t.diagnostics})
    if got != [code]:
        raise ExampleError(f"{name} gave {', '.join(got) or 'no diagnostic'}, not {code}")
    return "warning" if t.ok else "error", t.report()


def example_path(code: str, examples_dir: str = EXAMPLES) -> str:
    return os.path.join(examples_dir, f"{code}.pine" if code.startswith("P") else f"{code}.py")


def all_explanations() -> dict:
    """The compiler's, the linter's and the Pine importer's."""
    import_weir()
    from weir import diagnostics, lint
    from weir.pine.diagnostics import EXPLANATIONS as PINE
    return {**diagnostics.EXPLANATIONS, **lint.EXPLANATIONS, **PINE}


def is_retired(explanation: str) -> bool:
    return explanation.startswith(RETIRED)


def family_of(code: str) -> str:
    return next((name for prefix, name in FAMILIES if code.startswith(prefix)), "Other")


def check_examples(explanations: dict, examples_dir: str = EXAMPLES, no_example: dict | None = None) -> None:
    """Every live code has an example or a reason; every example and reason names a code."""
    no_example = NO_EXAMPLE if no_example is None else no_example
    files = {os.path.splitext(f)[0] for f in os.listdir(examples_dir) if EXAMPLE_FILE.fullmatch(f)}
    problems = []
    for code, text in sorted(explanations.items()):
        if is_retired(text):
            continue
        if code not in files and code not in no_example:
            problems.append(f"{code} has no example: add docs/reference/diagnostics/{os.path.basename(example_path(code))}")
        if code in files and code in no_example:
            problems.append(f"{code} has an example and a NO_EXAMPLE reason: remove the reason")
    for code in sorted((files | set(no_example)) - set(explanations)):
        problems.append(f"{code} has an example or a reason but no explanation in weir.diagnostics, weir.lint or weir.pine.diagnostics")
    if problems:
        raise ValueError("the diagnostics reference: " + "; ".join(problems))


def diagnostic_page(code: str, explanation: str, example: tuple[str, str, str] | None,
                    no_example: str | None = None) -> str:
    """One code's page. ``example`` is (source, kind, report)."""
    title, _, body = explanation.partition("\n")
    out = [f"# {code}: {title.strip()}", "",
           f"*{family_of(code)}.* `weir explain {code}` prints the text below.", "",
           explanation_markdown(explanation), ""]
    if example is not None:
        source, kind, report = example
        pine = code.startswith("P")
        out += ["## Example", "", "```pine" if pine else "```python", source.rstrip("\n"), "```", "",
                {"error": "is refused with:" if pine else "fails to compile with:", "check": "raises:",
                 "lint": "`weir lint` reports:"}.get(kind, "is imported with a warning:" if pine else "warns:"), "",
                "```text", report, "```", ""]
    elif no_example:
        out += ["## Example", "", f"None yet: {no_example}", ""]
    return "\n".join(out)


def diagnostics_index(explanations: dict) -> str:
    out = ["# Diagnostics", "",
           "Every code Weir reports, with the explanation `weir explain` prints and a small program that "
           "produces it. Errors stop a signal compiling; warnings (`W09`, and a few others) are raised while "
           "it runs; `L` codes come from `weir lint`, which reads pandas code, and `P` codes from [importing a Pine Script strategy](../../guides/pine-import.md). Generated from the code when the site is built; an address such as "
           "`diagnostics/W0101/` is permanent.", ""]
    for prefix, name in FAMILIES:
        codes = [c for c in sorted(explanations) if c.startswith(prefix)]
        if not codes:
            continue
        out += [f"## {prefix}xx: {name}", "", "| Code | |", "|---|---|"]
        for c in codes:
            first = explanations[c].split("\n")[0].strip().replace("|", r"\|")
            out.append(f"| [{c}]({c}.md) | {first} |")
        out.append("")
    out += ["```{toctree}", ":hidden:", ""] + sorted(explanations) + ["```", ""]
    return "\n".join(out)


def explanation_markdown(text: str) -> str:
    """An explanation's body (after its first line) for the page, unchanged but for blank lines at its ends."""
    return text.partition("\n")[2].strip("\n")


# ------------------------------------------------------------------ writing the pages

def write_if_changed(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return
    except FileNotFoundError:
        pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def generate(site_dir: str = SITE, examples_dir: str = EXAMPLES) -> list[str]:
    """Write every generated page under ``site_dir``; return their paths relative to it."""
    weir = import_weir()
    explanations = all_explanations()
    os.environ.setdefault("NO_COLOR", "1")
    check_examples(explanations, examples_dir)
    written = {OPERATORS_PAGE: operators_page(weir), SUBMODULES_PAGE: submodules_page(weir), CLI_PAGE: cli_page(),
               f"{DIAGNOSTICS_DIR}/index.md": diagnostics_index(explanations)}
    for code, text in sorted(explanations.items()):
        example = None
        path = example_path(code, examples_dir)
        if os.path.exists(path):
            kind, report = (run_script if code.startswith("P") else run_example)(path, code)
            with open(path, encoding="utf-8") as f:
                example = (f.read(), kind, report)
        written[f"{DIAGNOSTICS_DIR}/{code}.md"] = diagnostic_page(code, text, example, NO_EXAMPLE.get(code))
    keep = set(written)
    gen_dir = os.path.join(site_dir, DIAGNOSTICS_DIR)
    if os.path.isdir(gen_dir):  # a page whose code is gone
        for f in os.listdir(gen_dir):
            if f.endswith(".md") and f"{DIAGNOSTICS_DIR}/{f}" not in keep:
                os.remove(os.path.join(gen_dir, f))
    for rel, text in written.items():
        write_if_changed(os.path.join(site_dir, rel), text)
    return sorted(written)


def setup(app):
    def builder_inited(app):
        generate(app.srcdir, os.path.join(app.srcdir, DIAGNOSTICS_DIR))

    app.connect("builder-inited", builder_inited)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run diagnostic examples and print their reports.")
    parser.add_argument("codes", nargs="*", help="codes to run (default: every example)")
    args = parser.parse_args(argv)
    os.environ.setdefault("NO_COLOR", "1")
    weir = import_weir()
    if os.environ.get("WEIR_REQUIRE_RUST") == "1" and weir.engine() != "rust":
        print(f"the Rust engine is required (WEIR_REQUIRE_RUST=1), but Weir runs on {weir.engine()}",
              file=sys.stderr)
        return 1
    codes = args.codes or sorted(os.path.splitext(f)[0] for f in os.listdir(EXAMPLES) if EXAMPLE_FILE.fullmatch(f))
    failed = 0
    for code in codes:
        try:
            kind, report = (run_script if code.startswith("P") else run_example)(example_path(code), code)
            print(f"== {code} ({kind})\n{report}\n")
        except (ExampleError, FileNotFoundError) as e:
            failed += 1
            print(f"== {code} FAILED\n{e}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
