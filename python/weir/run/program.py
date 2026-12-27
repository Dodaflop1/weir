"""The program a run trades: found in a file, checked before anything starts (design 0034, §3.6), and named.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import os
import sys
import sysconfig
import threading
import traceback

from ..diagnostics import WeirError
from ..snapshot import fingerprint as _fingerprint
from .errors import Refused, StrategyError


def is_portfolio(program) -> bool:
    from ..portfolio import Portfolio
    return isinstance(program, Portfolio)


def fingerprint(program) -> int:
    """The fingerprint a snapshot of the program carries (design 0006, §5.1)."""
    return _fingerprint(program.program_text())


def check(program) -> None:
    """Refuse a program this phase can't run, saying why."""
    from ..compiler import Signal
    from ..orders import Strategy
    if not isinstance(program, Signal):
        raise TypeError(f"a run needs a `@strategy` or a `@portfolio`, not {type(program).__name__}")
    if not (isinstance(program, Strategy) or is_portfolio(program)):
        raise Refused(f"`{program.name}` is a signal: it has no orders to fill. Run a `@strategy` or a `@portfolio`")
    if program.futures is not None:
        raise Refused(f"`{program.name}` trades a futures chain (design 0038), whose contract bars and rolls a run "
                      "can't record yet")
    if program.event_inputs:
        names = ", ".join(f"`{n}`" for n, _ in program.event_inputs)
        raise Refused(f"`{program.name}` reads events ({names}), which a run can't record yet: its backtest couldn't "
                      "be replayed from the bars alone")
    for name, ty in program.inputs:
        if name in ("instrument", "arrived") or (name == "t" and not ty.is_time):
            raise Refused(f"`{program.name}` has an input called `{name}`, which a run's bars use for something else: "
                          "rename it")


def bar_us(program, bar) -> int | None:
    """The run's bar length in µs (None when nothing gives one): ``bar``, which must agree with any the program
    declares for its timeframes, financing or account rules (design 0034, §10)."""
    from ..orders import _duration_us
    declared = {int(n.params[4]) for n in program.ir.walk() if n.op == "tf"}
    if getattr(program, "bar", None) is not None:
        declared.add(_duration_us(program.bar, "bar"))
    if bar is None:
        return declared.pop() if len(declared) == 1 else None
    us = _duration_us(bar, "bar")
    if declared - {us}:
        from ..timeframes import period_label
        raise Refused(f"the run says bar={bar!r}, but `{program.name}` declares bars of "
                      f"{period_label(float((declared - {us}).pop()))}")
    return us


_loading = threading.RLock()  # one at a time: they share `sys.modules`; a strategy's file may itself load another
_brought: dict = {}  # name -> module: the helpers of the strategy files loaded so far


def _own(module) -> bool:
    """Whether a module is the user's own source, not Python's, an installed package's or a compiled one."""
    spec, file = getattr(module, "__spec__", None), getattr(module, "__file__", None)
    places = [file] if file else list(getattr(module, "__path__", ()))
    if spec is None or not places or isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        return False
    place = os.path.realpath(places[0])
    paths = sysconfig.get_paths()
    installed = [paths["stdlib"], paths["platstdlib"], os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    return not ({"site-packages", "dist-packages"} & set(place.split(os.sep))
                or any(place.startswith(os.path.join(os.path.realpath(d), "")) for d in installed))


@contextlib.contextmanager
def _helpers_of(parent):
    """While a strategy's file is imported, a name that has a file beside it means that file: not the helper of the
    same name that another strategy brought, nor an older reading of the same file, nor a module of the program that
    loads it, which gets its own back."""
    aside = {}
    for name, module in list(sys.modules.items()):
        top = name.partition(".")[0]
        if top != "__main__" and any(os.path.exists(os.path.join(parent, top + end)) for end in ("", ".py")) \
                and _own(module):
            del sys.modules[name]
            if _brought.get(name) is not module:
                aside[name] = module
    before = set(sys.modules)
    try:
        yield
    finally:
        tops = {name.partition(".")[0] for name in aside}
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] in tops:
                del sys.modules[name]
            elif name not in before and _own(module):
                _brought[name] = module
        sys.modules.update(aside)


def load(source: str):
    """``(program, path, name)`` from ``FILE.py`` or ``FILE.py:NAME``. Imports the file, as ``weir check`` does: its
    top-level code runs. An error there is a ``StrategyError`` with the line; a strategy that doesn't compile raises
    its own ``WeirError``."""
    path, name = source, None
    head, sep, tail = source.rpartition(":")
    if sep and tail.isidentifier() and head.endswith(".py"):
        path, name = head, tail
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise StrategyError(f"the strategy's file isn't there: {path}")
    parent = os.path.dirname(path)
    mod_name = f"_weir_run_{abs(hash(path))}"
    with _loading:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, parent)
        try:
            with _helpers_of(parent):
                sys.modules[mod_name] = module  # a dataclass, among others, looks its module up there
                spec.loader.exec_module(module)
        except WeirError:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001 - whatever the user's own code raises
            raise StrategyError(f"{path} can't be imported: {type(e).__name__}: {e}{_where(e, path)}") from e
        finally:
            if parent in sys.path:
                sys.path.remove(parent)
    from ..orders import Strategy
    found = {k: v for k, v in vars(module).items() if isinstance(v, Strategy) or is_portfolio(v)}
    if name is None:
        # the ones written in the file, not imported into it; one object under two names is one
        own = {id(v): k for k, v in reversed(list(found.items())) if os.path.abspath(v.fn.__code__.co_filename) == path}
        if len(own) != 1:
            raise StrategyError(f"{path} has {'no strategy or portfolio' if not own else 'several'}"
                                + (f" ({', '.join(sorted(own.values()))}): name one, as FILE.py:NAME" if own else ""))
        name = next(iter(own.values()))
    elif name not in vars(module):
        raise StrategyError(f"{path} has no `{name}`; its strategies and portfolios: {sorted(found)}")
    return vars(module)[name], path, name


def _where(e, path) -> str:
    """The line of the user's file an error came from."""
    if isinstance(e, SyntaxError) and e.filename and os.path.abspath(e.filename) == path:
        return f" ({os.path.basename(path)}, line {e.lineno})" if "line " not in str(e) else ""
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if os.path.abspath(f.filename) == path]
    return f" ({os.path.basename(path)}, line {lines[-1]})" if lines else ""


def stored_source(path: str, name: str, run_dir: str) -> str:
    """The strategy's file as ``run.toml`` names it: relative to the run directory, so it needn't hold a user's home;
    absolute only when there is no relative path (another drive on Windows)."""
    return f"{relative(path, run_dir)}:{name}"


def relative(path: str, run_dir: str) -> str:
    try:
        path = os.path.relpath(path, run_dir)
    except ValueError:
        path = os.path.abspath(path)
    return path.replace(os.sep, "/")


def recorded(run_dir: str, manifest: dict):
    """``load``'s ``(program, path, name)`` for the strategy a run was started with by ``weir run``."""
    source = manifest["program"].get("source")
    if source is None:
        raise ValueError("this run was started from Python, so it doesn't know its strategy's file: pass the strategy "
                         "(`replay(run_dir, strategy)`, `weir replay DIR --strategy FILE.py:NAME`, "
                         "`weir run FILE.py:NAME --run DIR`)")
    head, _, name = source.rpartition(":")
    path = os.path.normpath(os.path.join(run_dir, head))
    if not os.path.isfile(path):
        raise StrategyError(f"the strategy's file isn't at {path}, where the run left it: say where it is now "
                            "(`weir replay DIR --strategy FILE.py:NAME`, `weir run FILE.py:NAME --run DIR`)")
    return load(f"{path}:{name}")
