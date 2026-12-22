"""The program a run trades: found in a file, checked before anything starts (design 0034, §3.6), and named."""

from __future__ import annotations

import importlib.util
import os
import sys

from ..snapshot import fingerprint as _fingerprint
from .errors import Refused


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


def load(source: str):
    """``(program, "path:name")`` from ``FILE.py`` or ``FILE.py:NAME``. Imports the file, as ``weir check`` does: its
    top-level code runs."""
    path, name = source, None
    head, sep, tail = source.rpartition(":")
    if sep and tail.isidentifier() and head.endswith(".py"):
        path, name = head, tail
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"file not found: {path}")
    parent = os.path.dirname(path)
    mod_name = f"_weir_run_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path} as Python")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, parent)
    try:
        spec.loader.exec_module(module)
    except SystemExit as e:
        raise ValueError(f"{path} called sys.exit({e.code!r}) while being imported") from None
    finally:
        sys.path.remove(parent)
    from ..orders import Strategy
    found = {k: v for k, v in vars(module).items() if isinstance(v, Strategy) or is_portfolio(v)}
    if name is None:
        # the ones written in the file, not imported into it; one object under two names is one
        own = {id(v): k for k, v in reversed(list(found.items())) if os.path.abspath(v.fn.__code__.co_filename) == path}
        if len(own) != 1:
            raise ValueError(f"{path} has {'no strategy or portfolio' if not own else 'several'}"
                             + (f" ({', '.join(sorted(own.values()))}): name one, as FILE.py:NAME" if own else ""))
        name = next(iter(own.values()))
    elif name not in vars(module):
        raise ValueError(f"{path} has no `{name}`; its strategies and portfolios: {sorted(found)}")
    return vars(module)[name], f"{path}:{name}"
