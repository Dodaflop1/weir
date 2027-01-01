"""Planted bugs for the reconciliation's tests: ``weir.reconcile`` with one piece of its source replaced."""

import itertools
import os
import sys
import types

import weir.reconcile

_COUNT = itertools.count()


def mutant(*edits):
    """A copy of ``weir.reconcile`` in which each ``(old, new)`` is applied: ``old`` must be there exactly once."""
    path = weir.reconcile.__file__
    with open(path, encoding="utf-8") as f:
        source = f.read()
    for old, new in edits:
        if source.count(old) != 1:
            raise AssertionError(f"the planted bug's place is there {source.count(old)} times, not once: {old!r}")
        source = source.replace(old, new)
    module = types.ModuleType(f"weir._reconcile_mutant_{next(_COUNT)}")
    module.__package__, module.__file__ = "weir", os.path.join(os.path.dirname(path), "_reconcile_mutant.py")
    sys.modules[module.__name__] = module
    # not under a file name, which a coverage report would look for
    exec(compile(source, "<a planted bug>", "exec"), module.__dict__)  # noqa: S102 - our own source
    return module
