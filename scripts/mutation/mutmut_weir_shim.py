"""pytest plugin, loaded only by scripts/mutation/python_mutants.py inside mutmut's copy of Weir.

mutmut routes every call to a mutated function through a trampoline in mutmut's own module.
Weir's diagnostics point at the user's line by walking up the stack past every frame in the
weir package (``weir.diagnostics.caller_loc``), so a trampoline frame between two package
frames looks like the user's code, and the tests that check where an error points fail
before mutmut has planted anything. This files the trampoline's code under the package's
directory (``src/weir`` in mutmut's copy), so the walk passes it like any other frame of
the package. Nothing else changes: the trampoline runs the same code.

It also puts ``src`` on ``PYTHONPATH``: the tests that start a second Python find
``weir`` through ``python/``, which mutmut's copy doesn't have.
"""

import os
import types

import mutmut.mutation.trampoline as _trampoline

_SRC = os.path.abspath("src")
_FILE = os.path.join(_SRC, "weir", "_mutmut_trampoline.py")
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_SRC, os.environ.get("PYTHONPATH")) if p)


def _refile(code: types.CodeType) -> types.CodeType:
    consts = tuple(_refile(c) if isinstance(c, types.CodeType) else c for c in code.co_consts)
    return code.replace(co_filename=_FILE, co_consts=consts)


for _f in list(vars(_trampoline).values()):
    if isinstance(_f, types.FunctionType) and _f.__module__ == _trampoline.__name__:
        _f.__code__ = _refile(_f.__code__)
