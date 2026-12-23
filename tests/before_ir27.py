"""Programs as the compiler wrote them before IR 27, for the tests that hold saved programs to their results.

IR 27 marks two corrections (LUC-176: a portfolio's sizing when a held instrument has no row; LUC-178: funding on the
rest of an exit part-filled at the open). A program saved before it has no mark and must keep its text, fingerprint and
every output bit. Inside ``before_ir27()`` the compiler writes no mark, so what it compiles is such a program."""

import contextlib
import importlib.util
import os
import sys
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))


@contextlib.contextmanager
def before_ir27():
    from weir import orders
    # `weir.portfolio` is the decorator; its module is in sys.modules
    with mock.patch.dict(sys.modules["weir.portfolio"].ABSENT, hold=0.0), \
            mock.patch.object(orders.Strategy, "_charges_funding", lambda self, o: False):
        yield


def module_before_ir27(name):
    """The test module ``name`` loaded again, its programs compiled without IR 27's marks."""
    spec = importlib.util.spec_from_file_location(f"{name}_before_ir27", os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    with before_ir27():
        spec.loader.exec_module(module)
    return module
