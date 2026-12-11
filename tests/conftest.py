"""pytest configuration for running the suite in parallel (``pytest -n auto``, pytest-xdist).

The suite is written for ``unittest`` and still runs with ``python -m unittest discover -s tests``;
this file only matters under pytest.

The controller process imports Weir's warning classes (see below).

Each xdist worker gets a temporary directory of its own: ``tempfile.gettempdir()`` and the
``TMPDIR``/``TEMP``/``TMP`` variables (inherited by the subprocesses tests start) point inside it. Some
tests check that nothing is left behind in the temporary directory (e.g. a sweep's spawn context
file); with one shared directory they would see another worker's files.
"""

import os
import shutil
import sys
import tempfile

# The same path every test module adds. The xdist controller never imports the test modules, but it
# unpickles the warnings workers report, and some warning classes are Weir's (weir.diagnostics).
# Against an installed Weir (scripts/run_installed_tests.py) this directory doesn't exist.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
_TMP = None

if _WORKER:
    _TMP = tempfile.mkdtemp(prefix=f"weir-tests-{_WORKER}-")
    for _var in ("TMPDIR", "TEMP", "TMP"):
        os.environ[_var] = _TMP
    tempfile.tempdir = _TMP          # this process; the variables cover its subprocesses


def pytest_unconfigure(config):
    if _TMP is not None:
        shutil.rmtree(_TMP, ignore_errors=True)
