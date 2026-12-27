"""Tests for the ``python -m weir`` CLI (``explain`` and ``check``)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_PYTHON_DIR = str(Path(__file__).resolve().parent.parent / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from weir.__main__ import main  # noqa: E402
from weir.diagnostics import EXPLANATIONS  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "NO_COLOR": "1"}
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing}" if existing else _PYTHON_DIR
    return subprocess.run(
        [sys.executable, "-m", "weir", *args],
        capture_output=True,
        text=True,
        env=env,
    )


class CliTests(unittest.TestCase):
    def test_explain_prints_long_form_explanation(self):
        res = _run_cli("explain", "W0101")
        self.assertEqual(res.returncode, 0)
        self.assertIn("Lookahead bias", res.stdout)
        self.assertEqual(res.stdout.strip(), EXPLANATIONS["W0101"].strip())

    def test_explain_unknown_code_returns_nonzero(self):
        rc = main(["explain", "W9999"])
        self.assertNotEqual(rc, 0)

    def test_check_valid_signal_file_exits_zero(self):
        code = (
            "from weir import signal, Price, Ratio, ema, rolling_std\n"
            "@signal\n"
            "def z(close: Price) -> Ratio:\n"
            "    return (close - ema(close, 5)) / rolling_std(close, 5)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ok_signal.py"
            p.write_text(code, encoding="utf-8")
            res = _run_cli("check", str(p))
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_check_lookahead_signal_file_exits_nonzero(self):
        code = (
            "from weir import signal, Price, lag\n"
            "@signal\n"
            "def bad(close: Price) -> Price:\n"
            "    return lag(close, -1)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_signal.py"
            p.write_text(code, encoding="utf-8")
            res = _run_cli("check", str(p))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("W0101", res.stderr)

    def test_check_file_that_calls_sys_exit_is_a_failed_check(self):
        code = (
            "import sys\n"
            "sys.exit(0)\n"
            "from weir import signal, Price, lag\n"
            "@signal\n"
            "def never_checked(close: Price) -> Price:\n"
            "    return lag(close, -1)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exits_early.py"
            p.write_text(code, encoding="utf-8")
            res = _run_cli("check", str(p))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("sys.exit(0)", res.stderr)

    def test_check_help_warns_that_it_runs_the_file(self):
        res = _run_cli("check", "--help")
        self.assertEqual(res.returncode, 0)
        self.assertIn("RUNS the file's top-level", " ".join(res.stdout.split()))

    def test_check_missing_file_exits_nonzero(self):
        rc = main(["check", "does_not_exist_12345.py"])
        self.assertNotEqual(rc, 0)


LAGS = """from weir import signal, Price, lag
from {helper} import n
@signal
def s(close: Price) -> Price:
    return lag(close, n)
"""


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name, text) -> str:
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return str(p)


class SeveralFiles(Files):
    """Each file is checked as it is alone, whatever the files before it imported or did."""

    def pair(self, helper="params", at="params.py", files=("sig.py", "sig.py")):
        """``a``'s helper gives a lag of 1, and ``b``'s a lag of -1, which reads the future."""
        self.write(f"a/{at}", "n = 1\n")
        self.write(f"b/{at}", "n = -1\n")
        return [self.write(f"{d}/{f}", LAGS.format(helper=helper)) for d, f in zip("ab", files)]

    def test_helpers_of_one_name(self):
        for helper, at in (("params", "params.py"), ("lib.params", "lib/params.py"), ("pkg", "pkg/__init__.py")):
            for files in (("sig.py", "sig.py"), ("one.py", "two.py")):
                with self.subTest(helper=helper, files=files):
                    a, b = self.pair(helper, at, files)
                    self.assertEqual(_run_cli("check", a).returncode, 0)
                    for order in ((a, b), (b, a), (a, b, a, b)):
                        res = _run_cli("check", *order)
                        self.assertEqual(res.returncode, 1, res.stderr)
                        self.assertEqual(res.stderr.count("error[W0101]"), order.count(b))
                        self.assertNotIn(str(Path(a)), res.stderr)
                    self.assertEqual(_run_cli("check", a, a).returncode, 0)

    def test_errors_in_one_file_leave_the_others(self):
        _, bad = self.pair()
        good = self.write("c/sig.py", LAGS.format(helper="params"))
        self.write("c/params.py", "n = 2\n")
        broken = self.write("d/sig.py", "import nothing_of_this_name\n")
        leaves = self.write("e/sig.py", "import os\nos._exit(0)\n")
        res = _run_cli("check", broken, bad, leaves, str(self.tmp / "gone.py"), good)
        self.assertEqual(res.returncode, 1)
        for text in ("error importing", "W0101", "ended the process that checked it (exit code 0)", "file not found"):
            self.assertEqual(res.stderr.count(text), 1, res.stderr)
        self.assertEqual(_run_cli("check", good, leaves).returncode, 1)
        alone = _run_cli("check", leaves)
        self.assertEqual(alone.returncode, 1)
        self.assertIn("ended the process that checked it (exit code 0)", alone.stderr)

    @unittest.skipUnless(hasattr(os, "fork"), "needs a fork")
    def test_a_file_that_forks_passes(self):
        a = self.write("sig.py", "import os\npid = os.fork()\nif not pid:\n    os._exit(0)\nos.waitpid(pid, 0)\n")
        for files in ((a,), (a, a)):
            res = _run_cli("check", *files)
            self.assertEqual((res.returncode, res.stderr), (0, ""))

    def test_more_files_than_a_command_line_holds(self):
        """A file's own process is given its own name only."""
        import weir.__main__ as command
        a = self.write("sig.py", "import sys\nprint(len(sys.argv))\n")
        gone = [str(self.tmp / ("x" * 200 + f"{i}.py")) for i in range(1000)]
        with mock.patch.object(sys, "argv", ["weir", "check", a, *gone]):
            self.assertGreater(len("".join(sys.argv)), 128 * 1024)
            self.assertTrue(command._check_apart(a))

    @unittest.skipUnless(os.name == "posix", "signals")
    def test_a_request_to_end_reaches_the_file(self):
        note = self.tmp / "pid"
        body = f"import os, signal, time\n{{}}\nopen({str(note)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
        quick = self.write("quick.py", body.format(""))
        deaf = self.write("deaf.py", body.format("signal.signal(signal.SIGTERM, signal.SIG_IGN)"))
        env = {**os.environ, "PYTHONPATH": _PYTHON_DIR}
        for number, slow in ((signal.SIGTERM, quick), (signal.SIGHUP, quick), (signal.SIGTERM, deaf), (signal.SIGINT, quick)):
            with self.subTest(number=number, file=slow):
                note.unlink(missing_ok=True)
                p = subprocess.Popen([sys.executable, "-m", "weir", "check", slow, slow], env=env, stderr=subprocess.DEVNULL)
                end = time.monotonic() + 30
                while not (note.exists() and note.read_text()) and time.monotonic() < end:
                    time.sleep(0.02)
                p.send_signal(number)
                self.assertNotEqual(p.wait(30), 0)
                if number != signal.SIGINT:
                    self.assertEqual(p.returncode, -number)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(note.read_text()), 0)

    def test_what_a_file_changes_stays_its_own(self):
        a = self.write("a/sig.py", "import os, sys, weir\nweir.lag = None\nos.chdir('/')\nsys.path.clear()\nprint('first')\n")
        b = self.write("b/sig.py", "import weir\nassert weir.lag is not None\nimport helper\nprint('second')\n")
        self.write("b/helper.py", "")
        res = _run_cli("check", a, b)
        self.assertEqual((res.returncode, res.stdout.split()), (0, ["first", "second"]), res.stderr)

    def test_called_from_python_with_its_output_taken(self):
        import contextlib
        import io
        files = self.pair()
        for order in (files, files[1:]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["check", *order]), 1)
            self.assertEqual(err.getvalue().count("error[W0101]"), 1)
            self.assertNotIn("\r", err.getvalue())  # Windows ends a process's lines with one

    def test_its_own_helper_before_one_on_the_path(self):
        """As ``python FILE`` finds it, also when the file's folder is on the path already, further down."""
        _, b = self.pair()
        env = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = os.pathsep.join([str(self.tmp / "a"), str(self.tmp / "b")])
        try:
            self.assertEqual(_run_cli("check", b).returncode, 1)
        finally:
            if env is None:
                del os.environ["PYTHONPATH"]
            else:
                os.environ["PYTHONPATH"] = env

    def test_a_dataclass_with_postponed_annotations(self):
        a = self.write("a.py", "from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\n"
                               "class C:\n    x: int = 1\n")
        res = _run_cli("check", a)
        self.assertEqual(res.returncode, 0, res.stderr)


STRATEGY = """from weir import Orders, Price, strategy
from {helper} import n
@strategy(capital=n)
def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)
"""


class LoadedByOneProgram(Files):
    """``weir.run`` takes a strategy from its file, as `replay(run_dir)` does: two in one program."""

    def test_helpers_of_one_name(self):
        from weir.run.program import load
        for helper, at in (("params_x", "params_x.py"), ("lib_x.params", "lib_x/params.py"), ("pkg_x", "pkg_x/__init__.py")):
            a, b = (self.write(f"{d}/sig.py", STRATEGY.format(helper=helper)) for d in "ab")
            for d, n in (("a", 1000), ("b", 2000)):
                self.write(f"{d}/{at}", f"n = {n}\n")
            for file, want in ((a, 1000), (b, 2000), (a, 1000)):
                self.assertEqual(load(file)[0].capital, want, (helper, file))
            self.write(f"a/{at}", "n = 33000\n")   # changed since: another length, so that no cached bytecode is used
            self.assertEqual(load(a)[0].capital, 33000)

    def test_from_several_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        from weir.run.program import load
        files = {}
        for d, n in (("a", 1000), ("b", 2000), ("c", 3000)):
            files[self.write(f"{d}/sig.py", STRATEGY.format(helper="params_x"))] = n
            self.write(f"{d}/params_x.py", f"import time\ntime.sleep(0.001)\nn = {n}\n")
        before = list(sys.path)
        with ThreadPoolExecutor(6) as pool:
            for same in (1, 3):
                todo = list(files)[:same] * (60 // same)
                self.assertEqual([p.capital for p, _, _ in pool.map(load, todo)], [files[f] for f in todo])
        self.assertEqual(sys.path, before)

    def test_a_strategy_whose_file_loads_another(self):
        from weir.run.program import load
        b = self.write("b/sig.py", STRATEGY.format(helper="params_x"))
        self.write("b/params_x.py", "n = 2000\n")
        self.write("a/params_x.py", "n = 1000\n")
        a = self.write("a/sig.py", f"import params_x\nfrom weir.run.program import load\nother = load({b!r})[0]\n"
                                   "import params_x as again\nassert again is params_x\n" + STRATEGY.format(helper="params_x"))
        got, _, _ = load(a + ":s")
        self.assertEqual((got.capital, got.fn.__globals__["other"].capital), (1000, 2000))

    def test_the_programs_own_modules_stay(self):
        import types
        from weir.run.program import load
        a = self.write("a/sig.py", STRATEGY.format(helper="params_x"))
        self.write("a/params_x.py", "n = 1000\n")
        self.write("mine/params_x.py", "n = 5\n")
        sys.path.insert(0, str(self.tmp / "mine"))
        self.addCleanup(sys.path.remove, str(self.tmp / "mine"))
        self.addCleanup(sys.modules.pop, "params_x", None)
        sys.modules.pop("params_x", None)   # another test's strategy may have brought one
        import params_x
        self.assertIsInstance(params_x, types.ModuleType)
        numpy = sys.modules["numpy"]
        self.assertEqual(load(a)[0].capital, 1000)
        self.assertIs(sys.modules["params_x"], params_x)
        self.assertIs(sys.modules["numpy"], numpy)


if __name__ == "__main__":
    unittest.main()
