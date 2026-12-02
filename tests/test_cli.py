"""Tests for the ``python -m weir`` CLI (``explain`` and ``check``)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
