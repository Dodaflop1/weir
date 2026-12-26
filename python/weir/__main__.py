"""Command-line interface for Weir: ``python -m weir explain``, ``check``, ``run`` and ``replay``."""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import subprocess
import sys
from pathlib import Path

from .diagnostics import EXPLANATIONS, WeirError, explain_error


def _cmd_explain(code: str) -> int:
    msg = explain_error(code)
    if code.upper() not in EXPLANATIONS:
        print(msg, file=sys.stderr)
        return 1
    print(msg)
    return 0


def _check_file(path: Path) -> bool:
    """Import ``path`` and report any WeirError (or import failure) to stderr."""
    if not path.is_file():
        print(f"weir: file not found: {path}", file=sys.stderr)
        return False

    mod_name = f"_weir_check_{abs(hash(path.resolve()))}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        print(f"weir: cannot load module: {path}", file=sys.stderr)
        return False

    module = importlib.util.module_from_spec(spec)
    parent = str(path.resolve().parent)
    sys.path.insert(0, parent)  # first, as `python FILE` has it: the file's own helpers come before any others
    sys.modules[mod_name] = module  # a dataclass, among others, looks its module up there
    try:
        spec.loader.exec_module(module)
    except WeirError as exc:
        print(str(exc), file=sys.stderr)
        return False
    except SystemExit as exc:
        # A file that exits while being imported never reached its later signals,
        # so treat it as a failed check rather than letting it set our exit code.
        print(f"weir: {path} called sys.exit({exc.code!r}) while being imported; "
              "signals after that point were not checked", file=sys.stderr)
        return False
    except Exception as exc:
        print(f"weir: error importing {path}: {exc}", file=sys.stderr)
        return False
    finally:
        sys.modules.pop(mod_name, None)
        try:
            sys.path.remove(parent)
        except ValueError:
            pass
    return True


_PASSED, _FAILED = 80, 81  # what a file's own process ends with: a file that ends it itself, with 0, hasn't passed
_ONE_FILE = ("import sys; sys.argv, sys.path[:] = eval(sys.argv[1]); from pathlib import Path; "
             "from weir.__main__ import _FAILED, _PASSED, _check_file; "
             "sys.exit(_PASSED if _check_file(Path(sys.argv.pop())) else _FAILED)")


def _check_apart(file: str) -> bool:
    """``_check_file`` in a process of its own. In one process the second file would get the first one's helpers: two
    folders can each have a ``params.py``, and Python imports a name once."""
    def out(stream):
        try:
            stream.flush()
            stream.fileno()
            return stream
        except (AttributeError, OSError, ValueError, io.UnsupportedOperation):  # not a real file: pass it on
            return subprocess.PIPE
    here = repr(([*sys.argv, file], [str(p) for p in sys.path]))
    ran = subprocess.run([sys.executable, *subprocess._args_from_interpreter_flags(), "-c", _ONE_FILE, here],
                         stdout=out(sys.stdout), stderr=out(sys.stderr))
    for stream, text in ((sys.stdout, ran.stdout), (sys.stderr, ran.stderr)):
        if text:
            stream.write(text.decode(errors="replace"))
    if ran.returncode not in (_PASSED, _FAILED):
        print(f"weir: {file} ended the process that checked it (exit code {ran.returncode}); signals after that point "
              "were not checked", file=sys.stderr)
    return ran.returncode == _PASSED


def _cmd_check(files: list[str]) -> int:
    check = _check_apart if len(files) > 1 else lambda f: _check_file(Path(f))
    return 0 if all([check(f) for f in files]) else 1


def build_parser() -> argparse.ArgumentParser:
    invoked = os.path.basename(sys.argv[0]).lower()
    parser = argparse.ArgumentParser(
        prog="weir" if invoked in ("weir", "weir.exe") else "python -m weir",
        description="Weir signal compiler CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_explain = sub.add_parser("explain", help="Print long-form explanation for an error code.")
    p_explain.add_argument("code", help="Error code (e.g. W0101).")

    p_check = sub.add_parser(
        "check",
        help="Import Python file(s) and report signal compile errors.",
        description=(
            "Import each file and report any @signal that fails to compile (exit code 1). "
            "Signals compile when their file is imported, so this RUNS the file's top-level "
            "code, like `python FILE` minus its `if __name__ == \"__main__\"` block: only check "
            "files you trust, and expect any top-level side effects to happen. Within a file, "
            "checking stops at the first signal that fails; that signal's report lists all "
            "of its errors. Several files are each checked in a process of their own, so none "
            "gets what another imported or changed."
        ),
    )
    p_check.add_argument("files", nargs="+", metavar="FILE", help="Python file(s) to check.")

    from .run.cli import add_parsers
    add_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "explain":
        return _cmd_explain(args.code)
    if args.cmd == "check":
        return _cmd_check(args.files)
    if args.cmd in ("run", "replay"):
        from .run import cli
        return (cli.cmd_run if args.cmd == "run" else cli.cmd_replay)(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
