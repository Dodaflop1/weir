"""Command-line interface for Weir: ``python -m weir explain``, ``check``, ``lint``, ``run`` and ``replay``."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from .diagnostics import EXPLANATIONS, WeirError, explain_error


def _cmd_explain(code: str) -> int:
    from . import lint
    if code.upper() in lint.EXPLANATIONS:
        print(lint.EXPLANATIONS[code.upper()])
        return 0
    msg = explain_error(code)
    if code.upper() not in EXPLANATIONS:
        print(msg, file=sys.stderr)
        return 1
    print(msg)
    if code.upper() in lint.TWINS:      # not part of the explanation, so not on stdout
        sys.stdout.flush()
        print(f"see also: {lint.TWINS[code.upper()]}", file=sys.stderr)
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
    added_path = parent not in sys.path
    if added_path:
        sys.path.insert(0, parent)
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
        if added_path:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass
    return True


def _cmd_check(files: list[str]) -> int:
    ok = True
    for f in files:
        if not _check_file(Path(f)):
            ok = False
    return 0 if ok else 1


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
            "of its errors."
        ),
    )
    p_check.add_argument("files", nargs="+", metavar="FILE", help="Python file(s) to check.")

    from . import lint
    lint.add_parser(sub)
    from .run.cli import add_parsers
    add_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "explain":
        return _cmd_explain(args.code)
    if args.cmd == "check":
        return _cmd_check(args.files)
    if args.cmd == "lint":
        from . import lint
        return lint.command(args)
    if args.cmd in ("run", "replay"):
        from .run import cli
        return (cli.cmd_run if args.cmd == "run" else cli.cmd_replay)(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
