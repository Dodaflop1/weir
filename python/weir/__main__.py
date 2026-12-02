"""Command-line interface for Weir: ``python -m weir explain`` and ``check``."""

from __future__ import annotations

import argparse
import importlib.util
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
    added_path = parent not in sys.path
    if added_path:
        sys.path.insert(0, parent)
    try:
        spec.loader.exec_module(module)
    except WeirError as exc:
        print(str(exc), file=sys.stderr)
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
    parser = argparse.ArgumentParser(
        prog="python -m weir",
        description="Weir signal compiler CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_explain = sub.add_parser("explain", help="Print long-form explanation for an error code.")
    p_explain.add_argument("code", help="Error code (e.g. W0101).")

    p_check = sub.add_parser("check", help="Import Python file(s) and report signal compile errors.")
    p_check.add_argument("files", nargs="+", metavar="FILE", help="Python file(s) to check.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "explain":
        return _cmd_explain(args.code)
    if args.cmd == "check":
        return _cmd_check(args.files)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
