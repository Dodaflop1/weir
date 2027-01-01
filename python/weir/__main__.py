"""Command-line interface for Weir: ``python -m weir explain``, ``check``, ``lint``, ``run``, ``replay`` and
``import-pine``."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .diagnostics import EXPLANATIONS, WeirError, explain_error


def _cmd_explain(code: str) -> int:
    from . import lint
    if code.upper() in lint.EXPLANATIONS:
        print(lint.EXPLANATIONS[code.upper()])
        return 0
    msg = explain_error(code)
    if code.upper() not in EXPLANATIONS and msg == f"no explanation for {code}":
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
    # its own name only: all of them can be more than a command line holds
    here = repr(([*sys.argv[:1], "check", file, file], [str(p) for p in sys.path]))
    command = [sys.executable, *subprocess._args_from_interpreter_flags(), "-c", _ONE_FILE, here]
    with _ends_with_us() as started:
        child = subprocess.Popen(command, stdout=out(sys.stdout), stderr=out(sys.stderr), text=True, errors="replace")
        started(child)
        try:
            texts = child.communicate()
        except BaseException:  # Ctrl-C
            child.kill()
            child.wait()
            raise
    for stream, text in zip((sys.stdout, sys.stderr), texts):
        if text:
            stream.write(text)
    if child.returncode not in (_PASSED, _FAILED):
        print(_left(file, child.returncode), file=sys.stderr)
    return child.returncode == _PASSED


def _left(file, code) -> str:
    return (f"weir: {file} ended the process that checked it (exit code {code}); signals after that point were not "
            "checked")


@contextlib.contextmanager
def _ends_with_us():
    """While a file's process runs: a request to end this one (SIGTERM, or SIGHUP when the terminal closes) goes to it
    first. Yields what to call with the process once it is started."""
    children, asked, before = [], [], {}

    def end(child, number):
        child.send_signal(number)
        late = threading.Timer(2.0, child.kill)  # it may not listen
        late.daemon = True
        late.start()

    def stop(number, frame):
        asked.append(number)
        for child in children:
            end(child, number)

    def started(child):
        children.append(child)
        if asked:  # while it was started
            end(child, asked[0])
    try:
        for name in ("SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            if number is not None and signal.getsignal(number) == signal.SIG_DFL:  # `nohup` ignores one
                before[number] = signal.signal(number, stop)
    except ValueError:  # not in the main thread
        pass
    try:
        yield started
    finally:
        for number, was in before.items():
            signal.signal(number, was)
        if asked:
            os.kill(os.getpid(), asked[0])


def _check_here(file: str) -> bool:
    """``_check_file``, but a file that ends the process, even with 0, hasn't passed."""
    leave, us = os._exit, os.getpid()

    def _exit(status):
        if os.getpid() == us:  # not in a process the file has forked
            print(_left(file, status), file=sys.stderr, flush=True)
            status = status or 1
        leave(status)
    os._exit = _exit
    try:
        return _check_file(Path(file))
    finally:
        os._exit = leave


def _cmd_check(files: list[str]) -> int:
    check = _check_apart if len(files) > 1 else _check_here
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

    from . import lint
    lint.add_parser(sub)
    from .run.cli import add_parsers, exits_with_4
    add_parsers(sub)
    from .pine.cli import add_parser
    add_parser(sub)
    exits_with_4(parser)  # no command, or a mistyped one: it may have been meant as `run`
    parser.commands = sub.choices
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:  # said by the command's own parser: `run` and `replay` have their own exit code for it
        parser.commands[args.cmd].error(f"unrecognized arguments: {' '.join(unknown)}")
    if args.cmd == "explain":
        return _cmd_explain(args.code)
    if args.cmd == "check":
        return _cmd_check(args.files)
    if args.cmd == "lint":
        from . import lint
        return lint.command(args)
    if args.cmd in ("run", "replay", "halt"):
        from .run import cli
        return {"run": cli.cmd_run, "replay": cli.cmd_replay, "halt": cli.cmd_halt}[args.cmd](args)
    if args.cmd == "import-pine":
        from .pine.cli import cmd_import
        return cmd_import(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
