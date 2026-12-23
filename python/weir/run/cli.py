"""``weir run`` and ``weir replay``, thin over the library (design 0034, §4.1).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import os
import sys

from ..diagnostics import WeirError

BAD_ARGUMENT = 4
PROVISIONAL = "Provisional: this command may change in a 1.x feature release. So may the files a run writes."
EXIT_CODES = ("Exit codes: 0 done; 2 the backtest of the bars differs from the run (a Weir bug, or edited files); "
              "3 the bars can't be used; 4 a bad argument, or a strategy file that can't be loaded; 5 refused (another "
              "program or other settings than the run's, or a bar the strategy refused); 6 another process is writing "
               "the run; 8 the run's files can't be written.")


def add_parsers(sub) -> None:
    run = sub.add_parser(
        "run", help="Run a strategy on paper, on replayed bars.",
        description=("Feed a file's bars to a strategy or a portfolio one closed bar at a time, fill its orders as its "
                     "backtest does, and keep a record in a directory. Each day of the record is checked against "
                     "the backtest of the bars. The same command again continues the run, however it ended: the bars "
                     "it has are skipped. FILE.py is imported, so its top-level code runs: only run files you "
                     "trust. " + PROVISIONAL), epilog=EXIT_CODES)
    run.add_argument("strategy", metavar="FILE.py[:NAME] | DIR", help="The strategy; NAME when the file has several. "
                     "Or the directory of a run to continue, with its own strategy and settings.")
    run.add_argument("--paper", action="store_true", help="Fill on paper. The default, and the only broker so far.")
    run.add_argument("--bars", metavar="CSV", help="The bars to replay: a time column, a column per "
                     "input, and `instrument` when there are several (default when continuing DIR: the run's file).")
    run.add_argument("--run", metavar="DIR", help="The run's directory: a new one, or a run to continue.")
    run.add_argument("--skip-refused", action="store_true", help="Continue a run that stopped at a bar the strategy "
                     "refused, without that bar.")
    run.add_argument("--bar", metavar="LENGTH", help="The bars' length, e.g. 1min or 1D.")
    run.add_argument("--universe", metavar="A,B,...", help="The instruments to run (default: all in the file).")
    run.add_argument("--instrument", metavar="NAME", help="The market of bars that don't name theirs. It is part of "
                     "every order's id (default: the strategy's name).")
    run.add_argument("--tz", metavar="ZONE", help="The time zone of times that name none, and of daily bars, e.g. "
                     "America/New_York (default: UTC).")
    run.add_argument("--deadline", metavar="TIME", help="Close a cross-section this long after its first bar, e.g. 5s.")
    run.add_argument("--engine", choices=("rust", "python"), help="The engine (default: rust when it is built).")
    replay = sub.add_parser(
        "replay", help="Check a run against the backtest of its bars.",
        description=("Backtest the bars a run recorded and compare every output, order, fill and trade with what the "
                     "run wrote, bit for bit. The strategy's file is imported again, so its top-level code runs. "
                     + PROVISIONAL),
        epilog=EXIT_CODES)
    replay.add_argument("run", metavar="DIR", help="The run's directory.")
    replay.add_argument("--strategy", metavar="FILE.py[:NAME]", help="The strategy, if its file has moved or the run "
                        "was started from Python.")
    replay.add_argument("--engine", choices=("rust", "python"), help="The engine to replay on (default: the run's).")
    replay.add_argument("--against", metavar="CSV", help="Also list the bars that differ from this file's, fetched "
                        "again later. A finding, not a failure.")
    for p in (run, replay):  # argparse exits with 2, which here means a run that doesn't replay
        p.error = lambda message, p=p: (p.print_usage(sys.stderr),
                                        p.exit(BAD_ARGUMENT, f"{p.prog}: error: {message}\n"))


def _guarded(fn, args) -> int:
    from .errors import ParityError, RunError
    for stream in (sys.stdout, sys.stderr):  # a path the console can't show must not fail a run that worked
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    try:
        return fn(args)
    except ParityError as e:
        print(f"weir: THE BACKTEST DIFFERS FROM THE RUN. {e}\nThis is a bug in Weir, unless the run's files were "
              "edited: please report it.", file=sys.stderr)
        return e.code
    except RunError as e:
        print(f"weir: {e}", file=sys.stderr)
        return e.code
    except WeirError as e:  # the strategy's file doesn't compile
        print(str(e), file=sys.stderr)
        return BAD_ARGUMENT
    except (ValueError, TypeError, OSError) as e:
        print(f"weir: {e}", file=sys.stderr)
        return BAD_ARGUMENT


def cmd_run(args) -> int:
    return _guarded(_run, args)


def cmd_replay(args) -> int:
    return _guarded(_replay, args)


def _run(args) -> int:
    from . import CsvBars, Runner
    from .errors import Refused
    from .journal import begun, read_manifest
    from .program import load, recorded
    run_dir, bars = args.run, args.bars
    if os.path.isdir(args.strategy):
        if run_dir is not None:
            raise ValueError("give the run to continue once: `weir run DIR`, without `--run`")
        run_dir = args.strategy
        manifest = read_manifest(run_dir)
        if not begun(run_dir):  # what it was started with may not all be there
            raise Refused(f"no run has begun in {run_dir}: it was stopped before its first bar. Give the whole command "
                          "again, `weir run FILE.py --bars BARS --run DIR` and its other options")
        program, *source = recorded(run_dir, manifest)
        if bars is None:
            bars = manifest["bars"].get("path")
            if bars is None:
                raise ValueError("this run's bars didn't come from a file: say where they are now, with `--bars`")
            bars = os.path.normpath(os.path.join(run_dir, bars))
    elif bars is None or run_dir is None:
        raise ValueError("`weir run FILE.py` needs `--bars` and `--run`")
    else:
        program, *source = load(args.strategy)
    universe = None if args.universe is None else [x.strip() for x in args.universe.split(",") if x.strip()]
    run = Runner(program, bars=bars if args.tz is None else CsvBars(bars, tz=args.tz), run_dir=run_dir, bar=args.bar,
                 universe=universe, deadline=args.deadline, engine=args.engine, instrument=args.instrument,
                 source=source, skip_refused=args.skip_refused)
    before = run.equity
    print(_start_line(run, before), flush=True)  # a mistyped directory shows at once
    for what in run.left_out:
        print(f"left out: {what}")
    equity = run.until_end().equity
    print(f"{program.name}: {len(equity)} steps" + (f" ({len(equity) - len(before)} new)" if run.continued else "")
          + f", {len(run.ledger)} closed trades"
          + (f", equity {equity.iloc[-1]:,.2f}" if len(equity) else ""))
    print(f"the backtest of the recorded bars reproduces the run bit for bit; the record is in {run_dir}")
    return 0


def _start_line(run, equity) -> str:
    """Whether the run is new or continued, and where it stands."""
    if not run.continued:
        return f"new run of {run.strategy.name} in {run.run_dir}"
    line = f"continuing the run of {run.strategy.name} in {run.run_dir}: "
    if not len(equity):
        return line + "no steps so far"
    return line + (f"{len(equity)} steps so far, the last bar at {equity.index[-1]:%Y-%m-%d %H:%M:%S} UTC, "
                   f"{len(run.ledger)} closed trades, equity {equity.iloc[-1]:,.2f}")


def _replay(args) -> int:
    from . import compare, replay
    from .program import load
    program = load(args.strategy)[0] if args.strategy else None
    print(replay(args.run, program, engine=args.engine))
    if args.against:
        print(compare(args.run, args.against))
    return 0
