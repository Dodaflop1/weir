"""``weir run`` and ``weir replay``, thin over the library (design 0034, §4.1).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import sys

from ..diagnostics import WeirError

BAD_ARGUMENT = 4
PROVISIONAL = "Provisional: this command may change in a 1.x feature release. So may the files a run writes."
EXIT_CODES = ("Exit codes: 0 done; 2 the backtest of the bars differs from the run (a Weir bug, or edited files); "
              "3 the bars can't be used; 4 a bad argument, or a strategy file that can't be loaded; 5 refused (another "
              "program, or a directory that already "
              "holds a run); 6 another process is writing the run; 8 the run's files can't be written.")


def add_parsers(sub) -> None:
    run = sub.add_parser(
        "run", help="Run a strategy on paper, on replayed bars.",
        description=("Feed a file's bars to a strategy or a portfolio one closed bar at a time, fill its orders as its "
                     "backtest does, and keep a record in a new directory. Each day of the record is checked against "
                     "the backtest of the bars. FILE.py is imported, so its top-level code runs: only run files you "
                     "trust. " + PROVISIONAL), epilog=EXIT_CODES)
    run.add_argument("strategy", metavar="FILE.py[:NAME]", help="The strategy; NAME when the file has several.")
    run.add_argument("--paper", action="store_true", help="Fill on paper. The default, and the only broker so far.")
    run.add_argument("--bars", required=True, metavar="CSV", help="The bars to replay: a time column, a column per "
                     "input, and `instrument` when there are several.")
    run.add_argument("--run", required=True, metavar="DIR", help="The run's directory, a new one.")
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
    from .program import load
    program, *source = load(args.strategy)
    universe = None if args.universe is None else [x.strip() for x in args.universe.split(",") if x.strip()]
    run = Runner(program, bars=CsvBars(args.bars, tz=args.tz), run_dir=args.run, bar=args.bar, universe=universe,
                 deadline=args.deadline, engine=args.engine, instrument=args.instrument, source=source).until_end()
    equity = run.equity
    print(f"{program.name}: {len(equity)} steps, {len(run.ledger)} closed trades"
          + (f", equity {equity.iloc[-1]:,.2f}" if len(equity) else ""))
    print(f"the backtest of the recorded bars reproduces the run bit for bit; the record is in {args.run}")
    return 0


def _replay(args) -> int:
    from . import compare, replay
    from .program import load
    program = load(args.strategy)[0] if args.strategy else None
    print(replay(args.run, program, engine=args.engine))
    if args.against:
        print(compare(args.run, args.against))
    return 0
