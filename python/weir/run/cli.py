"""``weir run``, ``weir replay`` and ``weir halt``, thin over the library (design 0034, §4.1).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys

from ..diagnostics import WeirError

BAD_ARGUMENT, INTERRUPTED = 4, 130
PROVISIONAL = "Provisional: this command may change in a 1.x feature release. So may the files a run writes."
EXIT_CODES = ("Exit codes: 0 done; 2 the backtest of the bars differs from the run (a Weir bug, or trades.csv, fills.csv or "
              "an unfinished day's steps or outputs edited by hand); 3 the bars can't be used, or a finished day's files "
              "were changed; 4 a bad argument, or a strategy file that can't be loaded; 5 refused (something a run "
              "doesn't support, another program or other settings than the run's, or a bar the strategy refused); 6 "
              "another process is writing the run; 7 halted by a limit or the operator; 8 the run's files can't be "
              "written; 130 stopped at once by a second Ctrl-C.")


def add_parsers(sub) -> None:
    run = sub.add_parser(
        "run", help="Run a strategy on paper, on replayed bars or a live feed.",
        description=("Feed bars, from a file or as they are written, to a strategy or a portfolio one closed bar at a "
                     "time, fill its orders as its backtest does, and keep a record in a directory. Each day of the "
                     "record is checked against the backtest of the bars. The same command again continues the run, "
                     "however it ended: the bars it has are skipped. FILE.py is imported, so its top-level code runs: "
                     "only run files you trust. " + PROVISIONAL), epilog=EXIT_CODES)
    run.add_argument("strategy", nargs="?", metavar="FILE.py[:NAME] | DIR", help="The strategy; NAME when the file "
                     "has several. Or the directory of a run to continue, with its own strategy and settings.")
    run.add_argument("--config", metavar="FILE", help="A TOML file with the run's settings. An option given here wins "
                     "over the file.")
    run.add_argument("--paper", action="store_true", help="Fill on paper. The default, and the only broker so far.")
    run.add_argument("--bars", metavar="CSV", help="The bars to replay: a time column, a column per "
                     "input, and `instrument` when there are several (default when continuing DIR: the run's file). "
                     "follow:PATH follows a file or a directory that another program adds bars to, in real time, and "
                     "follow:- standard input.")
    run.add_argument("--format", choices=("csv", "jsonl"), help="The format of a feed, if its file's name doesn't say "
                     "(default: jsonl for .jsonl and .ndjson, else csv).")
    run.add_argument("--until-end", action="store_true", help="On a feed: take the bars it has now, then exit. The "
                     "default for a file. Without it a feed is followed until Ctrl-C.")
    run.add_argument("--run", metavar="DIR", help="The run's directory: a new one, or a run to continue.")
    run.add_argument("--skip-refused", action="store_true", help="Continue a run that stopped at a bar the strategy "
                     "refused, without that bar.")
    run.add_argument("--clear-halt", action="store_true", help="Continue a run that a limit or `weir halt` halted.")
    run.add_argument("--bar", metavar="LENGTH", help="The bars' length, e.g. 1min or 1D.")
    run.add_argument("--calendar", metavar="NAME", help="The market's calendar: 24/7, FX, or an exchange such as XNYS. "
                     "With it, missing bars are reported, and a bar outside its hours stops the run.")
    run.add_argument("--universe", metavar="A,B,...", help="The instruments to run (default: all in the file).")
    run.add_argument("--instrument", metavar="NAME", help="The market of bars that don't name theirs. It is part of "
                     "every order's id (default: the strategy's name).")
    run.add_argument("--tz", metavar="ZONE", help="The time zone of times that name none, and of daily bars, e.g. "
                     "America/New_York (default: UTC).")
    run.add_argument("--warmup", metavar="CSV", help="Earlier bars to run the strategy on before the run begins. Its "
                     "trades in them aren't in the run's ledger.")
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
    halt = sub.add_parser(
        "halt", help="Halt a run, from any process on its computer.",
        description=("Ask the run to halt: nothing more is sent, and it stays halted until `weir run DIR --clear-halt`. If "
                     "it doesn't answer within 10 seconds its process is stopped, and this command halts it instead. "
                     + PROVISIONAL), epilog=EXIT_CODES)
    halt.add_argument("run", metavar="DIR", help="The run's directory.")
    halt.add_argument("--flatten", action="store_true", help="Also cancel every order and close every position at the "
                      "broker. A paper run has none.")
    for p in (run, replay, halt):
        exits_with_4(p)


def exits_with_4(parser) -> None:
    """A wrong command line's exit code: argparse's is 2, which here means a run that doesn't replay."""
    parser.error = lambda message: (parser.print_usage(sys.stderr),
                                    parser.exit(BAD_ARGUMENT, f"{parser.prog}: error: {message}\n"))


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
    except _Early:
        print("stopped before the first new bar; the next start begins here again", file=sys.stderr)
        return 0
    except KeyboardInterrupt:  # a second Ctrl-C
        print("weir: stopped at once; the next start puts the record right", file=sys.stderr)
        return INTERRUPTED


def cmd_run(args) -> int:
    with _stopped_by_signals() as stopping:
        return _guarded(lambda args: _run(args, stopping), args)


def cmd_halt(args) -> int:
    return _guarded(_halt, args)


def cmd_replay(args) -> int:
    return _guarded(_replay, args)


def _run(args, stopping) -> int:
    from . import Limits, Runner
    from .errors import Refused
    from .journal import begun, read_manifest
    from .program import load, recorded
    given = _with_config(args)
    run_dir, bars, manifest = args.run, args.bars, None
    if args.strategy is None:
        raise ValueError("say what to run: `weir run FILE.py --bars BARS --run DIR`, or `weir run --config FILE`")
    if os.path.isdir(args.strategy):
        if run_dir is not None:
            raise ValueError("give the run to continue once: `weir run DIR`, without `--run`")
        run_dir = args.strategy
        manifest = read_manifest(run_dir)
        if not begun(run_dir):  # what it was started with may not all be there
            raise Refused(f"no run has begun in {run_dir}: it was stopped before its first bar or in its "
                          "warm-up. Give the whole command again, `weir run FILE.py --bars BARS --run DIR` and its other "
                          "options")
        program, *source = recorded(run_dir, manifest)
        if bars is None:
            bars = manifest["bars"].get("path")
            if bars is None:
                raise ValueError("this run's bars didn't come from a file: say where they are now, with `--bars`")
            if bars != "-":
                bars = os.path.normpath(os.path.join(run_dir, bars))
            if manifest["bars"]["source"] == "follow":
                bars = f"follow:{bars}"
    elif bars is None or run_dir is None:
        raise ValueError("`weir run FILE.py` needs `--bars` and `--run`")
    else:
        program, *source = load(args.strategy)
    if stopping.asked:  # Python drops what a signal raises inside some callbacks, such as an import's
        raise _Early
    universe = args.universe
    if isinstance(universe, str):
        universe = [x.strip() for x in universe.split(",") if x.strip()]
    if manifest is None and os.path.isfile(os.path.join(run_dir, "run.toml")) and begun(run_dir):
        manifest = read_manifest(run_dir)
    limits = {k: given[k] for k in ("max_order", "max_order_notional", "max_loss", "max_session_loss", "dead_man")
              if k in given}
    run = Runner(program, bars=_source(bars, args, manifest, given.get("time")), run_dir=run_dir, bar=args.bar,
                 universe=universe, deadline=args.deadline, engine=args.engine, instrument=args.instrument,
                 source=source, skip_refused=args.skip_refused, calendar=args.calendar,
                 warmup=args.warmup, clock_tolerance=given.get("clock_tolerance"),
                 limits=Limits(**limits) if limits else None, clear_halt=args.clear_halt)
    stopping.append(run)
    if stopping.asked:  # dropped the same way while the run was made
        told = len(run.left_out)
        run.close()
        _say(run.left_out[told:])
        raise _Early
    before = run.equity
    print(_start_line(run, before), flush=True)  # a mistyped directory shows at once
    unset = [] if run.limits is None else run.limits._missing()
    if unset:
        print(f"no limit is set for {', '.join(unset)}", file=sys.stderr)
    for what in run.left_out:
        print(f"left out: {what}")
    told = len(run.left_out)
    try:
        run.until_end() if args.until_end else run.forever()
    finally:
        _say(run.left_out[told:])
    equity = run.equity
    print(f"{program.name}: {len(equity)} steps" + (f" ({len(equity) - len(before)} new)" if run.continued else "")
          + f", {len(run.ledger)} closed trades"
          + (f", equity {equity.iloc[-1]:,.2f}" if len(equity) else "")
          + (f" ({equity.iloc[-1] - run.start_equity:+,.2f} since the warm-up)" if len(equity) and run.warmed_up
             else ""))
    if run.unfinished is not None:
        t, waiting = run.unfinished
        print(f"left open: the step at {t:%Y-%m-%d %H:%M:%S} UTC, which has no bar of {', '.join(waiting)} yet. The "
              "next start takes it up again")
    print(f"the backtest of the recorded bars reproduces the run bit for bit; the record is in {run_dir}")
    return 0


def _say(lost) -> None:
    """What a stop found that no later start can read."""
    for what in lost:
        print(f"weir: {what}", file=sys.stderr)


def _with_config(args) -> dict:
    """Fill the options that weren't given from ``--config``'s file, and return all that the file has."""
    if args.config is None:
        return {}
    from . import config
    given = config.read(args.config)
    if args.bars is not None:  # other bars: the file's format may not be theirs
        given.pop("format", None)
    for name, value in given.items():
        if getattr(args, name, None) in (None, False):
            setattr(args, name, value)
    return given


def _source(bars, args, manifest, time):
    """The source ``--bars`` names. A continued run's time zone and format are its own unless they are given."""
    from . import CsvBars, FollowBars
    was = {} if manifest is None else manifest["bars"]
    tz = was.get("tz") if args.tz is None else args.tz
    time = was.get("time") if time is None else time
    if bars.startswith("follow:"):
        return FollowBars(bars[len("follow:"):], tz=tz, time=time, format=args.format or was.get("format"))
    if args.format is not None:
        raise ValueError("`--format` is for a feed: `--bars follow:PATH`")
    return CsvBars(bars, tz=tz, time=time)


class _Stopping(list):
    """The run, once there is one, and whether a stop was asked for."""
    asked = False


class _Early(BaseException):
    """Asked to stop before the run took its first new bar."""


@contextlib.contextmanager
def _stopped_by_signals():
    """Ctrl-C, or the system's request to end, stops the run after the step in hand. A second one ends it at once.
    Yields a list for the run, once there is one: until then, while it reads its record or warms up, the first ends it
    at once too, and nothing is lost."""
    before, run = {}, _Stopping()

    def stop(number, frame):
        restore()
        run.asked = True
        if not run:
            raise _Early
        print("stopping after the step in hand", file=sys.stderr, flush=True)
        run[0].stop()

    def restore():
        while before:
            signal.signal(*before.popitem())
    try:
        for s in (signal.SIGINT, signal.SIGTERM):
            before[s] = signal.signal(s, stop)
    except ValueError:  # not in the main thread: whoever runs this there stops it
        restore()
    try:
        yield run
    finally:
        restore()


def _start_line(run, equity) -> str:
    """Whether the run is new or continued, and where it stands."""
    if not run.continued:
        line = f"new run of {run.strategy.name} in {run.run_dir}"
        if run.warmed_up:
            line += f", after a warm-up of {run.warmed_up} steps: equity {run.start_equity:,.2f}"
        return line
    line = f"continuing the run of {run.strategy.name} in {run.run_dir}: "
    if not len(equity):
        return line + "no steps so far"
    return line + (f"{len(equity)} steps so far, the last bar at {equity.index[-1]:%Y-%m-%d %H:%M:%S} UTC, "
                   f"{len(run.ledger)} closed trades, equity {equity.iloc[-1]:,.2f}")


def _halt(args) -> int:
    from . import halt
    print(f"halted: {halt(args.run, flatten=args.flatten)}")
    return 0


def _replay(args) -> int:
    from . import compare, replay
    from .program import load
    if not os.path.isdir(args.run):
        raise ValueError(f"there is no run directory {args.run}")
    program = load(args.strategy)[0] if args.strategy else None
    print(replay(args.run, program, engine=args.engine))
    if args.against:
        print(compare(args.run, args.against))
    return 0
