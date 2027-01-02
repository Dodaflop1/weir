"""``weir import-pine``, thin over ``pine.translate`` (design 0033, §5.1).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

from .lexer import normal
from .validate import KEPT, record_text

BODY = "# Body: sha256 "
FIRST = "# Imported by `weir import-pine` "
EXIT_CODES = ("Exit codes: 0 translated; 1 refused; 2 translated, but its trades differ from TradingView's; 4 a bad "
              "argument, or a file that can't be read or would be overwritten.")


def add_parser(sub) -> None:
    from ..run.cli import exits_with_4
    p = sub.add_parser(
        "import-pine", help="Translate a Pine Script strategy (v5 or v6) into a Weir one.",
        description=("Read a TradingView strategy written in Pine Script and write the same strategy as a Weir file. What "
                     "can't be translated faithfully is refused, with its line and the reason, and then no file is "
                     "written. The script is never run and nothing is downloaded: copy its source from the script's "
                     "page. Weir is not affiliated with TradingView."), epilog=EXIT_CODES)
    p.add_argument("script", metavar="SCRIPT.pine", help="The script, or - to paste it on standard input.")
    p.add_argument("-o", "--output", metavar="OUT.py", help="The file to write (default: SCRIPT.py beside the script, or "
                   "standard output for -); - for standard output.")
    p.add_argument("--check", action="store_true", help="Report what would be refused and how much translates; write "
                   "nothing.")
    p.add_argument("--partial", action="store_true", help="Write what translates: refused orders are left out, and each "
                   "refused value becomes an input column you supply. The file says it is partial.")
    p.add_argument("--force", action="store_true", help="Overwrite the output even if it was edited by hand.")
    p.add_argument("--map", action="store_true", help="Write the line map to OUT.map.json instead of in comments.")
    p.add_argument("--tick", type=positive, metavar="SIZE", help="The symbol's tick, e.g. 0.25 (slippage in ticks, "
                   "syminfo.mintick).")
    p.add_argument("--point-value", type=positive, metavar="MONEY", help="What one point of one contract is worth, e.g. "
                   "20 for NQ.")
    p.add_argument("--tz", metavar="ZONE", help="The exchange's time zone, e.g. America/New_York (hour, dayofweek).")
    p.add_argument("--bar", metavar="LENGTH", help="The chart's timeframe, e.g. 15min or 1D (higher timeframes).")
    p.add_argument("--calendar", metavar="NAME", help="The market's calendar, for higher timeframes: 24/7, FX, or an "
                   "exchange such as XNYS.")
    p.add_argument("--session", metavar="HH:MM-HH:MM", help="Instead of --calendar, with --tz: the session's hours, e.g. "
                   "09:30-16:00.")
    p.add_argument("--bars", metavar="CHART.csv", help="With --trades: the chart's bars, from TradingView's Export chart "
                   "data, to compare the translation with TradingView's own trades. The files stay on your machine.")
    p.add_argument("--trades", metavar="TRADES.csv", help="With --bars and --tick: the Strategy Tester's list of trades.")
    p.add_argument("--trades-tz", metavar="ZONE", help="The chart's time zone, which the list of trades doesn't name.")
    exits_with_4(p)          # argparse's own code is 2, which here means trades that differ


def positive(text: str) -> float:
    import argparse
    try:
        v = float(text)
    except ValueError:
        v = 0.0
    if not 0.0 < v < float("inf"):
        raise argparse.ArgumentTypeError(f"must be a number above 0, not {text!r}")
    return v


def edited(path: str) -> str | None:
    """Why the file at ``path`` shouldn't be overwritten, or None: it isn't there, or is as the importer wrote it."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = normal(f.read())             # git, or an editor, may have changed the line endings
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as ex:
        return f"can't be read ({ex})"
    head, mark, rest = text.partition(BODY)
    digest, _, body = rest.partition("\n")
    if not text.startswith(FIRST) or not mark:
        return "was not written by import-pine"
    if hashlib.sha256(body.encode()).hexdigest() != digest.strip():
        return "was edited by hand since it was imported"
    return None


def foreign(path: str, kind: str) -> str | None:
    """Why the file beside the output shouldn't be overwritten, or None: it isn't there, or is one that this command
    wrote (``kind`` is "map" or "validation")."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = normal(f.read())
        found = json.loads(text)
        if kind == "map":
            ours = isinstance(found, dict) and text == map_text(found) and all(
                k.isdigit() and isinstance(v, list) and all(isinstance(x, int) for x in v) for k, v in found.items())
        else:
            ours = isinstance(found, dict) and list(found) == list(KEPT) and text == record_text(found)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        ours = False
    return None if ours else "exists, and was not written by import-pine"


def map_text(at: dict) -> str:
    return json.dumps(at, indent=1) + "\n"


def write(path: str, text: str) -> None:
    """Whole or not at all."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".import-pine-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def cmd_import(args) -> int:
    from ..clock import check_timezone
    from .importer import MAX_LENGTH, translate

    for stream in (sys.stdout, sys.stderr):     # a script's character that the console can't show must not end the import
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    def fail(message) -> int:
        print(f"weir: {message}", file=sys.stderr)
        return 4

    if args.trades_tz is not None and (problem := check_timezone(args.trades_tz)):
        return fail(f"--trades-tz: {problem}")
    if (args.bars is None) != (args.trades is None):
        return fail("give --bars and --trades together")
    if args.trades and args.partial:
        return fail("--partial leaves out part of the script: its trades can't be compared with TradingView's")
    address = args.script.lower().startswith(("http://", "https://", "www."))
    if address:
        source, name = args.script, "script.pine"
    else:
        name = "pasted.pine" if args.script == "-" else os.path.basename(args.script)
        try:
            if args.script == "-":
                data = sys.stdin.buffer.read(4 * MAX_LENGTH + 1)
            else:
                with open(args.script, "rb") as f:
                    data = f.read(4 * MAX_LENGTH + 1)       # what a longer script needs to be refused, and no more
            if len(data) > 4 * MAX_LENGTH:
                return fail(f"{args.script} is too long for a script (over {MAX_LENGTH:,} characters)")
            source = data.decode("utf-8")
        except UnicodeDecodeError:
            return fail(f"{args.script} is not UTF-8 text")
        except OSError as ex:
            return fail(f"can't read {args.script}: {ex.strerror}")
    try:
        t = translate(source, name=name, tick=args.tick, point_value=args.point_value, bar=args.bar,
                      calendar=args.calendar, tz=args.tz, session=args.session, partial=args.partial,
                      line_comments=not args.map)
    except ValueError as ex:
        return fail(f"--{ex}")
    print(t.report(None), file=sys.stderr)
    if not t.ok:
        return 1
    source, result = t.source, None
    if args.trades:
        if args.tick is None:
            return missing_tick(fail)
        from .validate import validate, with_header
        try:
            result = validate(t, bars=args.bars, trades=args.trades, tz=args.trades_tz)
        except (OSError, ValueError) as ex:
            return fail(str(ex) if isinstance(ex, ValueError) else f"can't read {ex.filename}: {ex.strerror}")
        print(result.report(), file=sys.stderr)
        source = with_header(source, result)
    done = 0 if result is None or result.ok else 2
    if args.check:
        return done
    out = args.output or ("-" if args.script == "-" else os.path.splitext(args.script)[0] + ".py")
    if out == "-":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", newline="\n")        # the file's own bytes, on Windows too
        sys.stdout.write(source)
        return done
    if not args.force and (why := edited(out)):
        return fail(f"{out} {why}; give another file with -o, or --force to overwrite it")
    stem = os.path.splitext(out)[0]
    for wanted, kind in ((args.map, "map"), (result is not None, "validation")):
        if wanted and not args.force and (why := foreign(f"{stem}.{kind}.json", kind)):
            return fail(f"{stem}.{kind}.json {why}; give another file with -o, or --force to overwrite it")
    try:
        write(out, source)
        if args.map:
            write(f"{stem}.map.json", map_text({str(k): v for k, v in sorted(t.line_map.items())}))
        if result is not None:
            write(f"{stem}.validation.json", result.record())
    except OSError as ex:
        return fail(f"can't write {out}: {ex.strerror}")
    print(f"weir: wrote {out}", file=sys.stderr)
    return done


def missing_tick(fail) -> int:
    from .diagnostics import PineDiagnostic, render_pine
    print(render_pine(PineDiagnostic("P0501", "comparing prices needs the symbol's tick", None, "", [
        "run it again with `--tick`, e.g. `--tick 0.25`"]), [], ""), file=sys.stderr)
    return 1


__all__ = ["add_parser", "cmd_import"]
