"""Bars that another program writes as they close (design 0034, §4.2): ``FollowBars``.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import queue
import sys
import threading
import time

from .errors import DataError
from .sources import DEFAULTS, MISSING, Bar, CsvBars, exactly

KINDS = {".csv": "csv", ".jsonl": "jsonl", ".ndjson": "jsonl"}
STEP_S = 0.1  # how often a file is looked at
AWAY_S = 5.0  # how long a file may be missing before the run stops
TAIL = 4096   # the bytes looked at again each time, to see that a file is still the same
HELD = 8      # of a directory, the files kept open: the last ones, which are the ones that grow
CAN_HOLD = os.name != "nt"  # Windows doesn't let a file be replaced while another program has it open


def _pause(seconds: float) -> None:
    time.sleep(seconds)


def _now() -> int:
    """The time of day, in µs since the epoch."""
    return time.time_ns() // 1000


class _Lines:
    """One file, or standard input, by whole lines: a line without its end isn't there yet. The file is kept open, so
    that one that is replaced, or removed, can still be read to its end."""

    errors = "strict"  # "replace": a line that isn't UTF-8 text doesn't keep the others from being read

    def __init__(self, path: str, csv: bool):
        self.path, self.csv = path, csv
        self.held = None  # the file read so far, still open
        self.whole = None  # when it was last read to its end: a time before that reading
        self.kept = None  # what a look has got so far, until it is over: an error may cut it short
        self._again()
        self.missing = None  # when it was first not there, on the monotonic clock

    def _again(self) -> None:
        self.at, self.head, self.file, self.began = 0, None, None, False
        self.sha, self.tail = hashlib.sha256(), b""  # of what was read, and its last bytes

    def close(self) -> None:
        if self.held is not None:
            self.held.close()
            self.held = None

    __del__ = close

    def read(self, hold=True) -> list:
        """What was written since the last call, in whole lines: ``[(header, text)]``. ``replaced``: whether
        another file has taken this one's place. The first one's last lines then come first; where they couldn't be
        read, ``since`` is when it was last read to its end. ``hold``: keep the file open."""
        self.replaced, self.since, now = False, None, _now()
        out = self.kept = []
        try:
            f = open(self.path, "rb")
        except FileNotFoundError:  # a file may be away for a moment while another takes its place
            self.missing = time.monotonic() if self.missing is None else self.missing
            out += self.rest()
            self.kept = None
            return out
        self.missing = None
        file = _identity(f)
        try:
            other = self.held is not None and file != self.file
            if other:  # what the first got since the last look; the second may be the same feed written anew, with it
                out += self.rest()
                self.close()
            if not self._same(f):
                if not self.replaced:
                    self.replaced, self.since = True, None if other else self.whole
                self._again()
            self.file = file
            out += self._lines(f)
            self.whole = now
            if hold and CAN_HOLD and self.held is None:
                self.held, f = f, None
            elif not hold:
                self.close()
        finally:
            if f is not None:
                f.close()
        self.kept = None
        return out

    def rest(self) -> list:
        """The lines not read yet of the file kept open, which is no longer at its path. If it was emptied and written
        anew before it went, those are all it has now, and what it had before may be missing: ``replaced`` and
        ``since``, as in ``read``."""
        if self.held is None:
            return []
        if not self._same(self.held):
            self.replaced, self.since = True, self.whole
            self._again()
            self.file = _identity(self.held)
        return self._lines(self.held)

    def _lines(self, f) -> list:
        f.seek(self.at)
        data = f.read()
        data = data[:data.rfind(b"\n") + 1]
        text = _text(data, self.path, self.errors)
        self.at += len(data)
        self.sha.update(data)
        self.tail = (self.tail + data)[-TAIL:]
        return self._headed(text)

    def _headed(self, text) -> list:
        """``text`` with the header it goes with, which is a CSV file's first line."""
        if not text:
            return []
        if not self.began:  # some Windows programs write a byte order mark there
            self.began, text = True, text.removeprefix("\ufeff")
        if self.csv and self.head is None:
            self.head, _, text = text.partition("\n")
            self.head = self.head.rstrip("\r")
        return [(self.head, text)]

    def away(self) -> bool:
        """Whether the file has been gone for longer than it takes to replace one."""
        return self.missing is not None and time.monotonic() - self.missing > AWAY_S

    def _same(self, f) -> bool:
        """Whether the open file is the one read so far, or begins with the same bytes: some programs write the whole
        file anew each time. The next day's file in its place is neither, however long it is."""
        if os.fstat(f.fileno()).st_size < self.at:
            return False
        if self.file == _identity(f):
            f.seek(self.at - len(self.tail))
            return f.read(len(self.tail)) == self.tail
        sha, left = hashlib.sha256(), self.at
        while left:
            data = f.read(min(left, 1 << 20))
            left -= len(data)
            sha.update(data)
        return sha.digest() == self.sha.digest()


class _Input(_Lines):
    """Standard input. A thread reads it, because a read can't be given a time limit; it only passes lines on. It reads
    under Python's own buffer, whose lock a thread still waiting at the program's end would keep: Python then aborts."""

    def __init__(self, stream, csv):
        super().__init__("standard input", csv)
        self.lines: queue.Queue = queue.Queue()
        self.ended = False
        threading.Thread(target=self._pass_on, args=(stream,), daemon=True).start()

    def _pass_on(self, stream) -> None:
        try:
            fd = stream.fileno()
        except OSError:  # not a real file
            fd = None
        rest = b""
        while True:
            try:
                data = stream.read(65536) if fd is None else os.read(fd, 65536)
            except OSError:  # the other end is gone
                break
            if not data:
                break
            whole, end, rest = (rest + data).rpartition(b"\n")
            if end:
                self.lines.put(whole + end)
        self.lines.put(None)  # and a last line cut short isn't a bar

    def wait(self, timeout) -> list:
        """The lines there are, as ``read``; waits up to ``timeout`` seconds (None: as long as it takes) for the first."""
        out = []
        while not self.ended:
            try:
                line = self.lines.get(timeout=timeout) if not out and timeout != 0 else self.lines.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self.ended = True
            else:
                out.append(line)
        return self._headed(_text(b"".join(out), self.path))


def _number(x) -> bool:
    try:
        return x is None or (isinstance(x, str) and x in MISSING) or float(x) is not None
    except (ValueError, TypeError):
        return False


def _time(x) -> bool:
    """Whether ``x`` is a time as most feeds write one: a number, or ISO 8601."""
    try:
        if isinstance(x, str) and not x.strip().isdigit():
            datetime.datetime.fromisoformat(x.strip())
        return x is not None and x == x
    except ValueError:
        return False


def _identity(f) -> tuple:
    about = os.fstat(f.fileno())
    return about.st_dev, about.st_ino


def _text(data: bytes, path, errors="strict") -> str:
    try:
        return data.decode("utf-8", errors)
    except UnicodeDecodeError as e:
        raise DataError(f"{path} isn't UTF-8 text: {e}") from None


class FollowBars:
    """Bars as another program writes them, for a run in real time.

    ``path`` is a file that grows, a directory whose files grow (new ones may come: they are read in the order of their
    names), or ``"-"`` for standard input. Each line is one closed bar, as in ``CsvBars``: CSV with a header line, or
    JSON lines, one object per bar (``.jsonl`` or ``.ndjson``; ``format="jsonl"`` for standard input). A bar arrives
    when the run reads it, so an ``arrived`` column isn't used, and a line is read once its end has been written.

    The feed must have its first line when the run starts. It can't say which instruments will come: if its bars name
    theirs, the run needs ``universe=``. ``time=`` and ``tz=`` are ``CsvBars``'s.

    The attributes ``ended``, ``files``, ``format``, ``grid``, ``instrument``, ``live``, ``name``, ``path``,
    ``replaced``, ``time``, ``time_given``, ``torn``, ``unfinished`` and ``unsure``, and ``given()``, ``poll()`` and
    ``subscribe()``, are private."""

    name, live = "follow", True
    unsure = torn = False  # a line without its end is waited for
    unfinished = ()        # and so is a bar without its own
    grid = None  # the runner's calendar, which says when each bar ends

    def __init__(self, path, *, format: str | None = None, time: str | None = None, tz: str | None = None,
                 _stream=None):
        import pandas as pd
        self._pd = pd
        if format not in (None, "csv", "jsonl"):
            raise ValueError(f"`format` is \"csv\" or \"jsonl\", not {format!r}")
        self.path, self.format, self.time_given, self.tz = os.fspath(path), format, time, tz
        self.files: dict = {}
        self._input = None
        if self.path == "-":
            self._input = _Input(sys.stdin.buffer if _stream is None else _stream, self._kind("-") == "csv")
            self.files["-"] = self._input
        elif not os.path.exists(self.path):
            raise DataError(f"there is no {self.path} to follow: start the program that writes it first")
        self.replaced: list = []  # (file, its ``since``) replaced since the runner last looked
        self._turned = False       # whether bars not used yet may come from a file that is gone: the runner clears it
        self._waiting: list = []  # (file, its header, text) read and not taken yet
        self._inputs = None       # until a run subscribes
        self._read(None)
        first = next((x for x in self._waiting if self._kind(x[0]) == "csv" or x[2].strip()), None)
        if first is None:
            raise DataError(f"{self.path} has nothing in it yet: it needs its first line (a header, or a bar in JSON) "
                            "before a run can follow it")
        self._waiting = [x for x in self._waiting if x[2].strip()]
        columns = self._columns_of(*first)
        self._cols = columns
        self._probe = CsvBars(self._first_frame(columns), time=time, tz=tz)
        self.time = self._probe.time
        self.instrument = [] if "instrument" in columns else None  # not None: the bars name theirs

    @property
    def instruments(self) -> None:
        """Unknown: a feed can't say which will come."""
        return None

    @property
    def ended(self) -> bool:
        """Whether nothing more can come: standard input was closed."""
        return self._input is not None and self._input.ended

    # --- reading ---------------------------------------------------------------------------
    def _kind(self, path) -> str:
        return self.format or KINDS.get(os.path.splitext(path)[1].lower(), "csv")

    def _find(self) -> list:
        """The files there are now. One that has gone is remembered: it may come back."""
        if self._input is not None:
            return ["-"]
        paths = [self.path]
        if os.path.isdir(self.path):
            paths = [os.path.join(self.path, n) for n in sorted(os.listdir(self.path))
                     if os.path.splitext(n)[1].lower() in KINDS]
            self.files.pop(self.path, None)  # from when the directory itself was away
        for p in paths:
            if p not in self.files:
                self.files[p] = _Lines(p, self._kind(p) == "csv")
        return paths

    def _read(self, timeout) -> None:
        there = self._find()
        if self._input is not None:
            self._waiting += [("-", *x) for x in self._input.wait(timeout)]
            return
        for p in sorted(self.files):
            f = self.files[p]
            if p in there or f.held is not None:
                self._waiting += [(p, *x) for x in f.read(p in there[-HELD:] or p not in there)]
                if f.replaced:
                    self.replaced.append((p, f.since))
                    self._turned = True
                if f.away():
                    if self.path == p:
                        raise DataError(f"{p} was taken away while the run followed it")
                    f.close()  # an old day of a directory may be tidied away
                    self._turned = True

    def _unused(self, left) -> tuple:
        """At a stop: of the bars the run has read and not used, ``left`` and those a look has read that it didn't
        finish, and those it hasn't read yet of a file that another has replaced, the ones that no file there now has.
        A run that goes on reads only those files, so it can't come to them. A file replaced since the last look, whose
        last lines can't be read any more, is put in ``replaced``. Also whether that is all of them: False when too
        many lines can't be judged, and then none is named that a file may still have."""
        if self._input is not None or self._inputs is None:
            return [], True
        gone, texts = self._turned, list(self._waiting)
        for p, f in self.files.items():
            texts += [(p, *x) for x in f.kept or ()]
            if f.kept is not None and f.replaced:
                self.replaced.append((p, f.since))
                gone = True
            try:
                now = open(p, "rb")
            except OSError:
                now = None
            try:
                if now is not None and f._same(now):
                    continue
                other = now is None or _identity(now) != f.file
            finally:
                if now is not None:
                    now.close()
            gone = True
            if f.held is not None and other:
                f.replaced, f.errors = False, "replace"
                texts += [(p, *x) for x in f.rest()]
                if f.replaced:
                    self.replaced.append((p, f.since))
            elif f.whole is not None and now is not None:
                self.replaced.append((p, f.whole))
        if not gone:
            return [], True
        left, sure = list(left), True
        for x in texts:
            bars, judged = self._good(*x)
            left, sure = left + bars, sure and judged
        if not left:
            return [], sure
        have = set()
        for p in self._find():
            now = _Lines(p, self._kind(p) == "csv")
            now.errors = "replace"
            try:
                texts = now.read(hold=False)
            except OSError:
                continue
            for x in texts:
                bars, judged = self._good(p, *x, given=True)
                have.update((b.instrument, b.t_us) for b in bars)
                if not judged:
                    return [], False
        return [b for b in left if (b.instrument, b.t_us) not in have], sure

    def _good(self, path, head, text, given=False) -> tuple:
        """The bars of the lines that can be read, whatever is wrong with the others, and whether every line could be
        judged. ``given``: a line whose only fault is a number counts too, since only which bars there are is asked."""
        try:
            return self._bars(path, head, text), True
        except (DataError, ValueError):
            pass
        lines, sure = self._sound(path, head, text, given)
        bars, parts, failed = [], [lines], 0
        while parts:
            part = parts.pop()
            try:
                bars += self._bars(path, head, "\n".join(part) + "\n") if part else []
            except (DataError, ValueError):
                failed += 1
                if failed >= 100:  # another kind of file, or lines that don't go together
                    return bars, False
                if len(part) > 1:
                    half = len(part) // 2
                    parts += [part[half:], part[:half]]
        return bars, sure

    def _sound(self, path, head, text, given) -> tuple:
        """``text``'s lines without those that are certainly no bar, each looked at by itself, and whether all could
        be. A line at a time through pandas would take minutes for a long file."""
        times, slow = {self.time, *(c for c, is_time in self._inputs if is_time)}, 2000
        numbers = [c for c, _ in self._inputs if c not in times]
        table = self._kind(path) == "csv"
        names = list(self._pd.read_csv(io.StringIO(head + "\n"), nrows=0).columns) if table else ()
        lines, sure = [], True
        for line in text.split("\n"):
            if not line.strip():
                continue
            try:
                if table:
                    cells = next(csv.reader([line.rstrip("\r")])) if '"' in line else line.rstrip("\r").split(",")
                    row = dict(zip(names, cells)) if len(cells) == len(names) else {}
                else:
                    row = json.loads(line.lstrip("\x1e"))
                if any(c not in row and c not in DEFAULTS for c in (*times, *numbers)):
                    continue
            except (ValueError, TypeError, csv.Error):
                continue
            wrong = [c for c in numbers if c in row and not _number(row[c])]
            if wrong and not given:
                continue
            quick = [_time(row[c]) for c in times]
            if not all(quick):
                slow -= 1
                if slow < 0:
                    sure = False
                    continue
                if not all(self._timestamp(row[c]) for c in times):
                    continue
            if wrong:
                row.update(dict.fromkeys(wrong, "" if table else None))
                if table:
                    out = io.StringIO()
                    csv.writer(out, lineterminator="").writerow(row.values())
                line = out.getvalue() if table else json.dumps(row)
            lines.append(line)
        return lines, sure

    def _timestamp(self, x) -> bool:
        try:
            return self._pd.Timestamp(x) is not self._pd.NaT
        except (ValueError, TypeError, OverflowError):
            return False

    def _columns_of(self, path, head, text) -> list:
        if self._kind(path) == "csv":
            return list(self._pd.read_csv(io.StringIO(head + "\n"), nrows=0).columns)
        return list(self._rows(path, text.lstrip().partition("\n")[0])[0])

    def _first_frame(self, columns):
        """A frame of no bars with the feed's columns, which ``CsvBars`` checks the names of."""
        frame = self._pd.DataFrame({c: self._pd.Series(dtype="float64") for c in columns if c != "arrived"})
        return frame.astype({"instrument": object}) if "instrument" in columns else frame

    def _rows(self, path, text) -> list:
        rows = []
        for line in text.split("\n"):  # not splitlines(): U+2028 ends no line
            if not line.strip():
                continue
            try:
                row = json.loads(line.lstrip("\x1e"))  # RFC 7464 starts each line with one
            except ValueError as e:
                raise DataError(f"{path} has a line that isn't JSON ({e}): {line[:80]!r}") from None
            if not isinstance(row, dict):
                raise DataError(f"{path}: each line is one bar, an object such as {{\"t\": ..., \"close\": ...}}, not "
                                f"{line[:80]!r}")
            rows.append(row)
        return rows

    def _frame(self, path, head, text):
        """The bars of some lines, as ``CsvBars`` reads a file's."""
        pd = self._pd
        if self._kind(path) == "jsonl":
            rows = self._rows(path, text)
            if not rows:
                return None
            needed = [c for c, _ in self._inputs] + [self.time] + ["instrument"] * (self.instrument is not None)
            for r in rows:
                for c in needed:
                    if c not in r:
                        if c not in DEFAULTS:
                            raise DataError(f"{path} has a bar without `{c}`: {json.dumps(r)[:120]}. Write a price "
                                            "that is missing as null")
                        r[c] = DEFAULTS[c]
            frame = pd.DataFrame(rows, columns=list(dict.fromkeys(c for r in rows for c in r)))
            for c in frame.columns:
                if c != "instrument" and frame[c].isna().any() and frame[c].dtype == object:
                    frame[c] = frame[c].astype("float64") if frame[c].dropna().map(
                        lambda v: isinstance(v, (int, float))).all() else frame[c]
        else:
            head += "\n"
            if not text.strip():
                return None
            names = pd.read_csv(io.StringIO(head), nrows=0).columns
            wrong = next((x for x in text.split("\n") if x.strip() and '"' not in x and x.count(",") != head.count(",")
                          ), None) if '"' not in head else None
            if wrong is not None:
                raise DataError(f"{path} has a line with {wrong.count(',') + 1} cells, and {head.count(',') + 1} "
                                f"columns: {wrong[:80]!r}")
            try:
                frame = pd.read_csv(io.StringIO(head + text), **exactly(pd), keep_default_na=False,
                                    na_values={c: MISSING for c in names if c != "instrument"},
                                    dtype={"instrument": str} if "instrument" in names else None)
            except ValueError as e:
                raise DataError(f"{path} can't be read as CSV: {e}") from None
        return frame.drop(columns="arrived", errors="ignore")

    # --- what a runner asks ------------------------------------------------------------------
    def given(self, inputs) -> list:
        return self._probe.given(inputs)

    def subscribe(self, inputs, instruments=None, bar_us: int = 0, name: str | None = None,
                  now=None) -> None:
        if self._inputs is not None:  # another run on this same object: from the beginning, as a new object would
            if self._input is not None:
                raise ValueError("standard input can't be read a second time: each run needs a `FollowBars` of its own")
            self.files, self._waiting = {}, []
        types = dict(inputs)
        self._inputs = [(c, types[c].is_time) for c in self.given(inputs)]
        self._wanted, self._bar_us, self._name = None if instruments is None else set(instruments), bar_us, name

    def poll(self, timeout: float = 0.0) -> list:
        """The bars written since the last call, in the order they were written; waits up to ``timeout`` seconds for
        one. ``arrived_us`` is the runner's to say."""
        end = time.monotonic() + timeout
        while True:
            if not self._waiting and not self.ended:
                self._read(timeout)
            bars = []
            for x in self._waiting:
                bars += self._bars(*x)
            self._waiting = []
            if bars or self.ended or self._input is not None or time.monotonic() >= end:
                return bars
            _pause(min(STEP_S, max(0.0, end - time.monotonic())))

    def _bars(self, path, head, text) -> list:
        frame = self._frame(path, head, text)
        if frame is None or not len(frame):
            return []
        if ("instrument" in frame) != (self.instrument is not None):
            raise DataError(f"{path}: some bars name their instrument and some don't")
        part = CsvBars(frame, time=self.time_given, tz=self.tz)
        part.grid = self.grid
        columns = part.columns(self._inputs)
        ends = part._ends(self._bar_us)
        if part.unsure:
            raise DataError("the bars are daily, and the feed doesn't say for certain in which time zone their days "
                            "are, so when each one ends can't be told: pass `tz=` (`--tz`), such as "
                            "America/New_York, or UTC")
        labels = part.instrument if part.instrument is not None else [self._name] * len(part)
        names, values = list(columns), [columns[c].tolist() for c in columns]
        return [Bar(labels[i], int(part.t[i]), {c: v[i] for c, v in zip(names, values)}, -1, int(ends[i]))
                for i in range(len(part)) if self._wanted is None or labels[i] in self._wanted]
