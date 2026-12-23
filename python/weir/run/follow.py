"""Bars that another program writes as they close (design 0034, §4.2): ``FollowBars``.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import sys
import threading
import time

from .errors import DataError
from .sources import DEFAULTS, MISSING, Bar, CsvBars

KINDS = {".csv": "csv", ".jsonl": "jsonl", ".ndjson": "jsonl"}
STEP_S = 0.1  # how often a file is looked at
AWAY_S = 5.0  # how long a file may be missing before the run stops
TAIL = 4096   # the bytes looked at again each time, to see that a file is still the same


def _pause(seconds: float) -> None:
    time.sleep(seconds)


class _Lines:
    """One file, or standard input, by whole lines: a line without its end isn't there yet."""

    def __init__(self, path: str):
        self.path = path
        self._again()
        self.missing = None  # when it was first not there, on the monotonic clock

    def _again(self) -> None:
        self.at, self.head, self.file = 0, None, None
        self.sha, self.tail = hashlib.sha256(), b""  # of what was read, and its last bytes

    def read(self) -> tuple:
        """The whole lines since the last call, and whether the file was replaced: they are then its first."""
        try:
            with open(self.path, "rb") as f:
                replaced = not self._same(f)
                if replaced:
                    self._again()
                about = os.fstat(f.fileno())
                self.file = about.st_dev, about.st_ino
                f.seek(self.at)
                data = f.read()
        except FileNotFoundError:  # a file may be away for a moment while another takes its place
            self.missing = time.monotonic() if self.missing is None else self.missing
            if time.monotonic() - self.missing > AWAY_S:
                raise DataError(f"{self.path} was taken away while the run followed it") from None
            return "", False
        self.missing = None
        data = data[:data.rfind(b"\n") + 1]
        self.at += len(data)
        self.sha.update(data)
        self.tail = (self.tail + data)[-TAIL:]
        return _text(data, self.path), replaced

    def _same(self, f) -> bool:
        """Whether the open file is the one read so far, or begins with the same bytes: some programs write the whole
        file anew each time. The next day's file in its place is neither, however long it is."""
        about = os.fstat(f.fileno())
        if about.st_size < self.at:
            return False
        if self.file == (about.st_dev, about.st_ino):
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

    def __init__(self, stream):
        super().__init__("standard input")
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

    def wait(self, timeout) -> str:
        """The lines there are; waits up to ``timeout`` seconds (None: as long as it takes) for the first."""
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
        return _text(b"".join(out), self.path)

    def read(self) -> tuple:
        return self.wait(0), False


def _text(data: bytes, path) -> str:
    try:
        return data.decode("utf-8")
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
            self._input = _Input(sys.stdin.buffer if _stream is None else _stream)
            self.files["-"] = self._input
        elif not os.path.exists(self.path):
            raise DataError(f"there is no {self.path} to follow: start the program that writes it first")
        self.replaced: list = []  # the files replaced since the runner last looked
        self._waiting: list = []  # (file, text) read and not taken yet
        self._inputs = None       # until a run subscribes
        self._read(None)
        first = next((x for x in self._waiting if self._kind(x[0]) == "csv" or x[1].strip()), None)
        if first is None:
            raise DataError(f"{self.path} has nothing in it yet: it needs its first line (a header, or a bar in JSON) "
                            "before a run can follow it")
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

    def _find(self) -> None:
        """The files there are now."""
        if self._input is not None:
            return
        paths = [self.path]
        if os.path.isdir(self.path):
            paths = [os.path.join(self.path, n) for n in sorted(os.listdir(self.path))
                     if os.path.splitext(n)[1].lower() in KINDS]
            self.files = {p: f for p, f in self.files.items() if p in paths}  # an old day may be tidied away
        for p in paths:
            if p not in self.files:
                self.files[p] = _Lines(p)

    def _read(self, timeout) -> None:
        self._find()
        for p in sorted(self.files):
            f = self.files[p]
            text, replaced = (f.wait(timeout), False) if f is self._input else f.read()
            if replaced:
                self.replaced.append(p)
            if self._kind(p) == "csv" and f.head is None and text:
                f.head, _, rest = text.partition("\n")
                f.head = f.head.lstrip("\ufeff").rstrip("\r")
                self._waiting.append((p, rest))
            elif text:
                self._waiting.append((p, text))

    def _columns_of(self, path, text) -> list:
        if self._kind(path) == "csv":
            return list(self._pd.read_csv(io.StringIO(self.files[path].head + "\n"), nrows=0).columns)
        return list(self._rows(path, text.lstrip().partition("\n")[0])[0])

    def _first_frame(self, columns):
        """A frame of no bars with the feed's columns, which ``CsvBars`` checks the names of."""
        frame = self._pd.DataFrame({c: self._pd.Series(dtype="float64") for c in columns if c != "arrived"})
        return frame.astype({"instrument": object}) if "instrument" in columns else frame

    def _rows(self, path, text) -> list:
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise DataError(f"{path} has a line that isn't JSON ({e}): {line[:80]!r}") from None
            if not isinstance(row, dict):
                raise DataError(f"{path}: each line is one bar, an object such as {{\"t\": ..., \"close\": ...}}, not "
                                f"{line[:80]!r}")
            rows.append(row)
        return rows

    def _frame(self, path, text):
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
            head = self.files[path].head + "\n"
            if not text.strip():
                return None
            names = pd.read_csv(io.StringIO(head), nrows=0).columns
            wrong = next((x for x in text.splitlines() if x.strip() and '"' not in x and x.count(",") != head.count(",")
                          ), None) if '"' not in head else None
            if wrong is not None:
                raise DataError(f"{path} has a line with {wrong.count(',') + 1} cells, and {head.count(',') + 1} "
                                f"columns: {wrong[:80]!r}")
            try:
                frame = pd.read_csv(io.StringIO(head + text), float_precision="round_trip", keep_default_na=False,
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
            for path, text in self._waiting:
                bars += self._bars(path, text)
            self._waiting = []
            if bars or self.ended or self._input is not None or time.monotonic() >= end:
                return bars
            _pause(min(STEP_S, max(0.0, end - time.monotonic())))

    def _bars(self, path, text) -> list:
        frame = self._frame(path, text)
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
