"""The run directory (design 0034, §3.2): append-only text files, one writer, one commit record per day.

    run.toml            the manifest: the program's fingerprint, Weir's version and engine, the run's settings
    bars/DAY.csv        the bars journal: every bar the model was given, written before the model saw it
    steps/DAY.csv       per step: the account, the fills on its bar, the orders to have working for the next
    outputs/DAY.csv     per bar: every output column of the program
    trades.csv          one row per closed trade
    fills.csv           the executions, in design 0031's format
    closes.csv          the Assembler's closes, and the late bars dropped
    events.csv          starts, restarts and stops; refused, repeated and early bars
    days.csv            one row per finished day, written last: its counts, its files' hashes, the check's result. A day
                        a run was stopped in and continued has a row per stop: the last one counts
    state.json, state-day.json  the snapshot (``state.py``): not part of the record, and replaced as the run goes

DAY is the UTC date of the bars' starts. Floats are written as their shortest exact decimal, so a file read back gives
the same bits.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import re
import time
import tomllib

from .book import STEP_COLUMNS, TRADE_COLUMNS
from .errors import DataError, Locked, Refused, WriteError
from .paper import FILL_COLUMNS

FORMAT = 2
READS = (1, FORMAT)  # format 1 (before runs could be continued) can be replayed, not continued
MANIFEST, BARS_VERSION, FILLS_VERSION = "run.toml", "# weir-bars 1", "# weir-fills 1"
CLOSE_COLUMNS = ("t", "kind", "reason", "at", "instrument", "missing")
EVENT_COLUMNS = ("at", "event", "t", "instrument", "detail")
DAY_COLUMNS = ("day", "steps", "bars", "fills", "trades", "late", "refused", "equity", "cash", "parity",
               "bars_bytes", "sha256_bars", "steps_bytes", "sha256_steps", "outputs_bytes", "sha256_outputs",
               "closes_bytes", "sha256_closes", "events_bytes", "sha256_events")  # each file as far as it went then
DAY_COLUMNS_1 = tuple(c for c in DAY_COLUMNS if c not in ("bars_bytes", "steps_bytes", "outputs_bytes"))  # format 1
PER_DAY = ("bars", "steps", "outputs")
_DAY = re.compile(r"\d{4}-\d\d-\d\d\.csv")
# what a run makes before its first bar, in this order
FIRST_FILES = (".gitignore", MANIFEST, *PER_DAY, "trades.csv", "fills.csv", "closes.csv", "events.csv", "days.csv")
# a cell and what ends it; the rest of a cell that is still open; a line that starts as an event's row does
_CELL = re.compile(rb'(?:"(?:[^"]|"")*+"|[^",\n]*+)[,\n]')
_OPEN = re.compile(rb'(?:[^"]|"")*+')
_EVENT = re.compile(rb"\n\d*,[a-z][a-z_ -]*,\d*,")
OVER = ".starting-over"  # while a run that hadn't begun is cleared away
SNAPSHOT = ("state.json", "state-day.json", "state.json.tmp", "state-day.json.tmp")  # ``state.py``'s
HALT = "HALT"  # the operator's request to halt (``halting.py``)
OURS = {".lock", ".gitignore", HALT}  # all a directory without a manifest may hold


def day_of(t_us: int) -> str:
    return str(_dt.date(1970, 1, 1) + _dt.timedelta(days=int(t_us) // 86_400_000_000))


# --- the lock -------------------------------------------------------------------------
class Lock:
    """An OS lock on ``.lock``: it goes with the process however that ends, so it is never stale. After its first byte,
    which is the one that is locked, a runner says who holds it and when its loop last came round (``beat``)."""

    def __init__(self, run_dir: str):
        path = os.path.join(run_dir, ".lock")
        self.f = open(path, "a+")
        self.beaten = -math.inf
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            raise Locked(f"another process is writing {run_dir}") from None

    def beat(self) -> None:
        """Say that the loop came round: at most once a second."""
        now = time.monotonic()
        if now - self.beaten < 1.0 or self.f.closed:
            return
        self.beaten = now
        text = json.dumps({"pid": os.getpid(), "host": hostname(), "born": born(os.getpid()),
                           "beat": time.time_ns() // 1000})
        with contextlib.suppress(OSError):  # it only helps whoever must stop a runner that hangs
            fd = os.open(self.f.name, os.O_WRONLY)
            try:
                os.lseek(fd, 1, os.SEEK_SET)
                os.write(fd, text.encode("utf-8").ljust(200))
            finally:
                os.close(fd)

    def release(self) -> None:
        self.f.close()


def holder(run_dir: str) -> dict:
    """What the runner that holds the lock, or held it last, said of itself; empty when nothing can be read."""
    try:
        fd = os.open(os.path.join(run_dir, ".lock"), os.O_RDONLY)
    except OSError:
        return {}
    try:
        os.lseek(fd, 1, os.SEEK_SET)
        return json.loads(os.read(fd, 4096).decode("utf-8"))
    except (OSError, ValueError):
        return {}
    finally:
        os.close(fd)


def hostname() -> str:
    return os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")


def born(pid: int):
    """When a process began, to tell it from a later one with its number; None where the system doesn't say."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            return int(f.read().rpartition(")")[2].split()[19])
    except (OSError, ValueError, IndexError):
        return None


# --- the manifest ---------------------------------------------------------------------
def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(map(_toml, v)) + "]"
    return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007F")  # JSON's escapes are TOML's, but for DEL


@contextlib.contextmanager
def writing(path: str):
    """An operating system's error while writing ``path``, as a ``WriteError``."""
    try:
        yield
    except OSError as e:
        raise WriteError(f"{path} can't be written: {e.strerror or e}") from e


def write_manifest(path: str, tables: dict) -> None:
    lines = ["# A Weir run (design 0034). Written when the run starts and never changed. No secrets."]
    for name, table in tables.items():
        lines += ["", f"[{name}]"] + [f"{k} = {_toml(v)}" for k, v in table.items() if v is not None]
    with writing(path), open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_manifest(run_dir: str) -> dict:
    path = os.path.join(run_dir, MANIFEST)
    if not os.path.isfile(path):
        raise Refused(f"{run_dir} is not a run directory: it has no {MANIFEST}")
    try:
        with open(path, "rb") as f:
            m = tomllib.load(f)
        version = m["run"]["format"]
        m["program"]["fingerprint"], m["program"]["kind"], m["run"]["engine"]
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, KeyError, TypeError) as e:
        raise DataError(f"{path} is damaged: {type(e).__name__}: {e}") from None
    if version not in READS:
        raise Refused(f"{run_dir} is in format {version}; this Weir reads formats {' and '.join(map(str, READS))}")
    return m


# --- writing --------------------------------------------------------------------------
class _File:
    """An append-only CSV file: each ``write`` is on disk when it returns. ``again`` opens one that may be there: a
    last line cut short is taken off (``cut``, its bytes) and ``rows`` are the others. ``must``: it has to be there."""

    def __init__(self, path: str, columns, version: str | None = None, again: bool = False,
                 must: bool = True):
        self.path, self.columns = path, tuple(columns)
        self.head = (version + "\n" if version else "") + _csv([columns])
        self.rows: list = []
        self.cut = 0
        self.sha = hashlib.sha256()
        self.bytes = 0
        self.synced = True  # False: on disk only once it is closed (a warm-up, which a crash starts over)
        if again and must and not os.path.exists(path):
            raise DataError(f"{path} is missing")
        if again and os.path.exists(path):
            reader = Reader(path, columns, version)
            self.rows = reader.read()
            self._keep(reader.at)
            if self.bytes:
                return
        else:
            with writing(path):
                self.f = open(path, "x", encoding="utf-8", newline="")
                _sync_folder(os.path.dirname(path))
        try:
            self._put(self.head)
        except BaseException:  # a full disk: nobody else has the file, and Python would complain of what it still holds
            with contextlib.suppress(OSError):
                self.f.close()
            raise

    def _keep(self, size: int) -> None:
        """Open the file for more, after its first ``size`` bytes."""
        with writing(self.path):
            with open(self.path, "rb+") as f:
                kept = f.read(size)
                self.cut += len(f.read())
                if self.cut:
                    f.truncate(size)
                    f.flush()
                    os.fsync(f.fileno())
            self.f = open(self.path, "a", encoding="utf-8", newline="")
        self.sha, self.bytes = hashlib.sha256(kept), size

    def drop(self, n: int) -> None:
        """Take the last ``n`` rows off: those of a step that was never written whole."""
        self.close()
        size = self.bytes - len(_csv(self.rows[len(self.rows) - n:]).encode("utf-8"))
        self.rows = self.rows[:len(self.rows) - n]
        self._keep(size)

    def _put(self, text: str) -> None:
        with writing(self.path):
            self.f.write(text)
            self.f.flush()
            if self.synced:
                os.fsync(self.f.fileno())
        data = text.encode("utf-8")
        self.sha.update(data)
        self.bytes += len(data)

    def write(self, rows) -> None:
        if rows:
            self._put(_csv(rows))

    def count(self, kind: str, start: int) -> int:
        """The rows of ``kind`` (its second column) after the file's first ``start`` bytes."""
        with open(self.path, "rb") as f:
            f.seek(start)
            data = f.read().decode("utf-8")
        return sum(r[1:2] == [kind] for r in csv.reader(io.StringIO(data, newline="")))

    def mark(self) -> tuple:
        """The file so far: its length and its hash."""
        return str(self.bytes), self.sha.hexdigest()

    def mark_at(self, n: int) -> tuple:
        """``mark`` as it was after the first ``n`` of the rows the file was opened with."""
        data = (self.head + _csv(self.rows[:n])).encode("utf-8")
        return str(len(data)), hashlib.sha256(data).hexdigest()

    def sync(self) -> None:
        """On disk now, and after every write from here on."""
        self.synced = True
        with writing(self.path):
            self.f.flush()
            os.fsync(self.f.fileno())

    def close(self) -> None:
        if not self.synced:
            self.sync()
        with writing(self.path):
            self.f.close()


def _sync_folder(path: str) -> None:
    """A new file's name on disk too: some file systems don't keep it with the file's own bytes."""
    if os.name == "nt":  # a folder can't be opened there, and needn't be
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _csv(rows) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


class Journal:
    """The writer of one run directory: a new one, or with no ``manifest`` one that is there. The caller holds the
    lock."""

    def __init__(self, run_dir: str, manifest: dict | None, inputs, outputs):
        self.dir = run_dir
        self.inputs, self.output_columns = list(inputs), ("t", "instrument", *outputs)
        again = manifest is None
        if not again:
            self._clear()
            ignore = self.path(".gitignore")
            if not os.path.exists(ignore):  # one that is there is the user's
                with writing(ignore), open(ignore, "x", encoding="utf-8", newline="\n") as f:
                    f.write("*\n")
            write_manifest(self.path(MANIFEST), manifest)
            with writing(self.path(OVER)), contextlib.suppress(FileNotFoundError):
                os.remove(self.path(OVER))
            for name in PER_DAY:
                with writing(self.path(name)):
                    os.makedirs(self.path(name), exist_ok=True)
        self.trades = _File(self.path("trades.csv"), TRADE_COLUMNS, again=again)
        self.fills = _File(self.path("fills.csv"), FILL_COLUMNS, FILLS_VERSION, again=again)
        self.closes = _File(self.path("closes.csv"), CLOSE_COLUMNS, again=again)
        self.events = _File(self.path("events.csv"), EVENT_COLUMNS, again=again)
        self.days = _File(self.path("days.csv"), DAY_COLUMNS, again=again)
        self.day = None
        self.bars = self.steps = self.output = None
        self.synced = True

    def sync(self, on: bool) -> None:
        """Whether each write waits for the disk. Turned on again, what was written before is there first."""
        self.synced = on
        for f in self.files():
            if on:
                f.sync()
            else:
                f.synced = False

    def _clear(self) -> None:
        """Take away what a run killed before its first bar, or in its warm-up, had made (``begun``). A file says so
        until the new manifest is written: what is left halfway must not pass for a run."""
        if not os.path.exists(self.path(MANIFEST)) and not os.path.exists(self.path(OVER)):
            return
        warming = in_warmup(self.dir)
        with writing(self.path(OVER)), open(self.path(OVER), "w", encoding="utf-8", newline="\n") as f:
            f.write("[warmup]\n" if warming else "\n")
            f.flush()
            os.fsync(f.fileno())
            _sync_folder(self.dir)
        for name in SNAPSHOT:
            with writing(self.path(name)), contextlib.suppress(FileNotFoundError):
                os.remove(self.path(name))
        for name in reversed(FIRST_FILES[1:]):
            path = self.path(name)
            with writing(path):
                if name in PER_DAY:
                    with contextlib.suppress(FileNotFoundError):
                        for day in os.listdir(path):
                            if _DAY.fullmatch(day):
                                os.remove(os.path.join(path, day))
                        os.rmdir(path)
                elif os.path.exists(path):
                    os.remove(path)

    def recorded_days(self) -> list:
        """The days of the bars journal, in order. A last one without a whole bar is taken away: the run was killed as
        it opened it."""
        days = sorted(n[:-4] for n in os.listdir(self.path("bars")) if n.endswith(".csv"))
        if days and not Reader(self.path("bars", f"{days[-1]}.csv"), ("t", "instrument", *self.inputs),
                               BARS_VERSION).read():
            self.remove_day(days.pop())
        return days

    def remove_day(self, day: str) -> None:
        """Take away the files of a day without a bar."""
        if self.day == day:
            self.close_day()
        for name in reversed(PER_DAY):
            path = self.path(name, f"{day}.csv")
            with writing(path), contextlib.suppress(FileNotFoundError):
                os.remove(path)

    def path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def open_day(self, day: str, again: bool = False) -> None:
        self.day = day
        self.bars = _File(self.path("bars", f"{day}.csv"), ("t", "instrument", *self.inputs), BARS_VERSION, again,
                          must=False)
        self.bars.synced = self.synced
        self.steps = _File(self.path("steps", f"{day}.csv"), STEP_COLUMNS, again=again, must=False)
        self.steps.synced = self.synced
        self.output = _File(self.path("outputs", f"{day}.csv"), self.output_columns, again=again, must=False)
        self.output.synced = self.synced

    def close_day(self) -> tuple:
        """The day's files, finished: the length and the hash of each."""
        marks = tuple(x for f in (self.bars, self.steps, self.output) for x in f.mark())
        for f in (self.bars, self.steps, self.output):
            f.close()
        self.day = self.bars = self.steps = self.output = None
        return marks

    def close(self) -> None:
        for f in self.files():
            f.synced = True  # what wasn't is of no use
            with contextlib.suppress(WriteError):  # already reported by the write that failed
                f.close()

    def files(self) -> list:
        """The open files."""
        every = (self.bars, self.steps, self.output, self.trades, self.fills, self.closes, self.events, self.days)
        return [f for f in every if f is not None]


# --- reading --------------------------------------------------------------------------
class Reader:
    """A journal file read as text cells: ``read()`` gives the rows added since the last call. A last line cut short
    (a killed run) is left out, and so is a header cut short: the file is then empty, ``header`` None."""

    def __init__(self, path: str, columns=None, version: str | None = None):
        self.path, self.columns, self.version = path, columns, version
        self.at = 0
        self.header = None

    def _torn(self, data: bytes) -> bool:
        """Whether the file stops inside its header."""
        if self.columns is None:
            return False
        head = ((self.version + "\n" if self.version else "") + _csv([self.columns])).encode("utf-8")
        return len(data) < len(head) and head.startswith(data)

    def _cut_cell(self, data: bytes) -> int:
        """Where the last row starts, if it was cut inside a cell with line breaks: only a message in ``events.csv`` has
        them. A quote left open anywhere else is damage, and nothing may be taken off the file for it."""
        at = start = 0
        while (cell := _CELL.match(data, at)) is not None:
            at = cell.end()
            if data[at - 1:at] == b"\n":
                start = at
        rest = data[at + 1:]
        if (os.path.basename(self.path) != "events.csv" or data[at:at + 1] != b'"' or _OPEN.fullmatch(rest) is None
                or _EVENT.search(rest)):  # another event after it: that quote was never a message's
            with open(self.path, "rb") as f:
                line = f.read(self.at + start).count(b"\n") + 1
            raise DataError(f"{self.path} is damaged: line {line} has a quotation mark without its pair. The file was "
                            "left as it is")
        return start

    def read(self) -> list:
        path = self.path
        try:
            with open(path, "rb") as f:
                f.seek(self.at)
                data = f.read()
            whole = data
            data = data[:data.rfind(b"\n") + 1]
            if data.count(b'"') % 2:
                data = data[:self._cut_cell(data)]
            text = data.decode("utf-8")
        except FileNotFoundError:
            raise DataError(f"{path} is missing") from None
        except UnicodeDecodeError as e:
            raise DataError(f"{path} is damaged: {e}") from None
        if self.header is None:
            if self._torn(whole):
                return []
            if self.version is not None:
                first, _, text = text.partition("\n")
                if first != self.version:
                    raise DataError(f"{path} doesn't start with `{self.version}`")
        self.at += len(data)
        rows = list(csv.reader(io.StringIO(text, newline="")))
        if self.header is None:
            if not rows or (self.columns is not None and tuple(rows[0]) != tuple(self.columns)):
                raise DataError(f"{path} doesn't have the columns {', '.join(self.columns or ['t'])}")
            self.header = rows.pop(0)
        bad = next((i for i, r in enumerate(rows) if len(r) != len(self.header)), None)
        if bad is not None:
            raise DataError(f"{path}: row {bad} has {len(rows[bad])} cells, not {len(self.header)}")
        return rows


def in_warmup(run_dir) -> bool:
    """Whether the run was started with a warm-up."""
    for name in (OVER, MANIFEST):
        with contextlib.suppress(FileNotFoundError), open(os.path.join(run_dir, name), encoding="utf-8",
                                                          errors="replace") as f:
            if "\n[warmup]\n" in "\n" + f.read():
                return True
    return False


def begun(run_dir) -> bool:
    """False for a directory a run was killed in while it made its first files: they are missing in the order they are
    made, or the manifest is cut short, and there are no bars. And for one killed in its warm-up, or while it was
    started over after that."""
    if os.path.exists(os.path.join(run_dir, OVER)):
        return False
    if not os.path.exists(os.path.join(run_dir, MANIFEST)):  # nothing yet, or no run's directory
        return not os.path.isdir(run_dir) or set(os.listdir(run_dir)) - {".lock", HALT} != {".gitignore"}
    there = [os.path.exists(os.path.join(run_dir, n)) for n in FIRST_FILES[1:]]  # the first may be taken away
    if all(there):
        return not in_warmup(run_dir) or any(r[1] == "warm" for r in Reader(os.path.join(run_dir, "events.csv"),
                                                                 EVENT_COLUMNS).read())
    if any(there[there.index(False):]):
        return True  # something else is wrong with it
    bars = os.path.join(run_dir, "bars")
    return os.path.isdir(bars) and bool(os.listdir(bars))


def sha256(path: str, length: int | None = None) -> str:
    """The hash of a file, or of its first ``length`` bytes."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read(length)).hexdigest()
    except FileNotFoundError:
        raise DataError(f"{path} is missing") from None
