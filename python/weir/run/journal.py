"""The run directory (design 0034, §3.2): append-only text files, one writer, one commit record per day.

    run.toml            the manifest: the program's fingerprint, Weir's version and engine, the run's settings
    bars/DAY.csv        the bars journal: every bar the model was given, written before the model saw it
    steps/DAY.csv       per step: the account, the fills on its bar, the orders to have working for the next
    outputs/DAY.csv     per bar: every output column of the program
    trades.csv          one row per closed trade
    fills.csv           the executions, in design 0031's format
    closes.csv          the Assembler's closes, and the late bars dropped
    events.csv          the start, the stop, refused, repeated and early bars
    days.csv            one row per finished day, written last: its counts, its files' hashes, the check's result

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
import os
import tomllib

from .book import STEP_COLUMNS, TRADE_COLUMNS
from .errors import DataError, Locked, Refused, WriteError
from .paper import FILL_COLUMNS

FORMAT = 1
MANIFEST, BARS_VERSION, FILLS_VERSION = "run.toml", "# weir-bars 1", "# weir-fills 1"
CLOSE_COLUMNS = ("t", "kind", "reason", "at", "instrument", "missing")
EVENT_COLUMNS = ("at", "event", "t", "instrument", "detail")
DAY_COLUMNS = ("day", "steps", "bars", "fills", "trades", "late", "refused", "equity", "cash", "parity",
               "sha256_bars", "sha256_steps", "sha256_outputs", "closes_bytes", "sha256_closes", "events_bytes",
               "sha256_events")  # the last four: closes.csv and events.csv as far as they went when the day ended
PER_DAY = ("bars", "steps", "outputs")
# what a run makes before its first bar, in this order
FIRST_FILES = (".gitignore", MANIFEST, *PER_DAY, "trades.csv", "fills.csv", "closes.csv", "events.csv", "days.csv")
OURS = {".lock", ".gitignore"}  # all a directory without a manifest may hold


def day_of(t_us: int) -> str:
    return str(_dt.date(1970, 1, 1) + _dt.timedelta(days=int(t_us) // 86_400_000_000))


# --- the lock -------------------------------------------------------------------------
class Lock:
    """An OS lock on ``.lock``: it goes with the process however that ends, so it is never stale."""

    def __init__(self, run_dir: str):
        path = os.path.join(run_dir, ".lock")
        self.f = open(path, "a+")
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

    def release(self) -> None:
        self.f.close()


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
    if version != FORMAT:
        raise Refused(f"{run_dir} is in format {version}; this Weir reads format {FORMAT}")
    return m


# --- writing --------------------------------------------------------------------------
class _File:
    """An append-only CSV file: each ``write`` is on disk when it returns."""

    def __init__(self, path: str, columns, version: str | None = None):
        self.path = path
        with writing(path):
            self.f = open(path, "x", encoding="utf-8", newline="")
        self.sha = hashlib.sha256()
        self.bytes = 0
        self._put((version + "\n" if version else "") + _csv([columns]))

    def _put(self, text: str) -> None:
        with writing(self.path):
            self.f.write(text)
            self.f.flush()
            os.fsync(self.f.fileno())
        data = text.encode("utf-8")
        self.sha.update(data)
        self.bytes += len(data)

    def write(self, rows) -> None:
        if rows:
            self._put(_csv(rows))

    def mark(self) -> tuple:
        """The file so far: its length and its hash."""
        return str(self.bytes), self.sha.hexdigest()

    def close(self) -> str:
        with writing(self.path):
            self.f.close()
        return self.sha.hexdigest()


def _csv(rows) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


class Journal:
    """The writer of one new run directory. The caller holds the lock."""

    def __init__(self, run_dir: str, manifest: dict, inputs, outputs):
        self.dir = run_dir
        self.inputs, self.outputs = list(inputs), list(outputs)
        ignore = self._path(".gitignore")
        if not os.path.exists(ignore):  # one that is there is the user's
            with writing(ignore), open(ignore, "x", encoding="utf-8", newline="\n") as f:
                f.write("*\n")
        write_manifest(self._path(MANIFEST), manifest)
        for name in PER_DAY:
            with writing(self._path(name)):
                os.makedirs(self._path(name), exist_ok=True)
        self.trades = _File(self._path("trades.csv"), TRADE_COLUMNS)
        self.fills = _File(self._path("fills.csv"), FILL_COLUMNS, FILLS_VERSION)
        self.closes = _File(self._path("closes.csv"), CLOSE_COLUMNS)
        self.events = _File(self._path("events.csv"), EVENT_COLUMNS)
        self.days = _File(self._path("days.csv"), DAY_COLUMNS)
        self.day = None
        self.bars = self.steps = self.output = None

    def _path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def open_day(self, day: str) -> None:
        self.day = day
        self.bars = _File(self._path("bars", f"{day}.csv"), ("t", "instrument", *self.inputs), BARS_VERSION)
        self.steps = _File(self._path("steps", f"{day}.csv"), STEP_COLUMNS)
        self.output = _File(self._path("outputs", f"{day}.csv"), ("t", "instrument", *self.outputs))

    def close_day(self) -> tuple:
        """The day's files, finished: their hashes."""
        hashes = tuple(f.close() for f in (self.bars, self.steps, self.output))
        self.day = self.bars = self.steps = self.output = None
        return hashes

    def close(self) -> None:
        for f in (self.bars, self.steps, self.output, self.trades, self.fills, self.closes, self.events, self.days):
            if f is not None:
                with contextlib.suppress(WriteError):  # already reported by the write that failed
                    f.close()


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

    def read(self) -> list:
        path = self.path
        try:
            with open(path, "rb") as f:
                f.seek(self.at)
                data = f.read()
            whole = data
            data = data[:data.rfind(b"\n") + 1]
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


def sha256(path: str, length: int | None = None) -> str:
    """The hash of a file, or of its first ``length`` bytes."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read(length)).hexdigest()
    except FileNotFoundError:
        raise DataError(f"{path} is missing") from None
