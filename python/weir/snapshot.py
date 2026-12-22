"""Snapshots of live state (design 0006, D7): the binary format, in Python.

The same bytes as the Rust engine's ``engine/src/snapshot.rs``, documented byte
by byte in ``docs/rust.md`` (the snapshot format, version 1). The Python
reference engine (``engine_py``) writes and reads them through the
:class:`Writer` and :class:`Reader` here, so a live stream's state gives the same
bytes from either engine, and either engine restores the other's.

Floats are written as their bits (``struct.pack("<d")``), never through text
or a ``float()`` round trip, so NaN payloads and ``-0.0`` survive.

The errors mirror Rust's ``SnapshotError``: :class:`WrongProgramError`,
:class:`WrongKindError`, :class:`UnsupportedVersionError`,
:class:`CorruptSnapshotError` and :class:`TruncatedSnapshotError`, all
subclasses of :class:`SnapshotError`, with the same fields and messages.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import struct

MAGIC = b"weir-state"
VERSION = 1
KIND_STREAM, KIND_PANEL = 1, 2
LENGTH_AT = 14   # the byte offset of the length field
PREFIX = 22      # magic, version, length: the fixed header before the kind byte
CHECKSUM = 8

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_I64 = struct.Struct("<q")
_F64 = struct.Struct("<d")


# --- errors -----------------------------------------------------------------------
class SnapshotError(ValueError):
    """A snapshot that can't be restored (Rust's ``SnapshotError``)."""


class WrongProgramError(SnapshotError):
    """The snapshot is of another program: its fingerprint differs from the
    program's. With equal fingerprints, the programs differ in which inputs
    are timestamps."""

    def __init__(self, expected: int, found: int, note: str | None = None):
        self.expected, self.found = expected, found
        if note:
            msg = note
        elif expected == found:
            msg = (f"the snapshot is of a program with the same fingerprint ({found:016x}) but other "
                   "timestamp inputs")
        else:
            msg = (f"the snapshot is of another program: its fingerprint is {found:016x}, this program's is "
                   f"{expected:016x}")
        super().__init__(msg)


class UnsupportedVersionError(SnapshotError):
    """The snapshot's format version is one this engine doesn't read."""

    def __init__(self, found: int, min: int = VERSION, max: int = VERSION):  # noqa: A002 (Rust's field names)
        self.found, self.min, self.max = found, min, max
        msg = f"unsupported snapshot version {found}: this engine reads versions {min} to {max}"
        if found > max:
            msg += "; upgrade weir-signals"
        super().__init__(msg)


class CorruptSnapshotError(SnapshotError):
    """Not a snapshot, changed or damaged (the checksum), or holding state no
    stream can be in. ``offset`` is the byte where the problem was found."""

    def __init__(self, offset: int, reason: str):
        self.offset, self.reason = offset, reason
        super().__init__(f"corrupt snapshot at byte {offset}: {reason}")


class TruncatedSnapshotError(SnapshotError):
    """The bytes end before the snapshot does."""

    def __init__(self, needed: int, got: int):
        self.needed, self.got = needed, got
        super().__init__(f"truncated snapshot: {got} bytes, but the snapshot is {needed} bytes long")


class WrongKindError(SnapshotError):
    """The snapshot is of the other kind of stream: a live panel's given where
    a single stream's was expected, or the reverse."""

    def __init__(self, panel: bool):
        self.panel = panel
        if panel:
            msg = ("the snapshot is of a live panel (a PanelStream); restore it with "
                   "`load_state(signal, state, universe=..., instruments=...)`")
        else:
            msg = "the snapshot is of a single stream (a Stream); restore it without `universe=`"
        super().__init__(msg)


# --- hashing ------------------------------------------------------------------------
_FNV_OFFSET, _FNV_PRIME, _MASK = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1


def fnv1a(data: bytes, h: int = _FNV_OFFSET) -> int:
    """FNV-1a 64: the checksum, and the fingerprint's hash."""
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK
    return h


def fingerprint(text: str) -> int:
    """``Program::fingerprint()`` of IR text (``engine/src/ir.rs``): FNV-1a 64
    over every line after the header but ``writer`` and ``signal`` lines,
    blank lines and ``#`` comments, with tokens joined by one space and each
    line ended by ``\\n``. Saving the same signal again, from any Weir, gives
    the same fingerprint. Before the ``inputs`` line only ``input`` and
    ``output`` lines count: IR 24's ``label``, ``zone``, ``sessions`` and
    ``derived`` lines (LUC-119) don't, so a saved file with calendar fields
    has the fingerprint of the program Python runs."""
    lines = [ln for ln in text.split("\n") if ln.lstrip() and not ln.lstrip().startswith("#")]
    h = _FNV_OFFSET
    decls = True
    for ln in lines[1:]:
        tok = ln.split()
        decls = decls and tok[0] != "inputs"
        if tok[0] in ("writer", "signal") or (decls and tok[0] not in ("input", "output")):
            continue
        h = fnv1a((" ".join(tok) + "\n").encode("utf-8"), h)
    return h


# --- writing ------------------------------------------------------------------------
class Writer:
    """Builds a snapshot: the header, then whatever the stream writes, then ``seal``."""

    __slots__ = ("out",)

    def __init__(self):
        self.out = bytearray()

    def u8(self, v: int) -> None:
        self.out.append(v)

    def bool(self, v) -> None:
        self.out.append(1 if v else 0)

    def u32(self, v: int) -> None:
        self.out += _U32.pack(v)

    def u64(self, v: int) -> None:
        self.out += _U64.pack(v)

    usize = u64

    def i64(self, v: int) -> None:
        self.out += _I64.pack(v)

    def i128(self, v: int) -> None:
        self.out += int(v).to_bytes(16, "little", signed=True)

    def f64(self, v: float) -> None:
        """A float as its bits: NaN payloads and ``-0.0`` survive."""
        self.out += _F64.pack(v)

    def bytes(self, b: bytes) -> None:
        """Raw bytes (design 0020's splits memo: its length is written first)."""
        self.out += bytes(b)

    def f64s(self, values) -> None:
        """A buffer: its length, then its values."""
        self.u64(len(values))
        for v in values:
            self.f64(v)

    def header(self, kind: int, fp: int, time_inputs, ticks: int, overflow: tuple) -> None:
        self.out += MAGIC
        self.u32(VERSION)
        self.u64(0)  # the length, filled in by `seal`
        self.u8(kind)
        self.u64(fp)
        self.u32(len(time_inputs))
        for i in time_inputs:
            self.u32(i)
        self.u64(ticks)
        self.u64(overflow[0])
        self.u64(overflow[1])

    def seal(self) -> bytes:
        """Fill in the length, append the checksum, and return the snapshot."""
        n = len(self.out) + CHECKSUM
        self.out[LENGTH_AT:PREFIX] = _U64.pack(n)
        self.out += _U64.pack(fnv1a(self.out))
        return bytes(self.out)


# --- reading ------------------------------------------------------------------------
class Reader:
    """Reads a snapshot's body after :func:`open_snapshot` has checked its
    header, length and checksum. Running past the end is corrupt."""

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes, pos: int):
        self.data, self.pos = data, pos

    def bad(self, reason: str) -> CorruptSnapshotError:
        return CorruptSnapshotError(self.pos, reason)

    def check(self, ok, reason: str) -> None:
        if not ok:
            raise self.bad(reason)

    def _take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise self.bad("the state runs past the end of the snapshot")
        b = self.data[self.pos:end]
        self.pos = end
        return b

    def u8(self) -> int:
        return self._take(1)[0]

    def bool(self) -> bool:
        v = self.u8()
        if v > 1:
            raise self.bad("a flag that is neither 0 nor 1")
        return v == 1

    def u32(self) -> int:
        return _U32.unpack(self._take(4))[0]

    def u64(self) -> int:
        return _U64.unpack(self._take(8))[0]

    usize = u64

    def i64(self) -> int:
        return _I64.unpack(self._take(8))[0]

    def i128(self) -> int:
        return int.from_bytes(self._take(16), "little", signed=True)

    def f64(self) -> float:
        return _F64.unpack(self._take(8))[0]

    def bytes(self, n: int) -> bytes:
        """``n`` raw bytes (a length read first with ``len(1)``)."""
        return bytes(self._take(n))

    def f64s(self, n: int) -> list:
        """A buffer written by ``Writer.f64s`` whose length the program gives
        (``n``); another length is corrupt."""
        k = self.u64()
        self.check(k == n, "a buffer's length differs from the program's window")
        return [self.f64() for _ in range(n)]

    def len(self, item: int) -> int:
        """The length of a sequence of ``item``-byte items, checked against the bytes left."""
        n = self.u64()
        self.check(n * max(item, 1) <= len(self.data) - self.pos, "a length longer than the snapshot")
        return n

    def finish(self) -> None:
        self.check(self.pos == len(self.data), "bytes left after the last node")


def _check_version(data: bytes) -> None:
    found = _U32.unpack(data[len(MAGIC):LENGTH_AT])[0]
    if found != VERSION:
        raise UnsupportedVersionError(found)


def open_snapshot(data: bytes, kind: int, fp: int, time_inputs) -> tuple:
    """Check a snapshot's header, length, checksum, kind and program, in Rust's
    order (which decides the error a damaged snapshot gets): not a snapshot,
    version, truncation, checksum, kind, program. Returns ``(reader, ticks,
    (overflow count, first row))``, the reader positioned after the header."""
    data = bytes(data)
    got = len(data)
    head = data[:len(MAGIC)]
    if head != MAGIC[:len(head)]:
        raise CorruptSnapshotError(0, "not a Weir snapshot (it doesn't start with `weir-state`)")
    if got < PREFIX:
        if got >= LENGTH_AT:
            _check_version(data)
        raise TruncatedSnapshotError(PREFIX, got)
    _check_version(data)
    length = _U64.unpack(data[LENGTH_AT:PREFIX])[0]
    if length < PREFIX + 1 + 8 + CHECKSUM:
        raise CorruptSnapshotError(LENGTH_AT, "the length is shorter than any snapshot")
    if got < length:
        raise TruncatedSnapshotError(length, got)
    if got > length:
        raise CorruptSnapshotError(length, "bytes after the snapshot's end")
    body = length - CHECKSUM
    if fnv1a(data[:body]) != _U64.unpack(data[body:])[0]:
        raise CorruptSnapshotError(body, "the checksum doesn't match: the snapshot was changed or damaged")
    r = Reader(data[:body], PREFIX)
    found = r.u8()
    if found != kind:
        if found in (KIND_STREAM, KIND_PANEL):
            raise WrongKindError(found == KIND_PANEL)
        raise CorruptSnapshotError(PREFIX, "an unknown kind of stream")
    found = r.u64()
    if found != fp:
        raise WrongProgramError(fp, found)
    n = r.u32()
    r.check(n * 4 <= len(r.data) - r.pos, "a length longer than the snapshot")
    seen = [r.u32() for _ in range(n)]
    if seen != list(time_inputs):
        raise WrongProgramError(fp, fp)
    ticks = r.u64()
    overflow = (r.u64(), r.u64())
    return r, ticks, overflow


def header_of(data: bytes) -> dict:
    """What a valid snapshot's header holds (kind, fingerprint, time inputs,
    ticks, overflow count and first row), without checking it."""
    r = Reader(bytes(data), PREFIX)
    kind, fp = r.u8(), r.u64()
    times = [r.u32() for _ in range(r.u32())]
    return {"kind": kind, "fingerprint": fp, "time_inputs": times, "ticks": r.u64(),
            "overflow": (r.u64(), r.u64())}


# WeirSnapshotError.kind (engine-capi/include/weir.h)
_C_WRONG_PROGRAM, _C_UNSUPPORTED, _C_CORRUPT, _C_TRUNCATED, _C_WRONG_KIND = 1, 2, 3, 4, 5


def from_c(kind: int, expected: int, found: int, offset: int, needed: int, got: int, message: str) -> SnapshotError:
    """The Python exception for a ``WeirSnapshotError`` from the C ABI (the Rust engine)."""
    if kind == _C_WRONG_PROGRAM:
        return WrongProgramError(expected, found)
    if kind == _C_UNSUPPORTED:
        return UnsupportedVersionError(found, VERSION, expected)
    if kind == _C_CORRUPT:
        prefix = f"corrupt snapshot at byte {offset}: "
        return CorruptSnapshotError(offset, message[len(prefix):] if message.startswith(prefix) else message)
    if kind == _C_TRUNCATED:
        return TruncatedSnapshotError(needed, got)
    if kind == _C_WRONG_KIND:
        return WrongKindError(bool(found))
    return SnapshotError(message or "the engine refused the snapshot")
