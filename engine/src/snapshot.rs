//! Snapshots of live state (design 0006, D7 and §5.3): the binary format,
//! its `Writer` and `Reader`, and `SnapshotError`.
//!
//! A snapshot holds a stream's mutable state exactly: every float as its
//! bits, so NaN payloads and `-0.0` survive, and every counter and buffer
//! position as written. Configuration (window lengths, parameters) comes from
//! the program, which the fingerprint identifies. A stream restored from a
//! snapshot taken at tick *k* gives, from *k* on, the same bits as the stream
//! that took it.
//!
//! **Format, version 1.** All numbers little-endian.
//!
//! ```text
//! offset 0   "weir-state"         10 bytes, the magic
//!        10  version     u32      1
//!        14  length      u64      the whole snapshot's length, checksum included
//!        22  kind        u8       1: a Stream, 2: a PanelStream
//!        23  fingerprint u64      Program::fingerprint() of the program that ran it
//!        31  time inputs u32      how many, then each one's index as u32
//!            ticks       u64      calls accepted
//!            overflows   u64 u64  fixed-point overflows so far: count, first row
//!   a Stream:
//!            last timestamp per time input, f64 bits
//!            for each node in order: tag u8, then that kernel's state
//!   a PanelStream:
//!            lanes       u64      lanes so far (every instrument that has listed)
//!            for each lane, in lane order: its last timestamps, then its nodes as above
//!            for each portfolio node (design 0015), in node order: its state, which
//!            spans the lanes: their count, each lane's, then the account's
//!            checksum    u64      FNV-1a 64 over every byte before it
//! ```
//!
//! A kernel's state is written by its own `save`, next to its `step`, and
//! read back by `load`, which checks everything the kernel's `step` relies on
//! (a ring position inside its buffer, counts that match the buffer's
//! contents, a deque no longer than its window) so that a restored stream
//! keeps the tick path's promises: no panic, no allocation past what the
//! state held. Restoring may allocate.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::fmt;

/// The first bytes of every snapshot.
pub(crate) const MAGIC: &[u8; 10] = b"weir-state";
/// The format version this engine writes, and the only one it reads.
pub(crate) const VERSION: u32 = 1;
/// The byte offset of the `length` field.
const LENGTH_AT: usize = 14;
/// The fixed header before the kind byte: magic, version, length.
const PREFIX: usize = 22;
/// The checksum's size.
const CHECKSUM: usize = 8;

/// The two kinds of live state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Stream = 1,
    Panel = 2,
}

/// Why a snapshot could not be restored or written.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SnapshotError {
    /// The snapshot is of another program: its fingerprint differs from
    /// [`Program::fingerprint`](crate::Program::fingerprint). With equal
    /// fingerprints, the programs differ in which inputs are timestamps
    /// ([`Program::with_time_inputs`](crate::Program::with_time_inputs)).
    WrongProgram {
        /// The fingerprint of the program given to `restore`.
        expected: u64,
        /// The fingerprint in the snapshot.
        found: u64,
    },
    /// The snapshot's format version is one this engine doesn't read.
    UnsupportedVersion {
        /// The snapshot's version.
        found: u32,
        /// The oldest version this engine reads.
        min: u32,
        /// The newest version this engine reads.
        max: u32,
    },
    /// The bytes are not a valid snapshot: not one at all, changed or damaged
    /// (the checksum doesn't match), or holding state no stream can be in.
    Corrupt {
        /// The byte offset where the problem was found.
        offset: usize,
        /// What is wrong.
        reason: &'static str,
    },
    /// The bytes end before the snapshot does.
    Truncated {
        /// The snapshot's full length, as far as the bytes tell.
        needed: usize,
        /// How many bytes there are.
        got: usize,
    },
    /// The snapshot is of the other kind of stream: a [`PanelStream`](crate::PanelStream)'s
    /// given to [`Stream::restore`](crate::Stream::restore), or the reverse.
    WrongKind {
        /// Whether the snapshot is of a panel stream.
        panel: bool,
    },
    /// `snapshot_into` was given a buffer shorter than the snapshot.
    BufferTooSmall {
        /// The snapshot's length.
        needed: usize,
        /// The buffer's length.
        got: usize,
    },
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::WrongProgram { expected, found } if expected == found => write!(
                f,
                "the snapshot is of a program with the same fingerprint ({found:016x}) but other timestamp inputs"
            ),
            SnapshotError::WrongProgram { expected, found } => write!(
                f,
                "the snapshot is of another program: its fingerprint is {found:016x}, this program's is {expected:016x}"
            ),
            SnapshotError::UnsupportedVersion { found, min, max } => {
                write!(f, "unsupported snapshot version {found}: this engine reads versions {min} to {max}")?;
                if found > max {
                    f.write_str("; upgrade weir-signals")?;
                }
                Ok(())
            }
            SnapshotError::Corrupt { offset, reason } => write!(f, "corrupt snapshot at byte {offset}: {reason}"),
            SnapshotError::Truncated { needed, got } => {
                write!(f, "truncated snapshot: {got} bytes, but the snapshot is {needed} bytes long")
            }
            SnapshotError::WrongKind { panel: true } => {
                f.write_str("the snapshot is of a PanelStream; restore it with PanelStream::restore")
            }
            SnapshotError::WrongKind { panel: false } => {
                f.write_str("the snapshot is of a Stream; restore it with Stream::restore")
            }
            SnapshotError::BufferTooSmall { needed, got } => {
                write!(f, "the buffer holds {got} bytes, but the snapshot needs {needed}")
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

type Res<T> = Result<T, SnapshotError>;

/// FNV-1a 64 over `bytes`: the checksum, and the fingerprint's hash. Any
/// single changed byte changes it (each step is a bijection of the state).
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Writes a snapshot into a caller's buffer. Past the buffer's end it only
/// counts, so the same pass gives the length a too-short buffer would need
/// (`Stream::snapshot_len`). Never allocates.
pub(crate) struct Writer<'a> {
    out: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    pub fn new(out: &'a mut [u8]) -> Self {
        Writer { out, pos: 0 }
    }

    /// The bytes written (or counted) so far.
    #[cfg(test)]
    pub fn written(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn bytes(&mut self, b: &[u8]) {
        let end = self.pos.saturating_add(b.len());
        if let Some(dst) = self.out.get_mut(self.pos..end) {
            dst.copy_from_slice(b);
        }
        self.pos = end;
    }

    #[inline]
    pub fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }

    #[inline]
    pub fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    #[inline]
    pub fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    #[inline]
    pub fn i64(&mut self, v: i64) {
        self.bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn i128(&mut self, v: i128) {
        self.bytes(&v.to_le_bytes());
    }

    /// A float as its bits: NaN payloads and `-0.0` survive.
    #[inline]
    pub fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    /// A buffer: its length, then its values.
    pub fn f64s(&mut self, v: &[f64]) {
        self.usize(v.len());
        for &x in v {
            self.f64(x);
        }
    }

    /// The header up to the first kind-specific field (see the module docs).
    pub fn header(&mut self, kind: Kind, fingerprint: u64, time_inputs: &[usize], ticks: u64, overflow: (u64, usize)) {
        self.bytes(MAGIC);
        self.u32(VERSION);
        self.u64(0); // the length, filled in by `seal`
        self.u8(kind as u8);
        self.u64(fingerprint);
        self.u32(time_inputs.len() as u32);
        for &i in time_inputs {
            self.u32(i as u32);
        }
        self.u64(ticks);
        self.u64(overflow.0);
        self.usize(overflow.1);
    }

    /// Fill in the length, append the checksum, and return the snapshot's
    /// length. If it is longer than the buffer, nothing more is written: the
    /// caller reports the length needed.
    pub fn seal(self) -> usize {
        let len = self.pos.saturating_add(CHECKSUM);
        if len <= self.out.len() {
            self.out[LENGTH_AT..LENGTH_AT + 8].copy_from_slice(&(len as u64).to_le_bytes());
            let sum = fnv1a(&self.out[..self.pos]);
            self.out[self.pos..len].copy_from_slice(&sum.to_le_bytes());
        }
        len
    }
}

/// Reads a snapshot's body after `open` has checked its header, length and
/// checksum. Every read is bounds-checked: running past the end is `Corrupt`.
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// A reader over a node's state alone (no header): unit tests of a kernel's `save` and `load`.
    #[cfg(test)]
    pub fn body(bytes: &'a [u8]) -> Self {
        Reader { bytes, pos: 0 }
    }

    /// A `Corrupt` error at the current position.
    pub fn bad(&self, reason: &'static str) -> SnapshotError {
        SnapshotError::Corrupt { offset: self.pos, reason }
    }

    /// `Ok` if `ok`, else `Corrupt` with `reason`.
    #[inline]
    pub fn check(&self, ok: bool, reason: &'static str) -> Res<()> {
        if ok { Ok(()) } else { Err(self.bad(reason)) }
    }

    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| self.bad("the state runs past the end of the snapshot"))?;
        let b = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(b)
    }

    fn array<const N: usize>(&mut self) -> Res<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    pub fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }

    /// `n` raw bytes (a length read first with `len(1)`).
    pub fn bytes(&mut self, n: usize) -> Res<&'a [u8]> {
        self.take(n)
    }

    pub fn bool(&mut self) -> Res<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(self.bad("a flag that is neither 0 nor 1")),
        }
    }

    pub fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub fn usize(&mut self) -> Res<usize> {
        let v = self.u64()?;
        usize::try_from(v).map_err(|_| self.bad("a count too large for this machine"))
    }

    pub fn i64(&mut self) -> Res<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    pub fn i128(&mut self) -> Res<i128> {
        Ok(i128::from_le_bytes(self.array()?))
    }

    pub fn f64(&mut self) -> Res<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A buffer written by `Writer::f64s` into `dst`, which has the length
    /// the program gives it; another length is `Corrupt`.
    pub fn f64s_into(&mut self, dst: &mut [f64]) -> Res<()> {
        let n = self.usize()?;
        self.check(n == dst.len(), "a buffer's length differs from the program's window")?;
        for d in dst {
            *d = self.f64()?;
        }
        Ok(())
    }

    /// The length of a sequence of items of `item` bytes each, checked
    /// against the bytes left, so a corrupt length can't make `restore`
    /// allocate more than the snapshot's own size.
    pub fn len(&mut self, item: usize) -> Res<usize> {
        let n = self.usize()?;
        let left = self.bytes.len() - self.pos;
        self.check(n.checked_mul(item.max(1)).map_or(false, |b| b <= left), "a length longer than the snapshot")?;
        Ok(n)
    }

    /// Every byte was read.
    pub fn finish(&self) -> Res<()> {
        self.check(self.pos == self.bytes.len(), "bytes left after the last node")
    }
}

/// What the header says, besides what `open` has already checked.
pub(crate) struct Header {
    pub ticks: u64,
    pub overflow: (u64, usize),
}

/// Check a snapshot's header, length, checksum, kind and program, and return
/// a reader over its body (positioned after the header) with what the header
/// holds. The order of the checks decides which error a damaged snapshot
/// gets: not a snapshot, version, truncation, checksum, kind, program.
pub(crate) fn open<'a>(bytes: &'a [u8], kind: Kind, fingerprint: u64, time_inputs: &[usize])
                       -> Res<(Reader<'a>, Header)> {
    let got = bytes.len();
    let magic = &bytes[..got.min(MAGIC.len())];
    if magic != &MAGIC[..magic.len()] {
        return Err(SnapshotError::Corrupt { offset: 0, reason: "not a Weir snapshot (it doesn't start with `weir-state`)" });
    }
    if got < PREFIX {
        // the version decides the format, so check it as soon as it is there
        if got >= LENGTH_AT {
            check_version(bytes)?;
        }
        return Err(SnapshotError::Truncated { needed: PREFIX, got });
    }
    check_version(bytes)?;
    let mut length = [0u8; 8];
    length.copy_from_slice(&bytes[LENGTH_AT..PREFIX]);
    let length = u64::from_le_bytes(length);
    let min = (PREFIX + 1 + 8 + CHECKSUM) as u64;
    if length < min {
        return Err(SnapshotError::Corrupt { offset: LENGTH_AT, reason: "the length is shorter than any snapshot" });
    }
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    if got < length {
        return Err(SnapshotError::Truncated { needed: length, got });
    }
    if got > length {
        return Err(SnapshotError::Corrupt { offset: length, reason: "bytes after the snapshot's end" });
    }
    let body = length - CHECKSUM;
    let mut stored = [0u8; 8];
    stored.copy_from_slice(&bytes[body..]);
    if fnv1a(&bytes[..body]) != u64::from_le_bytes(stored) {
        return Err(SnapshotError::Corrupt {
            offset: body,
            reason: "the checksum doesn't match: the snapshot was changed or damaged",
        });
    }
    let mut r = Reader { bytes: &bytes[..body], pos: PREFIX };
    let found = r.u8()?;
    if found != kind as u8 {
        return match found {
            1 | 2 => Err(SnapshotError::WrongKind { panel: found == Kind::Panel as u8 }),
            _ => Err(SnapshotError::Corrupt { offset: PREFIX, reason: "an unknown kind of stream" }),
        };
    }
    let found = r.u64()?;
    if found != fingerprint {
        return Err(SnapshotError::WrongProgram { expected: fingerprint, found });
    }
    let n = r.u32()? as usize;
    r.check(n.saturating_mul(4) <= r.bytes.len() - r.pos, "a length longer than the snapshot")?;
    let mut same = n == time_inputs.len();
    for k in 0..n {
        let i = r.u32()?;
        same &= time_inputs.get(k).map_or(false, |&t| t as u64 == u64::from(i));
    }
    if !same {
        return Err(SnapshotError::WrongProgram { expected: fingerprint, found: fingerprint });
    }
    let ticks = r.u64()?;
    let overflow = (r.u64()?, r.usize()?);
    Ok((r, Header { ticks, overflow }))
}

fn check_version(bytes: &[u8]) -> Res<()> {
    let mut v = [0u8; 4];
    v.copy_from_slice(&bytes[MAGIC.len()..LENGTH_AT]);
    let found = u32::from_le_bytes(v);
    if found != VERSION {
        return Err(SnapshotError::UnsupportedVersion { found, min: VERSION, max: VERSION });
    }
    Ok(())
}
