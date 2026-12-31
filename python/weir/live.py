"""Live panels and the Assembler (design 0004, phase 4: D6).

``signal.live(universe=[...])`` runs a signal live on many instruments: each
``update(t, {instrument: row})`` takes one cross-section, the instruments
present at ``t``. An instrument absent at ``t`` keeps its state (D2), and one
that lists later is ``add``-ed and gets a lane with fresh state at its first
cross-section, exactly the state a backtest gives an instrument before its
first row.

Lanes are numbered the way a backtest numbers them: by the first timestamp an
instrument is present, then by name. The order of ``universe`` doesn't matter,
and an instrument that never reports gets no lane. So ``backtest(live.log)``,
where ``live.log`` records exactly what each cross-section contained, sums and
ranks the same numbers in the same order and reproduces live bit for bit.

``live.assembler(expect=..., deadline=...)`` takes per-instrument ticks instead
and closes each timestamp by D6's rule (every expected instrument reported,
an instrument reported a later timestamp, or the deadline passed). A tick
that arrives after its timestamp closed is *late*: it is dropped, so its
instrument is absent at that timestamp for its own state too, and reported.
The engine never sees arrival times: its outputs are a pure function of the
log.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import collections
import contextlib
import datetime as _dt
import math
import re
import time as _time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import checks, clock, durations, ticks
from .panel import LIVE_LABEL
from .snapshot import WrongProgramError

NAN = float("nan")


def _pandas():
    import pandas as pd
    return pd


def _check_action(values, known, label) -> None:
    """A live action (design 0020): ``weir.actions.validate``'s checks, as a backtest's table passes them, and W0911
    when it was announced after it took effect. Raises before anything changes."""
    from . import actions
    effective, split, cash, roll, *gap = values
    where = lambda _: f"an action of `{label}`"  # noqa: E731
    actions.validate(effective, split, cash, roll, where, *gap)
    if gap:
        actions.only_gaps(split, cash, roll, where)
    if known > effective:
        warnings.warn(actions.late_warning(f"an action of `{label}` was"), _warning(), stacklevel=5)


def _refuse_date(value, field, label) -> None:
    """A live action's time given as a date: a backtest reads one only with ``tz=``, which a push doesn't have."""
    from .actions import _is_date
    if _is_date(value):
        raise ValueError(f"`{field}` of `{label}` is a date ({value!s}), not a time: push the time itself. In a "
                         "backtest's table, `weir.actions.events(table, tz=...)` reads an `effective` date as the start "
                         "of that local day, and an `announced` date as its end")


def _us(value, name: str) -> float:
    """A timestamp as float microseconds, converted the way a backtest converts
    the timestamp level of a long frame (so the two agree to the bit)."""
    pd = _pandas()
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(clock.to_us(np.array([value], dtype=np.float64), name)[0])
    try:
        idx = pd.Index([value])
    except (TypeError, ValueError) as e:
        raise TypeError(f"timestamp `{name}` must be a datetime or whole microseconds, not {value!r}") from e
    return float(clock.to_us(idx, name)[0])


def _name_order(names: list) -> list:
    """Instruments listing at the same timestamp, in the backtest's lane order (by name)."""
    try:
        return sorted(names)
    except TypeError:
        return sorted(names, key=str)


def _number(v, inst, name) -> float:
    if v is None:
        return NAN
    if isinstance(v, (str, bytes)):
        raise TypeError(f"input `{name}` of {inst!r} must be a number, not {v!r}")
    try:
        return float(v)
    except (TypeError, ValueError) as e:
        raise TypeError(f"input `{name}` of {inst!r} must be a number, not {v!r}") from e


def _delisted(v, inst, name) -> bool:
    """Whether a row's ``_delist`` takes its instrument out: any number but 0. A blank isn't a delisting, as for
    the engines, which hold the position there."""
    x = _number(v, inst, name)
    return x != 0.0 and not math.isnan(x)


def _category(v, inst, name) -> float:
    if isinstance(v, (str, bytes)):
        raise TypeError(f"Category input `{name}` of {inst!r} is the label {v!r}: {LIVE_LABEL}")
    x = _number(v, inst, name)
    if not math.isnan(x) and (math.isinf(x) or x != round(x)):
        raise ValueError(f"Category input `{name}` of {inst!r} must be a whole-number code, not {x!r}")
    return x


# --- event inputs (design 0023, phase 2) -----------------------------------------------
@dataclass
class LateEvent:
    """An event pushed after a row whose end it had already reached (W0917). It is applied at the next row of
    its lane, after that row's on-time events with an earlier time, and ``e``, the time it is used at everywhere
    (its order, ``age``, ``count`` windows, ``known_at``, ``at_open``), is that row's end: NaN until then.
    ``known_at`` is the time pushed, ``instrument`` None for a single instrument or a global input.

    ``seq`` is private."""
    name: str
    instrument: object
    seq: int
    known_at: float
    e: float = NAN


def _us_times(values):
    """µs as a UTC datetime column (NaN as NaT), exactly: through integers, never float nanoseconds."""
    pd = _pandas()
    a = np.asarray(values, dtype=np.float64)
    out = np.full(len(a), np.datetime64("NaT"), dtype="datetime64[us]")
    ok = ~np.isnan(a)
    out[ok] = a[ok].astype(np.int64).astype("datetime64[us]")
    return pd.Series(out).dt.tz_localize("UTC")


def _clock_us(now) -> float:
    """The live clock's reading as µs: seconds since the epoch (``time.time``), or a time-zone-aware datetime. A
    naive datetime is refused: whose midnight would it be?"""
    if isinstance(now, (int, float, np.integer, np.floating)) and not isinstance(now, bool):
        return float(now) * 1e6
    if isinstance(now, np.datetime64) or (isinstance(now, _dt.datetime) and now.tzinfo is None):
        raise TypeError(f"the live clock returned a naive datetime ({now!r}): it can't be compared with the rows' "
                        "times without a time zone. Return seconds since the epoch (`time.time`, the default) or an "
                        "aware datetime, e.g. `clock=lambda: datetime.now(timezone.utc)`")
    return _us(now, "clock()")


class LiveEvents:
    """The live side of a signal's event inputs (design 0023, D10), shared by every live object: checking and
    converting a push, the late events (W0917), the event log, and the live contract (W0919).

    ``clock`` returns the time now, as seconds since the epoch (``time.time``, the default) or an aware datetime.
    A push records it: an event pushed after a row's open, though known before it, is late for ``at_open``. An
    ``update(t)`` it says came before ``end(t)`` warns W0919, once."""

    def __init__(self, signal, clock=None):
        self.signal = signal
        self.names = [n for n, _ in signal.event_inputs]
        self.decls = [d for _, d in signal.event_inputs]
        self.clock = clock if clock is not None else _time.time
        self.warned = False
        self.told: set = set()  # W0983, once a push has shown it
        self.late: list = []
        self._late = {}  # (input, seq) -> LateEvent, until it is applied
        self._log = [[] for _ in self.names]  # per input: (instrument, e, seq, values)
        self._waiting = [[] for _ in self.names]  # an actions input's pushes no row has taken: [instrument, known, values, late]
        self._cache = None
        self.restored = None  # the state this object was restored from (`load_state`), for `untold`; the log starts after it

    def restored_at(self, live, k, instrument) -> tuple:
        """What the state a live object was restored from had seen of ``instrument`` for the actions input ``k``: ``(the
        end of its last row, the last known_at it was given, its actions announced and not yet effective)``; -inf and
        none for one that wasn't restored."""
        if isinstance(self.restored, bytes):  # read once, by the first warmup that needs it
            program = live.signal._program(None)
            stream = (program.restore_panel if live._panel else program.restore)(self.restored)
            of = [lane.sources for lane in stream._lanes] if live._panel else [stream.sources]
            names = live._lanes if live._panel else [None]  # lanes are only added: these are still the first
            self.restored = {inst: (sources[k].h, sources[k].last_known, sources[k].adjust.pending) for inst, sources in zip(names, of)}
        return (self.restored or {}).get(instrument, (-math.inf, -math.inf, []))

    # --- a push -------------------------------------------------------------------
    def input(self, name) -> int:
        if name not in self.names:
            raise KeyError(f"`{self.signal.name}` has no event input {name!r}; its event inputs: {self.names}")
        return self.names.index(name)

    def parse(self, name, instrument, known_at, period, revision, fields) -> tuple:
        """``(input, known_at µs, values)`` for a push, ``values`` the engine's (fields, period, revision, the
        time pushed, the clock now). Raises before anything changes."""
        k = self.input(name)
        decl = self.decls[k]
        declared = [f for f, _ in decl.fields]
        if decl.actions:  # design 0020: a split, a dividend or a roll; the other fields keep their defaults
            from .actions import DEFAULTS, GAP_DEFAULT, method_error
            _refuse_date(fields.get("effective"), "effective", name if instrument is None else f"{name}` of "
                         f"`{instrument}")
            fields = {**DEFAULTS, **(GAP_DEFAULT if decl.gaps else {}), **fields}
            if not decl.gaps and "gap" in fields:
                raise TypeError(method_error(self.signal.name))
        unknown = [f for f in fields if f not in declared]
        if unknown:
            raise TypeError(f"event input `{name}` has no field {unknown[0]!r}; its fields: {declared}")
        missing = [f for f in declared if f not in fields]
        if missing:
            raise KeyError(f"the event of `{name}` has no value for its field {missing[0]!r} (None for a missing "
                           f"value); its fields: {declared}")
        known = self._known_at(decl, known_at)
        label = name if instrument is None else f"{name}` of `{instrument}"
        values = [_event_value(fields[f], ty, label, f) for f, ty in decl.fields]
        p = self._period(decl, period, label)
        rev = self._revision(decl, revision, label)
        now = self.now()
        checks.pushed_unit(label, known_at, known, self.told)
        if not math.isnan(p) and known < p:
            warnings.warn(f"W0918: an event of `{label}` was known before its period ended (`known_at` < `period`): "
                          "usually a vendor error, or `period` and `known_at` swapped", _warning(), stacklevel=4)
        if decl.actions:
            _check_action(values, known, label)
        return k, known, values + [p, rev, known, now]

    @staticmethod
    def _known_at(decl, value) -> float:
        from . import events
        if value is None:
            raise ValueError(f"an event of `{decl.name}` needs `known_at`, the time it became known")
        if decl.dates is not None:
            arr = np.array([value], dtype=object if isinstance(value, _dt.date) else None)
            return float(events._dates_end(arr, decl.tz, decl.name)[0])
        if (isinstance(value, _dt.date) and not isinstance(value, _dt.datetime)) or (
                isinstance(value, np.datetime64) and np.datetime_data(value.dtype)[0] in ("D", "W", "M", "Y")):
            raise ValueError(f"`known_at` of `{decl.name}` is a date, not a time: a date is not a time (design "
                             "0023, D2). Say what a date means: `Events(..., dates=\"end\", tz=...)`, or push the time "
                             "itself")
        us = _us(value, f"known_at` of `{decl.name}")
        if math.isnan(us):
            raise ValueError(f"`known_at` of `{decl.name}` is missing")
        return us

    @staticmethod
    def _period(decl, value, label) -> float:
        if not decl.period:
            if value is not None:
                raise TypeError(f"event input `{decl.name}` has no `period` (declare `period=True`)")
            return NAN
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise ValueError(f"an event of `{label}` needs `period`, the end of the period it describes")
        if isinstance(value, _dt.date) and not isinstance(value, _dt.datetime):
            value = np.datetime64(value, "D")
        if isinstance(value, np.datetime64):
            value = _pandas().Timestamp(value)
        us = _us(value, f"period` of `{label}")
        if math.isnan(us):
            raise ValueError(f"an event of `{label}` needs `period`, the end of the period it describes")
        return us

    @staticmethod
    def _revision(decl, value, label) -> float:
        """A whole number when declared; the engine checks it doesn't go down within a period (D6)."""
        if not decl.revision:
            if value is not None:
                raise TypeError(f"event input `{decl.name}` has no `revision` (declare `revision=True`)")
            return NAN
        rev = _number(value, label, "revision")
        if math.isnan(rev) or math.isinf(rev) or rev != round(rev):
            raise ValueError(f"`revision` of `{label}` must be a whole number, not {value!r}")
        return rev

    def saved(self) -> tuple:
        return ([(ev, ev.e) for ev in self.late], dict(self._late), [len(rows) for rows in self._log], self.warned,
                [[list(w) for w in rows] for rows in self._waiting])

    def put_back(self, saved) -> None:
        late, self._late, lengths, self.warned, self._waiting = saved
        for ev, e in late:
            ev.e = e
        self.late = [ev for ev, _ in late]
        for rows, n in zip(self._log, lengths):
            del rows[n:]
        self._cache = None

    def pushed(self, k, instrument, known_at, values) -> None:
        """An action pushed (design 0020): ``event_log`` lists it from now on, so that a replay takes it too."""
        if self.decls[k].actions:
            self._waiting[k].append([instrument, float(known_at), [float(v) for v in values[:len(self.decls[k].fields)]],
                                     False])
            self._cache = None

    def aside(self, k, end, rows) -> None:
        """Actions of a program that calls ``adjusted()`` without using it (``_only_splits``), pushed or from a warmup's
        table: ``rows`` of ``(instrument, known_at, values)``. The engine isn't given them, since only the broker's
        ``_split`` reads them, so they are logged here: each once, however often a table lists it, and one that comes
        after a row whose ``end`` had reached it with the time after that row's, as the engine applies a late event."""
        log = self._log[k]
        n = len(self.decls[k].fields)
        have = collections.Counter((r[0], *r[3][:n]) for r in log)
        for inst, known, values in rows:
            values = [float(v) for v in values]
            key = (inst, *values[:n])
            if have[key]:
                have[key] -= 1
                continue
            e = float(known) + self.decls[k].delay
            log.append((inst, end + 1.0 if e <= end else e, len(log), values))  # `end`: NaN before the first row
        self._cache = None

    # --- after a push or an update ------------------------------------------------------
    def sync(self, stream, instrument_of) -> None:
        """Read what the engine did (``drain_events``): report the late events (W0917) and log the events taken,
        with the time each was applied at (D10). ``instrument_of(input, lane)`` names a lane."""
        taken, late = stream.drain_events()
        for k, lane, seq, known_at, e in late:
            ev = self._late_event(k, instrument_of(k, lane), seq, known_at, e)
            if self._waiting[k]:
                self._waiting[k][-1][3] = True
            where = "" if ev.instrument is None else f" for {ev.instrument!r}"
            why = ("was pushed after a row whose end had reached it" if math.isnan(e) else
                   "was pushed after its row opened, so the open didn't see it")
            warnings.warn(f"W0917: late event: `{ev.name}`{where} known at {_iso_us(known_at)} {why}: it is applied "
                          "at the row's end, which is its time from now on (see `late_events`; the event log records "
                          "it)", _warning(), stacklevel=4)
        for k, lane, ev in taken:
            e, seq, known, values = ev
            inst = instrument_of(k, lane)
            self._log[k].append((inst, e, seq, values))
            if self._waiting[k]:
                mine = [inst, float(known), [float(v) for v in values[:len(self.decls[k].fields)]]]
                at = next((i for i, w in enumerate(self._waiting[k]) if w[:3] == mine), None)
                if at is not None:
                    del self._waiting[k][at]
            late = self._late.pop((k, seq), None)
            if late is not None:
                late.e = e
            elif e != known + self.decls[k].delay:  # pushed late before the snapshot this object was restored from
                self.late.append(LateEvent(self.names[k], inst, seq, known, e))
        if taken:
            self._cache = None

    def _late_event(self, k, instrument, seq, known_at, e) -> "LateEvent":
        ev = LateEvent(self.names[k], instrument, seq, known_at, e)
        self.late.append(ev)
        self._late[(k, seq)] = ev
        return ev

    # --- the log ------------------------------------------------------------------------
    def frames(self, panel, end=-math.inf) -> dict:
        """``{input: DataFrame}``: every event applied so far, one row each in the order applied; the columns a
        backtest takes, so ``backtest(live.log, **live.event_log)`` reproduces every live output bit for bit. The
        actions pushed that no row has taken follow, one pushed late with the time after the last row's ``end``: no row
        of the log sees them, and a replay goes on with them."""
        if self._cache is None:
            self._cache = {name: self._frame(k, panel, end) for k, name in enumerate(self.names)}
        return {name: df.copy() for name, df in self._cache.items()}

    def _frame(self, k, panel, end):
        from . import events
        pd = _pandas()
        decl, rows = self.decls[k], list(self._log[k])
        if self._waiting[k]:
            seq = max([r[2] for r in rows], default=-1)
            rows += [(inst, end + 1.0 if late else known + decl.delay, seq + 1 + i, [*values, NAN, NAN, known, NAN])
                     for i, (inst, known, values, late) in enumerate(self._waiting[k])]
        n = len(decl.fields)
        vals = np.array([r[3] for r in rows], dtype=np.float64).reshape(len(rows), n + 4)
        cols = {}
        if panel and decl.scope != "global":
            cols["instrument"] = pd.Series([r[0] for r in rows], dtype=object)
        cols["known_at"] = _us_times([r[1] - decl.delay for r in rows])
        for j, (f, ty) in enumerate(decl.fields):
            v = vals[:, j]
            if ty.is_time:
                cols[f] = _us_times(v)
            elif ty.tick is not None:
                cols[f] = ticks.prices(v, ty.tick)
            else:
                cols[f] = v
        if decl.period:
            cols["period"] = _us_times(vals[:, n])
        if decl.revision:
            cols["revision"] = vals[:, n + 1].astype(np.int64)
        cols["seq"] = np.array([r[2] for r in rows], dtype=np.int64)
        cols[events.LOG_MARK] = _us_times(vals[:, n + 2])
        return pd.DataFrame(cols)

    # --- the live contract (D3) ---------------------------------------------------------
    def now(self) -> float:
        return _clock_us(self.clock())

    def contract(self, now, end) -> None:
        """W0919, once: ``update(t)`` came before ``end(t)``, so the backtest's rule may see an event live didn't."""
        if self.warned or not now < end:
            return
        self.warned = True
        warnings.warn(f"W0919: `update` was called at {_iso_us(now)}, before its row's end {_iso_us(end)}: an event "
                      "published between the two is visible on this row in a backtest but wasn't live. Call "
                      "`update(t)` once the row has ended (design 0023, D3); for daily bars of a session market, "
                      "declare `bar=\"session\", calendar=...`. Warned once per live object", _warning(), stacklevel=4)


class EventsMixin:
    """The event API every live object shares (design 0023, phase 2): a live object with an event input has
    ``_events`` (a ``LiveEvents``) and its stream's ``push_event``, ``drain_events`` and ``event_end``."""

    _events = None
    _panel = False

    def _need_events(self) -> LiveEvents:
        if self._events is None:
            raise TypeError(f"`{self.signal.name}` has no event input")
        return self._events

    def _instrument_of(self, k, lane):
        return None

    def _sync(self) -> None:
        self._events.sync(self._stream, self._instrument_of)

    def _contract(self, now) -> None:
        self._events.contract(now, self._stream.event_end)

    @property
    def event_log(self) -> dict:
        """``{input: DataFrame}``: every event applied so far, as a backtest takes it: ``known_at`` is the time it
        was used at less the input's delay (a late event's restamped time), ``seq`` its sequence number (the order
        of events with the same time), ``reported_known_at`` the time pushed, then its fields, ``period`` and
        ``revision``, and on a panel ``instrument`` for a per-instrument input. Events still queued aren't in it, but
        for the actions of adjusted prices: a restart by replay needs those too.
        ``backtest(live.log, **live.event_log)`` reproduces every output. It grows with every event, as ``log``
        grows with every update: the replay needs all of it."""
        return self._need_events().frames(panel=self._panel, end=float(self._stream.event_end))

    @property
    def late_events(self) -> list:
        """The late events (``LateEvent``), in the order reported (W0917)."""
        return list(self._need_events().late)

    def reserve_actions(self, n: int) -> None:
        """A signal with adjusted prices (design 0020, §6.1): room for ``n`` actions announced but not yet
        effective per instrument, 8 until then. An ``update`` that would leave more is refused (a ``ValueError``)
        and changes nothing; ``backtest(..., reserve_actions=n)`` refuses the same row. Call it at start-up: a
        restored live object starts again at 8."""
        if not self.signal.ir.takes_actions:
            raise TypeError(f"`{self.signal.name}` doesn't adjust prices: it has no actions to reserve room for")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"`reserve_actions` takes a whole number of actions, at least 1, not {n!r}")
        self._stream.reserve_actions(int(n))
        self._reserved = int(n)

    # --- a warmup is all or nothing -----------------------------------------------------
    _reserved = None  # `reserve_actions`' n, which a snapshot doesn't hold
    _splits = None    # design 0020: a `LiveSplits`, made on first use

    @contextlib.contextmanager
    def _undone_if_refused(self):
        """Around a warmup's feed: whatever it raises, a warning made an error included, the live object is then as
        it was before."""
        data = self._stream.snapshot()
        logs, fields = self._warmup_state()
        lengths = [(rows, len(rows)) for rows in logs]
        events = self._events.saved() if self._events is not None else None
        splits = self._splits.saved() if self._splits is not None else None
        try:
            yield
        except BaseException:
            program = getattr(self._stream, "program", None) or self._stream._program
            self._stream = program.restore_panel(data) if self._panel else program.restore(data)
            if self._reserved is not None:
                self._stream.reserve_actions(self._reserved)
            for rows, n in lengths:
                del rows[n:]
            for name, value in fields.items():
                setattr(self, name, value)
            if events is not None:
                self._events.put_back(events)
            if splits is None:
                self._splits = None  # made again from the stream's memo
            else:
                self._splits.put_back(splits, self._stream)
            raise


def _iso_us(us) -> str:
    try:
        return str(np.datetime64(int(us), "us")) + "Z"
    except (OverflowError, ValueError):
        return f"{us!r} us"


def _event_value(v, ty, label, field_name) -> float:
    """One field of a live push as the engine takes it: a number (NaN for None), a Category code, a Time as µs,
    a ticked price as ticks."""
    name = f"{field_name}` of `{label}"
    if ty.is_time:
        if v is None or v is _pandas().NaT or (isinstance(v, float) and math.isnan(v)):
            return NAN
        return _us(v, name)
    if ty.is_category:
        return _category(v, label, field_name)
    x = _number(v, label, field_name)
    if ty.tick is not None and not math.isnan(x):
        x = ticks.tick_count(x, ty.tick, name)
    return x


class LiveSplits:
    """Design 0020, phase 3: the actions pushed to a live strategy or portfolio whose broker splits, kept to derive
    the bar's ``_split`` when an update leaves it out (D7): the product of the ``q`` of the actions pushed so far,
    announced or not, effective after the instrument's previous row and at or before this one, in order of
    ``effective`` then of the pushes, as ``weir.actions.split_rows`` derives a backtest's column. An instrument's
    first row absorbs what is effective at or before it. Its state is the stream's splits memo (``stream``'s
    ``split_memo``, written on every change), so snapshots keep it and a restored live object goes on deriving from
    the actions pushed before the snapshot, in either engine.

    Rust and C don't write the memo, and an ``update`` given ``_split`` without the bar's time can't. ``rows`` is how
    many rows the memo knows of: when the live object has had more (``catch_up``), its instruments are ``unsure``
    until their next row. Their last row's time isn't known, so an action due on that row may have been applied
    already, and ``peek`` refuses to guess. ``gap`` is the time up to which an instrument had such rows: an action
    effective by then is never applied without asking, whenever it is pushed. A program that adjusts prices holds its
    own actions and its last row's time in the engine: ``settle`` reads them, and nothing is unsure.

    ``dividends`` (phase 4): ``cash`` keeps the same actions' dividends by the same rules (``LiveDividends``)."""

    def __init__(self, stream=None, dividends=False):
        self.pending: dict = {}  # instrument (None for one) -> [(effective µs, push order, q)]
        self.applied: dict = {}  # instrument -> [(effective µs, q)]: split (or absorbed) on a row already processed
        self.prev: dict = {}     # instrument -> the time of its last row
        self.rows: int | None = 0  # the live object's rows these know of; None: saved before they were counted
        self.unsure: dict = {}     # instruments with rows these don't know of, until their next row, in lane order
        self.gap: dict = {}        # instrument -> the time by which its rows these don't know of had ended
        self.first: dict = {}      # instrument -> the time of its first row, when it is known
        # instrument -> [(the row before, the row, factor)]: rows whose `_split` was given and splits by more than the
        # actions known then: the factor no action explains yet
        self.given: dict = {}
        # instrument -> the time of a first row after rows these don't know of, if it gave its `_split`: what a table
        # knew by then is in it, or was applied before
        self.settled: dict = {}
        self.named: dict = {}      # while a log is replayed: instrument -> the splits its rows still to come name
        self.guessed: dict = {}    # instrument -> [(row before, row, effective, q)]: splits a row's given `_split` had
        self.known: dict = {}      # push number -> the known_at of a table's action, for the log's rows that follow
        self.replaying = False     # while a warmup feeds rows that give their own `_split` (a live log)
        self._n = 0
        self.told: set = set()  # W0983, once a push has shown it
        self.cash = LiveDividends(self) if dividends else None
        self._stream = stream
        memo = stream.split_memo if stream is not None else b""
        if memo:
            self._load(memo)

    # --- the memo: JSON, instruments by name (null for one), times in µs, every float exact ------------------------
    def _dump(self) -> None:
        if self._stream is None:
            return
        import json
        state = {"n": self._n,
                 "pending": [[k, e, s, q] for k, acts in self.pending.items() for e, s, q in acts],
                 "applied": [[k, e, q] for k, acts in self.applied.items() for e, q in acts],
                 "prev": [[k, t] for k, t in self.prev.items()], "rows": self.rows, "unsure": list(self.unsure),
                 "gap": [[k, t] for k, t in self.gap.items()], "first": [[k, t] for k, t in self.first.items()],
                 "given": [[k, a, b, q] for k, rows in self.given.items() for a, b, q in rows],
                 "settled": [[k, t] for k, t in self.settled.items()]}
        if self.cash is not None:
            state["cash"] = self.cash.state()
        self._stream.split_memo = json.dumps(state, separators=(",", ":"), default=_plain).encode()

    def _load(self, memo: bytes) -> None:
        """The memo of a restored stream; any memo that isn't one ``_dump`` wrote is a ``CorruptSnapshotError``."""
        import json
        from .snapshot import CorruptSnapshotError
        try:
            state = json.loads(memo.decode())
            n = int(state["n"])
            pending, applied = {}, {}
            for k, e, sq, q in state["pending"]:
                pending.setdefault(_key(k), []).append((_finite(e), int(sq), _finite(q)))
            for k, e, q in state["applied"]:
                applied.setdefault(_key(k), []).append((_finite(e), _finite(q)))
            prev = {_key(k): _finite(t) for k, t in state["prev"]}
            rows = None if state.get("rows") is None else int(state["rows"])
            unsure = dict.fromkeys(_key(k) for k in state.get("unsure", ()))
            gap = {_key(k): _finite(t) for k, t in state.get("gap", ())}
            first = {_key(k): _finite(t) for k, t in state.get("first", ())}
            settled = {_key(k): _finite(t) for k, t in state.get("settled", ())}
            given: dict = {}
            for k, a, b, q in state.get("given", ()):
                given.setdefault(_key(k), []).append((_finite(a), _finite(b), _finite(q)))
            if self.cash is not None:
                self.cash.load(state["cash"])
        except Exception as err:  # noqa: BLE001 - every malformed memo (overflow, recursion, types) is corrupt
            raise CorruptSnapshotError(0, f"the splits memo isn't readable ({type(err).__name__}: {err})") from None
        self._n, self.pending, self.applied, self.prev = n, pending, applied, prev
        self.rows, self.unsure, self.gap, self.first, self.given = rows, unsure, gap, first, given
        self.settled = settled

    def saved(self) -> tuple:
        """What ``put_back`` returns to: a warmup that is refused leaves the splits as they were."""
        return ({k: list(v) for k, v in self.pending.items()}, {k: list(v) for k, v in self.applied.items()},
                dict(self.prev), self._n, self.rows, dict(self.unsure), dict(self.gap), dict(self.first),
                {k: list(v) for k, v in self.given.items()}, dict(self.settled),
                None if self.cash is None else self.cash.saved())

    def put_back(self, saved, stream) -> None:
        """Back to ``saved``, on ``stream``, restored from a snapshot of then (its memo with it)."""
        (self.pending, self.applied, self.prev, self._n, self.rows, self.unsure, self.gap, self.first,
         self.given, self.settled, cash) = saved
        if self.cash is not None:
            self.cash.put_back(cash)
        self._stream = stream

    def catch_up(self, rows, instruments) -> None:
        """Once a row is accepted (a refused one changes nothing): before it, the live object has had ``rows`` rows
        and ``instruments`` have reported. If these know of fewer, another process (Rust or C) or updates without a
        time took the others. State saved before 0.9 doesn't say how many it knew of, so it can't rule that out
        either."""
        if self.rows != rows:
            self.unsure.update(dict.fromkeys(instruments))
        self.rows = rows

    def settle(self, held, rows) -> None:
        """After rows these don't know of, in a program that adjusts prices: ``held``, ``{instrument: (its last row's
        time or None, its actions the engine still holds)}``, says what is left. A split kept here that the engine
        no longer holds was applied by those rows; one it holds is still to come."""
        for k, (last, acts, cash) in held.items():
            if self.cash is not None:
                self.cash.settle(k, last, cash)
            mine = [(e, q) for e, _, q in self.pending.pop(k, ())]
            left: list = []
            for a in acts:  # a table given twice is in the engine twice: no more of a split than were known here
                if a[1] != 1.0 and left.count(a) < max(1, mine.count(a)):
                    left.append(a)
            gone = [a for a in mine if a not in left]
            if gone:
                self.applied.setdefault(k, []).extend(gone)
            if left:
                self.pending[k] = [(e, self._n + i, q) for i, (e, q) in enumerate(left)]
                self._n += len(left)
            if last is not None:
                self.prev[k] = self.gap[k] = last
        self.unsure = {}
        self.rows = rows

    def announced(self, held) -> None:
        """``held`` (as ``settle``'s), when these know of every row: a split the engine holds that isn't known here was
        pushed in another process that ran no row after it, and is still to come for the account as well. One
        effective by the last row may be in the `_split` that row was given: `peek` asks."""
        for k, (_, acts, cash) in held.items():
            if self.cash is not None:
                self.cash.announced(k, cash)
            known = [(e, q) for e, _, q in self.pending.get(k, ())] + list(self.applied.get(k, ()))
            for a in acts:
                if a[1] != 1.0 and a not in known:  # not counted: a table given twice is in the engine twice
                    known.append(a)
                    self.pending.setdefault(k, []).append((a[0], self._n, a[1]))
                    self._n += 1
                    if a[0] <= self.prev.get(k, -math.inf):  # a row that gave its own `_split` may have had it: ask
                        self.gap[k] = self.prev[k]

    def took(self, rows) -> None:
        """The live object has now had ``rows`` rows, all of them known here (a cross-section may be empty)."""
        self.rows = rows
        self._dump()

    def duplicate(self, instrument, effective, split, label, cash=0.0) -> bool:
        """Whether an action pushed now repeats a split already pending or already applied (the same instrument,
        effective time and q): warned W0219, and ignored, so a split pushed twice (again after a restore, or after
        a warmup whose table had it) never applies twice; a dividend likewise. Values that don't parse are left to the push's checks,
        but for text that isn't a time: refused here, before the action is queued anywhere."""
        _refuse_date(effective, "effective", label)
        stamp = _pandas().Timestamp(effective) if isinstance(effective, str) else effective
        try:
            eff = _event_value(stamp, _time_type(), label, "effective")
            q = _number(split, label, "split")
            d = 0.0 if self.cash is None else _number(cash, label, "cash")
        except (TypeError, ValueError):
            return False
        held = [(e, v) for e, _, v in self.pending.get(instrument, ())] + list(self.applied.get(instrument, ()))
        if q == 1.0 or (eff, q) not in held:
            return d != 0.0 and self.cash.duplicate(instrument, eff, d, label)
        what = "is pending" if (eff, q) in [(e, v) for e, _, v in self.pending.get(instrument, ())] else \
            "was applied"
        warnings.warn(f"W0219: a split of {q:g} for `{label}` effective at {_iso_us(eff)} {what} already: this push "
                      "repeats it and is ignored (a split is applied once; push an action only once, also after a "
                      "restore or a warmup with its table)", _warning(), stacklevel=4)
        return True

    def absorbed(self, instrument, effective, split, live, label, cash=0.0) -> bool:
        """For a program that adjusts prices, before an action pushed now reaches the engine: whether it is a split the
        instrument's first row absorbs (then it is only kept as applied: the engine would ignore it). A split that
        may repeat one the engine has applied, unknown here, is refused: the engine's product of splits (``q``) isn't
        that of the splits known here, and the row it falls on has run. Nothing changes then."""
        try:
            stamp = _pandas().Timestamp(effective) if isinstance(effective, str) else effective
            eff = _event_value(stamp, _time_type(), label, "effective")
            q = _number(split, label, "split")
            d = 0.0 if self.cash is None else _number(cash, label, "cash")
        except (TypeError, ValueError):
            return False  # the push's own checks say what is wrong
        last = self.prev.get(instrument)
        if q == 1.0 and d == 0.0 or last is None or not eff <= last:  # still to come, whatever the engine has applied
            return False
        sources, k = _sources(live, instrument)
        state = sources[k].adjust
        if eff <= state.first:
            if q != 1.0:
                self.applied.setdefault(instrument, []).append((eff, q))
            if d != 0.0:
                self.cash.applied.setdefault(instrument, []).append((eff, d))
            self._dump()
            return True
        if q == 1.0:
            return False
        # one still pending for the account, late or asked about, is known here too, and the prices may have it
        known = [(e, v) for e, v in list(self.applied.get(instrument, ()))
                 + [(e, v) for e, _, v in self.pending.get(instrument, ())] if e > state.first]
        for a in _held(sources[k]):  # known here, but not visible to the prices yet
            if a in known:
                known.remove(a)
        if _same_product(state.q, known):
            return False
        extra = state.q / math.prod(v for _, v in known)
        raise _applied_elsewhere(eff, q, label, extra, last)

    def push(self, instrument, known_at, effective, split, cash, roll, label, checked=False, gap=None):
        """One action. ``checked``: the engine's event input has already parsed and checked it; if not, it is returned as
        ``LiveEvents.aside`` takes it."""
        stamp = lambda v: _pandas().Timestamp(v)  # noqa: E731
        eff = _event_value(stamp(effective) if isinstance(effective, str) else effective, _time_type(), label,
                           "effective")
        if not checked:
            _refuse_date(known_at, "known_at", label)
            q, d, r = (_number(v, label, f) for v, f in ((split, "split"), (cash, "cash"), (roll, "roll")))
            known = _us(stamp(known_at) if isinstance(known_at, str) else known_at, f"known_at` of `{label}")
            g = [] if gap is None else [_number(gap, label, "gap")]  # phase 5: a difference roll's
            _check_action([eff, q, d, r, *g], known, label)
            checks.pushed_unit(label, known_at, known, self.told)
        q = _number(split, label, "split")
        row = None if checked else (instrument, known, [eff, q, d, r, *g, NAN, NAN, known, NAN])
        d = 0.0 if self.cash is None else _number(cash, label, "cash")
        keep = self.cash.push(instrument, eff, d, label) if d != 0.0 else None  # warned; kept with the split
        if q == 1.0:
            if keep is not None:
                keep()
                self._dump()
            return row
        if eff <= self.first.get(instrument, -math.inf) or self._explains(instrument, eff, q):
            self.applied.setdefault(instrument, []).append((eff, q))  # absorbed, or in the `_split` its row gave
            if keep is not None:
                keep()
            self._dump()
            return row
        self._doubt(instrument, eff, q)
        prev = self.prev.get(instrument)
        # one from before rows these don't know of isn't late for certain: `peek` asks
        if prev is not None and self.gap.get(instrument, -math.inf) < eff <= prev:
            warnings.warn(f"W0917: a split of `{label}` effective at {_iso_us(eff)} was pushed after that row was "
                          "processed: the broker splits on the next row, and `live.log`'s `_split` says so (pass "
                          "`_split=` on the split's own update to split on its bar)", _warning(), stacklevel=4)
        if keep is not None:
            keep()
        self.pending.setdefault(instrument, []).append((eff, self._n, q))
        self._n += 1
        self._dump()
        return row

    def contradicts(self, instrument, effective, split, label, cash=0.0) -> None:
        """Refuse a split pushed for a row that gave its own ``_split``, when that has no room for it: a row's ``_split``
        is the product of all its splits (and a dividend, for its ``_cash``). Before the engine or anything here changes."""
        try:
            stamp = _pandas().Timestamp(effective) if isinstance(effective, str) else effective
            eff = _event_value(stamp, _time_type(), label, "effective")
            q = _number(split, label, "split")
            d = 0.0 if self.cash is None else _number(cash, label, "cash")
        except (TypeError, ValueError):
            return  # the push's own checks say what is wrong
        if d != 0.0:
            self.cash.contradicts(instrument, eff, d, label)
        for a, b, left in self.given.get(instrument, ()) if q != 1.0 else ():
            if a < eff <= b and b > self.gap.get(instrument, -math.inf) and not _part(q, left):  # not a row in doubt
                raise ValueError(f"the split of {q:g} for `{label}` effective at {_iso_us(eff)} contradicts the `_split` "
                                 f"given on its row, at {_iso_us(b)}: {left:g} of that isn't explained by the splits "
                                 "pushed, and this one isn't part of it. Nothing was changed")

    def _explains(self, instrument, eff, q) -> bool:
        """Whether a split is in the ``_split`` that the row it falls on gave: that row's factor no other action
        explains is then ``q`` smaller. A ``_split`` is the whole row's, so every split effective after the row before
        it and by its time is in it. Not for a row in doubt: another split may explain it, and ``peek`` asks."""
        rows = self.given.get(instrument, [])
        for i, (a, b, left) in enumerate(rows):
            if a < eff <= b and b > self.gap.get(instrument, -math.inf) and _part(q, left):
                left = left / q
                rows[i:i + 1] = [] if math.isclose(left, 1.0, rel_tol=1e-9) else [(a, b, left)]
                return True
        return False

    def _doubt(self, instrument, eff, q) -> bool:
        """Whether a split that is late may have been applied already: on a row after its own whose given ``_split`` has
        a factor nothing explains, or before the first row, when that isn't known. ``peek`` then asks."""
        last = self.prev.get(instrument)
        if last is None or eff > last:
            return False
        if instrument in self.first and not any(eff <= a and _part(q, left)
                                                for a, _, left in self.given.get(instrument, ())):
            return False
        self.gap[instrument] = max(eff, self.gap.get(instrument, -math.inf))
        return True

    def _replay(self, instrument, before, t_us, given, of) -> str:
        """A log's row. ``of``, its `_split_of`, names the splits it applied; an older log has none (None), and its
        ``_split`` is matched with the actions due (``_guess``). The others stay pending, as they were in the process
        that wrote the log: a split pushed after its row applies on a later one. In an older log one known by the
        row's time that the row didn't apply may have been left out on purpose: asked. Returns the `_split_of`."""
        due = [a for a in self.pending.get(instrument, ()) if a[0] <= t_us]
        rest, named = given, []
        later = self.named.get(instrument, [])  # splits that rows of this log name: not this row's, unless it does
        doubt = False
        words = of.split() if of else []
        old = of is None or "?" in words  # an older log's row, or one that was, or an answer: in doubt there
        if "?" in words:
            words.remove("?")
            self.gap[instrument] = t_us
        if words:
            rest = 1.0
            for word in words:
                e, q = word.lstrip("=").split(":")
                if e == "?":
                    rest = float(q)
                    continue
                named.append(word)
                if word[0] != "=" and (float(e), float(q)) in later:
                    later.remove((float(e), float(q)))
                hit = next((a for a in due if (a[0], a[2]) == (float(e), float(q))), None)
                if hit is not None:
                    due.remove(hit)
                    self.pending[instrument].remove(hit)
                elif word[0] == "=" and (float(e), float(q)) in self.applied.get(instrument, ()):
                    continue  # an earlier row of the log already had it
                elif self._swapped(instrument, float(e), float(q)):
                    continue
                self.applied.setdefault(instrument, []).append((float(e), float(q)))
            due = [a for a in due if a[0] > before]  # pushed later, for this row's `_split`
            product = math.prod(float(w.split(":")[1]) for w in named if w[0] != "=")
            doubt = rest != 1.0 and not _fits(product, given)
        due = _without(due, later)
        if rest != 1.0:
            if doubt or old and any(a[0] <= self.gap.get(instrument, -math.inf) for a in due):
                done = []  # an earlier row left one of them in doubt
            else:
                done = _guess(due, rest, t_us if old else math.inf, self.known)
            if done:
                for a in done:
                    self.pending[instrument].remove(a)
                    named.append(_word(a[0], a[2]))
                    self.guessed.setdefault(instrument, []).append((before, t_us, a[0], a[2]))
                self.applied.setdefault(instrument, []).extend((e, q) for e, _, q in done)
            else:
                named.append(f"?:{rest!r}")
                self.given.setdefault(instrument, []).append((before, t_us, rest))
                if due or doubt:
                    self.gap[instrument] = t_us
        if old:
            left = [a for a in _without(self.pending.get(instrument, ()), later) if a[0] <= t_us
                    and self.known.get(a[1], -math.inf) <= t_us]
            if left and _same_product(1.0, [(e, v) for e, _, v in left]):  # as known by then: applied, or no matter
                for a in left:
                    self.pending[instrument].remove(a)
                    named.append(_word(a[0], a[2]))
                self.applied.setdefault(instrument, []).extend((e, q) for e, _, q in left)
            elif left:
                self.gap[instrument] = t_us
            if any(a[0] <= self.gap.get(instrument, -math.inf) for a in self.pending.get(instrument, ())):
                named.append("?")
        self.prev[instrument] = t_us
        self.unsure.pop(instrument, None)
        return " ".join(named) or (NOT_SAID if old else NONE)

    def _swapped(self, instrument, eff, q) -> bool:
        """A row names a split that an earlier row's given ``_split`` was taken to hold, before this part of the log was
        read. That one held another of the same ratio, then, or it is asked about."""
        for i, (a, b, e, v) in enumerate(self.guessed.get(instrument, ())):
            if (e, v) == (eff, q):
                del self.guessed[instrument][i]
                other = next((x for x in self.pending.get(instrument, ()) if x[2] == q and a < x[0] <= b), None)
                if other is not None:
                    self.pending[instrument].remove(other)
                    self.applied[instrument].append((other[0], q))
                else:
                    self.given.setdefault(instrument, []).append((a, b, q))
                    self.gap[instrument] = max(b, self.gap.get(instrument, -math.inf))
                return True
        return False

    def replayed(self, instrument) -> None:
        """After a log's rows: what is left of the actions and is late may be in a ``_split`` nothing explains."""
        for e, _, q in self.pending.get(instrument, ()):
            self._doubt(instrument, e, q)

    def replay_untimed(self, of, effective, split) -> None:
        """One instrument's log without its rows' times: ``of``, the rows' `_split_of`, names the splits applied. An
        older log doesn't, and no row says when it was, so a split due on the next row is asked about."""
        self.seed(None, effective, split)
        for words in of:
            for word in (words or "").split():
                if word in ("?", NONE):
                    continue
                e, q = word.lstrip("=").split(":")
                if e != "?":
                    a = float(e), float(q)
                    self.applied.setdefault(None, []).append(a)
                    hit = next((x for x in self.pending.get(None, ()) if (x[0], x[2]) == a), None)
                    if hit is not None:
                        self.pending[None].remove(hit)
        self.unsure[None] = None

    def check_table(self, instrument, effective, split, label) -> None:
        """Refuse a warmup's table that corrects a split still to come, or one applied (``_check_pending``,
        ``_check_applied``), for a program that doesn't adjust prices. A split from before the first row is neither;
        state from before 0.9 doesn't say when that was, so its applied splits aren't compared."""
        first, last = self.first.get(instrument), self.prev.get(instrument, -math.inf)
        waiting = [(e, q) for e, _, q in self.pending.get(instrument, ())]
        applied = list(self.applied.get(instrument, ()))
        table = [(float(e), float(q)) for e, q in zip(effective, split) if q != 1.0]
        new = [a for a in _less(table, waiting + applied) if first is None or a[0] > first]
        if first is not None:
            _check_applied(_less([a for a in applied if a[0] > first], table), [a for a in new if a[0] <= last], new,
                           "split", label)
        _check_pending(_less(waiting, table), new, "split", label)

    def seed(self, instrument, effective, split, known=None) -> None:
        """The actions of a warmup's table, kept as if pushed, in the table's order: all before the instrument's first
        row, and after it those not absorbed by that row, applied or pending. One effective by the last row that isn't
        is late, and applies on the next row; ``peek`` asks when it may have been applied. A table fed again (a warmup
        in chunks) adds none twice: each (effective, q) is kept as many times as the table has it, counting those
        already applied or pending, so a row the table really gives twice still applies twice, as in a backtest."""
        last, first = self.prev.get(instrument, -math.inf), self.first.get(instrument, -math.inf)
        have: dict = {}
        for a in [(e, q) for e, _, q in self.pending.get(instrument, ())] + list(self.applied.get(instrument, ())):
            have[a] = have.get(a, 0) + 1
        seen: dict = {}
        for i, (e, q) in enumerate(zip(effective, split)):
            e, q = float(e), float(q)
            if q == 1.0:
                continue
            seen[(e, q)] = seen.get((e, q), 0) + 1
            if seen[(e, q)] <= have.get((e, q), 0):
                continue
            by = -math.inf if known is None else float(known[i])
            if e <= first or max(e, by) <= self.settled.get(instrument, -math.inf) or (
                    e <= last and (e, q) not in self.named.get(instrument, ()) and self._explains(instrument, e, q)):
                self.applied.setdefault(instrument, []).append((e, q))
                continue
            self._doubt(instrument, e, q)
            self.pending.setdefault(instrument, []).append((e, self._n, q))
            if known is not None:
                self.known[self._n] = float(known[i])
            self._n += 1
        self._dump()

    def derive(self, name, instrument, t_us, rows, reported, warmup=False) -> float:
        """The broker's input ``name``, ``_split`` or ``_cash``, of ``instrument``'s row at ``t_us`` (``peek``)."""
        return (self.cash if name == "_cash" else self).peek(instrument, t_us, rows, reported, warmup)

    def peek(self, instrument, t_us, rows, reported, warmup=False) -> float:
        """The ``_split`` of ``instrument``'s row at ``t_us``, without committing it: every split pushed and not yet
        applied that is effective by then (one pushed after its own row, late, on the next row); none on the
        instrument's first row, which absorbs them. An ``unsure`` instrument's row with an action due is refused:
        also one that has ``reported`` when the live object has had more ``rows`` than these know of."""
        unsure = instrument in self.unsure or (reported and self.rows != rows)
        due = sorted(a for a in self.pending.get(instrument, ()) if a[0] <= t_us)
        if due and (unsure or due[0][0] <= self.gap.get(instrument, -math.inf)):
            from .orders import MissingActionsError
            raise MissingActionsError(_unsure_error(instrument, t_us, due, warmup))
        if unsure or self.prev.get(instrument) is None:
            return 1.0
        q = 1.0
        for _, _, v in due:
            q = q * v
        return q

    def commit(self, instrument, t_us, given=None, of=None, cash=None, cash_of=None) -> str:
        """The row at ``t_us`` was accepted: what is now effective is applied (or absorbed, on the first row).
        ``given``: its ``_split``, which may hold splits these don't know of, pushed later or never. Returns the log's
        `_split_of` for the row, ``-`` for none: each split applied on it, ``effective:q``, after ``=`` one that the given
        ``_split`` says was applied before; ``?:q``, a factor given that nothing pushed explains; ``?``, a row copied
        from an older log that leaves a split in doubt. ``cash`` and ``cash_of``: its ``_cash``, if it
        was given, and its `_cash_of`; the log's is then ``cash.said``."""
        if self.cash is not None:
            self.cash.commit(instrument, t_us, cash, cash_of)
        before = self.prev.get(instrument)
        if self.replaying and before is not None:
            return self._replay(instrument, before, t_us, given, of)
        if before is None and instrument not in self.unsure:
            self.first[instrument] = t_us
        if given is not None and (instrument in self.unsure or before is not None
                                  and before <= self.gap.get(instrument, -math.inf)):
            self.settled[instrument] = t_us
        due = sorted(a for a in self.pending.get(instrument, ()) if a[0] <= t_us)
        asked = bool(due) and (instrument in self.unsure or due[0][0] <= self.gap.get(instrument, -math.inf))
        words = []
        if before is None and instrument in self.unsure:
            before = -2.0 ** 53  # there were rows, at times not known
        if before is not None:
            product = math.prod(q for _, _, q in due)
            here = due
            if given is not None and not math.isclose(given, product, rel_tol=1e-9):
                if asked:  # the answer: the product of those not applied yet
                    here = (_guess(due, given, math.inf, {}) or []) if given != 1.0 else []
                    left = 1.0 if here or given == 1.0 else given
                else:  # it covers the splits known, and what is left of it is for others
                    left = given / product
                    if not _fits(product, given):  # it goes against them: a split pushed later is asked about
                        self.gap[instrument] = t_us
                if left != 1.0:
                    self.given.setdefault(instrument, []).append((before, t_us, left))
                    words.append(f"?:{left!r}")
            words = [_word(e, q) for e, _, q in here] + ["=" + _word(a[0], a[2]) for a in due if a not in here] + words
            for e, _, q in (a for a in due if a not in here):  # applied before: perhaps by a `_split` given then
                self._explains(instrument, e, q)
            if asked and here and given is not None and given != 1.0:
                words.append("?")  # the answer fits these, but may be for a split not pushed yet
                self.gap[instrument] = t_us
        self.prev[instrument] = t_us
        if instrument in self.unsure:
            del self.unsure[instrument]
            self.gap[instrument] = t_us
        if due:
            self.applied.setdefault(instrument, []).extend((e, q) for e, _, q in due)
            self.pending[instrument] = [a for a in self.pending[instrument] if a[0] > t_us]
        self._dump()
        return " ".join(words) or NONE


class LiveDividends:
    """Design 0020, phase 4: the dividends of ``LiveSplits``' actions, kept to derive the bar's ``_cash`` by the rules
    of its ``_split``, with sums for products: those effective after the instrument's previous row and at or before
    this one, as ``weir.actions.cash_rows`` sums a backtest's; the first row absorbs; one pushed after its row is paid
    on the next; and a row where one may have been paid already is refused until it is given its ``_cash``. A dividend
    counts on the shares of its own day: on a row it is divided by the splits that take effect after it by then,
    applied on an earlier row or not. A log's `_cash_of` names the dividends each row paid (``commit``); without it
    ``warmup`` matches each row's ``_cash`` with those due, as it does an older log's ``_split``."""

    TABLES = ("pending", "applied", "given", "gap", "settled")

    def __init__(self, splits):
        self.splits = splits     # the instruments' last and first rows, and which are unsure, are the splits'
        self.pending: dict = {}  # as LiveSplits' own, with the cash per share of the dividend's own day for ``q``
        self.applied: dict = {}
        self.given: dict = {}    # and here what of a row's given `_cash`, per share trading on it, nothing explains
        self.gap: dict = {}
        self.settled: dict = {}
        self.replaying = False   # while a warmup feeds rows that give their own `_cash`
        self.said = NONE         # the `_cash_of` of the last row committed
        self.named: dict = {}    # as LiveSplits' own, while a log is replayed
        self.guessed: dict = {}
        self.unnamed: dict = {}  # and the time of an instrument's last row without a `_cash_of`

    def state(self) -> dict:
        lists = {n: [[k, *v] for k, vs in getattr(self, n).items() for v in vs] for n in self.TABLES[:3]}
        return {**lists, **{n: [[k, t] for k, t in getattr(self, n).items()] for n in self.TABLES[3:]}}

    def load(self, state) -> None:
        for n, width in zip(self.TABLES[:3], (3, 2, 3)):
            table: dict = {}
            for k, *v in state[n]:
                if len(v) != width:
                    raise ValueError(f"{n} has a row of {len(v)}")
                table.setdefault(_key(k), []).append(tuple(int(x) if n == "pending" and i == 1 else _finite(x)
                                                           for i, x in enumerate(v)))
            setattr(self, n, table)
        for n in self.TABLES[3:]:
            setattr(self, n, {_key(k): _finite(t) for k, t in state[n]})

    def saved(self) -> tuple:
        return tuple({k: list(v) if isinstance(v, list) else v for k, v in getattr(self, n).items()}
                     for n in self.TABLES)

    def put_back(self, saved) -> None:
        for n, table in zip(self.TABLES, saved):
            setattr(self, n, table)

    def _keep(self, instrument, eff, d) -> None:
        self.pending.setdefault(instrument, []).append((eff, self.splits._n, d))
        self.splits._n += 1

    def settle(self, instrument, last, acts) -> None:
        """As ``LiveSplits.settle``: ``acts``, the dividends the engine still holds."""
        mine = [(e, d) for e, _, d in self.pending.pop(instrument, ())]
        left: list = []
        for a in acts:
            if left.count(a) < max(1, mine.count(a)):
                left.append(a)
        gone = [a for a in mine if a not in left]
        if gone:
            self.applied.setdefault(instrument, []).extend(gone)
        for e, d in left:
            self._keep(instrument, e, d)
        if last is not None:
            self.gap[instrument] = last

    def announced(self, instrument, acts) -> None:
        """As ``LiveSplits.announced``."""
        known = [(e, d) for e, _, d in self.pending.get(instrument, ())] + list(self.applied.get(instrument, ()))
        for a in acts:
            if a not in known:
                known.append(a)
                self._keep(instrument, *a)
                last = self.splits.prev.get(instrument, -math.inf)
                if a[0] <= last:
                    self.gap[instrument] = last

    def _on(self, instrument, t_us, acts) -> list:
        """The dividends ``acts``, ``[(effective, push order, d)]``, in the order they are summed on the row at
        ``t_us``, each per share trading on it (``weir.actions.splits_later``)."""
        from .actions import splits_later
        sp = self.splits
        due = sorted([(e, n, d, 1.0) for e, n, d in acts]
                     + [(e, n, 0.0, q) for e, n, q in sp.pending.get(instrument, ()) if e <= t_us]
                     + [(e, -1, 0.0, q) for e, q in sp.applied.get(instrument, ()) if e <= t_us])
        later = splits_later([a[0] for a in due], [a[3] for a in due])
        return [(e, n, d / q) for (e, n, d, _), q in zip(due, later) if d != 0.0]

    def _due(self, instrument, t_us) -> list:
        return self._on(instrument, t_us, [a for a in self.pending.get(instrument, ()) if a[0] <= t_us])

    def duplicate(self, instrument, eff, d, label) -> bool:
        pending = (eff, d) in [(e, v) for e, _, v in self.pending.get(instrument, ())]
        if not pending and (eff, d) not in self.applied.get(instrument, ()):
            return False
        warnings.warn(f"W0219: a dividend of {d:g} for `{label}` effective at {_iso_us(eff)} "
                      f"{'is pending' if pending else 'was paid'} already: this push repeats it and is "
                      "ignored (a dividend is paid once; push an action only once, also after a restore or a warmup "
                      "with its table, and two equal dividends on one date as one, of their sum)", _warning(),
                      stacklevel=5)
        return True

    def push(self, instrument, eff, d, label):
        """A dividend pushed: warned W0917 if it is late. Returns what keeps it, called once nothing can refuse it."""
        sp = self.splits
        if eff <= sp.first.get(instrument, -math.inf) or self._row_with(instrument, eff, d) is not None:
            def keep():
                self._explains(instrument, eff, d)
                self.applied.setdefault(instrument, []).append((eff, d))  # absorbed, or in the `_cash` its row gave
            return keep
        prev = sp.prev.get(instrument)
        if prev is not None and self.gap.get(instrument, -math.inf) < eff <= prev and not self._doubtful(
                instrument, eff, d):
            warnings.warn(f"W0917: a dividend of `{label}` effective at {_iso_us(eff)} was pushed after that row was "
                          "processed: the broker pays it on the next row, on the position held then, counted in the "
                          "shares of its own day, and `live.log`'s "
                          "`_cash` says so (pass `_cash=` on the ex-date's own update to pay it on its bar)", _warning(),
                          stacklevel=5)

        def keep():
            self._doubt(instrument, eff, d)
            self._keep(instrument, eff, d)
        return keep

    def contradicts(self, instrument, eff, d, label) -> None:
        for a, b, left in self.given.get(instrument, ()):
            if a < eff <= b and b > self.gap.get(instrument, -math.inf) and not self._part(instrument, eff, d, b, left):
                split = next((q for _, at, q in self.splits.given.get(instrument, ()) if at == b), None)
                raise ValueError(f"the dividend of {d:g} for `{label}` effective at {_iso_us(eff)} contradicts the "
                                 f"`_cash` given on its row, at {_iso_us(b)}: {left:g} of that isn't explained by the "
                                 "dividends pushed, and this one is more. Nothing was changed" + (
                                     "" if split is None else f". That row's `_split` has a split of {split:g} that "
                                     "wasn't pushed: `_cash` is per share after it, so if the dividend came before the "
                                     "split, push the split first, then the dividend"))

    def _part(self, instrument, eff, d, b, left) -> bool:
        """Whether a dividend can be one of those that make up ``left`` of the ``_cash`` given on the row at ``b``."""
        paid = self._on(instrument, b, [(eff, 0, d)])[0][2]
        return paid <= left or _same_sum(left, [(eff, paid)])

    def _row_with(self, instrument, eff, d):
        """The index of the row in whose given ``_cash`` a dividend is (``LiveSplits._explains``), or None."""
        return next((i for i, (a, b, left) in enumerate(self.given.get(instrument, ())) if a < eff <= b
                     and b > self.gap.get(instrument, -math.inf) and self._part(instrument, eff, d, b, left)), None)

    def _explains(self, instrument, eff, d) -> bool:
        i = self._row_with(instrument, eff, d)
        if i is None:
            return False
        rows = self.given[instrument]
        a, b, left = rows[i]
        paid = self._on(instrument, b, [(eff, 0, d)])[0][2]
        rows[i:i + 1] = [] if _same_sum(left, [(eff, paid)]) else [(a, b, left - paid)]
        return True

    def _doubtful(self, instrument, eff, d) -> bool:
        """Whether a late dividend may have been paid already (``LiveSplits._doubt``)."""
        last = self.splits.prev.get(instrument)
        if last is None or eff > last:
            return False
        return instrument not in self.splits.first or any(
            eff <= a and self._part(instrument, eff, d, b, left) for a, b, left in self.given.get(instrument, ()))

    def _doubt(self, instrument, eff, d) -> None:
        if self._doubtful(instrument, eff, d):
            self.gap[instrument] = max(eff, self.gap.get(instrument, -math.inf))

    def seed(self, instrument, effective, cash, known) -> None:
        """The dividends of a warmup's table (``LiveSplits.seed``), after its splits."""
        sp = self.splits
        last, first = sp.prev.get(instrument, -math.inf), sp.first.get(instrument, -math.inf)
        have: dict = {}
        for a in [(e, d) for e, _, d in self.pending.get(instrument, ())] + list(self.applied.get(instrument, ())):
            have[a] = have.get(a, 0) + 1
        seen: dict = {}
        for e, d, by in zip(map(float, effective), map(float, cash), map(float, known)):
            if d == 0.0:
                continue
            seen[(e, d)] = seen.get((e, d), 0) + 1
            if seen[(e, d)] <= have.get((e, d), 0):
                continue
            if e <= first or max(e, by) <= self.settled.get(instrument, -math.inf) or (
                    e <= last and (e, d) not in self.named.get(instrument, ()) and self._explains(instrument, e, d)):
                self.applied.setdefault(instrument, []).append((e, d))
                continue
            self._doubt(instrument, e, d)
            sp.known[sp._n] = by
            self._keep(instrument, e, d)
        sp._dump()

    def peek(self, instrument, t_us, rows, reported, warmup=False) -> float:
        """The ``_cash`` of ``instrument``'s row at ``t_us`` (``LiveSplits.peek``)."""
        sp = self.splits
        unsure = instrument in sp.unsure or (reported and sp.rows != rows)
        due = self._due(instrument, t_us)
        if due and (unsure or due[0][0] <= self.gap.get(instrument, -math.inf)):
            from .orders import MissingActionsError
            raise MissingActionsError(_unsure_error(instrument, t_us, due, warmup, cash=True))
        out = 0.0
        if unsure or sp.prev.get(instrument) is None:
            return out
        for _, _, d in due:
            out = out + d
        return out

    def commit(self, instrument, t_us, given, of=None) -> None:
        """The row at ``t_us`` was accepted (``LiveSplits.commit``, which calls this before it moves on itself). ``said`` is
        then the log's `_cash_of` for the row, in `_split_of`'s words: each dividend paid on it, ``effective:cash``, per
        share of its own day; after ``=`` one that the given ``_cash`` left out, paid before or not to be paid; ``?:cash``,
        what is given per share trading on the row that nothing pushed explains; ``?``, a row that leaves one in doubt."""
        sp = self.splits
        before, unsure = sp.prev.get(instrument), instrument in sp.unsure
        due = self._due(instrument, t_us)
        gap = self.gap.get(instrument, -math.inf)
        if self.replaying and before is not None:
            self.said = self._replay(instrument, before, t_us, given, due, of)
            return
        if given is not None and (unsure or before is not None and before <= gap):
            self.settled[instrument] = t_us
        asked = bool(due) and (unsure or due[0][0] <= gap)
        if before is None and unsure:
            before = -2.0 ** 53  # there were rows, at times not known
        here, words, none = due, [], []
        if before is not None and given is not None:
            if not _same_sum(given, [(e, d) for e, _, d in due]):
                if asked:  # the answer: the sum of those not paid yet
                    here = _guess(due, given, math.inf, {}, _same_sum) if given != 0.0 else []
                    left = 0.0 if here else given
                else:  # it covers the dividends known, and what is left of it is for others
                    left = given - math.fsum(d for _, _, d in due)
                    if left < 0.0:  # it goes against them: a dividend pushed later is asked about
                        self.gap[instrument] = t_us
                        words.append("?")
                        some = _guess(due, given, math.inf, {}, _same_sum) if given != 0.0 else []
                        none = [a for a in due if a not in some]
                if left > 0.0:
                    self.given.setdefault(instrument, []).append((before, t_us, left))
                    words.append(f"?:{left!r}")
            for a in self.pending.get(instrument, ()):  # paid before: perhaps in a `_cash` given then
                if a[0] <= t_us and a[1] not in [n for _, n, _ in here]:
                    self._explains(instrument, a[0], a[2])
            if asked and here and given != 0.0:
                self.gap[instrument] = t_us  # the answer fits these, but may be for one not pushed yet
                words.append("?")
        if unsure:
            self.gap[instrument] = t_us
        if before is None:
            self.said = NONE
        else:
            paid, name = [a[1] for a in here if a not in none], {n: _word(e, d) for e, n, d in self.pending.get(instrument, ())}
            self.said = " ".join([name[n] for n in paid] + ["=" + name[n] for _, n, _ in due if n not in paid]
                                 + words) or NONE
        self._pay(instrument, due)

    def _pay(self, instrument, done) -> None:
        numbers = {n for _, n, _ in done}
        if numbers:
            acts = self.pending[instrument]
            self.applied.setdefault(instrument, []).extend((e, d) for e, n, d in sorted(acts) if n in numbers)
            self.pending[instrument] = [a for a in acts if a[1] not in numbers]

    def _replay(self, instrument, before, t_us, given, due, of) -> str:
        """A log's row. ``of``, its `_cash_of`, names the dividends it paid; an older log has none (None), and the
        dividends due that its ``_cash`` is the sum of were paid on it. The others stay pending, as in the process that
        wrote the log (one pushed after its row is paid on a later one). Money that fits none of them, or that an earlier
        row may have paid, leaves them in doubt. Returns the `_cash_of`."""
        later, words = self.named.get(instrument, []), []
        rest = given or 0.0
        if of is not None:
            rest = 0.0
            for word in of.split():
                e, d = word.lstrip("=").split(":") if word != "?" else ("?", None)
                if d is None:  # in doubt there, or an answer that may be for one not pushed yet
                    self.gap[instrument] = t_us
                    continue
                if e == "?":
                    rest = float(d)
                    continue
                a = float(e), float(d)
                words.append(word)
                if word[0] != "=" and a in later:
                    later.remove(a)
                hit = next((x for x in self.pending.get(instrument, ()) if (x[0], x[2]) == a), None)
                if hit is not None:
                    self.pending[instrument].remove(hit)
                elif word[0] == "=" and a in self.applied.get(instrument, ()) or self._swapped(instrument, *a):
                    continue
                self.applied.setdefault(instrument, []).append(a)
            due = [x for x in self._due(instrument, t_us) if x[0] > before]  # pushed later, for this row's `_cash`
        names = {n: (e, d) for e, n, d in self.pending.get(instrument, ())}
        free = [(e, n, names[n][1]) for e, n, _ in due]
        free = [a[1] for a in _without(free, later)]  # not those that rows still to come name
        due = [x for x in due if x[1] in free]
        if rest and of is not None:  # what the row said nothing pushed explained: those pushed later are in it, as live
            self.given.setdefault(instrument, []).append((before, t_us, rest))
            done = [x for x in sorted(due, key=lambda x: x[1]) if self._explains(instrument, *names[x[1]])]
            left = next((x for a, b, x in self.given[instrument] if b == t_us), 0.0)
            if left and len(done) < len(due):
                self.gap[instrument] = t_us
            words += [_word(*names[n]) for _, n, _ in done] + ([f"?:{left!r}"] if left else [])
        elif rest:
            blocked = any(a[0] <= b and a[2] <= left for a in due for _, b, left in self.given.get(instrument, ()))
            done = [] if blocked else _guess(due, rest, t_us, self.splits.known, _same_sum)
            words = [_word(*names[n]) for _, n, _ in done] or [f"?:{rest!r}"]
            if not done:
                self.given.setdefault(instrument, []).append((before, t_us, rest))
                if due:
                    self.gap[instrument] = t_us
        else:
            done = []
        self.guessed.setdefault(instrument, []).extend((before, t_us, *names[n]) for _, n, _ in done)
        self._pay(instrument, done)
        if of is None:
            self.unnamed[instrument] = t_us
            return " ".join(words) or NOT_SAID
        return " ".join(words + ["?"] * ("?" in of.split())) or NONE

    def _swapped(self, instrument, eff, d) -> bool:
        """``LiveSplits._swapped``: a row names a dividend that an earlier row's given ``_cash`` was taken to hold."""
        for i, (a, b, e, v) in enumerate(self.guessed.get(instrument, ())):
            if (e, v) == (eff, d):
                del self.guessed[instrument][i]
                other = next((x for x in self.pending.get(instrument, ()) if x[2] == d and a < x[0] <= b), None)
                if other is not None:
                    self.pending[instrument].remove(other)
                    self.applied[instrument].append((other[0], d))
                else:
                    self.given.setdefault(instrument, []).append((a, b, self._on(instrument, b, [(eff, 0, d)])[0][2]))
                    self.gap[instrument] = max(b, self.gap.get(instrument, -math.inf))
                return True
        return False

    def replay_untimed(self, of) -> None:
        """``LiveSplits.replay_untimed``, after the table's dividends are seeded: ``of``, the rows' `_cash_of`."""
        for word in (w for words in of for w in (words or "").split() if w[0] != "?"):
            e, d = word.lstrip("=").split(":")
            a = float(e), float(d)
            if word[0] == "=" and a in self.applied.get(None, ()):
                continue  # an earlier row had it
            hit = next((x for x in self.pending.get(None, ()) if (x[0], x[2]) == a), None)
            if hit is not None:
                self.pending[None].remove(hit)
            self.applied.setdefault(None, []).append(a)

    def replayed(self, instrument) -> None:
        """After a log's rows: a dividend that rows without a `_cash_of` passed over though it was known by then may have
        been left out on purpose, or paid in a ``_cash`` nothing explains: asked. One announced after them is only late,
        and so is one that no row names."""
        last = self.unnamed.pop(instrument, -math.inf)
        for e, n, d in self.pending.get(instrument, ()):
            if max(e, self.splits.known.get(n, -math.inf)) <= last:
                self.gap[instrument] = max(e, self.gap.get(instrument, -math.inf))
            self._doubt(instrument, e, d)


def _same_sum(given, paid) -> bool:
    """Whether a row's ``_cash`` is the sum of the dividends ``paid``, added in any order."""
    return math.isclose(given, math.fsum(d for _, d in paid), rel_tol=1e-9)


NONE, NOT_SAID = "-", ""  # a log's `_split_of` for a row that applied no split, and for one of an older log
_SPLIT_OF = re.compile(r"-|(=?-?\d+:\d[\d.e+-]*|\?:\d[\d.e+-]*|\?)( (=?-?\d+:\d[\d.e+-]*|\?:\d[\d.e+-]*|\?))*")


def split_of(v, name="_split_of", what="splits each row applied") -> str | None:
    """A cell of a log's `_split_of`: the splits it names, "" for none, and None for a blank, a row of an older log.
    Another ``name``: a cell of its `_cash_of`, in the same words."""
    if v is None or v is _pandas().NaT or v is _pandas().NA or (isinstance(v, float) and math.isnan(v)) or (
            isinstance(v, str) and not v.strip()):
        return None
    if not isinstance(v, str) or _SPLIT_OF.fullmatch(v) is None:
        raise ValueError(f"`{name}` is {v!r}: that column of a live log names the {what}, as "
                         "`live.log` writes them, and is blank in a row of an older log. Give it as it was written, or "
                         "leave the column out")
    return "" if v == NONE else v


def cash_of(v) -> str | None:
    return split_of(v, "_cash_of", "dividends each row paid")


def names_in(cells) -> list:
    """The splits that cells of a log's `_split_of` say were applied, ``[(effective, q)]``, or its `_cash_of`'s dividends."""
    words = [w.split(":") for cell in cells if cell for w in cell.split() if w[0] not in "=?"]
    return [(float(e), float(q)) for e, q in words]


def _without(due, named) -> list:
    """``due`` without the splits ``named``, each as many times as it is named."""
    named, out = list(named), []
    for a in due:
        if (a[0], a[2]) in named:
            named.remove((a[0], a[2]))
        else:
            out.append(a)
    return out


def _fits(product, given) -> bool:
    """Whether a row's given ``_split`` can hold the splits known, whose product is ``product``, and others."""
    return math.isclose(product, 1.0, rel_tol=1e-9) or _part(product, given)


def _word(e, q) -> str:
    """A split as a log's `_split_of` names it: its ``effective`` in µs and ``q``, exactly."""
    return f"{int(e)}:{float(q)!r}"


def _part(q, factor) -> bool:
    """Whether a split ``q`` can be one of those whose product is ``factor``: all of it, or some of it the same way."""
    left = factor / q
    return math.isclose(left, 1.0, rel_tol=1e-9) or (left > 1.0 if q > 1.0 else left < 1.0)


def _guess(due, q, t_us, known, same=None) -> list:
    """Which of the splits ``due`` make up a row's ``_split`` of ``q``: the earliest, when only one set of ratios does and
    they were all known by the row's time ``t_us`` (``known``: push number -> known_at); else none, and it is asked.
    ``same``: how a set is compared with ``q``, by its product or, for dividends, its sum."""
    import itertools
    same = same or _same_product
    due = sorted(due)
    sure = [a for a in due if known.get(a[1], -math.inf) <= t_us]
    if len(due) > 8:  # too many sets to try: only all of them
        return sure if len(sure) == len(due) and same(q, [(e, v) for e, _, v in due]) else []
    ratios, found = set(), []
    for n in range(1, len(due) + 1):
        for some in itertools.combinations(due, n):
            if same(q, [(e, v) for e, _, v in some]):
                ratios.add(tuple(sorted(v for _, _, v in some)))
                if not found and all(a in sure for a in some):
                    found = list(some)
    return found if len(ratios) == 1 else []


def _unsure_error(instrument, t_us, due, warmup, cash=False) -> str:
    """Why a row with splits (``cash``: dividends) ``due`` is refused after rows Python didn't see, and what to pass
    (``LiveSplits.peek``)."""
    from .orders import CASH_INPUT, SPLIT_INPUT
    name, kind, did, total, none = ((CASH_INPUT, "dividend", "paid", "sum", 0) if cash else
                                    (SPLIT_INPUT, "split", "applied", "product", 1))
    row = f"the row{'' if instrument is None else f' of `{instrument}`'} at {_iso_us(t_us)}"
    each = [f"{q:g} (effective at {_iso_us(e)})" for e, _, q in due]
    if len(due) == 1:
        what, value = f"whether the {kind} of {each[0]} is still due on {row}", f"{due[0][2]:g} if it is, {none} if not"
    else:
        what = f"which of the {kind}s of {', '.join(each[:-1])} and {each[-1]} are still due on {row}"
        value = f"the {total} of those not {did} yet, {none} if all were"
    how = (f"Feed this row first, with its time and `{name}=`, through `update`, and warm up from the next one"
           if warmup else f"Pass `{name}=` with this row and its time")
    return (f"can't tell {what}: earlier rows went in without their time, or may have run in Rust or C, and may have "
            f"{did} {'it' if len(due) == 1 else 'some'} already. {how}: {value}")


def _same_product(q, splits) -> bool:
    """Whether the engine's product ``q`` is that of ``splits``, multiplied in any order."""
    return math.isclose(q, math.prod(v for _, v in splits), rel_tol=1e-9)


def _python_stream(live) -> tuple:
    """A live object's stream, as the Python engine holds it, and which event input is the actions. The Rust engine's
    is read from its snapshot."""
    from . import engine_py
    stream, ir = live._stream, live.signal.ir
    if not isinstance(stream, (engine_py.PyStream, engine_py.PyPanelStream)):
        program = live.signal._program(None)
        stream = (program.restore_panel if live._panel else program.restore)(stream.snapshot())
    return stream, next(i for i, spec in enumerate(ir.events) if spec.decl.actions)


def _sources(live, instrument) -> tuple:
    """The event sources of an instrument that has reported, and which of them is the actions."""
    stream, k = _python_stream(live)
    return (stream._lanes[live._lane[instrument]].sources if live._panel else stream.sources), k


def _held_cash(src) -> list:
    """``_held`` for the dividends, ``(effective, cash)``."""
    return [(float(e), float(d)) for e, d in [(a[0], a[2]) for a in src.adjust.pending]
            + [(ev[3][0], ev[3][2]) for ev in src.queue] if d != 0.0 and not e <= src.adjust.first]


def _held(src) -> list:
    """The actions ``(effective, split)`` an event source holds that its adjust kernel hasn't applied, queued or
    waiting for their ``effective``; not those its first row absorbs."""
    return [(float(e), float(q)) for e, q in [(a[0], a[1]) for a in src.adjust.pending]
            + [(ev[3][0], ev[3][1]) for ev in src.queue] if not e <= src.adjust.first]


def known_us(ev) -> np.ndarray:
    """An actions table's ``known_at`` as float µs."""
    from .clock import to_us
    return np.asarray(to_us(ev["known_at"], "known_at"), dtype=np.float64) if len(ev) else np.zeros(0)


def _only_splits(signal) -> bool:
    """Whether ``signal`` has an actions table that only its broker's ``_split`` reads: it calls ``adjusted()`` and
    doesn't use the result, and has ``splits=True``."""
    return getattr(signal, "splits", False) and signal.ir.takes_actions and not signal.ir.adjusted


def set_aside(live, k, tb):
    """A warmup's prepared table ``tb`` for event input ``k`` as the engine gets it: empty for the actions of such a
    program (``_only_splits``), which ``event_log`` then lists."""
    if not live._events.decls[k].actions or not _only_splits(live.signal):
        return tb
    live._events.aside(k, float(live._stream.event_end), [
        (None if tb.instruments is None else tb.instruments[i], tb.known_at[i], tb.values(i)) for i in range(len(tb))])
    return tb.subset([])


def held_actions(live) -> dict:
    """``LiveSplits.settle``'s ``held``, from the engine's state of a live object whose program adjusts prices: the
    actions pushed that its adjust kernels haven't applied, queued or waiting for their ``effective``."""
    stream, k = _python_stream(live)

    def of(sources):
        src = sources[k]
        return (src.h if math.isfinite(src.h) else None), _held(src), _held_cash(src)
    if not live._panel:
        return {None: of(stream.sources)}
    return {**{inst: of(lane.sources) for inst, lane in zip(live._lanes, stream._lanes)},
            **{inst: of(sources) for inst, sources in zip(live._listed, stream.listings)}}


def splits_of(live, rows) -> "LiveSplits":
    """A live object's ``LiveSplits``, from its stream's memo; ``rows`` is how many rows it has had."""
    sp = LiveSplits(live._stream, getattr(live.signal, "dividends", None) is not None)
    if live.signal.ir.adjusted and not getattr(live.signal, "futures", None):
        held = held_actions(live)
        if sp.rows != rows:
            sp.settle(held, rows)
        else:
            sp.announced(held)
    return sp


def untold(live, ev):
    """For a warmup of a live object that adjusts prices and has had rows, or pushes: its actions table ``ev`` without
    the actions its engine already has, so that a whole table given again (in chunks, or after a snapshot) applies
    each once. Those are the ones it still holds, and those known and effective by the instrument's last row that were
    applied: the event log lists what this object applied (and ``LiveSplits`` the splits), and for what a restored
    state had applied before, the engine's products of splits and of rolls say it, and for a dividend the last
    ``known_at`` the state had been given. When a product says that some were applied, but not these, the table is
    refused, as such a push is (``LiveSplits.absorbed``), and so is one that corrects an applied action. An action the
    engine was never given is left in the table, and is late, as a push is. A split or a roll still to come that the
    table gives with another value or date is refused (``_check_pending``)."""
    from .actions import effective_us, of_many, of_one
    (of_many if live._panel else of_one)(ev)
    if not len(ev):
        return ev
    stream, k = _python_stream(live)
    if not live._panel:
        sources = {None: stream.sources[k]}
    else:
        sources = {**{inst: lane.sources[k] for inst, lane in zip(live._lanes, stream._lanes)},
                   **{inst: s[k] for inst, s in zip(live._listed, stream.listings)}}
    eff, known = effective_us(ev), known_us(ev)
    gaps = live.signal.ir.gaps  # phase 5: its rolls are gaps in price, in a fourth field, and add up
    fields, nothing = (FIELDS, NOTHING) if gaps else (FIELDS[:3], NOTHING[:3])
    if gaps and "gap" not in ev:
        ev = ev.assign(gap=0.0)
    values = np.column_stack([np.asarray(ev[f], dtype=np.float64) for f in fields])
    left = values.copy()  # a row's fields still to be told: none (1, 0 and 1) leaves the row out
    of: dict = {}  # instrument -> its rows of the table
    for i, inst in enumerate(ev["instrument"].tolist() if live._panel else [None] * len(ev)):
        of.setdefault(inst, []).append(i)
    log: dict = {}  # instrument -> the actions this object's engine took, since it was made or restored
    for inst, _, _, v in live._events._log[k]:
        log.setdefault(inst, []).append(v)
    for inst, src in sources.items():
        rows = of.get(inst)
        if not rows:
            continue
        until, given, before = live._events.restored_at(live, k, inst)
        label = "actions" if inst is None else f"actions` of `{inst}"
        for j, none in enumerate(nothing):
            parts = [i for i in rows if values[i, j] != none]
            if not parts:
                continue
            waiting = [(a[0], a[j + 1]) for a in src.adjust.pending if a[j + 1] != none]
            held = waiting + [(q[3][0], q[3][j + 1]) for q in src.queue if q[3][j + 1] != none]
            past, new = [], []  # new: those the engine was never told of
            for i in parts:
                a = (eff[i], values[i, j])
                if a[0] <= src.adjust.first:  # the first row absorbed it, or would
                    left[i, j] = none
                elif known[i] <= src.h and a[0] <= src.h:
                    past.append((i, a))
                elif a in held:
                    held.remove(a)
                    left[i, j] = none
                else:
                    new.append(a)
            sp = (live._live_splits() if live._panel else _splits(live)) if j == 0 and _splitting(live) else None
            if sp is not None:  # known here, also when it is still to be asked about
                mine = list(sp.applied.get(inst, ())) + [(e, q) for e, _, q in sp.pending.get(inst, ())]
                waiting = _held(src)
            else:
                mine = [(v[0], v[j + 1]) for v in [*before, *log.get(inst, ())] if v[j + 1] != none]
            mine = _less([a for a in mine if a[0] > src.adjust.first], waiting)
            total = (src.adjust.q, None, src.adjust.r, src.adjust.g)[j]
            extra = None if total is None else _beyond(total, mine, j)
            unknown = []
            for i, a in past:
                told = mine if a in mine else held if a in held else None
                if told is None:
                    unknown.append((i, a))
                else:
                    told.remove(a)
                    left[i, j] = none
            # what the restored state can have applied: the engine keeps no sum of the dividends to compare
            told = [(i, a) for i, a in unknown if max(a[0], known[i]) <= until and known[i] <= given]
            if told and extra is not None:
                if _is_none(_beyond(extra, [a for _, a in told], j), told, j):
                    extra = none
                else:
                    told = []
            for i, _ in told:
                left[i, j] = none
            if sp is not None and told:
                sp.applied.setdefault(inst, []).extend(a for _, a in told)
            late = [a for i, a in unknown if left[i, j] != none]  # as a push is, if it isn't one applied, corrected
            _check_applied(mine, late, late if j == 1 else late + new, KINDS[j], label)
            if late and extra is not None and not _is_none(extra, [*enumerate(mine), *enumerate(late)], j):
                raise _applied_elsewhere(*late[0], label, extra, src.h, KINDS[j])
            _check_pending(held, late + new, KINDS[j], label)
    if np.array_equal(left, values):
        return ev
    keep = ~(left == nothing).all(axis=1) | (values == nothing).all(axis=1)
    return ev.assign(**dict(zip(fields, left.T)))[keep]


FIELDS, NOTHING = ("split", "cash", "roll", "gap"), (1.0, 0.0, 1.0, 0.0)  # an action's fields, and their values for none
KINDS = ("split", "dividend", "roll", "roll")


def _beyond(total, acts, j) -> float:
    """What the engine's ``total`` of field ``j`` has beyond ``acts``: a product's factor, or of gaps a sum's rest."""
    if FIELDS[j] == "gap":
        return total - math.fsum(v for _, v in acts)
    return total / math.prod(v for _, v in acts)


def _is_none(extra, acts, j) -> bool:
    """Whether ``extra`` is nothing but rounding: a factor of 1, or a sum of 0 next to the gaps of ``acts``."""
    if FIELDS[j] == "gap":
        return abs(extra) <= 1e-9 * max(1.0, math.fsum(abs(a[1]) for _, a in acts))
    return math.isclose(extra, 1.0, rel_tol=1e-9)


def _check_applied(applied, late, new, kind, label) -> None:
    """Refuse a table that corrects an action rows already processed applied: ``applied``, those known and not in the
    table, next to one of its ``new`` ones with the same date, or a ``late`` one (effective by the last row) of the same
    value. A later one of the same value is another action: a company can split 2-for-1 every year."""
    for e, v in new if applied else ():
        was = next((m for m in applied if m[0] == e or m[1] == v and (e, v) in late), None)
        if was is not None:
            raise ValueError(_corrected(kind, v, e, label, was))


def _check_pending(waiting, new, kind, label) -> None:
    """Refuse a table that corrects a split or a roll still to come: ``waiting``, those known and not in the table,
    next to its ``new`` ones, of which one has the same date or the same value. Both would apply. Not a dividend: two
    on one day, or two of one amount, are usual."""
    for e, v in new if waiting and kind != "dividend" else ():
        was = next((m for m in waiting if m[0] == e or m[1] == v), None)
        if was is not None:
            raise ValueError(f"the {kind} of {v:g} for `{label}` effective at {_iso_us(e)} isn't what was given before: one "
                             f"of {was[1]:g} effective at {_iso_us(was[0])} is still to come, which the table doesn't have, "
                             "and both would be applied. Nothing was changed. If the table corrects it, start a new live "
                             "object and warm it up with all the history and this table; if it is another action, give the "
                             "table both")


def _less(acts, others) -> list:
    """``acts`` without ``others``, each as many times as it is there."""
    out = list(acts)
    for a in others:
        if a in out:
            out.remove(a)
    return out


def _splitting(live) -> bool:
    return bool(getattr(live.signal, "splits", False))


def used(live) -> bool:
    """Whether a live object has had a row or an action pushed, or was restored from a state that may have."""
    rows = (live._lanes or live._listed) if live._panel else live._row
    return bool(rows) or any(live._events._waiting) or live._events.restored is not None


def _splits(live):
    from .orders import live_splits
    return live_splits(live)


def _corrected(kind, v, e, label, was) -> str:
    return (f"the {kind} of {v:g} for `{label}` effective at {_iso_us(e)} isn't what was applied: rows already "
            f"processed applied one of {was[1]:g} effective at {_iso_us(was[0])}, which the table doesn't have, and they "
            "can't be adjusted again. Nothing was changed. If the table corrects it, start a new live object and warm it "
            "up with all the history and this table; if it is another action, give the table both")


def _applied_elsewhere(eff, q, label, extra, last, kind="split") -> ValueError:
    return ValueError(f"the {kind} of {q:g} for `{label}` effective at {_iso_us(eff)} may have been applied already: "
                      f"this state has already applied {kind}s of {extra:g} in total that Python has no record of. Push "
                      f"only actions effective after {_iso_us(last)}; those already announced are kept. If this {kind} "
                      "was really missed, replay the history with `warmup()`")


def _plain(k):
    """An instrument's numpy label (``df["instrument"].unique()``) as the plain value JSON writes, which it equals."""
    if isinstance(k, np.generic) and isinstance(k.item(), (str, int)):
        return k.item()
    raise TypeError(f"an instrument {k!r}")


def _key(k):
    """An instrument as the memo names it: a name, a number, a tuple of them, or None for one instrument."""
    if isinstance(k, list):  # JSON's form of a tuple
        return tuple(_key(v) for v in k)
    if k is not None and not isinstance(k, (str, int, float)):
        raise TypeError(f"an instrument {k!r}")
    return k


def _finite(v) -> float:
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"a value {v!r} that isn't finite")
    return x


def _time_type():
    from .units import Time
    return Time


class _EventFeed:
    """A live panel's warmup with event tables (design 0023): each event pushed just before the first
    cross-section whose rows end at or after it, so none is late, exactly as a backtest's cursor sees it."""

    def __init__(self, live, tables, instruments):
        from . import events
        sig = live.signal
        names = [n for n, _ in sig.event_inputs]
        missing = [n for n in names if n not in tables]
        unknown = [n for n in tables if n not in names]
        if missing or unknown:
            raise KeyError(f"`{sig.name}`'s warmup takes a table for each event input {names}"
                           f"{'; missing ' + repr(missing[0]) if missing else '; unknown ' + repr(unknown[0])}")
        self.live = live
        self.tables, self.pos = [], []
        prepared = []
        for name, decl in sig.event_inputs:
            table = tables[name]
            if decl.actions:  # design 0020: the actions table in either form, as a backtest takes it
                from . import actions
                table = actions.for_program(actions.events(table), decl, sig.name)
            prepared.append(events.prepare(decl, table, single=False))
        from . import categories
        bars = {n: [math.nan] for n, _ in sig.inputs}  # a row's labels are refused one by one, as `update` does
        categories.check(sig, None, bars, prepared, live=True)
        for (name, decl), tb in zip(sig.event_inputs, prepared):
            for j, labels in (tb.labels or {}).items():  # numbered here, they would not match a later warmup's or push's
                raise TypeError(f"Category input `{decl.fields[j][0]}` of `{name}` holds labels such as "
                                f"{categories._some_label(labels)!r}: {LIVE_LABEL}")
        for (name, decl), tb in zip(sig.event_inputs, prepared):
            if decl.scope != "global":
                if tb.instruments is None:
                    raise KeyError(f"event input `{name}` is per instrument on a panel: its table needs an "
                                   "`instrument` column (or declare it `scope=\"global\"`)")
                keep = [i for i, v in enumerate(tb.instruments) if v in instruments or v in live._universe]
                if len(keep) < len(tb):
                    orphans = sorted({str(v) for v in tb.instruments} - {str(tb.instruments[i]) for i in keep})
                    warnings.warn(f"W0918: event input `{name}` has {len(tb) - len(keep)} event(s) for instrument(s) "
                                  f"with no rows and not in the universe ({', '.join(orphans[:5])}): they are never "
                                  "visible", _warning(), stacklevel=4)
                tb = tb.subset(keep)
            self.tables.append((decl, set_aside(live, len(self.tables), tb)))
            self.pos.append(0)

    def until(self, t, rows) -> None:
        """Push every event whose time the cross-section at ``t`` reaches."""
        from .events import horizons
        for k, (decl, tb) in enumerate(self.tables):
            name = self.live.signal.inputs[decl.t_input][0]
            last = max(_us(r[name], name) if name in r else _us(t, "t") for r in rows.values())
            self._push(k, horizons(decl, [last], "t")[0])

    def rest(self) -> None:
        for k in range(len(self.tables)):
            self._push(k, math.inf)

    def _push(self, k, bound) -> None:
        decl, tb = self.tables[k]
        live = self.live
        while self.pos[k] < len(tb) and tb.e[self.pos[k]] <= bound:
            i = self.pos[k]
            inst = None if tb.instruments is None else tb.instruments[i]
            if inst is not None and inst not in live._universe:
                live.add(inst)
            live._push(k, inst, float(tb.known_at[i]), tb.values(i), revisions=False)
            self.pos[k] += 1


class LivePanel(EventsMixin):
    """A signal running live on many instruments (design 0004, D6).

    ``update(t, {instrument: row})`` takes one cross-section and returns
    ``{instrument: value}`` for the instruments in it (``{instrument: {output:
    value}}`` for several outputs). A row is a dict of input values; a
    timestamp input may be left out and then takes ``t``. Timestamps must
    increase from call to call.

    ``add(inst)`` lists an instrument, ``remove(inst)`` takes it out of the
    universe (its lane stays, absent). ``log`` is a long frame of every
    cross-section sent so far, and ``signal.backtest(live.log)`` reproduces
    every output bit for bit.

    Lanes are never freed. A removed instrument keeps its lane, its kernel
    state (also in ``save_state``) and its rows in ``log``, and each
    cross-section does a little work for every lane, present or not. So
    memory and the cost of an update grow with every instrument the panel
    has ever listed, and ``log`` with every cross-section. For a universe
    that turns over for months, restart now and then: a new ``live`` with the
    current universe, warmed up (``warmup``) on enough recent history to
    fill its windows. ``warmup(panel)`` feeds a long frame through
    ``update`` one timestamp at a time; fed a log, it rebuilds a live panel's
    state (a restart by replay). ``assembler(...)`` takes per-instrument
    ticks instead.

    A signal with an event input (design 0023) takes events between
    cross-sections with ``event(name, instrument, known_at=..., **fields)``
    (no instrument for a ``scope="global"`` input); ``event_log`` records
    them as applied, and ``backtest(live.log, **live.event_log)`` reproduces
    every output. Events don't pass through the Assembler."""

    _panel = True

    def __init__(self, signal, stream, universe, clock=None):
        if isinstance(universe, (str, bytes)) or not hasattr(universe, "__iter__"):
            raise TypeError("`universe` must be a list of instruments, e.g. universe=[\"AAPL\", \"MSFT\"]")
        names = list(universe)
        seen = set()
        for inst in names:
            if inst in seen:
                raise ValueError(f"instrument {inst!r} is in the universe twice")
            self._check_name(inst)
            seen.add(inst)
        self.signal = signal
        self._stream = stream
        self._universe = dict.fromkeys(names)  # an ordered set
        self._ever = set(names)
        self._check_sleeves()
        self._lane: dict = {}  # instrument -> lane
        self._lanes: list = []  # instruments in lane order
        self._names = [n for n, _ in signal.inputs]
        self._last_us = -math.inf
        self._last_t = None
        self._ticks = 0
        self._derived = bool(signal.ir.derived)
        # the log: one entry per (timestamp, instrument) sent, column by column
        self._log_t: list = []
        self._log_inst: list = []
        self._log_cols = {n: [] for n in self._names}
        self._time_given: set = set()
        self._log_cache = None
        self._told: set = set()  # the codes about how its data is laid out that a warmup has shown
        self._events = LiveEvents(signal, clock) if signal.event_inputs else None
        self._listed: list = []  # instruments with events queued before they reported: the stream's listings
        self._watch = signal.ir.adjusted  # design 0020: the runtime checks of each instrument (W0217, W0218)
        # design 0024: the groups with too few members for a cross-sectional op so far, and those whose regression had
        # collinear exposures, which a backtest warns of (W0921, W0922); not in a snapshot, so a restored panel
        # counts from 0
        self.short_groups = self.collinear = 0
        if hasattr(stream, "reserve_lanes"):
            stream.reserve_lanes(len(names))

    # --- the universe ---------------------------------------------------------
    @staticmethod
    def _check_name(inst) -> None:
        try:
            hash(inst)
        except TypeError:
            raise TypeError(f"an instrument must be a hashable label such as a string, not {inst!r}") from None
        if inst is None or (isinstance(inst, float) and math.isnan(inst)):
            raise ValueError("an instrument can't be None or NaN")

    def _check_sleeves(self) -> None:
        """Strategies: each instrument needs a sleeve of its own (design 0004, D7)."""

    @property
    def universe(self) -> list:
        """The instruments that may report now, in the order they were given / added."""
        return list(self._universe)

    @property
    def instruments(self) -> list:
        """The instruments that have reported, in lane order (first timestamp, then name)."""
        return list(self._lanes)

    def add(self, inst) -> None:
        """List an instrument. It gets a lane with fresh state at its first
        cross-section. An instrument that was removed may come back; it keeps
        its lane and its state, as an instrument with a gap does in a backtest."""
        self._check_name(inst)
        if inst in self._universe:
            raise ValueError(f"instrument {inst!r} is already in the universe")
        self._ever.add(inst)
        try:
            self._check_sleeves()
        except ValueError:
            self._ever.discard(inst)
            raise
        self._universe[inst] = None

    def remove(self, inst) -> None:
        """Take an instrument out of the universe (a delisting, after its last
        cross-section). Its lane stays, absent from now on: its state is kept
        (so it can come back with ``add``), never freed (see the class). Events
        pushed for an instrument that never reported are dropped (W0918): it
        never listed, so a backtest never shows them either."""
        if inst not in self._universe:
            raise KeyError(f"instrument {inst!r} is not in the universe")
        del self._universe[inst]
        if inst in self._listed:
            self._stream.drop_listing(self._listed.index(inst))
            self._listed.remove(inst)
            warnings.warn(f"W0918: the events pushed for {inst!r}, which never reported, are dropped with it: they "
                          "are never visible", _warning(), stacklevel=2)

    def _warmup_state(self) -> tuple:
        """What a refused warmup puts back beside the stream: the logs, which only grow, and the other fields."""
        logs = [self._log_t, self._log_inst, *self._log_cols.values()]
        return logs, {"_universe": dict(self._universe), "_ever": set(self._ever), "_lane": dict(self._lane),
                      "_lanes": list(self._lanes), "_listed": list(self._listed), "_last_us": self._last_us,
                      "_last_t": self._last_t, "_ticks": self._ticks, "_time_given": set(self._time_given),
                      "short_groups": self.short_groups, "collinear": self.collinear,
                      "_log_cache": None}

    # --- one cross-section --------------------------------------------------------
    def _row(self, inst, row, t_us) -> tuple[list, list]:
        """One instrument's row as input values (before tick conversion), and
        what the log records for it. Raises before anything changes."""
        if inst not in self._universe:
            hint = "add it first with `live.add(...)`" if inst not in self._ever else "it was removed"
            raise KeyError(f"instrument {inst!r} is not in the universe; {hint}")
        if not hasattr(row, "__getitem__") or isinstance(row, (str, bytes)):
            raise TypeError(f"the row of {inst!r} must be a dict of input values, not {type(row).__name__}")
        values, logged = [], []
        for name, ty in self.signal.inputs:
            has = name in row
            if ty.is_time:
                v = _us(row[name], name) if has else t_us
                values.append(v)
                logged.append((v, has))
                continue
            if not has:
                default = self._default(name)
                if default is None:
                    raise KeyError(f"the row of {inst!r} has no input {name!r}; `{self.signal.name}` needs "
                                   f"{[n for n, ty in self.signal.inputs if not ty.is_time]}")
                v = default
            elif ty.is_category:
                v = _category(row[name], inst, name)
            else:
                v = _number(row[name], inst, name)
            values.append(v)
            logged.append((v, True))
        return values, logged

    def _default(self, name):
        """The value of an input a row may leave out (strategies: ``_delist``), or None."""
        return None

    def _check_ticks(self, inst, values) -> None:
        """One instrument's row (``_row``'s values): its prices must be on their tick grids."""
        for v, (name, ty) in zip(values, self.signal.inputs):
            if ty.tick is not None:
                try:
                    ticks.tick_count(v, ty.tick, f"{name}` of `{inst}")
                except ValueError as e:
                    raise ValueError(str(e).replace(" at row 0", "")) from None

    def _check_t(self, t) -> float:
        us = _us(t, "t")
        if us <= self._last_us:
            raise ValueError(f"timestamp {t!r} is not after the previous cross-section ({self._last_t!r}); each "
                             "update is one timestamp, and timestamps must increase")
        return us

    def update(self, t, rows: dict):
        """One cross-section: ``rows`` maps each instrument present at ``t`` to
        its row (a dict of input values). Returns ``{instrument: value}`` in
        lane order (``{instrument: {output: value}}`` for several outputs)."""
        out = self._checked_update(t, rows)
        names = self.signal.output_names
        if names is None:
            return {inst: float(v[0]) for inst, v in out.items()}
        return {inst: dict(zip(names, map(float, v))) for inst, v in out.items()}

    def _checked_update(self, t, rows: dict) -> dict:
        """``_update``, with the live contract's check for an event input (W0919)."""
        if self._events is None:
            return self._update(t, rows)
        now = self._events.now()
        out = self._update(t, rows)
        self._contract(now)
        return out

    def _update(self, t, rows: dict) -> dict:
        """The update proper: ``{instrument: outputs (k,)}`` in lane order."""
        if not hasattr(rows, "items"):
            raise TypeError("`rows` must be a dict of instrument -> row (a dict of input values)")
        t_us = self._check_t(t)
        new = [inst for inst in rows if inst not in self._lane]
        order = list(self._lanes) + _name_order(new)  # new instruments: lanes in the backtest's order
        n_lanes = len(order)
        parsed = {inst: self._row(inst, rows[inst], t_us) for inst in rows}
        self._check_lanes(n_lanes)
        present = [inst for inst in order if inst in parsed]
        n_in = len(self._names)
        cols = [np.array([parsed[inst][0][c] for inst in present], dtype=np.float64) for c in range(n_in)]
        for c, (name, ty) in enumerate(self.signal.inputs):
            if ty.tick is not None:
                try:
                    cols[c] = ticks.tick_counts(cols[c], ty.tick, name)
                except ValueError:
                    for inst in present:  # name the instrument
                        self._check_ticks(inst, parsed[inst][0])
                    raise
        if self._derived:
            cols += self.signal._derived_columns(cols)
        values = np.full((n_lanes, len(cols)), NAN)
        presence = np.zeros(n_lanes, dtype=bool)
        lane_of = {inst: j for j, inst in enumerate(order)}
        idx = np.array([lane_of[inst] for inst in present], dtype=np.intp)
        if len(idx):
            values[idx] = np.column_stack(cols) if cols else np.zeros((len(idx), 0))
            presence[idx] = True
        # design 0020, phase 3: each lane's product of the rolls before the row (a broker that splits warns W0217 for
        # rolls alone); a new lane's is 1
        r_before = ({inst: self._stream.adjust_state(self._lane[inst]).rolled() for inst in present if inst in self._lane}
                    if self._watch and self.signal.ir.splits else {})
        if self._events is None:
            out = self._stream.update(values, presence)  # rejects a cross-section before changing anything
        else:  # an instrument's events from before its first row become its new lane's
            listings = {lane_of[inst]: self._listed.index(inst) for inst in new if inst in self._listed}
            out = self._stream.update(values, presence, listings)
            self._listed = [inst for inst in self._listed if inst not in set(new)]
        self._r_before = r_before
        if self.signal.ir.hidden:  # design 0024, D9: counted, then dropped
            out = self._count_groups(out, presence)
        # accepted: commit the lanes, the clock and the log
        for inst in order[len(self._lanes):]:
            self._lane[inst] = len(self._lanes)
            self._lanes.append(inst)
        self._last_us, self._last_t = t_us, t
        self._ticks += 1
        self._record(t, present, parsed)
        if self._events is not None:
            self._sync()
        if self._watch:
            self._watch_rows(t_us, present, cols, out, lane_of)
        return {inst: out[lane_of[inst]] for inst in present}

    def _count_groups(self, out, presence):
        """Design 0024, D11: add this cross-section's groups that a cross-sectional op couldn't serve to
        ``short_groups`` and ``collinear``, and give the outputs without the hidden ones that count them."""
        from . import cs_checks
        n = self.signal.ir.n_outputs
        short, collinear = cs_checks.count(self.signal.ir, out[presence, n:].T)
        self.short_groups += short
        self.collinear += collinear
        return out[:, :n]

    def _watch_rows(self, t_us, present, cols, out, lane_of) -> None:
        """Design 0020: W0218 and W0217 for each instrument of this cross-section, as ``LiveSignal`` checks a row
        (``actions.watch``, its memory in the lane's adjust kernel, which snapshots keep) and a backtest finds
        them."""
        from . import actions
        from .engine_py import _user_stacklevel
        sig = self.signal
        close = sig._adjust_close()
        exposed = sig._exposed_outputs()
        for j, inst in enumerate(present):
            lane = lane_of[inst]
            c = None if close is None else float(sig._close_prices(cols[close[0]][j:j + 1], close[1])[0])
            e = float(sig._exposure([out[lane][k] for k in exposed])[0]) if exposed else NAN
            st = self._stream.adjust_state(lane)
            step = st.s
            if sig.ir.splits:  # design 0020, phase 3: the broker splits on its bar; only a roll is left (W0217)
                step = float(actions.roll_steps(self._r_before.get(inst, (1.0, 0.0)), st.rolled())[0])
            bad, across = actions.watch(st, st.d, step, c, e)
            at = f"`{inst}`'s row at {_iso_us(t_us)}"
            if bad:
                warnings.warn(actions.dividend_warning(sig.name, f"the dividend on {at} was"), _warning(),
                              stacklevel=_user_stacklevel())
            if across:
                warnings.warn(actions.split_warning(sig.name, f"a split or roll (on {at})"), _warning(),
                              stacklevel=_user_stacklevel())

    # --- event inputs (design 0023, phase 2) ---------------------------------------
    def event(self, name, instrument=None, /, *, known_at, period=None, revision=None, **fields) -> None:
        """Push one event of the event input ``name`` for ``instrument`` (none for a ``scope="global"`` input),
        as ``LiveSignal.event``. An instrument in the universe that hasn't reported yet keeps its events until
        its first cross-section, where they are all visible, in order (D7)."""
        ev = self._need_events()
        k = ev.input(name)
        decl = ev.decls[k]
        if decl.scope == "global":
            if instrument is not None:
                raise TypeError(f"event input `{name}` is global (one table for every instrument): push it without "
                                "an instrument")
        else:
            if instrument is None:
                raise TypeError(f"event input `{name}` is per instrument: `live.event({name!r}, instrument, ...)`")
            if instrument not in self._universe:
                hint = "add it first with `live.add(...)`" if instrument not in self._ever else "it was removed"
                raise KeyError(f"instrument {instrument!r} is not in the universe; {hint}")
        k, known, values = ev.parse(name, instrument, known_at, period, revision, fields)
        self._push(k, instrument, known, values)

    def _push(self, k, instrument, known, values, revisions=True) -> None:
        """Queue a parsed event (``revisions`` False: a validated table, see ``EventInputs.push``)."""
        if instrument is None:
            self._stream.push_event(k, None, known, values, revisions)
        elif instrument in self._lane:
            self._stream.push_event(k, self._lane[instrument], known, values, revisions)
            self._events.pushed(k, instrument, known, values)
        else:  # no lane yet: the engine keeps its events as a listing until its first cross-section
            j = self._listed.index(instrument) if instrument in self._listed else len(self._listed)
            self._stream.push_listing(j, k, known, values, revisions)
            self._events.pushed(k, instrument, known, values)
            if j == len(self._listed):
                self._listed.append(instrument)
        self._sync()

    def _instrument_of(self, k, lane):
        return None if lane is None else self._lanes[lane]

    @property
    def listing(self) -> list:
        """The instruments in the universe that haven't reported but have events queued, in the order the
        snapshot keeps them: pass it to ``load_state(..., listing=...)`` with ``instruments``."""
        return list(self._listed)

    def _check_lanes(self, n_lanes: int) -> None:
        """Strategies: no more lanes than sleeves."""

    def _record(self, t, present, parsed) -> None:
        """Append what this cross-section contained to the log: one row per
        present instrument, presence included (a present row of NaNs is a row)."""
        for inst in present:
            self._log_t.append(t)
            self._log_inst.append(inst)
            for name, (v, given) in zip(self._names, parsed[inst][1]):
                self._log_cols[name].append(v)
                if given:
                    self._time_given.add(name)
        self._log_cache = None

    # --- the log ----------------------------------------------------------------
    @property
    def log(self):
        """Every cross-section sent so far, as a long pandas DataFrame indexed by
        (timestamp, instrument): one row per instrument present at each
        timestamp (presence is a row, whatever its values), in time order and
        lane order within a timestamp. Columns are the inputs as the engine
        received them before tick conversion (a timestamp input in float
        microseconds; left out when every row took ``t``). It feeds
        ``backtest`` directly: ``signal.backtest(live.log)`` reproduces every
        live output bit for bit."""
        if self._log_cache is None:
            pd = _pandas()
            if self._log_t:
                level0 = pd.Index(self._log_t)
            else:
                level0 = pd.DatetimeIndex([])
            insts = pd.Index(self._log_inst, dtype=object, tupleize_cols=False)
            index = pd.MultiIndex.from_arrays([level0, insts], names=["timestamp", "instrument"])
            cols = {}
            for name, ty in self.signal.inputs:
                if ty.is_time and name not in self._time_given:
                    continue  # every row took `t`: the backtest reads it from the index
                cols[name] = np.array(self._log_cols[name], dtype=np.float64)
            self._log_cache = pd.DataFrame(cols, index=index)
        return self._log_cache.copy()

    # --- history -----------------------------------------------------------------
    def warmup(self, data, **events):
        """Feed a long frame (indexed by (timestamp, instrument)) through
        ``update``, one timestamp at a time, adding instruments not yet in the
        universe. Returns what ``backtest`` returns for that frame (a Series or
        DataFrame indexed like it). Fed ``old.log``, it rebuilds ``old``'s state
        bit for bit: a restart by replay. A signal with an event input takes
        each input's table by name, as ``backtest`` does (``old.event_log``
        too): each event is pushed just before the first cross-section whose
        rows end at or after it, the rest after the last one. A frame or
        table it refuses, at any row, leaves the live panel as it was: it keeps
        a copy of the state while it runs, so feed one bar with ``update``."""
        with self._undone_if_refused():
            res, long = self._feed(data, events)
            pd = _pandas()
            names = self.signal.output_names
            if names is None:
                return pd.Series(res[0], index=long.own_index, name=self.signal.name)
            return pd.DataFrame(res.T, columns=list(names), index=long.own_index, copy=False)

    _splits_by_time = False  # while a warmup feeds: whether it derives the rows' splits from their times

    def _feed(self, data, events=None):
        from . import frames, panel
        from .frames import one_column
        frames.refuse_labels(self.signal.name, data, events or {})
        if panel.kind(data, {}) != panel.LONG:
            raise TypeError("`warmup` takes a long pandas DataFrame indexed by (timestamp, instrument), "
                            "such as a live panel's `log`")
        long = panel.long(data, {})
        for name, _ in self.signal.inputs:  # before any row is taken; a column the program doesn't read may repeat
            if name in long.src:
                long.src[name] = one_column(long.src[name], name)
        if self.signal.ir.adjusted and not _splitting(self) and "actions" in (events or {}) and used(self):
            from .orders import _quiet_events  # one that splits did it with its splits (`SplitsMixin._feed`)
            events = {**events, "actions": untold(self, _quiet_events(events["actions"]))}
        g = panel.grid(long)
        level0 = long.level0
        k = self.signal.ir.n_outputs
        res = np.full((k, len(long)), NAN)
        cols = list(data.columns)
        arrays = {c: data[c].to_numpy() for c in cols}
        T = g.presence.shape[0]
        rows_of = g.rows
        feed = _EventFeed(self, events or {}, set(long.instruments)) if self._events is not None else None
        found = checks.given_panel(self.signal.inputs, long, g, self._splits_by_time)
        for ti in range(T):
            lanes = np.flatnonzero(g.presence[ti])
            longrows = rows_of[ti, lanes]
            rows = {}
            for r in longrows.tolist():
                inst = long.instruments[r]
                if inst not in self._universe:
                    self.add(inst)
                rows[inst] = {c: arrays[c][r] for c in cols}
            t = level0[int(longrows[0])]
            if feed is not None:
                feed.until(t, rows)
            out = self._update(t, rows)
            for r in longrows.tolist():
                res[:, r] = out[long.instruments[r]]
        if feed is not None:
            feed.rest()
        self.signal._given_warnings(found, False, told=self._told)
        if T:  # W0983 reads how a column begins: only the first history does
            self._told.add("W0983")
        return res, long

    @property
    def overflowed(self) -> int:
        """Fixed-point results that overflowed so far."""
        return int(getattr(self._stream, "overflowed", 0))

    # --- restarts (design 0006, D7) ---------------------------------------------
    def state_bytes(self) -> bytes:
        """Every lane's state as bytes: a panel snapshot, the same from either
        engine and from Rust's ``PanelStream::snapshot``, which Rust's
        ``PanelStream::restore`` reads. :func:`weir.load_state` restores it,
        given the lane order (:attr:`instruments`): the snapshot numbers lanes,
        it doesn't name them, so keep ``instruments`` with the bytes.

        Not in the snapshot: the ``log`` (a restored panel's log starts empty),
        and an :class:`Assembler`'s open timestamp and late ticks. Rows still
        in an Assembler haven't reached the engine: they are input, not
        state, and its deadline runs on this process's clock. ``flush()`` the
        Assembler before saving, or send those ticks again after restoring.

        With an event input (design 0023), the queued events are state, in
        the snapshot, including those of instruments that haven't reported
        yet: the snapshot numbers them too, so keep :attr:`listing` with
        the bytes as well."""
        return self._stream.snapshot()

    def save_state(self, file) -> None:
        """Write :meth:`state_bytes` to ``file`` (a path, written atomically, or a binary file object)."""
        write_state(file, self.state_bytes())

    def _restored(self, instruments, t, listing=None) -> None:
        """Take over a restored stream's lanes (``load_state``): ``instruments``
        names them in lane order; ``t``, if given, is the last cross-section's
        timestamp; ``listing`` names the instruments with events queued
        before their first cross-section (design 0023), in the saved order."""
        lanes = self._stream.lanes
        instruments = [] if instruments is None else list(instruments)
        if len(instruments) != lanes:
            raise ValueError(f"the snapshot has {lanes} lanes, but {len(instruments)} instruments were given to "
                             "name them: pass `instruments=` the saved panel's `instruments`, in lane order")
        listing = [] if listing is None else list(listing)
        queued = len(getattr(self._stream, "listings", []))
        if len(listing) != queued:
            raise ValueError(f"the snapshot holds the events of {queued} instruments that hadn't reported, but "
                             f"{len(listing)} were given to name them: pass `listing=` the saved panel's `listing`")
        for inst in instruments + listing:
            self._check_name(inst)
        if len(set(instruments + listing)) != len(instruments) + len(listing):
            raise ValueError("an instrument appears twice in `instruments` and `listing`")
        missing = [inst for inst in listing if inst not in self._universe]
        if missing:
            raise KeyError(f"instrument {missing[0]!r} of `listing` is not in the universe")
        self._listed = listing
        ever = self._ever
        self._ever = ever | set(instruments)
        try:
            self._check_sleeves()
        except ValueError:
            self._ever = ever
            raise
        self._lanes = instruments
        self._lane = {inst: j for j, inst in enumerate(instruments)}
        self._ticks = int(self._stream.ticks)
        if t is not None:
            self._last_us, self._last_t = _us(t, "t"), t
        if hasattr(self._stream, "reserve_lanes"):
            self._stream.reserve_lanes(max(lanes, len(self._universe)))

    def assembler(self, expect="universe", deadline=None, *, clock=None, on_late=None) -> "Assembler":
        """Per-instrument ticks in, closed cross-sections out (D6); see :class:`Assembler`."""
        return Assembler(self, expect=expect, deadline=deadline, clock=clock, on_late=on_late)

    def __repr__(self) -> str:
        return (f"<weir live panel {self.signal.name}: {len(self._universe)} instruments in the universe, "
                f"{len(self._lanes)} lanes, {self._ticks} cross-sections>")


@dataclass
class PanelStep:
    """One live cross-section of a strategy on many instruments: a ``Step``
    per instrument present (``step[inst]``; see ``weir.orders.Step``), and
    the account (``equity``, ``cash``: every sleeve's latest value, summed)."""
    t: object
    steps: dict
    equity: float
    cash: float

    def __getitem__(self, inst):
        return self.steps[inst]

    @property
    def values(self) -> dict:
        return {inst: s.values for inst, s in self.steps.items()}

    @property
    def intents(self) -> dict:
        """Orders to have working from the next bar, by instrument."""
        return {inst: s.intents for inst, s in self.steps.items()}

    @property
    def expected_fills(self) -> dict:
        return {inst: s.expected_fills for inst, s in self.steps.items()}

    @property
    def on_close(self) -> dict:
        return {inst: s.on_close for inst, s in self.steps.items()}


def _replay_feed(signal, data, events):
    """For ``_Seed.replay`` of a live panel's warmup: a copy of the columns of its long frame the stream reads (with
    its index, which names each row's time and instrument) and of its event tables, and a function feeding them to
    a live panel as the warmup did."""
    import copy
    names = {n for n, _ in signal.inputs}
    frame = data[[c for c in data.columns if c in names]].copy(deep=True)
    tables = copy.deepcopy(dict(events))
    return lambda live: live._feed(frame, tables)


class SplitsMixin:
    """Design 0020, phase 3: a live panel strategy's or portfolio's ``_split`` per instrument (and with phase 4's
    dividends its ``_cash``), derived from the actions pushed (``LiveSplits``) when a row leaves it out."""

    def __init__(self, signal, stream, universe, clock=None):
        self._log_of: list = []  # each logged row's `_split_of`
        self._log_cash_of: list = []  # and its `_cash_of`, with dividends
        super().__init__(signal, stream, universe, clock)
        self._check_names(self._universe)

    def add(self, inst) -> None:
        self._check_names((inst,))
        super().add(inst)

    def _restored(self, instruments, t, listing=None) -> None:
        self._check_names(instruments or ())
        super()._restored(instruments, t, listing)

    def _check_names(self, names) -> None:
        """A program that splits writes its instruments' names in the snapshot: one that can't be is refused here,
        not after its first row."""
        if not self.signal.splits:
            return
        import json
        for inst in names:
            try:
                _key(json.loads(json.dumps(inst, default=_plain)))
            except (TypeError, ValueError):
                raise ValueError(f"instrument {inst!r}: `{self.signal.name}` rescales across splits, and its live "
                                 "state names each instrument, which must be a string, a number or a tuple of "
                                 "them") from None

    # --- design 0020, phase 3: each instrument's `_split`, derived when a row leaves it out ----------------------
    _split_used = None  # while a warmup feeds: input name -> {(the row's time, instrument): the value derived for it}

    def _row(self, inst, row, t_us) -> tuple:
        from .orders import CASH_INPUT, SPLIT_INPUT, action_inputs, cash_error, split_error
        for name in action_inputs(self.signal) if hasattr(row, "keys") else ():
            if name not in row:
                row = {**row, name: self._live_splits().derive(name, inst, t_us, self._ticks, inst in self._lane,
                                                               self._split_used is not None)}
                if self._split_used is not None:
                    self._split_used[name][t_us, inst] = row[name]
        values, logged = super()._row(inst, row, t_us)
        if self.signal.splits:
            q = values[self._names.index(SPLIT_INPUT)]
            if not 0.0 < q < math.inf:  # as `orders.check_split`, before anything changes
                raise split_error(f" of `{inst}`", q)
        if CASH_INPUT in action_inputs(self.signal):
            d = values[self._names.index(CASH_INPUT)]
            if not 0.0 <= d < math.inf:
                raise cash_error(f" of `{inst}`", d)
        return values, logged

    def state_bytes(self) -> bytes:
        """``LivePanel.state_bytes``. The state of a program that splits names its instruments, and finds them again by
        comparing: a name that holds NaN equals nothing, so it is refused here."""
        def nan(v):
            return any(map(nan, v)) if isinstance(v, tuple) else isinstance(v, float) and math.isnan(v)
        for inst in self._ever if self.signal.splits else ():
            if nan(inst):
                raise ValueError(f"instrument {inst!r} holds NaN, which equals nothing: a saved state couldn't find its "
                                 "splits again. Give it another name")
        return super().state_bytes()

    def _live_splits(self) -> "LiveSplits":
        if self._splits is None:
            self._splits = splits_of(self, self._ticks)  # a restored stream's memo, if any
        return self._splits

    def _update(self, t, rows: dict) -> dict:
        """``LivePanel._update``, then the rows' splits are applied and the delisted instruments leave the universe:
        also when a warning made an error is raised after the engine has taken the rows."""
        from .orders import Strategy
        ticks_, splits = self._ticks, self._splits
        if self.signal.splits:
            self._live_splits()  # a restored memo is read before the row counts: afterwards it would look behind
        try:
            return super()._update(t, rows)
        finally:
            if self._ticks != ticks_:
                self._commit_splits(rows)  # design 0020
                delist = Strategy.DELIST_INPUT  # a portfolio's too
                for inst, row in rows.items():
                    if delist in row and _delisted(row[delist], inst, delist) and inst in self._universe:
                        self.remove(inst)  # its last bar has been sent
            else:
                self._splits = splits  # a refused row changes nothing

    def _feed(self, data, events=None):
        """``LivePanel._feed``; with splits and an actions table but no ``_split`` column, the table's actions are
        kept first (``LiveSplits.seed``), so each row's ``_split`` is the backtest's (``weir.actions.split_rows``),
        and the ones after the last row stay pending; a strategy that doesn't adjust takes the table only for it.
        The ``_split`` derived for each row joins the long table's columns: the result's trades need it. With
        dividends, ``_cash`` the same way."""
        from .orders import CASH_INPUT, CASH_OF, SPLIT_INPUT, SPLIT_OF, _quiet_events, action_inputs
        from .panel import named
        events = dict(events or {})
        told = events.get("actions")  # with the dividends the engine has been told of: the account may not have been
        if self.signal.splits and "actions" in events:
            if self.signal.ir.adjusted and used(self):
                events["actions"] = untold(self, _quiet_events(events["actions"]))
        given = SPLIT_INPUT in getattr(data, "columns", ())  # the rows say which splits they applied (a live log)
        if self.signal.splits and given and SPLIT_OF in data.columns:
            cells: dict = {}
            for inst, v in zip(data.index.get_level_values(1), data[SPLIT_OF]):
                cells.setdefault(inst, []).append(split_of(v))
            self._live_splits().named = {inst: names_in(v) for inst, v in cells.items()}
        pays = CASH_INPUT in action_inputs(self.signal) and CASH_INPUT in getattr(data, "columns", ())
        if pays and CASH_OF in data.columns:
            cells = {}
            for inst, v in zip(data.index.get_level_values(1), data[CASH_OF]):
                cells.setdefault(inst, []).append(cash_of(v))
            self._live_splits().cash.named = {inst: names_in(v) for inst, v in cells.items()}
        if self.signal.splits and "actions" in events:
            table = events["actions"] if self.signal.ir.takes_actions else events.pop("actions")
            ev = _quiet_events(table)
            from .actions import effective_us, of_many, strangers
            if not self.signal.ir.takes_actions:  # an event input is checked where it is read, in these words
                of_many(ev)
                if getattr(getattr(data, "index", None), "nlevels", 1) == 2:  # any other is refused where it is read
                    strangers(ev, {*data.index.get_level_values(1), *self._universe}, where="and not in the universe",
                              then="they are applied only if the instrument joins", level=4)
            eff = effective_us(ev)
            q = np.asarray(ev["split"], dtype=np.float64)
            insts = ev["instrument"].to_numpy() if "instrument" in ev else None
            known = known_us(ev)
            sp = self._live_splits()
            for inst in ([None] if insts is None else _pandas().unique(insts)):
                mine = np.ones(len(eff), dtype=bool) if insts is None else named(insts, inst)
                if not self.signal.ir.adjusted:  # `untold` did, for one that adjusts prices
                    sp.check_table(inst, eff[mine], q[mine], f"actions` of `{inst}")
                sp.seed(inst, eff[mine], q[mine], known[mine])
            if sp.cash is not None:
                ev = _quiet_events(told)
                eff, d, known = effective_us(ev), np.asarray(ev["cash"], dtype=np.float64), known_us(ev)
                insts = ev["instrument"].to_numpy() if "instrument" in ev else None
                for inst in ([None] if insts is None else _pandas().unique(insts)):
                    mine = np.ones(len(eff), dtype=bool) if insts is None else named(insts, inst)
                    sp.cash.seed(inst, eff[mine], d[mine], known[mine])
        if not self.signal.splits:
            return super()._feed(data, events)
        missing = [n for n in action_inputs(self.signal) if n not in getattr(data, "columns", ())]
        if pays:
            dividends = self._live_splits().cash
            dividends.replaying = True
            try:
                fed = self._feed_rows(data, events, given, missing)
            finally:
                dividends.replaying, dividends.named = False, {}
            for inst in self._lanes:
                dividends.replayed(inst)
            self._live_splits()._dump()
            return fed
        return self._feed_rows(data, events, given, missing)

    def _feed_rows(self, data, events, given, missing) -> tuple:
        """The rows of ``_feed``. ``given``: they say their ``_split``; ``missing``: the broker's inputs they leave out."""
        sp = self._live_splits()
        self._split_used = {n: {} for n in missing} if missing else None
        waiting = {} if given else sp.pending  # from the table, or pushed before
        self._splits_by_time = bool(waiting.get(None)) or any(
            waiting.get(inst) for inst in {*data.index.get_level_values(1)}) if waiting else False
        sp.replaying = given
        try:
            res, long = super()._feed(data, events)
            for n in missing:
                long.src[n] = np.array([self._split_used[n][float(t), inst] for t, inst in
                                        zip(long.us, long.instruments)], dtype=float)
        finally:
            self._split_used = None
            self._splits_by_time = False
            sp.replaying = False
        if given:
            sp.named = {}
            for inst in self._lanes:
                sp.replayed(inst)
            sp._dump()
        return res, long

    def event(self, name, instrument=None, /, *, known_at, period=None, revision=None, **fields) -> None:
        """``LivePanel.event``; for a strategy or portfolio whose broker splits (design 0020), an ``"actions"`` push is also kept
        to derive each instrument's ``_split`` and ``_cash`` (``LiveSplits``), and is accepted even when the strategy
        doesn't adjust prices (then only they read it)."""
        if name == "actions" and self.signal.splits:
            label = f"actions` of `{instrument}"
            adjusted = self.signal.ir.adjusted
            if instrument is None:
                raise TypeError("event input `actions` is per instrument: `live.event('actions', instrument, ...)`")
            cash = fields.get("cash", 0.0)
            if self._live_splits().duplicate(instrument, fields.get("effective"), fields.get("split", 1.0), label, cash):
                return  # W0219: not pushed to the event input either, so `event_log` replays what live did
            self._live_splits().contradicts(instrument, fields.get("effective"), fields.get("split", 1.0), label, cash)
            if adjusted and instrument in self._lane:
                self._events.parse(name, instrument, known_at, period, revision, fields)  # its checks come first
                if self._live_splits().absorbed(instrument, fields.get("effective"), fields.get("split", 1.0), self,
                                                label, cash):
                    return
            if adjusted:
                super().event(name, instrument, known_at=known_at, period=period, revision=revision, **fields)
            from .actions import DEFAULTS, GAP_DEFAULT
            f = {**DEFAULTS, **(GAP_DEFAULT if self.signal.ir.gaps else {}), **fields}
            unknown = [k for k in f if k not in ("effective", "split", "cash", "roll")
                       and not (k == "gap" and self.signal.ir.gaps)]  # a back-adjusting program's difference roll
            if unknown or "effective" not in f:
                raise TypeError(f"an action has the fields `effective`, `split`, `cash` and `roll`, not {sorted(f)}")
            if not adjusted and instrument not in self._universe:  # an adjusting program's push was refused above
                warnings.warn(f"W0918: an action was pushed for {instrument!r}, which is not in the universe: it is "
                              "applied only if the instrument joins. Check the instrument labels", _warning(),
                              stacklevel=3)
            pushed = self._live_splits().push(instrument, known_at, f["effective"], f["split"], f["cash"], f["roll"],
                                              label, checked=adjusted, gap=f.get("gap"))
            if _only_splits(self.signal):
                self._events.aside(self._events.input(name), float(self._stream.event_end), [pushed])
            return
        super().event(name, instrument, known_at=known_at, period=period, revision=revision, **fields)

    def _commit_splits(self, rows) -> None:
        if self.signal.splits:  # the rows' `_split` are committed with them
            self._live_splits().catch_up(self._ticks - 1, self._lanes)
            self._live_splits().took(self._ticks)
            from .orders import CASH_INPUT, CASH_OF, SPLIT_INPUT, SPLIT_OF
            of, paid = {}, {}
            for inst, row in rows.items():
                q, d = (row.get(n) if hasattr(row, "get") else None for n in (SPLIT_INPUT, CASH_INPUT))
                words = split_of(row[SPLIT_OF]) if hasattr(row, "keys") and SPLIT_OF in row else None
                names = cash_of(row[CASH_OF]) if d is not None and CASH_OF in row else None
                sp = self._live_splits()
                of[inst] = sp.commit(inst, self._last_us, None if q is None else float(q), words,
                                     None if d is None else float(d), names)
                paid[inst] = None if sp.cash is None else sp.cash.said
            if self.signal.dividends is not None:
                self._log_cash_of += [paid[inst] for inst in self._log_inst[len(self._log_of):]]
            self._log_of += [of[inst] for inst in self._log_inst[len(self._log_of):]]
            self._log_cache = None

    @property
    def log(self):
        """``LivePanel.log``; for a program whose broker splits, with a column `_split_of` that names the splits each row
        applied (``LiveSplits.commit``), and with dividends `_cash_of`, those each row paid, so that
        ``warmup(live.log, actions=...)`` needn't guess. A backtest doesn't read them."""
        from .orders import CASH_OF, SPLIT_OF
        out = super().log
        if self.signal.splits:
            out[SPLIT_OF] = np.array(self._log_of, dtype=object)
        if self.signal.dividends is not None:
            out[CASH_OF] = np.array(self._log_cash_of, dtype=object)
        return out

    def _warmup_state(self) -> tuple:
        logs, fields = super()._warmup_state()
        return [*logs, self._log_of, self._log_cash_of], fields


class LivePanelStrategy(SplitsMixin, LivePanel):
    """A strategy with sleeves running live on many instruments (design 0004,
    D6/D7): one broker and sleeve per instrument, the account summed.

    ``update`` returns a :class:`PanelStep`; its intents and expected fills
    carry the client order id (``id``; see ``weir.orders.Step``). A row may carry ``_delist=True``
    on an instrument's last bar (default False): its position is closed at
    that bar's close, and the instrument leaves the universe after the
    update. ``warmup`` returns a ``PanelResult``."""

    def __init__(self, signal, stream, universe, clock=None):
        super().__init__(signal, stream, universe, clock)
        from .order_ids import program_fingerprint
        self._fp = program_fingerprint(signal)
        self._ids: dict = {}  # instrument -> its `order_ids.StrategyIds` (design 0031, D3)

    def _ids_of(self, inst, known=True):
        """The instrument's ids; not ``known`` once it took a bar whose step wasn't seen."""
        if inst not in self._ids or not known:
            from .order_ids import StrategyIds
            self._ids[inst] = StrategyIds(self.signal, self._fp, inst, known)
        return self._ids[inst]

    def _restored(self, instruments, t, listing=None) -> None:
        super()._restored(instruments, t, listing)
        for inst in self._lanes:
            self._ids_of(inst, known=False)

    def _check_sleeves(self) -> None:
        n = self.signal.sleeves
        if len(self._ever) > n:
            raise ValueError(f"`{self.signal.name}` has {n} sleeves, but the universe has had {len(self._ever)} "
                             f"instruments; each instrument needs a sleeve of its own: use `sleeves="
                             f"{len(self._ever)}` or more")

    def _check_lanes(self, n_lanes: int) -> None:
        if n_lanes > self.signal.sleeves:  # unreachable through the universe check; kept as the engine's guard
            raise ValueError(f"`{self.signal.name}` has {self.signal.sleeves} sleeves, but {n_lanes} instruments "
                             "have reported")

    def _default(self, name):
        from .orders import Strategy
        return 0.0 if name == Strategy.DELIST_INPUT else None

    def update(self, t, rows: dict) -> PanelStep:
        """One cross-section of finished bars; returns a :class:`PanelStep`."""
        from .orders import _step
        ticks_ = self._ticks
        try:
            out = self._checked_update(t, rows)
        except BaseException:
            if self._ticks != ticks_:  # a warning made an error, raised after the engine took the rows
                for inst in rows:
                    self._ids_of(inst, known=False)
            raise
        names = self.signal.output_names
        steps, equity, cash = {}, NAN, NAN
        lanes = []

        def old(inst) -> bool:
            """Whether a cost of ``inst`` is too old after this update (``orders.too_old``), from its broker's
            state on either engine; a Rust stream's snapshot is read once."""
            if not lanes:
                stream = self._stream
                lanes.append(stream if hasattr(stream, "_lanes")
                             else self.signal._program(None).restore_panel(stream.snapshot()))
            nodes = self.signal.ir.nodes
            at = next(i for i, n in enumerate(nodes) if n.op == "broker")
            return lanes[0]._lanes[self._lane[inst]].kernels[at]._stale()
        n = len(out)
        for k, (inst, v) in enumerate(out.items()):
            vals = self.signal._pad_values(dict(zip(names, map(float, v))))
            equity, cash = vals.pop("account_equity"), vals.pop("account_cash")
            steps[inst] = step = _step(self.signal, vals, old=lambda inst=inst: old(inst))
            # the row's inputs as the log has them: its last rows are this cross-section's, in this order
            self._ids_of(inst).step(int(self._last_us), step,
                                    lambda k=k: {c: x[k - n] for c, x in self._log_cols.items()})
        return PanelStep(t, steps, equity, cash)

    def warmup(self, data, **events):
        """Feed a long frame through ``update`` (as ``LivePanel.warmup``) and
        return the ``PanelResult`` a backtest of it gives. The frame must
        carry the ``_delist`` column where instruments delist (a live panel's
        ``log`` does). A position held when it begins isn't among its trades:
        ``carried_in`` lists it."""
        from . import panel
        from .orders import PanelResult, _quietly, _Seed, _stream_engine, long_prices
        s = self.signal
        seed = _Seed.of(s, self._stream, self._lane, self._universe, self._listed)  # the state it starts from
        with self._undone_if_refused():
            res, long = self._feed(data, events)
            pd = _pandas()
            bars = pd.DataFrame(s._pad(res).T, columns=s.bar_columns, index=long.index, copy=False)
            prices = long_prices(s, long, lambda: _quietly(s._prepare_panel, panel.LONG, data, dict(events)),
                                 _stream_engine(self._stream), seed, lambda: _replay_feed(s, data, events))
            g = panel.grid(long)
            result = PanelResult(bars, s, long, g, prices=prices,
                                 split=long.src.get(s.SPLIT_INPUT) if s.splits else None, seed=seed,
                                 dividend=long.src.get(s.CASH_INPUT) if s.dividends is not None else None)
            for j, inst in enumerate(g.lanes):
                rows = g.lane_rows(j)
                self._ids_of(inst).feed(long.us[rows], {c: bars[c].to_numpy()[rows] for c in s.bar_columns
                                                        if c not in ("account_equity", "account_cash")},
                                        {c: np.asarray(long.src[c], dtype=float)[rows] for c, ty in s.inputs
                                         if c in long.src and not ty.is_time and not ty.is_category})
            return result

    def __repr__(self) -> str:
        return (f"<weir live panel strategy {self.signal.name}: {len(self._universe)} instruments in the universe, "
                f"{len(self._lanes)} lanes, {self._ticks} cross-sections>")


# --- portfolios (design 0015, phase 4: D13) ------------------------------------------
@dataclass(frozen=True)
class Intent:
    """An order to send for the next open: ``qty`` signed units (positive
    buys), ``weight`` the target weight it came from (after the cap, the
    long-only clip and the cash buffer; 0 for a liquidation), and ``reason``
    (``"rebalance"`` or ``"liquidation"``). ``id`` is the client order id to
    send it under (design 0031, D3): the same in ``backtest(live.log)``. None
    when it isn't known (an order from before ``load_state``)."""
    qty: float
    weight: float
    reason: str = "rebalance"
    id: str | None = None


@dataclass(frozen=True)
class Fill:
    """A fill the backtest books: ``qty`` signed units at ``price`` (slippage
    and half spread included), ``cost`` its commission, and ``reason``
    (``"rebalance"``, ``"liquidation"`` or ``"delist"``). ``id`` is the
    client order id of the order it fills (``Intent.id``)."""
    qty: float
    price: float
    cost: float
    reason: str
    id: str | None = None


@dataclass
class PortfolioStep:
    """One live cross-section of a portfolio (design 0015, §6).

    ``intents``: ``{instrument: Intent}``, the orders to send for the next
    open, in lane order; empty except at a rebalancing close (or while a
    bust account liquidates). ``expected_fills``: ``{instrument: Fill}``,
    what the backtest filled at this row's open for the previous step's
    intents, after any shortfall scaling. ``delist_closes``: ``{instrument:
    Fill}``, the positions closed at this row's close because the
    instrument delisted. ``missed``: the instruments whose intents from the
    previous step got no fill here (no bar to fill on, or a buy scaled to
    nothing). ``values``: every per-instrument output (``units``, ``mark``,
    ``weight``, ``target``, ``order``, ...) for the instruments present;
    ``account``: the account outputs (``equity``, ``cash``, ``gross``,
    ``net``, ``turnover``, ``costs``, ``borrow``, ``rebalanced``, the
    counters and ``stopped``), NaN when no instrument is present."""
    t: object
    values: dict
    account: dict
    intents: dict
    expected_fills: dict
    delist_closes: dict
    missed: list

    def __getitem__(self, inst):
        return self.values[inst]

    @property
    def equity(self) -> float:
        return self.account["equity"]

    @property
    def cash(self) -> float:
        return self.account["cash"]

    @property
    def rebalanced(self) -> bool:
        return self.account["rebalanced"] == 1.0

    @property
    def stopped(self) -> bool:
        return self.account["stopped"] == 1.0


class LivePortfolio(SplitsMixin, LivePanel):
    """A portfolio running live (design 0015, D13): one account, one shared
    cash, target weights per instrument.

    ``update(t, {instrument: bar})`` takes one cross-section of finished bars
    and returns a :class:`PortfolioStep`. The intents are the portfolio
    node's ``order`` output, so ``backtest(live.log)`` reproduces them bit
    for bit with everything else. A row may carry ``_delist=True`` on an
    instrument's last bar (default False): its position is closed at that
    bar's close, and the instrument leaves the universe after the update.
    ``warmup`` returns a ``PortfolioResult``. Snapshots (``save_state``,
    :func:`load_state`) hold the pending intents: a restored portfolio
    reports the fills of the intents its predecessor sent."""

    def __init__(self, signal, stream, universe, clock=None):
        super().__init__(signal, stream, universe, clock)
        self._held: dict = {}      # instrument -> units held after the last update (absent ones keep theirs)
        self._sent: dict = {}      # instrument -> Intent of the last update
        self._stopped = False
        from .order_ids import PortfolioIds
        self._ids = PortfolioIds(signal)  # design 0031, D3

    def _default(self, name):
        from .portfolio import Portfolio
        return 0.0 if name == Portfolio.DELIST_INPUT else None

    def update(self, t, rows: dict) -> PortfolioStep:
        """One cross-section of finished bars; returns a :class:`PortfolioStep`."""
        from .engine_py import FILL_REASONS, PORTFOLIO_ACCOUNT_OUTPUTS, PORTFOLIO_LANE_OUTPUTS
        ticks_ = self._ticks
        try:
            out = self._checked_update(t, rows)
        except BaseException:
            if self._ticks != ticks_:  # a warning made an error, raised after the engine took the rows
                was = self._stopped
                self._read_state()
                at = int(self._last_us)
                self._ids.go_on(at, self._sent, self._stopped, stopped_at=None if was else (at, 0))
            raise
        names = self.signal.output_names
        nl = len(PORTFOLIO_LANE_OUTPUTS)
        values, fills, delists = {}, {}, {}
        account = dict.fromkeys(PORTFOLIO_ACCOUNT_OUTPUTS, NAN)
        for inst, v in out.items():
            row = dict(zip(names, map(float, v)))
            values[inst] = {k: row[k] for k in names[:nl]}
            account = {k: row[k] for k in names[nl:]}
            self._held[inst] = row["units"]
            if not math.isnan(row["fill_qty"]):
                fills[inst] = Fill(row["fill_qty"], row["fill_price"], row["fill_cost"],
                                   FILL_REASONS.get(row["fill_reason"], "?"))
            if not math.isnan(row["delist_qty"]):
                delists[inst] = Fill(row["delist_qty"], row["delist_price"], row["delist_cost"], "delist")
        if out:
            self._stopped = account["stopped"] == 1.0
        missed = [inst for inst in self._sent if inst not in fills]
        self._sent = self._intents(values)
        step = PortfolioStep(t, values, account, dict(self._sent), fills, delists, missed)
        self._ids.step(int(self._last_us), step)
        return step

    def _intents(self, values) -> dict:
        """The orders waiting for the next open: each present lane's ``order``,
        or, once the account is bust, every holding to close (D6)."""
        if self._stopped:  # liquidating while anything is held; absent instruments keep their units
            return {inst: Intent(-self._held[inst], 0.0, "liquidation")
                    for inst in self._lanes if self._held.get(inst, 0.0) != 0.0}
        return {inst: Intent(v["order"], v["target"]) for inst, v in values.items() if v["order"] != 0.0}

    def warmup(self, data, **events):
        """Feed a long frame through ``update`` (as ``LivePanel.warmup``) and
        return the ``PortfolioResult`` a backtest of it gives. The frame must
        carry the ``_delist`` column where instruments delist (a live
        portfolio's ``log`` does). A position held when it begins isn't among
        its trades: ``carried_in`` lists it."""
        from . import panel
        from .portfolio import PortfolioResult, opening_equity, snapshot_state
        held = opening = None
        if self._lanes:  # what this warmup begins with
            state = self._stream.snapshot()
            st = snapshot_state(state, len(self._lanes))
            opening = lambda: opening_equity(self.signal, state)  # noqa: E731
            held = dict(zip(self._lanes, zip(st["units"], st["mark"])))
        with self._undone_if_refused():
            res, long = self._feed(data, events)
            pd = _pandas()
            g = panel.grid(long)
            bars = pd.DataFrame(res.T, columns=list(self.signal.output_names), index=long.index, copy=False)
            result = PortfolioResult(bars, self.signal, g.t, g.lane, list(g.lanes), long.level0, held=held,
                                     opening=opening,
                                     **self.signal._split_inputs(long.src))
        was = self._stopped
        self._read_state()
        steps, stopped_at = len(g.first_rows), None
        if self._stopped and not was:  # it went bust in these rows: the first such step is its liquidation's
            k = int(np.argmax(bars["stopped"].to_numpy()[g.first_rows] == 1.0))
            stopped_at = (int(long.us[g.first_rows[k]]), steps - 1 - k)
        if steps:
            self._ids.go_on(int(self._last_us), self._sent, self._stopped, steps, stopped_at)
        return result

    def _restored(self, instruments, t, listing=None) -> None:
        """As ``LivePanel._restored``, then the holdings and the pending
        intents (``_read_state``), so the first update after a restart reports
        the fills of the intents sent before it."""
        super()._restored(instruments, t, listing)
        self._read_state()
        self._ids.go_on(None if t is None else int(self._last_us), self._sent, self._stopped)

    def _read_state(self) -> None:
        """The holdings and the intents waiting to fill, from the portfolio's
        state at the end of the stream's snapshot (design 0015 §12): what
        ``update`` keeps from step to step, after rows it didn't return a step
        for (a warmup's, or those before a restart). The next step needs them:
        an instrument without a row then is in no output, but its liquidation
        is an intent and its lost order is ``missed``."""
        if not self._lanes:
            return
        from .portfolio import snapshot_state
        st = snapshot_state(self._stream.snapshot(), len(self._lanes))
        self._held = dict(zip(self._lanes, st["units"]))
        self._stopped = st["stopped"]
        if self._stopped:
            self._sent = self._intents({})
        else:  # the weight a pending order came from isn't state: NaN
            self._sent = {inst: Intent(q, NAN) for inst, q in zip(self._lanes, st["pending"]) if q != 0.0}

    def __repr__(self) -> str:
        return (f"<weir live portfolio {self.signal.name}: {len(self._universe)} instruments in the universe, "
                f"{len(self._lanes)} lanes, {self._ticks} cross-sections>")


# --- the Assembler ----------------------------------------------------------------
@dataclass
class LateTick:
    """A tick that arrived after its timestamp closed: dropped, so its
    instrument was absent at ``t`` (for its own state too)."""
    instrument: object
    t: object
    row: dict
    at: float  # the clock when it arrived


@dataclass
class Closed:
    """One closed timestamp. ``reason`` is the rule that closed it:
    ``"complete"`` (every expected instrument reported), ``"watermark"`` (an
    instrument reported a later timestamp), ``"deadline"`` or ``"flush"``.
    ``values`` is what ``live.update`` returned; ``late`` the ticks dropped as
    late since the previous closed timestamp; ``missing`` the expected
    instruments that had not reported ``t``; ``at`` the clock when it closed."""
    t: object
    reason: str
    values: object
    late: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    at: float = NAN


def _seconds(deadline) -> float | None:
    """``deadline=`` in seconds, as the assembler's clock counts; ``"0s"`` waits for nobody."""
    if deadline is None:
        return None
    try:
        return durations.parse(deadline, zero=True, number="s") / 1e6
    except durations.DurationError as e:
        raise ValueError(f"`deadline` must be a duration such as \"2s\", not {deadline!r}: {e.hint}") from None


class _Open:
    __slots__ = ("t", "us", "opened", "rows", "refused")

    def __init__(self, t, us, opened):
        self.t, self.us, self.opened, self.rows = t, us, opened, {}
        self.refused = None  # the rule that was closing it when a row turned out to need its `_split`


class Assembler:
    """Per-instrument ticks in, one cross-section per timestamp out (design 0004, D6).

    ``push(inst, t, **row)`` buffers a tick and returns the timestamps it
    closed (a list of :class:`Closed`; usually empty or one). A timestamp
    *t* closes, by an explicit rule recorded in ``closes``:

    * **complete**: every expected instrument has reported *t*;
    * **watermark**: an instrument reports a later timestamp;
    * **deadline**: ``deadline`` (``"2s"`` or a ``timedelta``) has
      passed on ``clock`` since *t*'s first tick. ``poll(now)`` closes a
      timestamp whose deadline passed, and every ``push`` checks first.
    * ``flush()`` closes the open timestamp (the end of a feed).

    ``expect`` is ``"universe"`` (the live panel's universe at the time, so
    ``add`` / ``remove`` count) or a set of instruments. Others in the
    universe may report and are included when on time; they don't hold a
    timestamp open.

    A tick for a timestamp that has closed is **late**: it is dropped (its
    instrument is absent at that timestamp, for its own state too, unless the
    live panel already had the row, from a warmup or a restore), added to
    ``late`` and to the next closed step's ``late``, passed to ``on_late``,
    and warned about as W0903. If closing a timestamp is refused because a
    row needs its ``_split`` (rows ran in Rust or C before), the timestamp
    stays open: push that row again with ``_split``, then the tick whose
    push was refused. ``clock`` (default ``time.monotonic``) returns
    seconds; pass a fake one in tests.

    The attributes ``live``, ``clock`` and ``on_late`` are private."""

    def __init__(self, live: LivePanel, expect="universe", deadline=None, *, clock=None, on_late=None):
        self.live = live
        if isinstance(expect, str):
            if expect != "universe":
                raise ValueError(f"`expect` must be \"universe\" or a set of instruments, not {expect!r}")
            self._expect = None
        else:
            self._expect = list(dict.fromkeys(expect))
            unknown = [i for i in self._expect if i not in live._ever]
            if unknown:
                raise KeyError(f"expected instrument {unknown[0]!r} is not in the universe")
        self.deadline = _seconds(deadline)
        self.clock = clock if clock is not None else _time.monotonic
        self.on_late = on_late
        self.late: list = []
        self.closes: list = []  # (t, reason, at, missing): the rule that closed each timestamp
        self._open: _Open | None = None
        self._last = -math.inf  # the last closed timestamp, us
        self._pending_late: list = []
        self._unreported: list = []  # (LateTick, why it is late), until `_report`

    @property
    def expected(self) -> list:
        return list(self.live._universe) if self._expect is None else list(self._expect)

    @property
    def open(self):
        """The open timestamp and the instruments that have reported it, or None."""
        o = self._open
        return None if o is None or o.us <= self.live._last_us else (o.t, list(o.rows))

    def push(self, inst, t, row=None, **values) -> list:
        """One tick: ``inst``'s row at ``t`` (a dict, or keyword values).
        Returns the timestamps closed, in order (a list of :class:`Closed`)."""
        row = {**(row or {}), **values}
        us = _us(t, "t")
        now = self.clock()
        self._pass(now)
        try:
            return self._push(inst, t, us, row, now)
        finally:  # once the new tick is kept: a warning made an error, or `on_late`, may raise
            self._report()

    def _push(self, inst, t, us, row, now) -> list:
        expiring = self._open is not None and self._due(now)
        late = self._is_late(us) or (expiring and us == self._open.us)
        if not late:
            self._check_listed(inst, us)
            # a malformed tick raises here, before anything changes, and doesn't take the timestamp's other rows with
            # it. A `_split` it leaves out is worked out when its timestamp closes: the open one's rows come first
            self.live._check_ticks(inst, self.live._row(inst, self._with_split(row), us)[0])
        steps = self._expire(now)
        if late:
            self._drop(inst, t, row, now)
            return steps
        if self._open is not None and us > self._open.us:
            steps.append(self._close("watermark", now))
        if self._open is None:
            self._open = _Open(t, us, now)
        if inst in self._open.rows:
            if self._open.refused is None:
                raise ValueError(f"instrument {inst!r} reported timestamp {t!r} twice")
            self._open.rows[inst] = row  # the row again, with its `_split`: the timestamp closes as it was closing
            return steps + [self._close(self._open.refused, now)]
        self._open.rows[inst] = row
        if all(i in self._open.rows for i in self.expected):
            steps.append(self._close("complete", now))
        return steps

    def poll(self, now=None) -> list:
        """Close the open timestamp if its deadline has passed. ``now`` defaults to ``clock()``."""
        now = self.clock() if now is None else now
        self._pass(now)
        self._report()
        return self._expire(now)

    def flush(self, now=None) -> list:
        """Close the open timestamp now, whatever has reported (the end of a feed)."""
        now = self.clock() if now is None else now
        self._pass(now)
        self._report()
        if self._open is None:
            return []
        return [self._close("flush", now)]

    def _pass(self, now) -> None:
        """The live panel went past the open timestamp by itself (a warmup): its rows are late."""
        o = self._open
        if o is not None and o.us <= self.live._last_us:
            self._open = None
            for inst, row in o.rows.items():
                self._drop(inst, o.t, row, now)

    def _with_split(self, row) -> dict:
        """``row`` as ``push`` checks it: a program that splits may leave ``_split`` (and ``_cash``) out."""
        from .orders import SPLIT_INPUT, action_inputs
        if not hasattr(row, "keys"):
            return row
        return {**{n: 1.0 if n == SPLIT_INPUT else 0.0 for n in action_inputs(self.live.signal)}, **row}

    def _due(self, now) -> bool:
        """Has the open timestamp's deadline passed? One that waits for a row's ``_split`` has no deadline."""
        return self._open.refused is None and self.deadline is not None and now - self._open.opened >= self.deadline

    def _expire(self, now) -> list:
        if self._open is not None and self._due(now):
            return [self._close("deadline", now)]
        return []

    def _is_late(self, us) -> bool:
        """A tick is late when its timestamp has closed: at or before the last
        closed one (or the live panel's last cross-section, from a warmup or
        a restore), or before the open one (whose first tick closed every
        earlier timestamp, by the watermark rule)."""
        return us <= max(self._last, self.live._last_us) or (self._open is not None and us < self._open.us)

    def _check_listed(self, inst, us) -> None:
        """A tick after the instrument's last bar (``_delist``), which is still in the open timestamp: refused as it is
        once that has closed. Taken, it would make the next cross-section fail for every instrument."""
        o = self._open
        if o is None or us <= o.us or inst not in o.rows or self.live._default("_delist") is None:
            return
        if _delisted(o.rows[inst].get("_delist", 0.0), inst, "_delist"):
            raise KeyError(f"instrument {inst!r} is not in the universe; its last bar (`_delist`) was at {o.t!r}")

    def _drop(self, inst, t, row, now) -> None:
        """Record a late tick; ``_report`` then warns of it."""
        tick = LateTick(inst, t, row, now)
        self.late.append(tick)
        self._pending_late.append(tick)
        if self._last < _us(t, "t") <= self.live._last_us:  # this assembler never closed it
            why = ("is for a timestamp the live panel already had, from a warmup or a restore, so this row isn't used; "
                   "see `Assembler.late`")
        else:
            why = (f"arrived after that timestamp closed, so {inst!r} is absent there (its own state too); see "
                   "`Assembler.late`")
        self._unreported.append((tick, why))

    def _report(self) -> None:
        """Warn of the late ticks ``_drop`` recorded; called by the public methods themselves, for the stack level."""
        dropped, self._unreported = self._unreported, []
        for tick, why in dropped:
            warnings.warn(f"W0903: late tick dropped: {tick.instrument!r} at {tick.t!r} {why}", _warning(), stacklevel=3)
            if self.on_late is not None:
                self.on_late(tick)

    def _close(self, reason, now) -> Closed:
        from .orders import MissingActionsError
        o, last = self._open, self._last
        self._open = None
        self._last = o.us
        missing = [i for i in self.expected if i not in o.rows]
        self.closes.append((o.t, reason, now, missing))
        late, self._pending_late = self._pending_late, []
        try:
            values = self.live.update(o.t, o.rows)
        except MissingActionsError:  # nothing changed: the timestamp stays open for the row with its `_split`
            o.refused, self._open, self._last, self._pending_late = reason, o, last, late
            self.closes.pop()
            raise
        return Closed(o.t, reason, values, late, missing, now)

    def __repr__(self) -> str:
        return (f"<weir assembler: {len(self.closes)} timestamps closed, {len(self.late)} late ticks, "
                f"deadline {self.deadline}>")


def _warning():
    from .diagnostics import WeirWarning
    return WeirWarning


# --- restarts (design 0006, D7) ------------------------------------------------------
def write_state(file, data: bytes) -> None:
    """Write a snapshot to a binary file object, or to a path through a
    temporary file and a rename, so a crash never leaves half a snapshot."""
    if hasattr(file, "write"):
        file.write(data)
        return
    import os
    path = os.fspath(file)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _read_state(state) -> bytes:
    if isinstance(state, (bytes, bytearray, memoryview)):
        return bytes(state)
    if hasattr(state, "read"):
        return bytes(state.read())
    with open(state, "rb") as f:
        return f.read()


def load_state(signal, state, *, universe=None, instruments=None, t=None, engine: str | None = None, clock=None,
               listing=None, contracts=None, instrument=None):
    """A live signal or strategy restored from a snapshot (design 0006, D7):
    the counterpart of ``live.save_state(...)``. It continues bit for bit as
    the live object that saved the state would have, without replaying history.

    ``state`` is the snapshot: bytes (``live.state_bytes()``), a path or a
    binary file object. It may come from either engine, or from Rust's
    ``Stream::snapshot`` on the program ``signal.save()`` wrote. ``engine``
    picks the engine that runs on, as for ``signal.live()``.

    A live panel's state (from ``signal.live(universe=...)``) needs
    ``universe=``, as ``live`` does, and ``instruments=``: the saved panel's
    ``instruments``, which name its lanes in order (a snapshot numbers lanes,
    it doesn't name them). ``t``, if given, is the timestamp of the last
    cross-section before the snapshot: later updates must come after it.

    Raises a :class:`weir.snapshot.SnapshotError` (and builds nothing) for a
    snapshot of another program, including the same signal with another
    parameter (``WrongProgramError``), of the other kind of stream
    (``WrongKindError``), of a format version this Weir doesn't read
    (``UnsupportedVersionError``), changed or damaged bytes
    (``CorruptSnapshotError``) and cut-short bytes (``TruncatedSnapshotError``).

    ``clock`` is the restored object's, as for ``live`` (design 0023), and
    ``listing`` the saved panel's ``listing``: the instruments whose events
    were queued before they reported.

    A futures program's state (design 0038, phase 3) restores as a
    ``weir.futures.LiveChain`` on ``contracts``, the contract table the saved
    live object ran on (``live(contracts=)``; the program's own by default).
    ``contracts`` is provisional, as ``futures=`` is.

    ``instrument`` names a single instrument's strategy, as for ``live``: the
    restored orders' ids are made with it."""
    from .compiler import _engine
    data = _read_state(state)
    if getattr(signal.ir, "futures", None) is not None:
        if universe is not None:
            raise TypeError(f"`{signal.name}` trades one futures chain: a live panel isn't supported")
        from . import futures
        try:
            return futures.load_state(signal, data, engine, clock, contracts)
        except WrongProgramError as e:
            raise _explained(signal, e) from None
    program = signal._program(_engine(engine, signal.ir))
    try:
        if universe is None:
            if instruments is not None or t is not None or listing is not None:
                raise TypeError("`instruments=`, `t=` and `listing=` are for a live panel's state: pass `universe=` "
                                "too")
            live = signal.live(engine=engine, clock=clock, **({} if instrument is None else {"instrument": instrument}))
            live._stream = program.restore(data)
            live._row = int(live._stream.ticks)
            if signal.ir.adjusted:
                live._events.restored = data
            return live
        if instrument is not None:
            raise TypeError("`instrument=` names a single instrument's strategy; a live panel has `instruments=`")
        live = signal.live(universe=universe, engine=engine, clock=clock)
        live._stream = program.restore_panel(data)
    except WrongProgramError as e:
        raise _explained(signal, e) from None
    live._restored(instruments, t, listing)
    if signal.ir.adjusted:
        live._events.restored = data
    return live


def _explained(signal, e: "WrongProgramError") -> "WrongProgramError":
    """``e``, with what to do about it. A snapshot of this program as 0.6.0 named it is told apart: from before a
    program's calendar fields (their time zone or calendar) were part of its identity (LUC-115)."""
    legacy = signal.ir.legacy_fingerprint()
    if legacy is None or e.found != legacy:
        if e.found == e.expected:
            return e
        return WrongProgramError(e.expected, e.found, (
            f"{e}. If the signal and its parameters are the same and you upgraded Weir, the new version compiles it to "
            f"another program: restart the stream by replaying its history, `live = signal.live(...)`, then "
            f"`live.warmup(log)`"))
    return WrongProgramError(e.expected, e.found, (
        f"the snapshot was saved by Weir 0.6.0, before a program's calendar fields (which ones it reads, and their "
        f"time zone) were part of its identity: 0.6.0 couldn't tell this program from one reading other fields "
        f"(`minute(t)` for `hour(t)`, say), so the snapshot may be another program's and is refused (fingerprint "
        f"{e.found:016x}, now {e.expected:016x}). Restart the stream by replaying its history instead: "
        f"`live = signal.live(...)`, then `live.warmup(log)`"))
