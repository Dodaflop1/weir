"""``weir halt`` (design 0034, §3.4): halt a run whether its runner is healthy, hung or dead.

It asks first, with a file the loop looks for each time it comes round. A runner that doesn't answer is stopped, and
its lock taken over. Then the halt is carried out here: the venue's entries are cancelled, and the book closed if asked.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import time

from .. import durations
from .contract import Broker
from .errors import BrokerError, DataError, Locked, Refused, WriteError
from .feed import Feed, call
from .journal import (BARS_VERSION, EVENT_COLUMNS, FILLS_VERSION, HALT, Lock, Reader, _File, begun, born, holder,
                      hostname, read_manifest)
from .paper import FILL_COLUMNS

STEP_S = 0.05     # how often the record is looked at for an answer
CLOSING_S = 10.0  # how long to wait for the venue to cancel and close
DOUBTFUL = ("executions", "divergence")  # what makes the run's own count of a position doubtful, so that none is closed
CLOSING = ("max_loss", "max_session_loss")  # the limits that also close the book


# --- the request ----------------------------------------------------------------------
def ask(run_dir: str, flatten: bool, why: str = "operator: `weir halt`") -> None:
    path = os.path.join(run_dir, HALT)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"flatten": flatten, "why": why}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def asked(run_dir: str) -> dict | None:
    """The request there is, or None. One that can't be read is a request all the same."""
    path = os.path.join(run_dir, HALT)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            x = json.loads(f.read())
        return {"flatten": bool(x["flatten"]), "why": str(x["why"])}
    except (OSError, ValueError, KeyError, TypeError):
        return {"flatten": False, "why": f"operator: a file named {HALT}"}


def answered(run_dir: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(run_dir, HALT))


def halted(events) -> str | None:
    """Why a run is halted, by the rows of its events; None when it isn't."""
    last = next((e for e in reversed(events) if e["event"] in ("halt", "clear_halt")), None)
    return last["detail"] if last is not None and last["event"] == "halt" else None


def unfinished(events, run_dir):
    """Which positions the last halt closes (True: all; else a set of instruments), when it was said and never carried
    out: its process died, perhaps before it could write ``flatten``. None when there is no such halt."""
    i = max((k for k, e in enumerate(events) if e["event"] in ("halt", "clear_halt")), default=None)
    if i is None or events[i]["event"] != "halt" or any(e["event"] == "halted" for e in events[i:]):
        return None
    names = {e["instrument"] for e in events[i:] if e["event"] == "flatten"}
    return "" in names or (asked(run_dir) or {"flatten": False})["flatten"] or events[i]["detail"].partition(":")[
        0] in CLOSING or frozenset(names)


def cleared(events) -> int | None:
    """When the last halt was cleared. A start may write its first events before it knows the time: the next one has it."""
    i = max((k for k, e in enumerate(events) if e["event"] == "clear_halt"), default=None)
    if i is None:
        return None
    return next((int(e["at"]) for e in [*events[i:], *reversed(events[:i])] if e["at"]), None)


def doubtful(events) -> bool:
    """Whether the run was halted, and not cleared since, because its own count of its positions may be
    wrong, or whether that came up as it halted for another reason."""
    for e in reversed(events):
        if e["event"] == "clear_halt":
            return False
        if e["event"] == "doubt" or e["event"] == "halt" and e["detail"].partition(":")[0] in DOUBTFUL:
            return True
    return False


def _events(run_dir) -> list:
    rows = Reader(os.path.join(run_dir, "events.csv"), EVENT_COLUMNS).read()
    return [dict(zip(EVENT_COLUMNS, r)) for r in rows]


# --- the command ----------------------------------------------------------------------
def halt(run_dir, *, flatten: bool = False, broker=None, secrets=None, wait="10s") -> str:
    """Halt a run from any process on its machine, and say in words what was done.

    The runner is asked first, and halts itself within one look at the feed. If it doesn't answer for ``wait``, its
    process is stopped, and this one takes the run over: it cancels the resting entries at the broker, or with
    ``flatten`` cancels everything and closes the book's positions. Protective stops and targets are left working
    without ``flatten``, and with it until their position is closed. The run stays halted until it is continued with ``clear_halt=True``.

    ``broker`` is the run's connector, needed when its runner can't do it (a paper run has none); its keys are looked up
    as the runner does, or in the file ``secrets``. Raises ``Locked`` when the run is held from another machine, and
    ``Refused`` when the broker or its keys are missing: the run is then halted, and nothing was sent."""
    run_dir = os.fspath(run_dir)
    manifest = read_manifest(run_dir)
    if not begun(run_dir):
        raise DataError(f"no run has begun in {run_dir}, so there is nothing to halt")
    patience = durations.parse(wait, zero=True) / 1e6
    before = sum(e["event"] == "halt" for e in _events(run_dir))
    try:
        ask(run_dir, flatten)
    except OSError:  # a full disk: the runner can't be asked, only stopped
        patience = 0.0
    lock, said = _wait(run_dir, before, patience)
    if lock is None and said is not None:
        if not flatten or manifest["broker"]["name"] == "paper" or _flattened(run_dir):
            return _itself(run_dir)
        lock = _wait(run_dir, math.inf, patience)[0]  # it was halting already when it was asked to close too
    if lock is None:
        lock = _take_over(run_dir)
    try:
        now = _events(run_dir)
        if sum(e["event"] == "halt" for e in now) > before and any(
                e["event"] == "halted" for e in now[_last(now, "halt"):]):  # it did, just as it was given up
            if not flatten or manifest["broker"]["name"] == "paper" or _flattened(run_dir):
                return _itself(run_dir)
        return _Hand(run_dir, manifest).act(flatten, broker, secrets)
    finally:
        lock.release()


def _itself(run_dir) -> str:
    """What a runner that answered did."""
    events = _events(run_dir)
    done = next((e["detail"] for e in reversed(events) if e["event"] in ("halted", "notice")), "")
    return f"the runner halted itself: {halted(events)}" + (f". {done}" if done else "")


def _flattened(run_dir) -> bool:
    events = _events(run_dir)
    return any(e["event"] == "flatten" and not e["instrument"] for e in events[_last(events, "halt"):])


def _last(events, kind) -> int:
    return max((i for i, e in enumerate(events) if e["event"] == kind), default=0)


def _wait(run_dir, before, patience) -> tuple:
    """``(the lock, None)`` when no runner holds it, ``(None, why)`` once the runner has halted, else ``(None, None)``."""
    until, told = time.monotonic() + patience, None
    while True:
        events = _events(run_dir)
        if sum(e["event"] == "halt" for e in events) > before:
            told = halted(events)
            if any(e["event"] == "halted" for e in events[_last(events, "halt"):]):
                return None, told
        with contextlib.suppress(Locked):
            return Lock(run_dir), None
        if time.monotonic() >= until:
            return None, None
        time.sleep(STEP_S)


def _take_over(run_dir) -> Lock:
    """Stop the runner that doesn't answer, and take its lock."""
    who = holder(run_dir)
    here, pid = who.get("host") == hostname(), who.get("pid")
    if not here or not _alive(pid) or who.get("born") != born(pid):
        where = f"on {who['host']}" if who.get("host") and not here else "from where this command can't see it"
        raise Locked(f"the run in {run_dir} is held {where}: run `weir halt` there. Its runner is asked to halt, and "
                     "hasn't answered; nothing else was done")
    if pid == os.getpid():
        raise Locked(f"the run in {run_dir} is held by this very process: call `stop()` on its runner")
    for how, seconds in ((signal.SIGTERM, 2.0), (getattr(signal, "SIGKILL", signal.SIGTERM), 5.0)):
        with contextlib.suppress(OSError):  # it may be gone already
            os.kill(pid, how)
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            with contextlib.suppress(Locked):
                return Lock(run_dir)
            time.sleep(STEP_S)
    raise Locked(f"the runner of {run_dir} (process {pid}) couldn't be stopped, so nothing was sent")


def _alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would end it there
        import ctypes
        kernel, code = ctypes.windll.kernel32, ctypes.c_ulong()
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        found = kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return bool(found) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _Hand:
    """Whoever carries out a halt without the runner: it steps nothing and restores no strategy."""

    def __init__(self, run_dir, manifest):
        self.dir, self.manifest = run_dir, manifest
        self.events = _File(os.path.join(run_dir, "events.csv"), EVENT_COLUMNS, again=True)
        self.fills = _File(os.path.join(run_dir, "fills.csv"), FILL_COLUMNS, FILLS_VERSION, again=True)
        self.clock = None
        self.unwritten = None  # the first error of the run's files: what is open at the venue goes first

    def act(self, flatten, broker, secrets) -> str:
        name = self.manifest["broker"]["name"]
        flatten = flatten or unfinished([dict(zip(EVENT_COLUMNS, r)) for r in self.events.rows], self.dir) or False
        why = (asked(self.dir) or {"why": "operator: `weir halt`"})["why"]
        self._event("halt", detail=why)
        for inst in () if name == "paper" or not flatten else ("",) if flatten is True else sorted(flatten):
            self._event("flatten", None, inst)
        for t, inst, detail in positions(self.dir, self.manifest):
            self._event("open", t, inst, detail)
        answered(self.dir)
        try:
            finished = True
            if name == "paper":
                done = "a paper run: nothing to cancel or close" + (
                    ". Its positions are only on paper, and stay in the record" if flatten else "")
            else:
                done, finished = self._at_the_broker(name, flatten, broker, secrets)
            self._event("halted" if finished else "notice", detail=done)
            if self.unwritten is not None:
                raise type(self.unwritten)(f"{self.unwritten}. The halt was carried out all the same: {done}")
            return done
        finally:
            self.events.close()
            self.fills.close()

    def _at_the_broker(self, name, flatten, broker, secrets) -> tuple:
        from .desk import Desk
        from .secrets import find
        nothing = "The run is halted, and NOTHING WAS CANCELLED OR CLOSED at the broker"
        if broker is None:
            raise Refused(f"this run trades at `{name}`, whose connector isn't known here: give it, `weir.run.halt("
                          f"run_dir, broker=...)`. {nothing}")
        if not isinstance(broker, Broker) or broker.name != name:
            raise Refused(f"this run trades at `{name}`, and the broker given is `{getattr(broker, 'name', broker)}`. "
                          f"{nothing}")
        try:
            keys = find(name, broker.secrets, secrets, self.dir)
        except Refused as e:
            raise Refused(f"{e}. {nothing}") from None
        source = Feed(broker)
        source._names, source._wanted = [], []  # its bars aren't used
        self.clock = source.clock
        desk = Desk(broker, self, int(self.manifest["program"]["fingerprint"], 16),
                    dedicated=self.manifest["broker"].get("dedicated", False))
        desk.behind = True
        desk.recall(last_orders(self.dir, self.manifest["run"]["universe"]))
        events = [dict(zip(EVENT_COLUMNS, r)) for r in self.events.rows]
        desk.restore(events, self.fills.rows)
        desk.stops |= self.manifest["broker"].get("stops", False)
        desk.unasked = self.manifest["program"]["kind"] != "portfolio" and "stops" not in self.manifest["broker"]
        desk.holds(models(self.dir, self.manifest))
        desk.doubt = doubtful(events)
        self.desk = desk
        last = max((int(e["t"]) for e in events if e["event"] == "sent"), default=0)
        steps = _last_step(self.dir)

        def next_events(seconds):
            source.poll(seconds)
            return source.take()
        try:
            call("connect", broker.connect, keys, "paper")
            desk.take(source.drain())
            with contextlib.suppress(ConnectionError, TimeoutError):
                desk.refresh()
        except (ConnectionError, TimeoutError) as e:
            self._hang_up(broker)
            raise Refused(f"`{name}` can't be reached: {e}. {nothing}. Give the command again") from None
        try:
            done = desk.halt(flatten, CLOSING_S, next_events, steps if steps is not None else last)
            if desk.bare:
                self._warn(f"W0985: after the halt the position of {', '.join(desk.bare)} has no stop at the venue: "
                           f"{done[0]}")
            desk.compared(next_events)
            return done
        finally:
            self._hang_up(broker)

    @staticmethod
    def _hang_up(broker) -> None:
        with contextlib.suppress(ConnectionError, TimeoutError, BrokerError):  # it is halted either way
            call("close", broker.close)

    # what a desk asks of a run
    def _warn(self, text) -> None:
        import warnings
        from ..diagnostics import WeirWarning
        warnings.warn(text, WeirWarning, stacklevel=2)

    def _time(self) -> int:
        return time.time_ns() // 1000 if self.clock is None else self.clock()

    def _tif(self, t) -> str:
        return "day"

    def _event(self, event, t=None, instrument="", detail="") -> None:
        self._write(self.events, [[str(self._time()), event, "" if t is None else str(t), instrument, detail]])

    def _record(self, rows) -> None:
        self._write(self.fills, rows)

    def _write(self, file, rows) -> None:
        try:
            file.write(rows)
        except WriteError as e:
            self.unwritten = self.unwritten or e

    def _halt(self, limit, detail, t=None, **_) -> None:  # it is halting already
        self._event("doubt" if limit in DOUBTFUL else "notice", t, "", detail)
        self.desk.doubt |= limit in DOUBTFUL


# --- the model's positions ---------------------------------------------------------------
def _last_step(run_dir) -> int | None:
    folder = os.path.join(run_dir, "steps")
    for day in sorted(os.listdir(folder), reverse=True):
        rows = Reader(os.path.join(folder, day), None).read()
        if rows:
            return int(rows[-1][0])
    return None


def last_orders(run_dir, universe) -> list:
    """The orders of the last step, by its rows, for whoever finishes a halt without the strategy."""
    folder, out = os.path.join(run_dir, "steps"), []
    for day in sorted(os.listdir(folder), reverse=True):
        reader = Reader(os.path.join(folder, day), None)
        rows = [dict(zip(reader.header, r)) for r in reader.read()]
        for r in rows:
            if r["kind"] == "order" and r["t"] == rows[-1]["t"] and r["side"]:
                price, limit = (float(r[k]) if r[k] else None for k in ("price", "limit"))
                out.append({k: r[k] for k in ("instrument", "id", "reason", "type", "side")} | {
                    "qty": r["qty"], "price": price, "limit": limit, "link": None, "more": {}})
        if rows:
            break
    return out


def positions(run_dir, manifest) -> list:
    """The strategy's open positions after the last step, with each one's last close: ``[(t, instrument, words)]``."""
    return [(t, inst, f"the model holds {q}" + close) for t, inst, q, close in _held(run_dir, manifest)]


def models(run_dir, manifest) -> dict:
    """The strategy's open positions after the last step, by instrument."""
    return {inst: float(q) for _, inst, q, _ in _held(run_dir, manifest)}


def _held(run_dir, manifest) -> list:
    column = "units" if manifest["program"]["kind"] == "portfolio" else "position"
    out, seen = [], set()
    folder = os.path.join(run_dir, "outputs")
    want = set(manifest["run"]["universe"]) if manifest["bars"].get("instrument") is None else {
        manifest["bars"]["instrument"]}
    for day in sorted(os.listdir(folder), reverse=True):
        reader = Reader(os.path.join(folder, day), None)
        rows = reader.read()
        i = reader.header.index(column) if rows else 0
        closes = None
        for r in reversed(rows):
            if r[1] in seen:
                continue
            seen.add(r[1])
            q = float(r[i])
            if q == 0.0:
                continue
            if closes is None:
                bars = Reader(os.path.join(run_dir, "bars", day), None, BARS_VERSION)
                closes = {(b[0], b[1]): b for b in bars.read()}
                at = bars.header.index("close")
            bar = closes.get((r[0], r[1]))
            out.append((int(r[0]), r[1], r[i], "" if bar is None else f", last close {bar[at]}"))
        if seen >= want:
            break
    return sorted(out)
