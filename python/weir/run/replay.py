"""Checking a run against the backtest of its journal (design 0034, D3).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import csv
import io
import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from .. import ledger
from . import program as programs
from .book import STEP_COLUMNS, TRADE_COLUMNS, Book, Rebuild
from .errors import DataError, ParityError, Refused, WriteError
from .journal import (BARS_VERSION, DAY_COLUMNS, DAY_COLUMNS_1, EVENT_COLUMNS, FILLS_VERSION, FORMAT, Lock, Reader,
                      begun, read_manifest, sha256)
from .orders import number
from .paper import FILL_COLUMNS
from .sources import CsvBars, iso


def feed(live, program, t: int, rows: dict, single: bool):
    """One closed step through a live object, as a run feeds it: a ``Time`` input the bars don't give is their start."""
    if not single:
        return live.update(t, rows)
    values = next(iter(rows.values()))
    return live.update(**{n: values[n] if n in values else t for n, _ in program.inputs})


class Check:
    """The backtest of the bars journal against what the run wrote, read back from disk: every output column, order,
    order id, fill, trade and account value. Days are added in order; ``verify`` checks one."""

    def __init__(self, program, run_dir: str, *, inputs, instrument, engine, paper=True):
        self.program, self.dir, self.engine = program, run_dir, engine
        self.inputs, self.instrument = list(inputs), instrument  # the instrument of a single one's run, else None
        self.book = Book(program, programs.fingerprint(program))
        self.rebuild = Rebuild(program, instrument)
        # the journal so far: each row's start in µs, its instrument and its inputs
        self.t, self.labels = np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        self.values = np.empty((0, len(self.inputs)))
        self.account = {"equity": "", "cash": ""}  # at the last step checked
        self.warm = -math.inf  # the last step of the warm-up: trades.csv and fills.csv begin after it
        self.checked = 0  # journal rows whose steps are checked
        self.left_out: dict = {}  # the refused bars found in the journal: time -> {instrument: values}
        self.days = {}    # day -> the row its bars end at
        # name -> (its reader, the column of its times, rows read of days still to come)
        self.files = {"trades": (Reader(self._path("trades.csv"), TRADE_COLUMNS), 2, []),
                      "fills": (Reader(self._path("fills.csv"), FILL_COLUMNS, FILLS_VERSION), 1, [])}
        self.paper = paper  # else fills.csv has what a broker did, which no backtest gives
        if not paper:
            del self.files["fills"]
        self.watch = None   # the run's limits (``limits.Watch``): what they find goes in ``trips``
        self.trips: list = []

    def _path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def _rows_of(self, name: str, day: str) -> list:
        """``trades.csv``'s or ``fills.csv``'s next rows, up to the end of ``day``."""
        reader, i, waiting = self.files[name]
        waiting += reader.read()
        n = next((j for j, r in enumerate(waiting) if r[i][:10] > day), len(waiting))
        rows, waiting[:] = waiting[:n], waiting[n:]
        return rows

    def load(self, day: str, refused=(), before=None) -> None:
        """Read a day's bars, without those the model refused and, for a killed run, those from ``before`` on."""
        path = self._path("bars", f"{day}.csv")
        rows = Reader(path, ("t", "instrument", *self.inputs), BARS_VERSION).read()
        try:
            t = np.array([int(r[0]) for r in rows], dtype=np.int64)
            values = np.array([[float(x) for x in r[2:]] for r in rows]).reshape(len(rows), len(self.inputs))
        except ValueError as e:
            raise DataError(f"{path} is damaged: {e}") from None
        keep = ~np.isin(t, list(refused))  # only what an event says was refused, never what looks wrong
        for i in np.flatnonzero(~keep & np.isin(t, list(refused))).tolist():
            self.left_out.setdefault(int(t[i]), {})[rows[i][1]] = dict(zip(self.inputs, values[i].tolist()))
        if before is not None:
            keep &= t < before
        self.t = np.concatenate([self.t, t[keep]])
        self.labels = np.concatenate([self.labels, np.array([r[1] for r in rows], dtype=object)[keep]])
        self.values = np.concatenate([self.values, values[keep]])
        self.days[day] = len(self.t)

    def resume(self, days, refused, book, held) -> None:
        """Go on after ``days``, checked before: ``book`` and ``held`` (a portfolio's units) are as they were at the end
        of them."""
        for day in days:
            self.load(day, refused)
            for name in self.files:
                self._rows_of(name, day)
        self.checked, self.book, self.rebuild.held = len(self.t), book, dict(held)

    def confirm(self, t: int, why: str, universe, same_engine: bool, left_out: bool) -> None:
        """The strategy must refuse the bar the run recorded as refused, in the same words on the same engine: it is
        given every bar before it, and then that one. ``left_out``: the run was continued without it."""
        at = iso(t)
        before = int(np.searchsorted(self.t, t))
        if before < len(self.t) and not left_out:
            raise DataError(f"events.csv says the bar at {at} was refused, and the journal goes on after it")
        single = self.instrument is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            live = self.program.live(engine=self.engine, **({} if single else {"universe": universe}))
            if before:
                live.warmup(self.frame().iloc[:before])
            try:
                feed(live, self.program, t, self.left_out[t], single)
            except (KeyError, TypeError, ValueError) as e:
                if same_engine and str(e) != why:
                    raise ParityError(f"the run recorded that the strategy refused the bar at {at} ({why}), and it is "
                                      f"refused for another reason: {e}") from None
                return
        raise ParityError(f"the run recorded that the strategy refused the bar at {at} ({why}), and the strategy takes "
                          "that bar")

    def frame(self):
        """The journal so far, as ``backtest`` takes it."""
        import pandas as pd
        index = pd.DatetimeIndex(self.t.astype("datetime64[us]"), name="timestamp").tz_localize("UTC")
        if self.instrument is None:
            index = pd.MultiIndex.from_arrays([index, pd.Index(self.labels, dtype=object)],
                                              names=["timestamp", "instrument"])
        return pd.DataFrame(self.values, columns=self.inputs, index=index)

    def backtest(self):
        """``strategy.backtest(journal)``, quietly: its warnings are about the data, and the user's to ask for."""
        frame = self.frame()
        with ledger.inside(), warnings.catch_warnings():  # a check, not a trial (design 0027)
            warnings.simplefilter("ignore")
            try:
                return self.program.backtest(frame, engine=self.engine)
            except (ValueError, TypeError, KeyError) as e:
                raise ParityError(f"the backtest refuses the bars the run traded on: {e}") from e

    def verify(self, day: str, res, killed=False) -> dict:
        """Check ``day``, the next one, against ``res``, a backtest of every day loaded. Raises ``ParityError`` with
        the first difference; returns the day's counts. ``killed``: the last day of a run that never finished it, whose
        last bar may be written in part: what there is of it is checked, and ``partial`` in the counts says so."""
        start, stop = self.checked, self.days[day]
        want = {"steps": [], "outputs": [], "trades": [], "fills": []}
        n_steps, at = 0, start
        for t, step in self.rebuild.steps(res.bars, start, stop):
            given = {}
            while at < stop and self.t[at] == t:
                given[self.labels[at]] = dict(zip(self.inputs, self.values[at].tolist()))
                at += 1
            rows = self.book.step(t, step, given)
            n_steps += 1
            if self.watch is not None and t <= self.warm:  # the limits count from the warm-up's end
                self.watch.saw({i: v["close"] for i, v in given.items()})
                self.watch.note(t, rows.equity)
                if t == self.warm:
                    self.watch = self.watch.begun_at(rows.equity)
            if self.watch is not None and t > self.warm:
                self.trips += self.watch.step(t, step, {i: v["close"] for i, v in given.items()}, rows.equity)[:1]
            if t <= self.warm:
                rows.trades, rows.fills = [], []
            for k in want:
                want[k] += getattr(rows, k)
        outputs = ("t", "instrument", *self.book.columns)
        got = {"outputs": Reader(self._path("outputs", f"{day}.csv"), outputs).read(),
               "steps": Reader(self._path("steps", f"{day}.csv"), STEP_COLUMNS).read(),
               "fills": self._rows_of("fills", day) if self.paper else want["fills"], "trades": self._rows_of("trades", day)}
        partial = False
        if killed and stop > start:
            last = int(self.t[stop - 1])
            for k, i, at_ in (("outputs", 0, str(last)), ("steps", 0, str(last)), ("fills", 1, iso(last)),
                              ("trades", 2, iso(last))):
                n = len(got[k])
                if n < len(want[k]) and all(r[i] == at_ for r in want[k][n:]):
                    want[k], partial = want[k][:n], True
        for k, columns in (("outputs", outputs), ("steps", STEP_COLUMNS), ("fills", FILL_COLUMNS),
                           ("trades", TRADE_COLUMNS)):
            _same(k, day, columns, got[k], want[k])
        self._trade_table(day, res, got["trades"], start, stop, partial)
        self.checked = stop
        account = [r for r in want["steps"] if r[1] == "step"]
        if account:
            self.account = dict(zip(STEP_COLUMNS, account[-1]))
        return {"steps": n_steps - partial, "partial": partial, "bars": stop - start, "trades": len(got["trades"]),
                "fills": len(got["fills"])}

    def _trade_table(self, day, res, got, start, stop, partial) -> None:
        """The run's trades are also the backtest's own trade table, whatever this package makes of the columns."""
        table = res.trades
        if stop == start or not len(table):
            want = []
        else:
            import pandas as pd
            lo = pd.Timestamp(int(self.t[start]), unit="us", tz="UTC")
            hi = pd.Timestamp(int(self.t[stop - 1]), unit="us", tz="UTC")
            if self.warm >= int(self.t[start]):  # the ledger begins after the warm-up
                lo = pd.Timestamp(int(min(self.warm, self.t[stop - 1])) + 1, unit="us", tz="UTC")
            table = table[(table["exit_time"] >= lo) & (table["exit_time"] <= hi)]
            if partial:  # the last bar's trades may not have been written
                table, got = table[table["exit_time"] < hi], [r for r in got if r[2] != iso(self.t[stop - 1])]
            want = [[getattr(r, "instrument", self.instrument), iso(r.entry_time.value // 1000),
                     iso(r.exit_time.value // 1000), "long" if r.side > 0 else "short",
                     number(r.qty) if hasattr(r, "qty") else "", number(r.entry_price), number(r.exit_price),
                     number(r.pnl), r.reason] for r in table.itertuples(index=False)]
        _same("trades", day, TRADE_COLUMNS, sorted(r[:9] for r in got), sorted(want), "the backtest's trade table")


def _same(what, day, columns, got, want, whose="the backtest") -> None:
    """Raise ``ParityError`` naming the first cell of the run's rows that differs from the backtest's."""
    if got == want:
        return
    for a, b in zip(got, want):
        if a != b:
            j = next(j for j in range(len(a)) if a[j] != b[j])
            at = dict(zip(columns, b))
            when = iso(at["t"]) if "t" in at else at.get("exit_time") or at.get("time")
            who = f", {at['instrument']}" if at["instrument"] else ""
            raise ParityError(f"{what} of {day} at {when}{who}: `{columns[j]}` is {a[j] or 'empty'} in the run and "
                              f"{b[j] or 'empty'} in {whose}")
    raise ParityError(f"{what} of {day}: the run has {len(got)} rows, {whose} {len(want)}")


# --- `weir replay` ---------------------------------------------------------------------
@dataclass
class Replay:
    """A run that its backtest reproduced, bit for bit: what was compared. ``uncommitted`` names the days a run that
    was killed had not finished; ``unchecked`` is the last bar of such a run, whose step may be half written.
    ``refused`` lists the bars the run recorded as refused by the strategy: ``(time, why)``. They are the only ones of
    the journal the backtest is not given. ``rejected`` lists the bars refused before they reached the strategy, which
    are in the record's events only: ``(time, instrument, why)``. ``halts`` lists the run's halts, ``(time, why)``: the
    limits on its orders and its equity were reached again at the same steps, and the others are read from the record."""
    run_dir: str
    engine: str
    days: int
    steps: int
    bars: int
    fills: int
    trades: int
    uncommitted: list = field(default_factory=list)
    unchecked: str | None = None
    refused: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    halts: list = field(default_factory=list)

    def __str__(self) -> str:
        text = (f"{self.run_dir}: the backtest of the journal ({self.engine} engine) reproduces the run bit for bit: "
                f"{self.days} days, {self.steps} steps, {self.bars} bars, {self.fills} fills, {self.trades} trades")
        if self.uncommitted:
            text += f"\nnot finished by the run: {', '.join(self.uncommitted)}"
        for t, inst, why in self.rejected:
            text += f"\nnot used: the bar of {inst} at {t}, which was refused before the strategy's step: {why}"
        for t, why in self.refused:
            text += f"\nleft out: the bar at {t}, which the run recorded as refused: {why}"
        for t, why in self.halts:
            text += f"\nhalted{f' at {t}' if t else ''}: {why}"
        if self.unchecked:
            text += f"\nnot checked: the last bar, {self.unchecked}, on which the run was cut short"
        return text


def _open(run_dir):
    run_dir = os.fspath(run_dir)
    if not begun(run_dir):
        raise DataError(f"{run_dir}: the run was stopped before its first bar or in its warm-up, so there is "
                        "nothing to replay. Start it again")
    manifest = read_manifest(run_dir)
    try:
        Lock(run_dir).release()  # nobody is writing it
    except (OSError, WriteError):
        pass  # a copy that can't be written has no writer
    return run_dir, manifest


def replay(run_dir, strategy=None, *, engine: str | None = None) -> Replay:
    """Check a finished run: the backtest of its bars journal must reproduce every step it wrote. ``strategy`` is the
    program that ran; a run started by ``weir run`` knows its file, which is imported again when it's left out.
    ``engine`` defaults to the run's; the other one is a check of the two engines as well.

    A bar the run recorded as refused is given to the strategy again, which must refuse it. A run that was killed is
    checked as far as it got. Raises ``ParityError`` naming the first difference, or when the run itself had found one;
    ``Refused`` for another program; and ``DataError`` for a file that is missing, damaged or edited since its day was
    finished."""
    run_dir, m = _open(run_dir)
    if strategy is None:
        strategy = programs.recorded(run_dir, m)[0]
    from .state import check_bars
    programs.check(strategy)
    fp = f"{programs.fingerprint(strategy):016x}"
    if fp != m["program"]["fingerprint"]:
        raise Refused(f"{run_dir} ran another program: its fingerprint is {m['program']['fingerprint']}, "
                      f"`{strategy.name}`'s is {fp}")
    engine = engine or m["run"]["engine"]
    events = [dict(zip(EVENT_COLUMNS, r)) for r in Reader(os.path.join(run_dir, "events.csv"), EVENT_COLUMNS).read()]
    refused = {int(e["t"]): e["detail"] for e in events if e["event"] == "refused"}
    failed = next((e["detail"] for e in events if e["event"] == "parity"), None)
    left_out = {int(e["t"]) for e in events if e["event"] == "left_out" and not e["instrument"]}
    committed, open_day = committed_days(run_dir, events[-1]["detail"] if events and events[-1]["event"] == "stop"
                                         else None, m["run"]["format"])
    check_bars(run_dir)
    committed.pop(open_day, None)  # it is checked again when the run finishes it again
    days = sorted({n[:-4] for n in os.listdir(os.path.join(run_dir, "bars")) if n.endswith(".csv")} | set(committed))
    uncommitted = [d for d in days if d not in committed]
    check = Check(strategy, run_dir, inputs=m["bars"]["inputs"], instrument=m["bars"].get("instrument"), engine=engine,
                  paper=m["broker"]["name"] == "paper")
    halts = [e for e in events if e["event"] == "halt"]
    pure = _watch(check, strategy, m)
    check.warm = next((int(e["t"]) for e in events if e["event"] == "warm"), -math.inf)
    before = None  # a killed run's last bar, when the strategy may not have seen it
    if uncommitted:
        last = _last_bar(run_dir, uncommitted[-1], ("t", "instrument", *check.inputs), check.book.columns)
        if last is None:  # killed as it opened the day
            days.remove(uncommitted.pop())
        elif not last[1] and last[0] not in refused:
            before = last[0]
    for day in days:
        check.load(day, refused, before)
    for t, why in refused.items():
        if t not in check.left_out:
            raise DataError(f"events.csv says the bar at {iso(t)} was refused, and the journal has no such bar")
        check.confirm(t, why, m["run"]["universe"], engine == m["run"]["engine"], t in left_out)
    total = dict.fromkeys(("steps", "bars", "fills", "trades"), 0)
    partial = False
    res = check.backtest() if len(check.t) else None
    for day in days:
        counts = dict.fromkeys(total, 0) if res is None else check.verify(day, res, killed=day in uncommitted)
        partial |= counts.pop("partial", False)
        if day in committed:
            for k, v in {**counts, "equity": check.account["equity"], "cash": check.account["cash"]}.items():
                if str(v) != committed[day][k]:
                    raise DataError(f"days.csv says {k} is {committed[day][k]} on {day}, and the files say {v}")
        for k in total:
            total[k] += counts[k]
    for k, (reader, _, left) in check.files.items():
        if left or (res is None and reader.read()):
            raise ParityError(f"{k}.csv has rows after the run's last bar")
    if failed is not None:
        raise ParityError(f"the run found a difference itself, which its files don't show now: {failed}")
    _same_halts(check, [(int(e["t"]), e["detail"]) for e in halts if e["t"]
                        and e["detail"].partition(":")[0] in pure and int(e["t"]) != before],
                not events or events[-1]["event"] != "stop")
    used = set(zip(check.t.tolist(), check.labels.tolist()))
    rejected = {(int(e["t"]), e["instrument"]): e["detail"] for e in events if e["event"] == "rejected"}
    rejected = {k: why for k, why in rejected.items() if k not in used}  # one put right in the data since was used
    unchecked = before if before is not None else int(check.t[-1]) if partial else None
    return Replay(run_dir, engine, len(days), **total, uncommitted=uncommitted,
                  unchecked=None if unchecked is None else iso(unchecked),
                  refused=[(iso(t), why) for t, why in sorted(refused.items())],
                  rejected=[(iso(t), inst, why) for (t, inst), why in sorted(rejected.items())],
                  halts=[(iso(e["t"]) if e["t"] else "", e["detail"]) for e in halts])


def _watch(check, strategy, manifest) -> tuple:
    """Give ``check`` the run's limits, and the names of those a replay finds again. A ``Calendar`` of the user's own
    isn't in the record, so the sessions of such a run can't be told."""
    from .limits import PURE, Limits, Sessions, Watch
    if "limits" not in manifest:
        return ()
    table, calendar = dict(manifest["limits"]), manifest["run"].get("calendar")
    if calendar is not None and "@" in calendar:
        table.pop("max_session_loss", None)
        calendar = None
    check.watch = Watch(Limits._of(table), strategy, float(strategy.capital), Sessions(calendar))
    return tuple(n for n in PURE if table.get(n) is not None)


def _same_halts(check, told, killed) -> None:
    """The limits must have been reached where the run says so, and nowhere else. A run that was killed may not have
    come to say it of its last step: its next start does."""
    found = [(x.t, x.detail) for x in check.trips]
    if killed and found and found[-1] not in told and found[-1][0] == int(check.t[-1]):
        found.pop()
    if found != told:
        a = next((x for x in found if x not in told), None)
        b = next((x for x in told if x not in found), None)
        raise ParityError(f"the bars reach a limit at {iso(a[0])} ({a[1]}), and the run didn't halt there" if a else
                          f"the run halted at {iso(b[0])} ({b[1]}), and its bars don't reach that limit" if b else
                          "the run's halts aren't in the order of its bars")


def committed_days(run_dir, stopped=None, version=FORMAT) -> tuple:
    """``days.csv``'s rows by day (the last one of a day that has several), checked against everything they say of the
    other files but what the backtest checks: the hashes, and the late and refused bars. ``stopped`` is the detail of
    the run's stop, if that is how it ended. And the day the run was continued in and hasn't finished again, or None:
    its files go on after what its row says."""
    columns = DAY_COLUMNS_1 if version == 1 else DAY_COLUMNS
    rows = [dict(zip(columns, r)) for r in Reader(os.path.join(run_dir, "days.csv"), columns).read()]
    days = [r["day"] for r in rows]
    if days != sorted(days):
        raise DataError("days.csv was edited: its days are out of order")
    if any(row["parity"] != "ok" for row in rows):
        raise DataError("days.csv was edited: `parity` is `ok` on every day a run finishes")

    def length(row, name) -> int:
        if f"{name}_bytes" not in row:  # format 1: a run was never continued, so all of it
            path = os.path.join(run_dir, name, f"{row['day']}.csv")
            return os.path.getsize(path) if os.path.exists(path) else 0
        return int(row[f"{name}_bytes"]) if row[f"{name}_bytes"].isdigit() else -1

    def since(name, start, stop=None) -> list:
        """The rows of ``closes.csv`` or ``events.csv`` between two lengths of it."""
        with open(os.path.join(run_dir, f"{name}.csv"), "rb") as f:
            f.seek(start)
            data = f.read(-1 if stop is None else stop - start)
        data = data[:data.rfind(b"\n") + 1].decode("utf-8")
        return list(csv.reader(io.StringIO(data, newline="")))

    def restarted(part) -> bool:
        return any(r[1:2] == ["restart"] for r in part)

    seen, open_day = {"closes": 0, "events": 0}, None
    for k, row in enumerate(rows):
        day = row["day"]
        for name in ("bars", "steps", "outputs"):
            path = os.path.join(run_dir, name, f"{day}.csv")
            if sha256(path, max(length(row, name), 0)) != row[f"sha256_{name}"]:
                raise DataError(f"{path} was changed after its day was finished")
            if (k == len(rows) - 1 or days[k + 1] != day) and os.path.getsize(path) != length(row, name):
                if k < len(rows) - 1 or not restarted(since("events", length(row, "events"))):
                    raise DataError(f"{path} was changed after its day was finished")
                open_day = day
        for name, count, kind in (("closes", "late", "late"), ("events", "refused", "refused")):
            path = os.path.join(run_dir, f"{name}.csv")
            size = length(row, name)
            if size < seen[name] or sha256(path, size) != row[f"sha256_{name}"]:
                raise DataError(f"{path} was changed after {day} was finished")
            part = since(name, seen[name], size)
            n = sum(len(r) > 1 and r[1] == kind for r in part)
            if row[count] != str(n):
                raise DataError(f"days.csv says {count} is {row[count]} on {day}, and {name}.csv has {n}")
            if name == "events" and k and days[k - 1] == day and not restarted(part):
                raise DataError(f"days.csv was edited: {day} is there twice, and the run wasn't continued in it")
            seen[name] = size
    if stopped is not None:
        n = stopped.partition(" days")[0]
        if n != str(len(set(days))):
            raise DataError(f"the run stopped after {n} days, and days.csv has {len(set(days))}")
    return {r["day"]: r for r in rows}, open_day


def _last_bar(run_dir, day, bars, outputs):
    """``(time, whether the strategy's output for it was written)`` of the last bar in a day the run never finished;
    None when it has no bars."""
    rows = Reader(os.path.join(run_dir, "bars", f"{day}.csv"), bars, BARS_VERSION).read()
    if not rows:
        return None
    done = Reader(os.path.join(run_dir, "outputs", f"{day}.csv"), ("t", "instrument", *outputs)).read()
    return int(rows[-1][0]), bool(done) and done[-1][0] == rows[-1][0]


# --- `weir replay --against` ------------------------------------------------------------
@dataclass
class Comparison:
    """The bars a run used against the same bars fetched again. ``revised``: ``(time, instrument, input, the run's
    value, the data's)``; ``missing``: bars in the data the run never used, between its first and last;
    ``extra``: bars the run used that the data doesn't have. A finding about the data, not a failure of the run."""
    bars: int
    revised: list
    missing: list
    extra: list

    def __str__(self) -> str:
        lines = [f"{self.bars} bars compared: {len(self.revised)} values differ, {len(self.missing)} bars the run "
                 f"never used, {len(self.extra)} bars the data doesn't have"]
        lines += [f"  {t} {inst} {name}: {a} in the run, {b} in the data" for t, inst, name, a, b in self.revised[:5]]
        for what, rows in (("not in the run", self.missing), ("not in the data", self.extra)):
            lines += [f"  {t} {inst}: {what}" for t, inst in rows[:5]]
        return "\n".join(lines)


def compare(run_dir, data) -> Comparison:
    """The run's bars against ``data`` (a path, a frame or a ``CsvBars``), over the time the run covers."""
    run_dir, m = _open(run_dir)
    # a file or a frame is read as the run read its own
    source = data if isinstance(data, CsvBars) else CsvBars(data, tz=m["bars"].get("tz"), time=m["bars"].get("time"))
    inputs, times = m["bars"]["inputs"], set(m["bars"]["time_inputs"])
    universe = set(m["run"]["universe"])
    ran = {}
    folder = os.path.join(run_dir, "bars")
    for name in sorted(os.listdir(folder)):
        for r in Reader(os.path.join(folder, name), ("t", "instrument", *inputs), BARS_VERSION).read():
            ran[(int(r[0]), r[1])] = [float(x) for x in r[2:]]
    labels = source.instrument if source.instrument is not None else m["run"]["universe"] * len(source)
    columns = source.columns([(n, n in times) for n in inputs])
    here = {(int(t), inst): i for i, (t, inst) in enumerate(zip(source.t, labels)) if inst in universe}
    lo, hi = (min(ran)[0], max(ran)[0]) if ran else (0, -1)
    revised = []
    for key, values in sorted(ran.items()):
        i = here.get(key)
        for name, a in zip(inputs, values) if i is not None else ():
            b = float(columns[name][i])
            if number(a) != number(b):
                revised.append((iso(key[0]), key[1], name, number(a), number(b)))
    return Comparison(sum(k in here for k in ran), revised,
                      [(iso(t), inst) for t, inst in sorted(here) if lo <= t <= hi and (t, inst) not in ran],
                      [(iso(t), inst) for t, inst in sorted(ran) if (t, inst) not in here])

