"""Checking a run against the backtest of its journal (design 0034, D3)."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import program as programs
from .book import STEP_COLUMNS, TRADE_COLUMNS, Book, Rebuild
from .errors import DataError, ParityError, Refused
from .journal import (BARS_VERSION, DAY_COLUMNS, EVENT_COLUMNS, FILLS_VERSION, Lock, Reader, read_manifest, sha256)
from .orders import number
from .paper import FILL_COLUMNS
from .sources import CsvBars, iso


class Check:
    """The backtest of the bars journal against what the run wrote, read back from disk: every output column, order,
    order id, fill, trade and account value. Days are added in order; ``verify`` checks one."""

    def __init__(self, program, run_dir: str, *, inputs, instrument, engine):
        self.program, self.dir, self.engine = program, run_dir, engine
        self.inputs, self.instrument = list(inputs), instrument  # the instrument of a single one's run, else None
        self.book = Book(program, programs.fingerprint(program))
        self.rebuild = Rebuild(program, instrument)
        # the journal so far: each row's start in µs, its instrument and its inputs
        self.t, self.labels = np.empty(0, dtype=np.int64), np.empty(0, dtype=object)
        self.values = np.empty((0, len(self.inputs)))
        self.checked = 0  # journal rows whose steps are checked
        self.left_out: set = set()  # the refused bars found in the journal
        self.days = {}    # day -> the row its bars end at
        # name -> (its reader, the column of its times, rows read of days still to come)
        self.files = {"trades": (Reader(self._path("trades.csv"), TRADE_COLUMNS), 2, []),
                      "fills": (Reader(self._path("fills.csv"), FILL_COLUMNS, FILLS_VERSION), 1, [])}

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
        self.left_out |= set(t[~keep].tolist())
        if before is not None:
            keep &= t < before
        self.t = np.concatenate([self.t, t[keep]])
        self.labels = np.concatenate([self.labels, np.array([r[1] for r in rows], dtype=object)[keep]])
        self.values = np.concatenate([self.values, values[keep]])
        self.days[day] = len(self.t)

    def backtest(self):
        """``strategy.backtest(journal)``, quietly: its warnings are about the data, and the user's to ask for."""
        import pandas as pd
        index = pd.DatetimeIndex(self.t.astype("datetime64[us]"), name="timestamp").tz_localize("UTC")
        if self.instrument is None:
            index = pd.MultiIndex.from_arrays([index, pd.Index(self.labels, dtype=object)],
                                              names=["timestamp", "instrument"])
        frame = pd.DataFrame(self.values, columns=self.inputs, index=index)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return self.program.backtest(frame, engine=self.engine)
            except (ValueError, TypeError, KeyError) as e:
                raise ParityError(f"the backtest refuses the bars the run traded on: {e}") from e

    def verify(self, day: str, res, before=None) -> dict:
        """Check ``day``, the next one, against ``res``, a backtest of every day loaded. Raises ``ParityError`` with
        the first difference; returns the day's counts."""
        start, stop = self.checked, self.days[day]
        splits = self.inputs.index("_split") if getattr(self.program, "splits", False) else None
        want = {"steps": [], "outputs": [], "trades": [], "fills": []}
        n_steps, at = 0, start
        for t, step in self.rebuild.steps(res.bars, start, stop):
            given = None
            if splits is not None:
                given = {}
                while at < stop and self.t[at] == t:
                    given[self.labels[at]] = float(self.values[at, splits])
                    at += 1
            rows = self.book.step(t, step, given)
            n_steps += 1
            for k in want:
                want[k] += getattr(rows, k)
        outputs = ("t", "instrument", *self.book.columns)
        got = {"outputs": Reader(self._path("outputs", f"{day}.csv"), outputs).read(),
               "steps": Reader(self._path("steps", f"{day}.csv"), STEP_COLUMNS).read(),
               "fills": self._rows_of("fills", day), "trades": self._rows_of("trades", day)}
        if before is not None:  # a killed run: its last bar's rows may be there or not
            for k, i, at_ in (("outputs", 0, str(before)), ("steps", 0, str(before)), ("fills", 1, iso(before)),
                              ("trades", 2, iso(before))):
                got[k] = [r for r in got[k] if r[i] != at_]
        for k, columns in (("outputs", outputs), ("steps", STEP_COLUMNS), ("fills", FILL_COLUMNS),
                           ("trades", TRADE_COLUMNS)):
            _same(k, day, columns, got[k], want[k])
        self._trade_table(day, res, got["trades"], start, stop)
        self.checked = stop
        return {"steps": n_steps, "bars": stop - start, "trades": len(got["trades"]), "fills": len(got["fills"])}

    def _trade_table(self, day, res, got, start, stop) -> None:
        """The run's trades are also the backtest's own trade table, whatever this package makes of the columns."""
        table = res.trades
        if stop == start or not len(table):
            want = []
        else:
            import pandas as pd
            lo = pd.Timestamp(int(self.t[start]), unit="us", tz="UTC")
            hi = pd.Timestamp(int(self.t[stop - 1]), unit="us", tz="UTC")
            table = table[(table["exit_time"] >= lo) & (table["exit_time"] <= hi)]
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
    the journal the backtest is not given."""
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

    def __str__(self) -> str:
        text = (f"{self.run_dir}: the backtest of the journal ({self.engine} engine) reproduces the run bit for bit: "
                f"{self.days} days, {self.steps} steps, {self.bars} bars, {self.fills} fills, {self.trades} trades")
        if self.uncommitted:
            text += f"\nnot finished by the run: {', '.join(self.uncommitted)}"
        for t, why in self.refused:
            text += f"\nleft out: the bar at {t}, which the run recorded as refused: {why}"
        if self.unchecked:
            text += f"\nnot checked: the last bar, {self.unchecked}, on which the run was cut short"
        return text


def _open(run_dir):
    run_dir = os.fspath(run_dir)
    manifest = read_manifest(run_dir)
    try:
        Lock(run_dir).release()  # nobody is writing it
    except OSError:
        pass  # a copy that can't be written has no writer
    return run_dir, manifest


def replay(run_dir, strategy=None, *, engine: str | None = None) -> Replay:
    """Check a finished run: the backtest of its bars journal must reproduce every step it wrote. ``strategy`` is the
    program that ran; a run started by ``weir run`` knows its file, which is imported again when it's left out.
    ``engine`` defaults to the run's; the other one is a check of the two engines as well.

    Raises ``ParityError`` naming the first difference, ``Refused`` for another program, and ``DataError`` for a
    file that is missing, damaged or edited since its day was finished."""
    run_dir, m = _open(run_dir)
    if strategy is None:
        source = m["program"].get("source")
        if source is None:
            raise ValueError("this run was started from Python, so it doesn't know its strategy's file: pass the "
                             "strategy, `replay(run_dir, strategy)`")
        strategy, _ = programs.load(source)
    programs.check(strategy)
    fp = f"{programs.fingerprint(strategy):016x}"
    if fp != m["program"]["fingerprint"]:
        raise Refused(f"{run_dir} ran another program: its fingerprint is {m['program']['fingerprint']}, "
                      f"`{strategy.name}`'s is {fp}")
    engine = engine or m["run"]["engine"]
    events = [dict(zip(EVENT_COLUMNS, r)) for r in Reader(os.path.join(run_dir, "events.csv"), EVENT_COLUMNS).read()]
    refused = {int(e["t"]): e["detail"] for e in events if e["event"] == "refused"}
    committed = {r[0]: dict(zip(DAY_COLUMNS, r))
                 for r in Reader(os.path.join(run_dir, "days.csv"), DAY_COLUMNS).read()}
    on_disk = {n[:-4] for n in os.listdir(os.path.join(run_dir, "bars")) if n.endswith(".csv")}
    days = sorted(on_disk | set(committed))
    for day, row in committed.items():
        for name in ("bars", "steps", "outputs"):
            path = os.path.join(run_dir, name, f"{day}.csv")
            if sha256(path) != row[f"sha256_{name}"]:
                raise DataError(f"{path} was changed after its day was finished")
    uncommitted = [d for d in days if d not in committed]
    check = Check(strategy, run_dir, inputs=m["bars"]["inputs"], instrument=m["bars"].get("instrument"), engine=engine)
    before = None
    if uncommitted:
        path = os.path.join(run_dir, "bars", f"{uncommitted[-1]}.csv")
        rows = Reader(path, None, BARS_VERSION).read() if os.path.getsize(path) else []
        before = int(rows[-1][0]) if rows else None
    days = [d for d in days if d in committed or before is not None]
    for day in days:
        check.load(day, refused, before)
    if set(refused) - check.left_out:
        raise DataError(f"events.csv says the bar at {iso(min(set(refused) - check.left_out))} was refused, and the "
                        "journal has no such bar")
    total = dict.fromkeys(("steps", "bars", "fills", "trades"), 0)
    if len(check.t):
        res = check.backtest()
        for day in days:
            counts = check.verify(day, res, before)
            if day in committed:
                for k, v in counts.items():
                    if str(v) != committed[day][k]:
                        raise DataError(f"days.csv says {committed[day][k]} {k} on {day}, and the files have {v}")
            for k in total:
                total[k] += counts[k]
        for k, (_, _, left) in check.files.items():
            if left:
                raise ParityError(f"{k}.csv has {len(left)} rows after the run's last bar")
    return Replay(run_dir, engine, len(days), **total, uncommitted=uncommitted,
                  unchecked=None if before is None else iso(before),
                  refused=[(iso(t), why) for t, why in sorted(refused.items())])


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
    source = data if isinstance(data, CsvBars) else CsvBars(data)
    inputs, times = m["bars"]["inputs"], set(m["bars"]["time_inputs"])
    single, universe = m["bars"].get("instrument"), set(m["run"]["universe"])
    ran = {}
    folder = os.path.join(run_dir, "bars")
    for name in sorted(os.listdir(folder)):
        for r in Reader(os.path.join(folder, name), ("t", "instrument", *inputs), BARS_VERSION).read():
            ran[(int(r[0]), r[1])] = [float(x) for x in r[2:]]
    labels = source.instrument if source.instrument is not None else [single] * len(source)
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

