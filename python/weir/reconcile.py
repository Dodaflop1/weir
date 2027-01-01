"""Real fills against the model's (design 0031): what the broker did, next to what the backtest says it should have.

    from weir.reconcile import read_fills, reconcile
    rec = reconcile(strategy, live.log, read_fills("private/fills.csv"))
    rec.orders                        # one row per model order: what was asked, filled and paid, on both sides
    rec.summary(by="instrument")      # the slippage measured, with its interval, and the fills missed
    rec.gap.total                     # model equity less the real fills', split into its causes, exactly
    print(rec.to_markdown())          # without money amounts or quantities

The model's side is ``strategy.backtest(log)``, so it needs no file of its own. The real side is the fill record: a CSV
file of executions (``# weir-fills 1``), which a paper run writes, a broker's export is turned into, or you write
yourself. They are joined by the client order id that a live strategy's intents carry (``intent["id"]``): send each
order under it.

Everything here happens after the fact and on this computer. Real fills never reach the strategy, nothing here sends an
order or opens a connection, and no broker's key is needed or read.

**Provisional** (design 0042): the names in ``__all__`` are public, but they may change in a 1.x feature release, with a
changelog entry. So may the record's format.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import math
import os
import re
import subprocess
import warnings
from bisect import bisect_left, bisect_right
from fractions import Fraction

import numpy as np

from . import calendars, clock, engine_py, panel
from .diagnostics import Diagnostic, WeirError, WeirWarning
from .overfitting import _t_quantile
from .run.orders import LEVEL, PortfolioOrders, StrategyOrders, order_id
from .run.paper import FILL_COLUMNS
from .sums import matmul

__all__ = ["reconcile", "read_fills", "order_id", "Fills", "Reconciliation", "Gap", "ProposedCosts",
           "SimBroker", "PrivacyWarning"]

VERSION = "# weir-fills 1"
OUTCOMES = ("cancel", "reject", "expire")
FINANCING = ("funding", "borrow", "interest", "fee")
CHARGES = ("commission",) + FINANCING
KINDS = ("fill",) + OUTCOMES + CHARGES
ORDER_TYPES = ("market", "limit", "stop", "stop_limit", "moc", "other")
STATUSES = ("full", "partial", "over", "real_missed", "model_missed", "both_missed")
ORDER_KINDS = ("market", "stop", "limit", "close", "rebalance", "liquidation", "delist", "rest")
TERMS = ("price", "commission", "quantity", "financing")
RESAMPLES = 10_000
DAY_US = 86_400_000_000
MODEL_FINANCING = {"funding": "funding", "borrow": "borrow", "carry": "interest"}  # 0022's columns, as record kinds
CLOCK_US = 2_000_000  # how far a broker's clock may be behind before a fill counts as too early
ZERO = Fraction(0)
NAN = math.nan
ACCOUNT = ""  # the "instrument" of a charge or a cost that belongs to no instrument
_DECIMAL = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d{1,3})?")
_SHORTENED = re.compile(r"\d([.,]\d+)?E\+\d+")
_TIME = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d(\.\d{1,6})?)?(Z|\+00:00)")
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)


class PrivacyWarning(UserWarning):
    """A fill record is inside a git work tree that doesn't ignore it, so it could be published by accident."""


# --- the record (§3.1) -----------------------------------------------------------------
class Row:
    """One row of the record, its numbers exact (``Fraction``), its time in µs. **Private.**"""
    __slots__ = ("line", "kind", "time", "instrument", "order_id", "exec_id", "side", "qty", "price", "commission",
                 "amount", "currency", "order_type", "bid", "ask", "book", "note")

    def key(self) -> tuple:
        """What makes two rows the same: every field but its place in the file."""
        return tuple(getattr(self, n) for n in self.__slots__[1:])


def iso(us) -> str:
    return str(np.datetime64(int(us), "us")) + "Z"


def _decimal(text, name, line):
    if text == "":
        return None
    if not _DECIMAL.fullmatch(text):
        raise ValueError(f"line {line}: `{name}` is {text!r}, not a decimal number")
    return Fraction(text)


def _parse(cells: dict, line: int) -> Row:
    """One row, checked. ``cells``: its columns as text."""
    r = Row()
    get = lambda n: (cells.get(n) or "").strip()  # noqa: E731
    r.line, r.kind = line, get("kind")
    if r.kind not in KINDS:
        raise ValueError(f"line {line}: `kind` is {r.kind!r}; use one of {', '.join(KINDS)}")
    text = get("time")
    if not _TIME.fullmatch(text):
        raise ValueError(f"line {line}: `time` is {text!r}, not a UTC time such as 2026-12-07T14:31:00.123456Z")
    try:
        r.time = (_dt.datetime.fromisoformat(text) - _EPOCH) // _dt.timedelta(microseconds=1)
    except ValueError as e:
        raise ValueError(f"line {line}: `time` is {text!r}: {e}") from None
    for n in ("instrument", "order_id", "exec_id", "currency", "order_type", "book", "note"):
        setattr(r, n, get(n))
    for n in ("qty", "price", "commission", "amount", "bid", "ask"):
        setattr(r, n, _decimal(get(n), n, line))
    side = get("side")
    r.side = {"buy": 1, "sell": -1, "": 0}.get(side)
    if r.side is None:
        raise ValueError(f"line {line}: `side` is {side!r}; use buy or sell")
    if r.order_type and r.order_type not in ORDER_TYPES:
        raise ValueError(f"line {line}: `order_type` is {r.order_type!r}; use one of {', '.join(ORDER_TYPES)}")
    if _SHORTENED.fullmatch(r.exec_id):
        raise ValueError(f"line {line}: `exec_id` is {r.exec_id!r}, a long number that a spreadsheet shortened: the "
                         "original is lost, so start again from the broker's file")
    if r.kind == "fill":
        for n in ("instrument", "exec_id"):
            if not getattr(r, n):
                raise ValueError(f"line {line}: a fill needs `{n}`")
        if not r.side:
            raise ValueError(f"line {line}: a fill needs `side`, buy or sell")
        for n in ("qty", "price"):
            v = getattr(r, n)
            if v is None or v <= 0:
                raise ValueError(f"line {line}: a fill needs a `{n}` above 0, not {get(n)!r}")
    elif r.kind in OUTCOMES:
        if not r.instrument:
            raise ValueError(f"line {line}: a {r.kind} needs `instrument`")
    elif r.amount is None:
        raise ValueError(f"line {line}: a {r.kind} charge needs `amount`")
    return r


def _resolve(rows) -> tuple:
    """Duplicates dropped, revisions applied, by the rows' lines (§3.1): ``(rows sorted, duplicates, revisions)``."""
    live: dict = {}   # (book, exec_id) -> the row that counts, and every row there was
    out, duplicates, revisions = [], 0, 0
    for r in sorted(rows, key=lambda r: r.line):
        if not r.exec_id:
            out.append(r)
            continue
        key = (r.book, r.exec_id)
        seen = live.get(key)
        if seen is not None and any(r.key() == s.key() for s in seen):
            duplicates += 1
        elif r.note.startswith("revises:"):
            if seen is None:
                raise ValueError(f"line {r.line}: a revision of execution {r.exec_id!r}, which no earlier line has")
            seen.append(r)
            revisions += 1
        elif seen is not None:
            raise ValueError(f"lines {seen[-1].line} and {r.line} are different rows with one `exec_id`, "
                             f"{r.exec_id!r}. If the later one corrects the earlier, start its `note` with "
                             "`revises:`")
        else:
            live[key] = [r]
    out += [s[-1] for s in live.values()]
    # rows without an exec_id (outcomes, charges) are told apart by their content, so the file's order never matters
    out.sort(key=lambda r: (r.time, r.exec_id, KINDS.index(r.kind), r.instrument, r.order_id, _text(r.amount),
                            r.note, r.book, r.line))
    return out, duplicates, revisions


def _text(x) -> str:
    """An exact number as decimal text (every number of a record is one)."""
    if x is None:
        return ""
    n, d = x.numerator, x.denominator
    k = 0
    while d != 1:
        n, k = n * 10, k + 1
        g = math.gcd(n, d)
        n, d = n // g, d // g
    digits = str(abs(n)).rjust(k + 1, "0")
    return ("-" if n < 0 else "") + (f"{digits[:-k]}.{digits[-k:]}" if k else digits)


class Fills:
    """A fill record, checked: ``frame`` (its rows, as text), ``duplicates`` and ``revisions`` (how many rows were
    dropped as repeated, or replaced an earlier one), ``skipped`` (what an adapter left out of a broker's export,
    and how often), ``books``, and ``sha256``, a hash of what the rows say, the same whatever their order in the file. ``write(path)`` writes it as a record. ``rows`` is private."""

    def __init__(self, rows, duplicates=0, revisions=0):
        self.rows, self.duplicates, self.revisions = rows, duplicates, revisions
        self.skipped: dict = {}
        self.books = sorted({r.book for r in rows})

    @classmethod
    def _of(cls, cells) -> "Fills":
        """From rows of text cells (dicts), in the order of a file: line 3 is the first."""
        return cls(*_resolve([_parse(c, i) for i, c in enumerate(cells, 3)]))

    def _cells(self) -> list:
        side = {1: "buy", -1: "sell", 0: ""}
        out = []
        for r in self.rows:
            d = {n: getattr(r, n) for n in FILL_COLUMNS}
            d.update({n: _text(d[n]) for n in ("qty", "price", "commission", "amount", "bid", "ask")},
                     time=iso(r.time), side=side[r.side])
            out.append([d[n] for n in FILL_COLUMNS])
        return out

    @property
    def frame(self):
        import pandas as pd
        return pd.DataFrame(self._cells(), columns=list(FILL_COLUMNS), dtype=object)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self._csv().encode("utf-8")).hexdigest()

    def _csv(self) -> str:
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerows([FILL_COLUMNS, *self._cells()])
        return f"{VERSION}\n{out.getvalue()}"

    def write(self, path) -> None:
        """Write the record to a new file. A folder made for it is ignored by git (a ``.gitignore`` holding ``*``)."""
        path = os.path.abspath(os.fspath(path))
        private_folder(os.path.dirname(path))
        with open(path, "x", encoding="utf-8", newline="") as f:
            f.write(self._csv())
        check_private(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        n = sum(r.kind == "fill" for r in self.rows)
        return f"<weir fills: {n} executions, {len(self.rows) - n} other rows>"


def private_folder(path) -> None:
    """Make a folder for account data, ignored by git, if it isn't there. **Private.**"""
    if not os.path.isdir(path):
        os.makedirs(path)
        with open(os.path.join(path, ".gitignore"), "x", encoding="utf-8", newline="\n") as f:
            f.write("*\n")


def check_private(path, strict=False) -> None:
    """Warn (``PrivacyWarning``) when a file of account data is in a git work tree that doesn't ignore it, or with
    ``strict`` refuse it. **Private.**"""
    path = os.path.realpath(os.fspath(path))
    folder = root = os.path.dirname(path)
    while not os.path.exists(os.path.join(root, ".git")):
        up = os.path.dirname(root)
        if up == root:
            return
        root = up
    try:  # git's own answer, asked locally; without git installed, nothing says that the file is ignored
        done = subprocess.run(["git", "-C", folder, "check-ignore", "-q", "--", path], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if done.returncode == 0:
            return
    except OSError:
        pass
    line = "/" + os.path.relpath(path, root).replace(os.sep, "/")
    text = (f"{path} holds account data and is in a git work tree that doesn't ignore it: a `git add .` would add it. "
            f"Add this line to {os.path.join(root, '.gitignore')}: {line}")
    if strict:
        raise ValueError(text)
    warnings.warn(text, PrivacyWarning, stacklevel=engine_py._user_stacklevel())


def read_fills(path, *, strict_private=False) -> Fills:
    """Read and check a fill record. A line it can't use raises a ``ValueError`` naming the line and the reason.

    Warns (``PrivacyWarning``) when the file is in a git work tree and not ignored; ``strict_private=True`` refuses it
    instead."""
    check_private(path, strict_private)
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    first, _, rest = text.partition("\n")
    first = first.rstrip("\r")
    if first.strip('"').rstrip(";").strip('"') == VERSION and first.endswith(";"):
        raise ValueError("the record was saved with semicolons between its cells, as a spreadsheet does in some "
                         "countries: save it as CSV with commas")
    if first.strip('"').rstrip(",").strip('"') != VERSION:  # a spreadsheet pads the line to the table's width
        raise ValueError(f"line 1: a fill record starts with the line `{VERSION}`, not {first[:40]!r}")
    reader = csv.reader(io.StringIO(rest, newline=""))
    header = next(reader, None)
    if header is None:
        raise ValueError("line 2: the record has no header")
    header = [h.strip() for h in header]
    while header and not header[-1]:
        header.pop()
    unknown = [h for h in header if h not in FILL_COLUMNS]
    missing = [h for h in ("kind", "time") if h not in header]
    if unknown or missing or len(set(header)) != len(header):
        why = (f"no column `{missing[0]}`" if missing else f"an unknown column, {unknown[0]!r}" if unknown
               else "a column twice")
        raise ValueError(f"line 2: the header has {why}; a record's columns are {', '.join(FILL_COLUMNS)}")
    rows, line = [], 3
    for cells in reader:
        if cells:
            while len(cells) > len(header) and not cells[-1]:
                cells.pop()
            if not any(cells):
                line = 2 + reader.line_num
                continue
            if len(cells) != len(header):
                raise ValueError(f"line {line}: {len(cells)} cells, and the header has {len(header)}")
            rows.append(_parse(dict(zip(header, cells)), line))
        line = 2 + reader.line_num
    return Fills(*_resolve(rows))


# --- the model's side (§3.3, step 1) -----------------------------------------------------
def dec(x) -> Fraction:
    """A model's float as the decimal it prints as: what a paper run writes in the record. **Private.**"""
    return Fraction(repr(float(x)))


class _Fill:
    """One fill of the model."""
    __slots__ = ("bar", "reason", "code", "slot", "q", "px", "qf", "pf", "cost", "raw", "part", "volume")


class _Order:
    """One order of the model: every bar it was listed on, and its fills."""
    __slots__ = ("base", "instrument", "reason", "kind", "side", "first", "sent", "requested", "fills", "execs",
                 "matched", "outcome")

    def __init__(self, base, instrument, reason, first):
        self.base, self.instrument, self.reason, self.first = base, instrument, reason, first
        self.kind, self.side, self.requested = "market", 0, NAN
        self.sent: dict = {}     # N -> (the bar it was sent on, its type, its level)
        self.fills: list = []
        self.execs: list = []    # the real executions matched to it
        self.matched = "id"
        self.outcome = ""


class _Lane:
    """One instrument's bars."""

    def __init__(self, name, t, ohlc, split, position, mark):
        self.name, self.t, self.split, self.position, self.mark = name, t, split, position, mark
        self.open, self.high, self.low, self.close = ohlc
        self.orders: list = []
        self.lot = None
        self.carried: list = []  # the fills from before ``start``, which the account is taken to have made too
        self.hidden: dict = {}  # bar -> the signed quantity of an exit from before ``start`` that no column shows

    def step(self) -> int:
        """The bars' length: the shortest time between two of them (0 for one bar)."""
        return min((b - a for a, b in zip(self.t, self.t[1:])), default=0)

    def at(self, us) -> int:
        """The bar a time falls in: the last that had started (the first bar for a time before it)."""
        return max(bisect_right(self.t, us) - 1, 0)


def _kind(reason, typ) -> str:
    """D6's order kinds, from an order's reason and type."""
    if reason in ("rebalance", "liquidation", "delist", "rest"):
        return reason
    if typ == "moc" or typ == "market_on_close":
        return "close"
    return {"stop": "stop", "stop_limit": "stop", "limit": "limit"}.get(typ, "market")


class _Model:
    """``backtest(log)`` as orders with their ids, fills and prices before costs."""

    def __init__(self, program, log, instrument=None, start=None):
        self.program = program
        self.single = None  # a single instrument's name, else None
        self.portfolio = _is_portfolio(program)
        self._refuse()
        frame, inputs, single = _canonical(program, log, instrument)
        self.single = single
        from . import ledger
        with ledger.inside(), warnings.catch_warnings():  # a check, not a trial (design 0027)
            warnings.simplefilter("ignore")  # its warnings are about the data, and the user's own backtest gives them
            self.res = program.backtest(frame)
        from .order_ids import program_fingerprint
        self.fp = program_fingerprint(program)
        self.costs = program.costs if self.portfolio else program.costs_used
        node = next(n for n in program.ir.nodes if n.op in ("broker", "portfolio"))
        self.params = node.params
        self.pv, tick = 1.0, None
        if not self.portfolio:
            bc = engine_py.broker_costs(node.params)
            self.pv, tick = bc["pv"], Fraction(*bc["tick"]) if bc["tick"] else None
        elif len(node.params) >= 15 and node.params[14]:
            tick = Fraction(int(node.params[13]), int(node.params[14]))
        self.tick = tick
        c = self.costs._constants()
        self.adv = dec(c.slippage) + dec(c.half_spread) + (tick or 0) * (c.slippage_ticks + c.half_spread_ticks)
        self.lanes: dict = {}
        self.orders: dict = {}   # base -> _Order
        bars = self.res.bars
        self._expect(frame, inputs, single, bars, start)
        for lane in self.lanes.values():
            self._raws(lane)
        self.times = sorted({t for lane in self.lanes.values() for t in lane.t})
        self.start, self.before = start, set()  # the bases of the orders that were over by then
        self.held: list = []  # (instrument, position): what the model held at ``start``
        if start is not None:
            self._begin(start)
        self.named = {str(name): lane for name, lane in self.lanes.items()}  # as a record names them

    def _refuse(self) -> None:
        from .compiler import Signal
        from .orders import Strategy
        p = self.program
        if not isinstance(p, Signal):
            raise TypeError(f"`reconcile` needs a `@strategy` or a `@portfolio`, not {type(p).__name__}")
        if not isinstance(p, Strategy) and not self.portfolio:
            raise TypeError(f"`{p.name}` is a signal: it has no orders to reconcile")
        if p.futures is not None:
            raise ValueError(f"`{p.name}` trades a futures chain (design 0038): its rolls can't be reconciled yet")
        if p.event_inputs:
            raise ValueError(f"`{p.name}` reads events ({', '.join(n for n, _ in p.event_inputs)}), so its log alone "
                             "doesn't give its backtest, and it can't be reconciled yet")
        if p.dividends is not None:  # their cash is in no fill and no charge: the record would need a kind for it
            raise ValueError(f"`{p.name}` is paid cash dividends (`dividends=\"cash\"`, design 0020): they can't be "
                             "reconciled yet")
        if getattr(p, "_worst_fill", False):  # design 0026: a bound for a backtest, not a price an order could get
            raise ValueError(f"`{p.name}` fills at the bar's worst price (`fragility()`'s `worst_fill` row, design 0026), "
                             "which no real order is meant to match: reconcile the strategy itself")
        if not self.portfolio and p.ir.scaling:  # adds, parts and legs: a bar has more fills than two exits and an entry
            raise ValueError(f"`{p.name}` adds to its trades or closes them in parts (`pyramiding=`, `leg()`, `part()`, "
                             "design 0036, phase 5): it can't be reconciled yet")
        if self.portfolio and (p.fills == "close" or p.absent == "last_close"):
            raise ValueError(f"`{p.name}` can't trade live (`fills=\"close\"` or `absent=\"last_close\"`), so there "
                             "are no real fills to reconcile")
        if not self.portfolio and p.capacity is not None and p.capacity.open_from == "fill_bar":
            raise ValueError(f"`{p.name}` can't trade live (`Capacity(open_from=\"fill_bar\")`), so there are no real "
                             "fills to reconcile")

    def _begin(self, start) -> None:
        """Leave out what happened before ``start`` (µs): a warm-up's orders, which nobody sent."""
        if self.times and start > self.times[-1]:
            raise ValueError(f"`start` is {iso(start)}, after the log's last bar ({iso(self.times[-1])}): there is nothing "
                             "to compare. A time without a zone is read as UTC")
        for lane in self.lanes.values():
            i = bisect_left(lane.t, start)
            q = float(lane.position[i - 1]) if i else 0.0
            if q and q == q:
                self.held.append((str(lane.name), q))
            keep = []
            for o in lane.orders:
                early = [f for f in o.fills if f.bar < i]
                lane.carried += early
                o.fills = [f for f in o.fills if f.bar >= i]
                if o.fills or any(s[0] >= i for s in o.sent.values()):
                    if early:
                        o.requested -= sum(abs(f.qf) for f in early)
                    keep.append(o)
                else:
                    self.before.add(o.base)
                    del self.orders[o.base]
            lane.orders = keep

    # --- the orders -----------------------------------------------------------------------
    def _expect(self, frame, inputs, single, bars, start) -> None:
        from .run.book import Rebuild
        panel_ = bars.index.nlevels == 2
        labels = np.asarray(bars.index.get_level_values(1), dtype=object) if panel_ else np.array([single] * len(bars),
                                                                                                    dtype=object)
        us = _index_us(bars.index.get_level_values(0) if panel_ else bars.index)
        col = {c: bars[c].to_numpy(dtype=float) for c in bars.columns}
        splits = self.program.splits
        for name in dict.fromkeys(labels.tolist()):
            r = np.flatnonzero(labels == name)
            r = r[np.argsort(us[r], kind="stable")]
            nan = np.full(len(r), NAN)
            ohlc = [inputs[n][r] if n in inputs else nan for n in ("open", "high", "low", "close")]
            split = np.array([engine_py.split_ratio(x) for x in inputs[self.program.SPLIT_INPUT][r]]) if splits else None
            lane = _Lane(name, us[r].tolist(), ohlc, split, col["units" if self.portfolio else "position"][r],
                         col["mark"][r] if self.portfolio else None)
            lane.cols = {c: v[r] for c, v in col.items()}
            self.lanes[name] = lane
        if self.portfolio:
            self._lots(inputs, labels)
            if splits and self.program._lots and any((lane.split != 1.0).any() for lane in self.lanes.values()):
                raise ValueError(f"`{self.program.name}` trades whole lots across a split, which leaves cash in lieu: "
                                 "it can't be reconciled yet")
        # rows in time order, each time's in the order of the lanes: what `Rebuild` reads a step from
        order = np.argsort(us, kind="stable")
        bars = bars.iloc[order]
        who, books, at = labels[order], {}, dict.fromkeys(self.lanes, -1)
        whole = PortfolioOrders(self.fp) if self.portfolio else None
        row = 0
        for t, step in Rebuild(self.program, single).steps(bars, 0, len(bars)):
            here = []
            while row < len(who) and self.lanes[who[row]].t[at[who[row]] + 1:at[who[row]] + 2] == [t] and \
                    who[row] not in here:
                here.append(who[row])
                at[who[row]] += 1
                row += 1
            if self.portfolio:
                orders, fills = whole.step(t, step)
                for o in orders:
                    self._listed(o["instrument"], at[o["instrument"]], o, o["qty"], t)
                for f, given in zip(fills, [*step.expected_fills.values(), *step.delist_closes.values()], strict=True):
                    self._filled(f["instrument"], at[f["instrument"]], f, given.qty, given.price, given.cost, abs(given.qty))
                continue
            for name in here:
                s, lane, i = step[0][name], self.lanes[name], at[name]
                if name not in books:
                    books[name] = StrategyOrders(self.fp, name)
                bar = dict(zip(("open", "high", "low", "close"), (float(x[i]) for x in
                                                                (lane.open, lane.high, lane.low, lane.close))))
                q = float(lane.split[i]) if lane.split is not None else 1.0
                waiting = books[name].entry
                orders, fills = books[name].step(t, s, bar, q)
                for f, given in zip(fills, s.expected_fills, strict=True):
                    signed = f["qty"] if f["side"] == "buy" else -f["qty"]
                    if given["kind"] == "unknown":
                        # it leaves the model flat, so nothing after it hangs on its price
                        if start is None or t >= start:
                            raise ValueError(
                                f"`{self.program.name}` can't be reconciled over {iso(t)} yet: an account rule closed a "
                                "position there, and the entry after it closed on the same bar, at a price that no column "
                                "holds. Reconcile the bars after it with a later `start=`, and those before it by cutting "
                                "the log there")
                        lane.hidden[i] = dec(signed)
                        continue
                    self._filled(name, i, f, signed, f["price"], None, abs(given.get("requested", signed)))
                asked = abs(s.values["entry_req"])
                if waiting is not None and asked == asked and not any(f["reason"] == "entry" for f in fills):
                    # the capacity model asked for it and filled nothing (0021)
                    self.orders[books[name]._id(waiting[0], "entry", waiting[0][1]).split(".")[0]].requested = asked
                held = abs(s.values["position"])
                for o in orders:
                    if o["type"] == "market_on_close":  # listed and filled on one bar, or nothing was held
                        if o["id"].partition(".")[0] not in self.orders:
                            cut = next((u["requested"] for u in s.unfilled if u["kind"] == o["reason"]), 0.0)
                            self._listed(name, i, o, abs(cut), t)
                            self.orders[o["id"].partition(".")[0]].side = (cut > 0) - (cut < 0)
                        continue
                    asked = held if o["reason"] != "entry" else self._entry_size() if o["qty"] is None else o["qty"]
                    self._listed(name, i, o, asked, t)

    def _entry_size(self) -> float:
        """What an entry asks for before it fills, when that is one number: not a series', nor what a lot rounds."""
        size = self.program.size_used  # the rules' `Orders(size=)`, or the decorator's
        fixed = size.mode == 0.0 and isinstance(size.value, (int, float)) and self.program.lot is None
        return float(size.value) if fixed else NAN

    def _lots(self, inputs, labels) -> None:
        """Each instrument's lot, when it is a constant or an input column."""
        ir = self.program.ir
        lot = ir.nodes[next(n for n in ir.nodes if n.op == "portfolio").args[5]]
        for name, lane in self.lanes.items():
            x = lot.params[0] if lot.op == "const" else None
            if lot.op == "input":
                values = inputs.get(self.program.inputs[int(lot.params[0])][0], np.zeros(0))
                x = values[np.flatnonzero(labels == name)[-1]] if len(values) else None
            lane.lot = dec(x) if x is not None and math.isfinite(x) and x > 0.0 else None

    def _order(self, name, oid, reason, bar) -> _Order:
        base, _, n = oid.partition(".")
        o = self.orders.get(base)
        if o is None:
            o = self.orders[base] = _Order(base, name, reason, bar - int(n))
            self.lanes[name].orders.append(o)
        elif (o.instrument, o.reason, o.first) != (name, reason, bar - int(n)):
            lane, other = self.lanes[name], self.lanes[o.instrument]
            raise ValueError(f"two orders have one id, {base}: {o.reason} of {o.instrument} decided at "
                             f"{iso(other.t[o.first])}, and {reason} of {name} decided at {iso(lane.t[bar - int(n)])}")
        return o

    def _reason(self, d) -> str:
        """An order's reason, the same for what is listed and what fills."""
        why = d["reason"]
        if why == "reverse":
            return "entry"
        return LEVEL if why == "account" and d["type"] == "stop" else why

    def _listed(self, name, bar, d, asked, t) -> None:
        lane, base, n = self.lanes[name], *d["id"].split(".")
        reason = self._reason(d)
        if self.portfolio:  # N counts cross-sections, and a liquidation is listed without a bar too: count its own
            o = self.orders.get(base)
            if o is None:
                o = self.orders[base] = _Order(base, name, reason, bar)
                lane.orders.append(o)
        else:
            if reason == "exit" and base in self.orders:
                reason = self.orders[base].reason
            elif reason == "exit" and self._is_rest(name, base, bar - int(n)):
                reason = "rest"
            o = self._order(name, d["id"], reason, bar)
        o.sent[int(n)] = (bar, d["type"], d["price"], t)
        o.kind = _kind(reason, d["type"])
        o.side = {"buy": 1, "sell": -1}.get(d["side"], o.side)
        if asked == asked and not o.fills:
            o.requested = float(asked)

    def _is_rest(self, name, base, first) -> bool:
        t = self.lanes[name].t
        return first >= 0 and order_id(self.fp, t[first], name, "rest").partition(".")[0] == base

    def _filled(self, name, bar, d, qty, price, cost, asked) -> None:
        lane, (base, n) = self.lanes[name], d["id"].split(".")
        reason = self._reason(d)
        if self.portfolio:
            o = self.orders.get(base)
            if o is None:
                o = self.orders[base] = _Order(base, name, reason, bar)
                o.sent[int(n)] = (bar, d["type"], None, lane.t[bar])
                lane.orders.append(o)
        else:
            # a flat-by close listed after a row without prices fills at the next open instead (0037, D6)
            same_bar = d["reason"] in ("close", "flat_time") and base not in self.orders
            o = self._order(name, d["id"], reason, bar if same_bar else bar - 1)
            if int(n) not in o.sent:  # a bracket that filled on its entry's own bar, or a market-on-close
                o.sent[int(n)] = (bar if same_bar else max(bar - 1, 0), d["type"], None, lane.t[bar])
        f = _Fill()
        f.bar, f.reason, f.qf, f.pf = bar, d["reason"], float(qty), float(price)
        f.q, f.px, f.cost = dec(qty), dec(price), None if cost is None else dec(cost)
        f.raw, f.part, f.volume = ZERO, NAN, NAN
        o.side = 1 if qty > 0 else -1
        if not o.fills:
            o.kind = _kind(reason, d["type"])
            if not self.portfolio or o.requested != o.requested:  # a portfolio's is its order's, as listed
                o.requested = asked
        elif reason != "rest":  # a reversal closes one position and opens another
            o.requested += asked
        o.fills.append(f)

    # --- the price before costs (§3.4) -------------------------------------------------------
    def _raws(self, lane) -> None:
        """Every fill's price before slippage, spread and impact, read from the log, checked against what the broker
        charged. A mismatch is a bug in Weir, and raises."""
        fills = sorted(((f, o) for o in lane.orders for f in o.fills), key=lambda x: x[0].bar)
        if self.portfolio:
            for f, _ in fills:
                f.raw = dec((lane.close if f.reason == "delist" else lane.open)[f.bar])
                self._check(lane, f, self.adv)
                f.cost = f.cost if f.cost is not None else ZERO
            return
        p, b, tick = self.program, lane.cols, self.tick
        pct = engine_py.broker_cost_bits(self.params)
        cap = engine_py.broker_capacity(self.params)
        bc = engine_py.broker_costs(self.params)
        fee = p.margin.liquidation_fee_pct / 100.0 if p.margin is not None else 0.0
        impacts = None
        if cap and not pct:
            from .orders import _Impacts, _margin_constants
            r = self.res if self.res.bars.index.nlevels == 1 else self.res[lane.name]
            impacts = _Impacts(self.params, b, r._prices, tick, _margin_constants(p.ir), lane.split)
        by_bar: dict = {}
        for f, _ in fills:
            by_bar.setdefault(f.bar, []).append(f)
        for t, here in by_bar.items():
            entry = [f for f in here if f.reason == "entry"]
            exits = [f for f in here if f.reason != "entry"]
            late = bool(entry) and engine_py.after_entry(b["exit_reason"][t])
            here[:] = entry + exits if late else exits[:1] + entry + exits[1:]
            used = 0
            for f in here:
                f.slot = 1 if f.reason == "entry" else (0, 2)[used]
                if f.slot != 1:
                    if used == 0 and math.isnan(b["exit_price"][t]):
                        f.slot = 2
                    used += 1
                f.code = 0.0 if f.slot == 1 else b[("exit_reason", "", "exit2_reason")[f.slot]][t]
                aq = abs(f.qf)
                f.cost = dec(((aq * bc["pv"]) * abs(f.pf)) * bc["rate"] + aq * bc["unit"] + bc["order"])
                if f.code == engine_py.LIQUIDATION:
                    f.cost += dec(fee * ((aq * bc["pv"]) * abs(f.pf)))
            if impacts is not None:
                if late and any(f.code in (engine_py.STOP, engine_py.TARGET) for f in exits):
                    raise ValueError(f"`{p.name}` can't be reconciled yet: with `capacity=`, a stop or target that fills "
                                     "on its entry's own bar has a price before costs that no column holds. With percent "
                                     "costs (`Costs(slippage_pct=...)`) it has one")
                money = impacts.bar(t, [(f.slot, f.code, f.pf, f.qf, 1.0 if f.qf > 0 else -1.0) for f in here])
                for f, (raw, volume, u), paid in zip(here, impacts.read, money, strict=True):
                    f.raw = dec(raw) * tick if tick is not None else dec(raw)
                    f.part, f.volume = _participation(u, volume), volume
                    self._check(lane, f, self.adv + dec(paid) / dec(abs(f.qf) * bc["pv"]))
                continue
            u = 0.0
            for k, f in enumerate(here):
                side = 1 if f.qf > 0 else -1
                adverse = self.adv
                if pct:
                    adverse = dec(b[("exit_adverse", "entry_adverse", "exit2_adverse")[f.slot]][t])
                raw, sure = self._raw(lane, f, t, k, here)
                if raw == raw:
                    f.raw = dec(raw)
                    if sure:
                        self._check(lane, f, adverse)
                if raw != raw or not _close(f.px - f.raw, side * adverse, f.px):
                    f.raw = f.px - side * adverse
                if cap:
                    u += abs(f.qf)
                    at_open = f.code != engine_py.CLOSE and f.raw == dec(lane.open[t])
                    f.volume = self._open_volume(lane, t) if at_open else float(b["volume"][t])
                    f.part = _participation(u, f.volume)

    def _raw(self, lane, f, t, k, here) -> tuple:
        """``(price, whether it can only be that)``: §3.4's rules on the bar and the levels of the bar before."""
        from .orders import _raw_price
        b = lane.cols
        o, c = float(lane.open[t]), float(lane.close[t])
        side = 1.0 if f.qf > 0 else -1.0
        if f.code in (engine_py.ACCOUNT_EXIT, engine_py.FLAT_TIME):
            return float(b["rule_fill"][t]) if "rule_fill" in b else NAN, False
        q = 1.0 if lane.split is None else float(lane.split[t])
        lv = [float(b[n][t - 1]) if t else NAN for n in ("stop", "target", "entry_limit", "entry_stop", "liq_price")]
        after_entry = k > 0 and here[k - 1].slot == 1
        if f.slot != 1 and f.code in (engine_py.STOP, engine_py.TARGET, engine_py.LIQUIDATION) and after_entry:
            return NAN, False  # a level decided with the entry and priced from its fill: no column holds it
        return _raw_price(f.slot, f.code, side, o, c, lv), q == 1.0 and f.code != engine_py.LIQUIDATION

    def _check(self, lane, f, adverse) -> None:
        side = 1 if f.q > 0 else -1
        if not _close(side * (f.px - f.raw), adverse, f.px):
            raise ValueError(f"the model's {f.reason} of {lane.name} at {iso(lane.t[f.bar])} filled at {f.pf!r}, "
                             f"which isn't its price before costs, {float(f.raw)!r}, plus what it was charged; this is "
                             "a bug in Weir")

    @staticmethod
    def _open_volume(lane, t) -> float:
        from .orders import held_units
        if not t:
            return NAN
        w = float(lane.cols["open_volume"][t - 1])
        if lane.split is None:
            return w
        last = t - 1
        while last >= 0 and math.isnan(lane.cols["equity"][last]):  # a bar without all its prices
            last -= 1
        return w * held_units(1.0, lane.split, last, t)

    def commission(self, f, qty: Fraction, money: Fraction) -> Fraction:
        """The model's commission on a real fill of ``qty`` units for ``money`` (quantity times price), when the record
        doesn't give it. ``f``: the model's fill, if any."""
        if f is not None and abs(f.q) == qty and money == qty * f.px:
            return f.cost
        c = self.costs
        return (dec(self.pv) * money * dec(c.commission_pct) / 100 + qty * dec(c.commission_per_unit)
                + dec(c.commission_per_order))


def _close(a, b, scale) -> bool:
    return abs(a - b) <= Fraction(1, 10 ** 11) * max(abs(scale), abs(a), Fraction(1, 10 ** 6))


def _participation(u, volume) -> float:
    """0021 §3.1's ``u / W``, with its floors."""
    if volume == math.inf:
        return 0.0
    p = u / volume if volume > 0.0 else 1.0
    return p if math.isfinite(p) else 1.0


def _is_portfolio(program) -> bool:
    from .portfolio import Portfolio
    return isinstance(program, Portfolio)


def _index_us(index) -> np.ndarray:
    return np.asarray(clock.to_us(index, "the log's index"), dtype=float).astype(np.int64)


def _canonical(program, log, instrument) -> tuple:
    """``(frame, its input columns, the single instrument's name or None)``: the log on UTC times."""
    import pandas as pd
    if not isinstance(log, pd.DataFrame):
        raise TypeError(f"`log` must be the bars the strategy traded on, a pandas DataFrame such as `live.log`, not "
                        f"{type(log).__name__}")
    names = [n for n, _ in program.inputs]
    log = log[[c for c in log.columns if c in names]]
    if log.index.nlevels == 2:
        if instrument is not None:
            raise ValueError("`instrument=` names a single instrument's bars; this log names its own")
        long = panel.from_long(log, {})
        index = pd.MultiIndex.from_arrays([_utc(long.us), pd.Index(long.instruments, dtype=object)],
                                          names=["timestamp", "instrument"])
        frame = log.set_axis(index)
    else:
        time = next((n for n, ty in program.inputs if ty.is_time and n in log.columns), None)
        if time is None and not isinstance(log.index, pd.DatetimeIndex):
            raise ValueError("the log's bars have no times: index it by time")
        us = clock.to_us(log.index if time is None else log[time], time or "the log's index")
        frame = log.set_axis(_utc(us))
        if _is_portfolio(program):  # its backtest names one instrument by itself
            instrument = None
        else:
            instrument = program.name if instrument is None else instrument
    inputs = {c: np.asarray(frame[c], dtype=float) for c in frame.columns
              if not dict(program.inputs)[c].is_time and not dict(program.inputs)[c].is_category}
    return frame, inputs, instrument


def _utc(us):
    import pandas as pd
    return pd.DatetimeIndex(np.asarray(us, dtype=np.float64).astype(np.int64).astype("datetime64[us]"),
                            name="timestamp").tz_localize("UTC")


# --- matching (§3.3) ----------------------------------------------------------------------
def _suffix(oid) -> int | None:
    """The N of ``base.N`` or ``base.N.k``: the send that filled."""
    n = oid.split(".")[1:2]
    return int(n[0]) if n and n[0].isdigit() else None


def _sync_bases(model, instruments) -> dict:
    """The base ids a runner's corrective orders can have (0034, §3.5): one per step and instrument."""
    return {order_id(model.fp, t, i, "sync").partition(".")[0]: (t, i) for i in sorted(instruments)
            for t in model.times}


def _match(model, rows, match) -> tuple:
    """Joins the record's executions and outcomes to the model's orders: ``(sync, unexpected, outside)``, the executions that
    belong to none (``sync`` with the step that sent each), and how many the log doesn't reach."""
    left, bare, before = [], [], 0
    also = _strategy_named(model)
    for r in rows:
        if r.kind not in ("fill", *OUTCOMES):
            continue
        base = r.order_id.partition(".")[0]
        base = also.get(base, base)
        if base in model.before:
            before += r.kind == "fill"
            continue
        o = model.orders.get(base) if base else None
        if o is not None and str(o.instrument) == r.instrument and (not r.side or not o.side or r.side == o.side):
            if r.kind == "fill":
                o.execs.append(r)
                o.side = o.side or r.side
            else:
                o.outcome = r.kind
        elif r.kind == "fill":
            (left if base else bare).append(r)
    sync, unexpected = [], []
    if left:
        steps = _sync_bases(model, {r.instrument for r in left} & set(model.named))
        for r in left:
            step = steps.get(r.order_id.partition(".")[0])
            if step is not None and step[1] == r.instrument:
                sync.append((r, step[0]))
            else:
                unexpected.append(r)
    if match == "id_then_nearest":
        bare = _nearest(model, bare)
    unexpected += bare
    unexpected.sort(key=lambda r: (r.time, r.exec_id))
    lo, hi = _window(model)
    inside = [r for r in unexpected if lo <= r.time <= hi]
    return [s for s in sync if lo <= s[0].time], inside, before + len(unexpected) - len(inside) + sum(
        r.time < lo for r, _ in sync)


def _window(model) -> tuple:
    """The times (µs) the log speaks about: from its first bar, or ``start``, to the end of its last."""
    if not model.times:
        return 0, -1
    lo = model.times[0] if model.start is None else max(model.start, model.times[0])
    return lo, model.times[-1] + max(lane.step() for lane in model.lanes.values())


def _strategy_named(model) -> dict:
    """``{an order's base id made with the strategy's name: its base}``, for a single instrument that ``instrument=``
    names: what ``live()`` gives when nobody tells it the market."""
    if model.single is None or model.single == model.program.name:
        return {}
    lane, out = model.lanes[model.single] if model.lanes else None, {}
    for o in lane.orders if lane is not None else ():
        if 0 <= o.first < len(lane.t):
            out[order_id(model.fp, lane.t[o.first], model.program.name, o.reason).partition(".")[0]] = o.base
    return out


def _check_names(model, executions) -> None:
    """A record none of whose instruments the log has can't be compared: say which names they are."""
    theirs = sorted({r.instrument for r in executions})
    if not theirs or not model.named or set(theirs) & set(model.named):
        return
    shown = ", ".join(map(repr, theirs[:3])) + (", ..." if len(theirs) > 3 else "")
    if model.single is not None:
        raise ValueError(f"the record's fills are of {shown}, and this log's orders are named {model.single!r}"
                         + (", after the strategy" if model.single == model.program.name else "")
                         + f": pass `instrument={theirs[0]!r}`, and give `live(instrument=...)` the same name")
    ours = ", ".join(map(repr, list(model.named)[:3])) + (", ..." if len(model.named) > 3 else "")
    raise ValueError(f"the record's fills are of {shown}, and the log's instruments are {ours}: write the log's names in "
                     "the record (an adapter's `universe=` maps them)")


def _nearest(model, bare) -> list:
    """D4's fallback for executions without an id, one pass in time order: an order of the same instrument and side the
    model filled within one bar, the one whose quantity still unmatched is nearest. Returns the rest."""
    rest, open_ = [], {}
    for o in model.orders.values():
        left = sum((abs(f.q) for f in o.fills), ZERO) - sum((r.qty for r in o.execs), ZERO)
        if left > 0:
            open_.setdefault((str(o.instrument), o.side), []).append([left, o])
    for r in bare:
        best = None
        for item in open_.get((r.instrument, r.side), ()):
            left, o = item
            at = model.lanes[o.instrument].at(r.time)
            if left > 0 and min(abs(at - f.bar) for f in o.fills) <= 1:
                rank = (abs(left - r.qty), o.fills[0].bar, o.base)
                if best is None or rank < best[0]:
                    best = rank, item
        if best is None:
            rest.append(r)
            continue
        item = best[1]
        item[0] -= r.qty
        item[1].execs.append(r)
        item[1].matched = "nearest"
    return rest


def _allot(o) -> dict:
    """Which of the model's fills each real execution of an order stands against: ``{model fill: [(row, qty)]}``. By
    the bar the execution's send could fill on, then in the order the model filled."""
    out = {id(f): [] for f in o.fills}
    bars = sorted({f.bar for f in o.fills})
    room = {id(f): abs(f.q) for f in o.fills}
    for r in o.execs:
        bar = bars[-1]
        n = _suffix(r.order_id) if len(bars) > 1 else None
        if n in o.sent:
            sent = o.sent[n][0]
            bar = next((b for b in bars if b > sent), bars[-1])
        here, left = [f for f in o.fills if f.bar == bar], r.qty
        for f in here:
            take = left if f is here[-1] else min(left, room[id(f)])
            if take > 0:
                out[id(f)].append((r, take))
                room[id(f)] -= take
                left -= take
    return out


# --- estimates with their uncertainty (D7) ---------------------------------------------------
def _resampled(sums, seed, resamples) -> np.ndarray:
    """``resamples`` draws of whole sessions, with replacement: each one's sums. ``sums``: a row per session."""
    n = len(sums)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=resamples)
    return matmul(draws.astype(np.float64), sums)


def _by_session(sessions, *columns) -> np.ndarray:
    names, at = np.unique(np.asarray(sessions), return_inverse=True)
    return np.stack([np.bincount(at, weights=c, minlength=len(names)) for c in columns], axis=1)


def _t(sessions, p) -> float:
    return _t_quantile(p, sessions - 1) if sessions > 1 else NAN


def _mean(sessions, w, a, seed=0, resamples=RESAMPLES) -> tuple:
    """``(mean, its standard error, sessions)``: the ``w``-weighted mean of ``a``, the error from a bootstrap of whole
    sessions, since the fills of a day move together."""
    w, a = np.asarray(w, dtype=float), np.asarray(a, dtype=float)
    if not len(w):
        return NAN, NAN, 0
    sums = _by_session(sessions, w * a, w)
    mean = float(np.sum(sums[:, 0]) / np.sum(sums[:, 1]))
    if len(sums) < 2:
        return mean, NAN, len(sums)
    draws = _resampled(sums, seed, resamples)
    return mean, float(np.std(draws[:, 0] / draws[:, 1], ddof=1)), len(sums)


def _solve(sums) -> tuple:
    """``(s0, k)`` of 0021's fit ``a = s0 + k * x`` by weighted least squares, from (…, 5) sums of ``w``, ``wx``,
    ``wxx``, ``wa`` and ``wxa``; NaN where every ``x`` is the same."""
    w, wx, wxx, wa, wxa = np.moveaxis(np.asarray(sums, dtype=float), -1, 0)
    det = w * wxx - wx * wx
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(det > 1e-12 * w * wxx, (w * wxa - wx * wa) / det, NAN)
        return (wa - k * wx) / w, k


def _impact_fit(sessions, w, a, x, seed=0, resamples=RESAMPLES) -> tuple:
    """``((s0, its error), (k, its error), sessions)`` with ``x`` the price times the root of the participation: ``s0``
    in price units, ``k`` a fraction of the price (0021)."""
    w, a, x = (np.asarray(v, dtype=float) for v in (w, a, x))
    sums = _by_session(sessions, w, w * x, w * x * x, w * a, w * x * a)
    s0, k = _solve(sums.sum(axis=0))
    if len(sums) < 2 or k != k:
        return (float(s0), NAN), (float(k), NAN), len(sums)
    many = [v[np.isfinite(v)] for v in _solve(_resampled(sums, seed, resamples))]
    return (float(s0), float(np.std(many[0], ddof=1))), (float(k), float(np.std(many[1], ddof=1))), len(sums)


# --- the report ----------------------------------------------------------------------------
PARTICIPATION = ((0.01, "0-1%"), (0.02, "1-2%"), (0.05, "2-5%"), (0.10, "5-10%"), (0.25, "10-25%"),
                 (math.inf, "above 25%"))
FIRST_BAR = "first bar"
GROUPS = ("instrument", "time_of_day", "kind", "side", "participation")


def _bucket(p) -> str:
    # an order cut at the cap is at it, whatever its last bit
    return "" if p != p else next(name for top, name in PARTICIPATION if p <= top * (1.0 + 1e-9))


class Gap:
    """The model's equity less the real fills' (§3.5), split exactly into four causes: ``price`` (the same orders filled
    at other prices), ``commission``, ``quantity`` (units one side held and the other didn't) and ``financing``.

    ``total``: the four and their sum at the last bar. ``bars``: per timestamp, with both equities. ``instruments``: per
    timestamp and instrument (``""``: charges of the whole account). Money; a positive gap means the account did worse
    than the model."""

    def __init__(self, total, bars, instruments, exact):
        self.total, self.bars, self.instruments, self._exact = total, bars, instruments, exact

    def __repr__(self) -> str:
        return f"<weir gap: {', '.join(f'{k} {v:.6g}' for k, v in self.total.items())}>"


class Reconciliation:
    """What ``reconcile`` found. Data first: every table is a pandas DataFrame.

    - ``orders``: one row per model order (by its base id): what was asked for and filled on both sides, ``raw`` (the
      price before costs), ``a`` (the real adverse move per unit from it, positive for a cost), ``a_bps``, ``err``
      (``a`` less the model's own), ``short`` (against the close it was decided on), and its ``status``.
    - ``summary(by=...)``: the slippage and the outcomes, by ``"instrument"``, ``"time_of_day"``, ``"kind"``,
      ``"side"``, ``"participation"`` or a list of them.
    - ``outcomes``: how many orders ended each way, and the executions that match no order.
    - ``unexpected`` and ``sync``: those executions, and a runner's corrective orders (design 0034).
    - ``positions``: the model's and the real position at every bar's close; ``divergence``: the first bar they differ
      on, per instrument, and why.
    - ``gap``: a ``Gap``, the model's equity less the real fills'.
    - ``unpriced``: the executions in instruments the log doesn't have, which neither ``gap`` nor ``positions`` can hold.
    - ``outside``: the record's rows from before the log's first bar (or ``start``) or after its last, which are left out.
    - ``assumed``: what the record doesn't give and the gap therefore takes as the model's (``commission``, and each of
      ``funding``, ``borrow`` and ``interest`` it has no row of), and ``left_out``, the money amounts in another
      currency.
    - ``program``, ``fills``, ``book``, ``tz`` and ``currency``: what was compared, and how.
    - ``costs()``: the measured slippage as a new ``Costs``, to write into the strategy by hand (``ProposedCosts``).
    - ``capacity``: for a strategy with ``capacity=``, what the broker filled against the volume cap. ``commissions``:
      which commission rate the record's commissions fit. ``financing``: funding, borrow and interest per day, recorded
      and the model's.
    - ``to_markdown()``: the report as text, without money amounts or quantities unless ``redact=False``."""

    def __init__(self, model, fills, rows, *, book, tz, buckets, match, level, seed, currency):
        self.program, self.fills, self.book, self.tz = model.program, fills, book, tz
        self._confidence, self._seed, self._buckets, self._match = level, seed, buckets, match
        self.currency = currency
        self._model, self._rows = model, rows
        self._executions = [r for r in rows if r.kind == "fill"]
        _check_names(model, self._executions)
        sync, self._unexpected, self.outside = _match(model, rows, match)
        self.assumed: list = []
        self._entries: list = []  # per model order: (order, its row in ``orders``)
        self._money(rows)
        self._account(sync)
        self.orders = self._orders()
        self.sync = self._sync(sync)
        self.unexpected = self._loose(self._unexpected)
        self.outcomes = self._outcomes()

    # --- the money the record gives -------------------------------------------------------
    def _money(self, rows) -> None:
        # nothing is nothing in any currency
        ours = lambda r: r.currency.upper() in ("", self.currency) or not (r.amount or r.commission)  # noqa: E731
        self._ours = ours
        self.left_out = sum(not ours(r) for r in rows)
        # commissions charged apart from the fills: only then is a fill's blank one 0. A single adjustment beside fills
        # that have theirs says nothing of the blank ones
        self._charged = any(r.kind == "commission" and ours(r) for r in rows) and not any(
            r.commission is not None and ours(r) for r in self._executions)
        self._recorded = {r.kind for r in rows if r.kind in FINANCING and ours(r)}
        given = all((r.commission is not None and ours(r)) or self._charged for r in self._executions)
        if self._executions and not given:
            self.assumed.append("commission")
        # each kind by itself: a fee in the record says nothing of the borrow
        columns = {"borrow": "borrow"} if self._model.portfolio else MODEL_FINANCING
        self.assumed += [kind for column, kind in columns.items() if kind not in self._recorded
                         and bool(np.any(self._model.res.bars[column].to_numpy() != 0.0))]

    def _paid(self, r, qty=None) -> Fraction | None:
        """An execution's commission (the part of it on ``qty`` units); None when the record doesn't give it."""
        if r.commission is not None and self._ours(r):
            return r.commission if qty is None or qty == r.qty else r.commission * qty / r.qty
        return ZERO if self._charged else None

    # --- the two accounts (§3.5) ------------------------------------------------------------
    def _account(self, sync) -> None:
        """Every fill of either side on the model's bar for its order, then both accounts, bar by bar."""
        m = self._model
        events = {name: {} for name in m.lanes}   # lane -> bar -> [(q_m, p_m, c_m, q_r, money_r, c_r)]
        causes = {name: {} for name in m.lanes}
        self._parts: dict = {}   # base -> [(model fill or None, real qty, real money)]

        def one_sided(r, why):
            lane = m.named.get(r.instrument)
            if lane is None:
                return None
            bar, paid = lane.at(r.time), self._paid(r)
            money = r.qty * r.price
            paid = m.commission(None, r.qty, money) if paid is None else paid
            events[lane.name].setdefault(bar, []).append((ZERO, ZERO, ZERO, r.side * r.qty, r.side * money, paid))
            causes[lane.name].setdefault(bar, set()).add(why)
            return bar

        for lane in m.lanes.values():
            for f in lane.carried:
                events[lane.name].setdefault(f.bar, []).append((f.q, f.px, f.cost, f.q, f.q * f.px, f.cost))
        for o in m.orders.values():
            parts = self._parts[o.base] = []
            allot = _allot(o) if o.fills else {}
            status = _status(o)
            for f in o.fills:
                mine = allot[id(f)]
                qty = sum((q for _, q in mine), ZERO)
                money = sum((q * r.price for r, q in mine), ZERO)
                known = [self._paid(r, q) for r, q in mine]
                unknown = [(q, r) for (r, q), c in zip(mine, known) if c is None]
                paid = sum((c for c in known if c is not None), ZERO)
                if unknown:
                    paid += m.commission(f, sum(q for q, _ in unknown), sum(q * r.price for q, r in unknown))
                sign = 1 if f.q > 0 else -1
                events[o.instrument].setdefault(f.bar, []).append((f.q, f.px, f.cost, sign * qty, sign * money, paid))
                if status != "full":
                    causes[o.instrument].setdefault(f.bar, set()).add(status)
                parts.append((f, qty, money))
            if not o.fills:
                for r in o.execs:
                    one_sided(r, "model_missed")
                    parts.append((None, r.qty, r.qty * r.price))
        for r, _ in sync:
            one_sided(r, "sync")
        self.unpriced = sum(one_sided(r, "unexpected") is None for r in self._unexpected)
        self._walk(events, causes)

    def _charges(self) -> dict:
        """``{(lane, bar): [commission, financing]}`` of the record's charges, on the days the log has."""
        m, out = self._model, {}
        last = m.times
        lo, hi = _window(m)
        lo, hi = lo if m.start is not None else lo // DAY_US * DAY_US, (hi // DAY_US + 1) * DAY_US
        for r in self._rows:
            if r.kind in CHARGES and self._ours(r):
                if not lo <= r.time < hi:
                    self.outside += 1
                    continue
                lane = m.named.get(r.instrument)
                name = ACCOUNT if lane is None else lane.name
                bar = lane.at(r.time) if lane is not None else max(bisect_right(last, r.time) - 1, 0)
                out.setdefault((name, bar), [ZERO, ZERO])[r.kind in FINANCING] += r.amount
        return out

    def _walk(self, events, causes) -> None:
        import pandas as pd
        m = self._model
        pv, charges = dec(m.pv), self._charges()
        capital = dec(m.program.capital)
        terms = {name: [ZERO] * 4 for name in (*m.lanes, ACCOUNT)}
        state = {name: [ZERO] * 6 for name in m.lanes}  # model units, cash; real units, cash; D = sum of q_m - q_r, P
        mark, at, value = {}, dict.fromkeys(m.lanes, -1), dict.fromkeys(m.lanes, (ZERO, ZERO))
        total, cash_account = [ZERO] * 4, [ZERO, ZERO]
        equity_m = equity_r = ZERO
        by_time: dict = {}
        for name, lane in m.lanes.items():
            for i, t in enumerate(lane.t):
                by_time.setdefault(t, []).append((name, i))
        engine = self._engine_equity()
        real = {name: np.zeros(len(lane.t)) for name, lane in m.lanes.items()}
        first: dict = {}
        long, rows = [], []
        self._exact = []
        scale = float(capital)
        for j, t in enumerate(m.times):
            for name, i in by_time[t]:
                lane, s, term = m.lanes[name], state[name], terms[name]
                at[name] = i
                if lane.split is not None and lane.split[i] != 1.0:
                    ratio = dec(lane.split[i])
                    s[0], s[2], s[4] = s[0] * ratio, s[2] * ratio, s[4] * ratio
                    if name in mark:
                        mark[name] /= ratio
                dp = dc = ZERO
                for q_m, p_m, c_m, q_r, money, c_r in events[name].get(i, ()):
                    if q_m:
                        dp += pv * (money - q_r * p_m)
                        s[5] += (q_m - q_r) * p_m
                    else:  # on one side only: p_m is what was really paid
                        s[5] -= money
                    s[4] += q_m - q_r
                    dc += c_r - c_m
                    s[0], s[1] = s[0] + q_m, s[1] - pv * q_m * p_m - c_m
                    s[2], s[3] = s[2] + q_r, s[3] - pv * money - c_r
                df, same = self._model_financing(lane, i)
                extra = charges.get((name, i), (ZERO, ZERO))
                paid = extra[1] + same
                s[1], s[3] = s[1] - df, s[3] - paid - extra[0]
                if i in lane.hidden:  # before ``start``, and flat after it: the equity tells the cash, for both sides
                    q = lane.hidden[i]
                    money = dec(lane.cols["equity"][i]) - dec(m.program.sleeve) - s[1]
                    s[0], s[1], s[2], s[3] = s[0] + q, s[1] + money, s[2] + q, s[3] + money
                dc += extra[0]
                if m.portfolio:
                    if lane.mark[i] == lane.mark[i]:
                        mark[name] = dec(lane.mark[i])
                elif not math.isnan(lane.open[i] + lane.high[i] + lane.low[i] + lane.close[i]):
                    mark[name] = dec(lane.close[i])
                c = mark.get(name, ZERO)
                new = [term[0] + dp, term[1] + dc, pv * (s[4] * c - s[5]), term[3] + paid - df]
                total = [a + b - d for a, b, d in zip(total, new, term)]
                terms[name] = new
                v = (s[1] + pv * s[0] * c, s[3] + pv * s[2] * c)
                equity_m, equity_r = equity_m + v[0] - value[name][0], equity_r + v[1] - value[name][1]
                value[name] = v
                long.append((t, name, *new))
                real[name][i] = float(s[2])
                if name not in first:
                    a, b = s[0], s[2]
                    limit = lane.lot if lane.lot is not None else Fraction(1, 10 ** 9) * max(abs(a), abs(b))
                    if abs(a - b) > limit:
                        first[name] = (t, float(a), float(b), ", ".join(sorted(causes[name].get(i, ()))) or "size")
            whole = charges.get((ACCOUNT, j), (ZERO, ZERO))
            df = self._account_financing(j)
            paid = whole[1] + (df if "borrow" not in self._recorded or self._early(t) else ZERO)
            if whole[0] or paid or df:
                term = terms[ACCOUNT]
                new = [ZERO, term[1] + whole[0], ZERO, term[3] + paid - df]
                total = [a + b - d for a, b, d in zip(total, new, term)]
                terms[ACCOUNT] = new
                cash_account[0] -= df
                cash_account[1] -= paid + whole[0]
                long.append((t, ACCOUNT, *new))
            model, account = capital + equity_m + cash_account[0], capital + equity_r + cash_account[1]
            if model - account != sum(total):
                raise ValueError(f"the gap's terms don't add up at {iso(t)}; this is a bug in Weir")
            want = engine[j]
            scale = max(scale, abs(want))
            if abs(float(model) - want) > 1e-7 * scale:
                raise ValueError(f"the model's fills give an equity of {float(model)!r} at {iso(t)}, and its backtest "
                                 f"{want!r}; this is a bug in Weir")
            self._exact.append((t, model, account, tuple(total)))
            rows.append((*map(float, total), float(sum(total)), float(model), float(account)))
        index = _utc(m.times)
        bars = pd.DataFrame(rows, columns=[*TERMS, "gap", "model_equity", "real_equity"], index=index, dtype=float)
        frame = pd.DataFrame([[float(x) for x in r[2:]] for r in long], columns=list(TERMS),
                             index=pd.MultiIndex.from_arrays([_utc([r[0] for r in long]), [r[1] for r in long]],
                                                             names=["timestamp", "instrument"]), dtype=float)
        frame["gap"] = [float(sum(r[2:])) for r in long]
        end = pd.Series({k: float(v) for k, v in zip((*TERMS, "gap"), (*total, sum(total)))}, name="gap")
        self.gap = Gap(end, bars, frame, self._exact)
        self.positions = self._positions(real)
        self.divergence = pd.DataFrame(
            [(name, _stamp(t), a, b, why) for name, (t, a, b, why) in sorted(first.items(), key=lambda x: x[1][0])],
            columns=["instrument", "time", "model", "real", "cause"])

    def _engine_equity(self) -> np.ndarray:
        res = self._model.res
        return res.equity.to_numpy(dtype=float)

    def _early(self, t) -> bool:
        return self._model.start is not None and t < self._model.start

    def _model_financing(self, lane, i) -> tuple:
        """What the model paid on a bar of a strategy's (0022): its cumulative columns' steps, less a deficit it was
        forgiven; and the part of it the account is taken to have paid too: the kinds the record has no row of, and a
        deficit forgiven, which a record can't give."""
        if self._model.portfolio:
            return ZERO, ZERO
        b = lane.cols
        out = same = -dec(b["forgiven"][i]) if b["forgiven"][i] else ZERO
        for n, kind in MODEL_FINANCING.items():
            now, before = b[n][i], b[n][i - 1] if i else 0.0
            if now != before:
                x = dec(now) - dec(before)
                out += x
                if kind not in self._recorded or self._early(lane.t[i]):
                    same += x
        return out, same

    def _account_financing(self, j) -> Fraction:
        """What a portfolio's account paid in borrow at its ``j``-th step."""
        if not self._model.portfolio:
            return ZERO
        if not hasattr(self, "_borrowed"):
            res = self._model.res
            self._borrowed = [dec(x) for x in res.bars["borrow"].to_numpy()[res._first]]
        return self._borrowed[j] - (self._borrowed[j - 1] if j else ZERO)

    def _positions(self, real):
        import pandas as pd
        m = self._model
        t = [x for lane in m.lanes.values() for x in lane.t]
        who = [name for name, lane in m.lanes.items() for _ in lane.t]
        model = np.concatenate([lane.position for lane in m.lanes.values()]) if m.lanes else np.zeros(0)
        held = np.concatenate(list(real.values())) if real else np.zeros(0)
        out = pd.DataFrame({"model": model, "real": held, "difference": model - held}, index=pd.MultiIndex.from_arrays(
            [_utc(t), who], names=["timestamp", "instrument"]))
        return out.sort_index(level=0, kind="stable", sort_remaining=False)

    # --- one row per order (§3.4) --------------------------------------------------------------
    def _orders(self):
        import pandas as pd
        zone = calendars.zone(self.tz)
        self._early_fills: list = []   # (its time, its instrument, when its order was decided)
        rows = []
        self._x = []   # each row's raw * sqrt(participation), for the impact fit
        days: dict = {}

        def local(t):
            if t not in days:
                at = calendars.local(t, zone)
                days[t] = (at.date().isoformat(), at.hour * 60 + at.minute)
            return days[t]

        for o in self._model.orders.values():
            if not (o.fills or o.execs or o.side):
                continue  # a market-on-close with nothing to close
            lane = self._model.lanes[o.instrument]
            row, x, bar = self._order_row(o, lane)
            self._count_early(o, lane)
            day, minute = local(lane.t[bar])
            first = bar == 0 or local(lane.t[bar - 1])[0] != day
            at = minute // self._buckets * self._buckets
            row["session"] = day
            row["time_of_day"] = FIRST_BAR if first else f"{at // 60:02d}:{at % 60:02d}"
            rows.append(row)
            self._x.append(x)
        order = sorted(range(len(rows)), key=lambda i: (rows[i]["decided"], rows[i]["instrument"], rows[i]["id"]))
        self._x = np.array([self._x[i] for i in order], dtype=float)
        rows = [rows[i] for i in order]
        frame = pd.DataFrame(rows, columns=list(ORDER_COLUMNS))
        for c in ("decided", "time"):
            frame[c] = _utc(frame[c].astype("int64")) if len(frame) else pd.DatetimeIndex([], tz="UTC")
        return frame.astype({c: float for c in FLOATS})

    def _count_early(self, o, lane) -> None:
        """Executions from before their order was decided: a clock or a time zone that is wrong. A bar shorter than a day
        is decided on at its end; a longer one's end isn't told by its length, so there only its start counts."""
        length = lane.step()
        for r in o.execs:
            sent = o.sent.get(_suffix(r.order_id)) or (o.sent[min(o.sent)] if o.sent else None)
            if sent is None or not 0 <= sent[0] < len(lane.t):
                continue
            decided = lane.t[sent[0]] + (length if o.kind not in ("close", "delist") and length < DAY_US else 0)
            if r.time < decided - CLOCK_US:
                self._early_fills.append((r.time, r.instrument, decided))

    def _order_row(self, o, lane) -> tuple:
        """One order's row (its times in µs), its impact regressor and the bar it belongs to."""
        parts = self._parts[o.base]
        q_real = sum((q for _, q, _ in parts), ZERO)
        q_model = sum((abs(f.q) for f in o.fills), ZERO)
        s = o.side
        exec_bar = lane.at(o.execs[0].time) if o.execs else None
        last_sent = max(o.sent, default=0)
        sent_bar = o.sent[last_sent][0] if o.sent else o.first
        bar = o.fills[0].bar if o.fills else exec_bar if exec_bar is not None else min(sent_bar + 1, len(lane.t) - 1)
        row = dict.fromkeys(ORDER_COLUMNS, NAN)
        decided = min(max(o.first, 0), len(lane.t) - 1)
        row.update(id=o.base, instrument=o.instrument, reason=o.reason, kind=o.kind, side="buy" if s > 0 else "sell",
                   decided=lane.t[decided], time=lane.t[bar], status=_status(o), outcome=o.outcome, match=o.matched
                   if o.execs else "", sends=len(o.sent), executions=len(o.execs), requested=o.requested,
                   q_model=float(q_model), q_real=float(q_real))
        x = NAN
        weights = [(f, q if q_real else abs(f.q)) for f, q, _ in parts if f is not None]
        w = sum((q for _, q in weights), ZERO)
        if o.fills:
            row["px_model"] = float(sum(abs(f.q) * f.px for f in o.fills) / q_model) if q_model else NAN
            row["participation"] = _average([(abs(f.qf), f.part) for f in o.fills])
            if w:
                x = _average([(float(q), float(f.raw) * math.sqrt(f.part) if f.part == f.part else NAN)
                              for f, q in weights])
        if q_real:
            row["vwap_real"] = float(sum((money for _, _, money in parts), ZERO) / q_real)
        if o.fills and w:
            raw = sum((f.raw * q for f, q in weights), ZERO) / w
        elif o.execs:
            raw = self._level(o, lane, exec_bar)
        else:
            raw = None
        if raw is not None:
            row["raw"] = float(raw)
        if q_real and raw is not None:
            cost = s * (sum((money for _, _, money in parts), ZERO) / q_real - raw)
            row["a"], row["a_bps"] = float(cost), float(10_000 * cost / abs(raw)) if raw else NAN
            if o.fills:
                row["err"] = float(s * sum((money - q * f.px for f, q, money in parts), ZERO) / q_real)
                before = max(bar - 1, 0) if o.kind not in ("close", "delist") else bar
                close = lane.close[before]
                if close == close:
                    row["short"] = float(s * (sum(money for _, _, money in parts) / q_real - dec(close)))
                row["bar_offset"] = exec_bar - bar
                if o.kind in ("market", "rebalance", "liquidation", "rest") and all(
                        f.raw == dec(lane.open[f.bar]) for f in o.fills if lane.open[f.bar] == lane.open[f.bar]):
                    row["latency_s"] = (o.execs[0].time - lane.t[bar]) / 1e6
        return row, x, bar

    def _level(self, o, lane, bar) -> Fraction | None:
        """The price the model would have used for an order it didn't fill: a stop's or a limit's level, as it was
        sent, or the open (a market-on-close: the close) of the bar the real fill came on."""
        n = _suffix(o.execs[0].order_id)
        sent = o.sent.get(n) or (o.sent[max(o.sent)] if o.sent else None)
        if o.kind in ("stop", "limit") and sent is not None and sent[2] is not None:
            return dec(sent[2])
        x = lane.close[bar] if o.kind in ("close", "delist") else lane.open[bar]
        return dec(x) if x == x else None

    def _loose(self, rows):
        import pandas as pd
        return pd.DataFrame([(_stamp(r.time), r.instrument, "buy" if r.side > 0 else "sell", float(r.qty),
                              float(r.price), r.order_id, r.exec_id, r.note) for r in rows],
                            columns=["time", "instrument", "side", "qty", "price", "order_id", "exec_id", "note"])

    def _sync(self, sync):
        """Per instrument and step: the executions, their signed quantity, and the model's position there."""
        import pandas as pd
        groups: dict = {}
        for r, t in sync:
            groups.setdefault((r.instrument, t), []).append(r)
        rows = []
        for (name, t), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
            lane = self._model.named[name]
            i = bisect_right(lane.t, t) - 1
            rows.append((name, _stamp(t), len(rs), float(sum(r.side * r.qty for r in rs)),
                         float(lane.position[i]) if i >= 0 else 0.0))
        return pd.DataFrame(rows, columns=["instrument", "step", "count", "qty", "closed_down_to"])

    def _outcomes(self):
        import pandas as pd
        counts = self.orders["status"].value_counts()
        out = {s: int(counts.get(s, 0)) for s in STATUSES}
        out["unexpected"], out["sync"] = len(self._unexpected), int(self.sync["count"].sum())
        out["matched_nearest"] = int((self.orders["match"] == "nearest").sum())
        return pd.Series(out, name="count")

    # --- summaries (D6) ----------------------------------------------------------------------------
    def summary(self, by="instrument"):
        """The measured slippage and the outcomes, one row per group. ``by``: one of ``"instrument"``,
        ``"time_of_day"``, ``"kind"``, ``"side"`` and ``"participation"``, a list of them, or None for one row.

        ``a`` is the real adverse move per unit from the price before costs (positive is a cost), its mean weighted by
        quantity, with the ``level`` interval of a bootstrap of whole sessions (``low``, ``high``; NaN with one
        session). ``fill_model`` and ``fill_real`` are the parts of the quantity asked for that each side filled."""
        import pandas as pd
        keys = [] if by is None else [by] if isinstance(by, str) else list(by)
        for k in keys:
            if k not in GROUPS:
                raise ValueError(f"by={k!r}: use {', '.join(map(repr, GROUPS))}")
        o = self.orders.assign(participation=[_bucket(p) for p in self.orders["participation"]])
        groups = {(): np.arange(len(o))} if not keys else {
            k: np.asarray(v) for k, v in o.groupby(keys, sort=False).indices.items()}
        groups = {k if isinstance(k, tuple) else (k,): v for k, v in groups.items()}
        order = [name for _, name in PARTICIPATION]
        rank = lambda k: tuple((x != FIRST_BAR, order.index(x) if x in order else -1, str(x)) for x in k)  # noqa: E731
        rows = [self._summary_row(o.iloc[groups[k]]) for k in sorted(groups, key=rank)]
        names = sorted(groups, key=rank)
        index = (pd.Index(["all"]) if not keys else pd.Index([k[0] for k in names], name=keys[0]) if len(keys) == 1
                 else pd.MultiIndex.from_tuples(names, names=keys))
        return pd.DataFrame(rows, index=index, columns=list(SUMMARY_COLUMNS))

    def _summary_row(self, o) -> dict:
        filled = o[o["a"].notna()]
        w, a, bps = (filled[c].to_numpy() for c in ("q_real", "a", "a_bps"))
        mean, se, sessions = _mean(filled["session"], w, a, self._seed)
        mean_bps, se_bps, _ = _mean(filled["session"], w, bps, self._seed)
        t = _t(sessions, 0.5 + self._confidence / 2)
        asked = o[o["requested"].notna() & (o["requested"] > 0)]
        total = asked["requested"].sum()
        counts = o["status"].value_counts()
        return {"orders": len(o), "fills": int(len(filled)), "sessions": sessions, "a": mean, "a_median": _median(a),
                "low": mean - t * se, "high": mean + t * se, "a_bps": mean_bps, "a_bps_median": _median(bps),
                "low_bps": mean_bps - t * se_bps, "high_bps": mean_bps + t * se_bps,
                "fill_model": asked["q_model"].sum() / total if total else NAN,
                "fill_real": asked["q_real"].sum() / total if total else NAN,
                **{s: int(counts.get(s, 0)) for s in STATUSES}, "nearest": int((o["match"] == "nearest").sum())}

    # --- against 0021's capacity model (§3.6) ------------------------------------------------------
    @property
    def capacity(self):
        """For a strategy with ``capacity=``, by the model's participation: how much of what was asked for each side
        filled, the shares of orders that ended ``partial``, ``over`` or ``real_missed``, and the adverse move measured
        beside the model's. Else None. An order the model gave no fill has no participation and isn't in it."""
        import pandas as pd
        if self._model.portfolio or self.program.capacity is None:
            return None
        o = self.orders.assign(bucket=[_bucket(p) for p in self.orders["participation"]],
                               model=self.orders["a"] - self.orders["err"])
        rows = {}
        for _, name in PARTICIPATION:
            g = o[o["bucket"] == name]
            if len(g):
                asked = g["requested"].sum()
                priced = g[g["err"].notna()]
                w = priced["q_real"].sum()
                rows[name] = [len(g), g["q_model"].sum() / asked, g["q_real"].sum() / asked,
                              *(float((g["status"] == s).mean()) for s in ("partial", "over", "real_missed")),
                              *((priced[c] * priced["q_real"]).sum() / w if w else NAN for c in ("a", "model"))]
        return pd.DataFrame.from_dict(rows, orient="index", columns=list(CAPACITY_COLUMNS)).rename_axis("participation")

    # --- financing (D10) -----------------------------------------------------------------------------
    @property
    def financing(self):
        """The charges the record gives beside the model's (0022), per UTC day, instrument (``""``: the whole account) and
        kind, positive for a cost: ``model``, ``recorded``, their ``difference``, and ``rate``, the setting of the
        strategy it depends on. Shown only: a charge that differs day after day points at that rate or series, and
        nothing estimates it."""
        import pandas as pd
        m = self._model
        rows: dict = {}

        def put(t, name, kind, at, amount):
            if not self._early(t):
                rows.setdefault((t // DAY_US, str(name), kind), [ZERO, ZERO])[at] += amount

        for name, lane in m.lanes.items() if not m.portfolio else ():
            for column, kind in MODEL_FINANCING.items():
                x = lane.cols[column]
                for i in np.flatnonzero(np.diff(x, prepend=0.0) != 0.0).tolist():
                    put(lane.t[i], name, kind, 0, dec(x[i]) - (dec(x[i - 1]) if i else ZERO))
        for j, t in enumerate(m.times) if m.portfolio else ():
            paid = self._account_financing(j)
            if paid:
                put(t, ACCOUNT, "borrow", 0, paid)
        for r in self._rows:
            if r.kind in FINANCING and self._ours(r):
                put(r.time, r.instrument, r.kind, 1, r.amount)
        keys = sorted(rows)
        index = pd.MultiIndex.from_arrays([_utc([k[0] * DAY_US for k in keys]), [k[1] for k in keys],
                                           [k[2] for k in keys]], names=["day", "instrument", "kind"])
        return pd.DataFrame([(float(a), float(b), float(b - a), FINANCING_RATES[k[2]]) for k in keys for a, b in [rows[k]]],
                            columns=["model", "recorded", "difference", "rate"], index=index)

    # --- commissions (D8) ---------------------------------------------------------------------------
    @property
    def commissions(self):
        """The commissions the record gives, against each of ``Costs``' three rates: ``current``, the strategy's;
        ``implied``, the rate that would charge the same in all; ``largest_miss``, the most it is then off on one order;
        and ``reproduces``, whether that is a cent or less. A commission is a contract, so nothing estimates it: edit
        ``Costs`` by hand. None when the record gives no commission per fill."""
        import pandas as pd
        m = self._model
        paid = []
        for parts, o in ((self._parts[o.base], o) for o in m.orders.values() if o.execs):
            given = [r.commission for r in o.execs if r.commission is not None and self._ours(r)]
            if len(given) == len(o.execs):
                fills = sum(1 for _, q, _ in parts if q)
                paid.append((float(sum(given)), m.pv * float(sum(money for _, _, money in parts)) / 100.0,
                             float(sum(q for _, q, _ in parts)), fills))
        if not paid:
            return None
        c, *bases = np.array(paid, dtype=float).T
        rows = []
        for name, basis in zip(RATES, bases):
            rate = c.sum() / basis.sum()
            miss = float(np.abs(c - rate * basis).max())
            rows.append((float(getattr(m.costs, name)), rate, miss, miss <= 0.01 + 1e-9))
        return pd.DataFrame(rows, index=list(RATES), columns=["current", "implied", "largest_miss", "reproduces"])

    # --- feeding the costs back (D7, D8) --------------------------------------------------------------
    def costs(self, pick="upper", level=0.95, by=None, *, min_sessions=20, min_fills=30, force=False) -> "ProposedCosts":
        """The measured slippage as a new ``Costs``, to read and then write into the strategy's code by hand: nothing
        here changes the strategy, a file or a default.

        ``pick="upper"`` proposes the upper end of the one-sided interval at ``level``, the careful choice for a cost;
        ``"estimate"`` the mean itself, which is too low half the time. The whole adverse move becomes ``slippage`` (with
        a ``bid`` and ``ask`` on every fill, the half spread is their mean and the slippage the rest), in whole ticks
        rounded up on a tick grid, and 0 where it was measured below 0. With ``capacity=``, ``impact`` is fitted beside
        it. ``by`` adds each group's own estimate to ``estimates``; what is proposed is always for all fills, since a
        strategy has one ``Costs``.

        Refused (W0945) below ``min_sessions`` sessions or ``min_fills`` fills, unless ``force=True``, which warns and
        says so in ``provenance``."""
        if pick not in ("upper", "estimate"):
            raise ValueError(f'pick={pick!r}: use "upper" or "estimate"')
        if not 0.5 < level < 1.0:
            raise ValueError(f"level must be between 0.5 and 1, not {level!r}")
        if by is not None and by not in GROUPS:
            raise ValueError(f"by={by!r}: use {', '.join(map(repr, GROUPS))}")
        return _propose(self, pick, level, by, min_sessions, min_fills, force)

    # --- the text --------------------------------------------------------------------------------
    def to_markdown(self, redact=True) -> str:
        """The report as Markdown: counts, rates and basis points. ``redact=False`` adds the money amounts and
        quantities, for your own eyes."""
        out = [f"# Fill reconciliation: `{self.program.name}`", ""]
        m = self._model
        if m.times:
            out += [f"{iso(_window(m)[0])[:10]} to {iso(m.times[-1])[:10]}, {len(m.lanes)} "
                    f"{'instrument' if len(m.lanes) == 1 else 'instruments'}, {len(self._executions)} executions"
                    + (f", book `{self.book}`" if self.book else "") + f". Times are in {self.tz}.", ""]
        out += ["## Outcomes", "", _table(["orders", "count"], [(k, str(v)) for k, v in self.outcomes.items()]), ""]
        out += ["## Slippage", "", "The adverse move from the price before costs, in basis points, weighted by quantity, "
                f"with its {self._confidence:.0%} interval.", ""]
        head = ["orders", "fills", "sessions", "mean", "median", "low", "high", "filled, model", "filled, real"]
        for by in (None, "instrument", "time_of_day", "kind", "side"):
            rows = [[str(k), *(str(int(r[c])) for c in ("orders", "fills", "sessions")),
                     *(_num(r[c]) for c in ("a_bps", "a_bps_median", "low_bps", "high_bps")),
                     *(_rate(r[c]) for c in ("fill_model", "fill_real"))] for k, r in self.summary(by).iterrows()]
            out += [_table([by or "", *head], rows), ""]
        table = self.capacity
        if table is not None and len(table):
            out += ["## Against the capacity model", "", "By the part of the bar's volume the model's order was.", "",
                    _table(["participation", "orders", "filled, model", "filled, real", "partial", "over", "missed"],
                           [[k, str(int(r["orders"])), *(_rate(r[c]) for c in CAPACITY_COLUMNS[1:6])]
                            for k, r in table.iterrows()]), ""]
        out += ["## Positions", ""]
        if len(self.divergence):
            out += ["The first bar each instrument's real position differs from the model's:", ""]
            head = ["instrument", "time", "cause"] + ([] if redact else ["model", "real"])
            out += [_table(head, [[str(d["instrument"]), iso(_micro(d["time"])), d["cause"],
                                   *([] if redact else [repr(d["model"]), repr(d["real"])])]
                                  for _, d in self.divergence.iterrows()]), ""]
        else:
            out += ["The real positions are the model's at every close.", ""]
        out += ["## The gap", ""]
        if redact:
            size = sum(abs(self.gap.total[t]) for t in TERMS)
            out += ["Each cause's part of the difference between the model's equity and the real fills' (a minus: in "
                    "the account's favour).", "",
                    _table(["cause", "part"], [(t, _rate(self.gap.total[t] / size) if size else "0") for t in TERMS]),
                    ""]
        else:
            out += ["The model's equity less the real fills', in the account's currency.", "",
                    _table(["cause", "amount"], [(t, _num(v)) for t, v in self.gap.total.items()]), ""]
        notes = []
        if self.assumed:
            notes.append(f"The record doesn't give the {' or the '.join(self.assumed)}: the gap takes the model's.")
        rates = self.commissions
        if rates is not None:
            good = [f"`{k}`" for k in rates.index if rates.loc[k, "reproduces"]]
            notes.append(f"The commissions paid are what {' or '.join(good)} alone would charge." if good else
                         "No single commission rate of `Costs` gives the commissions paid.")
        if self.left_out:
            notes.append(f"{self.left_out} rows are in another currency and are left out of the gap.")
        if m.held:
            notes.append(f"The model held a position in {len(m.held)} instrument{'s' * (len(m.held) > 1)} at `start=`, "
                         "and the account is taken to have held the same.")
        if self._early_fills:
            notes.append(f"{len(self._early_fills)} executions are dated before their order was decided: check the "
                         "record's time zone.")
        if self.outside:
            notes.append(f"{self.outside} rows are from before the log's first bar or after its last, and are left out.")
        if self.unpriced:
            notes.append(f"{self.unpriced} executions are in instruments the log doesn't have, and are left out of the "
                         "gap and the positions.")
        return "\n".join(out + [n + "\n" for n in notes]).rstrip() + "\n"

    def __repr__(self) -> str:
        o = self.outcomes
        return (f"<weir reconciliation of {self.program.name}: {len(self.orders)} orders, "
                f"{', '.join(f'{o[k]} {k}' for k in o.index if o[k])}>")


ORDER_COLUMNS = ("id", "instrument", "reason", "kind", "side", "decided", "time", "session", "time_of_day", "status",
                 "outcome", "match", "sends", "executions", "requested", "q_model", "q_real", "px_model", "vwap_real",
                 "raw", "a", "a_bps", "err", "short", "latency_s", "bar_offset", "participation")
FLOATS = ORDER_COLUMNS[ORDER_COLUMNS.index("requested"):]
SUMMARY_COLUMNS = ("orders", "fills", "sessions", "a", "a_median", "low", "high", "a_bps", "a_bps_median", "low_bps",
                   "high_bps", "fill_model", "fill_real", *STATUSES, "nearest")


CAPACITY_COLUMNS = ("orders", "fill_model", "fill_real", "partial", "over", "real_missed", "a", "a_model")
FINANCING_RATES = {"funding": "funding", "borrow": "borrow_pct", "interest": "cash_pct", "fee": ""}
RATES = ("commission_pct", "commission_per_unit", "commission_per_order")


# --- feeding the costs back (D8) ------------------------------------------------------------------
class ProposedCosts:
    """Measured costs, for you to put in the strategy's code (``Reconciliation.costs``): ``costs``, a new ``Costs`` with
    everything else as it was; ``capacity``, a new ``Capacity`` with the measured ``impact`` (None without
    ``capacity=``); ``table``, each field as it is now, as measured and as proposed; ``provenance``, a comment to paste
    above them; and ``estimates``, the measured move for all fills and by group."""

    def __init__(self, costs, capacity, table, provenance, estimates):
        self.costs, self.capacity, self.table = costs, capacity, table
        self.provenance, self.estimates = provenance, estimates

    def __repr__(self) -> str:
        return f"<weir proposed costs: {self.costs!r}" + (f", {self.capacity!r}>" if self.capacity is not None else ">")


ESTIMATE_COLUMNS = ("fills", "sessions", "a", "low", "high", "a_bps", "miss_per_unit", "miss_percent")


def _measure(o, level, seed) -> dict:
    """One group's row of ``estimates``. ``low`` and ``high`` are one-sided bounds. The two misses are how far, in price
    units, the fills are from one cost per unit and from one percent of the price."""
    w, a, raw = (o[c].to_numpy(dtype=float) for c in ("q_real", "a", "raw"))
    mean, se, sessions = _mean(o["session"], w, a, seed)
    t = _t(sessions, level)
    share = float(np.sum(w * a * raw) / np.sum(w * raw * raw)) if len(w) else NAN
    miss = lambda fit: math.sqrt(float(np.sum(w * (a - fit) ** 2) / np.sum(w))) if len(w) else NAN  # noqa: E731
    return {"fills": len(o), "sessions": sessions, "a": mean, "low": mean - t * se, "high": mean + t * se,
            "a_bps": float(np.sum(w * o["a_bps"]) / np.sum(w)) if len(w) else NAN, "miss_per_unit": miss(mean),
            "miss_percent": miss(share * raw)}


def _quoted(rec, o) -> tuple:
    """``(quantity, half spread)`` arrays of the executions behind ``o``'s rows, None when one has no quote."""
    qty, half = [], []
    for base in o["id"]:
        for r in rec._model.orders[base].execs:
            if r.bid is None or r.ask is None:
                return None
            qty.append(float(r.qty))
            half.append(float((r.ask - r.bid) / 2))
    return (np.array(qty), np.array(half)) if qty else None


def _propose(rec, pick, level, by, min_sessions, min_fills, force) -> ProposedCosts:
    import dataclasses

    import pandas as pd

    from .orders import SERIES_COST_FIELDS, Costs
    m, seed = rec._model, rec._seed
    x = pd.Series(rec._x, index=rec.orders.index)
    o = rec.orders.assign(participation=[_bucket(p) for p in rec.orders["participation"]])
    o = o[o["a"].notna()]
    enough = lambda n, s: n >= min_fills and s >= min_sessions  # noqa: E731
    whole = _measure(o, level, seed)
    n, sessions = whole["fills"], whole["sessions"]
    few = None
    if not enough(n, sessions):
        few = (f"W0945: {n} fill{'s' * (n != 1)} in {sessions} session{'s' * (sessions != 1)} "
               f"{'are' if n != 1 else 'is'} too few to estimate a cost")
        if not force or sessions < 2:
            raise WeirError([Diagnostic(
                "W0945", few.removeprefix("W0945: "), None, "",
                [f"it takes {max(min_sessions, 2)} sessions and {min_fills} fills: a day's fills move together, so many "
                 "fills in a few days say little",
                 "reconcile again when the record is longer" + ("" if sessions < 2 else
                                                                ", or pass `force=True` to see the estimate anyway")])])
        warnings.warn(few, WeirWarning, stacklevel=engine_py._user_stacklevel())
    rows = {"all": whole}
    if by is not None:
        for name, g in sorted(o.groupby(by, sort=False), key=lambda g: (g[0] != FIRST_BAR, str(g[0]))):
            rows[name] = _measure(g, level, seed)
            if not force and not enough(rows[name]["fills"], rows[name]["sessions"]):
                rows[name].update(dict.fromkeys(ESTIMATE_COLUMNS[2:], NAN))
    estimates = pd.DataFrame.from_dict(rows, orient="index", columns=list(ESTIMATE_COLUMNS))

    t = _t(sessions, level)
    total, fields, says = (whole["a"], whole["low"], whole["high"]), {}, []
    capacity = None if m.portfolio else m.program.capacity
    fit = o[x[o.index].notna()] if capacity is not None else o[:0]
    if capacity is not None and len(fit):
        (s0, s_se), (k, k_se), _ = _impact_fit(fit["session"], fit["q_real"], fit["a"], x[fit.index], seed)
        if k == k:
            total = (s0, s0 - t * s_se, s0 + t * s_se)
            fields["impact"] = (capacity.impact, k, k - t * k_se, k + t * k_se)
        else:  # every fill was the same part of its bar: the two can't be told apart
            k = capacity.impact
            rest, se, _ = _mean(fit["session"], fit["q_real"], fit["a"] - k * x[fit.index], seed)
            total = (rest, rest - t * se, rest + t * se)
            fields["impact"] = (k, NAN, NAN, NAN)
            says.append(f"impact {k!r} kept, not measured: every fill was the same part of its bar")

    now = m.costs
    tick = m.tick
    amount = lambda name: (NAN if now._kind(name) != "constant" else  # noqa: E731
                           float(dec(getattr(now, name)) + (tick or 0) * getattr(now, f"{name}_ticks")))
    quotes = _quoted(rec, o)
    half = (0.0, 0.0, 0.0)
    if quotes is not None:
        mean = float(np.sum(quotes[0] * quotes[1]) / np.sum(quotes[0]))
        half = (mean,) * 3
        fields["half_spread"] = (amount("half_spread"), *half)
    else:
        fields["half_spread"] = (amount("half_spread"), NAN, NAN, NAN)
    fields["slippage"] = (amount("slippage"), *(a - b for a, b in zip(total, half)))

    at = 1 if pick == "estimate" else 3
    table, proposed = [], {}

    def field(name, value, note=""):
        """What is proposed for ``name``: at least 0, whole ticks on a grid."""
        if value < 0.0:
            note = f"measured {value:.6g}, floored at 0"
            says.append(f"{name} {note}")
            value = 0.0
        if tick is not None and name != "impact":
            ticks = math.ceil(dec(value) / tick - Fraction(1, 10 ** 9))
            proposed[f"{name}_ticks"] = ticks
            value, note = float(ticks * tick), note or f"{ticks} tick{'s' * (ticks != 1)}"
        else:
            proposed[name] = value
        table.append((name, *fields[name], value, note))

    better = whole["miss_percent"] < 0.99 * whole["miss_per_unit"]
    field("slippage", fields["slippage"][at], "" if not better else
          f"a percent of the price, {whole['a_bps'] / 100:.4g}%, is closer to the fills than one amount per unit")
    if quotes is not None:
        field("half_spread", fields["half_spread"][at])
    else:
        table.append(("half_spread", *fields["half_spread"], 0.0, "in slippage: the record has no quotes"
                      if not any(r.bid is not None for r in rec._executions) else
                      "in slippage: not every fill has a quote"))
    for name in ("slippage_pct", "half_spread_pct"):
        if now._kind(name) != "constant" or getattr(now, name):
            table.append((name, NAN if now._kind(name) != "constant" else float(getattr(now, name)), NAN, NAN, NAN, 0.0,
                          "in slippage"))
    if "impact" in fields:
        kept = fields["impact"][1] != fields["impact"][1]
        if kept:
            table.append(("impact", *fields["impact"], capacity.impact, "kept: not measured"))
        else:
            field("impact", fields["impact"][at])
            capacity = dataclasses.replace(capacity, impact=proposed.pop("impact"))
    values = {**now._values(), **dict.fromkeys(SERIES_COST_FIELDS, 0.0), "slippage_ticks": 0, "half_spread_ticks": 0,
              "max_age": None, **proposed}
    frame = pd.DataFrame(table, columns=["field", "current", "estimate", "low", "high", "proposed", "note"]
                         ).set_index("field")
    return ProposedCosts(Costs(**values), capacity, frame,
                         _provenance(rec, o, whole, fields, pick, level, says, few), estimates)


def _provenance(rec, o, whole, fields, pick, level, says, few) -> str:
    """D8's comment: what was measured, on what, and how."""
    days = sorted(set(o["session"]))
    nearest = int((o["match"] == "nearest").sum())
    lines = [f"measured {days[0]}..{days[-1]} ({whole['sessions']} sessions, {whole['fills']} fills"
             + (f", book \"{rec.book}\"" if rec.book else "") + f"): slippage {fields['slippage'][1]:.6g} per unit,",
             f"  {level:.0%} upper {fields['slippage'][3]:.6g} (estimate + t({whole['sessions'] - 1}) x session-bootstrap "
             f"SE, {RESAMPLES} resamples, seed {rec._seed});"]
    if "impact" in fields and fields["impact"][1] == fields["impact"][1]:
        lines.append(f"  impact {fields['impact'][1]:.6g}, {level:.0%} upper {fields['impact'][3]:.6g} (fitted together);")
    if fields["half_spread"][1] == fields["half_spread"][1]:
        lines.append(f"  half spread {fields['half_spread'][1]:.6g}, the mean of the quotes;")
    lines += [f"  {s};" for s in says]
    if pick == "estimate":
        lines.append("  the estimate is proposed, not the upper bound;")
    if nearest:
        lines.append(f"  {nearest} orders matched without an id;")
    if few is not None:
        lines.append(f"  {few} (forced);")
    lines.append(f"  fills sha256 {rec.fills.sha256[:16]}; weir.reconcile 1")
    return "\n".join("# " + line for line in lines)


def _status(o) -> str:
    model, real = sum((abs(f.q) for f in o.fills), ZERO), sum((r.qty for r in o.execs), ZERO)
    if not model:
        return "model_missed" if real else "both_missed"
    if not real:
        return "real_missed"
    if abs(real - model) <= Fraction(1, 10 ** 9) * model:
        return "full"
    return "partial" if real < model else "over"


def _average(pairs) -> float:
    total = sum(w for w, _ in pairs)
    return sum(w * x for w, x in pairs) / total if total else NAN


def _median(x) -> float:
    return float(np.median(x)) if len(x) else NAN


def _stamp(us):
    import pandas as pd
    return pd.Timestamp(int(us), unit="us", tz="UTC")


def _micro(stamp) -> int:
    return stamp.value // 1000


def _num(x) -> str:
    return "" if x != x else f"{x:.3f}"


def _rate(x) -> str:
    return "" if x != x else f"{100.0 * x:.1f}%"


def _table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *rows)])


# --- the call ---------------------------------------------------------------------------------
def _zone_of(program) -> str:
    """The time zone of the calendar the program reads (0003, 0018), if it reads one zone; else UTC."""
    found = {str(tz) for _, tz, _ in program.ir.derived}
    for n in program.ir.walk():
        if n.op == "tf" and n.params[5] >= 0.0:
            found.add(calendars.get_table(int(n.params[5])).calendar.tz)
    found.discard("UTC")
    return found.pop() if len(found) == 1 else "UTC"


def _currency(rows, given) -> str:
    """The account's currency. Rows that name none are in it; one a row does name is never taken for it unasked, since
    a fee can be paid in another (BNB)."""
    if given is not None and not isinstance(given, str):
        raise TypeError(f"`currency=` is a name such as \"USD\", not {given!r}")
    if given is not None and not given.strip():
        raise ValueError("`currency=` is empty: give the account's, such as \"USD\"")
    named = sorted({r.currency.upper() for r in rows if r.commission or r.amount} - {""})
    if given is None and named:
        raise ValueError(f"the record has amounts in {', '.join(named)}: say which currency the account is in, "
                         f"`currency=\"USD\"`. Amounts in any other are left out")
    return (given or "").strip().upper()


def _warn(text) -> None:
    warnings.warn(text, WeirWarning, stacklevel=engine_py._user_stacklevel())


def _warn_left_out(rec) -> None:
    """Amounts in another currency: a fee in BNB, or a ``currency=`` that isn't the account's."""
    if not rec.left_out:
        return
    money = [r.currency.upper() for r in rec._rows if r.commission or r.amount]
    others = ", ".join(sorted(set(money) - {"", rec.currency}))
    n = rec.left_out
    _warn(f"{n} amount{'s are' if n > 1 else ' is'} in {others}, not {rec.currency}, and {'are' if n > 1 else 'is'} left "
          "out of the gap" + ("" if {"", rec.currency} & set(money) else
                              f". The record has no amount in {rec.currency}: is it the account's currency?"))


def _warn_held(model) -> None:
    """A ``start=`` at which the model isn't flat: what the account held then isn't in the record."""
    if not model.held:
        return
    shown = ", ".join(f"{q:g} of {name!r}" for name, q in model.held[:3])
    more = len(model.held) - 3
    _warn(f"at `start=` the model holds {shown}" + (f" and {more} more" if more > 0 else "") + ", and the account is taken "
          "to hold the same. If it didn't, the positions and the gap are wrong: start where the model is flat")


def _strangers(rec) -> str:
    """What to add to W0946 when the record has order ids and the model knows none of them."""
    m = rec._model
    ids = {r.order_id.partition(".")[0] for r in rec._executions} - {""}
    if not ids or len(rec.sync) or not any(o.fills for o in m.orders.values()):
        return ""
    also = _strategy_named(m)
    if any(also.get(i, i) in m.orders or also.get(i, i) in m.before for i in ids):
        return ""
    name = f"`live(instrument=...)` had another name than {m.single!r}, " if m.single is not None else ""
    return (f". None of the record's order ids is the model's: maybe {name}the strategy was changed since, or these aren't "
            "the bars it traded on")


def reconcile(strategy, log, fills, *, tz=None, buckets="30min", match="id", book=None, level=0.95, seed=0,
              instrument=None, currency=None, start=None) -> Reconciliation:
    """Compare real fills with the model's (design 0031). Returns a ``Reconciliation``.

    ``strategy`` is the ``@strategy`` or ``@portfolio`` that traded, ``log`` the bars it traded on (a live panel's
    ``log``, or one instrument's bars, whose name ``instrument=`` gives if its orders were sent under one), and
    ``fills`` the record: ``read_fills(path)``, or a path. The model's side is ``strategy.backtest(log)``.

    ``match``: ``"id"`` joins an execution to its order by the client order id alone. ``"id_then_nearest"`` also gives
    an execution without an id to the nearest order (same instrument and side, within one bar, the nearest quantity);
    those are counted apart. ``tz`` and ``buckets`` cut the time of day (by default the zone of the program's calendar,
    else UTC). ``book`` picks one of the record's books. ``currency`` is the account's, needed when the record names one;
    amounts in any other are left out, with a warning.
    ``start`` is when the orders began to be sent, for a log that begins with a warm-up: earlier orders are left out, and
    the account is taken to hold then what the model holds, with a warning unless that is nothing. A time without a zone
    is UTC.
    ``level`` is the intervals' and ``seed`` their bootstrap's: the same input gives the same report.

    Warns W0946, once, when executions match no order or a real position isn't the model's."""
    from . import durations
    if match not in ("id", "id_then_nearest"):
        raise ValueError(f'match={match!r}: use "id" or "id_then_nearest"')
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1, not {level!r}")
    if not isinstance(fills, Fills):
        fills = read_fills(fills)
    minutes = durations.parse(buckets) / 60e6
    if minutes != int(minutes) or not 1 <= minutes <= 1440:
        raise ValueError(f"buckets must be whole minutes, at most a day, not {buckets!r}")
    if book is None and len(fills.books) > 1:
        raise ValueError(f"the record has {len(fills.books)} books ({', '.join(map(repr, fills.books))}): pick one, "
                         f"`book={fills.books[-1]!r}`")
    if book is not None and book not in fills.books and fills.rows:
        raise ValueError(f"the record has no book {book!r}; it has {', '.join(map(repr, fills.books))}")
    book = book if book is not None else fills.books[0] if fills.books else ""
    rows = [r for r in fills.rows if r.book == book]
    if tz is not None:
        calendars.zone(tz)
    if start is not None:
        import pandas as pd
        start = int(clock.scalar_us(pd.Timestamp(start) if isinstance(start, str) else start, "start"))
    model = _Model(strategy, log, instrument, start)
    rec = Reconciliation(model, fills, rows, book=book, tz=tz or _zone_of(strategy), buckets=int(minutes), match=match,
                         level=level, seed=seed, currency=_currency(rows, currency))
    loose = [(r.time, str(r.instrument)) for r in rec._unexpected]
    apart = [(_micro(r.time), str(r.instrument)) for r in rec.divergence.itertuples()]
    warn_not_the_model(strategy.name, loose, apart, _strangers(rec))
    _warn_held(model)
    _warn_left_out(rec)
    if rec._early_fills:
        t, inst, decided = min(rec._early_fills)
        n = len(rec._early_fills)
        warnings.warn(f"{n} execution{'s are' if n > 1 else ' is'} dated before {'their orders were' if n > 1 else 'its order was'} "
                      f"decided, the first {inst!r} at {iso(t)}, for an order decided at {iso(decided)}: are the "
                      "record's times in UTC?", WeirWarning, stacklevel=engine_py._user_stacklevel())
    return rec


def warn_not_the_model(name, unexpected, diverged, hint="") -> None:
    """W0946, for a finished record and for a run: ``unexpected`` and ``diverged`` are ``(time in µs, instrument)`` of
    the executions no order matches and of each instrument's first position that isn't the model's. ``hint`` is added at
    the end. **Private.**"""
    parts = []
    if unexpected:
        t, inst = min(unexpected)
        n = len(unexpected)
        parts.append(f"{n} execution{'s' * (n > 1)} match{'es' * (n == 1)} no order of the model, the first "
                     f"{inst!r} at {iso(t)}")
    if diverged:
        t, inst = min(diverged)
        n = len(diverged)
        parts.append(f"the position isn't the model's in {n} instrument{'s' * (n > 1)}, first {inst!r} at {iso(t)}")
    if parts:
        warnings.warn(f"W0946: the account isn't trading `{name}`: {'; '.join(parts)}{hint}", WeirWarning,
                      stacklevel=engine_py._user_stacklevel())


# --- a broker with known faults (D14) --------------------------------------------------------------
class SimBroker:
    """Makes a fill record from a backtest's orders, with faults of known size: for tests, and for trying a
    reconciliation before there is an account. The same ``seed`` makes the same record.

    With nothing set it fills exactly as the model does. ``adverse``: what a unit really costs against the price before
    costs, in price units (a number, or one per instrument in a dict), in place of the model's costs. On top of it:
    ``session_sd`` (a normal effect shared by a day's fills), ``tail`` (``"t3"`` or ``"normal"`` noise, of scale
    ``noise``, by default the adverse move itself), ``by_time`` (``{"09:30": extra}`` for the fills of that UTC half
    hour) and ``impact`` (0021's ``k``, on the model's participation). ``fill_prob``: the chance that an order fills at
    all; ``partial``: that it fills in part; ``model_missed``: that a stop or a limit the model didn't fill does;
    ``unexpected``: of a trade nobody ordered, per order. ``latency`` (``"2s"``) delays every execution, ``pieces``
    cuts it in up to that many. ``strip_ids``, ``replace_ids``, ``duplicates`` and ``revisions`` are the chances of
    those faults per execution, and ``shuffle`` puts the rows out of order. ``half_spread`` records a quote.
    ``commission`` and ``financing`` (each a multiple of the model's, or None) are what it charges."""

    def __init__(self, adverse=None, *, session_sd=0.0, tail=None, noise=None, by_time=None, impact=0.0,
                 fill_prob=1.0, partial=0.0, model_missed=0.0, unexpected=0.0, latency="0s", pieces=1, strip_ids=0.0,
                 replace_ids=0.0, duplicates=0.0, revisions=0.0, shuffle=False, half_spread=None, commission=1.0,
                 financing=1.0, book="sim", seed=0):
        from . import durations
        if tail not in (None, "t3", "normal"):
            raise ValueError(f'tail={tail!r}: use "t3" or "normal"')
        for n, v in (("fill_prob", fill_prob), ("partial", partial), ("model_missed", model_missed),
                     ("unexpected", unexpected), ("strip_ids", strip_ids), ("replace_ids", replace_ids),
                     ("duplicates", duplicates), ("revisions", revisions)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{n} is a chance between 0 and 1, not {v!r}")
        if adverse is None and (session_sd or tail or by_time or impact):
            raise ValueError("`session_sd`, `tail`, `by_time` and `impact` are added to `adverse`: give it too")
        self.adverse, self.session_sd, self.tail, self.noise = adverse, session_sd, tail, noise
        self.by_time, self.impact, self.fill_prob, self.partial = dict(by_time or {}), impact, fill_prob, partial
        self.model_missed, self.unexpected, self.pieces = model_missed, unexpected, pieces
        self.latency = durations.parse(latency, zero=True)
        self.strip_ids, self.replace_ids, self.duplicates = strip_ids, replace_ids, duplicates
        self.revisions, self.shuffle, self.half_spread = revisions, shuffle, half_spread
        self.commission, self.financing, self.book, self.seed = commission, financing, book, seed

    def fills(self, strategy, log, *, instrument=None) -> Fills:
        """The record of ``strategy`` trading ``log`` with this broker."""
        return Fills._of(self._record(_Model(strategy, log, instrument)))

    def _move(self, rng, sessions, instrument, t, raw, part) -> float:
        base = self.adverse[instrument] if isinstance(self.adverse, dict) else self.adverse
        day, minute = t // DAY_US, t % DAY_US // 60_000_000
        if day not in sessions:
            sessions[day] = float(rng.normal(0.0, self.session_sd)) if self.session_sd else 0.0
        move = base + sessions[day] + self.by_time.get(f"{minute // 60:02d}:{minute % 60 // 30 * 30:02d}", 0.0)
        if self.tail is not None:
            draw = rng.standard_t(3) if self.tail == "t3" else rng.normal()
            move += (abs(base) if self.noise is None else self.noise) * float(draw)
        if self.impact and part == part:
            move += self.impact * raw * math.sqrt(part)
        return move

    def _record(self, m) -> list:
        """The rows, as text cells, in file order."""
        rng, sessions, rows, late = np.random.default_rng(self.seed), {}, [], []
        count = 0

        def execution(name, oid, side, qty, price, t, typ, paid, raw=None):
            nonlocal count
            count += 1
            row = dict.fromkeys(FILL_COLUMNS, "")
            if self.strip_ids and rng.random() < self.strip_ids:
                oid = ""
            elif self.replace_ids and rng.random() < self.replace_ids:
                oid = f"broker-{count}"
            row.update(kind="fill", time=iso(t), instrument=str(name), order_id=oid, exec_id=f"x{count}",
                       side="buy" if side > 0 else "sell", qty=_text(qty), price=_text(price), order_type=typ,
                       book=self.book, commission="" if self.commission is None else _text(paid * dec(self.commission)))
            if self.half_spread is not None and raw is not None:
                row.update(bid=_text(raw - dec(self.half_spread)), ask=_text(raw + dec(self.half_spread)))
            if self.revisions and rng.random() < self.revisions:
                late.append({**row, "note": "revises: corrected by the broker"})
                row = {**row, "price": _text(price * 2)}
            rows.append(row)
            if self.duplicates and rng.random() < self.duplicates:
                rows.append(dict(row))

        def cost(f, qty, price):
            return m.commission(f, qty, qty * price)

        for o in sorted(m.orders.values(), key=lambda o: (m.lanes[o.instrument].t[max(o.first, 0)], str(o.instrument),
                                                          o.base)):
            if not (o.fills or o.side):
                continue
            lane = m.lanes[o.instrument]
            if self.unexpected and rng.random() < self.unexpected:
                bar = int(rng.integers(len(lane.t)))
                if lane.close[bar] > 0.0:
                    price = dec(lane.close[bar])
                    execution(o.instrument, "", 1 if rng.random() < 0.5 else -1, Fraction(1), price, lane.t[bar],
                              "market", cost(None, Fraction(1), price))
            if not o.fills:
                self._extra(rng, m, o, lane, sessions, execution, cost)
                continue
            if self.fill_prob < 1.0 and rng.random() >= self.fill_prob:
                how = (*OUTCOMES, None)[int(rng.integers(4))]
                if how is not None:
                    row = dict.fromkeys(FILL_COLUMNS, "")
                    row.update(kind=how, time=iso(lane.t[o.fills[0].bar]), instrument=str(o.instrument),
                               order_id=f"{o.base}.{min(o.sent, default=0)}", book=self.book)
                    rows.append(row)
                continue
            part = dec(round(float(rng.uniform(0.1, 0.9)), 3)) if self.partial and rng.random() < self.partial else 1
            for f in o.fills:
                side, t = 1 if f.q > 0 else -1, lane.t[f.bar]
                price = f.px
                if self.adverse is not None:
                    move = self._move(rng, sessions, o.instrument, t, float(f.raw), f.part)
                    price = f.raw + side * dec(round(move, 10))
                price = max(price, Fraction(1, 10 ** 6))
                sent = [n for n, s in o.sent.items() if s[0] < f.bar or o.kind in ("close", "delist")]
                oid = f"{o.base}.{max(sent, default=0)}"
                qty = abs(f.q) * part
                for k, q in enumerate(self._cut(rng, qty)):
                    paid = cost(f, qty, price) if k == 0 else ZERO  # one order, one commission
                    execution(o.instrument, oid, side, q, price, t + self.latency + k, _sent_as(o.kind), paid, f.raw)
        rows += self._financing(m)
        if self.shuffle:
            rng.shuffle(rows)
        return rows + late

    def _extra(self, rng, m, o, lane, sessions, execution, cost) -> None:
        """A stop or a limit the model never filled, which this broker does."""
        if not self.model_missed or o.kind not in ("stop", "limit") or rng.random() >= self.model_missed:
            return
        n = min(o.sent)
        bar, _, level, _ = o.sent[n]
        if level is None or bar + 1 >= len(lane.t) or not level > 0.0 or not o.requested > 0.0:
            return
        t = lane.t[bar + 1]
        price = raw = dec(level)
        if self.adverse is not None:
            price = raw + o.side * dec(round(self._move(rng, sessions, o.instrument, t, float(raw), NAN), 10))
        qty = dec(o.requested)
        execution(o.instrument, f"{o.base}.{n}", o.side, qty, max(price, Fraction(1, 10 ** 6)), t + self.latency,
                  _sent_as(o.kind), cost(None, qty, price), raw)

    def _cut(self, rng, qty) -> list:
        """A quantity in up to ``pieces`` parts, which add up to it exactly."""
        out, left = [], qty
        for _ in range(int(rng.integers(self.pieces)) if self.pieces > 1 else 0):
            q = left * Fraction(int(rng.integers(1, 10)), 10)
            out.append(q)
            left -= q
        return out + [left]

    def _financing(self, m) -> list:
        """The model's own charges (0022), times ``financing``."""
        rows = []

        def charge(kind, name, t, amount):
            if amount:
                row = dict.fromkeys(FILL_COLUMNS, "")
                row.update(kind=kind, time=iso(t), instrument=str(name), amount=_text(amount * dec(self.financing)),
                           book=self.book)
                rows.append(row)

        if self.financing is None:
            return rows
        for name, lane in m.lanes.items() if not m.portfolio else ():
            for column, kind in MODEL_FINANCING.items():
                x = lane.cols[column]
                for i in np.flatnonzero(np.diff(x, prepend=0.0) != 0.0).tolist():
                    charge(kind, name, lane.t[i], dec(x[i]) - (dec(x[i - 1]) if i else ZERO))
        if m.portfolio:
            x = m.res.bars["borrow"].to_numpy()[m.res._first]
            for i in np.flatnonzero(np.diff(x, prepend=0.0) != 0.0).tolist():
                charge("borrow", ACCOUNT, m.times[i], dec(x[i]) - (dec(x[i - 1]) if i else ZERO))
        return rows


def _sent_as(kind) -> str:
    return {"stop": "stop", "limit": "limit", "close": "moc", "delist": "moc"}.get(kind, "market")
