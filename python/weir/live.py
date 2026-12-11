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
"""

from __future__ import annotations

import datetime as _dt
import math
import time as _time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import clock, ticks
from .snapshot import WrongProgramError

NAN = float("nan")


def _pandas():
    import pandas as pd
    return pd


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


def _category(v, inst, name) -> float:
    if isinstance(v, (str, bytes)):
        raise TypeError(f"Category input `{name}` of {inst!r} is the label {v!r}: live, a Category takes whole-"
                        "number codes. A backtest numbers labels over the whole history, which live can't know, "
                        "so map the labels to fixed codes (e.g. sectors 0..10) for both")
    x = _number(v, inst, name)
    if not math.isnan(x) and (math.isinf(x) or x != round(x)):
        raise ValueError(f"Category input `{name}` of {inst!r} must be a whole-number code, not {x!r}")
    return x


class LivePanel:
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
    ticks instead."""

    def __init__(self, signal, stream, universe):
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
        (so it can come back with ``add``), never freed (see the class)."""
        if inst not in self._universe:
            raise KeyError(f"instrument {inst!r} is not in the universe")
        del self._universe[inst]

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
        out = self._update(t, rows)
        names = self.signal.output_names
        if names is None:
            return {inst: float(v[0]) for inst, v in out.items()}
        return {inst: dict(zip(names, map(float, v))) for inst, v in out.items()}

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
                    for inst, v in zip(present, cols[c]):  # name the instrument
                        try:
                            ticks.tick_counts(np.array([v]), ty.tick, f"{name}` of `{inst}")
                        except ValueError as e:
                            raise ValueError(str(e).replace(" at row 0", "")) from None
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
        out = self._stream.update(values, presence)  # rejects a cross-section before changing anything
        # accepted: commit the lanes, the clock and the log
        for inst in order[len(self._lanes):]:
            self._lane[inst] = len(self._lanes)
            self._lanes.append(inst)
        self._last_us, self._last_t = t_us, t
        self._ticks += 1
        self._record(t, present, parsed)
        return {inst: out[lane_of[inst]] for inst in present}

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
            insts = pd.Index(self._log_inst, dtype=object)
            index = pd.MultiIndex.from_arrays([level0, insts], names=["timestamp", "instrument"])
            cols = {}
            for name, ty in self.signal.inputs:
                if ty.is_time and name not in self._time_given:
                    continue  # every row took `t`: the backtest reads it from the index
                cols[name] = np.array(self._log_cols[name], dtype=np.float64)
            self._log_cache = pd.DataFrame(cols, index=index)
        return self._log_cache.copy()

    # --- history -----------------------------------------------------------------
    def warmup(self, data):
        """Feed a long frame (indexed by (timestamp, instrument)) through
        ``update``, one timestamp at a time, adding instruments not yet in the
        universe. Returns what ``backtest`` returns for that frame (a Series or
        DataFrame indexed like it). Fed ``old.log``, it rebuilds ``old``'s state
        bit for bit: a restart by replay."""
        res, long = self._feed(data)
        pd = _pandas()
        names = self.signal.output_names
        if names is None:
            return pd.Series(res[0], index=long.index, name=self.signal.name)
        return pd.DataFrame(res.T, columns=list(names), index=long.index, copy=False)

    def _feed(self, data):
        from . import panel
        if panel.kind(data, {}) != panel.LONG:
            raise TypeError("`warmup` takes a long pandas DataFrame indexed by (timestamp, instrument), "
                            "such as a live panel's `log`")
        long = panel.from_long(data, {})
        g = panel.grid(long)
        level0 = long.level0
        k = len(self.signal.ir.outputs)
        res = np.full((k, len(long)), NAN)
        cols = list(data.columns)
        arrays = {c: data[c].to_numpy() for c in cols}
        T = g.presence.shape[0]
        rows_of = g.rows
        for ti in range(T):
            lanes = np.flatnonzero(g.presence[ti])
            longrows = rows_of[ti, lanes]
            rows = {}
            for r in longrows.tolist():
                inst = long.instruments[r]
                if inst not in self._universe:
                    self.add(inst)
                rows[inst] = {c: arrays[c][r] for c in cols}
            out = self._update(level0[int(longrows[0])], rows)
            for r in longrows.tolist():
                res[:, r] = out[long.instruments[r]]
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
        Assembler before saving, or send those ticks again after restoring."""
        return self._stream.snapshot()

    def save_state(self, file) -> None:
        """Write :meth:`state_bytes` to ``file`` (a path, written atomically, or a binary file object)."""
        write_state(file, self.state_bytes())

    def _restored(self, instruments, t) -> None:
        """Take over a restored stream's lanes (``load_state``): ``instruments``
        names them in lane order; ``t``, if given, is the last cross-section's timestamp."""
        lanes = self._stream.lanes
        instruments = [] if instruments is None else list(instruments)
        if len(instruments) != lanes:
            raise ValueError(f"the snapshot has {lanes} lanes, but {len(instruments)} instruments were given to "
                             "name them: pass `instruments=` the saved panel's `instruments`, in lane order")
        for inst in instruments:
            self._check_name(inst)
        if len(set(instruments)) != len(instruments):
            raise ValueError("an instrument appears twice in `instruments`")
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


class LivePanelStrategy(LivePanel):
    """A strategy with sleeves running live on many instruments (design 0004,
    D6/D7): one broker and sleeve per instrument, the account summed.

    ``update`` returns a :class:`PanelStep`. A row may carry ``_delist=True``
    on an instrument's last bar (default False): its position is closed at
    that bar's close, and the instrument leaves the universe after the
    update. ``warmup`` returns a ``PanelResult``."""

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
        out = self._update(t, rows)
        names = self.signal.output_names
        steps, equity, cash = {}, NAN, NAN
        for inst, v in out.items():
            vals = self.signal._pad_values(dict(zip(names, map(float, v))))
            equity, cash = vals.pop("account_equity"), vals.pop("account_cash")
            steps[inst] = _step(self.signal, vals)
        return PanelStep(t, steps, equity, cash)

    def _update(self, t, rows: dict) -> dict:
        from .orders import Strategy
        out = super()._update(t, rows)
        delist = Strategy.DELIST_INPUT
        for inst, row in rows.items():
            if delist in row and _number(row[delist], inst, delist) and inst in self._universe:
                self.remove(inst)  # delisted: its last bar has been sent
        return out

    def warmup(self, data):
        """Feed a long frame through ``update`` (as ``LivePanel.warmup``) and
        return the ``PanelResult`` a backtest of it gives. The frame must
        carry the ``_delist`` column where instruments delist (a live panel's
        ``log`` does)."""
        from . import panel
        from .orders import PanelResult
        res, long = self._feed(data)
        pd = _pandas()
        bars = pd.DataFrame(self.signal._pad(res).T, columns=self.signal.bar_columns, index=long.index, copy=False)
        return PanelResult(bars, self.signal, long, panel.grid(long))

    def __repr__(self) -> str:
        return (f"<weir live panel strategy {self.signal.name}: {len(self._universe)} instruments in the universe, "
                f"{len(self._lanes)} lanes, {self._ticks} cross-sections>")


# --- portfolios (design 0015, phase 4: D13) ------------------------------------------
@dataclass(frozen=True)
class Intent:
    """An order to send for the next open: ``qty`` signed units (positive
    buys), ``weight`` the target weight it came from (after the cap, the
    long-only clip and the cash buffer; 0 for a liquidation), and ``reason``
    (``"rebalance"`` or ``"liquidation"``)."""
    qty: float
    weight: float
    reason: str = "rebalance"


@dataclass(frozen=True)
class Fill:
    """A fill the backtest books: ``qty`` signed units at ``price`` (slippage
    and half spread included), ``cost`` its commission, and ``reason``
    (``"rebalance"``, ``"liquidation"`` or ``"delist"``)."""
    qty: float
    price: float
    cost: float
    reason: str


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


class LivePortfolio(LivePanel):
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

    def __init__(self, signal, stream, universe):
        super().__init__(signal, stream, universe)
        self._held: dict = {}      # instrument -> units held after the last update (absent ones keep theirs)
        self._sent: dict = {}      # instrument -> Intent of the last update
        self._stopped = False

    def _default(self, name):
        from .portfolio import Portfolio
        return 0.0 if name == Portfolio.DELIST_INPUT else None

    def _update(self, t, rows: dict) -> dict:
        from .portfolio import Portfolio
        out = super()._update(t, rows)
        delist = Portfolio.DELIST_INPUT
        for inst, row in rows.items():
            if delist in row and _number(row[delist], inst, delist) and inst in self._universe:
                self.remove(inst)  # delisted: its last bar has been sent
        return out

    def update(self, t, rows: dict) -> PortfolioStep:
        """One cross-section of finished bars; returns a :class:`PortfolioStep`."""
        from .engine_py import FILL_REASONS, PORTFOLIO_ACCOUNT_OUTPUTS, PORTFOLIO_LANE_OUTPUTS
        out = self._update(t, rows)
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
        return PortfolioStep(t, values, account, dict(self._sent), fills, delists, missed)

    def _intents(self, values) -> dict:
        """The orders waiting for the next open: each present lane's ``order``,
        or, once the account is bust, every holding to close (D6)."""
        if self._stopped:  # liquidating while anything is held; absent instruments keep their units
            return {inst: Intent(-self._held[inst], 0.0, "liquidation")
                    for inst in self._lanes if self._held.get(inst, 0.0) != 0.0}
        return {inst: Intent(v["order"], v["target"]) for inst, v in values.items() if v["order"] != 0.0}

    def warmup(self, data):
        """Feed a long frame through ``update`` (as ``LivePanel.warmup``) and
        return the ``PortfolioResult`` a backtest of it gives. The frame must
        carry the ``_delist`` column where instruments delist (a live
        portfolio's ``log`` does)."""
        from . import panel
        from .portfolio import PortfolioResult
        res, long = self._feed(data)
        pd = _pandas()
        g = panel.grid(long)
        bars = pd.DataFrame(res.T, columns=list(self.signal.output_names), index=long.index, copy=False)
        return PortfolioResult(bars, self.signal, g.t, g.lane, list(g.lanes), long.level0)

    def _restored(self, instruments, t) -> None:
        """As ``LivePanel._restored``, then the holdings and the pending
        intents from the portfolio's state at the end of the snapshot (design
        0015 §12), so the first update after a restart reports the fills of
        the intents sent before it."""
        super()._restored(instruments, t)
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
    if deadline is None:
        return None
    if isinstance(deadline, bool):
        raise TypeError("`deadline` must be seconds, a timedelta or a string such as \"2s\"")
    if isinstance(deadline, (int, float, np.integer, np.floating)):
        s = float(deadline)
    elif isinstance(deadline, _dt.timedelta):
        s = deadline.total_seconds()
    elif isinstance(deadline, str):
        s = _pandas().Timedelta(deadline).total_seconds()
    else:
        raise TypeError("`deadline` must be seconds, a timedelta or a string such as \"2s\"")
    if not s >= 0.0 or math.isinf(s):
        raise ValueError(f"`deadline` must be a finite, non-negative duration, not {deadline!r}")
    return s


class _Open:
    __slots__ = ("t", "us", "opened", "rows")

    def __init__(self, t, us, opened):
        self.t, self.us, self.opened, self.rows = t, us, opened, {}


class Assembler:
    """Per-instrument ticks in, one cross-section per timestamp out (design 0004, D6).

    ``push(inst, t, **row)`` buffers a tick and returns the timestamps it
    closed (a list of :class:`Closed`; usually empty or one). A timestamp
    *t* closes, by an explicit rule recorded in ``closes``:

    * **complete**: every expected instrument has reported *t*;
    * **watermark**: an instrument reports a later timestamp;
    * **deadline**: ``deadline`` (seconds, a timedelta or ``"2s"``) has
      passed on ``clock`` since *t*'s first tick. ``poll(now)`` closes a
      timestamp whose deadline passed, and every ``push`` checks first.
    * ``flush()`` closes the open timestamp (the end of a feed).

    ``expect`` is ``"universe"`` (the live panel's universe at the time, so
    ``add`` / ``remove`` count) or a set of instruments. Others in the
    universe may report and are included when on time; they don't hold a
    timestamp open.

    A tick for a timestamp that has closed is **late**: it is dropped (its
    instrument is absent at that timestamp, for its own state too), added to
    ``late`` and to the next closed step's ``late``, passed to ``on_late``,
    and warned about as W0903. ``clock`` (default ``time.monotonic``) returns
    seconds; pass a fake one in tests."""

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

    @property
    def expected(self) -> list:
        return list(self.live._universe) if self._expect is None else list(self._expect)

    @property
    def open(self):
        """The open timestamp and the instruments that have reported it, or None."""
        return None if self._open is None else (self._open.t, list(self._open.rows))

    def push(self, inst, t, row=None, **values) -> list:
        """One tick: ``inst``'s row at ``t`` (a dict, or keyword values).
        Returns the timestamps closed, in order (a list of :class:`Closed`)."""
        row = {**(row or {}), **values}
        us = _us(t, "t")
        now = self.clock()
        expiring = self._open is not None and self._due(now)
        late = self._is_late(us) or (expiring and us == self._open.us)
        if not late:
            self.live._row(inst, row, us)  # a malformed tick raises here, before anything changes
        steps = self._expire(now)
        if late:
            self._drop(inst, t, row, now)
            return steps
        if self._open is not None and us > self._open.us:
            steps.append(self._close("watermark", now))
        if self._open is None:
            self._open = _Open(t, us, now)
        if inst in self._open.rows:
            raise ValueError(f"instrument {inst!r} reported timestamp {t!r} twice")
        self._open.rows[inst] = row
        if all(i in self._open.rows for i in self.expected):
            steps.append(self._close("complete", now))
        return steps

    def poll(self, now=None) -> list:
        """Close the open timestamp if its deadline has passed. ``now`` defaults to ``clock()``."""
        return self._expire(self.clock() if now is None else now)

    def flush(self, now=None) -> list:
        """Close the open timestamp now, whatever has reported (the end of a feed)."""
        if self._open is None:
            return []
        return [self._close("flush", self.clock() if now is None else now)]

    def _due(self, now) -> bool:
        """Has the open timestamp's deadline passed?"""
        return self.deadline is not None and now - self._open.opened >= self.deadline

    def _expire(self, now) -> list:
        if self._open is not None and self._due(now):
            return [self._close("deadline", now)]
        return []

    def _is_late(self, us) -> bool:
        """A tick is late when its timestamp has closed: at or before the last
        closed one, or before the open one (whose first tick closed every
        earlier timestamp, by the watermark rule)."""
        return us <= self._last or (self._open is not None and us < self._open.us)

    def _drop(self, inst, t, row, now) -> None:
        tick = LateTick(inst, t, row, now)
        self.late.append(tick)
        self._pending_late.append(tick)
        warnings.warn(f"W0903: late tick dropped: {inst!r} at {t!r} arrived after that timestamp closed, so "
                      f"{inst!r} is absent there (its own state too); see `Assembler.late`",
                      _warning(), stacklevel=3)
        if self.on_late is not None:
            self.on_late(tick)

    def _close(self, reason, now) -> Closed:
        o = self._open
        self._open = None
        self._last = o.us
        missing = [i for i in self.expected if i not in o.rows]
        self.closes.append((o.t, reason, now, missing))
        late, self._pending_late = self._pending_late, []
        values = self.live.update(o.t, o.rows)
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


def load_state(signal, state, *, universe=None, instruments=None, t=None, engine: str | None = None):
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
    (``CorruptSnapshotError``) and cut-short bytes (``TruncatedSnapshotError``)."""
    from .compiler import _engine
    data = _read_state(state)
    program = signal._program(_engine(engine, signal.ir))
    try:
        if universe is None:
            if instruments is not None or t is not None:
                raise TypeError("`instruments=` and `t=` are for a live panel's state: pass `universe=` too")
            live = signal.live(engine=engine)
            live._stream = program.restore(data)
            live._row = int(live._stream.ticks)
            return live
        live = signal.live(universe=universe, engine=engine)
        live._stream = program.restore_panel(data)
    except WrongProgramError as e:
        raise _explained(signal, e) from None
    live._restored(instruments, t)
    return live


def _explained(signal, e: "WrongProgramError") -> "WrongProgramError":
    """``e``, explained when the snapshot is this program's as 0.6.0 named it: from before a program's
    calendar fields (their time zone or calendar) were part of its identity (LUC-115)."""
    legacy = signal.ir.legacy_fingerprint()
    if legacy is None or e.found != legacy:
        return e
    return WrongProgramError(e.expected, e.found, (
        f"the snapshot was saved by Weir 0.6.0, before a program's calendar fields (which ones it reads, and their "
        f"time zone) were part of its identity: 0.6.0 couldn't tell this program from one reading other fields "
        f"(`minute(t)` for `hour(t)`, say), so the snapshot may be another program's and is refused (fingerprint "
        f"{e.found:016x}, now {e.expected:016x}). Restart the stream by replaying its history instead: "
        f"`live = signal.live(...)`, then `live.warmup(log)`"))
