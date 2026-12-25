"""What a step is written as: the rows of the run directory's files, made from the model's output alone.

``Book.step`` takes one step and gives its rows for ``steps/``, ``outputs/``, ``trades.csv`` and ``fills.csv``. A run
feeds it live steps; a check feeds it the same steps rebuilt from the backtest of the journal (``Rebuild``),
and the two must write the same text.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .. import engine_py
from .orders import PortfolioOrders, StrategyOrders, more, number
from .paper import PaperBroker
from .sources import iso

STEP_COLUMNS = ("t", "kind", "instrument", "id", "reason", "type", "side", "qty", "price", "limit", "equity", "cash",
                "more")
TRADE_COLUMNS = ("instrument", "entry_time", "exit_time", "side", "qty", "entry_price", "exit_price", "pnl", "reason",
                 "stop", "target", "fills")
NAN = math.nan


class StrategyTrades:
    """One instrument's closed trades as they close, by the backtest's own trade table over the bars since the open
    trade's entry."""

    def __init__(self, instrument, strategy):
        from ..orders import _EXIT_QTY_COLUMNS, _TRADE_COLUMNS
        self.instrument = instrument
        self.capacity, self.splits = strategy.capacity is not None, strategy.splits
        self.columns = _TRADE_COLUMNS + _EXIT_QTY_COLUMNS
        self.bars = []  # (t, values, split) since the open trade's entry

    def step(self, t, v, split) -> list:
        entered = not math.isnan(v["entry_price"])
        if not self.bars and not entered:
            return []
        self.bars.append((t, tuple(v[c] for c in self.columns), split, v["stop"], v["target"]))
        if math.isnan(v["exit_price"]) and math.isnan(v["exit2_price"]):
            return []
        import pandas as pd
        from ..orders import trades_from_bars
        frame = pd.DataFrame([b[1] for b in self.bars], columns=self.columns, dtype=np.float64)
        closed, open_trade = trades_from_bars(
            frame, capacity=self.capacity, split=np.array([b[2] for b in self.bars]) if self.splits else None)
        rows = []
        for r in closed.itertuples(index=False):
            entry = self.bars[r.entry_bar]
            rows.append([self.instrument, iso(entry[0]), iso(t), "long" if r.side > 0 else "short", number(r.qty),
                         number(r.entry_price), number(r.exit_price), number(r.pnl), r.reason, number(entry[3]),
                         number(entry[4]), str(getattr(r, "exit_fills", 1))])
        if open_trade is None:
            self.bars = []
        elif rows:  # a reversal: the new trade's bars start here
            self.bars = self.bars[open_trade["entry_bar"]:]
        return rows


class PortfolioTrades:
    """A portfolio's closed trades as they close, by ``weir.portfolio.Episodes``, which its backtest's table is made
    of."""

    def __init__(self, program):
        from ..portfolio import Episodes
        self.episodes, self.lots, self.splits = Episodes(), program._lots, program.splits
        # instrument -> its last mark: what cash in lieu is paid at when a split's bar has no open
        self.marks: dict = {}

    def step(self, t, fills, step, bars) -> list:
        from ..portfolio import Split
        splits = []
        for inst, v in step.values.items() if self.splits else ():
            q = engine_py.split_ratio(bars[inst]["_split"])
            if q != 1.0:
                price = bars[inst]["open"]
                if math.isnan(price):
                    price = self.marks.get(inst, NAN) / q
                splits.append(Split(inst, q, v["units"], price) if self.lots else Split(inst, q))
            self.marks[inst] = v["mark"]
        return [[e["instrument"], iso(e["entry_time"]), iso(t), "long" if e["side"] > 0 else "short", "",
                 number(e["entry_price"]), number(e["exit_price"]), number(e["pnl"]), e["reason"], "", "",
                 str(e["n_fills"])] for e in self.episodes.step(t, fills, splits)]


class Rows:
    """One step's rows, by file, and its account."""
    __slots__ = ("steps", "outputs", "trades", "fills", "equity", "cash")

    def __init__(self, steps, outputs, trades, fills, equity, cash):
        self.steps, self.outputs, self.trades, self.fills = steps, outputs, trades, fills
        self.equity, self.cash = equity, cash


class Book:
    """The rows of every step of one run, in order."""

    def __init__(self, program, fingerprint: int, broker=None):
        self.program, self.fp = program, fingerprint
        self.portfolio = hasattr(program, "long_only")
        self.broker = broker if broker is not None else PaperBroker()
        self.columns = list(program.output_names if self.portfolio else program.bar_columns)
        self._orders = PortfolioOrders(fingerprint) if self.portfolio else {}
        self._trades = PortfolioTrades(program) if self.portfolio else {}

    def copy(self) -> "Book":
        """This book as it stands, to go on from separately."""
        return copy.deepcopy(self, {id(self.program): self.program, id(self.broker): self.broker})

    def step(self, t: int, step, bars: dict) -> Rows:
        """``step`` is a ``PortfolioStep``, or a strategy's ``({instrument: Step}, equity, cash)``; ``bars`` each
        instrument's inputs, by name."""
        orders, fills, trades = [], [], []
        if self.portfolio:
            equity, cash = step.account["equity"], step.account["cash"]
            outputs = {inst: {**v, **step.account} for inst, v in step.values.items()}
            orders, fills = self._orders.step(t, step)
            # sells before buys, as the backtest's fills are ordered; lane order within each
            done = sorted(step.expected_fills.items(), key=lambda f: f[1].qty > 0)
            trades = self._trades.step(t, done + list(step.delist_closes.items()), step, bars)
        else:
            steps, equity, cash = step
            outputs = {}
            for inst, s in steps.items():
                outputs[inst] = {"account_equity": equity, "account_cash": cash, **s.values}
                if inst not in self._orders:
                    self._orders[inst] = StrategyOrders(self.fp, inst)
                    self._trades[inst] = StrategyTrades(inst, self.program)
                q = engine_py.split_ratio(bars[inst]["_split"]) if self.program.splits else 1.0
                new, done = self._orders[inst].step(t, s, bars[inst], q)
                orders += [{"instrument": inst, **o} for o in new]
                fills += [{"instrument": inst, **f} for f in done]
                trades += self._trades[inst].step(t, s.values, q)
        at = str(t)
        rows = [[at, "step", "", "", "", "", "", "", "", "", number(equity), number(cash), ""]]
        for kind, items in (("fill", fills), ("order", orders)):
            rows += [[at, kind, o["instrument"], o["id"], o["reason"], o["type"], o["side"] or "", number(o["qty"]),
                      number(o["price"]), number(o.get("limit")), "", "", more(o["more"])] for o in items]
        return Rows(rows, [[at, inst, *(number(v[c]) for c in self.columns)] for inst, v in outputs.items()],
                    trades, self.broker.executions(t, fills), equity, cash)


class Rebuild:
    """The live steps rebuilt from a backtest's columns (``res.bars``), in time order. Read here from the columns
    alone, never taken from the live layer; a bust portfolio's holdings are kept from one call to the next.
    ``instrument`` names a single instrument, whose backtest doesn't."""

    def __init__(self, program, instrument=None):
        self.program, self.instrument = program, instrument
        self.portfolio = hasattr(program, "long_only")
        self.held: dict = {}  # instrument -> its units, in lane order (an absent one keeps them)

    def steps(self, bars, start: int, stop: int, stale=None):
        """``(t, step)`` for the cross-sections in rows ``start`` to ``stop``. ``stale``: ``weir.orders.stale_costs`` of
        the rows, the one thing a live step reads that no column has."""
        part = bars.iloc[start:stop]
        names = list(bars.columns)
        values = part.to_numpy(dtype=np.float64)
        panel = bars.index.nlevels == 2
        times = part.index.get_level_values(0)
        insts = list(part.index.get_level_values(1)) if panel else [self.instrument] * len(part)
        us = times.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[us]").astype(np.int64).tolist()
        a = 0
        while a < len(us):
            b = a
            while b < len(us) and us[b] == us[a]:
                b += 1
            rows = {insts[r]: dict(zip(names, values[r].tolist())) for r in range(a, b)}
            old = {} if stale is None else {insts[r]: bool(stale[start + r]) for r in range(a, b)}
            yield us[a], (self._portfolio(us[a], rows) if self.portfolio else self._strategy(rows, panel, old))
            a = b

    def _strategy(self, rows, panel, stale):
        from ..orders import _step
        steps, equity, cash = {}, NAN, NAN
        for inst, v in rows.items():
            equity, cash = ((v.pop("account_equity"), v.pop("account_cash")) if panel else (v["equity"], v["cash"]))
            steps[inst] = _step(self.program, v, stale.get(inst, False))
        return steps, equity, cash

    def _portfolio(self, t, rows):
        from ..live import Fill, Intent, PortfolioStep
        reasons = engine_py.FILL_REASONS
        lanes = {inst: {k: v[k] for k in engine_py.PORTFOLIO_LANE_OUTPUTS} for inst, v in rows.items()}
        account = {k: next(iter(rows.values()))[k] for k in engine_py.PORTFOLIO_ACCOUNT_OUTPUTS}
        fills = {inst: Fill(v["fill_qty"], v["fill_price"], v["fill_cost"], reasons.get(v["fill_reason"], "?"))
                 for inst, v in lanes.items() if not math.isnan(v["fill_qty"])}
        delists = {inst: Fill(v["delist_qty"], v["delist_price"], v["delist_cost"], "delist")
                   for inst, v in lanes.items() if not math.isnan(v["delist_qty"])}
        for inst, v in lanes.items():
            self.held[inst] = v["units"]
        if account["stopped"] == 1.0:
            intents = {inst: Intent(-u, 0.0, "liquidation") for inst, u in self.held.items() if u != 0.0}
        else:
            intents = {inst: Intent(v["order"], v["target"]) for inst, v in lanes.items() if v["order"] != 0.0}
        return PortfolioStep(t, lanes, account, intents, fills, delists, [])
