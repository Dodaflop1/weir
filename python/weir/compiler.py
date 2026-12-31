"""The ``@signal`` decorator: trace -> type-check -> lower to IR -> run.

1. **Trace.** The decorated function is called once with symbolic inputs.
   Every operator builds a node and checks it (units, lookahead, windows).
2. **Report.** If anything failed, all diagnostics are raised together.
3. **Lower.** The expression graph becomes a flat, topologically sorted IR.
   Identical sub-expressions are merged (CSE) and constant expressions folded.
4. **Run.** The same IR drives both schedules of the same kernels:
   ``.backtest()`` (column at a time) and ``.live()`` (one tick at a time).

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import ast
import difflib
import inspect
import linecache
import math
import os
import sys
import textwrap
import warnings
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import categories, checks, clock, engine_py, events, frames, ledger, panel, ticks
from .diagnostics import _PKG_DIR, Diagnostic, Loc, WeirError, WeirWarning
from .live import EventsMixin
from .expr import (_CS_CHECKS, _TA_USES, _TIME_INPUTS, _TRACES, _TRAINING, CALENDAR_FIELDS, CHECK_NAME, CO_KINDS, CS_0024,
                   INTERPOLATIONS, OPERATORS_0040, RANK_METHODS, ROLLING_0019, TIMEZONES, Expr, _as_float, _poison,
                   _public_name, _tick_mismatch, _tick_size_error, report)
from .units import ANNOTATION_TYPES, Price, Ratio, Time, Type, tick_text

IR_VERSION = 6  # 6: panel programs (cs_* ops, `lanes 1`); 5: fixed point; other programs still use v4
# `Signal.save` writes IR 7: IR 6's node lines after declaration lines that name
# the signal, its inputs (unit, timestamp, tick) and outputs (design 0006, §5.1).
SAVED_IR_VERSION = 7
# IR 8 is IR 7 plus `cs_account`, the account total of a panel strategy
# (design 0004, phase 5). A program with it is always written as IR 8, with
# declaration lines, by `save()` and by `to_text()` alike.
ACCOUNT_IR_VERSION = 8
# IR 9 is IR 8 plus `portfolio`, the portfolio broker (design 0015, phase 2).
# A program with it is written as IR 9, with declaration lines, by `save()`
# and by `to_text()` alike; every other program keeps its version.
PORTFOLIO_IR_VERSION = 9
# IR 10 is IR 9 plus brokers with two exit slots: "reverse" with a market-on-close
# argument, 18 outputs (design 0016, phase 2). A program with one is written as
# IR 10, with declaration lines, by `save()` and by `to_text()` alike; every
# other program keeps its version.
TWO_EXITS_IR_VERSION = 10
# IR 11 is IR 10 plus portfolios on a tick grid: a `portfolio` line with two
# more params, the tick's numerator and denominator (design 0015, phase 3).
# Only such programs are written as IR 11; lots and `min_notional` are values
# IR 9 already carries.
TICKED_PORTFOLIO_IR_VERSION = 11
# IR 12 is IR 11 plus higher timeframes (design 0018, phase 3): `calendar`
# tables before `nodes` (the calendar's whole stated range, compressed into
# runs: `calendars.Encoding`), the `tf` op and the `on <node>` gate. A program
# with a timeframe is written as IR 12, with declaration lines, by `save()` and
# by `to_text()` alike; every other program keeps its version and its text.
TIMEFRAMES_IR_VERSION = 12
# IR 13 is IR 12 plus `fresh`, the `tf` kind 7 that IR 12 reserved and its
# parser refuses (design 0018, phase 4). Only a program that reads `fresh` is
# written as IR 13; every other timeframe program stays IR 12, with its text.
FRESH_IR_VERSION = 13
# IR 14 is IR 13 plus design 0019's rolling ops (phase 2): order statistics
# (`rord`, `trord`), co-moments and regression (`rco`, `trco`), the mean
# deviation (`rmdev`) and fixed-weight sums (`rwsum`). A program with one is
# written as IR 14, with declaration lines, by `save()` and by `to_text()`
# alike; every other program keeps its version and its text.
ROLLING_IR_VERSION = 14
# IR 15 is IR 14 plus capacity brokers (design 0021, phase 2): a `broker` line
# with design 0022's flag word after the tick pair (bit 0), three more params
# (max participation, k, the open reference), three more args (the open
# reference volume, `volume`, the delisting flag) and 22 outputs. A program
# with one is written as IR 15, with declaration lines, by `save()` and by
# `to_text()` alike, whatever else it has; every other program keeps its
# version and its text.
CAPACITY_IR_VERSION = 15
# IR 16 is IR 15 plus margin and financing brokers (design 0022, phase 2): bits
# 2 and 3 of the `broker` line's flag word, margin's six params (initial,
# maintenance, their short counterparts or NaN, the liquidation fee, the
# deficit rule) and two args (the initial and maintenance series), financing's
# five params (borrow, carry, funding, the funding interval, the bar length)
# and three args (`t`, the borrow and funding series), and their outputs. A
# program with one is written as IR 16, with declaration lines, by `save()` and
# by `to_text()` alike, whatever else it has; every other program keeps its
# version and its text.
MARGIN_IR_VERSION = 16
# IR 19 adds brokers with entry orders (design 0036, phase 1): bit 7
# of the `broker` line's flag word, two params (the stop type, `expire`), two
# args (the stop level, `cancel`) and three outputs (`entry_stop`,
# `entry_bars_left`, `stop_limit_refused`). IR 18 is adjusted prices (design
# 0020, phase 2, below). A program with such a broker is written as IR 19,
# with declaration lines, by `save()` and by `to_text()` alike, whatever else
# it has; every other program keeps its version and its text.
ENTRY_ORDERS_IR_VERSION = 19
# IR 20 is IR 19 plus design 0040's everyday operators: the remainder (`mod`),
# `floor`, `ceil`, `round`, `cumprod`, skew and kurtosis (`rmom`), bars since
# the window's high or low (`rargext`) and `valuewhen`. A program with one is
# written as IR 20, with declaration lines, by `save()` and by `to_text()`
# alike, whatever else it has; every other program keeps its version and its
# text (the sugar of design 0040, such as `crossover` and `either`, adds no op).
OPERATORS_IR_VERSION = 20
# IR 18 is IR 17 plus adjusted prices (design 0020, phase 2): the `adjust <input> <channel>` op, a read of the
# adjust kernel of the `actions` event input (channel 0 the product of the splits, 1 of the rolls, 2 the cash due on
# the row, 3 the row's step), and that input's declaration with `bar 0.0`. A program that adjusts is written as IR
# 18, with declaration lines, by `save()` and by `to_text()` alike, unless it has a feature of a later version (IR 19
# to 23); every other program keeps its version and its text.
ADJUSTED_IR_VERSION = 18
# IR 17 is IR 16 plus event inputs (design 0023, phase 3): `event`, `field` and
# `evprog` lines before `nodes` (each event input's declaration and its event
# program, the nodes run once per event) and the `ev` read in the main program
# (`evper` in an event program). A program with an event input is written as
# IR 17, with declaration lines, by `save()` and by `to_text()` alike, unless
# it has a feature of a later version (IR 19, 20, 21); every other program keeps its
# version and its text. A program with an event input names its saved text in
# snapshots (`program_text()`), as every saved program does.
EVENTS_IR_VERSION = 17

# IR 21 adds brokers with percent costs (design 0039, phase 1): bit 8 of the
# `broker` line's flag word, four params (the slippage and half-spread
# fractions, the off-grid constant slippage and half spread on a tick grid), no
# arg, and one output per slot (`entry_adverse`, `exit_adverse`, and
# `exit2_adverse` on a broker with two exit slots). A program with such a
# broker is written as IR 21, with declaration lines, by `save()` and by
# `to_text()` alike, whatever else it has (design 0040's operators included);
# every other program keeps its version and its text.
PERCENT_COSTS_IR_VERSION = 21
# IR 22 adds brokers with trade management (design 0036, phase 2): bit 9 of
# the `broker` line's flag word, five params (fill-bar brackets, the trail
# flag, the activation level's mode, breakeven-moves-the-stop, the offset's
# mode), two args (the activation level, the offset) and two outputs
# (`best_price`, `stop_floor`). A program with such a broker is written as IR
# 22, with declaration lines, by `save()` and by `to_text()` alike, whatever
# else it has (unless it has cost series, IR 23); every other program keeps its
# version and its text.
MANAGEMENT_IR_VERSION = 22
# IR 23 adds brokers with cost series (design 0039, phase 2): bit 10 of the flag word, ten params (the scale,
# max_age, and each of slippage, half spread and their percents' kind and timetable), one arg per series field and
# `t` with a timetable, and outputs (the value each field gives the bar's fills, and three counts). A timetable is
# a `timetable <id> <lo> <hi> <bar> <nvalues> <noffsets> <nparts>` section after the calendar tables: its values,
# the zone's UTC offset changes and its windows as parts of a local week. Such a program is IR 23 by `save()` and
# `to_text()` alike, whatever else it has; every other program keeps its version and its text.
COST_SERIES_IR_VERSION = 23
# IR 24 (LUC-119) is a saved file with calendar fields (`hour(t, tz)`, `session_open`, `session_close`, ...). Its
# declaration lines are the in-process text's (every input, the fields' hidden columns included, and the outputs
# as `out<j>`), then `label <j> <name>` lines with the outputs' names, a `zone` section per time zone (its UTC
# offsets over 1970-2099), a `sessions` section per `session_close(..., calendar=)` calendar (its "1D" table) and a
# `derived <input> <field> <src> zone|sessions <id>` line per hidden column, which the Rust engine computes. The
# fingerprint covers only `input` and `output` lines before `inputs`, so the file has the fingerprint of the
# program Python runs (design 0003, §8). Only `save()` writes IR 24: `to_text()` and every other program are as
# before.
CALENDAR_IR_VERSION = 24
# IR 25 adds brokers with account rules (design 0037, phase 2): bit 11 of the flag word, eighteen params (the
# calendar table they name among them), one arg (the bar's time), sixteen outputs, and for `flat_by="HH:MM"` a
# `flatby <id> <calendar id> <time of day µs> <n>` section after the timetables: one `from <session start µs>
# <before µs>` line per change of the session's end less its flat-by instant (D13: the engines do no time-zone
# arithmetic). Such a program is IR 25 by `save()` and `to_text()` alike, whatever else it has; every other program
# keeps its version and its text.
ACCOUNT_RULES_IR_VERSION = 25
# IR 26 adds futures chains (design 0038, phase 3): a `chain` section after the flat-by tables (the roll rule, the
# bar, the calendar table of its sessions, the spec's tick, and one `contract` line per contract of the table with
# its last trade, first notice, backstop cutoff and roll instant, worked out by Python so the engines do no
# time-zone arithmetic), and bit 12 of the broker flag word, the roll block (nine params, three args, four outputs,
# as phase 2 built it). The program's raw inputs are the chain stage's outputs. A futures program is IR 26 by
# `save()` and `to_text()` alike, whatever else it has; every other program keeps its version and its text.
FUTURES_IR_VERSION = 26
# IR 27 marks two corrections, so that a program saved before keeps its results (design 0042, D9): a portfolio with
# `absent="hold"` has an absent rule of 2 and sizes on the whole account when a held instrument has no row (LUC-176),
# and a broker with capacity, funding and a stop, target or breakeven has bit 13 of its flag word, no params: the rest
# of an exit part-filled at the open pays the bar's funding (LUC-178). Such a program is IR 27 by `save()` and
# `to_text()` alike, whatever else it has; every other program keeps its version and its text.
CORRECTED_IR_VERSION = 27
# IR 28 adds cash dividends in the broker (design 0020, phase 4): bit 4 of the `broker` and `portfolio` lines' flag
# word, no params and one arg (the bar's `_cash`, the dividend per share on its ex-date's bar). Such a program is IR 28
# by `save()` and `to_text()` alike, whatever else it has; every other program keeps its version and its text. (Design
# 0022 had given the bit IR 18's slot, but released engines read IR 18 without it.) The number is provisional: the feature takes the next free one when it
# merges. Here and `ir::MAX_VERSION` in Rust are the only places that set it (that comment lists the files to rename).
DIVIDENDS_IR_VERSION = 28
# IR 29 adds brokers with sizing (design 0036, phase 3): bit 14 of the flag word,
# two params (whether the size is a series, whether the quantity is fixed at the decision), two args (the size, the
# lot) and four outputs (`entry_size`, `size_invalid`, `size_zero`, `cash_short`). Such a program is IR 29 by `save()`
# and `to_text()` alike, whatever else it has; every other program keeps its version and its text.
SIZING_IR_VERSION = 29
# IR 30 adds the trade state (design 0036, phase 4): the `trade` op, whose args are those its broker reads during the
# bar's fills (`engine_py.broker_fill_args`) and whose 17 outputs are the trade at the bar's close
# (`engine_py.TRADE_FIELDS`), and bit 15 of the broker's flag word: no params, no outputs, one last arg, the `trade`
# node. A program has at most one, read by exactly one broker. Such a program is IR 30 by `save()` and `to_text()`
# alike, whatever else it has; every other program keeps its version and its text.
TRADE_IR_VERSION = 30
# IR 31 adds brokers with scaling (design 0036, phase 5): bit 16 of the flag word, five params (the most entries of a
# position, whether the exit arg is a fraction, the number of target legs, the second and third leg's level modes),
# four args (the first and second leg's fractions, the second and third leg's levels) and the outputs of
# `engine_py.scaling_output_names`. Such a program is IR 31 by `save()` and `to_text()` alike, whatever else it has;
# every other program keeps its version and its text.
SCALING_IR_VERSION = 31
# IR 32 adds the cross-sectional research operators (design 0024): `cs_quantile`, `cs_std`, `cs_winsorize` and
# `cs_bucket`, each with the three args of every cs op, and `cs_reg`, a regression across instruments. A program with
# one is IR 32 by `save()` and `to_text()` alike, whatever else it has; every other program keeps its version and its
# text (`min_count=` compiles to older ops).
CS_RESEARCH_IR_VERSION = 32
# IR 33 adds design 0026's stresses to the broker's flag word: bit 5, the worst fill (no params, args or outputs; a
# program with it runs but is never saved), and bit 6, the delay (one param, its bars from 1 to 64; no args or
# outputs). Such a program is IR 33 by `save()` and `to_text()` alike, whatever else it has; every other program keeps
# its version and its text.
STRESSED_IR_VERSION = 33
_TICK_PARAMS = {"imul", "t2p", "p2t"}

# `scan` takes any number of args (its captures) and is followed by k-1 `slot`
# nodes, one per extra state variable; see `Body` and `IR.to_text`. Other ops
# with several outputs are listed in MULTI_OUT and are followed by slots too.
# op -> number of outputs, or a function of the node's params (filled in by weir.orders)
MULTI_OUT: dict = {}
ARITY = {
    "input": 0, "const": 0,
    "neg": 1, "abs": 1, "sign": 1, "log": 1, "exp": 1, "sqrt": 1, "not": 1, "isnan": 1, "pow": 1,
    "add": 2, "sub": 2, "mul": 2, "div": 2, "min2": 2, "max2": 2,
    "gt": 2, "ge": 2, "lt": 2, "le": 2, "eq": 2, "ne": 2, "and": 2, "or": 2,
    "where": 3,
    "lag": 1, "rsum": 1, "rmean": 1, "rvar": 1, "rstd": 1, "rmin": 1, "rmax": 1, "ema": 1,
    "cumsum": 1, "cummax": 1, "cummin": 1, "expmean": 1, "expstd": 1, "ffill": 1,
    "iadd": 2, "isub": 2, "imul": 1, "icumsum": 1, "irsum": 1, "t2p": 1, "p2t": 1,
    "barssince": 1, "rcount": 1,
    # time windows (#3): (value, timestamp), the window in microseconds as the parameter
    "trsum": 2, "trmean": 2, "trvar": 2, "trstd": 2, "trmin": 2, "trmax": 2, "tema": 2,
    # cross-sectional ops (design 0004): (value, by, among); an empty by / among slot is a constant NaN
    "cs_rank": 3, "cs_mean": 3, "cs_demean": 3, "cs_zscore": 3, "cs_count": 3, "cs_top": 3, "cs_bottom": 3,
    "cs_sum": 3,
    # design 0024 (IR 32; see `expr.CS_0024`), params: (q, interpolation), (ddof), (lower, upper), (k)
    "cs_quantile": 3, "cs_std": 3, "cs_winsorize": 3, "cs_bucket": 3,
    # and the regression, (y, by, among, absorb, x1 .. xp), params (kind, exposure, p, min): 4 + p args
    "cs_reg": None,
    # a panel strategy's account total (design 0004, phase 5): (x, -, -), params (n_sleeves, sleeve); IR 8
    "cs_account": 3,
    # a higher timeframe's accessor (design 0018): (x, t), params (kind, mode, period, origin, bar, table)
    "tf": 2,
    # design 0019 (IR 14; see `expr.ROLLING_0019`): order statistics (x [, t]), co-moments and regression
    # (y, x [, t]; x a constant NaN without `x=`), mean deviation, weighted sums
    "rord": 1, "trord": 2, "rco": 2, "trco": 3, "rmdev": 1, "rwsum": 1,
    # design 0023: a bar-clock read of an event input, params (input, kind, event-program node, n, mode); and,
    # in an event program, the per-period state (x, period), params (n, first 0 / latest 1)
    "ev": 0, "evper": 2,
    # design 0040 (IR 20; see `expr.OPERATORS_0040`): the remainder, rounding (params: decimals), the running
    # product, skew and kurtosis (params: n, kind), bars since the window's high or low (params: n, is_max), and
    # `valuewhen` (cond, x; params: occurrence)
    "mod": 2, "floor": 1, "ceil": 1, "round": 1, "cumprod": 1, "rmom": 1, "rargext": 1, "valuewhen": 2,
}
CS_OPS = {op for op in ARITY if op.startswith("cs_")}
STATELESS = {"neg", "abs", "sign", "log", "exp", "sqrt", "not", "isnan", "pow", "add", "sub", "mul", "div",
             "min2", "max2", "gt", "ge", "lt", "le", "eq", "ne", "and", "or", "where",
             "mod", "floor", "ceil", "round"}
# floats of live state each stateful op keeps
_STATE = {"lag": lambda p: p[0], "rsum": lambda p: p[0] + 6, "rmean": lambda p: p[0] + 6,
          "rvar": lambda p: p[0] + 8, "rstd": lambda p: p[0] + 8, "rmin": lambda p: 2 * p[0] + 3,
          "rmax": lambda p: 2 * p[0] + 3, "ema": lambda p: 3, "cumsum": lambda p: 2, "cummax": lambda p: 1,
          "cummin": lambda p: 1, "expmean": lambda p: 3, "expstd": lambda p: 3, "ffill": lambda p: 1,
          "barssince": lambda p: 2, "rcount": lambda p: p[0] + 4,
          "icumsum": lambda p: 1, "irsum": lambda p: p[0] + 2, "cs_account": lambda p: 1,
          # time windows: the fixed part only; they also keep 2 floats per tick inside the window
          "trsum": lambda p: 6, "trmean": lambda p: 6, "trvar": lambda p: 7, "trstd": lambda p: 7,
          "trmin": lambda p: 1, "trmax": lambda p: 1, "tema": lambda p: 4,
          # bucket bounds, accumulators (with compensation), count, flags, the completed value with its bounds
          "tf": lambda p: 16,
          # design 0019: a ring and the sorted window; a ring of pairs, counters, pivots and moments; a ring;
          # a ring and the weights. Time windows: the fixed part only, like the others above.
          "rord": lambda p: 2 * p[1] + 3, "rco": lambda p: 2 * p[1] + 13, "rmdev": lambda p: p[0] + 2,
          "rwsum": lambda p: 2 * p[0] + 2, "trord": lambda p: 1, "trco": lambda p: 11,
          # design 0023: a ring of n + 1 periods, each (period, first, latest), and its length
          "evper": lambda p: 3 * (p[0] + 1) + 1,
          # design 0040: the product and its flag; a ring, as `rmdev`; a deque, as `rmax`; a ring of captures
          "cumprod": lambda p: 2, "rmom": lambda p: p[0] + 2, "rargext": lambda p: 2 * p[0] + 3,
          "valuewhen": lambda p: p[0] + 3}
TIME_WINDOWS = {"trsum", "trmean", "trvar", "trstd", "trmin", "trmax", "trord", "trco"}
# the portfolio broker (design 0015): a cross-lane node with per-lane outputs and one shared account; IR 9
PORTFOLIO_OP = "portfolio"


@dataclass(frozen=True)
class Body:
    """The loop body of a ``scan``: a nested program run once per tick.

    Its inputs are the previous state (``input 0`` .. ``input k-1``) followed by
    the scan's captures (``input k`` ..); ``outputs`` are the new state."""
    n_state: int
    n_inputs: int
    nodes: tuple
    outputs: tuple


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple
    params: tuple
    ty: Type
    body: Body | None = None
    # A stateful node on a higher timeframe (design 0018, D7) steps only on
    # rows where this node (a `tf ... closed` node before it) is true, and
    # holds its output in between.
    gate: int | None = None

    @property
    def n_out(self) -> int:
        """How many values this node produces per tick. A node with k > 1
        outputs is followed by k-1 ``slot`` nodes holding outputs 1..k-1;
        the engines write all k in one step."""
        if self.op == "scan":
            return self.body.n_state
        k = MULTI_OUT.get(self.op, 1)
        return k(self.params) if callable(k) else k


def _state_floats(nodes) -> int:
    total = 0
    for n in nodes:
        if n.op == "scan":
            total += n.body.n_inputs + _state_floats(n.body.nodes)
        elif n.op in _STATE:
            total += int(_STATE[n.op](n.params))
        if n.gate is not None:
            total += n.n_out  # the held output
    return total


def _walk(nodes):
    for n in nodes:
        yield n
        if n.body is not None:
            yield from _walk(n.body.nodes)


def _emit(nodes, lines: list, indent: str, tables=None) -> None:
    for n in nodes:
        params = n.params
        if n.op == "tf" and params[5] >= 0.0:  # the process's table id -> the file's (design 0018, §5.2)
            params = params[:5] + (float(tables[int(params[5])]),)
        if n.op == "broker" and engine_py.broker_cost_series(params):  # a timetable's id -> the file's (0039)
            at = engine_py.broker_blocks(params)[engine_py.FLAG_COST_SERIES][0] + 3
            params = tuple(float(tables[("timetable", int(x))]) if (i - at) % 2 == 0 and at <= i < at + 8
                           and x >= 0.0 else x for i, x in enumerate(params))
        if n.op == "broker" and engine_py.broker_account(params):  # design 0037: its calendar table, likewise
            at = engine_py.broker_blocks(params)[engine_py.FLAG_ACCOUNT][0] + 1
            params = params[:at] + (float(tables[int(params[at])]),) + params[at + 1:]
        if n.op == "ev" and int(params[1]) == events.ADJUST:
            # design 0020, IR 18: a read of the adjust kernel is its own op, `adjust <input> <channel>`
            parts = ["adjust", "0", "2", repr(params[0]), repr(params[3])]
        else:
            parts = [n.op, str(len(n.args)), *map(str, n.args), str(len(params)), *map(repr, params)]
        if n.gate is not None:
            parts += ["on", str(n.gate)]
        lines.append(indent + " ".join(parts))
        if n.body is not None:
            lines.append(indent + "{")
            _emit(n.body.nodes, lines, indent + "  ")
            lines.append(indent + "  " + " ".join(["yield", str(len(n.body.outputs)), *map(str, n.body.outputs)]))
            lines.append(indent + "}")


def _event_lines(k, spec, tables, times=1) -> list:
    """An event input's declaration and its event program (design 0023, §5.2). A signal with several ``Time``
    inputs names the one the input joins (``t <input>``); with one, it is implied (phase 2's lines)."""
    d = spec.decl
    bar = f"session calendar {tables[d.table.id]}" if d.session else repr(float(d.bar))
    lines = [f"event {k} {d.name} scope {d.scope} bar {bar} delay {float(d.delay)!r} period {int(d.period)} "
             f"revision {int(d.revision)} fields {len(d.fields)}" + (f" t {d.t_input}" if times > 1 else "")]
    for j, (name, ty) in enumerate(d.fields):
        line = f"field {k} {j} {name} {_unit_token(ty)}"
        if ty.is_time:
            line += " time"
        if ty.tick is not None:
            line += f" tick={ty.tick.numerator}/{ty.tick.denominator}"
        lines.append(line)
    lines.append(f"evprog {k} {len(spec.nodes)}")
    _emit(spec.nodes, lines, "  ", tables)
    return lines


@dataclass
class IR:
    """The program a signal compiles to (``signal.ir``). Only ``to_text()`` is public; everything else here is
    private."""
    inputs: list   # [(name, Type)]: the signal's inputs, then one per derived calendar column
    nodes: list    # [Node], topologically sorted
    outputs: list  # node indices, one per signal output
    # Calendar fields (#3), fed to the engines as extra input columns after the
    # signal's own: [(field, tz, index of the timestamp input)]
    derived: list = field(default_factory=list)
    # Source location of the first `cs_*` op, if any
    cs_loc: Loc | None = None
    # Source location of the first timeframe accessor, if any (design 0018)
    tf_loc: Loc | None = None
    # Source location of the first operator of design 0019, if any
    rolling_loc: Loc | None = None
    # The `weir.ta` functions the program was built from, "name (convention)" (design 0019, D10)
    ta: list = field(default_factory=list)
    # The event inputs (design 0023): an `EventSpec` per input, in declaration order; the main program reads
    # them through `ev` nodes
    events: list = field(default_factory=list)
    # Design 0038, phase 1: the futures chain the program trades (a `weir.futures.Futures`), or None. Its chain
    # stage runs before the program, on the Python engine only until phase 3 writes it into the IR.
    futures: object = field(default=None, compare=False, repr=False)
    # Design 0024, D9: outputs after the signal's own that a backtest and a live panel read, count (W0921) and drop,
    # and what each check of a cross-sectional op reads among them (a `ShortGroups`)
    hidden: int = 0
    cs_checks: list = field(default_factory=list)
    cs_name: str | None = None  # the first cross-sectional function the signal calls, as written (W0938)

    @property
    def output(self) -> int:
        """The output of a single-output signal."""
        if self.n_outputs != 1:
            raise ValueError("this signal has several outputs; use `outputs`")
        return self.outputs[0]

    @property
    def n_outputs(self) -> int:
        """How many outputs the signal has: ``outputs`` without the hidden ones after them (design 0024, D9)."""
        return len(self.outputs) - self.hidden

    def output_labels(self, names) -> list:
        """A name per output: ``names`` for the signal's own, then the hidden ones'."""
        return [*names, *(f"_cs_check{j}" for j in range(self.hidden))]

    @cached_property
    def adjusted(self) -> bool:
        """Whether the program reads the adjust kernel (design 0020): an IR 18 feature (phase 2)."""
        from .events import ADJUST
        return any(n.op == "ev" and int(n.params[1]) == ADJUST for n in self.nodes)

    @cached_property
    def gaps(self) -> bool:
        """Whether the `actions` input has a `gap` field, for back-adjusted prices (design 0020, phase 5): IR 28."""
        return any(spec.decl.gaps for spec in self.events)

    @property
    def takes_actions(self) -> bool:
        """Whether the program has an actions table, which only IR 18 or later can declare: also when nothing reads it, because
        the result of ``adjusted()`` isn't used."""
        return self.adjusted or any(s.decl.actions for s in self.events)

    def to_text(self, table=None) -> str:
        """Serialised form read by the Rust engine. One node per line:
        ``<op> <nargs> <args...> <nparams> <params...>``. A ``scan`` line is
        followed by its body in braces, ending with ``yield <k> <outputs...>``.
        The last line is ``output <i>``, or ``outputs <k> <i...>`` for a
        signal with several outputs. A panel program (one with ``cs_*`` ops,
        design 0004) is IR 6 and has a ``lanes 1`` line after ``inputs``.
        A panel strategy's account total makes it IR 8, a portfolio IR 9, and
        a broker with two exit slots (design 0016) IR 10, all with declaration
        lines; a portfolio on a tick grid is IR 11, and a program with a
        timeframe (design 0018) IR 12 (IR 13 if it reads ``fresh``). A program
        with an operator of design 0019 (``rolling_median``, ``rolling_corr``,
        ...) is IR 14, one with a capacity broker (design 0021) IR 15, one
        with margin or financing (design 0022) IR 16, one with stop entries,
        expiry or cancel (design 0036) IR 19, one with an operator of design
        0040 (``%``, ``round``, ``valuewhen``, ...) IR 20, one with percent
        costs (design 0039) IR 21, one with trade management (design 0036,
        phase 2) IR 22, one with costs as series or timetables (design 0039,
        phase 2) IR 23, one with adjusted prices (design 0020) or a broker
        across splits (its phase 3) IR 18 and one
        with an event input (design 0023) IR 17 (each unless it has a feature
        of IR 19 to 23), each with declaration lines, whatever else it has.
        A strategy with account rules (design 0037, phase 2) is IR 25,
        whatever else it has, and a program that trades a futures chain
        (design 0038, phase 3) IR 26, with its ``chain`` section: its rule,
        the calendar table it reads and ``table`` (``(names, last_trade,
        first_notice)``; the program's own table,
        ``weir.futures.program_table``, by default). A portfolio with
        ``absent="hold"`` (LUC-176) and a strategy with capacity, funding and
        a stop, target or breakeven (LUC-178) are IR 27, whatever else they
        have. A strategy with a size series, ``size_at="decision"`` or
        ``lot=`` (design 0036, phase 3) is IR 29, and one whose rules read
        their ``Trade`` (its phase 4) IR 30. One that adds to a position or
        closes it in parts (its phase 5) is IR 31. A broker or portfolio paid
        cash dividends (design 0020, phase 4) and a program with back-adjusted
        prices (its phase 5) are IR 28. A program with a cross-sectional
        operator of design 0024 (``cs_bucket``, ``cs_winsorize``, ...) is
        IR 32. A strategy whose orders are delayed or fill at the worst price
        (design 0026's stresses) is IR 33. Each has the newest of what it uses."""
        if self.stressed:  # design 0026
            lines = [f"weir-ir {STRESSED_IR_VERSION}", *self.declarations()]
        elif self.cs_research:  # design 0024
            lines = [f"weir-ir {CS_RESEARCH_IR_VERSION}", *self.declarations()]
        elif self.scaling:
            lines = [f"weir-ir {SCALING_IR_VERSION}", *self.declarations()]
        elif self.trade_state:
            lines = [f"weir-ir {TRADE_IR_VERSION}", *self.declarations()]
        elif self.sizing:
            lines = [f"weir-ir {SIZING_IR_VERSION}", *self.declarations()]
        elif self.dividends or self.gaps:  # design 0020, phases 4 and 5
            lines = [f"weir-ir {DIVIDENDS_IR_VERSION}", *self.declarations()]
        elif self.corrected:  # LUC-176, LUC-178
            lines = [f"weir-ir {CORRECTED_IR_VERSION}", *self.declarations()]
        elif self.futures is not None:  # design 0038, phase 3: a futures program is IR 26, whatever else it has
            lines = [f"weir-ir {FUTURES_IR_VERSION}", *self.declarations()]
        elif self.account_rules:
            lines = [f"weir-ir {ACCOUNT_RULES_IR_VERSION}", *self.declarations()]
        elif self.cost_series:
            lines = [f"weir-ir {COST_SERIES_IR_VERSION}", *self.declarations()]
        elif self.management:
            lines = [f"weir-ir {MANAGEMENT_IR_VERSION}", *self.declarations()]
        elif self.percent_costs:
            lines = [f"weir-ir {PERCENT_COSTS_IR_VERSION}", *self.declarations()]
        elif self.operators_0040:
            lines = [f"weir-ir {OPERATORS_IR_VERSION}", *self.declarations()]
        elif self.entry_orders:
            lines = [f"weir-ir {ENTRY_ORDERS_IR_VERSION}", *self.declarations()]
        elif self.takes_actions or self.splits:
            lines = [f"weir-ir {ADJUSTED_IR_VERSION}", *self.declarations()]
        elif self.events:
            lines = [f"weir-ir {EVENTS_IR_VERSION}", *self.declarations()]
        elif self.margin:
            lines = [f"weir-ir {MARGIN_IR_VERSION}", *self.declarations()]
        elif self.capacity:
            lines = [f"weir-ir {CAPACITY_IR_VERSION}", *self.declarations()]
        elif self.rolling_0019:
            lines = [f"weir-ir {ROLLING_IR_VERSION}", *self.declarations()]
        elif self.timeframes:
            lines = [f"weir-ir {self.timeframes_version}", *self.declarations()]
        elif self.ticked_portfolio:
            lines = [f"weir-ir {TICKED_PORTFOLIO_IR_VERSION}", *self.declarations()]
        elif self.two_exits:
            lines = [f"weir-ir {TWO_EXITS_IR_VERSION}", *self.declarations()]
        elif self.portfolio:
            lines = [f"weir-ir {PORTFOLIO_IR_VERSION}", *self.declarations()]
        elif self.account:
            lines = [f"weir-ir {ACCOUNT_IR_VERSION}", *self.declarations()]
        elif self.derived_identity:
            # calendar fields: declare the inputs, so that each field's identity (field, time zone or calendar, as
            # its input's name) is in the text and the fingerprint. Without it, programs differing only in which
            # field they read, or its `tz=` or `calendar=`, were one program to snapshots and sweeps (LUC-115).
            # `save()` writes IR 24 with these same lines (LUC-119), so the saved file's fingerprint is this text's
            lines = [f"weir-ir {SAVED_IR_VERSION}", *self.declarations()]
        else:
            return self.legacy_text()
        return "\n".join(lines + self.node_lines(table)) + "\n"

    @property
    def derived_identity(self) -> bool:
        """Whether the text names the calendar fields: whenever there is one. 0.6.0's text named none, so two
        programs reading different fields (`hour(t)` and `minute(t)`, or one field in two time zones) were one
        program to snapshots and sweeps (LUC-115)."""
        return bool(self.derived)

    def legacy_text(self) -> str:
        """The text 0.6.0's ``to_text()`` gave a program without declaration lines (IR 4 to 6): the same
        node lines, under the plain header, the calendar fields unnamed."""
        version = IR_VERSION if self.lanes else 5 if self.ticked else 4
        return "\n".join([f"weir-ir {version}"] + self.node_lines()) + "\n"

    def legacy_fingerprint(self) -> int | None:
        """0.6.0's fingerprint of a program that now names its calendar fields, else None (LUC-115). Only
        to explain a refusal: 0.6.0's text didn't say which fields a program read, so a snapshot with this
        fingerprint may be of another program (one reading `minute(t)` for this one's `hour(t)`) and is never
        loaded."""
        if self.events or not self.derived_identity or self.to_text().split("\n", 1)[0] != f"weir-ir {SAVED_IR_VERSION}":
            return None
        from .snapshot import fingerprint
        return fingerprint(self.legacy_text())

    def node_lines(self, table=None) -> list:
        """The lines from ``inputs`` to the output line. A program with a
        timeframe has its calendar tables before ``nodes``, numbered in order of
        first use, and a `tf` node names its table by that number. A program
        with an event input (design 0023) has §5.2's ``event``, ``field`` and
        ``evprog`` lines before ``nodes`` (a session bar names its table
        after ``calendar``)."""
        lines = [f"inputs {len(self.inputs)}"]
        if self.lanes:
            lines.append("lanes 1")
        tables = {}
        if self.timeframes:
            for n in self.nodes:
                if n.op == "tf" and n.params[5] >= 0.0 and int(n.params[5]) not in tables:
                    tables[int(n.params[5])] = len(tables)
        for spec in self.events:
            if spec.decl.session and spec.decl.table.id not in tables:
                tables[spec.decl.table.id] = len(tables)
        if self.futures is not None:  # design 0038, phase 3: the chain stage reads its calendar's sessions
            from .futures import calendar_table
            gid = calendar_table(self.futures).id
            if gid not in tables:
                tables[gid] = len(tables)
        for n in self.nodes:  # design 0037: a broker's account rules read a calendar table too
            if n.op == "broker" and engine_py.broker_account(n.params):
                gid = int(n.params[engine_py.broker_blocks(n.params)[engine_py.FLAG_ACCOUNT][0] + 1])
                if gid not in tables:
                    tables[gid] = len(tables)
        if tables:
            from .calendars import get_table
            for gid, local in tables.items():
                lines += get_table(gid).encoding().lines(local)
        for k, tt in enumerate(self.timetables):  # design 0039, §3.4: after the calendar tables
            lines += tt.lines(k)
            tables[("timetable", tt.id)] = k
        flats = []  # design 0037, D13: the flat-by tables of `flat_by="HH:MM"`, after the timetables
        for n in self.nodes:
            if n.op == "broker" and engine_py.broker_account(n.params):
                at = engine_py.broker_blocks(n.params)[engine_py.FLAG_ACCOUNT][0]
                if float(n.params[at + 2]) == 1.0:
                    key = (int(n.params[at + 1]), float(n.params[at + 3]))
                    if key not in flats:
                        flats.append(key)
        if flats:
            from .calendars import flat_lines, get_table
            for k, (gid, tod) in enumerate(flats):
                lines += flat_lines(get_table(gid), tod, tables[gid], k)
        if self.futures is not None:  # design 0038, phase 3: the chain section, after the flat-by tables
            from . import futures as wf
            names, last, first = wf.table_arrays(wf.program_table(self.futures) if table is None else table)
            lines += wf.chain_lines(self.futures, names, last, first, tables[wf.calendar_table(self.futures).id])
        times = sum(ty.is_time for _, ty in self.inputs)
        for k, spec in enumerate(self.events):
            lines += _event_lines(k, spec, tables, times)
        lines.append(f"nodes {len(self.nodes)}")
        _emit(self.nodes, lines, "", tables)
        if len(self.outputs) == 1:
            lines.append(f"output {self.outputs[0]}")
        else:
            lines.append(" ".join(["outputs", str(len(self.outputs)), *map(str, self.outputs)]))
        return lines

    def declarations(self, names=None) -> list:
        """IR 7's declaration lines for these inputs and outputs (``names``:
        the output names, else ``out0``, ``out1``, ...)."""
        lines = []
        for i, (name, ty) in enumerate(self.inputs):
            line = f"input {i} {'_'.join(name.split())} {_unit_token(ty)}"  # a calendar field's name has spaces
            if ty.is_time:
                line += " time"
            if ty.tick is not None:
                line += f" tick={ty.tick.numerator}/{ty.tick.denominator}"
            lines.append(line)
        names = names or self.output_labels(f"out{j}" for j in range(self.n_outputs))
        return lines + [f"output {j} {n} {_unit_token(self.nodes[o].ty)}"
                        for j, (n, o) in enumerate(zip(names, self.outputs))]

    @cached_property
    def account(self) -> bool:
        """Whether the program has a panel strategy's account total (IR 8)."""
        return any(n.op == "cs_account" for n in self.walk())

    @cached_property
    def lanes(self) -> bool:
        """Whether this is a panel program: it compares instruments with ``cs_*``
        ops, or trades them from one account (a ``portfolio``, design 0015)."""
        return any(n.op in CS_OPS or n.op == PORTFOLIO_OP for n in self.walk())

    @cached_property
    def portfolio(self) -> bool:
        """Whether the program has a portfolio node (design 0015; IR 9)."""
        return any(n.op == PORTFOLIO_OP for n in self.walk())

    @cached_property
    def ticked_portfolio(self) -> bool:
        """Whether the program has a portfolio on a tick grid (design 0015, phase 3; IR 11)."""
        return any(n.op == PORTFOLIO_OP and len(n.params) > 13 for n in self.walk())

    @cached_property
    def lots(self) -> bool:
        """Whether a portfolio rounds to lots (design 0015, D8): its lot slot isn't the constant NaN."""
        nodes = self.nodes
        return any(n.op == PORTFOLIO_OP and not (nodes[n.args[5]].op == "const" and math.isnan(nodes[n.args[5]].params[0]))
                   for n in nodes)

    @cached_property
    def counts_overflow(self) -> bool:
        """Whether a run counts fixed-point overflows (and warns): a ticked program, or one whose
        portfolio rounds to lots, which counts a lot it can't apply there (design 0015, §14)."""
        return self.ticked or self.lots

    @cached_property
    def timeframes(self) -> bool:
        """Whether the program has a higher timeframe (design 0018; IR 12)."""
        return any(n.op == "tf" for n in self.walk())

    @cached_property
    def timeframes_version(self) -> int:
        """IR 13 for a program that reads ``fresh`` (`tf` kind 7), IR 12 for every other timeframe program."""
        fresh = any(n.op == "tf" and n.params[0] == 7.0 for n in self.walk())
        return FRESH_IR_VERSION if fresh else TIMEFRAMES_IR_VERSION

    @cached_property
    def rolling_0019(self) -> bool:
        """Whether the program uses an operator of design 0019 (rolling order statistics, co-moments and
        regression, `rolling_meandev`, `rolling_weighted`; IR 14)."""
        return any(n.op in ROLLING_0019 for n in self.walk())

    @cached_property
    def cs_research(self) -> bool:
        """Whether the program uses an operator of design 0024 (`cs_quantile`, `cs_std`, `cs_winsorize`,
        `cs_bucket`, `cs_reg`; IR 32)."""
        return any(n.op in CS_0024 for n in self.walk())

    @cached_property
    def operators_0040(self) -> bool:
        """Whether the program uses an operator of design 0040 that has a kernel of its own (`%`, `floor`, `ceil`,
        `round`, `cumprod`, `rolling_skew`, `rolling_kurt`, `bars_since_highest`, `bars_since_lowest`,
        `valuewhen`; IR 20)."""
        return any(n.op in OPERATORS_0040 for n in self.walk())

    @cached_property
    def capacity(self) -> bool:
        """Whether the program has a capacity broker (design 0021; IR 15)."""
        return any(n.op == "broker" and engine_py.broker_capacity(n.params) for n in self.walk())

    @cached_property
    def margin(self) -> bool:
        """Whether the program has a broker with margin or financing (design 0022; IR 16)."""
        return any(n.op == "broker" and (engine_py.broker_margin(n.params) or engine_py.broker_financing(n.params))
                   for n in self.walk())

    @cached_property
    def splits(self) -> bool:
        """Whether the program has a broker or portfolio that rescales across splits (design 0020, phase 3: flag
        bit 1; IR 18)."""
        return any((n.op == "broker" and engine_py.broker_split(n.params))
                   or (n.op == "portfolio" and engine_py.portfolio_split(n.params)) for n in self.walk())

    @cached_property
    def dividends(self) -> bool:
        """Whether the program has a broker or portfolio paid cash dividends (design 0020, phase 4: flag bit 4; IR
        28)."""
        return any((n.op == "broker" and engine_py.broker_dividends(n.params))
                   or (n.op == "portfolio" and engine_py.portfolio_dividends(n.params)) for n in self.walk())

    @property
    def keeps_splits_memo(self) -> bool:
        """Whether its snapshots end with the splits memo, which live derives `_split` and `_cash` from."""
        return self.splits or self.dividends

    @cached_property
    def entry_orders(self) -> bool:
        """Whether the program has a broker with stop entries, expiry or cancel (design 0036; IR 19)."""
        return any(n.op == "broker" and engine_py.broker_entry_orders(n.params) for n in self.walk())

    @cached_property
    def cost_series(self) -> bool:
        """Whether the program has a broker with costs as series or timetables (design 0039, phase 2; IR 23)."""
        return any(n.op == "broker" and engine_py.broker_cost_series(n.params) for n in self.walk())

    @cached_property
    def timetables(self) -> list:
        """The cost timetables its brokers read (design 0039, §3.4), in order of first use."""
        from .calendars import get_timetable
        out = []
        for n in self.walk():
            if n.op == "broker" and engine_py.broker_cost_series(n.params):
                for k, tid in engine_py.series_kinds(n.params):
                    if k == engine_py.SERIES_TIMETABLE and get_timetable(tid) not in out:
                        out.append(get_timetable(tid))
        return out

    @cached_property
    def percent_costs(self) -> bool:
        """Whether the program has a broker with percent slippage or half spread (design 0039; IR 21)."""
        return any(n.op == "broker" and engine_py.broker_percent_costs(n.params) for n in self.walk())

    @cached_property
    def management(self) -> bool:
        """Whether the program has a broker with trade management (design 0036, phase 2; IR 22)."""
        return any(n.op == "broker" and engine_py.broker_management(n.params) for n in self.walk())

    @cached_property
    def account_rules(self) -> bool:
        """Whether the program has a broker with account rules (design 0037; IR 25 since its phase 2)."""
        return any(n.op == "broker" and engine_py.broker_account(n.params) for n in self.walk())

    @cached_property
    def stressed(self) -> bool:
        """Whether the program has a broker with a delay or the worst fill (design 0026, phase 2; IR 33)."""
        return any(n.op == "broker" and (engine_py.broker_delay(n.params) or engine_py.broker_worst_fill(n.params))
                   for n in self.walk())

    @cached_property
    def sizing(self) -> bool:
        """Whether the program has a broker with design 0036's sizing block (phase 3; IR 29)."""
        return any(n.op == "broker" and engine_py.broker_sizing(n.params) for n in self.walk())

    @cached_property
    def scaling(self) -> bool:
        """Whether the program has a broker with design 0036's scaling block (phase 5; IR 31)."""
        return any(n.op == "broker" and engine_py.broker_scaling(n.params) for n in self.walk())

    @cached_property
    def trade_state(self) -> bool:
        """Whether the program's rules read their trade: a ``trade`` node (design 0036, phase 4; IR 30)."""
        return any(n.op == engine_py.TRADE for n in self.nodes)

    @cached_property
    def corrected(self) -> bool:
        """Whether the program carries one of IR 27's marks: a portfolio that sizes on the whole account (LUC-176), or
        a broker whose part-filled exits leave the rest paying funding (LUC-178)."""
        return any((n.op == "portfolio" and n.params[12] == engine_py.HOLD_WHOLE)
                   or (n.op == "broker" and engine_py.broker_rest_funding(n.params)) for n in self.walk())

    @cached_property
    def two_exits(self) -> bool:
        """Whether the program has a broker with two exit slots (design 0016; IR 10)."""
        return any(n.op == "broker" and engine_py.broker_two_exits(n.params) for n in self.walk())

    @cached_property
    def ticked(self) -> bool:
        return (any(ty.tick is not None for _, ty in self.inputs)
                or any(n.ty.tick is not None or n.op in _TICK_PARAMS for n in self.walk()))

    @property
    def state_floats(self) -> int:
        """Floats of live state, not counting what time windows hold (see `time_windows`)."""
        return _state_floats(self.nodes)

    @property
    def time_windows(self) -> int:
        """How many time windows the program has: each also holds 2 floats per tick inside it."""
        return sum(n.op in TIME_WINDOWS for n in self.walk())

    def walk(self):
        """Every node, including those inside scan bodies and event programs."""
        yield from _walk(self.nodes)
        for spec in self.events:
            yield from _walk(spec.nodes)

    @property
    def restated(self) -> bool:
        """Whether an output is computed from a `vintage="restated"` event table (design 0023, D6)."""
        return getattr(self, "_restated", False)


def _escaped_state(e: Expr) -> WeirError:
    return WeirError([Diagnostic(
        "W0305", "the state of a `scan` is used outside its step function", e.loc, "state used here",
        ["use the value `scan` returns instead; the state placeholder only exists inside the step"])])


def _minus_zeros(params, body=None) -> tuple:
    """Where ``params`` and the constants and params of a ``scan`` body are ``-0.0``: empty when none is.
    ``-0.0 == 0.0`` in Python, but ``1 / x`` tells them apart, so nodes that differ in one are two nodes (LUC-188)."""
    own = tuple(i for i, p in enumerate(params) if isinstance(p, float) and p == 0.0 and math.copysign(1.0, p) < 0.0)
    inner = () if body is None else tuple((i, z) for i, n in enumerate(body.nodes)
                                          if (z := _minus_zeros(n.params, n.body)))
    return (own, inner) if own or inner else ()


class _Lowerer:
    """Topological sort with common-subexpression elimination and constant folding."""

    def __init__(self, n_inputs: int = 0, derived: list | None = None, events=None, event_input=None):
        # design 0023: the main program's lowerer splits off each event input's program (`events`: the
        # declarations, by input); an event program's lowerer (`event_input`: (k, number of fields)) turns the
        # event sources into its inputs
        self.events = events
        self.subs: dict = {}
        self.event_input = event_input
        self.nodes: list[Node] = []
        self.memo: dict[int, int] = {}
        self.missing: dict[int, bool] = {}
        self.cse: dict[tuple, int] = {}
        self.n_inputs = n_inputs
        self.derived = derived if derived is not None else []
        self.cs_loc = None
        self.tf_loc = None
        self.rolling_loc = None

    def intern(self, op, args, params, ty, body=None, gate=None) -> int:
        nodes = self.nodes
        key = (op, args, params, body, gate, _minus_zeros(params, body))
        if ty.tick is not None:
            key += (ty.tick,)
        if key in self.cse:
            return self.cse[key]
        if op in STATELESS and args and all(nodes[a].op == "const" for a in args):
            fn = engine_py._node_fn(op, params)
            value = fn(*[nodes[a].params[0] for a in args])
            return self.intern("const", (), (value,), ty)
        nodes.append(Node(op, args, params, ty, body, gate))
        self.cse[key] = len(nodes) - 1
        return len(nodes) - 1

    def _sub(self, k: int) -> "_Lowerer":
        """The lowerer of event input ``k``'s program (design 0023, §5.1)."""
        if k not in self.subs:
            sub = _Lowerer(event_input=(k, len(self.events[k].fields)))
            sub.rolling_loc = self.rolling_loc
            self.subs[k] = sub
        return self.subs[k]

    def _knows_missing(self, e) -> bool:
        """Whether the stateless operations that make ``e`` from an event clock's held values can turn a missing one
        into an answer: ``isnan`` does (so ``fillna``, ``either`` and ``both``), ``x ** 0``, and a ``where`` whose
        condition is a constant, since it reads only the branch it picks. Without recursion, as ``run``."""
        got, stack = self.missing, [e]
        while stack:
            a = stack[-1]
            if id(a) in got:
                stack.pop()
                continue
            inner = a.args if a.op in STATELESS else ()
            todo = [b for b in inner if id(b) not in got]
            if todo:
                stack.extend(todo)
                continue
            stack.pop()
            got[id(a)] = (a.op == "isnan" or a.op == "pow" and a.params[0] == 0.0
                          or a.op == "where" and not a.args[0].clocks
                          or any(got[id(b)] for b in inner))
        return got[id(e)]

    def _ref(self, a) -> int:
        """The main-program node of ``a``: a value on an event clock is read through a held `ev` node."""
        m = self.memo[id(a)]
        if isinstance(m, _EvRef):
            from .events import HELD
            return self.intern("ev", (), (float(m.k), float(HELD), float(m.node), 0.0, float(m.mode)), m.ty)
        return m

    def run(self, roots) -> list[int]:
        memo = self.memo
        # iterative post-order DFS (deep signals must not hit the recursion limit)
        stack = [(r, False) for r in reversed(roots)]
        while stack:
            e, ready = stack.pop()
            if id(e) in memo:
                continue
            if self.events is not None and not ready:
                from .events import event_clock
                c = event_clock(e)
                # a value on an event clock is a node of that input's event program. One that has an answer for a
                # missing value has it before the first event too, so it is computed on the bars' held values instead
                if c is not None and not self._knows_missing(e):
                    sub = self._sub(c.k)
                    memo[id(e)] = _EvRef(c.k, c.mode, sub.run([e])[0], e.ty)
                    self.rolling_loc = sub.rolling_loc
                    continue
            if self.event_input is not None and e.op in ("evf", "evk", "evp"):
                k, n_fields = self.event_input
                j = int(e.params[1]) if e.op == "evf" else n_fields if e.op == "evk" else n_fields + 1
                memo[id(e)] = self.intern("input", (), (float(j),), e.ty)
                continue
            if not ready:
                stack.append((e, True))
                for a in reversed(() if e.op == "ev" else e.args if e.gate is None else (*e.args, e.gate)):
                    if id(a) not in memo:
                        stack.append((a, False))
                continue
            if e.op == "state":
                raise _escaped_state(e)
            if e.op == "ev":  # a bar-clock read of an event input (design 0023): its value is a param
                node = -1
                if e.args:  # `new_sum(x)`: x once per event, whatever x is
                    sub = self._sub(int(e.params[0]))
                    node = sub.run([e.args[0]])[0]
                    self.rolling_loc = sub.rolling_loc
                memo[id(e)] = self.intern("ev", (), e.params[:2] + (float(node),) + tuple(e.params[3:]), e.ty)
                continue
            args = tuple(self._ref(a) for a in e.args)
            if e.op == "broker":
                params = tuple(float(p) for p in e.params[:15]) + e.params[15:]
            elif e.op == PORTFOLIO_OP:  # a tick's numerator and denominator stay integers (IR 11)
                params = tuple(float(p) for p in e.params[:13]) + e.params[13:]
            else:
                params = e.params if e.op in _TICK_PARAMS else tuple(float(p) for p in e.params)
            if e.op == "const" and math.isnan(params[0]):
                params = (float("nan"),)
            if e.op == "cal":  # a calendar field: an extra input column computed in Python
                fld, tz = CALENDAR_FIELDS[int(params[0])], TIMEZONES[int(params[1])]
                key = (fld, tz, int(e.args[0].params[0]))
                if key not in self.derived:
                    self.derived.append(key)
                memo[id(e)] = self.intern("input", (), (float(self.n_inputs + self.derived.index(key)),), Ratio)
            elif e.op == "scan":
                memo[id(e)] = self.scan(e, args, params, None if e.gate is None else memo[id(e.gate)])
            elif e.op in MULTI_OUT:
                memo[id(e)] = idx = self.intern(e.op, args, params, e.ty)
                self.slots(idx, e.out_types)
            else:
                if e.op in CS_OPS and self.cs_loc is None:
                    self.cs_loc = e.loc
                if e.op == "tf" and self.tf_loc is None:
                    self.tf_loc = e.loc
                if e.op in ROLLING_0019 and self.rolling_loc is None:
                    self.rolling_loc = e.loc
                memo[id(e)] = self.intern(e.op, args, params, e.ty, gate=None if e.gate is None else memo[id(e.gate)])
        return [self._ref(r) for r in roots]

    def scan(self, e, cap_idx, inits, gate=None) -> int:
        # Captures that lowered to the same node share one body input;
        # captures that folded to constants are copied into the body.
        args: list[int] = []
        for i in cap_idx:
            if self.nodes[i].op != "const" and i not in args:
                args.append(i)
        states, step_outputs = e.scan
        k = len(states)
        sub = _Lowerer()
        sub.rolling_loc = self.rolling_loc
        for j, s in enumerate(states):
            sub.memo[id(s)] = sub.intern("input", (), (float(j),), s.ty)
        capture_inputs = {i: sub.intern("input", (), (float(k + m),), self.nodes[i].ty)
                          for m, i in enumerate(args)}
        for c, i in zip(e.args, cap_idx):
            n = self.nodes[i]
            sub.memo[id(c)] = (sub.intern("const", (), n.params, n.ty) if n.op == "const"
                               else capture_inputs[i])
        outputs = tuple(sub.run(list(step_outputs)))
        self.rolling_loc = sub.rolling_loc
        body = Body(k, k + len(args), tuple(sub.nodes), outputs)
        idx = self.intern("scan", tuple(args), inits, e.ty, body, gate)
        self.slots(idx, [s.ty for s in states])
        return idx

    def slots(self, idx: int, types) -> None:
        """Outputs 1..k-1 of a multi-output node sit right after it."""
        for j in range(1, len(types)):
            self.intern("slot", (idx,), (float(j),), types[j])


@dataclass(frozen=True)
class _EvRef:
    """A lowered value on an event clock: node ``node`` of input ``k``'s event program, read with ``mode``."""
    k: int
    mode: int
    node: int
    ty: Type


@dataclass(frozen=True)
class EventSpec:
    """An event input in the IR (design 0023, §5.1): its declaration and its event program, an ordinary program
    over the event rows run once per event. The program's inputs are the fields, then the effective time ``e``,
    then ``period``."""
    decl: object
    nodes: tuple

    @property
    def n_inputs(self) -> int:
        return len(self.decl.fields) + 2


@dataclass(frozen=True)
class ShortGroups:
    """One check of a cross-sectional op (design 0024, D9): ``expr.CsCheck`` with the hidden outputs that hold the
    groups' member count and, for a regression, its status."""
    name: str
    kind: int
    count: int
    bound: tuple
    status: int | None = None


def _cs_checks(roots, checks) -> list:
    """The checks among ``checks`` whose result an output reads (an op the signal computes and drops isn't counted)."""
    if not checks:
        return []
    seen, stack = set(), list(roots)
    while stack:
        e = stack.pop()
        if id(e) not in seen:
            seen.add(id(e))
            stack.extend(e.args)
            if e.gate is not None:
                stack.append(e.gate)
    return [c for c in checks if id(c.result) in seen]


def lower(outputs, n_inputs: int, events=None, checks=()) -> IR:
    """Flatten an expression graph into a topologically sorted IR with
    common-subexpression elimination and constant folding. ``outputs`` is one
    expression or a list of them; shared work between outputs is merged.
    ``events``: the event inputs' declarations (design 0023); values on an
    event clock become nodes of that input's event program. ``checks``: the
    trace's ``expr.CsCheck``s; what they read becomes hidden outputs after the
    others (design 0024, D9)."""
    roots = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    lw = _Lowerer(n_inputs, events=list(events) if events else None)
    outs = lw.run(roots)
    n_own, hidden, found = len(outs), [], []
    called = None  # the first cross-sectional function, as the user wrote it
    for c in _cs_checks(roots, checks):
        if c.kind == CHECK_NAME:
            called = called or c.name
            continue
        nodes = lw.run([c.count] if c.status is None else [c.count, c.status])
        hidden += [n for n in nodes if n not in hidden]
        check = ShortGroups(c.name, c.kind, n_own + hidden.index(nodes[0]), c.bound,
                            None if c.status is None else n_own + hidden.index(nodes[1]))
        if check not in found:  # one call lowered twice, or two calls that say the same
            found.append(check)
    ir = IR([], lw.nodes, outs + hidden, lw.derived, lw.cs_loc, lw.tf_loc, lw.rolling_loc)
    ir.hidden, ir.cs_checks, ir.cs_name = len(hidden), found, called
    if events:
        ir.events = [EventSpec(d, tuple(lw.subs[k].nodes) if k in lw.subs else ()) for k, d in enumerate(events)]
    return ir


# ---------------------------------------------------------------------------
# Source locations for errors about the signature itself
# ---------------------------------------------------------------------------
def _fn_ast(fn):
    try:
        lines, start = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None, 0, 0, None
    first = lines[0]
    indent = len(first) - len(first.lstrip())
    try:
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except SyntaxError:
        return None, 0, 0, None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn.__name__:
            return node, start, indent, inspect.getsourcefile(fn)
    return None, 0, 0, None


def _call_site():
    """``(code, instruction)`` of the innermost frame outside the package: where a program is being made, kept
    without the frame, and turned into a location (``_site_loc``) only when an error names it (LUC-150)."""
    f = sys._getframe(1)
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG_DIR):
        f = f.f_back
    return None if f is None else (f.f_code, f.f_lasti)


def _site_loc(site) -> Loc | None:
    """The location of a ``_call_site()``: the expression its instruction evaluates (as ``caller_loc``)."""
    if site is None:
        return None
    code, lasti = site
    try:
        line, end, col, end_col = list(code.co_positions())[lasti // 2]
    except (IndexError, ValueError):
        return None
    if line is None or not linecache.getline(code.co_filename, line):  # no source (exec, the REPL): no location
        return None
    if col is None or end_col is None:
        return Loc(code.co_filename, line)
    return Loc(code.co_filename, line, end, col, end_col)


def _ast_loc(node, start, indent, filename) -> Loc:
    return Loc(filename, start + node.lineno - 1, start + (node.end_lineno or node.lineno) - 1,
               node.col_offset + indent, (node.end_col_offset or node.col_offset) + indent)


def _resolve_annotation(ann):
    if isinstance(ann, Type):
        return ann
    if isinstance(ann, str) and ann in ANNOTATION_TYPES:
        return ANNOTATION_TYPES[ann]
    return None


def _resolve_return(ann):
    """A unit, a dict of output name -> unit (several outputs), or None (unchecked)."""
    if isinstance(ann, dict):
        units = {k: _resolve_annotation(v) for k, v in ann.items()}
        return units if all(isinstance(k, str) and u is not None for k, u in units.items()) else None
    return _resolve_annotation(ann)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def _engine(engine: str | None, ir: IR | None = None):
    """The engine module for ``engine`` (None: Rust if built, else Python). Every program runs on both
    engines: timeframes since design 0018's phase 3, brokers with two exit slots since design 0016's phase 2,
    the rolling operators of design 0019, capacity brokers (design 0021) and margin and financing (design 0022)
    since their phase 2, event inputs (design 0023) since its phase 3, adjusted prices (design 0020) since
    its phase 2, account rules (design 0037) since its phase 2, and futures chains (design 0038) since its phase
    3, and design 0024's cross-sectional operators since its phase 3."""
    if engine in (None, "auto", "rust"):
        from . import engine_rust
        # engine="rust" without the library raises below; it doesn't warn first
        if (engine_rust._load() is not None) if engine == "rust" else engine_rust.available():
            return engine_rust
        if engine == "rust":
            raise RuntimeError(f"the Rust engine is not available ({engine_rust._load_error}); "
                               "run `python scripts/build_engine.py`")
    return None  # -> python


def _adjusted_output(name, v, loc) -> Diagnostic:
    """W0215: a signal returning an adjusted value (design 0020, §5)."""
    from .expr import adjusted_misplaced
    return adjusted_misplaced("a signal's output" if name is None else f"output `{name}`", v.ty, v.loc or loc,
                              "its level depends on where the data starts")


def _adjusted_return(name, ty, loc) -> Diagnostic:
    """W0215: a signal declared to return an adjusted value (design 0020, §4.4)."""
    return Diagnostic("W0215", f"`{name}` is declared to return `{ty.name}`: a signal's output must be a level that "
                      "traded, or a ratio", loc, "return annotation",
                      ["annotate a ratio, or return `as_traded(x)` as a `Price`"])


# design 0020: the event input a program that adjusts prices reads, and its fields (§4.2)
ACTIONS = "actions"
ACTION_FIELDS = (("effective", Time), ("split", Ratio), ("cash", Price), ("roll", Ratio))
GAP_FIELD = ("gap", Price)  # phase 5: a difference roll's new - old, in a program with back-adjusted prices (IR 28)


def _futures_arg(futures):
    """``futures=`` (design 0038): a ``weir.futures.Futures``, or None."""
    if futures is None:
        return None
    from .futures import Futures, Spec
    if isinstance(futures, Spec):
        raise TypeError(f"`futures=` takes `weir.futures.Futures({futures.root}, roll=..., bar=...)`, not the spec "
                        "alone: the roll rule needs the bar length")
    if not isinstance(futures, Futures):
        raise TypeError(f"`futures=` takes a `weir.futures.Futures(...)`, not {type(futures).__name__}")
    return futures


def _is_trade(ann) -> bool:
    """Whether an annotation is ``Trade`` (design 0036, D9), or its name where annotations aren't evaluated."""
    return getattr(ann, "_is_trade_type", False) is True or ann == "Trade"


def _trade_param(fn, name, loc, second) -> Diagnostic:
    """W0231: a second ``Trade`` parameter, or one outside a strategy (design 0036, §4.3)."""
    if second:
        return Diagnostic("W0231", f"`{fn}` has two `Trade` parameters", loc, "a second trade",
                          ["a strategy has one position, so one `Trade`: read every field from the same parameter"])
    return Diagnostic("W0231", f"`{name}: Trade` in `{fn}`, which isn't a strategy", loc, "no trade to read",
                      ["only `@strategy` rules have a trade of their own: a signal is computed before any order, and "
                       "a portfolio holds weights, not trades (design 0036, D9)"])


def _return_mismatch(expected, actual, loc, message):
    if expected.tick is not None and actual.tick is not None:
        return _tick_mismatch(expected, actual, loc, "match the return annotation and output with")
    if expected.tick is not None:
        hint = f'convert the result explicitly: `retick(x, {tick_text(expected.tick)}, rounding="nearest")`'
    elif actual.tick is not None:
        hint = "fix the return annotation, or convert the result with `as_float(x)`"
    else:
        hint = "fix the return annotation, or convert the result (divide by a reference level to get a ratio)"
    return Diagnostic("W0403", message, loc, f"this is {actual.name}", [hint])


class Layout:
    """The data laid out for the engine: what ``backtest`` prepares before it
    runs (design 0017, §5.3). ``kind`` is None for one instrument, with
    ``arrays`` (one column per input) and ``index`` (the frame's, or None);
    for a panel it is ``panel.LONG`` or ``panel.WIDE``, with ``arrays`` the
    columns in the long engine layout (LUC-57: present rows only), ``long``
    the long table and ``g`` the (sparse) grid."""

    __slots__ = ("kind", "arrays", "index", "long", "g", "engine", "cache", "events")

    def __init__(self, kind, arrays, index, long=None, g=None, engine=None, events=None):
        self.kind, self.arrays, self.index, self.long, self.g = kind, arrays, index, long, g
        self.engine = engine  # a panel: (t, lane, cells) of panel.to_engine, the rows as the engine reads them
        self.cache: dict = {}  # what a sweep derives from the layout once (the equity's index, the period map)
        # design 0023: per event input, ("global", EventTable) or ("lanes", [EventTable per lane]); None without
        self.events = events


class _Where(tuple):
    """``(fnode, start, indent, filename)``: where the function's source is, plus its event inputs
    ``[(position, name, Events, loc)]`` and its number of parameters (design 0023), and the position of its
    ``Trade`` parameter or None (design 0036, phase 4)."""

    def __new__(cls, where, events=(), n_params=0, trade=None):
        t = super().__new__(cls, where)
        t.events, t.n_params, t.trade = list(events), n_params, trade
        return t


RESTATED = ("allow",)


class Signal:
    """A compiled signal. Use ``.backtest(...)`` on history and ``.live()`` per tick.

    ``fn``, ``event_inputs`` and ``output_type`` are private."""

    def __init__(self, fn, name=None, *, annotation_locals=None, restated=None, futures=None):
        if self._made_at is None:  # LUC-150: where the program was made, for an argument the source doesn't show
            self._made_at = _call_site()
        self.fn = fn
        self.name = name or fn.__name__
        self.futures = _futures_arg(futures)  # design 0038: the chain the program trades, or None
        self._annotation_locals = annotation_locals
        self._on_chain = False  # set while a futures program runs on the chain stage's rows
        self.__doc__ = fn.__doc__
        self.__wrapped__ = fn
        if restated not in (None, *RESTATED):
            raise ValueError(f"restated={restated!r}: the only value is \"allow\" (design 0023, D6)")
        self._restated_allowed = restated == "allow"
        self.event_inputs = []  # design 0023: [(name, EventDecl)], in declaration order
        self.inputs, self.output_type, self.ir = self._compile(annotation_locals)
        # several outputs: `output_type` is a dict of name -> unit, in return order
        self.output_names = list(self.output_type) if isinstance(self.output_type, dict) else None
        self._programs = {}

    # --- compilation --------------------------------------------------------
    def _signature(self, annotation_locals=None):
        fn = self.fn
        diags = []
        fnode, start, indent, filename = _fn_ast(fn)
        arg_nodes = {a.arg: a for a in fnode.args.args} if fnode else {}
        try:
            anns = inspect.get_annotations(fn, eval_str=True, locals=annotation_locals)
        except Exception:
            anns = dict(getattr(fn, "__annotations__", {}))
        params = list(inspect.signature(fn).parameters.values())
        inputs = []
        event_params = []
        trade = None
        for pos, p in enumerate(params):
            ty = _resolve_annotation(anns.get(p.name))
            loc = _ast_loc(arg_nodes[p.name], start, indent, filename) if p.name in arg_nodes else None
            if self.futures is not None and ty is not None:  # design 0038, D6: the spec's tick
                ty = self._futures_tick(p.name, ty, loc, diags)
            if _is_trade(anns.get(p.name)):  # design 0036, D9: the strategy's own trade, not a column
                if not self._reads_trade or trade is not None:
                    diags.append(_trade_param(self.name, p.name, loc, second=self._reads_trade))
                elif self._reads_trade:
                    trade = pos
                continue
            if events.is_decl(anns.get(p.name)):  # an event input (design 0023): a table, not a column
                event_params.append((pos, p.name, anns[p.name], loc))
                continue
            if ty is None:
                got = anns.get(p.name)
                what = "has no unit annotation" if got is None else f"has an unknown annotation `{getattr(got, '__name__', got)}`"
                diags.append(Diagnostic("W0402", f"input `{p.name}` {what}", loc, "needs a unit",
                                        [f"annotate it, e.g. `{p.name}: Price` (one of Price, Volume, Notional, Ratio, Bool, Time "
                                         "for timestamps, or Category for group labels)"]))
            elif (err := _tick_size_error(ty, loc, f"`{p.name}: {ty.name}`")) is not None:
                diags.append(err)
            inputs.append((p.name, ty))
        ret = _resolve_return(anns.get("return")) if "return" in anns else None
        ret_loc = _ast_loc(fnode.returns, start, indent, filename) if fnode is not None and fnode.returns else None
        for ty in (ret.values() if isinstance(ret, dict) else [ret]):
            if isinstance(ty, Type) and (err := _tick_size_error(ty, ret_loc, f"returns `{ty.name}`")) is not None:
                diags.append(err)
        return inputs, ret, diags, _Where((fnode, start, indent, filename), event_params, len(params), trade)

    def _futures_tick(self, name, ty, loc, diags):
        """Design 0038, D6: a futures program's raw prices are on the spec's tick grid. ``Price`` takes the spec's
        tick; ``Price(tick=x)`` with another tick is W0241."""
        from .futures import PRICES
        spec = self.futures.spec
        if name not in PRICES or ty.kind != "num" or ty.adjusted:
            return ty
        if ty == Price:
            return Price(tick=spec.tick)
        if ty.tick is not None and ty.tick != spec.tick:
            from .units import tick_text
            diags.append(Diagnostic(
                "W0241", f"`{name}: {ty.name}` but the chain trades {spec.root}, tick {tick_text(spec.tick)}", loc,
                "a tick the spec doesn't have",
                [f"annotate `{name}: Price`: the contract spec sets the tick (design 0038, D6)"]))
        return ty

    def _futures_outputs(self, out, ret_ty):
        """Design 0038, D6: a futures program's raw prices are on the spec's grid, which its author didn't write;
        an output declared `Price` may be one of them, and is returned as a price (``as_float``)."""
        if self.futures is None:
            return out

        def one(v, ty):
            if isinstance(v, Expr) and ty == Price and v.ty.tick == self.futures.spec.tick:
                from .expr import as_float
                return as_float(v)
            return v
        if isinstance(out, dict) and isinstance(ret_ty, dict):
            return {k: one(v, ret_ty.get(k)) for k, v in out.items()}
        return one(out, ret_ty) if isinstance(ret_ty, Type) else out

    def _mark_contract_levels(self, inputs, columns) -> None:
        """Design 0038, §3.5: a futures program's raw `open`, `high`, `low`, `close` and `volume` are contract
        levels (W0240 refuses carrying them across rows)."""
        if self.futures is None:
            return
        from .expr import _mark_raw
        from .futures import RAW
        for (name, ty), c in zip(inputs, columns):
            if name in RAW and ty is not None and ty.kind == "num" and not ty.adjusted:
                _mark_raw(c, name)

    def _trace(self, args: list[Expr], ret_ty, where):
        diags: list[Diagnostic] = []
        _TRACES.append(diags)
        # what a time window without `t=` reads (an event input's handle is not a series)
        _TIME_INPUTS.append([a for a in args if isinstance(a, Expr) and a.ty.is_time])
        _TA_USES.append(set())  # the `weir.ta` functions it calls, for `explain()`
        _TRAINING.append(None)  # design 0030: `lead` is an error here, unless a training set's function is running
        _CS_CHECKS.append([])  # design 0024: the cross-sectional ops a backtest counts groups for
        try:
            out = self._run_fn(args)
        except WeirError as e:  # a fatal error (e.g. `if series:`) still reports earlier ones
            diags.extend(e.diagnostics)
            return None, diags
        finally:
            _TRACES.pop()
            _TIME_INPUTS.pop()
            _TRAINING.pop()
            self._ta_uses = sorted(_TA_USES.pop())
            self._cs_uses = _CS_CHECKS.pop()
        fnode, start, indent, filename = where
        ret_loc = None
        if fnode is not None:
            rets = [n for n in ast.walk(fnode) if isinstance(n, ast.Return) and n.value is not None]
            if rets:
                ret_loc = _ast_loc(rets[-1].value, start, indent, filename)
        out = self._futures_outputs(out, ret_ty)
        if isinstance(out, dict):
            return self._check_outputs(out, ret_ty, ret_loc, diags)
        if not isinstance(out, Expr):
            if not diags:
                kind = type(out).__name__
                diags.append(Diagnostic("W0401", f"`{self.name}` must return a series, but returned `{kind}`",
                                        ret_loc, f"this is a {kind}",
                                        ["return a single expression built from the inputs, "
                                         "or a dict of them for several outputs"]))
            return None, diags
        if out.ty.is_error:
            return out, diags
        if out.ty.adjusted:
            diags.append(_adjusted_output(None, out, ret_loc))
            return out, diags
        if isinstance(ret_ty, Type) and ret_ty.adjusted:
            diags.append(_adjusted_return(self.name, ret_ty, ret_loc or out.loc))
            return out, diags
        if isinstance(ret_ty, dict):
            diags.append(Diagnostic("W0403", f"`{self.name}` is declared to return several outputs "
                                    "but returns one series", ret_loc or out.loc, "one series",
                                    ["return a dict with the declared names, or fix the annotation"]))
            return out, diags
        if ret_ty is not None and out.ty != ret_ty:
            diags.append(_return_mismatch(ret_ty, out.ty, ret_loc or out.loc,
                                          f"`{self.name}` is declared to return `{ret_ty.name}` "
                                          f"but returns `{out.ty.name}`"))
        return out, diags

    _reads_trade = False  # whether the function may take a `Trade` parameter (design 0036, D9): a strategy's

    def _run_fn(self, args):
        """Call the user's function on symbolic inputs (a hook for `Strategy`)."""
        return self.fn(*args)

    def _check_outputs(self, out: dict, ret_ty, ret_loc, diags):
        """Several outputs: ``return {"z": z, "entry": z > 2}``."""
        if not out:
            diags.append(Diagnostic("W0401", f"`{self.name}` returned an empty dict", ret_loc, "no outputs",
                                    ["return at least one series"]))
            return None, diags
        for name, v in out.items():
            if not isinstance(name, str) or not name.isidentifier():
                diags.append(Diagnostic("W0401", f"output names must be identifiers, found `{name!r}`", ret_loc,
                                        "output name", ['use names like `"z"` or `"entry"`']))
            elif not isinstance(v, Expr):
                if not diags:
                    kind = type(v).__name__
                    diags.append(Diagnostic("W0401", f"output `{name}` must be a series, but is a `{kind}`",
                                            ret_loc, f"`{name}` is a {kind}",
                                            ["build every output from the inputs"]))
        if diags or any(v.ty.is_error for v in out.values()):
            return None, diags
        adj = [(name, v) for name, v in out.items() if v.ty.adjusted]
        if adj:
            diags.append(_adjusted_output(*adj[0], ret_loc))
            return None, diags
        declared = [ty for ty in (ret_ty.values() if isinstance(ret_ty, dict) else [ret_ty])
                    if isinstance(ty, Type) and ty.adjusted]
        if declared:
            diags.append(_adjusted_return(self.name, declared[0], ret_loc))
            return None, diags
        if isinstance(ret_ty, Type):
            diags.append(Diagnostic("W0403", f"`{self.name}` is declared to return `{ret_ty.name}` but returns "
                                    f"{len(out)} outputs", ret_loc, "several outputs",
                                    ['annotate the outputs, e.g. `-> {"z": Ratio, "entry": Bool}`']))
        elif isinstance(ret_ty, dict):
            if list(ret_ty) != list(out):
                diags.append(Diagnostic("W0403", f"`{self.name}` is declared to return {list(ret_ty)} but returns "
                                        f"{list(out)}", ret_loc, "output names",
                                        ["the names (and their order) must match the annotation"]))
            for name in ret_ty.keys() & out.keys():
                if out[name].ty != ret_ty[name]:
                    diags.append(_return_mismatch(ret_ty[name], out[name].ty, out[name].loc or ret_loc,
                                                  f"output `{name}` is declared `{ret_ty[name].name}` but is "
                                                  f"`{out[name].ty.name}`"))
        return out, diags

    def _compile(self, annotation_locals=None):
        inputs, ret_ty, diags, where = self._signature(annotation_locals)
        if diags:
            raise WeirError(diags)
        columns = [Expr("input", (), (float(i),), ty, None) for i, (_, ty) in enumerate(inputs)]
        self._mark_contract_levels(inputs, columns)
        decls = self._event_decls(where, inputs)
        args = columns
        if decls or where.trade is not None:
            # the function's arguments in its own order: event inputs' handles (and the `Trade`) at their positions
            from .events import EventInput
            at = {pos: EventInput(d, k) for k, ((pos, _, _, _), d) in enumerate(zip(where.events, decls))}
            if where.trade is not None:
                at[where.trade] = self._trade_handle(inputs)
            it = iter(columns)
            args = [at[pos] if pos in at else next(it) for pos in range(where.n_params)] + list(it)
        from . import expr as _expr
        close = next((c for (n, ty), c in zip(inputs, columns) if n == "close" and (ty == Price or ty.tick is not None)),
                     None)
        ctx = {"k": len(decls), "close": close, "uses": [], "cache": {}, "chain": self.futures is not None}
        _expr._ADJUST.append(ctx)
        try:
            out, trace_diags = self._trace(args, ret_ty, where)
        finally:
            _expr._ADJUST.pop()
        if not trace_diags:
            trace_diags = self._check_adjusted(inputs, decls, ctx)
        if not trace_diags:  # design 0030: no label, however it got here, is in a program
            from .labels import check_program
            trace_diags = check_program(self.name, out)
        if trace_diags:
            raise WeirError(trace_diags)
        if ctx["uses"] and ctx["cache"]:  # design 0020: the `actions` event input the adjust kernel reads
            decls = decls + [self._actions_decl(inputs, ctx)]
            self.event_inputs = [(d.name, d) for d in decls]
        outs = list(out.values()) if isinstance(out, dict) else [out]
        self._check_restated(outs, out, where)
        if isinstance(out, dict):  # several outputs share one program (CSE across outputs)
            ir = lower([_as_float(v) for v in out.values()], len(inputs), decls, self._cs_uses)
            ty = {name: v.ty for name, v in out.items()}
        else:
            ir, ty = lower(_as_float(out), len(inputs), decls, self._cs_uses), out.ty
        taken = set(ir.output_labels(())).intersection(out if isinstance(out, dict) else ())
        if taken:  # design 0024, D9
            name = min(taken)
            raise WeirError([Diagnostic("W0401", f"`{self.name}` can't have an output named `{name}`", out[name].loc,
                                        "a name Weir uses", [f"this program has an output of its own called `{name}`, "
                                        "which counts the instruments behind a `cs_*` function (W0921): choose "
                                        "another name"])])
        ir.inputs = inputs + [(f"{f}({inputs[src][0]}, {tz})", Ratio) for f, tz, src in ir.derived]
        ir.futures = self.futures
        ir.ta = self._ta_uses
        del self._cs_uses  # expressions: nothing after this reads them
        ir._restated = any(v.restated for v in outs)
        if decls:
            self._check_event_bars([d for d in decls if not d.actions], ir)  # `actions` reads rows at their start
        return inputs, ty, ir

    def _check_adjusted(self, inputs, decls, ctx) -> list:
        """Design 0020: a signal that adjusts needs one `Time` input and no input named `actions` (W0216)."""
        diags = []
        if not ctx["uses"]:
            return diags
        loc = ctx["uses"][0]
        visible = [(n, ty) for n, ty in inputs if not n.startswith("_")]
        times = [n for n, ty in visible if ty is not None and ty.is_time]
        if len(times) != 1:
            diags.append(Diagnostic(
                "W0216", f"`{self.name}` adjusts prices, but has {len(times) or 'no'} `Time` input"
                         f"{'s' if len(times) > 1 else ''}", loc, "which rows' times?",
                ["add one input `t: Time` (a DataFrame's DatetimeIndex fills it): an action is applied on the first "
                 "row at or after its effective time, which needs each row's time"]))
        if any(n == ACTIONS for n, _ in inputs) or any(d.name == ACTIONS for d in decls):
            diags.append(Diagnostic(
                "W0216", f"`{self.name}` adjusts prices and has an input named `{ACTIONS}`", loc, ACTIONS,
                ["Weir adds the `actions` event input itself (`backtest(..., actions=table)`): rename yours"]))
        return diags

    def _actions_decl(self, inputs, ctx):
        """The `actions` event input (design 0020, §4.2): fields `effective`, `split`, `cash` and `roll`; visible
        from the first row starting at or after `known_at` (`bar` 0), per instrument. With back-adjusted prices
        (phase 5) it has a fifth, `gap`."""
        from .events import GAP, EventDecl
        t = next(i for i, (n, ty) in enumerate(inputs) if ty is not None and ty.is_time and not n.startswith("_"))
        fields = ACTION_FIELDS + ((GAP_FIELD,) if ("read", GAP) in ctx["cache"] else ())
        return EventDecl(ACTIONS, fields, 0.0, None, None, 0.0, "instrument", False, False, None, None, None,
                         t, ctx["uses"][0], real_midnights=True, actions=True)

    def _event_decls(self, where, inputs) -> list:
        """The event inputs' declarations, checked (design 0023: W0222, W0223, W0207)."""
        from . import events
        found = getattr(where, "events", [])
        if not found:
            return []
        diags: list[Diagnostic] = []
        _TRACES.append(diags)
        try:
            visible = [(n, ty) for n, ty in inputs if not n.startswith("_")]  # not a strategy's hidden inputs
            decls = [events.resolve(name, decl, visible, loc) for _, name, decl, loc in found]
        finally:
            _TRACES.pop()
        if diags:
            raise WeirError(diags)
        for d in decls:  # `t=` named among the visible inputs, which come first
            d.t_input = [n for n, _ in inputs].index(visible[d.t_input][0])
        self.event_inputs = [(d.name, d) for d in decls]
        return decls

    def _check_restated(self, outs, out, where) -> None:
        """W0220: a `Restated` value reaching an output or `Orders` (design 0023, D6)."""
        if self._restated_allowed:
            return
        bad = [v for v in outs if isinstance(v, Expr) and v.restated]
        if bad:
            raise WeirError([Diagnostic(
                "W0220", f"lookahead along the revision axis: `{self.name}` returns a value computed from a "
                         "`vintage=\"restated\"` event table", bad[0].loc, "Restated",
                ["a restated table holds final values stamped with the first print's time: numbers that didn't "
                 "exist yet when the backtest trades on them, and that live never sees",
                 "use a point-in-time table (`vintage=\"pit\"`), or, for research only, opt in with "
                 f"{self._restated_opt_in()}: the results are marked and `save()` refuses it (W0221)"])])

    def _restated_opt_in(self) -> str:
        """How W0220 names the opt-in: the ``@signal`` decorator has no ``restated=`` (LUC-150)."""
        if self._decorator == "@signal":
            return "`Signal(fn, restated=\"allow\")` (the `@signal` decorator has no `restated=`)"
        return f"`{self._decorator}(..., restated=\"allow\")`"

    _decorator = "@signal"
    _made_at = None  # the call that made the program, as ``_call_site()`` gives it

    def _arg_loc(self, name, *, in_orders=False) -> Loc | None:
        """The ``name=`` argument that made this program (LUC-150). When a call made it (``Strategy(fn, ...,
        costs=...)``, a decorated function's ``fn`` reused), that call; when its decorator did, the keyword in the
        decorator's call (the call when the decorator doesn't have it); when neither is known (no source, or an
        unpickled program), the decorator's keyword or None. With ``in_orders``, the keyword in an ``Orders(...)``
        call in the function's body, or None."""
        fnode, start, indent, filename = _fn_ast(self.fn)
        site = None if in_orders else _site_loc(self._made_at)
        if site is not None and not (fnode is not None and fnode.decorator_list and filename is not None
                                     and os.path.abspath(site.filename) == os.path.abspath(filename)
                                     and start + min(d.lineno for d in fnode.decorator_list) - 1 <= site.lineno
                                     <= start + fnode.lineno - 1):
            return site  # a call made it, not the decorator
        if fnode is not None:
            for top in (fnode.body if in_orders else fnode.decorator_list):
                for node in ast.walk(top):
                    if not isinstance(node, ast.Call):
                        continue
                    callee = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                    if in_orders and callee != "Orders":
                        continue
                    for kw in node.keywords:
                        if kw.arg == name:
                            return _ast_loc(kw, start, indent, filename)
        return site

    def __getstate__(self):
        """The program's state without ``_made_at`` (LUC-150), whose code object can't be pickled: a pickle is
        what it was before."""
        state = self.__dict__.copy()
        state.pop("_made_at", None)
        return state

    def _check_event_bars(self, decls, ir) -> None:
        """W0222: the event inputs and the timeframes must give one `bar` (design 0023, §3.1)."""
        from . import events
        diags: list[Diagnostic] = []
        _TRACES.append(diags)
        try:
            tfs = sorted({n.params[4] for n in ir.nodes if n.op == "tf"})
            events.check_bars(decls, [(b, ir.tf_loc) for b in tfs], None)
        finally:
            _TRACES.pop()
        if diags:
            raise WeirError(diags)

    @property
    def restated(self) -> bool:
        """Whether results are computed from a restated event table (``@signal(restated="allow")``): not point
        in time (design 0023, D6)."""
        return self.ir.restated

    # --- composition: calling a signal inside another signal inlines it ------
    def __call__(self, *args):
        if not _TRACES:
            raise TypeError(f"`{self.name}` is a compiled signal; use `{self.name}.backtest(data)` "
                            f"or `{self.name}.live()` to run it")
        from .diagnostics import caller_loc
        loc = caller_loc()

        def failed():
            return _poison(loc) if self.output_names is None else {name: _poison(loc) for name in self.output_names}

        if self.event_inputs:
            report(Diagnostic("W0404", f"`{self.name}` has an event input, and can't be called inside another "
                                       "signal yet", loc, "event input",
                              ["design 0023's phase 1 runs event inputs in a signal's own signature only: copy its "
                               "body into this signal, with the event input in its signature"]))
            return failed()
        if len(args) != len(self.inputs):
            report(Diagnostic("W0404", f"`{self.name}` takes {len(self.inputs)} inputs, got {len(args)}", loc,
                              "wrong number of arguments", []))
            return failed()
        if any(isinstance(a, Expr) and a.ty.is_error for a in args):
            return failed()
        ok = True
        for (pname, ty), a in zip(self.inputs, args):
            aty = a.ty if isinstance(a, Expr) else None
            if aty is not None and not aty.is_error and aty != ty:
                if aty.tick is not None and ty.tick is not None:
                    report(_tick_mismatch(ty, aty, loc, f"match parameter `{pname}` and argument with"))
                else:
                    report(Diagnostic("W0404", f"`{self.name}` expects `{pname}: {ty.name}`, got `{aty.name}`", loc,
                                      f"argument `{pname}` has the wrong unit", []))
                ok = False
        if not ok:
            return failed()
        # a time window inside the called signal reads the timestamp passed to it
        _TIME_INPUTS.append([a for (_, ty), a in zip(self.inputs, args) if ty.is_time and isinstance(a, Expr)])
        try:
            return self.fn(*args)
        finally:
            _TIME_INPUTS.pop()

    # --- execution --------------------------------------------------------------
    def _columns(self, data, cols) -> tuple[list[np.ndarray], object]:
        """One instrument's input arrays, in input order, and the frame's index."""
        return self._read(data, cols)[:2]

    def _read(self, data, cols) -> tuple:
        """``(arrays, index, src)``: ``_columns``, with every column of the data by name."""
        frames.refuse_labels(self.name, data, cols)
        if panel.kind(data, cols) is not None:
            raise TypeError(f"`{self.name}`: panel input (several instruments) goes to `backtest(panel)`, or "
                            "to a live panel: `live(universe=[...])` and its `warmup(panel)`")
        src, index = frames.source(data)
        src.update(cols)
        arrays = []
        for name, ty in self.inputs:
            if ty.is_time:  # timestamps: from a column, else from a DatetimeIndex
                if name not in src and index is not None and hasattr(index, "tz_localize"):
                    us = clock.to_us(index, name)
                elif name in src:
                    us = clock.to_us(frames.time_values(src[name]), name)
                else:
                    raise KeyError(f"`{self.name}` needs timestamp input `{name}`: a column, or a DataFrame "
                                   "with a DatetimeIndex")
                clock.check_order(us, name)
                arrays.append(np.ascontiguousarray(us))
                continue
            if name not in src:
                close = difflib.get_close_matches(name, list(src), n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise KeyError(f"`{self.name}` needs input `{name}`, but the data has no such column{hint}; "
                               f"available: {sorted(map(str, src))}")
            if ty.is_category:
                arrays.append(panel.category_codes(frames.time_values(src[name]), name))
                continue
            arr = frames.as_float64(src[name], name)
            arrays.append(ticks.tick_counts(arr, ty.tick, name) if ty.tick is not None else arr)
        lengths = {len(a) for a in arrays}
        if len(lengths) > 1:
            raise ValueError(f"inputs have different lengths: { {n: len(a) for (n, _), a in zip(self.inputs, arrays)} }")
        return arrays + self._derived_columns(arrays), index, src

    def _derived_columns(self, arrays) -> list:
        """The calendar fields, computed from the timestamp inputs (already in us)."""
        return [np.ascontiguousarray(clock.calendar_field(f, tz, arrays[src])) for f, tz, src in self.ir.derived]

    def _program(self, engine):
        key = getattr(engine, "__name__", "python")
        table = getattr(self, "_chain_table", None)
        if table is not None:  # design 0038, phase 3: a futures program on a given contract table
            from .futures import table_key
            key = (key, table_key(table))
            if key not in self._programs:
                text = self._chain_text(table)
                self._programs[key] = (engine.RustProgram(self.ir, text) if engine
                                       else engine_py.PyProgram(self.ir, text))
            return self._programs[key]
        if key not in self._programs:
            # The Python engine needs the program's text only for a snapshot's fingerprint: it gets it then, so
            # a backtest of a timeframe doesn't encode its calendar's whole range first (design 0018, §13).
            self._programs[key] = (engine.RustProgram(self.ir, self.program_text()) if engine
                                   else engine_py.PyProgram(self.ir, self.program_text))
        return self._programs[key]

    def _chain_text(self, table) -> str:
        """Design 0038, phase 3: the program's text on contract table ``table`` (``(names, last_trade,
        first_notice)``), as :meth:`program_text` gives it on the program's own table."""
        if self.ir.derived:
            return self.ir.to_text(table)
        try:
            self._check_saveable()
            return self._saved_text(SCALING_IR_VERSION if self.ir.scaling else
                                    TRADE_IR_VERSION if self.ir.trade_state else SIZING_IR_VERSION if self.ir.sizing
                                    else FUTURES_IR_VERSION, table)
        except WeirError:
            return self.ir.to_text(table)

    def program_text(self) -> str | None:
        """The program as both engines load it: :meth:`saved_ir` (what
        ``save`` writes, so a snapshot's fingerprint is the one
        ``Program::load`` gives the saved file in Rust), or, for a program
        that can't be saved, the engine's IR text. A program with calendar
        fields runs on the engine's IR text too: Python computes the fields
        and feeds them in as input columns, as it always has, and its saved
        IR 24 file has the same fingerprint (LUC-119).

        A program with an operator of design 0019 is IR 14, one with a
        capacity broker (design 0021) IR 15, and one with margin or financing
        (design 0022) IR 16 (each design's phase 2). In phase 1 their
        snapshots' fingerprint was that of the same saved lines under a
        placeholder header, which the fingerprint skips, so those snapshots
        restore in both engines. The exception, for all three designs: a
        program that also uses a calendar field (``hour(t, tz)``,
        ``session_open``, ...) is fingerprinted by ``ir.to_text()`` (its
        IR 24 file has that fingerprint too, LUC-119), so both engines refuse
        its phase-1 snapshots (``WrongProgramError``), whose fingerprint was
        that of the saved lines. So does a capacity strategy with
        ``open_from="fill_bar"``, which can't be saved (design 0021, D1). A
        program with adjusted prices (design 0020) is IR 18 since phase 2;
        phase 1's snapshots named a placeholder text that read the adjust
        kernel as an ``ev`` kind, so both engines refuse them.

        A strategy with account rules (design 0037) is IR 25 since phase 2.
        In phase 1 its fingerprint was that of the saved form's lines under a
        placeholder header, which the fingerprint skips; phase 2 adds a
        ``flatby`` section for ``flat_by="HH:MM"``, so only those strategies'
        phase-1 snapshots name another program, and both engines refuse them."""
        if self.ir.derived:
            return self.ir.to_text()
        try:
            return self.saved_ir()
        except WeirError:
            return self.ir.to_text()

    def backtest(self, data=None, *, engine: str | None = None, **cols):
        """Run over full history (column schedule). ``data`` is a pandas, Polars
        or Arrow frame, or a dict of arrays / columns. Returns a numpy array, a
        pandas Series aligned to the input index for a pandas DataFrame, a
        polars.Series for a Polars frame, or a pyarrow.Array for an Arrow one.
        A signal with several outputs returns a frame of the same kind (a
        pandas DataFrame for a dict) with one column each.

        Several instruments (a *panel*, design 0004): a pandas DataFrame
        indexed by (timestamp, instrument), or one wide DataFrame per input
        (timestamps x instruments; a cell is present where any input has a
        value). Each instrument runs on its own rows with its own state, and
        the result is indexed by (timestamp, instrument)."""
        self._reject_universe(cols)
        if (res := self._chunked_backtest(data, engine, cols)) is not None:
            return res
        data, recorder = ledger.enter(self, data, cols)  # a tracked dataset (design 0027)
        if (chain := self._chain_backtest(data, engine, cols)) is not None:
            return chain[0]
        kind = panel.kind(data, self._bar_cols(cols))
        if kind is not None:
            return ledger.done(recorder, self._backtest_panel(kind, data, cols, engine))
        eng = _engine(engine, self.ir)
        self._program(eng)  # the program first, as before: an engine that rejects it says so before the data is read
        layout = self._prepare_single(data, cols)
        out = self._run(layout, eng)
        self._data_warnings(layout)
        self._adjust_warnings(layout, out)
        return ledger.done(recorder, self._shape(out, layout.cache["labels"]))

    def _chunked_backtest(self, data, engine, cols):
        """Design 0032: the backtest of a source read in chunks (``weir.read_parquet``, ``weir.chunks``), a
        ``ChunkedResult``; None for any other data."""
        from . import chunked
        if isinstance(data, chunked.Chunks):
            return chunked.backtest(self, data, engine, cols)
        return chunked.not_in_chunks(self, cols)

    def _chain_backtest(self, data, engine, cols):
        """Design 0038: a futures program runs on a `weir.futures.Chain` (``(result,)``), and a chain needs a
        futures program; None for every other backtest."""
        from . import futures
        if self._on_chain:
            return None
        if self.futures is not None:
            return (futures.backtest(self, data, engine, cols),)
        if isinstance(data, futures.Chain):
            raise TypeError(f"`{self.name}` got a futures chain, but doesn't trade futures: declare it, e.g. "
                            f"`{self._decorator}(futures=weir.futures.Futures(weir.futures.NQ, bar=\"1h\"))`")
        return None

    def with_futures(self, futures):
        """The same rules on another futures chain (design 0038, §5.1): ``momentum.with_futures(Futures(MNQ,
        bar="1h"))`` recompiles with that spec, so every size and P&L uses its point value.
        **Provisional:** it may change in a 1.x feature release."""
        return type(self)(self.fn, self.name, annotation_locals=self._annotation_locals,
                          restated=self._restated_arg if hasattr(self, "_restated_arg") else
                          ("allow" if self._restated_allowed else None), futures=futures)

    # --- event inputs (design 0023): tables passed by name, never columns ---------------------------------------
    def _bar_cols(self, cols) -> dict:
        """``cols`` without the event inputs' tables (which are frames, not a wide panel's inputs)."""
        if not self.event_inputs or not cols:
            return cols
        skip = set(dict(self.event_inputs)) | ({"reserve_actions"} if self.ir.adjusted else set())
        return {k: v for k, v in cols.items() if k not in skip}

    def _split_events(self, cols, single: bool):
        """(``cols`` without the event tables, each event input's table validated and sorted). A signal that
        adjusts prices also takes ``reserve_actions=`` (design 0020, §6.1), which ``_actions`` reads."""
        if not self.event_inputs:
            return cols, None
        cols = dict(cols)
        if self.ir.adjusted:
            cols.pop("reserve_actions", None)
        tables = []
        for name, decl in self.event_inputs:
            if name not in cols and decl.actions:
                raise KeyError(f"`{self.name}` adjusts prices: pass `actions=`, the table of splits, dividends and "
                               "rolls (`weir.actions`), an empty table if there are no events")
            if name not in cols:
                raise KeyError(f"`{self.name}` has an event input `{name}`: pass its table, "
                               f"`{self.name}.backtest(data, {name}=table)`, with a `known_at` column and its "
                               f"fields {[n for n, _ in decl.fields]}")
            table = cols.pop(name)
            from .futures import RollActions
            if decl.actions and isinstance(table, RollActions):  # design 0038: a chain's rolls, checked by the stage
                table = table.frame
            elif decl.actions:  # design 0020: the actions table, or the event input it becomes
                from . import actions
                table = actions.for_program(actions.events(table), decl, self.name)
            tables.append(events.prepare(decl, table, single=single))
        return cols, tables

    def _event_rows(self, layout) -> dict:
        """``res.events`` (design 0023, §4): for each event input, the row on which each event became visible."""
        if layout.events is None:
            return {}
        out = {}
        for (name, decl), (how, tb) in zip(self.event_inputs, layout.events):
            t = layout.arrays[decl.t_input]
            if layout.kind is None:
                out[name] = events.visibility(decl, tb, t)
            else:
                lanes = None if how == "global" else tb
                out[name] = events.visibility(decl, tb if how == "global" else None, t, lanes=lanes,
                                              lane=layout.engine[1], labels=list(layout.g.lanes))
        return out

    def _event_rows_later(self, layout):
        """``res.events``, computed when first read, so nothing in it can fail a backtest. The result keeps what
        it needs: the event tables, the rows' times, and on a panel each row's lane and the grid."""
        if layout.events is None:
            return None
        times = {decl.t_input for _, decl in self.event_inputs}
        keep = Layout(layout.kind, [a if i in times else None for i, a in enumerate(layout.arrays)], None, None,
                      layout.g, engine=layout.engine, events=layout.events)
        return lambda: self._event_rows(keep)

    def event_rows(self, data=None, **cols) -> dict:
        """For each event input, the row on which each event became visible, as ``res.events`` gives it for a
        strategy or a portfolio (design 0023, §4): a signal's backtest returns its outputs alone. Takes the same
        arguments as ``backtest``; see ``weir.events.visibility`` for the columns."""
        if not self.event_inputs:
            return {}
        return self._event_rows(self._prepare(data, cols))

    # --- backtest = prepare + run (design 0017, §5.3): a sweep prepares once and runs many programs --------
    def _prepare(self, data=None, cols=None) -> "Layout":
        """``backtest``'s first step: the data laid out for the engine, for this
        program's inputs. A sweep shares one layout between every setting whose
        program reads the same inputs (the same names, units and ticks)."""
        cols = {} if cols is None else cols
        kind = panel.kind(data, self._bar_cols(cols))
        if kind is not None:
            return self._prepare_panel(kind, data, cols)
        return self._prepare_single(data, cols)

    def _actions(self, cols):
        """Design 0020, §6.1: the adjust kernel's capacity a backtest runs with, ``reserve_actions=`` (8 if not
        given), as a live object's ``reserve_actions(n)`` sets it."""
        n = cols.get("reserve_actions") if self.ir.adjusted else None
        if n is None:
            return None
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"`reserve_actions` takes a whole number of actions, at least 1, not {n!r}")
        return int(n)

    def _prepare_single(self, data, cols) -> "Layout":
        actions = self._actions(cols)
        cols, tables = self._split_events(cols, single=True)
        arrays, index, src = self._read(data, cols)
        categories.check(self, arrays, src, tables)
        layout = Layout(None, arrays, index, events=None if tables is None else [("global", tb) for tb in tables])
        layout.cache["actions"] = actions
        layout.cache["labels"] = frames.labels(data, index)
        layout.cache["given"] = checks.given(self.name, self.inputs, src, index, arrays, self._fills_bars)
        if self._fills_bars:
            clock_name = checks.bar_clock([n for n, ty in self.inputs if ty.is_time], self._time_name, src, index)
            us = arrays[[n for n, _ in self.inputs].index(clock_name)] if clock_name is not None else None
            layout.cache["checks"] = checks.DataChecks.single(src, self._price_inputs(), index, clock_name, us)
        return layout

    def _prepare_panel(self, kind, data, cols, warn_level: int = 4) -> "Layout":
        """A panel's layout; ``warn_level`` is the stack level W0901 / W0902 are reported at."""
        frames.refuse_labels(self.name, data, cols)
        actions = self._actions(cols)
        cols, tables = self._split_events(cols, single=False)
        long = panel.long(data, cols) if kind == panel.LONG else panel.from_wide(data, cols)
        g = panel.grid(long)
        self._panel_warnings(g, warn_level)
        for name, _ in self.inputs:
            if name in long.src:
                long.src[name] = frames.one_column(long.src[name], name)
        self._panel_defaults(long, g)
        arrays = self._panel_arrays(long, g)
        categories.check(self, arrays, long.src, tables)
        # the long layout (LUC-57): the present cells only, timestamp-major, never a timestamps x instruments grid
        columns, t, lane, cells = panel.to_engine(g, arrays)
        layout = Layout(kind, columns, None, long, g, engine=(t, lane, cells))
        splits = False
        if getattr(self, "_split_table", None) is not None:
            from .orders import splits_among
            splits = splits_among(self._split_table, g.lanes)
        layout.cache["given"] = checks.given_panel(self.inputs, long, g, splits)
        if self._fills_bars:
            layout.cache["checks"] = checks.DataChecks(long.src, self._price_inputs(), checks.Where.of_panel(long, g))
        if tables is not None:
            layout.events = [self._lane_events(decl, tb, g, warn_level)
                             for (_, decl), tb in zip(self.event_inputs, tables)]
        layout.cache["actions"] = actions
        return layout

    def _panel_arrays(self, long, g) -> list:
        """A panel's input arrays, in input order, one value per long row."""
        arrays = []
        for name, ty in self.inputs:
            if ty.is_time:  # timestamps: from a column, else the panel's timestamp key
                if name in long.src:
                    us = clock.to_us(frames.time_values(long.src[name]), name)
                    panel.check_time_input(g, us, lambda: long.instruments, lambda: np.asarray(long.src[name]), name)
                else:
                    us = long.us
                arrays.append(np.ascontiguousarray(us, dtype=np.float64))
                continue
            if name not in long.src:
                close = difflib.get_close_matches(name, list(map(str, long.src)), n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise KeyError(f"`{self.name}` needs input `{name}`, but the panel has no such column{hint}; "
                               f"available: {sorted(map(str, long.src))}")
            if ty.is_category:
                arrays.append(panel.category_codes(long.src[name], name))
                continue
            arr = frames.as_float64(long.src[name], name)
            arrays.append(ticks.tick_counts(arr, ty.tick, name) if ty.tick is not None else arr)
        return arrays + self._derived_columns(arrays)

    # --- data checks (design 0028): a program that fills on bars checks them once per layout ------------------
    _fills_bars = False  # strategies and portfolios; a signal checks nothing (it may not even run on bars)

    def _price_inputs(self) -> list:
        return [n for n, _ in self.inputs if n in checks.OHLC]

    def _data_warnings(self, layout: "Layout") -> None:
        """W0930-W0933, from the checks made when ``layout`` was laid out, warned after the engine has run (with
        W0934, which reads the run). A sweep warns from them for each setting that shares the layout, as each
        setting run alone would. Before them, how the data was laid out: W0937-W0939 and W0983."""
        if not self._entries_from_probe:
            self._given_warnings(layout.cache["given"], layout.kind is None, layout.index)
        dc = layout.cache.get("checks")
        for f in dc.bars if dc is not None else ():
            checks.warn(f)

    _entries_from_probe = False  # a strategy's `with_entries()` runs, whose own backtest has already warned

    def _given_warnings(self, found, one: bool, index=None, told: set | None = None) -> None:
        """The findings of ``checks.given``, and W0938 for ``one`` instrument's data, indexed by ``index``. ``told``:
        the codes a live object has shown, which it doesn't repeat at every ``warmup``. Rows back in time are the
        data's, not the set-up's: W0937 is shown each time."""
        told = set() if told is None else told
        if one and not self._on_chain and "W0938" not in told:
            found = found + [checks.safely(checks.alone, self, checks._is_datetime(index))]
        for f in found:
            if f is not None and f.code not in told:
                checks.warn(f)
                if f.code != "W0937":
                    told.add(f.code)

    @staticmethod
    def _lane_events(decl, table, g, warn_level):
        """A panel's event table: ("global", table), or ("lanes", one table per lane) by its `instrument`
        column; events for an instrument with no rows warn W0918 (design 0023, D7)."""
        if decl.scope == "global":
            return ("global", table)
        if table.instruments is None:
            raise KeyError(f"event input `{decl.name}` is per instrument on a panel: its table needs an "
                           "`instrument` column (or declare it `scope=\"global\"`)")
        lane_of = {lab: j for j, lab in enumerate(g.lanes)}
        lanes = np.array([lane_of.get(v, -1) for v in table.instruments], dtype=np.int64)
        orphans = sorted({str(v) for v, j in zip(table.instruments, lanes) if j < 0})
        if orphans:
            import warnings
            from .diagnostics import WeirWarning
            warnings.warn(f"W0918: event input `{decl.name}` has {int(np.sum(lanes < 0))} event(s) for "
                          f"instrument(s) with no rows in the panel ({', '.join(orphans[:5])}"
                          f"{', ...' if len(orphans) > 5 else ''}): they are never visible. Check the instrument "
                          "labels", WeirWarning, stacklevel=warn_level + 1)
        return ("lanes", [table.subset(np.flatnonzero(lanes == j)) for j in range(len(g.lanes))])

    # --- design 0020, phase 1: the runtime checks of a program that adjusts (W0217, W0218) ------------------------
    _EXPOSED: tuple = ()  # W0217: the outputs that, non-zero at a row's end, hold the program into the next row

    def _exposed_outputs(self) -> list:
        """The indices of the outputs W0217 reads (``_EXPOSED``): a position, and an order waiting for the next
        bar."""
        return [list(self.output_names).index(n) for n in self._EXPOSED]

    @staticmethod
    def _exposure(values) -> np.ndarray:
        """1 where any of ``values`` (the exposed outputs, arrays or floats) is non-zero and not NaN, else 0."""
        vals = [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in values]
        return np.any([(v != 0.0) & ~np.isnan(v) for v in vals], axis=0).astype(np.float64)

    def _adjust_close(self):
        """``(index, tick)`` of the raw `close` input a dividend's factor reads (the one `adjusted()` takes), or
        None when the program applies no dividends (W0218 doesn't apply)."""
        from .events import ADJUST, CASH
        if not any(n.op == "ev" and int(n.params[1]) == ADJUST and int(n.params[3]) == CASH for n in self.ir.nodes):
            return None
        for i, (n, ty) in enumerate(self.inputs):
            if n == "close" and ty is not None and (ty == Price or ty.tick is not None):
                return i, ty.tick
        return None

    def _close_prices(self, counts, tick):
        return counts if tick is None else ticks.prices(np.asarray(counts, dtype=np.float64), tick)

    def _adjust_warnings(self, layout: "Layout", out) -> None:
        """W0218 (a dividend that can't be applied, for a program that applies dividends) and, for a program that
        holds positions, W0217 (a split or roll on a held position or a waiting order), each once per backtest with the count and the first row, from the adjust kernel's
        channels on each lane (``engine_py.adjust_lanes``) and the run's outputs: what live warns on each row."""
        if not self.ir.adjusted or layout.events is None or self._on_chain:
            return  # design 0038: a futures chain warns for its rolls itself (`weir.futures`)
        from . import actions
        present, label, out_of, cols, lanes = self._adjust_lanes(layout)
        close = self._adjust_close()
        exposed = self._exposed_outputs()
        bad_rows, across_rows = [], []
        for p, c, (_, roll, cash, step, gap) in zip(present, cols, lanes):
            if self.ir.splits:  # design 0020, phase 3: the broker splits on its bar; only a roll is left (W0217)
                step = actions.lane_roll_steps(roll, gap)
            ccol = None if close is None else self._close_prices(c[close[0]], close[1])
            hcol = self._exposure([np.asarray(out[j])[out_of[p]] for j in exposed]) if exposed else None
            bad, across = actions.lane_checks(cash, step, ccol, hcol)
            bad_rows += label[p][bad].tolist()
            across_rows += label[p][across].tolist()
        stack = engine_py._user_stacklevel()
        if bad_rows:
            k = len(bad_rows)
            what = (f"{k} dividends (the first on row {min(bad_rows)}) were" if k > 1
                    else f"the dividend on row {bad_rows[0]} was")
            warnings.warn(actions.dividend_warning(self.name, what), WeirWarning, stacklevel=stack)
        if across_rows:
            k = len(across_rows)
            what = (f"{k} splits or rolls (the first on row {min(across_rows)})" if k > 1
                    else f"a split or roll (on row {across_rows[0]})")
            warnings.warn(actions.split_warning(self.name, what), WeirWarning, stacklevel=stack)

    def _adjust_lanes(self, layout: "Layout", rust: bool = False) -> tuple:
        """Design 0020: each lane's adjust kernel channels (``engine_py.adjust_lanes``), with what the checks need
        to name rows: ``(present, label, out_of, cols, lanes)``, kept in ``layout.cache``. A row that leaves more
        pending actions than the capacity (``layout.cache["actions"]``, 8 by default) raises here, naming the
        instrument and the row, before either engine runs: live refuses that update the same way. With ``rust``,
        the Rust engine computes the channels (``_rust_channels``); only a refused run steps the Python kernel, to
        name the same row in the same words."""
        if "adjust" in layout.cache:
            return layout.cache["adjust"]
        n = len(layout.arrays[0]) if layout.arrays else 0
        if layout.kind is None:
            present, label = [np.arange(n)], np.arange(n)
            out_of = np.arange(n)
        else:
            t, lane, cells = layout.engine
            present = engine_py.lane_cells(lane, layout.g.shape[1])
            label = np.arange(n) if cells is None else np.asarray(cells)  # each engine cell's row in the frame given
            out_of = label             # `out` is in the frame's row order
        cols = [[np.asarray(c)[p] for c in layout.arrays] for p in present]
        lanes = self._rust_channels(layout, present) if rust else None
        try:
            if lanes is None:  # the Python engine, or a Rust run refused: the same pass, for the same message
                lanes = engine_py.adjust_lanes(self.ir, layout.events, cols, layout.cache.get("actions"))
        except engine_py.ActionsFull as e:
            j = 0 if e.lane is None else e.lane
            who = "" if layout.kind is None else f"`{layout.g.lanes[j]}`'s "
            raise ValueError(f"`{self.name}`: on {who}row {int(label[present[j][e.row]])}, more than {e.capacity} "
                             "actions are announced and not yet effective: the adjust kernel holds "
                             f"{e.capacity} per instrument, live as in a backtest (design 0020); pass "
                             "`reserve_actions=` for more") from None
        layout.cache["adjust"] = (present, label, out_of, cols, lanes)
        return layout.cache["adjust"]

    def _rust_channels(self, layout: "Layout", present):
        """Design 0020: each lane's adjust kernel channels from the Rust engine, ``[None, roll, cash, step, gap]``
        per lane (what the checks read; ``gap`` None without a `gap` field), from a backtest of a program of `adjust` reads over the `actions` input
        and the time input it joins; None if the Rust engine refuses it (a row over the capacity)."""
        from . import engine_rust
        from .events import ADJUST, CASH, GAP, ROLL, STEP
        if self.ir.futures is not None:  # design 0038: a chain's roll may have no factor, which only a chain takes
            return None
        k = next(i for i, spec in enumerate(self.ir.events) if spec.decl.actions)
        prog = self.__dict__.get("_channels_program")
        if prog is None:
            import copy
            spec = self.ir.events[k]
            decl = copy.copy(spec.decl)
            decl.t_input = 0
            nodes = [Node("ev", (), (0.0, float(ADJUST), -1.0, float(c), 0.0), ty)
                     for c, ty in ((CASH, Price), (STEP, Ratio), (ROLL, Ratio))
                     + (((GAP, Price),) if decl.gaps else ())]
            mini = IR([self.ir.inputs[spec.decl.t_input]], nodes, list(range(len(nodes))), events=[EventSpec(decl, spec.nodes)])
            prog = self.__dict__["_channels_program"] = engine_rust.RustProgram(mini)
        tcol = [layout.arrays[self.ir.events[k].decl.t_input]]
        ev = {"events": [layout.events[k]], "actions": layout.cache.get("actions")}
        try:
            if layout.kind is None:
                out = prog.batch(tcol, **ev)
            else:
                t, lane, cells = layout.engine
                T, N = layout.g.shape
                out = prog.batch_panel_long(tcol, t, lane, N, T, cells, **ev)
        except RuntimeError as e:
            if "reserve_actions" in str(e):
                return None
            raise
        return [[None, out[2][p], out[0][p], out[1][p], out[3][p] if len(out) > 3 else None] for p in present]

    def _run(self, layout: "Layout", eng, outputs=None, absent_fills=None) -> np.ndarray:
        """``backtest``'s second step: the engine's raw outputs, (k, T) for one
        instrument, (k, R) for a panel (each long row's, in the long rows'
        order). ``eng`` is ``_engine(...)``'s module. ``outputs`` (output
        indices, design 0017 phase 5) keeps only those rows, in that order:
        a panel's are the only ones the engine stores (the long entry point's
        output selection), one instrument's are taken from the full run.
        ``absent_fills``: for a portfolio, a list that gets a panel's fills in
        instruments without a row (``Portfolio._absent_fills``). The hidden
        outputs (design 0024, D9) are counted here (W0921, W0922) and dropped."""
        if self.ir.hidden:
            n = self.ir.n_outputs
            if outputs is not None:
                outputs = [*outputs, *range(n, n + self.ir.hidden)]
            out = self._run_raw(layout, eng, outputs, absent_fills)
            self._cs_warnings(layout, out[len(out) - self.ir.hidden:])
            return out[:len(out) - self.ir.hidden]
        return self._run_raw(layout, eng, outputs, absent_fills)

    def _cs_warnings(self, layout: "Layout", hidden) -> None:
        """W0921 and W0922 (design 0024, D11): the groups a cross-sectional op couldn't serve, once per case with the
        count and the first timestamp. ``hidden``: the hidden outputs, one value per row (of the frame given)."""
        from . import cs_checks
        if layout.kind is None:
            index = layout.index
            row = np.arange(hidden.shape[1])
            index = None if index is None or isinstance(index, frames.Native) else index

            def at(r):
                return f"row {r}" if index is None else str(index[r])
        else:
            t, _, cells = layout.engine
            row = np.empty(hidden.shape[1], dtype=np.int64)  # each frame row's timestamp, as a grid row
            row[np.arange(len(t)) if cells is None else np.asarray(cells)] = t
            where = np.flatnonzero

            def at(r):
                return str(layout.long.level0[int(where(row == r)[0])])
        for message in cs_checks.messages(self.name, self.ir, hidden, row, at):
            warnings.warn(message, WeirWarning, stacklevel=engine_py._user_stacklevel())

    def _run_raw(self, layout: "Layout", eng, outputs=None, absent_fills=None) -> np.ndarray:
        """``_run`` with the hidden outputs, after the others."""
        program = self._program(eng)
        ev = {} if layout.events is None else {"events": layout.events}  # design 0023: each event input's table
        if self.ir.adjusted and layout.events is not None:  # design 0020: the capacity, checked before running
            self._adjust_lanes(layout, rust=eng is not None and eng.__name__.endswith("engine_rust"))
            ev["actions"] = layout.cache.get("actions")
        if absent_fills is not None and layout.kind is not None:
            ev["absent_fills"] = absent_fills
        if layout.kind is None:
            out = program.batch(layout.arrays, **ev)
            return out if outputs is None else out[np.asarray(outputs, dtype=np.intp)]
        t, lane, cells = layout.engine
        T, N = layout.g.shape
        if outputs is None:  # exactly the call a backtest makes
            out = program.batch_panel_long(layout.arrays, t, lane, N, T, cells, **ev)  # (k, R), timestamp-major
        else:
            out = program.batch_panel_long(layout.arrays, t, lane, N, T, cells, outputs=outputs, **ev)
        return panel.from_engine(out, cells)  # (k, R): in the long rows' order

    def _backtest_panel(self, kind, data, cols, engine):
        """Many instruments (design 0004, D1/D2): a long frame indexed by
        (timestamp, instrument), or one wide frame per input. Each instrument
        runs on its own rows, with its own state. Returns a Series (a
        DataFrame for several outputs) indexed by (timestamp, instrument)."""
        res, layout = self._run_panel(kind, data, cols, engine)
        import pandas as pd
        index = layout.long.own_index
        if self.output_names is None:
            return pd.Series(res[0], index=index, name=self.name)
        return pd.DataFrame(res.T, columns=list(self.output_names), index=index, copy=False)

    def _panel_defaults(self, long, g) -> None:
        """Inputs a panel may leave out, added to ``long.src`` (strategies: the delisting flags)."""

    def _run_panel(self, kind, data, cols, engine, absent_fills=None):
        """The panel backtest proper: ``(outputs (k, R) per long row, the layout)``."""
        eng = _engine(engine, self.ir)
        self._program(eng)
        layout = self._prepare_panel(kind, data, cols, warn_level=5)
        out = self._run(layout, eng, absent_fills=absent_fills)  # (k, R): in the long rows' order
        self._data_warnings(layout)
        self._adjust_warnings(layout, out)
        return out, layout

    def _panel_warnings(self, g, stacklevel: int = 4) -> None:
        """W0901 (probably survivor-only data) and, for a program with `cs_*`
        ops, W0902 (cross-sections of fewer than 2 instruments on average)."""
        import warnings
        from .diagnostics import WeirWarning
        message = panel.survivor_only(g)
        if message:
            warnings.warn(message, WeirWarning, stacklevel=stacklevel)
        T, R = g.shape[0], len(g.t)
        compares = any(n.op in CS_OPS and n.op != "cs_account" for n in self.ir.walk())  # not just an account sum
        if compares and T and R / T < 2.0:
            warnings.warn(f"W0902: `{self.name}` compares instruments, but its cross-sections hold "
                          f"{R / T:.2f} instruments on average: `cs_*` ops only see instruments "
                          "present at exactly the same timestamp, so put the data on a common clock first",
                          WeirWarning, stacklevel=stacklevel)

    def _reject_universe(self, cols) -> None:
        """D4: a static universe list is how survivor-only universes get in."""
        u = cols.get("universe")
        if u is None or ("universe" in dict(self.inputs) and not isinstance(u, (list, tuple, set, frozenset))):
            return
        raise ValueError("`backtest` takes no static `universe=` list: a list chosen today (index members, "
                         "instruments that still trade) is lookahead along the instrument axis (survivorship). "
                         "Pass every instrument's rows, including those that delisted, and narrow the universe "
                         "inside the signal with a causal filter, e.g. "
                         "`cs_rank(x, among=rolling_mean(close * volume, 20) > 1e6)`")

    def _shape(self, out: np.ndarray, index, native: bool = True):
        """(k, T) engine output -> array / Series, or a DataFrame for several outputs.
        With ``native`` False (strategies), Polars / Arrow input still gives pandas."""
        if isinstance(index, frames.Native):
            if native:
                return frames.shape(index.kind, out, self.name, self.output_names)
            index = None
        if self.output_names is None:
            if index is not None:
                import pandas as pd
                return self._mark(pd.Series(out[0], index=index, name=self.name))
            return out[0]
        import pandas as pd
        # One block, no copy: the engine's (k, T) array is fresh and held by nothing else (audit S3)
        return self._mark(pd.DataFrame(out.T, columns=list(self.output_names), index=index, copy=False))

    def _mark(self, res):
        """A pandas result of a restated signal carries ``attrs["restated"]`` (design 0023, D6)."""
        if self.ir.restated:
            res.attrs["restated"] = True
        return res

    def _live_inner(self, clock, program):
        """The live signal a futures chain feeds (``weir.futures.LiveChain``), on ``program`` (an
        engine program on the chain's contract table)."""
        return LiveSignal(self, program.stream(), clock)

    def live(self, *, universe=None, engine: str | None = None, clock=None, contracts=None):
        """A streaming instance: call ``.update(...)`` once per tick, O(1) work per call.

        A futures program (design 0038) runs live on contract bars:
        ``live.update(t, bars={"NQZ26": {...}, "NQH27": {...}})``, with the
        spec's contract table (``contracts=`` gives another; provisional, as
        ``futures=`` is); see :class:`weir.futures.LiveChain`.

        With ``universe=[...]``, a live panel on many instruments (design
        0004, D6): ``update(t, {instrument: row})`` takes one cross-section,
        ``add`` lists an instrument, ``log`` records what each cross-section
        contained, and ``assembler(...)`` takes per-instrument ticks. See
        :class:`weir.live.LivePanel`.

        A signal with an event input (design 0023) takes its events between
        updates with ``live.event(name, [instrument,] known_at=..., **fields)``;
        ``live.log`` and ``live.event_log`` replay it:
        ``backtest(live.log, **live.event_log)`` reproduces every output.

        ``clock`` (design 0023, D3): for a signal with an event input, a
        function returning the time now (seconds since the epoch, as
        ``time.time``, the default, or a datetime); an ``update(t)`` it says
        came before the row's end warns W0919, once."""
        if self.futures is not None:
            if universe is not None:
                raise ValueError(f"`{self.name}` trades one futures chain: a live panel isn't supported")
            from . import futures
            return futures.live(self, engine, clock, contracts)
        program = self._program(_engine(engine, self.ir))
        if universe is not None:
            from .live import LivePanel
            return LivePanel(self, program.panel_stream(), universe, clock)
        return LiveSignal(self, program.stream(), clock)

    # --- saving: a file for Rust's `Program::load` (design 0006) ------------
    def saved_ir(self, contracts=None) -> str:
        """The program as IR 7 text, exactly what :meth:`save` writes.

        The text is the compiled program (the same node lines the engines
        run) after declaration lines naming the signal, each input (its unit,
        ``time`` for a timestamp, ``tick=p/q`` for a fixed-point price) and
        each output. Rust loads it with ``weir_signals::Program::load`` or
        ``Program::from_ir``, and the ``weir-run`` example binary runs it.

        Raises :class:`WeirError` (W0501) for a strategy with
        ``Capacity(open_from="fill_bar")``, a lookahead only a backtest may
        measure (design 0021, D1). Cross-sectional (panel) programs save like any
        other; their node lines include IR 6's ``lanes 1``, and Rust runs them
        with ``Program::backtest_panel`` and ``PanelStream``. A panel
        strategy's account total is IR 8, a portfolio (design 0015) IR 9 and
        a broker with two exit slots (design 0016) IR 10, a portfolio on a tick
        grid IR 11, and a program with a timeframe (design 0018) IR 12, with
        its calendar tables over their whole stated range (IR 13 if it reads
        ``fresh``), and a program with an operator of design 0019
        (``rolling_median``, ``rolling_corr``, ...) IR 14, a strategy with
        ``capacity=`` (design 0021) IR 15, one with margin or financing
        (design 0022) IR 16, one with an event input (design 0023) IR 17, one
        with stop entries, expiry or cancel (design 0036) IR 19, one with an
        operator of design 0040 (``%``, ``round``, ``valuewhen``, ...) IR 20,
        one with percent costs (design 0039) IR 21, one with trade management
        (design 0036, phase 2) IR 22 and one with costs as series or
        timetables (design 0039, phase 2) IR 23, and one with account rules
        (design 0037, phase 2) IR 25, whatever else they have; every other
        program is IR 7. A program with calendar fields is IR 24
        (LUC-119, :data:`CALENDAR_IR_VERSION`): the file carries each time
        zone's UTC offsets and each session calendar over 1970-2099, the Rust
        engine computes the fields from them, and the file's fingerprint is
        the program's here. A program that trades a futures chain (design
        0038, phase 3) is IR 26, with its contract table: ``contracts``
        (a contract table, as ``live(contracts=)`` takes it; provisional, as
        ``futures=`` is), or the spec's listing from 2000 to 2035 on its
        calendar. A portfolio with ``absent="hold"`` (LUC-176) and a strategy
        with capacity, funding and a stop, target or breakeven (LUC-178) are
        IR 27, and a strategy with a size series, ``size_at="decision"`` or
        ``lot=`` (design 0036, phase 3) is IR 29, and one whose rules read
        their ``Trade`` (its phase 4) IR 30. One that adds to a position or
        closes it in parts (its phase 5) is IR 31, whatever else they have. A strategy or
        portfolio with ``dividends="cash"`` (design 0020, phase 4) is IR 28
        unless it has one of these. A program with a cross-sectional
        operator of design 0024 (``cs_bucket``, ...) is IR 32. A strategy whose
        orders are delayed (design 0026's stress) is IR 33, whatever else it has;
        one that fills at the worst price is refused (W0501). A program with
        ``min_count=`` or one of those operators has outputs named
        ``_cs_check0``, ... after its own: the group sizes, and whether each
        regression was solved, which a backtest here reads for its warnings
        (W0921, W0922) and drops."""
        self._check_saveable()
        table = self._saved_table(contracts)
        if self.ir.derived:
            return self._calendar_saved_text(table)
        version = (STRESSED_IR_VERSION if self.ir.stressed
                   else CS_RESEARCH_IR_VERSION if self.ir.cs_research
                   else SCALING_IR_VERSION if self.ir.scaling
                   else TRADE_IR_VERSION if self.ir.trade_state
                   else SIZING_IR_VERSION if self.ir.sizing
                   else DIVIDENDS_IR_VERSION if self.ir.dividends or self.ir.gaps  # design 0020, phases 4 and 5
                   else CORRECTED_IR_VERSION if self.ir.corrected
                   else FUTURES_IR_VERSION if self.ir.futures is not None
                   else ACCOUNT_RULES_IR_VERSION if self.ir.account_rules
                   else COST_SERIES_IR_VERSION if self.ir.cost_series
                   else MANAGEMENT_IR_VERSION if self.ir.management
                   else PERCENT_COSTS_IR_VERSION if self.ir.percent_costs
                   else OPERATORS_IR_VERSION if self.ir.operators_0040
                   else ENTRY_ORDERS_IR_VERSION if self.ir.entry_orders
                   else ADJUSTED_IR_VERSION if self.ir.takes_actions or self.ir.splits
                   else EVENTS_IR_VERSION if self.ir.events
                   else MARGIN_IR_VERSION if self.ir.margin
                   else CAPACITY_IR_VERSION if self.ir.capacity
                   else ROLLING_IR_VERSION if self.ir.rolling_0019
                   else self.ir.timeframes_version if self.ir.timeframes
                   else TICKED_PORTFOLIO_IR_VERSION if self.ir.ticked_portfolio
                   else TWO_EXITS_IR_VERSION if self.ir.two_exits else PORTFOLIO_IR_VERSION if self.ir.portfolio
                   else ACCOUNT_IR_VERSION if self.ir.account else SAVED_IR_VERSION)
        return self._saved_text(version, table)

    def _saved_table(self, contracts):
        """The contract table a saved futures program carries (design 0038, phase 3): ``contracts``, or the
        program's own (None: ``node_lines`` uses ``weir.futures.program_table``)."""
        if contracts is None:
            return None
        if self.ir.futures is None:
            raise TypeError(f"`{self.name}` doesn't trade futures: `contracts=` is for a futures program's table")
        from . import futures as wf
        names, last, first = wf.table_arrays(contracts)
        root = getattr(contracts, "attrs", {}).get("root") if hasattr(contracts, "attrs") else None
        if root is not None and root != self.ir.futures.spec.root:
            raise ValueError(f"the contract table is {root}'s, but `{self.name}` trades {self.ir.futures.spec.root}")
        return names, last, first

    def _saved_text(self, version, table=None) -> str:
        """The saved form under the header ``weir-ir <version>``."""
        from . import __version__
        lines = [f"weir-ir {version}", f"writer weir-signals {__version__}",
                 f"signal {'_'.join(self.name.split()) or 'signal'}"]
        for i, (name, ty) in enumerate(self.inputs):
            line = f"input {i} {name} {_unit_token(ty)}"
            if ty.is_time:
                line += " time"
            if ty.tick is not None:
                line += f" tick={ty.tick.numerator}/{ty.tick.denominator}"
            lines.append(line)
        if self.output_names is None:
            outputs = [("value", self.output_type)]
        else:
            outputs = list(self.output_type.items())
        lines += [f"output {j} {name} {_unit_token(ty)}" for j, (name, ty) in enumerate(outputs)]
        n = len(outputs)  # the hidden outputs (design 0024): counts, each a ratio
        lines += [f"output {n + j} {name} Ratio" for j, name in enumerate(self.ir.output_labels(()))]
        return "\n".join(lines + self.ir.node_lines(table)) + "\n"

    def _calendar_saved_text(self, table=None) -> str:
        """IR 24's saved form of a program with calendar fields (LUC-119): ``to_text()``'s declaration and node
        lines, with the lines the Rust engine needs to compute the fields (``label``, ``zone``, ``sessions``,
        ``derived``) among the declarations, where the fingerprint doesn't read them."""
        from . import __version__
        from . import calendars as cals
        version = (STRESSED_IR_VERSION if self.ir.stressed  # design 0026: IR 33
                   else CS_RESEARCH_IR_VERSION if self.ir.cs_research  # design 0024: IR 32
                   else SCALING_IR_VERSION if self.ir.scaling  # design 0036, phase 5: IR 31
                   else TRADE_IR_VERSION if self.ir.trade_state  # design 0036, phase 4: IR 30
                   else SIZING_IR_VERSION if self.ir.sizing  # its phase 3: IR 29
                   else DIVIDENDS_IR_VERSION if self.ir.dividends or self.ir.gaps  # design 0020, phases 4 and 5: IR 28
                   else CORRECTED_IR_VERSION if self.ir.corrected  # LUC-176, LUC-178: IR 27
                   else FUTURES_IR_VERSION if self.ir.futures is not None  # design 0038: IR 26
                   else ACCOUNT_RULES_IR_VERSION if self.ir.account_rules else CALENDAR_IR_VERSION)  # 0037: IR 25
        lines = [f"weir-ir {version}", f"writer weir-signals {__version__}",
                 f"signal {'_'.join(self.name.split()) or 'signal'}", *self.ir.declarations()]
        names = ["value"] if self.output_names is None else list(self.output_type)
        lines += [f"label {j} {name}" for j, name in enumerate(names) if name != f"out{j}"]
        sessions = ("session_end", "to_session_end")
        zones, tables = [], []
        for fld, key, _ in self.ir.derived:
            seen = tables if fld in sessions else zones
            if key not in seen:
                seen.append(key)
        for i, tz in enumerate(zones):
            lines += cals.zone_lines(tz, i)
        for i, key in enumerate(tables):
            lines += cals.session_lines(key, i)
        first = len(self.ir.inputs) - len(self.ir.derived)
        for k, (fld, key, src) in enumerate(self.ir.derived):
            kind, idx = ("sessions", tables.index(key)) if fld in sessions else ("zone", zones.index(key))
            lines.append(f"derived {first + k} {fld} {src} {kind} {idx}")
        return "\n".join(lines + self.ir.node_lines(table)) + "\n"

    def save(self, path, contracts=None) -> None:
        """Save the compiled program to ``path`` (conventionally ``name.weir-ir``)
        for the Rust engine: ``weir_signals::Program::load(path)`` runs it with no
        Python in the process, bit for bit the same as ``backtest`` and ``live``
        here. See :meth:`saved_ir` for the format and what can't be saved;
        ``contracts`` is a futures program's contract table (provisional, as
        ``futures=`` is)."""
        text = self.saved_ir(contracts)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def _check_saveable(self) -> None:
        if self.ir.restated:  # design 0023, D6: live never sees restated values
            raise WeirError([Diagnostic(
                "W0221", f"`{self.name}` can't be saved: its results come from a `vintage=\"restated\"` event "
                         "table (`restated=\"allow\"`)",
                next((d.loc for _, d in self.event_inputs if d.restated), None), "not point in time",
                ["restated values are final figures stamped with the first print's time; live never sees them, so "
                 "a saved program would trade on numbers that don't exist yet",
                 "save the signal built on a point-in-time table (`vintage=\"pit\"`)"])])
        if any(n.op == "broker" and engine_py.broker_capacity(n.params) and float(n.params[20]) == 1.0
               for n in self.ir.walk()):
            # design 0021, D1: a saved file runs live from Rust and C, where nothing could refuse it
            raise WeirError([Diagnostic(
                "W0501", f"`{self.name}` can't be saved: it has `Capacity(open_from=\"fill_bar\")`",
                self._arg_loc("capacity"),
                "backtest only",
                ["`open_from=\"fill_bar\"` caps fills at the open by the fill bar's own volume, traded after the "
                 "open: a lookahead that only a backtest may measure (design 0021, D1), so it is never saved",
                 "save the strategy with the default `open_from=\"decision\"`"])])
        if any(n.op == "broker" and engine_py.broker_worst_fill(n.params) for n in self.ir.walk()):
            raise WeirError([Diagnostic(  # design 0026, D6: as above, a saved file runs live from Rust and C
                "W0501", f"`{self.name}` can't be saved: it fills at each bar's worst price", None, "backtest only",
                ["the worst fill is a bound that only a backtest may measure: it reads the fill bar's high and low, "
                 "known only when the bar has closed (design 0026, D6)",
                 "save the strategy itself, not its stressed copy"])])

    def explain(self) -> str:
        """Human-readable IR with units and the live state footprint."""
        ins = ", ".join([f"{n}: {t.name}" for n, t in self.inputs] + [f"{n}: Events" for n, _ in self.event_inputs])
        out = [f"signal {self.name}({ins}) -> {self._ret_name()}"]
        names = [n for n, _ in self.ir.inputs]
        for spec in self.ir.events:  # design 0023: each event input's program, run once per event
            d = spec.decl
            out.append(f"  events {d.name} ({d.describe()}): once per event")
            ev_names = [n for n, _ in d.fields] + [f"{d.name}.known_at", f"{d.name}.period"]
            self._explain_nodes(spec.nodes, out, "  | ", lambda j, ev_names=ev_names: ev_names[j])
        if self.ir.restated:
            out.append("  # restated: computed from a vintage=\"restated\" table, not point in time "
                       "(restated=\"allow\"); save() refuses it (W0221)")
        self._explain_nodes(self.ir.nodes, out, "  ", lambda j: names[j],
                            [d.name for _, d in self.event_inputs])
        if self.output_names is None:
            out.append(f"  return %{self.ir.output}")
        else:
            out.append("  return " + ", ".join(f"{n}=%{i}" for n, i in zip(self.output_names, self.ir.outputs)))
        floats = self.ir.state_floats
        windowed = sorted({_public_name(n) for n in self.ir.walk()
                           if n.op in ("rord", "trord", "rmdev", "rwsum", "rmom")})
        work = "O(1) amortised work per tick" if self.ir.time_windows else "O(1) work per tick"
        if windowed:  # design 0019: a memmove of the sorted window, or a pass over the ring
            work = f"O(1) amortised work per tick, O(n) for {', '.join(f'`{w}`' for w in windowed)}"
        if self.ir.time_windows:
            k = self.ir.time_windows
            out.append(f"live state: {floats} floats ({floats * 8} bytes), plus 2 floats per tick inside "
                       f"{'the time window' if k == 1 else f'each of the {k} time windows'}; {work}")
        else:
            out.append(f"live state: {floats} floats ({floats * 8} bytes), {work}")
        if self.ir.ta:
            from .ta import __version__ as ta_version
            out.append(f"weir.ta {ta_version}: {', '.join(self.ir.ta)}")
        return "\n".join(out)

    @staticmethod
    def _explain_nodes(nodes, out: list, indent: str, input_name, event_names=()) -> None:
        def num(p):
            return str(p) if isinstance(p, int) else (str(int(p)) if p.is_integer() else repr(p))

        for i, n in enumerate(nodes):
            if n.op == "input":
                rhs = f"input {input_name(int(n.params[0]))}"
            elif n.op == "ev":  # design 0023: a bar-clock read of an event input
                from .events import ADJUST_CHANNELS, AT_OPEN, KIND_NAMES
                k, kind, node, w, mode = n.params
                head = f"ev[{event_names[int(k)] if int(k) < len(event_names) else int(k)}"
                head += ".at_open]" if int(mode) == AT_OPEN else "]"
                name = KIND_NAMES[int(kind)]
                if name == "held":
                    rhs = f"{head}(e%{int(node)})"
                elif name == "new_sum":
                    rhs = f"{head}.new_sum(e%{int(node)})"
                elif name == "count":
                    rhs = f"{head}.count({'' if w == 0.0 else num(w) + 'us'})"
                elif name == "adjust":  # design 0020: the adjust kernel's channel
                    rhs = f"{head}.adjust({ADJUST_CHANNELS[int(w)]})"
                else:
                    rhs = f"{head}.{name}"
            elif n.op == "evper":
                which = "latest" if n.params[1] else "first"
                rhs = (f"{which}(%{n.args[0]})" if n.params[0] == 0.0
                       else f"period_ago(%{n.args[0]}, {num(n.params[0])}, {which})")
            elif n.op == "const":
                rhs = f"const {n.params[0]!r}"
            elif n.op == "scan":
                args = ", ".join(f"%{a}" for a in n.args)
                inits = ", ".join(("True" if p else "False") if t.is_bool else num(p)
                                  for p, t in zip(n.params, [n.body.nodes[j].ty for j in range(n.body.n_state)]))
                clock = ""
                if n.gate is not None:
                    from .timeframes import clock_label
                    g = nodes[n.gate]
                    clock = f"[{clock_label(g.params)}]"
                rhs = f"scan{clock}({args}; init {inits})"
            elif n.op == "slot":
                rhs = f"output {int(n.params[0])} of %{n.args[0]}"
            elif n.op == "tf":
                from .timeframes import KINDS, SO_FAR, VALUE_KINDS, clock_label
                kind, label = KINDS[int(n.params[0])], clock_label(n.params)
                head = f"so_far[{label}]" if n.params[1] == SO_FAR else f"tf[{label}]"
                rhs = f"{head}.{kind}(%{n.args[0]})" if kind in VALUE_KINDS else f"{head}.{kind}"
            elif n.op in ROLLING_0019 or n.op in ("rmom", "rargext"):
                clock = ""
                if n.gate is not None:
                    from .timeframes import clock_label
                    clock = f"[{clock_label(nodes[n.gate].params)}]"
                rhs = _explain_windowed(n, num, clock)
            else:
                args = ", ".join(f"%{a}" for a in n.args)
                ps = ", ".join(num(p) for p in n.params)
                clock = ""
                if n.gate is not None:
                    from .timeframes import clock_label
                    g = nodes[n.gate]
                    clock = f"[{clock_label(g.params)}]"
                rhs = f"{n.op}{clock}({args}{', ' + ps if ps else ''})"
            unit = n.ty.name + (" (ticks)" if n.ty.tick is not None else "")
            out.append(f"{indent}%{i:<3} = {rhs:<34} : {unit}")
            if n.body is not None:
                k = n.body.n_state
                caps = n.args

                def body_name(j, k=k, caps=caps):
                    return f"prev{j}" if j < k else f"outer %{caps[j - k]}"

                inner = indent + "  | "
                Signal._explain_nodes(n.body.nodes, out, inner, body_name)
                out.append(f"{inner}yield " + ", ".join(f"%{o}" for o in n.body.outputs))

    def _ret_name(self) -> str:
        if self.output_names is None:
            return self.output_type.name
        return "{" + ", ".join(f"{n}: {t.name}" for n, t in self.output_type.items()) + "}"

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir signal {self.name}({ins}) -> {self._ret_name()}, {len(self.ir.nodes)} nodes>"


def _explain_windowed(n, num, clock) -> str:
    """``explain()``'s line for a windowed operator of design 0019 or 0040, e.g.
    ``rolling_quantile(%3, 20, 0.9, linear)`` or ``rolling_skew(%3, 20)``."""
    p = n.params
    if n.op in ("rmom", "rargext"):
        return f"{_public_name(n)}{clock}(%{n.args[0]}, {num(p[0])})"
    if n.op in ("rord", "trord"):
        kind = int(p[0])
        window = num(p[1]) if n.op == "rord" else f"{num(p[1])}us, t=%{n.args[1]}"
        name = ("rolling_median", "rolling_quantile", "rolling_rank")[kind]
        extra = ""
        if kind == 1:
            extra = f", {num(p[2])}, {INTERPOLATIONS[int(p[3])]}"
        elif kind == 2:
            extra = f", {RANK_METHODS[int(p[4])]}" + ("" if p[5] else ", descending") + (", pct" if p[6] else "")
        return f"{name}{clock}(%{n.args[0]}, {window}{extra})"
    if n.op in ("rco", "trco"):
        window = num(p[1]) if n.op == "rco" else f"{num(p[1])}us, t=%{n.args[2]}"
        x = f"%{n.args[1]}" if p[2] else "row" if n.op == "rco" else "time"
        return f"rolling_{CO_KINDS[int(p[0])]}{clock}(y=%{n.args[0]}, x={x}, {window})"
    if n.op == "rmdev":
        return f"rolling_meandev{clock}(%{n.args[0]}, {num(p[0])})"
    weights = ", ".join(num(w) for w in p[1:]) if len(p) <= 9 else f"{len(p) - 1} weights"
    return f"rolling_weighted{clock}(%{n.args[0]}, [{weights}])"


def _unit_token(ty: Type) -> str:
    """A unit as one token for a saved file: the annotation's name where there
    is one (``Price``, ``Ratio``, ``Time``, ...), else the unit's algebraic
    name (``price/volume``). A tick is declared separately."""
    base = Type(ty.kind, ty.dims) if ty.tick is not None else ty
    for name, t in ANNOTATION_TYPES.items():
        if t == base:
            return name
    return "".join(base.name.replace("\u00b7", "*").split())


def _floats(values) -> list:
    """One tick's values as floats; None is a blank, as in a backtest's column."""
    try:
        return list(map(float, values))
    except TypeError:
        return [math.nan if v is None else float(v) for v in values]


class LiveSignal(EventsMixin):
    def __init__(self, signal: Signal, stream, clock=None):
        self.signal = signal
        self._stream = stream
        self._names = [n for n, _ in signal.inputs]
        self._times = [i for i, (_, ty) in enumerate(signal.inputs) if ty.is_time]
        self._ticks = [(i, ty.tick) for i, (_, ty) in enumerate(signal.inputs) if ty.tick is not None]
        # the inputs whose values a backtest checks beyond being a number: each value's check, as (value, name, row)
        self._checked = [(i, panel.category_code) for i, (_, ty) in enumerate(signal.inputs) if ty.is_category]
        if signal.ir.splits:
            from .orders import CASH_INPUT, SPLIT_INPUT, cash_value, split_value
            self._checked += [(i, split_value) for i, n in enumerate(self._names) if n == SPLIT_INPUT]
            if signal.ir.dividends:
                self._checked += [(i, cash_value) for i, n in enumerate(self._names) if n == CASH_INPUT]
        self._converts = bool(self._times or self._ticks or self._checked)
        self._told: set = set()  # the codes about how its data is laid out that a warmup has shown
        self._row = 0
        self._events = None
        self._watch = signal.ir.adjusted  # design 0020: the runtime checks, on each row (W0217, W0218)
        if signal.event_inputs:  # design 0023, phase 2: events between updates, and a log that replays them
            from .live import LiveEvents
            self._events = LiveEvents(signal, clock)
        self._logs = bool(signal.event_inputs or signal.ir.splits)
        if self._logs:  # design 0020, phase 3: the `_split` each row used, replayable
            self._log = {n: [] for n in self._names}

    def update(self, *values, **named):
        """Feed one tick; returns the signal value for that tick, or a dict
        of name -> value for a signal with several outputs."""
        if named:
            try:
                values = tuple(named[n] for n in self._names)
            except KeyError as e:
                raise KeyError(f"missing input {e.args[0]!r}; `{self.signal.name}` needs {self._names}") from None
        elif len(values) != len(self._names):
            raise TypeError(f"`{self.signal.name}` needs {len(self._names)} values per tick: {self._names}")
        if self._converts:  # convert at the boundary; nothing has changed yet
            values = list(values)
            for i in self._times:
                values[i] = clock.scalar_us(values[i], self._names[i])
            for i, check in self._checked:
                values[i] = check(values[i], self._names[i], self._row)
            logged = _floats(values) if self._logs else None  # what isn't a number is refused here
            for i, tick in self._ticks:
                values[i] = ticks.tick_count(values[i], tick, self._names[i], row=self._row)
        elif self._logs:
            logged = _floats(values)
        if self.signal.ir.derived:
            row = [np.array([v]) for v in _floats(values)]
            values = list(values) + [float(c[0]) for c in self.signal._derived_columns(row)]
        now = self._events.now() if self._events is not None else None
        # The engine rejects a timestamp older than the last one before any kernel runs (#3).
        outs = self.signal.output_names
        r0 = self._stream.adjust_state().rolled() if self._watch and self.signal.ir.splits else None
        run = self._stream.update if outs is None else self._stream.update_all
        try:
            out = run(values)
        except TypeError:  # a value the engine can't read, so nothing has changed; None is a blank, as in a column
            if not any(v is None for v in values):
                raise
            values = [math.nan if v is None else v for v in values]
            out = run(values)
        if outs is not None:
            out = dict(zip(outs, out))
        self._row += 1
        if self._logs:
            for n, v in zip(self._names, logged):
                self._log[n].append(v)
        if self._watch:
            st = self._stream.adjust_state()
            step = st.s if r0 is None else float(_actions().roll_steps(r0, st.rolled())[0])  # design 0020, phase 3
            self._watch_row(st, st.d, step, values, [out[self.signal.output_names[j]]
                                                     for j in self.signal._exposed_outputs()], self._row - 1)
        if self._events is not None:
            self._sync()
            self._contract(now)
        return out

    def _warmup_state(self) -> tuple:
        """What a refused warmup puts back beside the stream (``LivePanel._warmup_state``)."""
        return list(self._log.values()) if self._logs else [], {"_row": self._row}

    def _watch_row(self, state, cash, step, values, exposed, row) -> None:
        """Design 0020: W0218 for a dividend on this row that can't be applied, W0217 for a split or roll on a
        held position or a waiting order, as a backtest's checks find them (``actions.watch``, its memory in the
        lane's adjust kernel ``state``, which snapshots keep); one warning per row."""
        from . import actions
        from .live import _iso_us
        sig = self.signal
        close = sig._adjust_close()
        c = None if close is None else float(sig._close_prices(np.array([values[close[0]]], dtype=np.float64),
                                                                   close[1])[0])
        e = float(sig._exposure(exposed)[0]) if exposed else math.nan
        bad, across = actions.watch(state, cash, step, c, e)
        if not (bad or across):
            return
        t = [values[i] for i in self._times]
        at = f"the row at {_iso_us(float(t[0]))}" if t else f"row {row}"
        if bad:
            warnings.warn(actions.dividend_warning(sig.name, f"the dividend on {at} was"), WeirWarning,
                          stacklevel=engine_py._user_stacklevel())
        if across:
            warnings.warn(actions.split_warning(sig.name, f"a split or roll (on {at})"), WeirWarning,
                          stacklevel=engine_py._user_stacklevel())

    # --- event inputs (design 0023, phase 2) -------------------------------------------
    def event(self, name, /, *, known_at, period=None, revision=None, **fields) -> None:
        """Push one event of the event input ``name`` (design 0023, D10): ``known_at`` (a datetime, or whole
        microseconds; a date with ``dates="end"``), each declared field (None for a missing value), and
        ``period`` / ``revision`` when declared. It produces no output: it is visible from the first ``update``
        whose row ends at or after ``known_at + delay``. It is late (W0917, ``late_events``), and applied at the
        next update at that row's end, when pushed after a row whose end had already reached it, or, for a
        program that reads ``at_open``, after the next row opened (the live clock says when). ``known_at`` must
        not go back within an input; a rejected push changes nothing."""
        k, known, values = self._need_events().parse(name, None, known_at, period, revision, fields)
        self._stream.push_event(k, known, values)
        self._events.pushed(k, None, known, values)
        self._sync()

    @property
    def log(self):
        """A signal with an event input, or a strategy whose broker splits (design 0020, phase 3, with the ``_split``
        each row used): every tick fed so far, as a pandas DataFrame with a column per input (a timestamp in
        microseconds, a ticked price as given); ``signal.backtest(live.log, **live.event_log)`` reproduces every
        output bit for bit. It grows with every tick: the replay needs all of it."""
        import pandas as pd
        if not hasattr(self, "_log"):
            self._need_events()
        return pd.DataFrame({n: np.array(v, dtype=np.float64) for n, v in self._log.items()})

    def warmup(self, data=None, **cols):
        """Feed history tick by tick (e.g. at start of day) to fill windows; returns
        those outputs (a DataFrame for a signal with several outputs). A signal with
        an event input takes each input's table by name, as ``backtest`` does: each
        event is pushed just before the first row whose end reaches it, the rest
        after the last row. A history it refuses leaves the live signal as it was: it
        keeps a copy of the state while it runs, so feed one bar with ``update``."""
        with self._undone_if_refused():
            out, index, _ = self._feed(data, cols)
            return out[0] if self.signal.output_names is None else self.signal._shape(out, frames.labels(data, index))

    @property
    def overflowed(self) -> int:
        """Number of fixed-point results that overflowed on this stream so far."""
        return getattr(self._stream, "overflowed", 0)

    # --- restarts (design 0006, D7) ---------------------------------------------
    def state_bytes(self) -> bytes:
        """The live state as bytes: a snapshot. :func:`weir.load_state` turns it
        back into a live signal that continues bit for bit as this one would,
        so a process can restart without replaying history. The bytes are the
        same from either engine and from Rust's ``Stream::snapshot``, and
        Rust's ``Stream::restore`` reads them (with the program from
        :meth:`Signal.save`); the format is in ``docs/rust.md``. With an
        event input, the queued events are state too; the logs aren't (a
        restored live signal's start empty)."""
        return self._stream.snapshot()

    def save_state(self, file) -> None:
        """Write :meth:`state_bytes` to ``file``: a path (written to a
        temporary file first, then renamed, so a crash never leaves half a
        snapshot) or a binary file object."""
        from .live import write_state
        write_state(file, self.state_bytes())

    def _feed(self, data, cols):
        tables = None
        if self._events is not None:
            from .live import _splitting, set_aside, untold, used
            if self.signal.ir.adjusted and not _splitting(self) and cols.get("actions") is not None and used(self) \
                    and getattr(self.signal, "futures", None) is None:  # design 0020: not those it has been told already
                from .orders import _quiet_events  # one that splits did it with its splits (`_warmup_splits`)
                cols = {**cols, "actions": untold(self, _quiet_events(cols["actions"]))}
            cols, tables = self.signal._split_events(cols, single=True)
            tables = [set_aside(self, k, tb) for k, tb in enumerate(tables)]
        arrays, index, src = self.signal._read(data, cols)
        categories.check(self.signal, arrays, src, tables, live=True)
        found = checks.given(self.signal.name, self.signal.inputs, src, index, arrays, self.signal._fills_bars)
        if self.signal.ir.splits:
            from .orders import check_split_column
            check_split_column(self.signal, arrays)
        r0 = self._stream.adjust_state().rolled() if self._watch and self.signal.ir.splits else None
        # the engine checks the timestamps continue from the last tick
        out = (self._stream.feed(arrays) if tables is None
               else self._stream.feed(arrays, [("global", tb) for tb in tables]))
        out = out[:self.signal.ir.n_outputs]  # without the hidden outputs (design 0024, D9)
        if self._watch:  # design 0020: each row fed, as `update` checks it
            st, exposed = self._stream.adjust_state(), self.signal._exposed_outputs()
            for r, (d, step, *roll) in enumerate(self._stream.adjust_fed):
                if r0 is not None:  # design 0020, phase 3: a broker that splits is exposed to the rolls alone
                    step, r0 = float(_actions().roll_steps(r0, roll)[0]), roll
                self._watch_row(st, d, step, [c[r] for c in arrays], [out[j][r] for j in exposed], self._row)
        self._row += out.shape[1]
        if hasattr(self, "_log"):
            for (n, ty), arr in zip(self.signal.inputs, arrays):
                self._log[n] += ticks.prices(arr, ty.tick).tolist() if ty.tick is not None else list(map(float, arr))
        if tables is not None:
            for k, tb in enumerate(tables):
                if self._events.decls[k].actions:
                    for i in range(len(tb)):
                        self._events.pushed(k, None, tb.known_at[i], tb.values(i))
            self._sync()
        self.signal._given_warnings(found, True, index, self._told)
        if out.shape[1]:  # W0983 reads how a column begins: only the first history does
            self._told.add("W0983")
        return out, index, arrays


def _actions():
    from . import actions
    return actions


def signal(fn=None, *, name: str | None = None, futures=None):
    """Compile a Python function into a Weir signal.

    Inputs must be annotated with units (``Price``, ``Volume``, ``Notional``,
    ``Ratio``, ``Bool``). The function runs once at decoration time to build
    and check the expression graph; it never sees data.

    ``futures``: a ``weir.futures.Futures`` (design 0038): the signal runs on
    a futures chain (``backtest(chain)``), whose stage gives the held
    contract's bars and its rolls to ``adjusted()``. **Provisional:** it may
    change in a 1.x feature release; saved futures programs keep working.
    """
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Signal(f, name, annotation_locals=annotation_locals, futures=futures)
        except WeirError as e:
            # drop the compiler's internal frames: the report already points at user code
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)
