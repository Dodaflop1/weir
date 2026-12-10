"""The ``@signal`` decorator: trace -> type-check -> lower to IR -> run.

1. **Trace.** The decorated function is called once with symbolic inputs.
   Every operator builds a node and checks it (units, lookahead, windows).
2. **Report.** If anything failed, all diagnostics are raised together.
3. **Lower.** The expression graph becomes a flat, topologically sorted IR.
   Identical sub-expressions are merged (CSE) and constant expressions folded.
4. **Run.** The same IR drives both schedules of the same kernels:
   ``.backtest()`` (column at a time) and ``.live()`` (one tick at a time).
"""

from __future__ import annotations

import ast
import difflib
import inspect
import math
import sys
import textwrap
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import clock, engine_py, frames, panel, ticks
from .diagnostics import Diagnostic, Loc, WeirError
from .expr import (_TA_USES, _TIME_INPUTS, _TRACES, CALENDAR_FIELDS, CO_KINDS, INTERPOLATIONS, RANK_METHODS, ROLLING_0019,
                   TIMEZONES, Expr, _as_float, _poison, _tick_mismatch, _tick_size_error, report)
from .units import ANNOTATION_TYPES, Ratio, Type, tick_text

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
    # a panel strategy's account total (design 0004, phase 5): (x, -, -), params (n_sleeves, sleeve); IR 8
    "cs_account": 3,
    # a higher timeframe's accessor (design 0018): (x, t), params (kind, mode, period, origin, bar, table)
    "tf": 2,
    # design 0019 (IR 14; see `expr.ROLLING_0019`): order statistics (x [, t]), co-moments and regression
    # (y, x [, t]; x a constant NaN without `x=`), mean deviation, weighted sums
    "rord": 1, "trord": 2, "rco": 2, "trco": 3, "rmdev": 1, "rwsum": 1,
}
CS_OPS = {op for op in ARITY if op.startswith("cs_")}
STATELESS = {"neg", "abs", "sign", "log", "exp", "sqrt", "not", "isnan", "pow", "add", "sub", "mul", "div",
             "min2", "max2", "gt", "ge", "lt", "le", "eq", "ne", "and", "or", "where"}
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
          "rwsum": lambda p: 2 * p[0] + 2, "trord": lambda p: 1, "trco": lambda p: 11}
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
        parts = [n.op, str(len(n.args)), *map(str, n.args), str(len(params)), *map(repr, params)]
        if n.gate is not None:
            parts += ["on", str(n.gate)]
        lines.append(indent + " ".join(parts))
        if n.body is not None:
            lines.append(indent + "{")
            _emit(n.body.nodes, lines, indent + "  ")
            lines.append(indent + "  " + " ".join(["yield", str(len(n.body.outputs)), *map(str, n.body.outputs)]))
            lines.append(indent + "}")


@dataclass
class IR:
    inputs: list   # [(name, Type)]: the signal's inputs, then one per derived calendar column
    nodes: list    # [Node], topologically sorted
    outputs: list  # node indices, one per signal output
    # Calendar fields (#3), fed to the engines as extra input columns after the
    # signal's own: [(field, tz, index of the timestamp input)]
    derived: list = field(default_factory=list)
    # Source location of each calendar field in `derived`, for errors (e.g. `save`)
    derived_locs: list = field(default_factory=list)
    # Source location of the first `cs_*` op, if any
    cs_loc: Loc | None = None
    # Source location of the first timeframe accessor, if any (design 0018)
    tf_loc: Loc | None = None
    # Source location of the first operator of design 0019, if any
    rolling_loc: Loc | None = None
    # The `weir.ta` functions the program was built from, "name (convention)" (design 0019, D10)
    ta: list = field(default_factory=list)

    @property
    def output(self) -> int:
        """The output of a single-output signal."""
        if len(self.outputs) != 1:
            raise ValueError("this signal has several outputs; use `outputs`")
        return self.outputs[0]

    def to_text(self) -> str:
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
        ...) is IR 14, and one with a capacity broker (design 0021) IR 15,
        each with declaration lines, whatever else it has. A program with
        margin or financing (design 0022) has no IR text until that design's
        phase 2, whatever else it has (capacity included)."""
        if self.margin:
            raise ValueError(MARGIN_NOT_YET)
        if self.capacity:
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
        else:
            version = IR_VERSION if self.lanes else 5 if self.ticked else 4
            lines = [f"weir-ir {version}"]
        return "\n".join(lines + self.node_lines()) + "\n"

    def node_lines(self) -> list:
        """The lines from ``inputs`` to the output line. A program with a
        timeframe has its calendar tables before ``nodes``, numbered in order of
        first use, and a `tf` node names its table by that number."""
        lines = [f"inputs {len(self.inputs)}"]
        if self.lanes:
            lines.append("lanes 1")
        tables = {}
        if self.timeframes:
            from .calendars import get_table
            for n in self.nodes:
                if n.op == "tf" and n.params[5] >= 0.0 and int(n.params[5]) not in tables:
                    tables[int(n.params[5])] = len(tables)
            for gid, local in tables.items():
                lines += get_table(gid).encoding().lines(local)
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
        names = names or [f"out{j}" for j in range(len(self.outputs))]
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
    def capacity(self) -> bool:
        """Whether the program has a capacity broker (design 0021; IR 15)."""
        return any(n.op == "broker" and engine_py.broker_capacity(n.params) for n in self.walk())

    @cached_property
    def margin(self) -> bool:
        """Whether the program has a broker with margin or financing (design 0022): only the Python engine runs
        it until that design's phase 2, which adds the Rust broker and IR 16."""
        return any(n.op == "broker" and (engine_py.broker_margin(n.params) or engine_py.broker_financing(n.params))
                   for n in self.walk())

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
        """Every node, including those inside scan bodies."""
        return _walk(self.nodes)


def _escaped_state(e: Expr) -> WeirError:
    return WeirError([Diagnostic(
        "W0305", "the state of a `scan` is used outside its step function", e.loc, "state used here",
        ["use the value `scan` returns instead; the state placeholder only exists inside the step"])])


class _Lowerer:
    """Topological sort with common-subexpression elimination and constant folding."""

    def __init__(self, n_inputs: int = 0, derived: list | None = None):
        self.nodes: list[Node] = []
        self.memo: dict[int, int] = {}
        self.cse: dict[tuple, int] = {}
        self.n_inputs = n_inputs
        self.derived = derived if derived is not None else []
        self.derived_locs: list = []
        self.cs_loc = None
        self.tf_loc = None
        self.rolling_loc = None

    def intern(self, op, args, params, ty, body=None, gate=None) -> int:
        nodes = self.nodes
        key = (op, args, params, body, gate)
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

    def run(self, roots) -> list[int]:
        memo = self.memo
        # iterative post-order DFS (deep signals must not hit the recursion limit)
        stack = [(r, False) for r in reversed(roots)]
        while stack:
            e, ready = stack.pop()
            if id(e) in memo:
                continue
            if not ready:
                stack.append((e, True))
                for a in reversed(e.args if e.gate is None else (*e.args, e.gate)):
                    if id(a) not in memo:
                        stack.append((a, False))
                continue
            if e.op == "state":
                raise _escaped_state(e)
            args = tuple(memo[id(a)] for a in e.args)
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
                    self.derived_locs.append(e.loc)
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
        return [memo[id(r)] for r in roots]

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


def lower(outputs, n_inputs: int) -> IR:
    """Flatten an expression graph into a topologically sorted IR with
    common-subexpression elimination and constant folding. ``outputs`` is one
    expression or a list of them; shared work between outputs is merged."""
    roots = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    lw = _Lowerer(n_inputs)
    outs = lw.run(roots)
    return IR([], lw.nodes, outs, lw.derived, lw.derived_locs, lw.cs_loc, lw.tf_loc, lw.rolling_loc)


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
# design 0022, phase 1: a broker with margin or financing runs on the Python engine only, and has no IR text yet
MARGIN_NOT_YET = ("a strategy with `margin=` or financing (`borrow_pct=`, `cash_pct=`, `funding_pct=`, or the "
                  "`Orders` fields `initial_margin=`, `maintenance_margin=`, `borrow=`, `funding=`; design 0022) runs "
                  "on the Python engine only until phase 2 of design 0022, which adds the Rust broker and its IR "
                  "(IR 16); until then it has no IR text, can't be saved, and runs from Python (engine=\"python\" "
                  "or \"auto\")")


def _engine(engine: str | None, ir: IR | None = None):
    """The engine module for ``engine`` (None: Rust if built, else Python). Every program runs on both
    engines: timeframes since design 0018's phase 3, brokers with two exit slots since design 0016's phase 2,
    the rolling operators of design 0019 and capacity brokers (design 0021) since their phase 2. The one
    exception: a strategy with margin or financing (design 0022) runs on the Python engine only until that
    design's phase 2, with or without capacity; ``engine="auto"`` picks Python."""
    if ir is not None and ir.margin:
        if engine == "rust":
            raise RuntimeError(f"the Rust engine doesn't run this strategy yet: {MARGIN_NOT_YET}")
        return None
    if engine in (None, "auto", "rust"):
        from . import engine_rust
        if engine_rust.available():
            return engine_rust
        if engine == "rust":
            raise RuntimeError("the Rust engine is not built; run `python scripts/build_engine.py`")
    return None  # -> python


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

    __slots__ = ("kind", "arrays", "index", "long", "g", "engine", "cache")

    def __init__(self, kind, arrays, index, long=None, g=None, engine=None):
        self.kind, self.arrays, self.index, self.long, self.g = kind, arrays, index, long, g
        self.engine = engine  # a panel: (t, lane, cells) of panel.to_engine, the rows as the engine reads them
        self.cache: dict = {}  # what a sweep derives from the layout once (the equity's index, the period map)


class Signal:
    """A compiled signal. Use ``.backtest(...)`` on history and ``.live()`` per tick."""

    def __init__(self, fn, name=None, *, annotation_locals=None):
        self.fn = fn
        self.name = name or fn.__name__
        self.__doc__ = fn.__doc__
        self.__wrapped__ = fn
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
        for p in params:
            ty = _resolve_annotation(anns.get(p.name))
            loc = _ast_loc(arg_nodes[p.name], start, indent, filename) if p.name in arg_nodes else None
            if ty is None:
                got = anns.get(p.name)
                what = "has no unit annotation" if got is None else f"has an unknown annotation `{getattr(got, '__name__', got)}`"
                diags.append(Diagnostic("W0402", f"input `{p.name}` {what}", loc, "needs a unit",
                                        [f"annotate it, e.g. `{p.name}: Price` (one of Price, Volume, Notional, Ratio, Bool)"]))
            elif (err := _tick_size_error(ty, loc, f"`{p.name}: {ty.name}`")) is not None:
                diags.append(err)
            inputs.append((p.name, ty))
        ret = _resolve_return(anns.get("return")) if "return" in anns else None
        ret_loc = _ast_loc(fnode.returns, start, indent, filename) if fnode is not None and fnode.returns else None
        for ty in (ret.values() if isinstance(ret, dict) else [ret]):
            if isinstance(ty, Type) and (err := _tick_size_error(ty, ret_loc, f"returns `{ty.name}`")) is not None:
                diags.append(err)
        return inputs, ret, diags, (fnode, start, indent, filename)

    def _trace(self, args: list[Expr], ret_ty, where):
        diags: list[Diagnostic] = []
        _TRACES.append(diags)
        _TIME_INPUTS.append([a for a in args if a.ty.is_time])  # what a time window without `t=` reads
        _TA_USES.append(set())  # the `weir.ta` functions it calls, for `explain()`
        try:
            out = self._run_fn(args)
        except WeirError as e:  # a fatal error (e.g. `if series:`) still reports earlier ones
            diags.extend(e.diagnostics)
            return None, diags
        finally:
            _TRACES.pop()
            _TIME_INPUTS.pop()
            self._ta_uses = sorted(_TA_USES.pop())
        fnode, start, indent, filename = where
        ret_loc = None
        if fnode is not None:
            rets = [n for n in ast.walk(fnode) if isinstance(n, ast.Return) and n.value is not None]
            if rets:
                ret_loc = _ast_loc(rets[-1].value, start, indent, filename)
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
        args = [Expr("input", (), (float(i),), ty, None) for i, (_, ty) in enumerate(inputs)]
        out, trace_diags = self._trace(args, ret_ty, where)
        if trace_diags:
            raise WeirError(trace_diags)
        if isinstance(out, dict):  # several outputs share one program (CSE across outputs)
            ir = lower([_as_float(v) for v in out.values()], len(inputs))
            ty = {name: v.ty for name, v in out.items()}
        else:
            ir, ty = lower(_as_float(out), len(inputs)), out.ty
        ir.inputs = inputs + [(f"{f}({inputs[src][0]}, {tz})", Ratio) for f, tz, src in ir.derived]
        ir.ta = self._ta_uses
        return inputs, ty, ir

    # --- composition: calling a signal inside another signal inlines it ------
    def __call__(self, *args):
        if not _TRACES:
            raise TypeError(f"`{self.name}` is a compiled signal; use `{self.name}.backtest(data)` "
                            f"or `{self.name}.live()` to run it")
        from .diagnostics import caller_loc
        loc = caller_loc()

        def failed():
            return _poison(loc) if self.output_names is None else {name: _poison(loc) for name in self.output_names}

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
        if panel.kind(data, cols) is not None:
            raise TypeError(f"`{self.name}`: panel input (several instruments) goes to `backtest(panel)`, or "
                            "to a live panel: `live(universe=[...])` and its `warmup(panel)`")
        index = None
        src = {}
        if data is not None:
            kind = frames.frame_kind(data)
            if kind is not None:  # Polars / Arrow: no index; results come back in the same library
                index = frames.Native(kind)
                src = frames.frame_columns(data, kind)
            elif hasattr(data, "columns") and hasattr(data, "index"):  # pandas DataFrame
                index = data.index
                src = {c: data[c] for c in data.columns}
            elif isinstance(data, dict):
                src = dict(data)
            else:
                raise TypeError("pass a pandas or Polars DataFrame, a pyarrow Table or RecordBatch, a dict of "
                                "arrays, or keyword arrays")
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
        return arrays + self._derived_columns(arrays), index

    def _derived_columns(self, arrays) -> list:
        """The calendar fields, computed from the timestamp inputs (already in us)."""
        return [np.ascontiguousarray(clock.calendar_field(f, tz, arrays[src])) for f, tz, src in self.ir.derived]

    def _program(self, engine):
        key = getattr(engine, "__name__", "python")
        if key not in self._programs:
            # The Python engine needs the program's text only for a snapshot's fingerprint: it gets it then, so
            # a backtest of a timeframe doesn't encode its calendar's whole range first (design 0018, §13).
            self._programs[key] = (engine.RustProgram(self.ir, self.program_text()) if engine
                                   else engine_py.PyProgram(self.ir, self.program_text))
        return self._programs[key]

    def program_text(self) -> str | None:
        """The program as both engines load it: :meth:`saved_ir` (what
        ``save`` writes, so a snapshot's fingerprint is the one
        ``Program::load`` gives the saved file in Rust), or, for a program
        that can't be saved (calendar fields, portfolios), the engine's IR text.

        A program with an operator of design 0019 is IR 14, and one with a
        capacity broker (design 0021) IR 15 (each design's phase 2). In phase
        1 their snapshots' fingerprint was that of the same saved lines under a
        placeholder header, which the fingerprint skips, so those snapshots
        restore in both engines. The exception, for both designs: a program
        that also uses a calendar field (``hour(t, tz)``, ``session_open``,
        ...) can't be saved, so its fingerprint is now that of ``ir.to_text()``
        and both engines refuse its phase-1 snapshots (``WrongProgramError``).
        So does a capacity strategy with ``open_from="fill_bar"``, which can't
        be saved either (design 0021, D1). A program with margin or financing
        (design 0022) has no IR text until that design's phase 2: the same
        rule as phase 1 of the others, with or without capacity."""
        if self.ir.margin:  # design 0022, phase 1: no IR text yet
            return self._saved_text("unreleased")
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
        kind = panel.kind(data, cols)
        if kind is not None:
            return self._backtest_panel(kind, data, cols, engine)
        eng = _engine(engine, self.ir)
        self._program(eng)  # the program first, as before: an engine that rejects it says so before the data is read
        layout = self._prepare_single(data, cols)
        return self._shape(self._run(layout, eng), layout.index)

    # --- backtest = prepare + run (design 0017, §5.3): a sweep prepares once and runs many programs --------
    def _prepare(self, data=None, cols=None) -> "Layout":
        """``backtest``'s first step: the data laid out for the engine, for this
        program's inputs. A sweep shares one layout between every setting whose
        program reads the same inputs (the same names, units and ticks)."""
        cols = {} if cols is None else cols
        kind = panel.kind(data, cols)
        if kind is not None:
            return self._prepare_panel(kind, data, cols)
        return self._prepare_single(data, cols)

    def _prepare_single(self, data, cols) -> "Layout":
        arrays, index = self._columns(data, cols)
        return Layout(None, arrays, index)

    def _prepare_panel(self, kind, data, cols, warn_level: int = 4) -> "Layout":
        """A panel's layout; ``warn_level`` is the stack level W0901 / W0902 are reported at."""
        long = panel.from_long(data, cols) if kind == panel.LONG else panel.from_wide(data, cols)
        g = panel.grid(long)
        self._panel_warnings(g, warn_level)
        self._panel_defaults(long, g)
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
        arrays += self._derived_columns(arrays)
        # the long layout (LUC-57): the present cells only, timestamp-major, never a timestamps x instruments grid
        columns, t, lane, cells = panel.to_engine(g, arrays)
        return Layout(kind, columns, None, long, g, engine=(t, lane, cells))

    def _run(self, layout: "Layout", eng, outputs=None) -> np.ndarray:
        """``backtest``'s second step: the engine's raw outputs, (k, T) for one
        instrument, (k, R) for a panel (each long row's, in the long rows'
        order). ``eng`` is ``_engine(...)``'s module. ``outputs`` (output
        indices, design 0017 phase 5) keeps only those rows, in that order:
        a panel's are the only ones the engine stores (the long entry point's
        output selection), one instrument's are taken from the full run."""
        program = self._program(eng)
        if layout.kind is None:
            out = program.batch(layout.arrays)
            return out if outputs is None else out[np.asarray(outputs, dtype=np.intp)]
        t, lane, cells = layout.engine
        T, N = layout.g.shape
        if outputs is None:  # exactly the call a backtest makes
            out = program.batch_panel_long(layout.arrays, t, lane, N, T, cells)  # (k, R), timestamp-major
        else:
            out = program.batch_panel_long(layout.arrays, t, lane, N, T, cells, outputs=outputs)
        return panel.from_engine(out, cells)  # (k, R): in the long rows' order

    def _backtest_panel(self, kind, data, cols, engine):
        """Many instruments (design 0004, D1/D2): a long frame indexed by
        (timestamp, instrument), or one wide frame per input. Each instrument
        runs on its own rows, with its own state. Returns a Series (a
        DataFrame for several outputs) indexed by (timestamp, instrument)."""
        res, long, _g = self._run_panel(kind, data, cols, engine)
        import pandas as pd
        if self.output_names is None:
            return pd.Series(res[0], index=long.index, name=self.name)
        return pd.DataFrame(res.T, columns=list(self.output_names), index=long.index, copy=False)

    def _panel_defaults(self, long, g) -> None:
        """Inputs a panel may leave out, added to ``long.src`` (strategies: the delisting flags)."""

    def _run_panel(self, kind, data, cols, engine):
        """The panel backtest proper: ``(outputs (k, R) per long row, long table, grid)``."""
        eng = _engine(engine, self.ir)
        self._program(eng)
        layout = self._prepare_panel(kind, data, cols, warn_level=5)
        return self._run(layout, eng), layout.long, layout.g  # (k, R): in the long rows' order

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
                return pd.Series(out[0], index=index, name=self.name)
            return out[0]
        import pandas as pd
        return pd.DataFrame(dict(zip(self.output_names, out)), index=index)

    def live(self, *, universe=None, engine: str | None = None):
        """A streaming instance: call ``.update(...)`` once per tick, O(1) work per call.

        With ``universe=[...]``, a live panel on many instruments (design
        0004, D6): ``update(t, {instrument: row})`` takes one cross-section,
        ``add`` lists an instrument, ``log`` records what each cross-section
        contained, and ``assembler(...)`` takes per-instrument ticks. See
        :class:`weir.live.LivePanel`."""
        program = self._program(_engine(engine, self.ir))
        if universe is not None:
            from .live import LivePanel
            return LivePanel(self, program.panel_stream(), universe)
        return LiveSignal(self, program.stream())

    # --- saving: a file for Rust's `Program::load` (design 0006) ------------
    def saved_ir(self) -> str:
        """The program as IR 7 text, exactly what :meth:`save` writes.

        The text is the compiled program (the same node lines the engines
        run) after declaration lines naming the signal, each input (its unit,
        ``time`` for a timestamp, ``tick=p/q`` for a fixed-point price) and
        each output. Rust loads it with ``weir_signals::Program::load`` or
        ``Program::from_ir``, and the ``weir-run`` example binary runs it.

        Raises :class:`WeirError` for what the Rust engine can't run yet:
        calendar fields such as ``hour(t, tz)`` or ``session_open`` (W0501;
        design 0006, D3). Cross-sectional (panel) programs save like any
        other; their node lines include IR 6's ``lanes 1``, and Rust runs them
        with ``Program::backtest_panel`` and ``PanelStream``. A panel
        strategy's account total is IR 8, a portfolio (design 0015) IR 9 and
        a broker with two exit slots (design 0016) IR 10, a portfolio on a tick
        grid IR 11, and a program with a timeframe (design 0018) IR 12, with
        its calendar tables over their whole stated range (IR 13 if it reads
        ``fresh``), and a program with an operator of design 0019
        (``rolling_median``, ``rolling_corr``, ...) IR 14 and a strategy with
        ``capacity=`` (design 0021) IR 15, whatever else they have; every other
        program is IR 7."""
        self._check_saveable()
        version = (CAPACITY_IR_VERSION if self.ir.capacity
                   else ROLLING_IR_VERSION if self.ir.rolling_0019
                   else self.ir.timeframes_version if self.ir.timeframes
                   else TICKED_PORTFOLIO_IR_VERSION if self.ir.ticked_portfolio
                   else TWO_EXITS_IR_VERSION if self.ir.two_exits else PORTFOLIO_IR_VERSION if self.ir.portfolio
                   else ACCOUNT_IR_VERSION if self.ir.account else SAVED_IR_VERSION)
        return self._saved_text(version)

    def _saved_text(self, version) -> str:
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
        return "\n".join(lines + self.ir.node_lines()) + "\n"

    def save(self, path) -> None:
        """Save the compiled program to ``path`` (conventionally ``name.weir-ir``)
        for the Rust engine: ``weir_signals::Program::load(path)`` runs it with no
        Python in the process, bit for bit the same as ``backtest`` and ``live``
        here. See :meth:`saved_ir` for the format and what can't be saved."""
        text = self.saved_ir()
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def _check_saveable(self) -> None:
        if self.ir.margin:
            raise WeirError([Diagnostic(
                "W0501", f"`{self.name}` can't be saved yet: it has margin or financing (design 0022)", None,
                "Python engine only", [MARGIN_NOT_YET, "run it from Python: `backtest` and `live` work as usual"])])
        if any(n.op == "broker" and engine_py.broker_capacity(n.params) and float(n.params[20]) == 1.0
               for n in self.ir.walk()):
            # design 0021, D1: a saved file runs live from Rust and C, where nothing could refuse it
            raise WeirError([Diagnostic(
                "W0501", f"`{self.name}` can't be saved: it has `Capacity(open_from=\"fill_bar\")`", None,
                "backtest only",
                ["`open_from=\"fill_bar\"` caps fills at the open by the fill bar's own volume, traded after the "
                 "open: a lookahead that only a backtest may measure (design 0021, D1), so it is never saved",
                 "save the strategy with the default `open_from=\"decision\"`"])])
        diags, seen = [], set()
        for (fld, tz, src), loc in zip(self.ir.derived, self.ir.derived_locs or [None] * len(self.ir.derived)):
            # `session_open` / `session_close` read two fields (time of day and local date): name them once
            session = fld == "time_of_day" or (fld == "local_date" and loc is not None and any(
                f == "time_of_day" and l == loc for (f, _, _), l in zip(self.ir.derived, self.ir.derived_locs)))
            what = "`session_open` / `session_close`" if session else f"`{fld}({self.inputs[src][0]}, {tz!r})`"
            if what in seen:
                continue
            seen.add(what)
            diags.append(Diagnostic(
                "W0501", f"`{self.name}` can't be saved: it uses the calendar field {what}", loc,
                "calendar field",
                ["calendar fields are computed in Python with its time-zone database, and the Rust engine "
                 "doesn't compute them yet (design 0006, D3)",
                 "compute the field before the signal and pass it in as an input (e.g. `is_open: Bool`), "
                 "or run this signal from Python"]))
        if diags:
            raise WeirError(diags)

    def explain(self) -> str:
        """Human-readable IR with units and the live state footprint."""
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        out = [f"signal {self.name}({ins}) -> {self._ret_name()}"]
        names = [n for n, _ in self.ir.inputs]
        self._explain_nodes(self.ir.nodes, out, "  ", lambda j: names[j])
        if self.output_names is None:
            out.append(f"  return %{self.ir.output}")
        else:
            out.append("  return " + ", ".join(f"{n}=%{i}" for n, i in zip(self.output_names, self.ir.outputs)))
        floats = self.ir.state_floats
        windowed = sorted({_explain_name(n) for n in self.ir.walk() if n.op in ("rord", "trord", "rmdev", "rwsum")})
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
    def _explain_nodes(nodes, out: list, indent: str, input_name) -> None:
        def num(p):
            return str(p) if isinstance(p, int) else (str(int(p)) if p.is_integer() else repr(p))

        for i, n in enumerate(nodes):
            if n.op == "input":
                rhs = f"input {input_name(int(n.params[0]))}"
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
            elif n.op in ROLLING_0019:
                clock = ""
                if n.gate is not None:
                    from .timeframes import clock_label
                    clock = f"[{clock_label(nodes[n.gate].params)}]"
                rhs = _explain_0019(n, num, clock)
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


def _explain_name(n) -> str:
    """The public name of a node of design 0019."""
    if n.op in ("rord", "trord"):
        return ("rolling_median", "rolling_quantile", "rolling_rank")[int(n.params[0])]
    return {"rmdev": "rolling_meandev", "rwsum": "rolling_weighted"}.get(n.op, n.op)


def _explain_0019(n, num, clock) -> str:
    """``explain()``'s line for an operator of design 0019, e.g. ``rolling_quantile(%3, 20, 0.9, linear)``."""
    p = n.params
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


class LiveSignal:
    def __init__(self, signal: Signal, stream):
        self.signal = signal
        self._stream = stream
        self._names = [n for n, _ in signal.inputs]
        self._times = [i for i, (_, ty) in enumerate(signal.inputs) if ty.is_time]
        self._ticks = [(i, ty.tick) for i, (_, ty) in enumerate(signal.inputs) if ty.tick is not None]
        self._row = 0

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
        if self._times or self._ticks:  # convert at the boundary; nothing has changed yet
            values = list(values)
            for i, tick in self._ticks:
                arr = np.array([values[i]], dtype=np.float64)
                values[i] = float(ticks.tick_counts(arr, tick, self._names[i], start=self._row)[0])
            for i in self._times:
                values[i] = clock.scalar_us(values[i], self._names[i])
        if self.signal.ir.derived:
            row = [np.array([float(v)]) for v in values]
            values = list(values) + [float(c[0]) for c in self.signal._derived_columns(row)]
        # The engine rejects a timestamp older than the last one before any kernel runs (#3).
        outs = self.signal.output_names
        if outs is None:
            out = self._stream.update(values)
        else:
            out = dict(zip(outs, self._stream.update_all(values)))
        self._row += 1
        return out

    def warmup(self, data=None, **cols):
        """Feed history tick by tick (e.g. at start of day) to fill windows; returns
        those outputs (a DataFrame for a signal with several outputs)."""
        out, index = self._feed(data, cols)
        return out[0] if self.signal.output_names is None else self.signal._shape(out, index)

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
        :meth:`Signal.save`); the format is in ``docs/rust.md``."""
        return self._stream.snapshot()

    def save_state(self, file) -> None:
        """Write :meth:`state_bytes` to ``file``: a path (written to a
        temporary file first, then renamed, so a crash never leaves half a
        snapshot) or a binary file object."""
        from .live import write_state
        write_state(file, self.state_bytes())

    def _feed(self, data, cols):
        arrays, index = self.signal._columns(data, cols)
        out = self._stream.feed(arrays)  # the engine checks the timestamps continue from the last tick
        self._row += out.shape[1]
        return out, index


def signal(fn=None, *, name: str | None = None):
    """Compile a Python function into a Weir signal.

    Inputs must be annotated with units (``Price``, ``Volume``, ``Notional``,
    ``Ratio``, ``Bool``). The function runs once at decoration time to build
    and check the expression graph; it never sees data.
    """
    def build(f, annotation_locals=None):
        if annotation_locals is None:
            annotation_locals = sys._getframe(1).f_locals
        try:
            return Signal(f, name, annotation_locals=annotation_locals)
        except WeirError as e:
            # drop the compiler's internal frames: the report already points at user code
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn, sys._getframe(1).f_locals)
