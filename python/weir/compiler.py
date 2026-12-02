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
import textwrap
from dataclasses import dataclass

import numpy as np

from . import engine_py
from .diagnostics import Diagnostic, Loc, WeirError
from .expr import _TRACES, Expr
from .units import ANNOTATION_TYPES, Type

IR_VERSION = 2

# `scan` takes any number of args (its captures) and is followed by k-1 `slot`
# nodes, one per extra state variable; see `Body` and `IR.to_text`.
ARITY = {
    "input": 0, "const": 0,
    "neg": 1, "abs": 1, "sign": 1, "log": 1, "exp": 1, "sqrt": 1, "not": 1, "isnan": 1, "pow": 1,
    "add": 2, "sub": 2, "mul": 2, "div": 2, "min2": 2, "max2": 2,
    "gt": 2, "ge": 2, "lt": 2, "le": 2, "eq": 2, "ne": 2, "and": 2, "or": 2,
    "where": 3,
    "lag": 1, "rsum": 1, "rmean": 1, "rvar": 1, "rstd": 1, "rmin": 1, "rmax": 1, "ema": 1,
    "cumsum": 1, "cummax": 1, "cummin": 1, "expmean": 1, "expstd": 1, "ffill": 1,
}
STATELESS = {"neg", "abs", "sign", "log", "exp", "sqrt", "not", "isnan", "pow", "add", "sub", "mul", "div",
             "min2", "max2", "gt", "ge", "lt", "le", "eq", "ne", "and", "or", "where"}
# floats of live state each stateful op keeps
_STATE = {"lag": lambda p: p[0], "rsum": lambda p: p[0] + 6, "rmean": lambda p: p[0] + 6,
          "rvar": lambda p: p[0] + 8, "rstd": lambda p: p[0] + 8, "rmin": lambda p: 2 * p[0] + 3,
          "rmax": lambda p: 2 * p[0] + 3, "ema": lambda p: 3, "cumsum": lambda p: 2, "cummax": lambda p: 1,
          "cummin": lambda p: 1, "expmean": lambda p: 3, "expstd": lambda p: 3, "ffill": lambda p: 1}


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


def _state_floats(nodes) -> int:
    total = 0
    for n in nodes:
        if n.op == "scan":
            total += n.body.n_inputs + _state_floats(n.body.nodes)
        elif n.op in _STATE:
            total += int(_STATE[n.op](n.params))
    return total


def _walk(nodes):
    for n in nodes:
        yield n
        if n.body is not None:
            yield from _walk(n.body.nodes)


def _emit(nodes, lines: list, indent: str) -> None:
    for n in nodes:
        parts = [n.op, str(len(n.args)), *map(str, n.args), str(len(n.params)), *(repr(float(p)) for p in n.params)]
        lines.append(indent + " ".join(parts))
        if n.body is not None:
            lines.append(indent + "{")
            _emit(n.body.nodes, lines, indent + "  ")
            lines.append(indent + "  " + " ".join(["yield", str(len(n.body.outputs)), *map(str, n.body.outputs)]))
            lines.append(indent + "}")


@dataclass
class IR:
    inputs: list  # [(name, Type)]
    nodes: list   # [Node], topologically sorted
    output: int

    def to_text(self) -> str:
        """Serialised form read by the Rust engine. One node per line:
        ``<op> <nargs> <args...> <nparams> <params...>``. A ``scan`` line is
        followed by its body in braces, ending with ``yield <k> <outputs...>``."""
        lines = [f"weir-ir {IR_VERSION}", f"inputs {len(self.inputs)}", f"nodes {len(self.nodes)}"]
        _emit(self.nodes, lines, "")
        lines.append(f"output {self.output}")
        return "\n".join(lines) + "\n"

    @property
    def state_floats(self) -> int:
        return _state_floats(self.nodes)

    def walk(self):
        """Every node, including those inside scan bodies."""
        return _walk(self.nodes)


def _escaped_state(e: Expr) -> WeirError:
    return WeirError([Diagnostic(
        "W0305", "the state of a `scan` is used outside its step function", e.loc, "state used here",
        ["use the value `scan` returns instead; the state placeholder only exists inside the step"])])


class _Lowerer:
    """Topological sort with common-subexpression elimination and constant folding."""

    def __init__(self):
        self.nodes: list[Node] = []
        self.memo: dict[int, int] = {}
        self.cse: dict[tuple, int] = {}

    def intern(self, op, args, params, ty, body=None) -> int:
        nodes = self.nodes
        key = (op, args, params, body)
        if key in self.cse:
            return self.cse[key]
        if op in STATELESS and args and all(nodes[a].op == "const" for a in args):
            fn = engine_py._node_fn(op, params)
            value = fn(*[nodes[a].params[0] for a in args])
            return self.intern("const", (), (value,), ty)
        nodes.append(Node(op, args, params, ty, body))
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
                for a in reversed(e.args):
                    if id(a) not in memo:
                        stack.append((a, False))
                continue
            if e.op == "state":
                raise _escaped_state(e)
            args = tuple(memo[id(a)] for a in e.args)
            params = tuple(float(p) for p in e.params)
            if e.op == "const" and math.isnan(params[0]):
                params = (float("nan"),)
            if e.op == "scan":
                memo[id(e)] = self.scan(e, args, params)
            else:
                memo[id(e)] = self.intern(e.op, args, params, e.ty)
        return [memo[id(r)] for r in roots]

    def scan(self, e, cap_idx, inits) -> int:
        # Captures that lowered to the same node share one body input;
        # captures that folded to constants are copied into the body.
        args: list[int] = []
        for i in cap_idx:
            if self.nodes[i].op != "const" and i not in args:
                args.append(i)
        states, step_outputs = e.scan
        k = len(states)
        sub = _Lowerer()
        for j, s in enumerate(states):
            sub.memo[id(s)] = sub.intern("input", (), (float(j),), s.ty)
        for m, i in enumerate(args):
            sub.intern("input", (), (float(k + m),), self.nodes[i].ty)
        for c, i in zip(e.args, cap_idx):
            n = self.nodes[i]
            sub.memo[id(c)] = (sub.intern("const", (), n.params, n.ty) if n.op == "const"
                               else sub.cse[("input", (), (float(k + args.index(i)),), None)])
        outputs = tuple(sub.run(list(step_outputs)))
        body = Body(k, k + len(args), tuple(sub.nodes), outputs)
        idx = self.intern("scan", tuple(args), inits, e.ty, body)
        for j in range(1, k):  # extra state variables sit right after the scan
            self.intern("slot", (idx,), (float(j),), states[j].ty)
        return idx


def lower(output: Expr, n_inputs: int) -> IR:
    """Flatten an expression graph into a topologically sorted IR with
    common-subexpression elimination and constant folding."""
    lw = _Lowerer()
    (out,) = lw.run([output])
    return IR([], lw.nodes, out)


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


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def _engine(engine: str | None):
    if engine in (None, "auto", "rust"):
        from . import engine_rust
        if engine_rust.available():
            return engine_rust
        if engine == "rust":
            raise RuntimeError("the Rust engine is not built; run `python scripts/build_engine.py`")
    return None  # -> python


class Signal:
    """A compiled signal. Use ``.backtest(...)`` on history and ``.live()`` per tick."""

    def __init__(self, fn, name=None):
        self.fn = fn
        self.name = name or fn.__name__
        self.__doc__ = fn.__doc__
        self.__wrapped__ = fn
        self.inputs, self.output_type, self.ir = self._compile()
        self._programs = {}

    # --- compilation --------------------------------------------------------
    def _signature(self):
        fn = self.fn
        diags = []
        fnode, start, indent, filename = _fn_ast(fn)
        arg_nodes = {a.arg: a for a in fnode.args.args} if fnode else {}
        try:
            anns = inspect.get_annotations(fn, eval_str=True)
        except Exception:
            anns = dict(getattr(fn, "__annotations__", {}))
        params = list(inspect.signature(fn).parameters.values())
        inputs = []
        for p in params:
            ty = _resolve_annotation(anns.get(p.name))
            if ty is None:
                loc = _ast_loc(arg_nodes[p.name], start, indent, filename) if p.name in arg_nodes else None
                got = anns.get(p.name)
                what = "has no unit annotation" if got is None else f"has an unknown annotation `{getattr(got, '__name__', got)}`"
                diags.append(Diagnostic("W0402", f"input `{p.name}` {what}", loc, "needs a unit",
                                        [f"annotate it, e.g. `{p.name}: Price` (one of Price, Volume, Notional, Ratio, Bool)"]))
            inputs.append((p.name, ty))
        ret = _resolve_annotation(anns.get("return")) if "return" in anns else None
        return inputs, ret, diags, (fnode, start, indent, filename)

    def _trace(self, args: list[Expr], ret_ty, where):
        diags: list[Diagnostic] = []
        _TRACES.append(diags)
        try:
            out = self.fn(*args)
        except WeirError as e:  # a fatal error (e.g. `if series:`) still reports earlier ones
            diags.extend(e.diagnostics)
            return None, diags
        finally:
            _TRACES.pop()
        fnode, start, indent, filename = where
        ret_loc = None
        if fnode is not None:
            rets = [n for n in ast.walk(fnode) if isinstance(n, ast.Return) and n.value is not None]
            if rets:
                ret_loc = _ast_loc(rets[-1].value, start, indent, filename)
        if not isinstance(out, Expr):
            if not diags:
                kind = type(out).__name__
                diags.append(Diagnostic("W0401", f"`{self.name}` must return a series, but returned `{kind}`",
                                        ret_loc, f"this is a {kind}",
                                        ["return a single expression built from the inputs"]))
            return None, diags
        if out.ty.is_error:
            return out, diags
        if ret_ty is not None and out.ty != ret_ty:
            diags.append(Diagnostic("W0403", f"`{self.name}` is declared to return `{ret_ty.name}` "
                                    f"but returns `{out.ty.name}`", ret_loc or out.loc,
                                    f"this is {out.ty.name}",
                                    ["fix the return annotation, or convert the result "
                                     "(divide by a reference level to get a ratio)"]))
        return out, diags

    def _compile(self):
        inputs, ret_ty, diags, where = self._signature()
        if diags:
            raise WeirError(diags)
        args = [Expr("input", (), (float(i),), ty, None) for i, (_, ty) in enumerate(inputs)]
        out, trace_diags = self._trace(args, ret_ty, where)
        if trace_diags:
            raise WeirError(trace_diags)
        ir = lower(out, len(inputs))
        ir.inputs = inputs
        return inputs, out.ty, ir

    # --- composition: calling a signal inside another signal inlines it ------
    def __call__(self, *args):
        if not _TRACES:
            raise TypeError(f"`{self.name}` is a compiled signal; use `{self.name}.backtest(data)` "
                            f"or `{self.name}.live()` to run it")
        from .diagnostics import caller_loc
        loc = caller_loc()
        if len(args) != len(self.inputs):
            from .expr import _poison, report
            report(Diagnostic("W0404", f"`{self.name}` takes {len(self.inputs)} inputs, got {len(args)}", loc,
                              "wrong number of arguments", []))
            return _poison(loc)
        from .expr import _poison, report
        ok = True
        for (pname, ty), a in zip(self.inputs, args):
            aty = a.ty if isinstance(a, Expr) else None
            if aty is not None and not aty.is_error and aty != ty:
                report(Diagnostic("W0404", f"`{self.name}` expects `{pname}: {ty.name}`, got `{aty.name}`", loc,
                                  f"argument `{pname}` has the wrong unit", []))
                ok = False
        return self.fn(*args) if ok else _poison(loc)

    # --- execution --------------------------------------------------------------
    def _columns(self, data, cols) -> tuple[list[np.ndarray], object]:
        index = None
        src = {}
        if data is not None:
            if hasattr(data, "columns") and hasattr(data, "index"):  # pandas DataFrame
                index = data.index
                src = {c: data[c] for c in data.columns}
            elif isinstance(data, dict):
                src = dict(data)
            else:
                raise TypeError("pass a DataFrame, a dict of arrays, or keyword arrays")
        src.update(cols)
        arrays = []
        for name, _ in self.inputs:
            if name not in src:
                close = difflib.get_close_matches(name, list(src), n=1)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise KeyError(f"`{self.name}` needs input `{name}`, but the data has no such column{hint}; "
                               f"available: {sorted(map(str, src))}")
            arrays.append(np.ascontiguousarray(np.asarray(src[name], dtype=np.float64)))
        lengths = {len(a) for a in arrays}
        if len(lengths) > 1:
            raise ValueError(f"inputs have different lengths: { {n: len(a) for (n, _), a in zip(self.inputs, arrays)} }")
        return arrays, index

    def _program(self, engine):
        key = getattr(engine, "__name__", "python")
        if key not in self._programs:
            self._programs[key] = engine.RustProgram(self.ir) if engine else engine_py.PyProgram(self.ir)
        return self._programs[key]

    def backtest(self, data=None, *, engine: str | None = None, **cols):
        """Run over full history (column schedule). Returns a numpy array, or a
        pandas Series aligned to the input index when given a DataFrame."""
        arrays, index = self._columns(data, cols)
        out = self._program(_engine(engine)).batch(arrays)
        if index is not None:
            import pandas as pd
            return pd.Series(out, index=index, name=self.name)
        return out

    def live(self, *, engine: str | None = None) -> "LiveSignal":
        """A streaming instance: call ``.update(...)`` once per tick, O(1) work per call."""
        return LiveSignal(self, self._program(_engine(engine)).stream())

    def explain(self) -> str:
        """Human-readable IR with units and the live state footprint."""
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        out = [f"signal {self.name}({ins}) -> {self.output_type.name}"]
        names = [n for n, _ in self.inputs]
        self._explain_nodes(self.ir.nodes, out, "  ", lambda j: names[j])
        out.append(f"  return %{self.ir.output}")
        out.append(f"live state: {self.ir.state_floats} floats ({self.ir.state_floats * 8} bytes), O(1) work per tick")
        return "\n".join(out)

    @staticmethod
    def _explain_nodes(nodes, out: list, indent: str, input_name) -> None:
        def num(p):
            return str(int(p)) if float(p).is_integer() else repr(p)

        for i, n in enumerate(nodes):
            if n.op == "input":
                rhs = f"input {input_name(int(n.params[0]))}"
            elif n.op == "const":
                rhs = f"const {n.params[0]!r}"
            elif n.op == "scan":
                args = ", ".join(f"%{a}" for a in n.args)
                inits = ", ".join(("True" if p else "False") if t.is_bool else num(p)
                                  for p, t in zip(n.params, [n.body.nodes[j].ty for j in range(n.body.n_state)]))
                rhs = f"scan({args}; init {inits})"
            elif n.op == "slot":
                rhs = f"state {int(n.params[0])} of %{n.args[0]}"
            else:
                args = ", ".join(f"%{a}" for a in n.args)
                ps = ", ".join(num(p) for p in n.params)
                rhs = f"{n.op}({args}{', ' + ps if ps else ''})"
            out.append(f"{indent}%{i:<3} = {rhs:<34} : {n.ty.name}")
            if n.body is not None:
                k = n.body.n_state
                caps = n.args

                def body_name(j, k=k, caps=caps):
                    return f"prev{j}" if j < k else f"outer %{caps[j - k]}"

                inner = indent + "  | "
                Signal._explain_nodes(n.body.nodes, out, inner, body_name)
                out.append(f"{inner}yield " + ", ".join(f"%{o}" for o in n.body.outputs))

    def __repr__(self) -> str:
        ins = ", ".join(f"{n}: {t.name}" for n, t in self.inputs)
        return f"<weir signal {self.name}({ins}) -> {self.output_type.name}, {len(self.ir.nodes)} nodes>"


class LiveSignal:
    def __init__(self, signal: Signal, stream):
        self.signal = signal
        self._stream = stream
        self._names = [n for n, _ in signal.inputs]

    def update(self, *values, **named) -> float:
        """Feed one tick; returns the signal value for that tick."""
        if named:
            try:
                values = tuple(named[n] for n in self._names)
            except KeyError as e:
                raise KeyError(f"missing input {e.args[0]!r}; `{self.signal.name}` needs {self._names}") from None
        elif len(values) != len(self._names):
            raise TypeError(f"`{self.signal.name}` needs {len(self._names)} values per tick: {self._names}")
        return self._stream.update(values)

    def warmup(self, data=None, **cols) -> np.ndarray:
        """Feed history tick by tick (e.g. at start of day) to fill windows; returns those outputs."""
        arrays, _ = self.signal._columns(data, cols)
        return self._stream.feed(arrays)


def signal(fn=None, *, name: str | None = None):
    """Compile a Python function into a Weir signal.

    Inputs must be annotated with units (``Price``, ``Volume``, ``Notional``,
    ``Ratio``, ``Bool``). The function runs once at decoration time to build
    and check the expression graph; it never sees data.
    """
    def build(f):
        try:
            return Signal(f, name)
        except WeirError as e:
            # drop the compiler's internal frames: the report already points at user code
            raise e.with_traceback(None) from None

    return build if fn is None else build(fn)
