"""How a release's fixtures are made and read: shared by ``scripts/release_fixtures.py``, which saves them with a
published wheel, and ``tests/test_release_fixtures.py``, which checks that this version still reproduces them.
``engine/tests/release_fixtures.rs`` reads the same files in Rust. The format is in ``tests/release/README.md``."""

import ast
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
import struct
import warnings

import numpy as np
import pandas as pd

import weir
import weir.futures
from exceptions import CORRECTED, EXCEPTIONS

HERE = os.path.dirname(os.path.abspath(__file__))


def releases() -> list:
    """The versions with fixtures, oldest first."""
    found = [d for d in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, d, "release.json"))]
    return sorted(found, key=lambda v: [int(p) for p in v.split(".")])


def load_programs(path) -> dict:
    """``PROGRAMS`` of a programs file: name -> (the program, its data)."""
    name = "release_programs_" + hashlib.sha256(os.path.abspath(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with quiet():
        spec.loader.exec_module(module)
    return module.PROGRAMS


@contextlib.contextmanager
def quiet():
    """Weir's warnings are about the data (a cost with no value yet, a price that is missing); they aren't saved."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", weir.WeirWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _long_ago() -> float:
    """The live objects' clock: every event is pushed before its time, so none is late."""
    return 0.0


# --- running a program ----------------------------------------------------------------------------------------------
class Run:
    """One program on its data, on one engine. ``outputs`` is the backtest, one row per output row; ``rows`` the
    names of its columns."""

    def __init__(self, program, data, engine, backtest=True):
        self.program, self.engine = program, engine
        self.data, self.events, *late = data()
        self.pushes = late[0] if late else None  # None: every event before the first step
        self.chain = isinstance(self.data, weir.futures.Chain)
        # a futures program's contract table is part of it: the chain's own, for every step
        self.table_of = {} if not self.chain else {"contracts": pd.DataFrame(
            {"contract": self.data.contracts, "last_trade": self.data.last_trade.astype(np.int64),
             "first_notice": self.data.first_notice})}
        self.panel = not self.chain and self.data.index.nlevels == 2
        if not backtest:
            return
        with quiet():
            res = program.backtest(self.data, engine=engine, **self.events)
        table = getattr(res, "bars", res)
        self.names = list(program.output_names or ["value"])
        self.table = table
        self.outputs = (table[self.names].to_numpy(dtype=np.float64) if hasattr(table, "columns")
                        else table.to_numpy(dtype=np.float64).reshape(-1, 1))
        self.n = len(self.outputs)

    def saved(self) -> str:
        """The program as ``save`` writes it."""
        return self.program.saved_ir(**self.table_of)

    def runs_live(self) -> bool:
        """Not a portfolio filled at the close its weights read, or at an absent instrument's last close: only a
        backtest can do those."""
        return getattr(self.program, "fills", None) != "close" and getattr(self.program, "absent", None) != "last_close"

    # the rows a live object takes one at a time: a bar, a panel's cross-section or a chain's bars at one time
    def steps(self) -> list:
        """``(time, what update takes, the output rows it gives)`` for each step."""
        if self.chain:
            by_time = {}
            for i in range(len(self.data.t)):
                bar = {c: float(self.data.values[c][i]) for c in ("open", "high", "low", "close", "volume")}
                by_time.setdefault(int(self.data.t[i]), {})[self.data.contracts[self.data.k[i]]] = bar
            return [(t, bars, None) for t, bars in sorted(by_time.items())]
        if not self.panel:
            rows = self._frame().to_dict("records")
            return [(row.get(self._clock()), row, [i]) for i, row in enumerate(rows)]
        steps, df = [], self._frame()
        times, names = df.index.get_level_values(0), df.index.get_level_values(1)
        last = {name: i for i, name in enumerate(names)}
        for i, row in enumerate(df.to_dict("records")):
            if self._delists():
                row["_delist"] = last[names[i]] == i and times[i] != times[-1]
            if not steps or steps[-1][0] != times[i]:
                steps.append((times[i], {}, []))
            steps[-1][1][names[i]] = row
            steps[-1][2].append(i)
        return steps

    def _clock(self):
        return next((n for n, ty in self.program.inputs if ty.is_time), None)

    def _delists(self) -> bool:
        return "_delist" in dict(self.program.inputs)

    def _frame(self):
        """The data with every input as a column: the clock from the index, and the splits that a strategy or a
        portfolio applies from its actions table."""
        df = self.data
        inputs = dict(self.program.inputs)
        if not self.panel and self._clock() is not None and self._clock() not in df:
            df = df.assign(**{self._clock(): df.index})
        if "_split" in inputs and "_split" not in df:
            df = df.assign(_split=weir.actions.split_column(self.data, self.events["actions"]))
        return df[[n for n in df.columns if n in inputs]]

    def split_at(self) -> int:
        """How many steps run before the snapshot: in the middle third, after the row that leaves the most waiting
        (a position, a resting order, a level), so the state has something in it."""
        steps = self.steps()
        if self.pushes:  # with an event that arrived late, not used yet
            return min((step for step, _, _ in self.pushes), key=lambda s: abs(s - len(steps) // 2))
        busy = np.sum(~np.isnan(self.outputs) & (self.outputs != 0.0), axis=1)
        if self.chain:  # the last output row is the last step's; the few steps that give none come before it
            rows = [[self.n - len(steps) + i] for i in range(len(steps))]
        else:
            rows = [r for _, _, r in steps]
        middle = range(len(steps) // 3, 2 * len(steps) // 3)
        return 1 + max(middle, key=lambda i: (sum(busy[r] for r in rows[i]), -i))

    def snapshot(self, k) -> tuple:
        """The live state after the first ``k`` steps with every event already pushed, and what else a live panel
        needs to restore it."""
        p, steps = self.program, self.steps()
        with quiet():
            if self.panel:
                live = p.live(universe=sorted(set(self.data.index.get_level_values(1))), engine=self.engine,
                              clock=_long_ago)
            else:
                live = p.live(engine=self.engine, clock=_long_ago, **self.table_of)
            self._push(live)
            for i, step in enumerate(steps[:k]):
                self._push(live, i)
                self._update(live, step)
            self._push(live, k)
        extra = {"instruments": list(live.instruments), "listing": list(live.listing)} if self.panel else {}
        return live.state_bytes(), extra

    def _push(self, live, step=None) -> None:
        """The events a live object gets before its step ``step``; without one, those it gets at the start."""
        if step is not None or self.pushes is not None:
            for _, name, row in [p for p in self.pushes or [] if p[0] == step]:
                live.event(name, **row)
            return
        if self.chain:
            for known, k, value in self._open_interest():
                live.open_interest(self.data.contracts[k], known_at=known, value=value)
            return
        for name, table in self.events.items():
            for row in table.to_dict("records"):
                where = [row.pop("instrument")] if "instrument" in row else []
                live.event(name, *where, **row)

    def _open_interest(self) -> list:
        """A chain's published open interest, ``(known at, contract, value)``, in the order it was known."""
        if self.data.oi_events is None:
            return []
        return sorted((int(t), int(k), float(v)) for t, k, v in zip(*self.data.oi_events))

    def _update(self, live, step):
        t, what, _ = step
        if self.chain:
            return live.update(t, bars=what)
        return live.update(t, what) if self.panel else live.update(**what)

    def resumed(self, state, extra, k) -> list:
        """The outputs of each step after ``k``, from ``state`` restored: ``[(output row, values)]``."""
        p, steps, out = self.program, self.steps(), []
        with quiet():
            if self.panel:
                live = weir.load_state(p, state, universe=sorted(set(self.data.index.get_level_values(1))),
                                       instruments=extra["instruments"], listing=extra["listing"],
                                       engine=self.engine, clock=_long_ago)
            else:
                live = weir.load_state(p, state, engine=self.engine, clock=_long_ago, **self.table_of)
            row = self.n - 1
            results = []
            for i, step in enumerate(steps[k:], k):
                if i > k:
                    self._push(live, i)
                results.append(self._update(live, step))
        if self.chain:  # a row the chain's stage leaves out gives nothing: count from the last output row
            for r in reversed([r for r in results if r is not None]):
                out.insert(0, (row, self._values(r)))
                row -= 1
            return out
        for (_, _, rows), r in zip(steps[k:], results):
            if self.panel:
                names = self.data.index.get_level_values(1)
                account = getattr(r, "account", None) or (
                    {f"account_{c}": getattr(r, c) for c in ("equity", "cash") if hasattr(r, c)})
                out += [(i, self._values(r[names[i]], account)) for i in rows]
            else:
                out.append((rows[0], self._values(r)))
        return out

    def _values(self, r, account=None) -> np.ndarray:
        r = r if isinstance(r, dict) else getattr(r, "values", r)
        if isinstance(r, dict):
            r = {**(account or {}), **r}
            return np.array([r[n] for n in self.names], dtype=np.float64)
        return np.atleast_1d(np.asarray(r, dtype=np.float64))

    # what a saved program takes in Rust: the engine's columns, before Weir's calendar columns
    def engine_inputs(self) -> dict:
        p = self.program
        if self.chain:
            ch = self.data
            return {"bars": [(ch.t[i], int(ch.k[i]), *[ch.values[c][i] for c in
                              ("open", "high", "low", "close", "volume")]) for i in range(len(ch.t))],
                    "events": [(0, k, [t, v]) for t, k, v in self._open_interest()]}
        with quiet():
            layout = p._prepare(self.data, dict(self.events))
        own = len(p.ir.inputs) - len(p.ir.derived)
        out = {"columns": np.column_stack([np.asarray(a, dtype=np.float64) for a in layout.arrays[:own]])}
        if self.panel:
            row, lane = layout.engine[0], layout.engine[1]
            out["lanes"] = list(layout.g.lanes)
            out["cells"] = [(int(r), int(c)) for r, c in zip(row, lane)]
        out["pushes"] = []
        for step, name, row in self.pushes or []:
            k = [n for n, _ in p.event_inputs].index(name)
            out["pushes"].append((step, k, [row["known_at"], *[row[f] for f, _ in p.event_inputs[k][1].fields]]))
        out["events"] = []
        for k, ((_, decl), (how, table)) in enumerate(zip(p.event_inputs, layout.events or [])):
            for lane, tb in (enumerate(table) if how != "global" else [(None, table)]):
                if tb is None:
                    continue
                n = len(decl.fields)  # the table's columns: the fields, the time it takes effect, the period
                columns = [tb.known_at, *tb.columns[:n], *([tb.columns[n + 1]] if decl.period else []),
                           *([tb.revision] if decl.revision else [])]
                out["events"] += [(k, lane, [float(c[i]) for c in columns]) for i in range(len(tb.known_at))]
        return out


# --- the files -----------------------------------------------------------------------------------------------------
def _hex(v) -> str:
    """A float's 16 hex digits without the zeros at the end (a whole number has many), or 0."""
    v = math.nan if v != v else float(v)
    return struct.pack(">d", v).hex().rstrip("0") or "0"


def _float(text) -> float:
    return struct.unpack(">d", bytes.fromhex(text.ljust(16, "0")))[0]


def _write_rows(rows) -> list:
    """Rows of floats as text: ``=`` is the value above it."""
    lines, above = [], None
    for row in rows:
        now = [_hex(v) for v in row]
        lines.append(" ".join("=" if above is not None and above[j] == x else x for j, x in enumerate(now)))
        above = now
    return lines


def _read_rows(lines) -> np.ndarray:
    rows, above = [], None
    for line in lines:
        now = [above[j] if x == "=" else x for j, x in enumerate(line.split())]
        rows.append([_float(x) for x in now])
        above = now
    return np.array(rows, dtype=np.float64)


def write_data(run, k, extra) -> str:
    """The ``.data`` file: what the saved program takes and what it gave."""
    inputs = run.engine_inputs()
    lines = [f"rows {run.n}"]
    if k is not None:
        lines.append(f"snapshot-after {k}")
    if run.panel and k is not None:
        lines.append("lanes " + " ".join(extra["instruments"]))
        if extra["listing"]:  # with events waiting for its first row; the lanes it and the others then get
            lines.append("listing " + " ".join(extra["listing"]))
            lines.append("listing-lanes " + " ".join(str(inputs["lanes"].index(n)) for n in extra["listing"]))
    if inputs.get("events"):
        lines.append(f"[events {len(inputs['events'])}]")
        lines += [f"{i} {'-' if lane is None else lane} " + " ".join(map(_hex, v)) for i, lane, v in inputs["events"]]
    if inputs.get("pushes"):
        lines.append(f"[pushes {len(inputs['pushes'])}]")
        lines += [f"{step} {i} " + " ".join(map(_hex, v)) for step, i, v in inputs["pushes"]]
    if run.chain:
        lines.append(f"[bars {len(inputs['bars'])}]")
        lines += [f"{_hex(t)} {c} " + " ".join(map(_hex, v)) for t, c, *v in inputs["bars"]]
    else:
        lines.append(f"[inputs {run.n}]")
        lines += _write_rows(inputs["columns"])
    if run.panel:
        lines.append(f"[cells {run.n}]")
        lines += [f"{r} {lane}" for r, lane in inputs["cells"]]
    lines.append(f"[outputs {run.n}]")
    lines += _write_rows(run.outputs)
    return "\n".join(lines) + "\n"


def read_data(text) -> dict:
    out, lines = {}, iter(text.splitlines())
    for line in lines:
        if line.startswith("["):
            name, n = line[1:-1].split()
            out[name] = [next(lines) for _ in range(int(n))]
        else:
            key, _, value = line.partition(" ")
            out[key] = value
    k = out.get("snapshot-after")
    return {"n": int(out["rows"]), "k": None if k is None else int(k), "instruments": out.get("lanes", "").split(),
            "listing": out.get("listing", "").split(),
            "inputs": _read_rows(out["inputs"]) if "inputs" in out else None, "outputs": _read_rows(out["outputs"]),
            "text": out}


def same(a, b) -> bool:
    """The same bits, with every NaN as one: Weir never reads which NaN it is."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((a.view(np.int64) == b.view(np.int64)) | (np.isnan(a) & np.isnan(b))))


def fingerprint(text) -> str:
    from weir.snapshot import fingerprint as of
    return f"{of(text):016x}"


def digest(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


REFUSED = {"lead", "bfill", "has_next", "is_last_bar", "will_delist"}  # these exist to give an error


def public_operators() -> dict:
    """The operators and indicators people call, by name, as ``(module, attribute)``."""
    return {**{n: (weir, n) for n in weir.__all__ if inspect.isfunction(getattr(weir, n))
               and getattr(weir, n).__module__ == "weir.expr" and n not in REFUSED},
            **{f"ta.{n}": (weir.ta, n) for n in weir.ta.__all__ if inspect.isfunction(getattr(weir.ta, n))}}


def called_operators(path) -> tuple:
    """The programs of the file ``path``, and which public operators it calls itself while they compile: not those
    that an indicator calls, nor another function with the same name, such as ``np.cumprod``."""
    called, operators = set(), public_operators()
    kept = {name: getattr(module, attribute) for name, (module, attribute) in operators.items()}

    def watched(name, function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            called.add(name)
            return function(*args, **kwargs)
        return call
    try:
        for name, (module, attribute) in operators.items():
            setattr(module, attribute, watched(name, kept[name]))
        return load_programs(path), called
    finally:
        for name, (module, attribute) in operators.items():
            setattr(module, attribute, kept[name])


def without_operator(source, name) -> str:
    """The programs file ``source`` without the programs that call the public operator ``name``."""
    module, _, attribute = name.rpartition(".")

    def calls(node) -> bool:
        f = node.func if isinstance(node, ast.Call) else None
        if isinstance(f, ast.Attribute):
            return f.attr == attribute and getattr(f.value, "id", None) == (module or "weir")
        return isinstance(f, ast.Name) and not module and f.id == attribute
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.decorator_list
                                              and any(map(calls, ast.walk(n))))]
    return ast.unparse(tree)


def missing_operators(path) -> list:
    """What no program of the file ``path`` uses: a public operator of ``weir``, an indicator of ``weir.ta`` or an
    operation of the compiler."""
    from weir.compiler import ARITY
    programs, called = called_operators(path)
    used = {n.op for p, _ in programs.values() for n in p.ir.walk()}
    used |= {n.op for p, _ in programs.values() for e in p.ir.events for n in e.nodes}
    return sorted(public_operators().keys() - called) + sorted(set(ARITY) - used)


def measure(name, program, data) -> dict:
    """What a program gives: its files, by extension. Stops if the two engines, or live and the backtest, disagree,
    or if anything is at a price of 0 or below in a program that isn't about such prices."""
    def stop(why):
        raise SystemExit(f"{name}: {why}")
    py, rust = Run(program, data, "python"), Run(program, data, "rust")
    if not same(py.outputs, rust.outputs):
        stop("the engines disagree")
    if not getattr(data, "any_price", False):
        check_prices(name, py)
    files, k, extra = {".weir-ir": py.saved().encode()}, None, {}
    if py.runs_live():
        k = py.split_at()
        state, extra = py.snapshot(k)
        if (state, extra) != rust.snapshot(k):
            stop("the engines' snapshots differ")
        for run in (py, rust):
            row = first_difference(py.outputs, run.resumed(state, extra, k))
            if row is not None:
                stop(f"live differs from the backtest at row {row} on the {run.engine} engine")
        files[".weir-state"] = state
    return {**files, ".data": write_data(py, k, extra).encode()}


def first_difference(want, got):
    """The first of ``got`` (``[(output row, values)]``) that isn't the row in ``want``, or None."""
    return next((i for i, values in got if not same(values, want[i])), None)


def record(programs_file, out, about) -> None:
    """Save every program of ``programs_file`` in the new directory ``out`` with the Weir that is running.
    ``about`` says which wheel it is."""
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: a release's fixtures are saved once and never written again")
    if weir.engine() != "rust":
        raise SystemExit("this Weir has no Rust engine")
    programs = load_programs(programs_file)
    left = missing_operators(programs_file)
    if left:
        raise SystemExit(f"no program in {programs_file} uses {', '.join(left)}: add one first")
    files = {}
    with open(programs_file, encoding="utf-8") as f:
        files["programs.py"] = f.read().encode()
    for name, (program, data) in programs.items():
        files.update({name + ext: content for ext, content in measure(name, program, data).items()})
    os.makedirs(out)
    for name, content in files.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(content)
    about = {**about, "files": {n: digest(os.path.join(out, n)) for n in sorted(files)}}
    with open(os.path.join(out, "release.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(about, indent=1) + "\n")


def check_prices(name, run) -> None:
    """No price, fill or price level at 0 or below (LUC-173, LUC-175)."""
    prices = ("open", "high", "low", "close", "mark")
    if hasattr(run.program, "sleeves"):  # a strategy: a portfolio's `target` is a weight
        prices += ("stop", "target", "entry_limit", "entry_stop")
    columns = [(c, run.data.values[c] if run.chain else run.data[c]) for c in prices[:4]
               if run.chain or c in run.data]
    columns += [(c, run.table[c]) for c in getattr(run.table, "columns", [])
                if hasattr(run.program, "costs") and (c in prices or c.endswith("price"))]
    for c, v in columns:
        if np.any(np.asarray(v, dtype=np.float64) <= 0.0):
            raise SystemExit(f"{name}: `{c}` has a price at 0 or below")


# --- checking a release ---------------------------------------------------------------------------------------------
def problems(folder, engine, only=None, exceptions=EXCEPTIONS, corrected=CORRECTED) -> list:
    """What this Weir does differently from the release saved in ``folder``, on ``engine``: a line for each problem.

    ``engine`` is ``"python"`` or ``"rust"``, both from the source, or ``"saved"``: the saved file alone, live on the
    Rust engine, as a C program runs it. ``engine/tests/release_fixtures.rs`` also runs it as a backtest.

    A program in ``exceptions`` (``exceptions.py``) must compile to another fingerprint; then only its saved file is
    held to what was saved. The values in ``corrected`` take the place of the saved ones."""
    release, found = os.path.basename(folder), []
    programs = load_programs(os.path.join(folder, "programs.py"))
    if only is None:
        found += [f"{name}: exceptions.py names it, but the release has no such program" for version, name in exceptions
                  if version == release and name not in programs]
        found += [f"{name}: exceptions.py corrects it, but the release has no such program"
                  for version, name, _ in corrected if version == release and name not in programs]
    for name, (program, data) in programs.items():
        if only is not None and name not in only:
            continue
        try:
            for problem in _problems(os.path.join(folder, name), program, data, engine,
                                     (release, name) in exceptions,
                                     {o: rows for (v, n, o), (_, rows) in corrected.items() if (v, n) == (release, name)}):
                found.append(f"{name}: {problem}")
        except Exception as e:  # it no longer runs, or its snapshot is refused
            found.append(f"{name}: {type(e).__name__}: {e}")
    return found


def _correct(text, outputs, corrected) -> None:
    """Put the values of ``corrected`` (``{output: {row: value}}``) in the saved ``outputs``."""
    for output, rows in corrected.items():
        column = [line.split()[2] for line in text.splitlines() if line.startswith("output ")].index(output)
        for row, value in rows.items():
            if same(outputs[row, column], value):
                raise ValueError(f"`{output}` at row {row} is the saved value: take it out of exceptions.py")
            outputs[row, column] = value


def _problems(path, program, data, engine, excepted=False, corrected=None):
    with open(path + ".weir-ir", encoding="utf-8") as f:
        text = f.read()
    with open(path + ".data", encoding="utf-8") as f:
        want = read_data(f.read())
    _correct(text, want["outputs"], corrected or {})
    state = None
    if want["k"] is not None:
        with open(path + ".weir-state", "rb") as f:
            state = f.read()
    if engine == "saved":
        yield from _saved_problems(text, want, state)
        return
    run = Run(program, data, engine, backtest=False)
    now, then = fingerprint(run.saved()), fingerprint(text)
    if excepted:
        if now == then:
            yield "the source compiles to the saved fingerprint: take it out of exceptions.py"
        return
    if now != then:
        yield f"the source compiles to fingerprint {now}, not {then}"
    run = Run(program, data, engine)
    if want["inputs"] is not None and not same(run.engine_inputs()["columns"], want["inputs"]):
        yield "the data isn't what was saved"
    if not same(run.outputs, want["outputs"]):
        row = first_difference(want["outputs"], enumerate(run.outputs)) if run.n == want["n"] else "the end"
        yield f"the backtest's outputs differ from row {row}"
    if state is not None:
        got = run.resumed(state, {"instruments": want["instruments"], "listing": want["listing"]}, want["k"])
        row = first_difference(want["outputs"], got)
        if row is not None or not got:
            yield f"the restored snapshot's outputs differ from row {row}"


# --- a saved file on its own ----------------------------------------------------------------------------------------
class Saved:
    """A saved program and its data, run live on the Rust engine with nothing from the source."""

    def __init__(self, text, want):
        from types import SimpleNamespace as Record

        from weir import engine_rust
        self.want, self.sections = want, want["text"]
        lines = [line.split() for line in text.splitlines() if line.strip()]
        head = lines[:[f[0] for f in lines].index("inputs")]  # the declarations; nodes come after, some named `input`
        inputs = [(f[2], Record(is_time="time" in f[4:], tick=None)) for f in head if f[0] == "input"]
        derived = sum(f[0] == "derived" for f in head)
        events = [Record(decl=Record(fields=[None] * int(f[f.index("fields") + 1]), scope=f[4],
                                     period=f[f.index("period") + 1] == "1", revision=f[f.index("revision") + 1] == "1"))
                  for f in lines if f[0] == "event"]
        self.events, self.chain = events, "bars" in self.sections
        ir = Record(inputs=inputs[:len(inputs) - derived], events=events, ticked=False, lots=False)
        self.program = engine_rust.RustProgram(ir, text)
        self.cells = [tuple(map(int, line.split())) for line in self.sections.get("cells", [])]
        self.steps = self._steps()

    def _steps(self) -> list:
        """What each step takes: ``(values, output rows)``, for a chain ``(time, bars)``."""
        if self.chain:
            steps = {}
            for line in self.sections["bars"]:
                t, contract, *bar = line.split()
                steps.setdefault(_float(t), []).append((int(contract), tuple(map(_float, bar))))
            return sorted(steps.items())
        inputs = self.want["inputs"]
        if not self.cells:
            return [(row, [i]) for i, row in enumerate(inputs)]
        steps = [([], []) for _ in range(self.cells[-1][0] + 1)]
        for i, (step, lane) in enumerate(self.cells):
            steps[step][0].append((lane, inputs[i]))
            steps[step][1].append(i)
        return steps

    def _pushes(self) -> dict:
        """The events by the step before which they arrive: ``(input, lane, values)``."""
        out = {}
        if "pushes" in self.sections:
            for line in self.sections["pushes"]:
                step, k, *values = line.split()
                out.setdefault(int(step), []).append((int(k), None, list(map(_float, values))))
        else:
            for line in self.sections.get("events", []):
                k, lane, *values = line.split()
                out.setdefault(0, []).append((int(k), None if lane == "-" else int(lane), list(map(_float, values))))
        return out

    def _push(self, stream, waiting, events) -> None:
        for k, lane, (known, *values) in events:
            if self.chain:
                stream.open_interest(lane, known, values[0])
                continue
            decl = self.events[k].decl
            n = len(decl.fields)
            period = values[n] if decl.period else math.nan
            revision = values[n + decl.period] if decl.revision else math.nan
            args = (known, [*values[:n], period, revision, known, _long_ago()])
            if not self.cells:
                stream.push_event(k, *args)
            elif lane is None:
                stream.push_event(k, None, *args)
            else:
                if lane not in waiting:
                    waiting.append(lane)
                stream.push_listing(waiting.index(lane), k, *args)

    def run(self, state=None) -> list:
        """Every step from the start, or those after the snapshot ``state``: ``[(output row, values)]``."""
        first, pushes, out = 0 if state is None else self.want["k"], self._pushes(), []
        if state is None:
            stream, waiting = self.program.panel_stream() if self.cells else self.program.stream(), []
            if self.chain:
                stream.reserve_chain(4, 1024)
        else:
            stream = self.program.restore_panel(state) if self.cells else self.program.restore(state)
            waiting = [int(lane) for lane in self.sections.get("listing-lanes", "").split()]
        for i, step in enumerate(self.steps[first:], first):
            if state is None or i > first:
                self._push(stream, waiting, pushes.get(i, []))
            if self.chain:
                ran, values = stream.update_chain(*step)
                out += [values] if ran else []
            elif not self.cells:
                out.append((step[1][0], stream.update_all(list(step[0]))))
            else:
                before = stream.lanes
                lanes = max([before] + [lane + 1 for lane, _ in step[0]])
                values, present = np.full((lanes, self.want["inputs"].shape[1]), np.nan), np.zeros(lanes, dtype=bool)
                for lane, row in step[0]:
                    values[lane], present[lane] = row, True
                new = {lane: waiting.index(lane) for lane in range(before, lanes) if lane in waiting}
                got = stream.update(values, present, new)
                waiting = [lane for lane in waiting if lane not in new]
                out += [(row, got[lane]) for (lane, _), row in zip(step[0], step[1])]
        if self.chain:  # some steps give no row: count from the last
            return list(zip(range(self.want["n"] - len(out), self.want["n"]), out))
        return out


def _saved_problems(text, want, state):
    saved = Saved(text, want)
    for what, start in (("live", None), ("the restored snapshot", state)):
        if what == "live" or start is not None:
            got = saved.run(start)
            row = first_difference(want["outputs"], got)
            if row is not None or not got or start is None and len(got) != want["n"]:
                yield f"{what}'s outputs differ from row {row}"
