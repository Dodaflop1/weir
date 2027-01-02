"""Where a ``Category``'s number can reach a result, and what a run's label columns must then be.

A backtest numbers text labels itself, so the number of a label means nothing, and numbered in sorted order over the
whole history it depends on rows still to come. Grouping (``by=``, ``absorb=``) only asks which rows are
equal, so it takes any column. Three uses need more, and :func:`uses` finds them in the compiled program:

* a comparison with a number (``sector == 3``), or a ``Category`` returned as an output: the number itself reaches the
  result, so the column must hold whole-number codes;
* a comparison of two ``Category`` inputs (event fields included): both must hold codes, or both labels, which
  :func:`check` then numbers together.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import math
import weakref

import numpy as np

CODES, LABELS, MIXED, BLANK = "codes", "labels", "mixed", "blank"


class Uses:
    """``exposed``: {source: why}, the inputs whose number reaches a result. ``linked``: the groups of inputs compared
    with each other. A source is ``(None, input index)`` or ``(event input index, field index)``."""

    def __init__(self, exposed, linked):
        self.exposed, self.linked = exposed, linked

    def key(self) -> tuple:
        """The same for programs whose columns are read the same way (a sweep shares them)."""
        return tuple(sorted(map(repr, self.exposed))), tuple(sorted(repr(sorted(map(repr, g))) for g in self.linked))


_USES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # beside the programs: a pickle of one stays as it was


def uses_of(signal) -> Uses:
    """``uses``, worked out once for each program."""
    found = _USES.get(signal)
    if found is None:
        found = _USES[signal] = uses(signal)
    return found


def uses(signal) -> Uses:
    """How ``signal``'s program reads its ``Category`` inputs. An operator this doesn't know counts as reading the
    number, so a new one can't open a hole unnoticed."""
    from .compiler import CS_OPS
    from .events import HELD
    exposed, links = {}, []

    def read(nodes, sources):
        for i, n in enumerate(nodes):
            args = [(j, sources[a]) for j, a in enumerate(n.args) if a in sources]
            if not args:
                continue
            if n.op in ("eq", "ne"):
                if len(args) == 2:
                    if args[0][1] != args[1][1]:
                        links.append({args[0][1], args[1][1]})
                    continue
                other = nodes[n.args[1 - args[0][0]]]
                if other.op == "const" and math.isnan(other.params[0]):
                    continue  # never equal, whatever the number
                exposed.setdefault(args[0][1], "compares it with a number")
            elif n.op in CS_OPS and all(j == 1 or (j == 3 and n.op == "cs_reg") for j, _ in args):
                continue  # `by=`, and a regression's `absorb=`
            elif n.op == "isnan":
                continue  # whether it is there, which a regression's member count asks of its `absorb=`
            else:
                for _, src in args:
                    exposed.setdefault(src, f"reads its number (in `{n.op}`)")

    ir, fields = signal.ir, []
    for k, (_, decl) in enumerate(signal.event_inputs):
        cats = {j for j, (_, ty) in enumerate(decl.fields) if ty.is_category}
        nodes = ir.events[k].nodes
        own = {i: (k, int(n.params[0])) for i, n in enumerate(nodes) if n.op == "input" and int(n.params[0]) in cats}
        read(nodes, own)
        fields.append(own)
    sources = {}
    for i, n in enumerate(ir.nodes):
        if n.op == "input" and int(n.params[0]) < len(signal.inputs) and signal.inputs[int(n.params[0])][1].is_category:
            sources[i] = (None, int(n.params[0]))
        elif n.op == "ev" and int(n.params[1]) == HELD and int(n.params[2]) in fields[int(n.params[0])]:
            sources[i] = fields[int(n.params[0])][int(n.params[2])]
    read(ir.nodes, sources)
    for i in ir.outputs:
        if i in sources:
            exposed[sources[i]] = "returns it"
    groups: list = []
    for link in links:
        joined = [g for g in groups if g & link]
        groups = [g for g in groups if not g & link] + [set().union(link, *joined)]
    return Uses(exposed, groups)


def _raw(values) -> np.ndarray:
    from . import frames, panel
    values = frames.time_values(values)
    if isinstance(values, (list, tuple)):  # numpy would turn [1, "a"] into text
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return panel.unwrapped(out)
    return panel.unwrapped(np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values))


def _blank(arr) -> np.ndarray:
    import pandas as pd
    return np.asarray(pd.isna(arr), dtype=bool)


def _kind(arr) -> str:
    from .panel import _NUMBERS
    blank = _blank(arr)
    if blank.all():
        return BLANK
    if arr.dtype.kind in "biuf":
        return CODES
    if arr.dtype != object:
        return LABELS
    number = [isinstance(v, _NUMBERS) and not isinstance(v, np.timedelta64) for v in arr[~blank]]
    return CODES if all(number) else MIXED if any(number) else LABELS


def _objects(arr) -> np.ndarray:
    """The values as Python objects: a ``datetime64`` or ``timedelta64`` column's too, whose ``tolist()`` gives plain
    numbers when its unit is nanoseconds."""
    import pandas as pd
    return arr if arr.dtype == object else pd.Series(arr).astype(object).to_numpy()


def _some_label(arr):
    from .panel import _NUMBERS
    arr = arr[~_blank(arr)]
    if arr.dtype != object:
        return next(iter(_objects(arr[:1])), None)
    return next((v for v in arr if not isinstance(v, _NUMBERS) or isinstance(v, np.timedelta64)), None)


def _mapping(name, label, field, mixed=False) -> str:
    if mixed:  # `map` would turn the numbers it doesn't list into blanks
        column = f"data[{name!r}]" if field is None else f"table[{field!r}]"
        return (f"Replace each label with a whole number that the column doesn't use yet: `{column} = "
                f"{column}.replace({{{label!r}: <an unused number>}})`")
    example = f"{{{label!r}: 0, ...}}"
    return (f"Map each label to a whole number of your own first, with a table that covers every label: "
            f"`table[{field!r}] = table[{field!r}].map({example})`" if field is not None else
            f"Map each label to a whole number of your own first, with a table that covers every label: "
            f"`data[{name!r}] = data[{name!r}].map({example})`")


def _identity(v):
    """What makes two labels the same one: equal, and both text or neither. A date is its midnight, as a column of
    either type means the same day."""
    import pandas as pd
    if isinstance(v, (_dt.date, np.datetime64)):
        return pd.Timestamp(v)
    if isinstance(v, (_dt.timedelta, np.timedelta64)):
        return pd.Timedelta(v)
    try:
        hash(v)
    except TypeError:
        return type(v).__name__, str(v)
    return v


def _numbered(arr, numbers) -> np.ndarray:
    """The number of each label in ``numbers``, which the columns compared share, and grows with them. Blank is NaN."""
    import pandas as pd
    arr = _objects(arr)
    try:
        codes, labels = pd.factorize(pd.Series(arr, dtype=object), sort=False)
    except TypeError:  # one that can't be hashed
        blank = _blank(arr)
        return np.array([math.nan if b else float(numbers.setdefault(_identity(v), len(numbers)))
                         for v, b in zip(arr, blank)], dtype=np.float64)
    each = np.array([numbers.setdefault(_identity(v), len(numbers)) for v in labels] + [math.nan], dtype=np.float64)
    return each[codes]  # -1, a blank, is the last


def check(signal, arrays, src, tables=None, live=False) -> None:
    """Refuse (``ValueError``) label columns where the program would read their numbers, and number together, in place,
    those it compares. ``arrays`` and ``src`` are the inputs' engine columns and the data's own; ``tables`` the event
    tables, whose label columns keep their labels (``EventTable.labels``). ``live`` (a warmup): later rows and events
    can't be numbered with these, so labels that are compared are refused."""
    found = uses_of(signal)
    if not found.exposed and not found.linked:
        return

    def column(source):
        k, j = source
        if k is None:
            return _raw(src[signal.inputs[j][0]])
        labels = (tables[k].labels or {}).get(j)
        return np.asarray(tables[k].columns[j], dtype=np.float64) if labels is None else labels

    def named(source) -> tuple:
        k, j = source
        if k is None:
            return f"Category input `{signal.inputs[j][0]}`", signal.inputs[j][0], None
        name, decl = signal.event_inputs[k]
        return f"Category input `{decl.fields[j][0]}` of `{name}`", name, decl.fields[j][0]

    order = lambda s: (s[0] is not None, s[0] or 0, s[1])  # noqa: E731
    for source in sorted(found.exposed, key=order):
        arr = column(source)
        kind = _kind(arr)
        if kind in (CODES, BLANK):
            continue
        what, name, field = named(source)
        label = _some_label(arr)
        holds = f"mixes numbers with labels such as {label!r}" if kind == MIXED else f"holds labels such as {label!r}"
        raise ValueError(f"{what} {holds}, and `{signal.name}` {found.exposed[source]}. A backtest numbers labels over "
                         "the whole history, so a label that first appears later would change earlier results. "
                         f"{_mapping(name, label, field, kind == MIXED)}. Grouping with `by=` needs no mapping")
    for group in found.linked:
        group = sorted(group, key=order)
        cols = {s: column(s) for s in group}
        kinds = {s: _kind(cols[s]) for s in group}
        for s in group:
            if kinds[s] == MIXED:
                what, name, field = named(s)
                label = _some_label(cols[s])
                raise ValueError(f"{what} mixes numbers with labels such as {label!r}, and `{signal.name}` compares it "
                                 f"with another Category. {_mapping(name, label, field, True)}")
        text = [s for s in group if kinds[s] == LABELS]
        codes = [s for s in group if kinds[s] == CODES]
        if text and codes:
            what, name, field = named(text[0])
            label = _some_label(cols[text[0]])
            raise ValueError(f"`{signal.name}` compares {what}, which holds labels such as {label!r}, with "
                             f"{named(codes[0])[0]}, which holds numbers: they can never mean the same. "
                             f"{_mapping(name, label, field)}, the codes of the other one")
        if not text:
            continue
        if live:
            from .panel import LIVE_LABEL
            what, _, _ = named(text[0])
            raise ValueError(f"{what} holds labels such as {_some_label(cols[text[0]])!r}, and `{signal.name}` "
                             f"compares it with another Category: {LIVE_LABEL}")
        numbers: dict = {}
        for s in text:
            arr = cols[s]
            out = _numbered(arr, numbers)
            if s[0] is None:
                arrays[s[1]] = out
            else:
                tables[s[0]].columns[s[1]] = out.tolist()
