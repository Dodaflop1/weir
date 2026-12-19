"""Can tomorrow's data change a decision a system already made today?

A small, general check for lookahead, the bug where a system's past decisions
quietly depend on data that arrived later. It needs no access to the code it
checks: only a function that runs the whole pipeline, from raw data to
decisions.

    from replay_check import check

    report = check(run, data, cutoffs=[200, 500, 800])
    print(report.summary())

``run(data)`` is the whole pipeline: raw data in, one row per time step out
(a DataFrame, a Series, a 1-D array or a dict of equal-length columns). Return
the intermediate values as extra columns, not just the final decisions: a
change can stay hidden in the decisions, for example when a position is
already at its maximum size, and still show in the input that leaked.

The check does two things:

1. **Replay the same data twice.** Every output must be identical. If it isn't,
   nothing below means anything, so the check stops there.
2. **Change only the future.** For each cutoff, the data after it is replaced
   (by default, with rows drawn at random from it) and the pipeline is run again from
   scratch. Every output up to and including the cutoff must be identical.
   Anything that changed could only have changed because of data that came
   later.

Passing is evidence, not proof: the check can only see leaks that the changed
data reveals. A leak that only shows at certain times needs cutoffs at those
times, and a leak that was already baked into data supplied from outside (a
column computed elsewhere with hindsight) never changes when the future does.

Only numpy and pandas are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

__all__ = ["Change", "CutoffResult", "Report", "check", "random_cutoffs", "resample_future", "same",
           "shuffle_future"]


def same(a, b) -> np.ndarray:
    """Elementwise equality in which two missing values (NaN, NaT, None) count as equal."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"cannot compare shapes {a.shape} and {b.shape}")
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        a, b = a.astype(float), b.astype(float)
        return (a == b) | (np.isnan(a) & np.isnan(b))
    if a.dtype.kind in "mM":
        return (a == b) | (np.isnat(a) & np.isnat(b))
    missing = pd.isna(a) & pd.isna(b)
    return (a == b) | missing


def resample_future(data, cutoff: int, rng: np.random.Generator):
    """The default change: every row after ``cutoff`` is replaced by another row
    drawn at random, with replacement, from the rows after ``cutoff`` (never by
    itself, so no future row keeps its place). The rows up to the cutoff are
    untouched. Drawing with replacement changes the future's totals and averages
    too, so a statistic of the whole history (a full-sample mean, say) moves and
    is caught."""
    n = len(data)
    m = n - cutoff - 1
    order = np.arange(n)
    if m > 1:
        draw = rng.integers(0, m - 1, m)
        draw += draw >= np.arange(m)  # skip the row's own position
        order[cutoff + 1:] = cutoff + 1 + draw
    return _take(data, order)


def shuffle_future(data, cutoff: int, rng: np.random.Generator):
    """Every row after ``cutoff`` in random order, values unchanged. Weaker than
    ``resample_future``: a total, mean or standard deviation of the whole history
    doesn't depend on the order, so a leak through one is missed (except for
    differences in floating-point rounding)."""
    n = len(data)
    order = np.arange(n)
    order[cutoff + 1:] = cutoff + 1 + rng.permutation(n - cutoff - 1)
    return _take(data, order)


def _take(data, order):
    if isinstance(data, (pd.DataFrame, pd.Series)):
        out = data.iloc[order].copy()
        out.index = data.index
        return out
    return np.asarray(data)[order]


def random_cutoffs(rows: int, count: int, seed: int = 0, margin: float = 0.1) -> list[int]:
    """``count`` distinct random cutoffs, keeping ``margin`` of the rows clear at each end."""
    lo, hi = int(rows * margin), int(rows * (1 - margin))
    rng = np.random.default_rng(seed)
    return sorted(int(c) for c in rng.choice(np.arange(lo, hi), size=count, replace=False))


@dataclass(frozen=True)
class Change:
    """One output column that changed at or before a cutoff."""

    column: str
    first: int  # row of the first changed value
    rows: int  # how many values at or before the cutoff changed


@dataclass(frozen=True)
class CutoffResult:
    """What changed at or before one cutoff when only the data after it changed."""

    cutoff: int
    changes: tuple[Change, ...]

    @property
    def passed(self) -> bool:
        return not self.changes

    def change(self, column: str) -> Change | None:
        return next((c for c in self.changes if c.column == column), None)

    @property
    def first(self) -> int | None:
        """The earliest changed row in any column, or None."""
        return min((c.first for c in self.changes), default=None)


@dataclass(frozen=True)
class Report:
    rows: int
    columns: tuple[str, ...]
    deterministic: bool
    unrepeatable: tuple[str, ...]  # columns that differed between two runs on the same data
    results: tuple[CutoffResult, ...]

    @property
    def passed(self) -> bool:
        return self.deterministic and all(r.passed for r in self.results)

    @property
    def failures(self) -> list[CutoffResult]:
        return [r for r in self.results if not r.passed]

    def summary(self, index: Sequence[Any] | None = None) -> str:
        """The result in a few plain sentences. ``index`` labels rows (e.g. timestamps)."""
        def at(row):
            return str(index[row]) if index is not None else f"row {row}"

        if not self.deterministic:
            return (f"NOT repeatable: running the same data twice changed {', '.join(self.unrepeatable)}. "
                    "Fix that first: until runs repeat exactly, a change after altering the future proves nothing.")
        what = "the output was" if len(self.columns) == 1 else f"all {len(self.columns)} output columns were"
        lines = [f"Same data, run twice: {what} identical over {self.rows:,} rows."]
        bad = self.failures
        lines.append(f"Changed only the data after a cutoff, at {len(self.results)} cutoffs: "
                     f"a value at or before the cutoff changed at {len(bad)} of them.")
        if bad:
            r = bad[0]
            first = min(r.changes, key=lambda c: c.first)
            lines.append(f"First failure: cutoff at {at(r.cutoff)}. Column '{first.column}' changed first, "
                         f"at {at(first.first)} ({r.cutoff - first.first} rows before the cutoff).")
            cols = sorted({c.column for r in bad for c in r.changes})
            lines.append(f"Columns that changed before a cutoff: {', '.join(cols)}.")
        else:
            lines.append("No value at or before any cutoff changed. That is evidence, not proof: "
                         "the check only sees leaks that the changed data can reveal.")
        return "\n".join(lines)


def _columns(out) -> dict[str, np.ndarray]:
    if isinstance(out, pd.DataFrame):
        return {str(k): out[k].to_numpy() for k in out.columns}
    if isinstance(out, pd.Series):
        return {str(out.name if out.name is not None else "output"): out.to_numpy()}
    if isinstance(out, dict):
        return {str(k): np.asarray(v) for k, v in out.items()}
    arr = np.asarray(out)
    if arr.ndim != 1:
        raise TypeError("run(data) must return a DataFrame, a Series, a dict of columns or a 1-D array")
    return {"output": arr}


def check(run: Callable[[Any], Any], data, cutoffs: Sequence[int], *,
          change_future: Callable[[Any, int, np.random.Generator], Any] = resample_future,
          seed: int = 0, seeds: Sequence[int] | None = None,
          columns: Sequence[str] | None = None) -> Report:
    """Replay ``data`` through ``run`` twice, then once per cutoff with only the future changed.

    ``cutoffs`` are row positions: rows up to and including a cutoff are the
    past, the rest the future. ``change_future(data, cutoff, rng)`` returns a
    copy of ``data`` whose rows after ``cutoff`` are different; the default
    redraws them at random from the future rows (``resample_future``). Each cutoff gets its own random generator, seeded with
    ``seeds[i]`` if given, else with ``(seed, i)``, so a report is reproducible.
    ``columns`` limits the comparison to those output columns.
    """
    def outputs(d):
        cols = _columns(run(d))
        if columns is not None:
            cols = {k: cols[k] for k in columns}
        lengths = {len(v) for v in cols.values()}
        if len(lengths) != 1:
            raise ValueError(f"run(data) returned columns of different lengths: {sorted(lengths)}")
        return cols

    base = outputs(data)
    names = tuple(base)
    n = len(base[names[0]])
    again = outputs(data)
    unrepeatable = tuple(k for k in names if not same(base[k], again[k]).all())
    if unrepeatable:
        return Report(n, names, False, unrepeatable, ())
    if seeds is not None and len(seeds) != len(cutoffs):
        raise ValueError("give one seed per cutoff")

    results = []
    for i, cutoff in enumerate(cutoffs):
        cutoff = int(cutoff)
        if not 0 <= cutoff < n - 1:
            raise ValueError(f"cutoff {cutoff} leaves no past or no future in {n} rows")
        rng = np.random.default_rng(seeds[i] if seeds is not None else [seed, i])
        other = outputs(change_future(data, cutoff, rng))
        changes = []
        for k in names:
            diff = ~same(base[k][:cutoff + 1], other[k][:cutoff + 1])
            if diff.any():
                changes.append(Change(k, int(np.argmax(diff)), int(diff.sum())))
        results.append(CutoffResult(cutoff, tuple(changes)))
    return Report(n, names, True, (), tuple(results))
