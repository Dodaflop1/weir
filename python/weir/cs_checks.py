"""The groups a cross-sectional op couldn't serve (design 0024, D9 and D11: W0921).

A program with such an op has hidden outputs after its own (``IR.hidden``): the
member count of each group, on every member's row. A backtest reads them here
and warns; a live panel adds them to ``live.short_groups``. The engines keep no
counters, so there is no state to snapshot and nothing for them to agree on.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import numpy as np

from .engine_py import snap_floor
from .expr import CHECK_CLIP, CHECK_SHORT


def _groups(n, hit) -> int:
    """How many groups the rows where ``hit`` belong to. Every member's row holds its group's size, so the groups
    of size ``k`` are the rows holding ``k``, over ``k``."""
    sizes, rows = np.unique(n[hit], return_counts=True)
    return int(np.sum(rows // sizes.astype(np.int64)))


def _short(check, n):
    """The rows whose group is too small for ``check``; a NaN count is a row outside the cross-section."""
    if check.kind == CHECK_SHORT:
        return n < check.bound[0]
    least, *tails = check.bound  # a group below `min_count` is NaN already, and counted there
    sizes = np.unique(n[n >= least])
    few = [k for k in sizes if any(snap_floor(q * k) < 1 for q in tails)]
    return np.isin(n, few)


def count(ir, hidden) -> int:
    """The groups too small for an op on these rows, summed over the program's checks."""
    base = ir.n_outputs
    return sum(_groups(hidden[c.count - base], _short(c, hidden[c.count - base])) for c in ir.cs_checks)


def _names(checks) -> str:
    return ", ".join(dict.fromkeys(f"`{c.name}`" for c in checks))


def messages(name, ir, hidden, row, at) -> list:
    """W0921's messages, one per case: ``row`` is each value's timestamp (a number that grows with it) and ``at``
    writes one."""
    out = []
    base = ir.n_outputs
    for kind in (CHECK_SHORT, CHECK_CLIP):
        total, first, found = 0, None, []
        for c in ir.cs_checks:
            if c.kind != kind:
                continue
            n = hidden[c.count - base]
            hit = _short(c, n)
            if not hit.any():
                continue
            total += _groups(n, hit)
            r = int(row[hit].min())
            first = r if first is None else min(first, r)
            found.append(c)
        if not found:
            continue
        many = "s" if total != 1 else ""
        head = f"W0921: `{name}`: {total} group{many} of instruments"
        if kind == CHECK_SHORT:
            least = ", ".join(dict.fromkeys(f"`{c.name}` needs {c.bound[0]}" for c in found))
            out.append(f"{head} had fewer members than `min_count` ({least}) and got NaN; the first at {at(first)}")
        else:
            out.append(f"{head} had too few members for {_names(found)} to clip any (a tail of q clips floor(q * n) "
                       f"of n values), so their values passed through; the first at {at(first)}")
    return out
