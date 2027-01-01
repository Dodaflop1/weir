"""The groups a cross-sectional op couldn't serve (design 0024, D9 and D11: W0921, W0922).

A program with such an op has hidden outputs after its own (``IR.hidden``): the
member count of each group, on every member's row, and for a regression its
status (1 fitted, 0 collinear, NaN too few members). A backtest reads them here
and warns; a live panel adds them to ``live.short_groups`` and
``live.collinear``. The engines keep no counters, so there is no state to
snapshot and nothing for them to agree on.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import numpy as np

from .engine_py import snap_floor
from .expr import CHECK_CLIP, CHECK_FIT, CHECK_SHORT


def _groups(n, hit) -> int:
    """How many groups the rows where ``hit`` belong to. Every member's row holds its group's size, so the groups
    of size ``k`` are the rows holding ``k``, over ``k``."""
    sizes, rows = np.unique(n[hit], return_counts=True)
    return int(np.sum(rows // sizes.astype(np.int64)))


def _short(check, n, status):
    """The rows whose group is too small for ``check``; a NaN count is a row outside the cross-section."""
    if check.kind == CHECK_SHORT:
        return n < check.bound[0]
    if check.kind == CHECK_FIT:
        return ~np.isnan(n) & np.isnan(status)
    least, *tails = check.bound  # a group below `min_count` is NaN already, and counted there
    sizes = np.unique(n[n >= least])
    few = [k for k in sizes if any(snap_floor(q * k) < 1 for q in tails)]
    return np.isin(n, few)


def _found(ir, hidden, kinds, singular=False):
    """``(check, its group sizes, the rows it hits)`` for each check that hits any."""
    base = ir.n_outputs
    for c in ir.cs_checks:
        if c.kind not in kinds:
            continue
        n = hidden[c.count - base]
        status = None if c.status is None else hidden[c.status - base]
        hit = status == 0.0 if singular else _short(c, n, status)
        if hit.any():
            yield c, n, hit


def count(ir, hidden) -> tuple:
    """``(short, collinear)``: the groups too small for an op, and those whose regression was singular, on these
    rows, summed over the program's checks."""
    return (sum(_groups(n, hit) for _, n, hit in _found(ir, hidden, (CHECK_SHORT, CHECK_CLIP, CHECK_FIT))),
            sum(_groups(n, hit) for _, n, hit in _found(ir, hidden, (CHECK_FIT,), singular=True)))


def _needs(c) -> str:
    if c.kind == CHECK_FIT and c.bound[2]:
        least, p, _ = c.bound
        more = f", and at least {least}" if least > p + 1 else ""
        return f"`{c.name}` needs {p} more than its `absorb=` groups{more}"
    return f"`{c.name}` needs {c.bound[0]}"


# the warnings' cases: the kinds of check each reads, and whether it counts the singular regressions
CASES = (((CHECK_SHORT, CHECK_FIT), False), ((CHECK_CLIP,), False), ((CHECK_FIT,), True))


def tally(ir, hidden, row) -> dict:
    """Case -> ``({position of a check among those: its groups}, the first row of any)``, for the cases with a hit.
    ``row`` is each value's timestamp (a number that grows with it). Tallies of rows that share no timestamp add up."""
    out = {}
    at = {id(c): k for k, c in enumerate(ir.cs_checks)}
    for case, (kinds, singular) in enumerate(CASES):
        found = list(_found(ir, hidden, kinds, singular))
        if found:
            out[case] = {at[id(c)]: _groups(n, hit) for c, n, hit in found}, min(int(row[hit].min()) for _, _, hit in found)
    return out


def texts(name, ir, found, at) -> list:
    """The warnings' messages, one per case of ``tally``; ``at`` writes a row."""
    out = []

    def case(k, code, text):
        if k in found:
            groups, first = found[k]
            total = sum(groups.values())
            checks = [ir.cs_checks[i] for i in sorted(groups)]
            ops = ", ".join(dict.fromkeys(f"`{c.name}`" for c in checks))
            needs = "; ".join(dict.fromkeys(_needs(c) for c in checks))
            out.append(f"{code}: `{name}`: {total} group{'s' if total != 1 else ''} of instruments "
                       f"{text(ops, needs)}; the first at {at(first)}")

    case(0, "W0921", lambda ops, needs: f"had too few members and got NaN ({needs})")
    case(1, "W0921",
         lambda ops, needs: f"had too few members for {ops} to clip any (a tail of q clips floor(q * n) of n values), "
                            "so their values passed through")
    case(2, "W0922",
         lambda ops, needs: f"had collinear exposures in {ops} and got NaN (an exposure that is constant in the "
                            "group, a combination of the others, or infinite)")
    return out


def messages(name, ir, hidden, row, at) -> list:
    """The warnings' messages, one per case: ``row`` is each value's timestamp (a number that grows with it) and
    ``at`` writes one."""
    return texts(name, ir, tally(ir, hidden, row), at)
