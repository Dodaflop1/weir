"""Summarise cargo-mutants results as Markdown: counts, then each missed mutant.

    python scripts/mutation/rust_report.py <mutants.out directory>... [--title TEXT]

Reads each directory's ``outcomes.json`` (written by ``cargo mutants``) and prints one
summary for all of them, so the shards of the weekly ``mutation`` workflow add up to one
table. A *missed* mutant is a change to the engine that every Rust test still passes: a
bug of that shape would go unnoticed by ``cargo test``. (The Python suite also runs the
engine, through the C ABI, and may still catch it.) A *timeout* usually means the mutant
made a loop endless, and counts as caught by cargo-mutants.

A mutant inside a ``planted(Bug::...)`` branch is marked "planted-bug branch": that code
runs only in the tests that check a planted bug is caught (``cs::planted`` is ``false``
outside ``cfg(test)``), so a miss there is not a gap in what the engine computes.
"""

import argparse
import json
import re
import os
import sys


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def in_planted_branch(path: str, line: int) -> bool:
    """Whether ``line`` (1-based) of ``path`` is in a ``planted(Bug::...)`` condition or a
    block it guards: the line itself, or one of the lines that open its enclosing blocks
    (each less indented than the last, up to the function), names one."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return False
    if not 0 < line <= len(lines):
        return False
    here = lines[line - 1]
    if "planted(" in here:
        return True
    level = _indent(here)
    for above in reversed(lines[:line - 1]):
        text = above.strip()
        if not text or text.startswith("//") or _indent(above) >= level:
            continue
        if "planted(" in above:
            return True
        if re.match(r"(pub(\(crate\))? )?(fn|impl|mod) ", text):
            return False
        level = _indent(above)
    return False


def load(dirs) -> tuple[dict, list]:
    totals = {"tried": 0, "caught": 0, "missed": 0, "timeout": 0, "unviable": 0}
    missed = []
    for d in dirs:
        path = os.path.join(d, "outcomes.json")
        if not os.path.exists(path):
            print(f"note: no {path}", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for o in data.get("outcomes", []):
            m = o.get("scenario", {})
            if not isinstance(m, dict) or "Mutant" not in m:
                continue          # the unmutated baseline
            m = m["Mutant"]
            kind = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "timeout",
                    "Unviable": "unviable"}.get(o.get("summary"), None)
            if kind is None:
                continue
            totals["tried"] += 1
            totals[kind] += 1
            if kind in ("missed", "timeout"):
                fn = (m.get("function") or {}).get("function_name", "")
                line = m["span"]["start"]["line"]
                if in_planted_branch(m["file"], line):
                    kind += ", planted-bug branch"
                missed.append({"kind": kind, "file": m["file"], "line": line,
                               "function": fn, "change": m["name"].split(": ", 1)[-1].rsplit(" in ", 1)[0],
                               "diff": o.get("diff_path")})
    rank = {"missed": 0, "timeout": 2}
    missed.sort(key=lambda r: (rank.get(r["kind"], 1), r["file"], r["line"]))
    totals["planted"] = sum("planted" in r["kind"] for r in missed)
    return totals, missed


def markdown(title, totals, missed) -> str:
    lines = [f"### {title}", "",
             "| tried | caught | missed | timed out | unviable |", "|---:|---:|---:|---:|---:|",
             f"| {totals['tried']} | {totals['caught']} | {totals['missed']} | {totals['timeout']} "
             f"| {totals['unviable']} |", ""]
    if totals.get("planted"):
        lines += [f"{totals['planted']} of the missed mutants are in planted-bug branches, "
                  "code that only the tests run.", ""]
    if missed:
        lines += ["| where | function | change | outcome |", "|---|---|---|---|"]
        for r in missed:
            change = r["change"].replace("|", "\\|")
            lines.append(f"| `{r['file']}:{r['line']}` | `{r['function']}` | {change} | {r['kind']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", help="mutants.out directories")
    ap.add_argument("--title", default="Rust mutants (cargo-mutants, engine/)")
    ap.add_argument("--json", default=None, help="also write the totals and missed mutants here")
    a = ap.parse_args()
    totals, missed = load(a.dirs)
    sys.stdout.write(markdown(a.title, totals, missed))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"totals": totals, "missed": missed}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
