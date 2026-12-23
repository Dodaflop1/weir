"""The C interface against its frozen copy (design 0042, §4): ``tests/api/include/weir.h`` and ``tests/api/smoke.c``.

    python scripts/c_api.py              # the current weir.h must hold every declaration of the frozen one
    python scripts/c_api.py --add        # freeze what is new in weir.h, when nothing frozen changed
    python scripts/c_api.py --rerecord   # freeze the current weir.h and smoke.c, whatever changed

Compared: every function's return and argument types (an argument's name may change), every struct's fields in order
(a field more would change its size), and every ``WEIR_*`` constant's value. The private section isn't part of it. A
change to a declaration in the "futures chains" section is marked provisional.

``smoke.c`` is ``engine-capi/tests/c/smoke.c`` as it was then. The ``api`` workflow compiles it with
``WEIR_SMOKE_KEPT`` and runs it on the current library twice: built with the frozen header, as a program compiled long
ago, and with the current one, as a program compiled again.

**The freeze is at 1.0** (CONTRIBUTING.md, "The public API's records"). Until then ``--rerecord`` takes any change. From
1.0 on it refuses one that isn't provisional, and never touches ``smoke.c``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = os.path.join(ROOT, "engine-capi", "include", "weir.h")
SMOKE = os.path.join(ROOT, "engine-capi", "tests", "c", "smoke.c")
FROZEN_HEADER = os.path.join(ROOT, "tests", "api", "include", "weir.h")
FROZEN_SMOKE = os.path.join(ROOT, "tests", "api", "smoke.c")
PROVISIONAL = "/* ------------------------------------------------- futures chains"
PRIVATE = "/* ---------------------------------------------------------------- private"


def text_of(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def public_part(header: str) -> str:
    """The header without its private section, still a whole header."""
    if header.count(PRIVATE) != 1:
        raise ValueError("weir.h has no private section, or two")
    return header[:header.index(PRIVATE)] + header[header.rindex("#ifdef __cplusplus"):]


def spaced(c: str) -> str:
    """One spelling: ``const double *const *``, whatever the spaces and line breaks were."""
    return re.sub(r"\*\s+(?=\*)", "*", re.sub(r"\s*\*\s*", " *", " ".join(c.split()))).strip()


def types_of(arguments: str) -> str:
    """``const WeirProgram *p, size_t i`` as ``const WeirProgram *, size_t``."""
    if spaced(arguments) == "void":
        return "void"
    return ", ".join(spaced(re.sub(r"\w+\s*$", "", a)) for a in arguments.split(","))


def declarations(header: str) -> dict:
    """name -> (what it is, whether it is provisional), of the public part of a header."""
    found: dict = {}
    if header.count(PROVISIONAL) != 1:
        raise ValueError("weir.h has no `futures chains` section, or two")
    at = header.index(PROVISIONAL)
    for part, provisional in ((header[:at], False), (header[at:], True)):
        part = re.sub(r"/\*.*?\*/", " ", part, flags=re.S)
        constants = re.findall(r"^#define (WEIR_\w+)[ \t]+(.+?)[ \t]*$", part, flags=re.M)
        part = re.sub(r"^#.*$|extern \"C\" \{|^\}$", "", part, flags=re.M)
        structs = re.findall(r"typedef struct (\w+) \{(.*?)\} \1;", part, flags=re.S)
        rest = re.sub(r"typedef struct (\w+) \{.*?\} \1;", "", part, flags=re.S)
        opaque = re.findall(r"typedef struct (\w+) \1;", rest)
        rest = re.sub(r"typedef struct (\w+) \1;", "", rest)
        functions = [d for d in map(str.strip, rest.split(";")) if d]
        said = [(n, v) for n, v in constants]
        said += [(f"struct {n}", "{ " + " ".join(f"{spaced(f)};" for f in body.split(";") if f.strip()) + " }")
                 for n, body in structs]
        said += [(f"struct {n}", "opaque") for n in opaque]
        for d in functions:
            m = re.fullmatch(r"(.+?)(\bweir_\w+)\s*\((.*)\)", d, flags=re.S)
            if not m:
                raise ValueError(f"weir.h: not a declaration this script can read: {d!r}")
            said.append((f"{m[2]}()", f"{spaced(m[1])} ({types_of(m[3])})"))
        for name, what in said:
            if name in found:
                raise ValueError(f"weir.h declares {name} twice")
            found[name] = (what, provisional)
    return found


def compare(frozen: dict, now: dict) -> tuple[list, list]:
    """([(what broke, whether it was provisional)], [what is new])."""
    broken = []
    for name, (what, provisional) in frozen.items():
        if name not in now:
            broken.append((f"removed: {name}: {what}", provisional))
        elif now[name][0] != what:
            broken.append((f"changed: {name}: was {what}, is {now[name][0]}", provisional))
        elif now[name][1] and not provisional:
            broken.append((f"changed: {name} is now provisional", False))
    return broken, [f"new: {name}: {what}" for name, (what, _) in now.items() if name not in frozen]


def released_1(version: str) -> bool:
    return int(version.split(".")[0]) >= 1


def version() -> str:
    return re.search(r'^version = "([^"]+)"', text_of(os.path.join(ROOT, "engine-capi", "Cargo.toml")), re.M)[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare the C interface with its frozen copy.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--add", action="store_true", help="freeze what is new")
    what.add_argument("--rerecord", action="store_true", help="freeze the current header and smoke.c as they are")
    args = parser.parse_args(argv)
    frozen_at_1 = released_1(version())
    current = public_part(text_of(HEADER))
    now = declarations(current)
    frozen = declarations(text_of(FROZEN_HEADER)) if os.path.exists(FROZEN_HEADER) else {}
    broken, new = compare(frozen, now)
    refused = [b for b, provisional in broken if not provisional] if frozen_at_1 else []
    if args.rerecord and not refused or args.add and not broken:
        os.makedirs(os.path.dirname(FROZEN_HEADER), exist_ok=True)
        with open(FROZEN_HEADER, "w", encoding="utf-8", newline="\n") as f:
            f.write(current)
        if args.rerecord and not frozen_at_1:
            shutil.copyfile(SMOKE, FROZEN_SMOKE)
        print(f"frozen: {len(now)} declarations ({len(broken)} removed or changed, {len(new)} new)")
        return 0
    if broken:
        print(f"{len(broken)} change(s) to weir.h that can break a C program, compiled or not (design 0042):",
              *(f"  {b}{' [provisional]' if p else ''}" for b, p in broken),
              "From 1.0 on, undo them: new data gets a new function or a new struct. Before 1.0, or for a [provisional] "
              "function, a change needs a changelog entry; then accept them with",
              "  python scripts/c_api.py --rerecord", sep="\n", file=sys.stderr)
        return 1
    print(f"weir.h holds all {len(frozen)} frozen declarations" + "".join(f"\n  {n}" for n in new)
          + ("\nfreeze these too when they are released: python scripts/c_api.py --add" if new else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
