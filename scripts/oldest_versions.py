"""The oldest Python, numpy and pandas that Weir promises to run on, read from ``pyproject.toml``.

    python scripts/oldest_versions.py          # prints pins for pip: numpy==1.24 pandas==2.0
    python scripts/oldest_versions.py --extra calendars  # the same for an optional extra: exchange_calendars==...
    python scripts/oldest_versions.py --check  # fails unless this Python, and what it has installed, are exactly those

The tests workflow's "oldest versions" job installs the first and then runs the second, so it can't drift from
``pyproject.toml``: a changed minimum there changes what the job installs, and fails it until its Python matches.
Its "newest versions" job tests the CME calendar on the oldest version the ``calendars`` extra allows.
"""

import argparse
import os
import re
import sys
import tomllib
from importlib import metadata

PYPROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyproject.toml")


def minimums(extra=None) -> tuple:
    """(the oldest Python, {package: its oldest version}), of an optional extra when one is named. Every dependency
    must be a plain ``name>=version``: with any other form the oldest version isn't known, so it is an error, not a
    guess."""
    with open(PYPROJECT, "rb") as f:
        project = tomllib.load(f)["project"]

    def oldest(text, pattern):
        m = re.fullmatch(pattern + r">=\s*(\d+(?:\.\d+)*)", text.strip())
        if m is None:
            sys.exit(f"pyproject.toml: can't read the oldest version from {text!r}")
        return m.groups()
    dependencies = project["optional-dependencies"][extra] if extra else project["dependencies"]
    python, = oldest(project["requires-python"], "")
    return python, dict(oldest(d, r"([A-Za-z0-9._-]+?)\s*") for d in dependencies)


def same_version(a: str, b: str) -> bool:
    """1.24 is 1.24.0, and isn't 1.24.4."""
    x, y = ([int(p) for p in v.split(".")] for v in (a, b))
    n = max(len(x), len(y))
    return x + [0] * (n - len(x)) == y + [0] * (n - len(y))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="check the running Python and its installed packages")
    ap.add_argument("--extra", help="an optional extra's packages instead of Weir's own")
    args = ap.parse_args()
    python, packages = minimums(args.extra)
    if not args.check:
        print(" ".join(f"{name}=={version}" for name, version in packages.items()))
        return
    found = {}
    if not args.extra:
        found["python"] = (".".join(map(str, sys.version_info[:len(python.split("."))])), python)
    found.update({name: (metadata.version(name), version) for name, version in packages.items()})
    wrong = [f"{name} is {got}, not {want}" for name, (got, want) in found.items() if not same_version(got, want)]
    if wrong:
        sys.exit("not the oldest versions in pyproject.toml: " + "; ".join(wrong))
    print("the oldest versions in pyproject.toml: " + ", ".join(f"{k} {got}" for k, (got, _) in found.items()))


if __name__ == "__main__":
    main()
