"""The Rust API against the last release on crates.io (design 0042, §4), with ``cargo-semver-checks``.

    python scripts/rust_api.py            # fails on a change that can break a user's code and isn't accepted yet
    python scripts/rust_api.py --accept   # accept what it finds: write it to tests/api/rust_accepted.txt

``cargo-semver-checks`` compares ``weir-signals`` here with the newest version published. A breaking change that is meant
(before 1.0, or to a provisional item: futures) is listed in ``tests/api/rust_accepted.txt``, so that it is seen in review
and any other one still fails. Each line names the release it breaks from: once the next one is out, the
comparison is with that, and the old lines no longer count.

The version numbers are left out of it (``--release-type minor``): what may break is decided by the list, not by the
version in ``Cargo.toml``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, "tests", "api", "rust_accepted.txt")
COMMAND = ["cargo", "semver-checks", "--package", "weir-signals", "--release-type", "minor", "--color", "never"]
HEADER = """\
# Breaking changes to the Rust API since the release named, each meant and in the changelog (design 0042, section 4).
# scripts/rust_api.py reads it. Don't add to it by hand: python scripts/rust_api.py --accept
"""
# where an item is: "... in /path/chain.rs:54", "..., previously in file C:\path\chain_api.rs:75"
_WHERE = re.compile(r",? (?:previously )?in (?:file )?(?:/|[A-Za-z]:[\\/]).*$")


def parse(output: str) -> tuple[str, list]:
    """(the release compared with, ``lint: item`` of every failure) from the tool's report."""
    release = re.search(r"Checking weir-signals v(\S+) ->", output)
    if not release:
        raise ValueError("cargo-semver-checks compared nothing")
    found, lints = [], 0
    for part in re.split(r"^--- failure ", output, flags=re.M)[1:]:
        lints += 1
        items = re.search(r"^Failed in:\n((?:  .+\n?)+)", part, flags=re.M)
        if not items:
            raise ValueError(f"can't read what failed in: {part}")
        found += [f"{part.partition(':')[0]}: {_WHERE.sub('', line.strip())}" for line in items[1].splitlines()]
    failed = re.search(r"checks: \d+ pass, (\d+) fail", output)
    if int(failed[1] if failed else 0) != lints:   # a report in another form must not pass for a clean one
        raise ValueError("can't read every failure in the report of cargo-semver-checks")
    return release[1], sorted(set(found))


def read(path: str = FILE) -> dict:
    """release -> the breaking changes accepted since it."""
    accepted: dict = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    release, _, change = line.strip().partition(" ")
                    accepted.setdefault(release, set()).add(change)
    return accepted


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare the Rust API with the last release on crates.io.")
    parser.add_argument("--accept", action="store_true", help="accept the breaking changes found")
    args = parser.parse_args(argv)
    run = subprocess.run(COMMAND, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    print(run.stdout)
    release, found = parse(run.stdout)
    if run.returncode and not found:
        print(f"cargo-semver-checks failed (exit code {run.returncode})", file=sys.stderr)
        return 1
    if args.accept:
        with open(FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write(HEADER + "".join(f"{release} {change}\n" for change in found))
    accepted = read().get(release, set())
    new = [change for change in found if change not in accepted]
    if new:
        print(f"{len(new)} change(s) since {release} that can break users' Rust code (design 0042):", file=sys.stderr)
        print("".join(f"  {change}\n" for change in new) + "From 1.0 on, undo them. Before 1.0, or for a provisional "
              "item (futures), a change needs a changelog entry; then accept them with\n"
              "  python scripts/rust_api.py --accept", file=sys.stderr)
        return 1
    print(f"nothing breaks the Rust API of {release}" + (f" but the {len(found)} accepted change(s)" if found else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
