"""The Rust API against its records (design 0042, §4), in two ways, since neither sees everything.

    python scripts/rust_api.py            # fails on a change that can break a user's code and isn't recorded
    python scripts/rust_api.py --add      # add what is new to the listing
    python scripts/rust_api.py --accept   # accept every change found: writes both files in tests/api/

**The listing**, ``tests/api/rust.txt``: every public item of ``weir-signals`` with its types, one per line: a method's
arguments and what it returns, a field's type, a constant's type and value, an enum's variants (with their numbers, when
none holds anything), the traits a type implements, ``#[non_exhaustive]``. It is read from rustdoc's own JSON, so nothing is
missed, and ``#[doc(hidden)]`` items aren't in it. An argument's name isn't part of it.

**cargo-semver-checks** compares with the newest version on crates.io. It knows rules of Rust the listing can't
express (an auto trait lost, a trait that can no longer be a ``dyn``...), but it doesn't look at types: a method that
returns something else passes it. A breaking change since that release that is meant is in ``tests/api/rust_accepted.txt``.
Each line names the release it breaks from: once the next one is out, the comparison is with that, and the old
lines no longer count. ``--release-type minor`` leaves the version numbers out of it: what may break is decided
by the list, not by the version in ``Cargo.toml``.

Both need the Rust the ``api`` workflow pins (rustdoc's JSON changes between versions): ``RUSTUP_TOOLCHAIN=1.97.0``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import python_api

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, "tests", "api", "rust_accepted.txt")
LISTING = os.path.join(ROOT, "tests", "api", "rust.txt")
LISTING_HEADER = """\
# The public Rust API of weir-signals, one item per line with its types (design 0042, section 4). The api workflow
# compares it with the code. Don't edit it by hand:
#   python scripts/rust_api.py --add      add what is new
#   python scripts/rust_api.py --accept   accept every change, to this file and to rust_accepted.txt
"""
RENAMED: dict = {}   # an item's id -> its public name, where a `pub use ... as` gives it another
FORMAT = 57   # of rustdoc's JSON, which Rust 1.97 writes
COMMAND = ["cargo", "semver-checks", "--package", "weir-signals", "--release-type", "minor", "--color", "never"]
HEADER = """\
# Breaking changes to the Rust API since the release named, each meant and in the changelog (design 0042, section 4).
# scripts/rust_api.py reads it. Don't add to it by hand: python scripts/rust_api.py --accept
"""
# where an item is: "... in /path/chain.rs:54", "..., previously in file C:\path\chain_api.rs:75"
_WHERE = re.compile(r",? (?:previously )?in (?:file )?(?:/|[A-Za-z]:[\\/]).*$")


# ------------------------------------------------------------------ the listing

def generics(args) -> str:
    """``<Program, LoadError>`` of a path."""
    if not args:
        return ""
    inside = args["angle_bracketed"]
    shown = [a["lifetime"] if "lifetime" in a else type_text(a["type"]) for a in inside["args"]]
    shown += [f"{c['name']} = {type_text(c['binding']['equality']['type'])}" for c in inside["constraints"]]
    return f"<{', '.join(shown)}>" if shown else ""


def bounds(given) -> str:
    out = []
    for b in given:
        (what, v), = b.items()
        out.append(v["trait"]["path"] + generics(v["trait"]["args"]) if what == "trait_bound" else v)
    return " + ".join(out)


def type_text(t) -> str:
    """A type as Rust writes it. A sort of type the API doesn't have yet is an error, never left out."""
    if t is None:
        return "()"
    (what, v), = t.items()
    if what in ("primitive", "generic"):
        return v
    if what == "resolved_path":
        return RENAMED.get(v["id"], v["path"]) + generics(v["args"])
    if what == "borrowed_ref":
        lives = v["lifetime"] + " " if v["lifetime"] else ""
        return "&" + lives + ("mut " if v["is_mutable"] else "") + type_text(v["type"])
    if what == "raw_pointer":
        return ("*mut " if v["is_mutable"] else "*const ") + type_text(v["type"])
    if what == "slice":
        return f"[{type_text(v)}]"
    if what == "array":
        return f"[{type_text(v['type'])}; {v['len']}]"
    if what == "tuple":
        return "(" + ", ".join(map(type_text, v)) + ")"
    if what == "impl_trait":
        return f"impl {bounds(v)}"
    if what == "dyn_trait":
        return "dyn " + " + ".join([x["trait"]["path"] + generics(x["trait"]["args"]) for x in v["traits"]]
                                   + [v["lifetime"]] * bool(v["lifetime"]))
    if what == "qualified_path":
        return f"<{type_text(v['self_type'])} as {v['trait']['path']}>::{v['name']}"
    raise ValueError(f"scripts/rust_api.py can't write this type yet: {t}")


def parameters(given) -> str:
    """``<'a, T: Copy>``, of a function or a type."""
    if given["where_predicates"]:
        raise ValueError(f"scripts/rust_api.py can't write a `where` yet: {given['where_predicates']}")
    out = []
    for p in given["params"]:
        (what, v), = p["kind"].items()
        if what == "lifetime":
            out.append(p["name"] + (f": {' + '.join(v['outlives'])}" if v["outlives"] else ""))
        elif what == "const":
            out.append(f"const {p['name']}: {type_text(v['type'])}")
        elif not v["is_synthetic"]:   # not `impl AsRef<Path>`, which its argument shows
            out.append(p["name"] + (f": {bounds(v['bounds'])}" if v["bounds"] else ""))
    return f"<{', '.join(out)}>" if out else ""


def written(it) -> str:
    """A constant's value as the source has it, where rustdoc only says ``_``: an array of names, say."""
    at = it["span"]
    if not at:
        return ""
    with open(os.path.join(ROOT, at["filename"]), encoding="utf-8") as f:
        lines = f.read().split("\n")[at["begin"][0] - 1:at["end"][0]]
    return " ".join(" ".join(lines).partition(" =")[2].strip().rstrip(";").split())


def function_text(fn) -> str:
    sig, how = fn["sig"], fn["header"]
    words = "".join(f"{w} " for w in ("const", "async", "unsafe") if how[f"is_{w}"])
    given = parameters(fn["generics"])
    args = ", ".join(type_text(t).replace("Self", "self") if name == "self" else type_text(t) for name, t in sig["inputs"])
    return f"{words}fn{given}({args})" + ("" if sig["output"] is None else f" -> {type_text(sig['output'])}")


def listing(doc: dict) -> dict:
    """``name -> what it is`` of every public item in rustdoc's JSON."""
    if doc["format_version"] != FORMAT:
        raise ValueError(f"this Rust writes rustdoc's JSON in format {doc['format_version']}; the script reads {FORMAT}: "
                         "run it with RUSTUP_TOOLCHAIN=1.97.0")
    index = doc["index"]
    uses = [it["inner"]["use"] for it in index.values() if "use" in it["inner"]]
    RENAMED.clear()
    RENAMED.update({u["id"]: u["name"] for u in uses if u["source"].split("::")[-1] != u["name"]})
    facts = python_api.Facts()

    def item(i):
        return index[str(i)]

    def add(name, it, what, provisional):
        what += " #[non_exhaustive]" if "non_exhaustive" in it["attrs"] else ""
        what += " (deprecated)" if it["deprecation"] else ""
        facts.put(name, what, provisional or "**Provisional**" in (it["docs"] or ""))

    def fields(name, ids, provisional):
        for f in map(item, ids):
            if f is not None:   # a private field of a tuple
                add(f"{name}.{f['name']}", f, type_text(f["inner"]["struct_field"]), provisional)

    def visit(it, path, provisional=False, renamed=None):
        (what, v), = it["inner"].items()
        if what == "use":
            if v["is_glob"]:
                raise ValueError(f"scripts/rust_api.py can't list `pub use {v['source']}::*` yet")
            visit(item(v["id"]), path, renamed=v["name"])   # `pub use chain::Roll as ChainRoll`
            return
        name = f"{path}::{renamed or it['name']}"
        provisional = provisional or "**Provisional**" in (it["docs"] or "")
        if what == "module":
            for i in v["items"]:
                visit(item(i), name if path else it["name"])
        elif what == "constant" or what == "assoc_const":
            value = v["const"]["value"] if what == "constant" else v["value"]
            value = value or written(it)
            add(name, it, f"const {type_text(v['type'])}" + (f" = {value}" if value else ""), provisional)
        elif what == "type_alias":
            add(name, it, f"type = {type_text(v['type'])}", provisional)
        elif what == "function":
            add(name, it, function_text(v), provisional)
        elif what in ("struct", "enum"):
            add(name, it, what + parameters(v["generics"]), provisional)
            if what == "struct":
                (kind, inside), = v["kind"].items() if isinstance(v["kind"], dict) else (("unit", None),)
                ids = inside["fields"] if kind == "plain" else [i for i in inside or () if i is not None]
                fields(name, ids, provisional)
                if kind == "plain" and not inside["has_stripped_fields"]:
                    facts.put(f"{name} {{}}", "every field is public", provisional)
            else:
                number, variants = -1, [item(i) for i in v["variants"]]
                plain = all(x["inner"]["variant"]["kind"] == "plain" for x in variants)
                for variant in variants:
                    kind, given = variant["inner"]["variant"]["kind"], variant["inner"]["variant"]["discriminant"]
                    number = int(given["value"]) if given else number + 1
                    of = f"{name}::{variant['name']}"
                    add(of, variant, f"variant, {number} as a number" if plain else "variant", provisional)
                    if isinstance(kind, dict):
                        (_, inside), = kind.items()
                        fields(of, inside["fields"] if isinstance(inside, dict) else inside, provisional)
            for impl in map(item, v["impls"]):
                body = impl["inner"]["impl"]
                if body["is_synthetic"] or body["blanket_impl"]:
                    continue   # every type's: `Send`, `Into`; cargo-semver-checks watches the auto traits
                parameters(body["generics"])   # an error if it has a bound this script can't write
                if body["trait"] is None:
                    for i in body["items"]:
                        visit(item(i), name, provisional)
                elif body["trait"]["path"] != "StructuralPartialEq":
                    of = f"{name} as {body['trait']['path']}{generics(body['trait']['args'])}"
                    facts.put(of, "impl", provisional)
                    for kind in map(item, body["items"]):   # `type Item = f64;`
                        if "assoc_type" in kind["inner"]:
                            facts.put(f"{of}::{kind['name']}", f"type = {type_text(kind['inner']['assoc_type']['type'])}",
                                      provisional)
        else:
            raise ValueError(f"scripts/rust_api.py can't list a {what} yet: {name}")

    visit(item(doc["root"]), "")
    return dict(facts)


def rustdoc() -> dict:
    """The crate's documentation as JSON. Stable Rust writes it when told that it is a nightly, as cargo-semver-checks
    does."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "RUSTC_BOOTSTRAP": "1", "RUSTDOCFLAGS": "-Z unstable-options --output-format json"}
        subprocess.run(["cargo", "doc", "--quiet", "--no-deps", "--package", "weir-signals", "--target-dir", tmp], cwd=ROOT,
                       env=env, check=True)
        with open(os.path.join(tmp, "doc", "weir_signals.json"), encoding="utf-8") as f:
            return json.load(f)


# ------------------------------------------------------------------ cargo-semver-checks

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


def compare_listing(add: bool, accept: bool) -> str:
    """What the listing says, "" when it agrees."""
    now = listing(rustdoc())
    listed = python_api.read(LISTING) if os.path.exists(LISTING) else {}
    broken, new = python_api.compare(listed, now)
    if accept:
        python_api.write(now, LISTING, LISTING_HEADER)
        broken, new = [], []
    elif add:
        python_api.write({**listed, **{n: w for n, w in now.items() if n not in listed}}, LISTING, LISTING_HEADER)
        new = []
    out = [f"{len(broken)} change(s) to an item or its types:", *("  " + b for b in broken)] if broken else []
    if new:
        out += [f"{len(new)} addition(s) not in the listing yet; add them with", "  python scripts/rust_api.py --add",
                *("  " + n for n in new)]
    return "\n".join(out)


def compare_release(accept: bool) -> str:
    """What cargo-semver-checks says that isn't accepted."""
    run = subprocess.run(COMMAND, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    print(run.stdout)
    release, found = parse(run.stdout)
    if run.returncode and not found:
        return f"cargo-semver-checks failed (exit code {run.returncode})"
    if accept:
        with open(FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write(HEADER + "".join(f"{release} {change}\n" for change in found))
    accepted = read().get(release, set())
    new = [change for change in found if change not in accepted]
    if new:
        return "\n".join([f"{len(new)} change(s) since {release} that cargo-semver-checks finds breaking:",
                          *("  " + change for change in new)])
    print(f"cargo-semver-checks: nothing breaks {release}" + (f" but the {len(found)} accepted change(s)" if found else ""))
    return ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare the Rust API with its records.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--add", action="store_true", help="add what is new to the listing")
    what.add_argument("--accept", action="store_true", help="accept every change found")
    args = parser.parse_args(argv)
    try:
        said = [text for text in (compare_release(args.accept), compare_listing(args.add, args.accept)) if text]
    except (ValueError, OSError, subprocess.CalledProcessError) as e:   # another Rust, a tool not installed, ...
        print(f"scripts/rust_api.py: {e}", file=sys.stderr)
        return 1
    if said:
        print("\n".join(said) + "\nFrom 1.0 on, undo what breaks users' code. Before 1.0, or for a provisional item "
              "(futures), a change needs a changelog entry; then accept it with\n  python scripts/rust_api.py --accept",
              file=sys.stderr)
        return 1
    print("the listing agrees with the code (tests/api/rust.txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
