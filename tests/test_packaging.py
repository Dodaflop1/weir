"""Packaging (LUC-115): every package Weir imports is declared, as a dependency
or as an optional extra, so a clean `pip install weir-signals` can run a
backtest. pandas used to be missing: it came only with the `dev` extra."""

import ast
import importlib.metadata
import os
import re
import sys
import unittest

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402

# Imported only when the user asks for them (README: Polars / Arrow input, exchange calendars).
OPTIONAL = {"pyarrow": "arrow", "exchange_calendars": "calendars", "polars": "polars"}


def third_party_imports() -> set:
    """Top-level names of the non-standard-library modules the `weir` package imports."""
    found = set()
    pkg = os.path.dirname(weir.__file__)
    for folder, _, files in os.walk(pkg):
        for name in files:
            if not name.endswith(".py"):
                continue
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                    mods = [n.module]
                else:
                    continue
                found |= {m.split(".")[0] for m in mods}
    return {m for m in found if m not in sys.stdlib_module_names and m != "weir"}


def names(reqs) -> set:
    return {re.split(r"[\s<>=!~;\[]", r, maxsplit=1)[0].lower().replace("-", "_") for r in reqs}


def declared():
    """(dependencies, {extra: requirements}) from pyproject.toml, or from the
    installed distribution's metadata when the tests run against an install."""
    path = os.path.join(ROOT, "pyproject.toml")
    if os.path.exists(path):
        import tomllib
        with open(path, "rb") as f:
            project = tomllib.load(f)["project"]
        return names(project["dependencies"]), {k: names(v) for k, v in project["optional-dependencies"].items()}
    reqs = importlib.metadata.requires("weir-signals") or []
    deps = names(r for r in reqs if "extra ==" not in r)
    extras = {}
    for r in reqs:
        m = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", r)
        if m:
            extras.setdefault(m.group(1), set()).update(names([r]))
    return deps, extras


class Dependencies(unittest.TestCase):
    def test_pandas_is_a_dependency(self):
        deps, _ = declared()
        self.assertIn("pandas", deps)
        self.assertIn("numpy", deps)

    def test_every_import_is_declared(self):
        deps, extras = declared()
        for mod in sorted(third_party_imports()):
            with self.subTest(mod):
                if mod in OPTIONAL:
                    self.assertIn(mod, extras.get(OPTIONAL[mod], set()), f"extra [{OPTIONAL[mod]}]")
                else:
                    self.assertIn(mod, deps)


if __name__ == "__main__":
    unittest.main()
