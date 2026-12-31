"""Packaging (LUC-115): every package Weir imports is declared, as a dependency
or as an optional extra, so a clean `pip install weir-signals` can run a
backtest. pandas used to be missing: it came only with the `dev` extra."""

import ast
import importlib.metadata
import os
import re
import subprocess
import sys
import tempfile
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


# Two backtests and `weir.engine()`, every warning recorded: the fallback must warn exactly once. Each
# warning prints its category, the file it points at, and its message.
FALLBACK = """
import sys, warnings, numpy as np, weir
from weir import Price, ema, signal
mode = sys.argv[1] if len(sys.argv) > 1 else ""
warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as seen:
    if mode == "ignore-weir":
        warnings.simplefilter("ignore", weir.WeirWarning)   # quieting a backtest's data warnings
    @signal
    def s(close: Price):
        return ema(close, 3)
    if mode == "rust":
        try:
            s.backtest(close=np.arange(10.0), engine="rust")
        except RuntimeError as e:
            print("raised", e)
            print("warnings at the raise:", len([w for w in seen if "could not be loaded" in str(w.message)]))
    elif mode == "sweep":
        import pandas as pd
        from weir import Orders, strategy
        def make(n=3):
            @strategy
            def st(open: Price, high: Price, low: Price, close: Price):
                return Orders(entry=close > ema(close, n), exit=close < ema(close, n))
            return st
        px = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, 300))
        bars = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px},
                            index=pd.date_range("2024-01-01", periods=300, freq="D"))
        weir.sweep(make, bars, grid={"n": [2, 3, 4, 5, 6, 7, 8, 9]}, workers=4, chunk=1, start_method="fork")
    else:
        s.backtest(close=np.arange(10.0))
        s.backtest(close=np.arange(10.0))
    print(weir.engine())
for w in seen:
    print(w.category.__name__, "|", w.filename, "|", w.message)
"""


class EngineFallback(unittest.TestCase):
    """LUC-115: when the Rust engine can't be loaded, Weir runs on the Python
    engine; it used to do so silently. It now warns once, saying why, with an
    `EngineWarning` pointing at the user's call."""

    def run_fallback(self, mode="", **env):
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(weir.__file__)))
        full = {k: v for k, v in os.environ.items() if k not in ("WEIR_ENGINE", "WEIR_ENGINE_LIB")}
        full.update(env, PYTHONPATH=pkg)
        out = subprocess.run([sys.executable, "-c", FALLBACK, mode], env=full, capture_output=True, text=True,
                             timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.strip().splitlines()
        engine = next(ln for ln in lines if ln in ("rust", "python"))
        return engine, [w for w in lines if "Rust engine could not be loaded" in w], out.stdout

    MISSING = os.path.join(tempfile.gettempdir(), "no-such-weir-lib.so")

    def test_a_missing_library_warns_once_at_the_users_call(self):
        engine, warned, _ = self.run_fallback(WEIR_ENGINE_LIB=self.MISSING)
        self.assertEqual(engine, "python")
        self.assertEqual(len(warned), 1, warned)
        self.assertTrue(warned[0].startswith("EngineWarning | <string> |"), warned[0])
        self.assertIn("no-such-weir-lib.so", warned[0])
        self.assertIn("WEIR_ENGINE=python", warned[0])

    def test_a_library_that_fails_to_load_warns_once_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "libweir_engine.so")
            with open(bad, "w") as f:
                f.write("not a shared library")
            engine, warned, _ = self.run_fallback(WEIR_ENGINE_LIB=bad)
        self.assertEqual(engine, "python")
        self.assertEqual(len(warned), 1, warned)
        self.assertIn(bad, warned[0])

    NAME = "libno-such-weir.so"

    def check_not_repeated(self, os_msg, text):
        """The warning carries the OS's message as it is (but a trailing period), and Weir adds no
        "<name>: " of its own in front of a message that already names the file: the name appears as often
        as the OS wrote it, however many times that is (once on Linux and Windows, five times on macOS)."""
        self.assertIn(os_msg.rstrip(". "), text)
        want = os_msg.count(self.NAME) if self.NAME in os_msg else 1
        self.assertEqual(text.count(self.NAME), want, text)
        self.assertNotIn("..", text)

    def test_a_missing_bare_name_is_named_as_the_os_names_it(self):
        import ctypes
        try:
            ctypes.CDLL(self.NAME)
            self.skipTest(f"{self.NAME} exists here")
        except OSError as e:
            os_msg = str(e)
        _, warned, _ = self.run_fallback(WEIR_ENGINE_LIB=self.NAME)
        self.assertEqual(len(warned), 1, warned)
        self.check_not_repeated(os_msg, warned[0])

    def warning_for(self, os_msg):
        """The fallback warning for a bare library name whose load fails with ``os_msg`` (a mocked loader)."""
        import ctypes
        import warnings
        from unittest import mock
        from weir import engine_rust
        with mock.patch.object(engine_rust, "_LIB_PATH", self.NAME), \
                mock.patch.object(engine_rust, "_lib", None), mock.patch.object(engine_rust, "_load_error", None), \
                mock.patch.object(engine_rust, "_warned", False), \
                mock.patch.object(ctypes, "CDLL", side_effect=OSError(os_msg)), \
                mock.patch.dict(os.environ, {"WEIR_ENGINE": ""}), warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            self.assertFalse(engine_rust.available())
            return str(seen[-1].message)

    def test_loader_messages_of_every_platform_are_not_repeated(self):
        messages = {
            "linux": f"{self.NAME}: cannot open shared object file: No such file or directory",
            "windows": f"Could not find module '{self.NAME}' (or one of its dependencies). Try using the full "
                       "path with constructor syntax.",
            "macos": f"dlopen({self.NAME}, 0x0006): tried: '{self.NAME}' (no such file), "
                     f"'/System/Volumes/Preboot/Cryptexes/OS{self.NAME}' (no such file), '/usr/lib/{self.NAME}' "
                     f"(no such file, not in dyld cache), '{self.NAME}' (no such file)",
            "unnamed": "the specified module could not be found",
        }
        for platform, os_msg in messages.items():
            with self.subTest(platform=platform):
                self.check_not_repeated(os_msg, self.warning_for(os_msg))

    def test_ignoring_weir_warnings_does_not_hide_it(self):
        _, warned, _ = self.run_fallback("ignore-weir", WEIR_ENGINE_LIB=self.MISSING)
        self.assertEqual(len(warned), 1, warned)
        self.assertFalse(issubclass(weir.EngineWarning, weir.WeirWarning))

    def test_asking_for_rust_raises_without_warning(self):
        _, _, out = self.run_fallback("rust", WEIR_ENGINE_LIB=self.MISSING)
        self.assertIn("raised the Rust engine is not available", out)
        self.assertIn("no-such-weir-lib.so", out)
        self.assertIn("warnings at the raise: 0", out)

    def test_asking_for_the_python_engine_does_not_warn(self):
        engine, warned, _ = self.run_fallback(WEIR_ENGINE="python")
        self.assertEqual((engine, warned), ("python", []))

    @unittest.skipUnless(sys.platform.startswith("linux"), "LD_LIBRARY_PATH and fork")
    def test_a_bare_library_name_is_found_on_the_loader_path(self):
        from weir import engine_rust
        if weir.engine() != "rust":
            self.skipTest("the Rust engine is not built")
        lib = os.path.abspath(engine_rust._LIB_PATH)
        engine, warned, _ = self.run_fallback(WEIR_ENGINE_LIB=os.path.basename(lib),
                                              LD_LIBRARY_PATH=os.path.dirname(lib))
        self.assertEqual((engine, warned), ("rust", []))

    @unittest.skipUnless(sys.platform.startswith("linux"), "fork")
    def test_a_sweep_warns_once_not_once_per_worker(self):
        _, warned, _ = self.run_fallback("sweep", WEIR_ENGINE_LIB=self.MISSING)
        self.assertEqual(len(warned), 1, warned)


class PyPIReadme(unittest.TestCase):
    """PyPI shows the README without the repository around it, so its relative links would lead nowhere there."""

    def setUp(self):
        if not os.path.exists(os.path.join(ROOT, "scripts", "pypi_readme.py")):
            self.skipTest("not a source tree")
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import pypi_readme
        self.m = pypi_readme

    def test_links_pictures_and_headings(self):
        text = ('[a](docs/a.md#x) [b](#here) [c](https://example.com/c) [`d.py`](examples/d.py) <img src="docs/e.svg" '
                'alt="e">\n`[f](docs/f.md)`\n```python\nx[0](docs/g)\n```\n')
        page = "https://github.com/Dodaflop1/weir/blob/v1.2.3"
        self.assertEqual(self.m.pypi_readme(text, "1.2.3"), (
            f'[a]({page}/docs/a.md#x) [b]({page}/README.md#here) [c](https://example.com/c) '
            f'[`d.py`]({page}/examples/d.py) <img '
            'src="https://raw.githubusercontent.com/Dodaflop1/weir/v1.2.3/docs/e.svg" '
            'alt="e">\n`[f](docs/f.md)`\n```python\nx[0](docs/g)\n```\n'))

    def test_no_relative_link_is_left_and_every_file_exists(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            source = f.read()
        built = self.m.build(weir.__version__)
        targets = re.findall(r"\]\(([^()\s]+)\)|<img\b[^>]*?\bsrc=\"([^\"]+)\"", self.m._CODE.sub("", built))
        self.assertGreater(len(targets), 100)
        prefix = re.compile(r"https://(github\.com/Dodaflop1/weir/blob|raw\.githubusercontent\.com/Dodaflop1/weir)/v"
                            + re.escape(weir.__version__) + "/")
        for a, b in targets:
            link = a or b
            self.assertRegex(link, "^https?://")
            if m := prefix.match(link):
                self.assertTrue(os.path.exists(os.path.join(ROOT, link[m.end():].split("#")[0])), link)
        self.assertEqual(len(built.splitlines()), len(source.splitlines()))


if __name__ == "__main__":
    unittest.main()
