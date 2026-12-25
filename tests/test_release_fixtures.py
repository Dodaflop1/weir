"""Every later version reproduces what a published version saved (design 0042, §4; ``tests/release/README.md``).

For each release with fixtures and each of its programs, on both engines: the source compiles to the saved file's
fingerprint, the backtest gives the saved bits, and the snapshot restores and continues with them.
``engine/tests/release_fixtures.rs`` checks the saved files in Rust, without Python.

A failure means that a program or a snapshot that users saved no longer behaves as it did. The files are never edited
or made again: change the code, or ask the owner for an exception."""

import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "release"))

import weir  # noqa: E402
import fixtures  # noqa: E402

ENGINES = ["python", "rust", "saved"] if weir.engine() == "rust" else ["python"]
RELEASES = os.path.join(HERE, "release")
RUST_CHECK = os.path.join(HERE, "..", "engine", "tests", "release_fixtures.rs")


class ReleaseFixtures(unittest.TestCase):
    def test_every_release_is_reproduced(self):
        self.assertIn("0.8.1", fixtures.releases())
        for version in fixtures.releases():
            for engine in ENGINES:
                with self.subTest(release=version, engine=engine):
                    found = fixtures.problems(os.path.join(RELEASES, version), engine)
                    self.assertEqual(found, [], "\n".join(["", *found]))

    def test_the_files_are_as_they_were_saved(self):
        for version in fixtures.releases():
            with self.subTest(release=version):
                folder = os.path.join(RELEASES, version)
                with open(os.path.join(folder, "release.json"), encoding="utf-8") as f:
                    about = json.load(f)
                self.assertEqual(about["version"], version)
                self.assertIn(f"weir_signals-{version}-", about["wheel"])
                now = {n: fixtures.digest(os.path.join(folder, n)) for n in sorted(os.listdir(folder))
                       if n not in ("release.json", "__pycache__")}
                self.assertEqual(now, about["files"], "never edit, add or remove a release's files")

    @unittest.skipIf(weir.engine() != "rust", "needs the Rust engine")
    def test_the_programs_for_the_next_release(self):
        """``programs.py`` uses every public operator, and the programs added since the last release can be saved."""
        path = os.path.join(RELEASES, "programs.py")
        programs = fixtures.load_programs(path)
        self.assertEqual(fixtures.missing_operators(path), [],
                         "add a program that uses them at the end of tests/release/programs.py")
        saved = fixtures.load_programs(os.path.join(RELEASES, fixtures.releases()[-1], "programs.py"))
        for name in programs.keys() - saved.keys():
            with self.subTest(program=name):
                fixtures.measure(name, *programs[name])

    @unittest.skipIf(weir.engine() != "rust", "needs the Rust engine")
    def test_an_unused_operator_is_noticed(self):
        """Without the programs that call it, each of these is missed, whatever else has its name: ``np.cumprod``, a
        timestamp's ``hour``, ``ema`` beside ``ta.ema``, ``rolling_kurt``, which compiles to ``rolling_skew``'s
        operation."""
        path = os.path.join(RELEASES, "programs.py")
        with open(path, encoding="utf-8") as f:
            source = f.read()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("cumprod", "hour", "weekday", "days", "ta.ema", "rolling_skew"):
                with self.subTest(operator=name):
                    out = os.path.join(tmp, f"without_{name}.py".replace("ta.", "ta_"))
                    with open(out, "w", encoding="utf-8") as f:
                        f.write(fixtures.without_operator(source, name))
                    self.assertIn(name, fixtures.missing_operators(out))


class TheCheckNoticesChanges(unittest.TestCase):
    """The check fails on a changed output, snapshot or fingerprint: tried on altered copies."""

    PROGRAMS = ["count_windows", "sleeves", "futures_by_volume"]  # a signal, several instruments, a futures chain

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = os.path.join(self.tmp.name, "0.8.1")
        shutil.copytree(os.path.join(RELEASES, "0.8.1"), self.folder, ignore=shutil.ignore_patterns("__pycache__"))

    def path(self, name):
        return os.path.join(self.folder, name)

    def problems(self, name):
        return [fixtures.problems(self.folder, engine, only=[name]) for engine in ENGINES]

    def each(self):
        for name in self.PROGRAMS:
            with self.subTest(program=name):
                self.assertEqual(self.problems(name), [[]] * len(ENGINES))
                yield name

    def test_one_bit_of_one_output(self):
        for name in self.each():
            with open(self.path(name + ".data"), encoding="utf-8") as f:
                lines = f.read().split("\n")
            last = lines[-2].split()  # the last row of the outputs
            j = next(j for j, x in enumerate(last) if x not in ("=", "0", "7ff8"))
            bits = int(last[j].ljust(16, "0"), 16) ^ 1
            lines[-2] = " ".join([*last[:j], f"{bits:016x}", *last[j + 1:]])
            with open(self.path(name + ".data"), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines))
            for engine, found in zip(ENGINES, self.problems(name)):
                whole = "live's outputs differ" if engine == "saved" else "the backtest's outputs differ"
                self.assertTrue(any(whole in p for p in found), found)
                self.assertTrue(any("the restored snapshot's outputs differ" in p for p in found), found)

    def test_another_snapshot(self):
        """A good snapshot of the same program, one step earlier; then a damaged one."""
        programs = fixtures.load_programs(self.path("programs.py"))
        for name in self.each():
            run = fixtures.Run(*programs[name], "python")
            with open(self.path(name + ".weir-state"), "rb") as f:
                state = f.read()
            with open(self.path(name + ".data"), encoding="utf-8") as f:
                k = fixtures.read_data(f.read())["k"]
            for changed, message in ((run.snapshot(k - 1)[0], "the restored snapshot's outputs differ"),
                                     (state[:-1] + bytes([state[-1] ^ 1]), "CorruptSnapshotError")):
                with open(self.path(name + ".weir-state"), "wb") as f:
                    f.write(changed)
                for found in self.problems(name):
                    self.assertEqual(len(found), 1, found)
                    self.assertIn(message, found[0])

    def test_another_fingerprint(self):
        for name in self.each():
            with open(self.path(name + ".weir-ir"), encoding="utf-8") as f:
                text = f.read()
            with open(self.path(name + ".weir-ir"), "w", encoding="utf-8", newline="\n") as f:
                f.write(text.replace("\noutput 0 ", "\noutput 0 another_", 1))
            for engine, found in zip(ENGINES, self.problems(name)):  # the saved file's own state names another program
                wrong = "WrongProgramError" if engine == "saved" else "the source compiles to fingerprint"
                self.assertTrue(any(wrong in p for p in found), found)

    def test_an_exception(self):
        """It lets the source compile to another fingerprint, covers nothing else, and fails once it isn't needed."""
        def problems(name, allowed=True):
            exceptions = {("0.8.1", name): ("LUC-0", "a test")} if allowed else {}
            return {e: fixtures.problems(self.folder, e, only=[name], exceptions=exceptions) for e in ENGINES}
        # a changed operator, one more output, and a program with calendar fields
        for name, old, new in (("count_windows", "rolling_mean(close, 7)", "rolling_mean(close, 8)"),
                               ("time_windows", '"sum": rolling_sum(close, "5min"),',
                                '"sum": rolling_sum(close, "5min"), "more": close,'),
                               ("calendar_fields", "rolling_mean(close, 2)", "rolling_mean(close, 3)")):
            with self.subTest(program=name):
                for engine, found in problems(name).items():
                    self.assertEqual(len(found), engine != "saved", found)
                    self.assertIn("take it out of exceptions.py", "".join(found) or "take it out of exceptions.py")
                with open(self.path("programs.py"), encoding="utf-8") as f:
                    source = f.read()
                self.assertIn(old, source)
                with open(self.path("programs.py"), "w", encoding="utf-8", newline="\n") as f:
                    f.write(source.replace(old, new))
                self.assertEqual(problems(name), {e: [] for e in ENGINES})
                for engine, found in problems(name, allowed=False).items():
                    self.assertEqual(any("the source compiles to fingerprint" in p for p in found), engine != "saved")
                with open(self.path(name + ".weir-state"), "r+b") as f:  # the saved file is still held to its state
                    f.seek(100)
                    f.write(b"\xff\xff")
                self.assertEqual({e: len(found) for e, found in problems(name).items()},
                                 {e: int(e == "saved") for e in ENGINES})
        wrong = fixtures.problems(self.folder, "python", exceptions={("0.8.1", "no_such"): ("LUC-0", "a test")})
        self.assertIn("no such program", wrong[0])

    def test_a_corrected_value(self):
        """It is the only value that may differ from the saved ones, it must be the one given, and it fails once the
        program gives the saved value."""
        name, key = "account_rules_end", ("0.8.1", "account_rules_end", "rule_level")
        reason, rows = fixtures.CORRECTED[key]

        def problems(rows):
            return [fixtures.problems(self.folder, e, only=[name], corrected={key: (reason, rows)} if rows else {})
                    for e in ENGINES]
        self.assertEqual(problems(rows), [[]] * len(ENGINES))
        with open(self.path(name + ".data"), encoding="utf-8") as f:
            saved = fixtures.read_data(f.read())["outputs"]
        with open(self.path(name + ".weir-ir"), encoding="utf-8") as f:
            column = [x.split()[2] for x in f if x.startswith("output ")].index("rule_level")
        first = min(rows)
        for wrong in ({}, {r: v for r, v in rows.items() if r != first}, {**rows, first: rows[first] + 1.0},
                      {**rows, first + 1: 1.0}):
            for found in problems(wrong):
                self.assertTrue(any("outputs differ from row" in p for p in found), (wrong, found))
        for found in problems({**rows, first: saved[first, column]}):
            self.assertIn("take it out of exceptions.py", "".join(found))
        wrong = fixtures.problems(self.folder, "python", only=None, exceptions=fixtures.EXCEPTIONS,
                                  corrected={**fixtures.CORRECTED, ("0.8.1", "no_such", "stop"): ("a test", {0: 1.0})})
        self.assertEqual(len(wrong), 1, wrong)
        self.assertIn("no such program", wrong[0])

    @unittest.skipUnless(os.path.exists(RUST_CHECK), "the engine's Rust source is not here (an installed wheel's run)")
    def test_rust_corrects_the_same_values(self):
        """``engine/tests/release_fixtures.rs`` has its own copy of the list."""
        with open(RUST_CHECK, encoding="utf-8") as f:
            text = f.read().split("const CORRECTED", 1)[1].split("];", 1)[0]
        rust = {(program, output, int(row)): float(value) for program, output, row, value in
                re.findall(r'\("([^"]+)", "([^"]+)", (\d+), ([-\d.]+)\)', text)}
        self.assertEqual(rust, {(f"{version}/{name}", output, row): value for (version, name, output), (_, rows)
                                in fixtures.CORRECTED.items() for row, value in rows.items()})

    def test_every_exception_says_why(self):
        for (version, _, _), (reason, rows) in fixtures.CORRECTED.items():
            self.assertIn(version, fixtures.releases())
            self.assertTrue(reason.strip() and rows)
        for (version, _), (issue, reason) in fixtures.EXCEPTIONS.items():
            self.assertIn(version, fixtures.releases())
            self.assertRegex(issue, r"^LUC-\d+$")
            self.assertTrue(reason.strip())


if __name__ == "__main__":
    unittest.main()
