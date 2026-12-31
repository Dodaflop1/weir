"""Real published scripts, held outside the repository (design 0033, §9.5).

Put the scripts, one ``.pine`` file each, in a directory of your own and name it in ``WEIR_PINE_CORPUS``. The
repository holds only ``tests/pine/real_corpus.json``: for each script its hash, its Pine version and what the importer
makes of it (refused or not, the codes with their lines, the counts, the hash of the output). No title, author, address
or line of any script is recorded. Scripts that aren't in the directory are skipped, so the test passes without one.

    WEIR_PINE_CORPUS=~/pine python tests/test_pine_real_corpus.py            # what became of each, and the totals
    WEIR_PINE_CORPUS=~/pine python tests/test_pine_real_corpus.py --add      # record the scripts not yet recorded
    WEIR_PINE_CORPUS=~/pine python tests/test_pine_real_corpus.py --rerecord # after a change that was meant
"""

import collections
import hashlib
import json
import os
import statistics
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import pine  # noqa: E402
from weir.pine.lexer import normal  # noqa: E402

MANIFEST = os.path.join(HERE, "pine", "real_corpus.json")
# facts the scripts don't state, the same for every one: what is measured is the importer, not the market
OPTIONS = {"tick": 0.01, "tz": "America/New_York"}
FIELDS = {"version", "result", "codes", "counts", "output"}


def expected(source: str) -> dict:
    """What the manifest holds about a script."""
    t = pine.translate(source, name="script.pine", **OPTIONS)
    c = t.coverage
    from weir.pine.lexer import find_version, source_lines
    return {"version": find_version(source_lines(source))[0], "result": "translated" if t.ok else "refused",
            "codes": sorted([d.code, d.line] for d in t.diagnostics),
            "counts": [c.total, c.inputs, c.display, c.orders, c.translated, c.refused],
            "output": hashlib.sha256(t.source.encode()).hexdigest() if t.ok else None}


def manifest() -> dict:
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def held() -> dict:
    """hash -> text of the scripts in ``WEIR_PINE_CORPUS``."""
    folder = os.environ.get("WEIR_PINE_CORPUS")
    out = {}
    for name in sorted(os.listdir(folder)) if folder else ():
        if name.endswith((".pine", ".txt")):
            with open(os.path.join(folder, name), "rb") as f:
                data = f.read()
            text = normal(data.decode("utf-8"))        # the same script, however it was saved
            out[hashlib.sha256(text.encode()).hexdigest()] = text
    return out


def totals(entries: list) -> str:
    """The numbers each phase reports: scripts translated, refused by each code, and the median coverage."""
    done = [e for e in entries if e["result"] == "translated"]
    by = collections.Counter(code for e in entries if e["result"] == "refused"
                             for code in {c for c, _ in e["codes"] if not c.startswith("P09")})
    shares = [e["counts"][4] / e["counts"][3] for e in entries if e["counts"][3]]
    return (f"{len(entries)} scripts: {len(done)} translated, {len(entries) - len(done)} refused"
            + (f" ({', '.join(f'{c} {n}' for c, n in by.most_common())})" if by else "")
            + (f"; median coverage {statistics.median(shares):.0%}" if shares else ""))


class RealCorpus(unittest.TestCase):
    def test_each_script_gives_what_is_recorded(self):
        want, have = manifest(), held()
        found = [k for k in want if k in have]
        if not found:
            self.skipTest("no script of the manifest is here (WEIR_PINE_CORPUS)")
        for k in found:
            with self.subTest(k[:12]):
                self.assertEqual(expected(have[k]), want[k])

    def test_the_manifest_holds_no_script(self):
        for k, e in manifest().items():
            self.assertRegex(k, r"^[0-9a-f]{64}$")
            self.assertEqual(set(e), FIELDS)
            self.assertIn(e["result"], ("translated", "refused"))
            self.assertRegex(e["output"] or "0" * 64, r"^[0-9a-f]{64}$")
            for code, line in e["codes"]:
                self.assertRegex(code, r"^[PW]\d{4}$")
                self.assertIsInstance(line, (int, type(None)))
            self.assertTrue(all(isinstance(n, int) for n in e["counts"]) and len(e["counts"]) == 6)

    def test_what_is_recorded(self):
        entry = expected('//@version=6\nstrategy("A secret title", margin_long = 0, margin_short = 0)\n// by somebody\nif close > open\n'
                         '    strategy.entry("L", strategy.long)\n')
        self.assertEqual((entry["result"], entry["codes"], entry["counts"]), ("translated", [], [2, 1, 0, 1, 1, 0]))
        self.assertNotIn("secret", json.dumps(entry))
        self.assertIn("1 translated, 1 refused (P0001 1)", totals([entry, expected("plot(close)")]))


def command(args: list) -> int:
    want, have = manifest(), held()
    if not have:
        print("no scripts: name their directory in WEIR_PINE_CORPUS", file=sys.stderr)
        return 1
    now = {k: expected(s) for k, s in have.items()}
    for k, e in now.items():
        state = "new" if k not in want else "as recorded" if want[k] == e else "CHANGED"
        print(f"{k[:12]}  v{e['version']}  {e['result']:<10}  {e['counts'][4]:>3} of {e['counts'][3]:<3}  {state}  "
              + " ".join(sorted({c for c, _ in e["codes"]})))
    print(totals(list(now.values())))
    if "--add" in args or "--rerecord" in args:
        want.update({k: e for k, e in now.items() if k not in want or "--rerecord" in args})
        with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(sorted(want.items())), f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(command(sys.argv[1:]))
