"""Imported strategies against real TradingView exports (design 0033, §9.4): optional, and skipped without the files.

The exports hold TradingView's data, so they are never committed; ``tests/pine/tradingview.json`` lists their hashes.
For each corpus strategy exported, put in a directory of your own, named in ``WEIR_PINE_EXPORTS``:

- ``<name>.bars.csv``: the chart's bars (Export chart data), the whole history loaded;
- ``<name>.trades.csv``: the Strategy Tester's list of trades;
- ``<name>.json``: the options, such as ``{"tick": 0.01, "tz": "America/New_York"}``.

``<name>`` is a script of ``tests/pine``, run on TradingView with its settings as they are."""

import hashlib
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import pine_tools as tools  # noqa: E402
from weir import pine  # noqa: E402

FOLDER = os.environ.get("WEIR_PINE_EXPORTS")
HASHES = os.path.join(HERE, "pine", "tradingview.json")


class Exports(unittest.TestCase):
    def test_every_export_matches(self):
        with open(HASHES, encoding="utf-8") as f:
            hashes = json.load(f)
        found = sorted(f[:-9] for f in os.listdir(FOLDER) if f.endswith(".bars.csv")) if FOLDER else []
        if not found:
            self.skipTest("no exports here (WEIR_PINE_EXPORTS)")
        for name in found:
            with self.subTest(name):
                files = {k: os.path.join(FOLDER, f"{name}.{k}.csv") for k in ("bars", "trades")}
                with open(os.path.join(FOLDER, f"{name}.json"), encoding="utf-8") as f:
                    options = json.load(f)
                zone = options.pop("trades_tz", options.get("tz"))
                for k, path in files.items():
                    with open(path, "rb") as f:
                        self.assertEqual(hashlib.sha256(f.read()).hexdigest(), hashes.get(name, {}).get(k),
                                         f"{name}.{k}.csv isn't the file recorded in tests/pine/tradingview.json")
                t = pine.translate(tools.corpus()[name + ".pine"], **options)
                v = pine.validate(t, **files, tz=zone)
                self.assertEqual(v.verdict, "matched", v.report())


if __name__ == "__main__":
    unittest.main()
