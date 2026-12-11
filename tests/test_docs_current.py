"""Docs that state facts about the code must stay true (LUC-115): the IR range
in docs/rust.md, the broker outputs it lists, the W0910 explanation now that
margin brokers liquidate, and the C header's note on Python snapshots."""

import os
import re
import sys
import unittest

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402
from weir import compiler  # noqa: E402


def read(*parts):
    path = os.path.join(ROOT, *parts)
    if not os.path.exists(path):
        raise unittest.SkipTest(f"{os.path.join(*parts)} is not here (tests run against an install)")
    with open(path, encoding="utf-8") as f:
        return f.read()


NEWEST = max(v for k, v in vars(compiler).items() if k.endswith("IR_VERSION") and isinstance(v, int))


class RustDocs(unittest.TestCase):
    def test_the_file_format_heading_names_the_newest_ir(self):
        heading = re.search(r"^## The file format \(IR (\d+) to (\d+)\)$", read("docs", "rust.md"), re.M)
        self.assertIsNotNone(heading)
        self.assertEqual(int(heading.group(2)), NEWEST)

    def test_the_engine_reads_up_to_the_newest_ir(self):
        self.assertIn(f"MAX_VERSION: u32 = {NEWEST};", read("engine", "src", "ir.rs"))
        self.assertIn(f"IR 1 to {NEWEST}", read("docs", "rust.md"))

    def test_broker_outputs_are_not_said_to_be_15_only(self):
        text = read("docs", "rust.md")
        self.assertNotIn("produce the broker's 15 named per-bar outputs", text)
        para = next(p for p in text.split("\n\n") if p.startswith("`@strategy` objects save the same way"))
        for n in ("15", "18", "22"):
            self.assertIn(n, para)


class Explanations(unittest.TestCase):
    def test_w0910_knows_margin_liquidates(self):
        text = weir.explain_error("W0910")
        self.assertNotIn("Weir's strategy brokers have no margin call or liquidation", text)
        self.assertIn("margin=", text)
        self.assertIn("liquidat", text)


class CHeader(unittest.TestCase):
    def test_python_snapshots_are_not_later(self):
        text = read("engine-capi", "include", "weir.h")
        self.assertNotIn("(later) Python", text)
        self.assertIn("weir.load_state", text)


if __name__ == "__main__":
    unittest.main()
