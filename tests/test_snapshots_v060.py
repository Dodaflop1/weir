"""0.6.0 snapshots of programs with calendar fields (LUC-115).

0.6.0's text didn't name a program's calendar fields, so it couldn't tell `hour(t)` from `minute(t)`, nor one
time zone from another. Every program with calendar fields now names them, so all their 0.6.0 live snapshots
are refused, on both engines, with an explanation; loading one could restore another program's state. The
snapshots were recorded by Weir 0.6.0 (tests/fixtures/make_v060_snapshots.py)."""

import json
import os
import sys
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "fixtures"))

import weir  # noqa: E402
from calendar_fields_compat import before_the_fix  # noqa: E402
from make_v060_snapshots import programs  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]

with open(os.path.join(HERE, "fixtures", "v060_snapshots.json")) as f:
    FIXTURE = json.load(f)


class Snapshots060(unittest.TestCase):
    def test_the_fixture_is_from_060(self):
        self.assertEqual(FIXTURE["weir"], "0.6.0")

    def test_a_utc_program_is_refused_and_explained(self):
        s = programs()["utc_hour"]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError) as e:
                    weir.load_state(s, bytes.fromhex(FIXTURE["programs"]["utc_hour"]["state"]), engine=engine)
                self.assertIn("saved by Weir 0.6.0", str(e.exception))
                self.assertIn("warmup", str(e.exception))

    def test_another_time_zone_is_refused_and_explained(self):
        """`session_close` has another text since (design 0042, after D9), so its 0.6.0 snapshot is just another program's;
        the explanation is checked on the text it had."""
        state = bytes.fromhex(FIXTURE["programs"]["ny_close"]["state"])
        for engine in ENGINES:
            with self.assertRaises(weir.WrongProgramError):
                weir.load_state(programs()["ny_close"], state, engine=engine)
        with before_the_fix():
            s = programs()["ny_close"]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError) as e:
                    weir.load_state(s, state, engine=engine)
                self.assertIn("saved by Weir 0.6.0", str(e.exception))
                self.assertIn("warmup", str(e.exception))

    def test_an_unrelated_snapshot_is_refused_without_the_note(self):
        s = programs()["ny_close"]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError) as e:
                    weir.load_state(s, bytes.fromhex(FIXTURE["programs"]["utc_hour"]["state"]), engine=engine)
                self.assertNotIn("0.6.0", str(e.exception))


if __name__ == "__main__":
    unittest.main()
