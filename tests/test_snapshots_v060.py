"""0.6.0 snapshots of programs with calendar fields (LUC-115).

A program whose calendar fields are all 0.6.0's, in UTC, keeps 0.6.0's text and fingerprint, so its 0.6.0
live snapshot still loads, on both engines, and continues with the same values. One with a field in another
time zone now names it in its fingerprint, so its 0.6.0 snapshot is refused, with an explanation. The
snapshots were recorded by Weir 0.6.0 (tests/fixtures/make_v060_snapshots.py)."""

import json
import os
import sys
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "fixtures"))

import weir  # noqa: E402
from make_v060_snapshots import programs  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]

with open(os.path.join(HERE, "fixtures", "v060_snapshots.json")) as f:
    FIXTURE = json.load(f)


class Snapshots060(unittest.TestCase):
    def test_the_fixture_is_from_060(self):
        self.assertEqual(FIXTURE["weir"], "0.6.0")

    def test_a_utc_program_restores_and_continues(self):
        s = programs()["utc_hour"]
        rec = FIXTURE["programs"]["utc_hour"]
        t, close = FIXTURE["ticks"]["t"], FIXTURE["ticks"]["close"]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                live = weir.load_state(s, bytes.fromhex(rec["state"]), engine=engine)
                got = [float(live.update(t=u, close=c)) for u, c in zip(t[30:], close[30:])]
                self.assertEqual(got, rec["after"])

    def test_another_time_zone_is_refused_and_explained(self):
        s = programs()["ny_close"]
        for engine in ENGINES:
            with self.subTest(engine=engine):
                with self.assertRaises(weir.WrongProgramError) as e:
                    weir.load_state(s, bytes.fromhex(FIXTURE["programs"]["ny_close"]["state"]), engine=engine)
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
