"""The synthetic study of design 0030's §7 (case-studies/purged-labels/), small: it runs end to end, the planted correlation
is what it says, and the committed report passes and is the one the README quotes."""

import importlib.util
import os
import re
import sys
import unittest
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "purged-labels")
sys.path.insert(0, os.path.join(HERE, "..", "python"))
if not os.path.isdir(STUDY):
    raise unittest.SkipTest("the case studies are not here (tests run against an install)")

import weir  # noqa: E402,F401

# under a name of its own: other case studies have a `study.py` too
_spec = importlib.util.spec_from_file_location("purged_labels_study", os.path.join(STUDY, "study.py"))
study = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = study
_spec.loader.exec_module(study)


class PurgedLabelsStudy(unittest.TestCase):
    def test_the_planted_correlation(self):
        """Read by hand from the prices: the clue against the return from the next open to five opens on."""
        def measured(ic):
            df = study.panel(200, 1500, ic, 9)
            open_, clue = np.log(df["open"].unstack().to_numpy()), df["clue"].unstack().to_numpy()
            return np.corrcoef(clue[:-6].ravel(), (open_[6:] - open_[1:-5]).ravel())[0, 1]
        self.assertAlmostEqual(measured(0.03), 0.03, delta=0.01)
        self.assertAlmostEqual(measured(0.0), 0.0, delta=0.01)
        self.assertAlmostEqual(measured(0.2), 0.2, delta=0.02)

    def test_a_small_run(self):
        with warnings.catch_warnings():
            res = study.run(small=True)
        self.assertGreater(res["habits"]["shuffled"][0], 0.6)
        self.assertLess(abs(res["habits"]["purged"][0] - 0.5), 0.1)
        self.assertGreater(res["intervals"]["iid"], res["intervals"]["hansen_hodrick"])
        self.assertTrue(all(np.isfinite(v).all() for part in ("edge", "none") for v in res[part].values()))
        text = study.report(res)
        self.assertIn("purged k-fold", text)
        self.assertEqual(len(re.findall("^(PASS|FAIL): ", text, re.M)), 4)

    def test_the_committed_report(self):
        with open(os.path.join(STUDY, "results.txt"), encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(text.count("PASS: "), 4)
        self.assertNotIn("FAIL", text)
        with open(os.path.join(STUDY, "README.md"), encoding="utf-8") as f:
            self.assertIn(text.strip(), f.read())


if __name__ == "__main__":
    unittest.main()
