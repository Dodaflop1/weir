"""``weir.research.forward_returns`` on a panel: each instrument's own next prices, in any order of the rows."""

import unittest
import warnings

import numpy as np
import pandas as pd

from weir import Price, Ratio, lag, research, signal

RNG = np.random.default_rng(5)
T = pd.date_range("2024-01-02", periods=12, freq="D")


def panel(names=("A", "B", ("C", 1)), drop=0.2):
    index = pd.MultiIndex.from_arrays([np.repeat(T, len(names)), pd.Index(list(names) * len(T), tupleize_cols=False)],
                                      names=["t", "instrument"])
    s = pd.Series(np.exp(RNG.normal(size=len(index))) * 100.0, index=index)
    return s[RNG.random(len(s)) > drop]


def by_hand(prices, k):
    """One price at a time: the k-th later row of the same instrument."""
    rows = [(t, name, p) for (t, name), p in prices.items()]
    out = []
    for t, name, p in rows:
        later = sorted((u, q) for u, other, q in rows if other == name and u > t)
        out.append(later[k - 1][1] / p - 1.0 if len(later) >= k else np.nan)
    return np.array(out)


class ForwardReturns(unittest.TestCase):
    def test_flat_prices_have_no_return(self):
        index = pd.MultiIndex.from_product([T, ["A", "B"]])
        got = research.forward_returns(pd.Series(np.tile([100.0, 10.0], len(T)), index=index))
        np.testing.assert_array_equal(got, [0.0] * (2 * len(T) - 2) + [np.nan] * 2)

    def test_against_one_at_a_time(self):
        for _ in range(20):
            p = panel()
            for given in (p, p.sample(frac=1.0, random_state=1), p.iloc[::-1]):
                for k in (1, 2, 5, 40):
                    np.testing.assert_array_equal(research.forward_returns(given, k), by_hand(given, k))

    def test_a_wide_table_and_a_selection_agree(self):
        p = panel(("A", "B", "C"), drop=0.0)
        wide = p.unstack()
        long = pd.Series(research.forward_returns(p, 2), index=p.index)
        np.testing.assert_array_equal(research.forward_returns(wide, 2), long.unstack().to_numpy())
        some = p[p.index.get_level_values(1) != "B"]  # its level still names B
        np.testing.assert_array_equal(research.forward_returns(some, 2), long[some.index].to_numpy())
        np.testing.assert_array_equal(research.forward_returns(p.to_frame("close"), 2)[:, 0], long.to_numpy())

    def test_one_instrument_is_as_before(self):
        p = np.exp(RNG.normal(size=30))
        want = np.r_[p[3:] / p[:-3] - 1.0, [np.nan] * 3]
        for given in (p, list(p), pd.Series(p), pd.Series(p, index=pd.date_range("2024", periods=30))):
            np.testing.assert_array_equal(research.forward_returns(given, 3), want)

    def test_beside_a_signal_on_the_panel(self):
        """The rows of a panel's signal and of its forward returns are the same rows."""
        @signal
        def back(close: Price) -> Ratio:
            return close / lag(close, 1) - 1
        p = panel(("A", "B", "C"))
        s = back.backtest(p.to_frame("close"))
        f = pd.Series(research.forward_returns(p, 1), index=p.index)
        for name in "ABC":  # a return seen from its two ends
            a, b = s.xs(name, level=1).to_numpy()[1:], f.xs(name, level=1).to_numpy()[:-1]
            np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_indexes_that_are_not_a_panels(self):
        p = panel(("A", "B"))
        swapped = p.swaplevel().sort_index()
        with self.assertRaises(ValueError) as c:
            research.forward_returns(swapped)
        self.assertIn("indexed by instrument, then time", str(c.exception))
        three = pd.concat({"x": p})
        with self.assertRaises(ValueError) as c:
            research.forward_returns(three)
        self.assertIn("3 levels", str(c.exception))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(len(research.forward_returns(p[:0])), 0)


if __name__ == "__main__":
    unittest.main()
