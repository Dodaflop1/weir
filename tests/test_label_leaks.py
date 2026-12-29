"""Design 0030: a leak detector for training sets, on random panels like those real data gives.

The panels mix bars of different lengths, with sessions, nights and weekends (a daily instrument, hourly stocks, 4-hour
coins, one bar a day that lasts an hour), and instruments that end, pause, miss their newest rows or delist. Only this
file knows how long each bar really is: Weir is told the longest, as its documentation asks.

Nothing here reads the splits' rule. **The splits:** every price that comes to be known while the test rows' labels do
is changed, and the training rows must stay the same to the bit: a label or a feature that moves had seen part of the
answer. **The end of the data:** the data is cut on a random day, and every label and prediction there was by then must
be what it is with the rest of the data, those that compare instruments included.
"""

import os
import sys
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "python"), HERE]

from weir import (Category, Price, TrainingSet, cs_mean, cs_rank, lag, lead, log_return, rolling_corr,  # noqa: E402
                  rolling_count, rolling_cov, rolling_max, rolling_mean, rolling_median, rolling_min, rolling_rank, rolling_regression, rolling_skew,
                  rolling_std, rolling_sum, rolling_var, ema, ffill, Time, training_set, zscore)
from weir import labels, ml  # noqa: E402
from weir.labels import fwd_return, triple_barrier  # noqa: E402
from weir.ml import PurgedKFold, PurgedWalkForward, walk_forward_predict  # noqa: E402

HOUR, DAY = pd.Timedelta("1h"), pd.Timedelta("1D")


@training_set
def looks_back(open: Price, high: Price, low: Price, close: Price):
    vol = rolling_std(log_return(close), 12)
    tb = triple_barrier(open, high, low, upper=2 * vol, lower=2 * vol, max_bars=4)
    fwd = fwd_return(close, 3)
    return TrainingSet(
        features={"ret1": close / lag(close, 1) - 1, "trend": close / rolling_mean(close, 3) - 1},
        labels={"one": fwd_return(close, 1), "fwd": fwd, "open": fwd_return(open, 2, skip=1), "scaled": fwd / vol,
                "rank": cs_rank(fwd / vol), "tb": tb.ret})


LABELS = list(looks_back.horizons)


def lengths(kind: str) -> pd.Timedelta:
    return {"daily": DAY, "stock": HOUR, "coin": 4 * HOUR, "auction": HOUR}[kind]


def times(kind: str, days: int) -> pd.DatetimeIndex:
    d = pd.date_range("2024-01-01", periods=days)
    if kind == "daily":
        return d
    if kind == "coin":
        return pd.date_range(d[0], periods=6 * days, freq="4h")
    weekdays = d[d.dayofweek < 5]
    hours = range(14, 21) if kind == "stock" else [20]
    return pd.DatetimeIndex([x + h * HOUR for x in weekdays for h in hours])


def random_panel(seed: int):
    """``(the panel, each row's true end)``: two to four instruments, with a daily one often among them."""
    rng = np.random.default_rng(seed)
    days = int(rng.integers(35, 50))
    kinds = list(rng.choice(["daily", "stock", "coin", "auction"], int(rng.integers(2, 5))))
    if seed % 2 == 0:
        kinds[:2] = ["daily", "stock"]
    lanes, ends = {}, {}
    for j, kind in enumerate(kinds):
        ix = times(kind, days)
        fate = rng.choice(["whole", "ends", "delists", "pauses", "late", "holes"])
        n = len(ix)
        if fate in ("ends", "delists"):
            ix = ix[:int(n * rng.uniform(0.6, 0.95))]
        elif fate == "pauses":
            a = int(n * rng.uniform(0.3, 0.6))
            ix = ix.delete(np.arange(a, a + n // 8))
        elif fate == "late":  # its newest rows have not come yet
            ix = ix[:-int(rng.integers(1, 3))]
        elif fate == "holes":
            ix = ix[rng.random(n) > 0.1]
        close = 100 * np.exp(rng.normal(0, 0.01, len(ix)).cumsum())
        op = close * np.exp(rng.normal(0, 0.004, len(ix)))
        name = f"{kind}{j}"
        lanes[name] = pd.DataFrame({"open": op, "high": np.maximum(op, close) * 1.004, "low": np.minimum(op, close) * 0.996,
                                    "close": close, "_delist": 0.0}, index=ix)
        if fate == "delists":
            lanes[name].iloc[-1, -1] = 1.0
        ends[name] = lengths(kind)
    panel = pd.concat(lanes, names=["instrument", "timestamp"]).swaplevel().sort_index()
    return panel, panel.index.get_level_values(0) + panel.index.get_level_values(1).map(ends)


def frame(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return looks_back.frame(panel, bar="1D")


def changed(panel, where, seed):
    """The panel with other prices on the rows ``where``."""
    out = panel.copy()
    by = np.exp(np.random.default_rng(seed).normal(0, 0.05, int(where.sum())))
    for c in ("open", "high", "low", "close"):
        out.loc[where, c] = out.loc[where, c].to_numpy() * by
    return out


def moved(a, b, rows) -> int:
    """How many of ``rows`` (index entries) are not the same in ``a`` and ``b``, or are gone."""
    same = np.isclose(a.loc[rows].to_numpy(), b.reindex(rows).to_numpy(), rtol=1e-7, atol=1e-10)
    return int((~(same if same.ndim == 1 else same.all(axis=1))).sum())


def true_known(ts, label, index, panel, end) -> np.ndarray:
    """When ``label`` really came to be known on the rows ``index``: the true end of the last row it reads, the shortest
    of those that start then for a cross-section (never too late, or the detector would cry wolf)."""
    last = pd.DatetimeIndex(ts._times(pd.Series(ts._known[label], index=ts._index).reindex(index).to_numpy())) - DAY
    length = pd.Series(end - panel.index.get_level_values(0), index=panel.index)
    if label == "rank":
        return (last + pd.TimedeltaIndex(length.groupby(level=0).min().reindex(last))).to_numpy()
    own = pd.MultiIndex.from_arrays([last, index.get_level_values(1)])
    return (last + pd.TimedeltaIndex(length.reindex(own))).to_numpy()


def data(ts, label):
    """``(features, labels)`` a model may be trained on: ``ts.X`` and ``ts.y``, or one label's own rows."""
    if label is None:
        return ts.X, ts.y
    v = ts._view(label)  # what `cross_validate` and `walk_forward_predict` read
    return v.X, v.y


def splits(cv, ts, label):
    if label is None:
        return list(cv.bind(ts).split())
    return [(f["train"], f["test"]) for f in cv._folds(ts._view(label), ts)]


def leaks_in_splits(seeds) -> dict:
    """How many splits had a training row that moved, by what moved."""
    got = {"kfold": 0, "kfold, embargo 0": 0, "walk-forward": 0, "splits": 0}
    for seed in seeds:
        panel, end = random_panel(seed)
        ts = frame(panel)
        label = [None, *LABELS][seed % (len(LABELS) + 1)]  # None: `bind(ts)`, for a library that takes `ts.X`
        X, y = data(ts, label)
        start = X.index.get_level_values(0).to_numpy()
        ends = pd.Series(end, index=panel.index).reindex(X.index).to_numpy()
        known = np.max([true_known(ts, n, X.index, panel, end) for n in ([label] if label else LABELS)], axis=0)
        for kind, cv in (("kfold", PurgedKFold(3)), ("kfold, embargo 0", PurgedKFold(3, embargo=0)),
                         ("walk-forward", PurgedWalkForward("20D", "8D")),
                         ("walk-forward", PurgedWalkForward("20D", "8D", fit_delay="0s")),
                         ("walk-forward", PurgedWalkForward("21D12h", "8D", anchored=False, fit_delay="0s"))):
            for k, (train, test) in enumerate(splits(cv, ts, label)):
                a, b = ends[test].min(), known[test].max()
                hidden = np.asarray(end > a) & (np.asarray(end <= b) | (kind == "walk-forward"))
                after = frame(changed(panel, hidden, 1000 * seed + k))
                # without an embargo the rows after the test block read its bars, which is what `embargo=0` asks for
                rows = train if kind != "kfold, embargo 0" else train[start[train] < start[test].min()]
                other_X, other_y = data(after, label)
                n = moved(y, other_y, X.index[rows])
                if kind != "kfold, embargo 0":
                    n += moved(X, other_X, X.index[rows])
                got[kind] += n > 0
                got["splits"] += 1
    return got


def leaks_at_the_end(seeds) -> dict:
    """How many cuts of the data had a label, or a prediction, that the rest of the data changes."""
    got = {"labels": 0, "predictions": 0, "cuts": 0}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        panel, _ = random_panel(seed)
        whole = frame(panel)
        days = pd.DatetimeIndex(panel.index.get_level_values(0)).normalize().unique()
        label = LABELS[seed % len(LABELS)]

        def predictions(ts):
            table = walk_forward_predict(ts, lambda X, y: (y.sum(), y.min(), len(y)), lambda m, X: np.tile(m, (len(X), 1)),
                                         cv=PurgedWalkForward("20D", "1D"), label=label).table
            return table.set_index(["known_at", "instrument"])[["p0", "p1", "p2"]]
        whole_p = predictions(whole)
        for day in rng.choice(days[days > days[0] + 23 * DAY], 3, replace=False):  # every bar that began before a midnight is over by then
            cut = frame(panel[panel.index.get_level_values(0) < day])
            bad = sum(moved(data(cut, name)[1], data(whole, name)[1], data(cut, name)[1].index) for name in LABELS)
            p = predictions(cut)
            got["labels"] += bad > 0
            got["predictions"] += not np.allclose(p, whole_p.reindex(p.index), rtol=1e-9, atol=1e-12)
            got["cuts"] += 1
    return got


class NoLeak(unittest.TestCase):
    def test_no_split_trains_on_a_price_that_the_test_labels_wait_for(self):
        got = leaks_in_splits(range(28))
        self.assertGreater(got.pop("splits"), 300)
        self.assertEqual(got, {"kfold": 0, "kfold, embargo 0": 0, "walk-forward": 0})

    def test_no_label_or_prediction_depends_on_what_comes_later(self):
        got = leaks_at_the_end(range(24))
        self.assertEqual(got, {"labels": 0, "predictions": 0, "cuts": 72})


@training_set
def compared(t: Time, close: Price, group: Category):
    """Labels that compare instruments, in each way one can: among some, by group, of what a delisting never lets come, one
    inside another, on an earlier or a later row, and smoothed over time."""
    fwd, busy = fwd_return(close, 3), close > lag(close, 1)
    q, over = cs_rank(fwd), fwd - cs_mean(fwd)
    return TrainingSet({"m": close / lag(close, 1)}, {
        "rank": cs_rank(fwd), "among": cs_rank(fwd, among=busy), "mean": cs_mean(fwd, among=busy), "by": cs_mean(fwd, by=group),
        "plain": cs_rank(lead(close, 3) / close), "both": cs_mean(fwd, by=group, among=busy),
        "nested": cs_rank(fwd - cs_mean(lead(close, 1) / close)), "led": lead(q, 2), "lagged": lag(q, 1), "smooth": rolling_mean(q, 3),
        "sum": rolling_sum(over, 4), "average": rolling_mean(over, 4), "max": rolling_max(q, 5), "min": rolling_min(over, 5),
        "median": rolling_median(over, 4), "place": rolling_rank(over, 5), "skew": rolling_skew(over, 5),
        "count": rolling_count(over > 0, 4) / 4, "week": rolling_mean(q, "7D", t=t), "best_week": rolling_max(over, "7D", t=t),
        "std": rolling_std(over, 4), "var": rolling_var(over, 4), "z": zscore(over, 5), "corr": rolling_corr(over, fwd, 5),
        "std_week": rolling_std(over, "7D", t=t),
        "ema": ema(q, 3), "filled": ffill(cs_rank(fwd, among=busy)), "smooth_led": rolling_mean(lead(q, 1), 3),
        "cov": rolling_cov(over, fwd, 5), "slope": rolling_regression(over, 5, x=fwd).slope,
        "rank_mean": cs_rank(rolling_mean(over, 3)), "rank_sum": cs_rank(rolling_sum(over, 3)),
        "rank_std": cs_rank(rolling_std(over, 3)), "rank_week": cs_rank(rolling_mean(over, "5D", t=t)),
        "above": rolling_mean(over, 3) > cs_mean(rolling_mean(over, 3)), "above_sum": rolling_sum(over, 3) > lag(over, 1),
        "above_std": rolling_std(over, 3) > lag(rolling_std(over, 3), 1),
        "place_mean": rolling_rank(rolling_mean(over, 3), 4), "place_sum": rolling_rank(rolling_sum(over, 3), 4),
        "place_std": rolling_rank(rolling_std(over, 3), 4)})


def ranks_that_change(seeds) -> dict:
    """How many labels of ``compared`` known in a cut of the data are others, or known at another time, in the whole. One
    instrument stops halfway, or pauses for 12 days with a cut inside the pause, so that labels in mid-data are waited for."""
    got = {n: 0 for n in compared.horizons} | {"known": 0}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        panel, _ = random_panel(seed)
        panel["group"] = pd.factorize(panel.index.get_level_values(1))[0] % 2
        at, one = panel.index.get_level_values(0), panel.index.get_level_values(1)
        days = pd.DatetimeIndex(at).normalize().unique()
        stop = days[int(rng.integers(10, 14))]
        away = (one == rng.choice(one.unique())) & (at >= stop) & ((at < stop + 12 * DAY) | (seed % 2 == 0))
        panel = panel[~away]
        at = panel.index.get_level_values(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            whole = compared.frame(panel, bar="1D")
            for day in [stop + 9 * DAY, *rng.choice(days[10:], 3, replace=False)]:
                cut = compared.frame(panel[at < day], bar="1D")
                for n in compared.horizons:
                    a, b = (pd.DataFrame({"y": ts._labels[n], "known": ts._known[n]}, index=ts._index) for ts in (cut, whole))
                    a = a[a["y"].notna()]
                    x, y = a.to_numpy(), b.reindex(a.index).to_numpy()
                    got[n] += int((x != y).any(axis=1).sum())  # to the bit
                    got["known"] += len(a)
    return got


class NoComparisonIsMadeEarly(unittest.TestCase):
    def test_no_rank_known_at_a_cut_changes_with_the_rest_of_the_data(self):
        got = ranks_that_change(range(40))
        self.assertGreater(got.pop("known"), 100_000)
        self.assertEqual(got, dict.fromkeys(got, 0))

    def test_a_tie_that_a_rounding_residue_breaks(self):
        """A and B alone deviate from their mean by the same amount, so their deviations tie; what C's days left in the
        running sums breaks the tie, and a rank of 1.5 becomes 2. So a deviation waits for the days C may still have."""
        @training_set
        def f(close: Price):
            over = fwd_return(close, 3) - cs_mean(fwd_return(close, 3))
            return TrainingSet({"m": close / close}, {"y": cs_rank(rolling_std(over, 3)), "mean": cs_rank(rolling_mean(over, 3))})
        days, moved_, known = pd.date_range("2024-01-01", periods=60), 0, 0
        for seed in range(20):
            rng = np.random.default_rng(seed)
            lanes = {n: pd.DataFrame({"close": 100 * np.exp(rng.normal(0, 0.01, 60).cumsum())}, index=days) for n in "ABC"}
            lanes["C"] = lanes["C"].drop(days[20:45])
            panel = pd.concat(lanes, names=["i", "t"]).swaplevel().sort_index()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                whole, cut = (f.frame(p, bar="1D") for p in (panel, panel[panel.index.get_level_values(0) < days[41]]))
            for n in ("y", "mean"):
                a, b = (pd.Series(ts._labels[n], index=ts._index) for ts in (cut, whole))
                a = a.dropna()
                moved_ += int((a != b.reindex(a.index)).sum())
                known += len(a)
            self.assertFalse(cut._view("y").y.index.get_level_values(0).isin(days[17:]).any())
            self.assertTrue(cut._view("mean").y.index.get_level_values(0).isin(days[22:]).any())
        self.assertGreater(known, 1000)
        self.assertEqual(moved_, 0)

    def test_planted_a_comparison_of_those_known_so_far(self):
        real = labels._KnownAt._latest

        def known_so_far(key, when, rows):
            return real(key, when, rows & np.isfinite(when))
        with unittest.mock.patch.object(labels._KnownAt, "_latest", staticmethod(known_so_far)):
            got = ranks_that_change(range(10))
        for n in ("rank", "among", "by", "plain", "nested", "smooth", "ema", "filled", "led"):
            self.assertGreater(got[n], 0, n)

    def test_the_splits_scores_and_predictions_leave_it_out(self):
        """Where a rank is unknown, `t1`, the splits, `ic_series` and `walk_forward_predict` have no label either; the rows
        are still predicted."""
        from weir.research import ic_series
        days = pd.date_range("2024-01-01", periods=80)
        rng = np.random.default_rng(0)
        lanes = {n: pd.DataFrame({"close": 100 * np.exp(rng.normal(0, 0.01, 80).cumsum())}, index=days) for n in "ABCD"}
        lanes["B"] = lanes["B"].iloc[:50]
        panel = pd.concat(lanes, names=["i", "t"]).swaplevel().sort_index()
        panel["group"] = 1
        with self.assertWarnsRegex(Warning, "^W0979"):
            ts = compared.frame(panel, bar="1D")
        waits = days[47:50]  # B's last three labels
        v = ts._view("rank")
        self.assertFalse(v.y.index.get_level_values(0).isin(waits).any())
        self.assertFalse(ts.t1.index.get_level_values(0).isin(waits).any())
        self.assertEqual(ts.censored.loc["rank", "data_end"], 3 * 4 + 3 * 3)
        ic = ic_series(v.y, horizon=3)(panel["close"])
        self.assertTrue(ic.reindex(waits).isna().all())
        self.assertGreater(ic.notna().sum(), 40)
        for cv in (PurgedKFold(3, 0), PurgedWalkForward("30D", "5D")):
            for train, test in splits(cv, ts, "rank"):
                self.assertFalse(v.y.index[np.r_[train, test]].get_level_values(0).isin(waits).any())
        seen = []
        pred = walk_forward_predict(ts, lambda X, y: seen.append(y), lambda m, X: np.zeros(len(X)),
                                    cv=PurgedWalkForward("30D", "5D"), label="rank").table
        self.assertFalse(any(y.index.get_level_values(0).isin(waits).any() for y in seen))
        self.assertTrue((waits + DAY).isin(pred["known_at"]).all())


class PlantedLeaks(unittest.TestCase):
    """The detector finds each of the three leaks it was written for, put back one at a time."""

    def test_an_instrument_whose_rows_stop_taken_for_a_delisting(self):
        def inferred(self, layout, data, cols, us, lane, lanes):
            last = np.full(lanes, -np.inf)
            np.maximum.at(last, lane, us)
            return last < us.max()
        with unittest.mock.patch.object(labels.TrainingSet, "_delistings", inferred):
            got = leaks_at_the_end(range(12))
        self.assertGreater(got["labels"], 5)
        self.assertGreater(got["predictions"], 3)

    def test_a_span_that_opens_when_the_longest_bar_would_end(self):
        real = ml.TrainingFrame._view

        def late(self, label=None):
            v = real(self, label)
            v.t1 = v.t1 - self._rows.bar  # what one length for both ends of a span comes to
            return v
        with unittest.mock.patch.object(ml.TrainingFrame, "_view", late):
            got = leaks_in_splits(range(0, 12, 2))
        self.assertGreater(got["kfold, embargo 0"], 0)
        self.assertGreater(got["walk-forward"], 0)

    def test_an_embargo_that_counts_the_features_alone(self):
        real = ml._auto_embargo
        with unittest.mock.patch.object(ml, "_auto_embargo", lambda ts, labels=None: real(ts, ())):
            got = leaks_in_splits(range(12))
        self.assertGreater(got["kfold"], 5)
        self.assertEqual(got["walk-forward"], 0)


if __name__ == "__main__":
    unittest.main()
