"""Design 0030, phase 1: purged splits, the embargo and cross-validation (LUC-90).

**The splits** against their rule, written again here as loops over rows. **The leaks, on noise:** on a random walk
nothing can predict a label, so a model that beats 50% has seen it. The first adversary copies the label of the
training row nearest in time; the second finds its neighbours by a slow feature. Each runs with the protection, where
it must score 50% within its error, and with the protection taken away, where it must not, so a protection that stops
working fails the test, and so does an adversary that stopped being one. **The embargo** against lookbacks counted by
hand, on a daily feature, a weekly one, and an instrument with gaps.
"""

import copy
import os
import sys
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "python"), HERE]

import weir  # noqa: E402
from test_labels import bars, gone, long, simple  # noqa: E402
from weir import (Events, Price, Time, TrainingSet, Volume, cs_rank, cs_zscore, ema, lag, lead, log_return,  # noqa: E402
                  rolling_mean, rolling_std, scan, timeframe, training_set)
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.labels import fwd_return, triple_barrier  # noqa: E402
from weir.ml import CrossValidation, PurgedKFold, PurgedWalkForward, cross_validate  # noqa: E402

SLOW = os.environ.get("WEIR_SLOW") == "1"
DAY = pd.Timedelta("1D")


def fit_mean(X, y):
    return y.mean()


def predict_mean(m, X):
    return np.full(len(X), m)


class Contiguous:
    """K-fold in contiguous blocks with no purge: what scikit-learn's ``KFold`` does."""

    def __init__(self, n):
        self.n = n

    def split(self, X, y=None, groups=None):
        for test in np.array_split(np.arange(len(X)), self.n):
            yield np.setdiff1d(np.arange(len(X)), test), test


def panel_set():
    """A dense instrument, a sparse one and one that delists, with two labels."""
    @training_set
    def f(open: Price, close: Price):
        return TrainingSet({"m": close / lag(close, 5) - 1, "v": rolling_std(log_return(close), 8)},
                           {"fwd": fwd_return(open, 5, skip=1), "near": fwd_return(close, 1)})
    return f.frame(long(A=bars(150, 1), B=bars(150, 2).iloc[::2], C=gone(bars(90, 3)), D=bars(100, 4, "2024-02-20")), bar="1D")


class KFoldSplits(unittest.TestCase):
    def test_against_the_rule_row_by_row(self):
        ts = panel_set()
        for label in (None, "near"):  # `ts.X`, and one label's own rows, which are more
            v = ts._view(label)
            t0, t1 = (pd.DatetimeIndex(ts._times(x)).to_numpy() for x in (v.start, v.t1))
            if label is None:
                np.testing.assert_array_equal(t0, ts.t0.to_numpy())
                np.testing.assert_array_equal(t1, ts.t1.max(axis=1).to_numpy())
            else:
                self.assertGreater(len(v.X), len(ts.X))
            times = t0
            for n, embargo in ((3, "0s"), (5, 0), (5, "7D"), (10, "3D"), (4, "auto")):
                with self.subTest(n=n, embargo=embargo, label=label):
                    gap = pd.Timedelta(0) if embargo in (0, "0s") else \
                        pd.Timedelta(embargo) if embargo != "auto" else pd.Timedelta("16D")  # B: 8 rows, 2 days each
                    cv = PurgedKFold(n, embargo)
                    folds = (list(cv.bind(ts).split(ts.X)) if label is None else
                             [(f["train"], f["test"]) for f in cv._folds(v, ts)])
                    self.assertEqual(len(folds), n)
                    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(len(v.X)))
                    blocks = np.array_split(np.unique(times), n)
                    for (train, test), block in zip(folds, blocks):
                        self.assertEqual(set(times[test]), set(block))  # whole timestamps, in one run
                        a, b = t0[test].min(), t1[test].max()
                        want = [i for i in range(len(t0)) if times[i] not in block and not (t0[i] < b and t1[i] > a)
                                and not (b <= t0[i] < b + gap)]
                        np.testing.assert_array_equal(train, want)
                        self.assertTrue(((t1[train] <= a) | (t0[train] >= b + gap)).all())

    def test_the_counts_add_up(self):
        ts = simple().frame(bars(200), bar="1D")
        res = cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(5, "10D"), label="fwd", metric="mse").scores
        self.assertEqual(res[["train_rows", "test_rows", "purged", "embargoed"]].sum(axis=1).tolist(), [len(ts.X)] * 5)
        # a 6-row label: rows whose span meets the block's are 6 on each side of it
        self.assertEqual(res["purged"].tolist(), [6, 12, 12, 12, 6])
        self.assertEqual(res["embargoed"].tolist(), [10, 10, 10, 10, 0])
        self.assertEqual(list(res.columns), ["fold", "test_start", "test_end", "train_rows", "test_rows", "purged",
                                             "embargoed", "score"])

    def test_bad_arguments(self):
        for kw in ({"n_splits": 1}, {"n_splits": 2.5}, {"n_splits": True}, {"embargo": "5 days"}, {"embargo": 5},
                   {"embargo": 0.01}, {"embargo": None}):
            with self.subTest(kw), self.assertRaises(ValueError):
                PurgedKFold(**kw)
        ts = simple().frame(bars(20), bar="1D")
        with self.assertRaisesRegex(ValueError, "12 folds need"):
            PurgedKFold(12, 0).bind(ts)
        with self.assertRaisesRegex(TypeError, r"bind\(ts\)"):
            PurgedKFold(5).split(ts.X)
        with self.assertRaisesRegex(TypeError, "TrainingFrame"):
            PurgedKFold(5).bind(ts.X)
        with self.assertRaisesRegex(ValueError, "not one of the labels"):
            cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(2), label="other")
        with self.assertRaisesRegex(ValueError, "pass `ts.X` whole"):
            next(PurgedKFold(2, 0).bind(ts).split(ts.X.iloc[1:]))
        self.assertEqual(PurgedKFold(7).get_n_splits(), 7)
        self.assertIn("PurgedKFold(n_splits=2, embargo=0)", repr(PurgedKFold(2, 0).bind(ts)))


class WalkForwardSplits(unittest.TestCase):
    def test_against_the_rule_row_by_row(self):
        ts = panel_set()
        t0, times = ts.t0.to_numpy(), ts.timestamp.to_numpy()
        t1 = ts.t1.max(axis=1).to_numpy()
        grid = np.unique(ts._start)
        first = pd.Timestamp("2024-01-01", tz="UTC")
        for anchored in (True, False):
            for fit_delay, delay in (("bar", pd.Timedelta(0)), ("0s", pd.Timedelta(0)), ("3D", pd.Timedelta("3D"))):
                with self.subTest(anchored=anchored, fit_delay=fit_delay):
                    cv = PurgedWalkForward("40D", "15D", anchored, fit_delay)
                    got = list(cv.bind(ts).split(ts.X))
                    s, want = first + pd.Timedelta("40D"), []
                    while s <= pd.Timestamp(int(grid[-1]), unit="us", tz="UTC"):
                        e = s + pd.Timedelta("15D")
                        test = [i for i in range(len(t0)) if s <= times[i] < e]
                        train = [i for i in range(len(t0)) if times[i] < s and t1[i] + delay <= s
                                 and (anchored or times[i] >= s - pd.Timedelta("40D"))]  # A has a row every day
                        if test and train:
                            want.append((train, test))
                        s = e
                    self.assertEqual(len(got), len(want))
                    self.assertGreater(len(got), 4)
                    for (a, b), (c, d) in zip(got, want):
                        np.testing.assert_array_equal(a, c)
                        np.testing.assert_array_equal(b, d)
                        self.assertLess(t1[a].max() + delay, t0[b].min() + pd.Timedelta(1, "us"))
        self.assertEqual(cv.bind(ts).get_n_splits(), len(got))

    def test_the_first_row_of_a_window_sets_what_is_known(self):
        """A window that starts in a gap: its first row, not the calendar's, is when the model is needed."""
        df = bars(100)
        df = df.drop(df.index[60:70])
        ts = simple(1).frame(df, bar="1D")  # a label known 2 rows later
        (train, test), *_ = PurgedWalkForward("60D", "20D").bind(ts).split()
        self.assertEqual(ts.timestamp.iloc[test[0]], pd.Timestamp("2024-03-11", tz="UTC"))
        # row 59 (29 Feb) is known at the end of 12 March, row 58 at the end of the first test row, a bar too late
        self.assertEqual(ts.timestamp.iloc[train[-1]], pd.Timestamp("2024-02-27", tz="UTC"))
        (train, _), *_ = PurgedWalkForward("60D", "20D", fit_delay="12D").bind(ts).split()
        self.assertEqual(ts.timestamp.iloc[train[-1]], pd.Timestamp("2024-02-25", tz="UTC"))

    def test_bad_arguments(self):
        for kw in ({"train": 100}, {"test": "3 months"}, {"train": "0s"}, {"fit_delay": "a bar"}, {"fit_delay": -1}):
            with self.subTest(kw), self.assertRaises(ValueError):
                PurgedWalkForward(**{"train": "50D", "test": "20D", **kw})
        with self.assertRaisesRegex(ValueError, "no test window"):
            PurgedWalkForward("500D", "20D").bind(simple().frame(bars(100), bar="1D"))
        with self.assertRaisesRegex(TypeError, "bind"):
            PurgedWalkForward("50D", "20D").get_n_splits()


class BarLengths(unittest.TestCase):
    """The bar's length is declared, never read from the spacing of the rows: where bars differ in length the shortest
    spacing ends the longer ones too early, and the splits train on labels nobody had yet. Each case knows when its bars
    really end. ``bar`` is the longest one's length."""

    @staticmethod
    def cases():
        daily, hours = bars(100, 1), bars(2400, 2, freq="1h")
        after = bars(24 * 30, 2, start=daily.index[-1] + DAY, freq="1h")
        york, months = bars(300, 1, tz=None), bars(120, 1, start="2015-01-01", freq="MS")
        york.index = pd.date_range("2024-01-01", periods=300, tz="America/New_York")
        mixed = long(A=daily, B=hours)
        hour = pd.Timedelta("1h")
        weekdays = daily.index[daily.index.dayofweek < 5]
        session = bars(7 * len(weekdays), 2)
        session.index = pd.DatetimeIndex([d + h * hour for d in weekdays for h in range(14, 21)])
        stock = long(A=daily, B=session)  # an hour's bar is the session's last, and the next one 18 or 66 hours away
        once = session.iloc[6::7]
        auction = long(A=daily, B=once)  # and no spacing shows how short these are
        true = lambda p: [t + (DAY if i == "A" else hour) for t, i in p.index]
        return {"a daily instrument and a stock's hours": (stock, "1D", true(stock)),
                "a daily instrument and an hour a day": (auction, "1D", true(auction)),
                "a daily and an hourly instrument": (mixed, "1D", [t + (DAY if i == "A" else hour) for t, i in mixed.index]),
                "daily, then hourly": (pd.concat([daily, after]), "1D", [*(daily.index + DAY), *(after.index + hour)]),
                "New York midnights": (york, "25h", [t + pd.DateOffset(days=1) for t in york.index]),
                "months": (months, "31D", [t + pd.DateOffset(months=1) for t in months.index])}

    def look(self, data, bar, ends):
        """The frame, and by row of it when its features and its label really are known, in µs."""
        ts = simple(2).frame(data, bar=bar)  # a label known 3 rows later
        end = np.array([t.value / 1000 for t in ends])
        order = np.lexsort((ts._rows.lane, ts._rows.t))
        return ts, end[order], ts._rows.ahead(end, 3, np.inf)[order]

    def leaks(self, data, bar, ends) -> dict:
        ts, end, known = self.look(data, bar, ends)
        rows = ts._warm & ~np.isnan(ts._labels["fwd"])
        v, days = ts._view("fwd"), (ts._start[-1] - ts._start[0]) / 86_400e6
        out = {}
        for delay in ("bar", "0s"):
            for half in ("", "12h"):  # windows that start at midnight, and at midday
                cv = PurgedWalkForward(f"{int(days * 0.4)}D{half}", f"{int(days * 0.1)}D", fit_delay=delay)
                out[delay + half] = sum(int((known[rows][cv._known(v, s, first)[0]] > end[ts._start == first].min()).sum())
                                        for s, _, first in cv._windows(ts))
        for n in (5, 7):
            out[n] = sum(int(((end[rows][f["train"]] <= known[rows][f["test"]].max())
                              & (known[rows][f["train"]] >= end[rows][f["test"]].min())).sum())
                         for f in PurgedKFold(n, 0)._folds(v, ts))
        return out

    def test_no_label_is_early_and_nothing_leaks(self):
        for name, case in self.cases().items():
            with self.subTest(name):
                ts, end, known = self.look(*case)
                ok = np.isfinite(ts._known["fwd"]) & np.isfinite(known)
                self.assertTrue((ts._known["fwd"][ok] >= known[ok]).all())
                self.assertTrue((ts._end >= end).all())      # when a prediction for the row is stamped
                self.assertTrue((ts._start < end).all())     # `t0`
                self.assertEqual(set(self.leaks(*case).values()), {0})

    def test_monthly_predictions_are_never_stamped_before_the_month_ends(self):
        from weir.ml import walk_forward_predict
        data, bar, _ = self.cases()["months"]
        ts = simple(2).frame(data, bar=bar)
        pred = walk_forward_predict(ts, fit_mean, predict_mean, cv=PurgedWalkForward("1500D", "200D"), label="fwd").table
        ends = [t + pd.DateOffset(months=1) for t in ts.X_all.index[-len(pred):]]
        self.assertTrue((pred["known_at"].to_numpy() >= pd.DatetimeIndex(ends).to_numpy()).all())

    def test_planted_bugs(self):
        """The shortest spacing as the length, and one length for both ends of a span: both leak on the mixed panel."""
        data, bar, ends = self.cases()["a daily and an hourly instrument"]
        self.assertGreater(self.leaks(data, "1h", ends)["bar12h"], 0)
        real = weir.ml.TrainingFrame._view

        def one_length(ts, label=None):
            v = real(ts, label)
            v.t1 = v.t1 - ts._rows.bar  # `t1 >= end` of a bar this long is `t1 - bar >= start`
            return v
        with unittest.mock.patch.object(weir.ml.TrainingFrame, "_view", one_length):
            got = self.leaks(data, bar, ends)
        self.assertGreater(got["0s12h"], 0)
        self.assertGreater(got[5], 0)


# --- the leaks, on noise ----------------------------------------------------------------------------------------
def nearest_in_time(ts, folds, h, label="up"):
    """The accuracy, on the test rows within ``h`` rows of a fold's edges, of copying the label of the training row
    nearest in time."""
    y, right, n = ts.y[label].to_numpy(), 0, 0
    for train, test in folds:
        near = np.unique(np.r_[test[:h] if test[0] > 0 else [], test[-h:] if test[-1] < len(y) - 1 else []]).astype(int)
        i = np.clip(np.searchsorted(train, near), 1, len(train) - 1)
        pick = np.where(near - train[i - 1] <= train[i] - near, train[i - 1], train[i])
        right += int((y[pick] == y[near]).sum())
        n += len(near)
    return right / n


@training_set
def noise(close: Price):
    return TrainingSet({"gap": close / rolling_mean(close, 50) - 1.0, "ret": close / lag(close, 50) - 1.0},
                       {"up": weir.where(fwd_return(close, 20) > 0, 1.0, 0.0)})


def walk(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"close": 1e4 + np.cumsum(rng.normal(0, 1, n))}, index=pd.date_range("2000-01-01", periods=n))


class LeaksOnNoise(unittest.TestCase):
    def test_the_time_nearest_neighbour(self):
        paths = 200 if SLOW else 80
        purged, open_ = [], []
        for seed in range(paths):
            ts = noise.frame(walk(1500, seed), bar="1D")
            purged.append(nearest_in_time(ts, PurgedKFold(10, embargo=0).bind(ts).split(), 20))
            open_.append(nearest_in_time(ts, Contiguous(10).split(ts.X), 20))
        se = np.std(purged) / np.sqrt(paths)
        self.assertLess(se, 0.02)
        self.assertLess(abs(np.mean(purged) - 0.5), 3 * se, f"purged: {np.mean(purged):.3f} +- {se:.3f}")
        self.assertGreater(np.mean(open_), 0.6)  # the prototype's 65%: the adversary works
        self.assertGreater(np.mean(open_) - np.mean(purged), 0.1)

    def test_walk_forward_with_a_slow_feature(self):
        """Neighbours by the price's own slow mean are neighbours in time."""
        def neighbours(frame, folds, close):
            slow = close.rolling(50).mean().loc[frame.X.index].to_numpy()
            F = np.c_[slow, close.loc[frame.X.index].to_numpy() - slow]
            y, right, n = frame.y["up"].to_numpy(), 0, 0
            for train, test in folds:
                for i in np.array_split(test, max(1, len(test) // 60)):
                    d = np.abs(F[i, None, :] - F[None, train, :]).sum(axis=2)
                    k = np.argpartition(d, 5, axis=1)[:, :5]
                    right += int(((y[train][k].mean(axis=1) > 0.5) == (y[i] == 1.0)).sum())
                    n += len(i)
            return right / n
        paths, known, every = 60 if SLOW else 40, [], []
        cv = PurgedWalkForward("600D", "60D")
        for seed in range(paths):
            df = walk(2400, 1000 + seed)
            ts = noise.frame(df, bar="1D")
            folds = list(cv.bind(ts).split())
            known.append(neighbours(ts, folds, df["close"]))
            every.append(neighbours(ts, [(np.arange(test[0]), test) for _, test in folds], df["close"]))
        se, more = np.std(known) / np.sqrt(paths), np.subtract(every, known)
        self.assertLess(abs(np.mean(known) - 0.5), 3 * se, f"known labels only: {np.mean(known):.3f} +- {se:.3f}")
        self.assertGreater(np.mean(more), 4 * np.std(more) / np.sqrt(paths))
        self.assertGreater(np.mean(more), 0.01)

    def test_planted_bugs_the_adversaries_catch(self):
        """No purge, and a walk-forward whose training rows are cut at the window's start instead of when their labels are
        known. (A purge on one side only, and an embargo on the wrong side, fail the row-by-row rule.)"""
        def folds_with(change):
            real = PurgedKFold._folds

            def bug(self, v, frame):
                w = type(v)(v.X, v.y, v.start, change(v), v.labels)
                return real(self, w, frame)
            return unittest.mock.patch.object(PurgedKFold, "_folds", bug)

        def score():
            return np.mean([nearest_in_time(ts, PurgedKFold(10, embargo=0).bind(ts).split(), 20) for ts in frames])
        frames = [noise.frame(walk(1500, s), bar="1D") for s in range(40)]
        honest = score()
        with folds_with(lambda v: v.start):  # spans that end where they start: no purge
            self.assertGreater(score(), honest + 0.08)
        real = PurgedWalkForward._known
        with unittest.mock.patch.object(PurgedWalkForward, "_known", lambda self, v, s, first: (v.start < s, 0)):
            res = unittest.TestResult()
            WalkForwardSplits("test_against_the_rule_row_by_row").run(res)
            self.assertTrue(res.failures)
            res = unittest.TestResult()
            LeaksOnNoise("test_walk_forward_with_a_slow_feature").run(res)
            self.assertTrue(res.failures)
        self.assertIs(PurgedWalkForward._known, real)


class ForeignSplitters(unittest.TestCase):
    def count(self, ts, cv, label="fwd"):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            res = cross_validate(ts, fit_mean, predict_mean, cv=cv, label=label, metric="mse")
        return res, [w for w in got if issubclass(w.category, WeirWarning)]

    def test_the_leaking_rows_are_counted(self):
        ts = simple().frame(bars(211), bar="1D")  # 200 rows, a label known 6 rows later
        res, got = self.count(ts, Contiguous(4))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].filename, __file__)
        text = str(got[0].message)
        self.assertTrue(text.startswith("W0981: `Contiguous` splits `momentum` without reading"))
        self.assertIn("6 of 150 training rows in fold 0, 12 of 150 training rows in fold 1, 12 of 150 training rows in "
                      "fold 2 and in 1 more folds", text)
        self.assertEqual(len(res.scores), 4)  # the run goes on

    def test_against_every_pair_of_rows(self):
        from weir.ml import _overlapping
        ts = panel_set()
        v, rng = ts._view("fwd"), np.random.default_rng(0)
        for _ in range(5):
            test = rng.random(len(v.start)) < 0.1
            train = ~test & (rng.random(len(v.start)) < 0.5)
            a, b = np.flatnonzero(train), np.flatnonzero(test)
            want = ((v.start[a, None] < v.t1[None, b]) & (v.t1[a, None] > v.start[None, b])).any(axis=1)
            np.testing.assert_array_equal(_overlapping(v, a, b), want)

    def test_a_splitter_that_leaves_a_gap_is_quiet(self):
        class Gap(Contiguous):
            def split(self, X, y=None, groups=None):
                yield np.arange(0, 100), np.arange(107, 150)
        self.assertEqual(self.count(simple().frame(bars(211), bar="1D"), Gap(1))[1], [])

    def test_what_is_no_splitter_is_said_so(self):
        from weir.ml import walk_forward_predict
        ts = simple().frame(bars(100), bar="1D")
        for cv in (5, None, "kfold", PurgedKFold, [(np.arange(50), np.arange(60, 70))]):
            with self.subTest(cv=cv):
                with self.assertRaisesRegex(TypeError, r"cv= must be a splitter, such as PurgedKFold\(5\)"):
                    cross_validate(ts, fit_mean, predict_mean, cv=cv, label="fwd")
                with self.assertRaisesRegex(TypeError, "cv= must be a splitter"):
                    walk_forward_predict(ts, fit_mean, predict_mean, cv=cv, label="fwd")

    def test_a_deep_copy(self):
        ts = panel_set()
        want = [f for f in PurgedKFold(4).bind(ts).split()]
        for new in (copy.deepcopy(ts), copy.deepcopy([ts, ts])[1]):
            for part in ("X", "y", "X_all", "t1", "censored"):
                pd.testing.assert_frame_equal(getattr(new, part), getattr(ts, part))
            self.assertIsNot(new.X, ts.X)
            for a, b in zip(want, PurgedKFold(4).bind(new).split()):
                np.testing.assert_array_equal(np.concatenate(a), np.concatenate(b))
            with self.assertRaisesRegex(weir.WeirError, "W0110"):  # its labels are still labels
                simple().features.backtest(new.y, open=1.0, close=1.0)
            new.X.iloc[:] = 0.0
            new.dropped["features"] = -1
            self.assertGreater(ts.X.abs().to_numpy().sum(), 0.0)
            self.assertGreaterEqual(ts.dropped["features"], 0)

    def test_boolean_masks(self):
        class Masks(Contiguous):
            def split(self, X, y=None, groups=None):
                for a, b in super().split(X):
                    yield np.isin(np.arange(len(X)), a), np.isin(np.arange(len(X)), b)
        ts = simple().frame(bars(100), bar="1D")
        a, b = self.count(ts, Contiguous(3)), self.count(ts, Masks(3))
        pd.testing.assert_frame_equal(a[0].scores, b[0].scores)

    def test_scikit_learn(self):
        try:
            from sklearn.linear_model import LinearRegression
            from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
        except ImportError:
            self.skipTest("scikit-learn is not installed")
        ts = panel_set()
        for cv in (PurgedKFold(5, "8D"), PurgedWalkForward("40D", "20D")):
            bound = cv.bind(ts)
            got = cross_val_score(LinearRegression(), ts.X, ts.y["fwd"], cv=bound, scoring="neg_mean_squared_error")
            self.assertEqual(len(got), bound.get_n_splits())
            want = [-np.mean((LinearRegression().fit(ts.X.iloc[a], ts.y["fwd"].iloc[a]).predict(ts.X.iloc[b])
                              - ts.y["fwd"].iloc[b]) ** 2) for a, b in bound.split()]
            np.testing.assert_allclose(got, want)
        for cv in (KFold(5), KFold(5, shuffle=True, random_state=0), TimeSeriesSplit(5)):
            self.assertEqual(len(self.count(ts, cv)[1]), 1, cv)
        self.assertNotIn("sklearn", (lambda m: [k for k in vars(m)])(weir.ml))


# --- the embargo (§3.5) ------------------------------------------------------------------------------------------
class AutoEmbargo(unittest.TestCase):
    def look(self, features, data, **kw):
        @training_set
        def f(t: Time, close: Price, volume: Volume):
            return TrainingSet(features(t, close, volume), {"y": fwd_return(close, 1)})
        ts = f.frame(data, **kw, bar="1D")
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            from weir.ml import _auto_embargo
            us = _auto_embargo(ts)
        return pd.Timedelta(int(us), "us"), [str(w.message) for w in got]

    def test_rows_and_windows(self):
        df = bars(120)
        for want, f in {
                "0D": lambda t, c, v: {"m": c / c}, "5D": lambda t, c, v: {"m": c / lag(c, 5)},
                "24D": lambda t, c, v: {"m": rolling_mean(lag(c, 5), 20) / c},  # the design's example
                "19D": lambda t, c, v: {"m": rolling_mean(c, 20) / c},
                "39D": lambda t, c, v: {"a": c / lag(c, 3), "b": weir.rolling_max(c, 40) / c},
                "11D": lambda t, c, v: {"m": rolling_std(log_return(c), 11)},
                "16D": lambda t, c, v: {"m": weir.diff(rolling_mean(c, 10), 7) / c},
                "9D": lambda t, c, v: {"m": weir.rolling_corr(c, v, 10)},
                "29D": lambda t, c, v: {"m": weir.rolling_rank(c, 30)},
                "6D": lambda t, c, v: {"m": rolling_mean(c, "7D", t=t) / c},
                "13D": lambda t, c, v: {"m": rolling_mean(lag(c, 7), "7D", t=t) / c}}.items():
            with self.subTest(want):
                self.assertEqual(self.look(f, df), (pd.Timedelta(want), []))

    def test_a_lane_with_gaps_looks_further_back(self):
        """Counted on the panel's grid, 5 rows of B are 5 days; they are 15."""
        a, b = bars(90, 1), bars(90, 2).iloc[::3]
        f = {"m": 5}
        got, _ = self.look(lambda t, c, v: {"m": c / lag(c, f["m"])}, long(A=a, B=b))
        self.assertEqual(got, pd.Timedelta("15D"))
        one = b.drop(b.index[10:20])  # and one long gap is read in full by the rows after it
        got, _ = self.look(lambda t, c, v: {"m": c / lag(c, 5)}, long(A=a, B=one))
        self.assertEqual(got, pd.Timedelta("45D"))
        got, _ = self.look(lambda t, c, v: {"m": lag(cs_rank(c / lag(c, 5)), 2)}, long(A=a, B=b))
        self.assertGreaterEqual(got, pd.Timedelta("17D"))  # a cross-section reads every instrument's past

    def test_a_weekly_feature(self):
        """20 weekly closes are about 140 days, not 20."""
        got, said = self.look(lambda t, c, v: {
            "m": rolling_mean(timeframe("1W", bar="1D").last(c), 20) / c}, bars(300))
        self.assertGreaterEqual(got, pd.Timedelta(weeks=20) - DAY)
        self.assertLessEqual(got, pd.Timedelta(weeks=21))
        self.assertEqual(said, [])
        got, _ = self.look(lambda t, c, v: {"m": timeframe("1W", bar="1D").so_far.first(c) / c}, bars(300))
        self.assertTrue(pd.Timedelta("6D") <= got <= pd.Timedelta("7D"), got)

    def test_nothing_before_the_lookback_changes_a_feature(self):
        """The lookback isn't too short: rows further back than it can be anything."""
        def features(t, c, v):
            week = timeframe("1W", bar="1D")
            return {"a": rolling_mean(lag(c, 3), 9) / c, "b": weir.zscore(week.last(c), 4), "c": rolling_std(c, "9D", t=t) / c,
                    "d": weir.rolling_median(v, 12) / v}
        df = bars(120)
        back, _ = self.look(features, df)

        @training_set
        def f(t: Time, close: Price, volume: Volume):
            return TrainingSet(features(t, close, volume), {"y": fwd_return(close, 1)})
        base = f.features.backtest(df)
        for i in (70, 85, 103):
            other = df.copy()
            other.loc[other.index < df.index[i] - back, ["close", "volume"]] *= 1.5
            np.testing.assert_allclose(f.features.backtest(other).iloc[i], base.iloc[i], rtol=1e-12)
        closer = df.copy()
        closer.loc[closer.index < df.index[103] - back / 3, ["close"]] *= np.linspace(1, 2, 120)[: int((
            closer.index < df.index[103] - back / 3).sum()), None]
        self.assertFalse(np.allclose(f.features.backtest(closer).iloc[103], base.iloc[103], rtol=1e-6))

    def test_what_never_forgets_warns(self):
        df = bars(200)
        for want, op, f in (("46D", "ema", lambda t, c, v: {"m": ema(c, 20) / c}),
                            ("0D", "scan", lambda t, c, v: {"m": scan(0.0, lambda s: 0.9 * s + c / c)}),
                            ("9D", "cumsum", lambda t, c, v: {"m": weir.cumsum(rolling_mean(c, 10)) / c}),
                            ("0D", "ffill", lambda t, c, v: {"m": weir.ffill(c) / c}),
                            ("13D", "ema", lambda t, c, v: {"m": ema(c, halflife="2D", t=t) / c})):
            with self.subTest(op):
                got, said = self.look(f, df)
                self.assertEqual(got, pd.Timedelta(want))
                self.assertEqual(len(said), 1)
                self.assertIn(f"W0982: embargo=\"auto\" of `f` can't tell how far back these features look: `m` ({op})",
                              said[0])
                self.assertIn(str(pd.Timedelta(want)), said[0])
        weight = (1 - 2 / 21) ** np.array([45, 46, 47])  # the ema's 47 rows are where the weight falls below 1%
        self.assertTrue(weight[2] < 0.01 < weight[1] or weight[1] < 0.01 < weight[0])

    def label_look(self, labels, data, label=None):
        @training_set
        def f(t: Time, open: Price, high: Price, low: Price, close: Price):
            return TrainingSet({"m": close / lag(close, 1)}, labels(open, high, low, close, t))
        ts = f.frame(data, bar="1D")
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            from weir.ml import _auto_embargo
            us = _auto_embargo(ts, None if label is None else (label,))
        return pd.Timedelta(int(us), "us"), [str(w.message) for w in got]

    def test_labels_look_back_too(self):
        """By hand, in rows of a day: what a label reads before its own row. The feature reads one."""
        def barrier(o, h, lo, c, width):
            return triple_barrier(o, h, lo, upper=width, lower=2 * width, max_bars=5).ret
        for want, f in {
                1: lambda o, h, lo, c, t: {"y": fwd_return(c, 5)},
                20: lambda o, h, lo, c, t: {"y": fwd_return(c, 5) / rolling_std(log_return(c), 20)},  # the review's
                12: lambda o, h, lo, c, t: {"y": barrier(o, h, lo, c, 2 * rolling_std(log_return(c), 12))},
                9: lambda o, h, lo, c, t: {"y": cs_rank(fwd_return(c, 5) / rolling_mean(c, 10) * c)},
                7: lambda o, h, lo, c, t: {"y": rolling_mean(lead(log_return(c), 2), 9)},   # 8 rows back, from 2 ahead,
                6: lambda o, h, lo, c, t: {"y": rolling_mean(lead(c, 3), 10) / c},         # and a return reads one more
                4: lambda o, h, lo, c, t: {"y": lag(fwd_return(c, 5), 4)},
                2: lambda o, h, lo, c, t: {"y": lead(rolling_mean(c, 6), 3) / c},
                13: lambda o, h, lo, c, t: {"y": lead(cs_rank(fwd_return(c, 2) / lag(c, 15) * c), 2)}}.items():
            with self.subTest(want):
                self.assertEqual(self.label_look(f, bars(120)), (pd.Timedelta(want, "D"), []))
        # a delisting's carried close is no look back, and a sparse instrument's rows are days apart
        panel = long(A=bars(90, 1), B=gone(bars(80, 2).iloc[::3]))
        self.assertEqual(self.label_look(lambda o, h, lo, c, t: {"y": fwd_return(o, 5)}, panel), (pd.Timedelta("3D"), []))
        got = self.label_look(lambda o, h, lo, c, t: {"y": fwd_return(c, 5) / rolling_mean(c, 10) * c}, panel)
        self.assertEqual(got, (pd.Timedelta("27D"), []))
        # each label alone, and all of them
        two = lambda o, h, lo, c, t: {"near": fwd_return(c, 1), "far": fwd_return(c, 1) / rolling_std(log_return(c), 30)}
        self.assertEqual(self.label_look(two, bars(120), "near")[0], pd.Timedelta("1D"))
        self.assertEqual(self.label_look(two, bars(120), "far")[0], pd.Timedelta("30D"))
        self.assertEqual(self.label_look(two, bars(120))[0], pd.Timedelta("30D"))

    def test_a_label_that_never_forgets_warns(self):
        got, said = self.label_look(lambda o, h, lo, c, t: {"y": fwd_return(c, 5) / ema(c, 20) * c}, bars(200))
        self.assertEqual(got, pd.Timedelta("46D"))
        self.assertEqual(len(said), 1)
        self.assertIn("W0982: embargo=\"auto\" of `f` can't tell how far back these labels look: `y` (ema)", said[0])
        for op, y in {"ema": lambda c: ema(lead(c, 2), 20) / c, "ffill": lambda c: weir.ffill(lead(c, 2)) / c,
                      "scan": lambda c: scan(0.0, lambda s: 0.9 * s + lead(c, 1) / c)}.items():
            with self.subTest(op):
                _, said = self.label_look(lambda o, h, lo, c, t: {"y": y(c)}, bars(200))
                self.assertIn(f"these labels look: `y` ({op})", said[0])

        @training_set
        def both(close: Price):
            return TrainingSet({"m": ema(close, 9) / close}, {"y": fwd_return(close, 5) / ema(close, 20) * close})
        with self.assertWarnsRegex(WeirWarning, r"these features and labels look: `m` \(ema\); `y` \(ema\)"):
            PurgedKFold(3).bind(both.frame(bars(200), bar="1D"))

    def test_an_event_input_warns_and_adjusted_prices_do_not(self):
        df = bars(60)

        @training_set
        def f(t: Time, close: Price, eps: Events(actual=Price, bar="1D")):
            return TrainingSet({"e": eps.actual / close}, {"y": fwd_return(close, 1)})
        table = pd.DataFrame({"known_at": [df.index[3] + pd.Timedelta("1h")], "actual": [2.0]})
        with self.assertWarnsRegex(WeirWarning, "W0982.*an event input"):
            PurgedKFold(3).bind(f.frame(df, eps=table, bar="1D"))

        @training_set
        def g(t: Time, close: Price):
            c = weir.adjusted(close)
            return TrainingSet({"m": c / lag(c, 4)}, {"y": fwd_return(close, 1)})
        none = pd.DataFrame({"known_at": pd.DatetimeIndex([], tz="UTC"), "effective": pd.DatetimeIndex([], tz="UTC"),
                             "split": [], "cash": [], "roll": []})
        from weir.ml import _auto_embargo
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(_auto_embargo(g.frame(df, actions=none, bar="1D")), 4 * 86_400e6)

    def test_an_explicit_embargo_reads_nothing_and_says_nothing(self):
        @training_set
        def f(close: Price):
            return TrainingSet({"m": ema(close, 20) / close}, {"y": fwd_return(close, 1)})
        ts = f.frame(bars(200), bar="1D")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            PurgedKFold(3, "5D").bind(ts)
            PurgedKFold(3, 0).bind(ts)
        with self.assertWarns(WeirWarning) as w:
            PurgedKFold(3).bind(ts)
        self.assertEqual(w.filename, __file__)
        with self.assertWarns(WeirWarning) as w:
            cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(3), label="y", metric="mse")
        self.assertEqual(w.filename, __file__)


class CrossValidate(unittest.TestCase):
    def test_what_fit_and_predict_get(self):
        ts = panel_set()
        seen = []

        def fit(X, y):
            seen.append((X, y))
            self.assertTrue(X.index.equals(y.index))
            self.assertEqual(list(X.columns), ["m", "v"])
            self.assertEqual(y.name, "near")
            return len(seen)

        def predict(model, X):
            seen.append(X)
            return np.zeros((len(X), 1))
        cv = PurgedKFold(4, "10D")
        res = cross_validate(ts, fit, predict, cv=cv, label="near", metric=lambda y, p: float(len(y)))
        self.assertIsInstance(res, CrossValidation)
        self.assertEqual(res.scores["score"].tolist(), res.scores["test_rows"].tolist())
        self.assertFalse(res.causal)
        self.assertIn("not a backtest", repr(res))
        tested = pd.concat(seen[1::2])
        # every row where the features and this label are known, more than `ts.X`, whose rows know every label
        self.assertGreater(len(tested), len(ts.X))
        self.assertEqual(len(tested), int((ts._warm & np.isfinite(ts._labels["near"])).sum()))
        self.assertTrue(cross_validate(ts, fit_mean, predict_mean, cv=PurgedWalkForward("50D", "30D"), label="fwd",
                                       metric="mae").causal)

    def test_the_metrics(self):
        ts = simple().frame(bars(100), bar="1D")
        y = ts.y["fwd"]
        for metric, want in (("accuracy", 0.0), ("mse", None), ("mae", None)):
            res = cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(3, 0), label="fwd", metric=metric)
            for k, (a, b) in enumerate(PurgedKFold(3, 0).bind(ts).split()):
                err = y.iloc[b] - y.iloc[a].mean()
                got = res.scores["score"][k]
                self.assertAlmostEqual(got, {"accuracy": 0.0, "mse": (err ** 2).mean(), "mae": err.abs().mean()}[metric])
            self.assertAlmostEqual(res.mean, res.scores["score"].mean())

    def test_mistakes(self):
        ts = simple().frame(bars(100), bar="1D")
        kw = {"cv": PurgedKFold(3, 0), "label": "fwd"}
        with self.assertRaisesRegex(ValueError, "metric must be"):
            cross_validate(ts, fit_mean, predict_mean, metric="auc", **kw)
        with self.assertRaisesRegex(ValueError, "one value per row"):
            cross_validate(ts, fit_mean, lambda m, X: np.zeros(3), **kw)
        with self.assertRaisesRegex(TypeError, "TrainingFrame"):
            cross_validate(ts.X, fit_mean, predict_mean, **kw)
        with self.assertRaisesRegex(ValueError, "not one of the labels"):
            cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(3, 0), label="nope")
        with self.assertRaisesRegex(ValueError, "0 training"):
            cross_validate(ts, fit_mean, predict_mean, cv=PurgedKFold(2, "300D"), label="fwd")


if __name__ == "__main__":
    unittest.main()
