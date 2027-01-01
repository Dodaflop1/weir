"""Design 0030, phase 4: walk-forward predictions as an event input (LUC-90, D10).

A model's predictions come back into a strategy only as something it could have had: each made by a model fitted on
labels known before its window, and visible from the end of its own row. The central test is **truncation**: change every
value after a row, and every prediction up to that row, *and which rows have one*, must stay the same to the bit. The
last part is the live run: the features' signal, the last window's model and the strategy, fed one bar at a time, must
give what the backtest on the predictions table gives.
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

import weir  # noqa: E402
from test_labels import ENGINES, bars, codes, gone, long  # noqa: E402
from weir import (Events, Orders, Price, Ratio, Time, TrainingSet, lag, log_return, rolling_std, signal,  # noqa: E402
                  strategy, training_set, units, where)
from weir import ml  # noqa: E402
from weir.diagnostics import WeirWarning  # noqa: E402
from weir.labels import fwd_return, triple_barrier  # noqa: E402
from weir.ml import (OutOfFold, Predictions, PurgedKFold, PurgedWalkForward, cross_validate,  # noqa: E402
                     walk_forward_predict)

DAY = pd.Timedelta("1D")
CV = PurgedWalkForward("60D", "20D")


def fit(X, y):
    """Least squares with an intercept: deterministic."""
    A = np.c_[np.ones(len(X)), X.to_numpy()]
    return np.linalg.lstsq(A, y.to_numpy(), rcond=None)[0]


def predict(w, X):
    """Column by column: a matrix product may round a row differently next to other rows."""
    return w[0] + sum(w[j + 1] * X.iloc[:, j].to_numpy() for j in range(X.shape[1]))


@training_set
def momentum(open: Price, high: Price, low: Price, close: Price):
    vol = rolling_std(log_return(close), 5)
    tb = triple_barrier(open, high, low, upper=2 * vol, lower=2 * vol, max_bars=6)
    return TrainingSet({"mom": close / lag(close, 3) - 1, "vol": vol}, {"fwd": fwd_return(open, 5, skip=1), "tb": tb.ret})


@strategy(size=units(1), sleeves=4)
def follow(t: Time, open: Price, high: Price, low: Price, close: Price, pred: Events(p=Ratio, bar="1D")) -> Orders:
    return Orders(entry=where(pred.p > 0.0, 1.0, where(pred.p < -0.001, -1.0, 0.0)), exit=pred.p * lag(pred.p, 1, on=pred) < 0.0)


@strategy(size=units(1))
def follow_one(t: Time, open: Price, high: Price, low: Price, close: Price, pred: Events(p=Ratio, bar="1D")) -> Orders:
    return Orders(entry=where(pred.p > 0.0, 1.0, -1.0), when_in_position="reverse")


def lanes():
    """To the end, sparse, delisted inside a test window, and listed late."""
    return {"A": bars(160, 1), "B": bars(160, 2).iloc[::2], "C": gone(bars(111, 3)), "D": bars(100, 4, start="2024-03-01")}


def panel(d=None):
    return long(**(lanes() if d is None else d)).drop(columns="volume")


class WhatIsPredicted(unittest.TestCase):
    def test_every_row_whose_features_are_known(self):
        """The rows before a delisting and at the data's end, whose labels never came to be known, included."""
        ts = momentum.frame(panel(), bar="1D")
        for label in ("fwd", "tb"):
            pred = walk_forward_predict(ts, fit, predict, cv=CV, label=label)
            first = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta("60D")
            want = [(i, t + DAY) for t, i in ts.X_all.index if t >= first]
            self.assertEqual(list(zip(pred.table["instrument"], pred.table["known_at"])), want)
            c = pred.table[pred.table["instrument"] == "C"]["known_at"]
            self.assertEqual(c.iloc[-1], lanes()["C"].index[-1] + DAY)     # to the last bar
            self.assertEqual(pred.table["known_at"].max(), lanes()["A"].index[-1] + DAY)
            self.assertEqual(len(pred), len(want))
            self.assertEqual(pred.windows["rows"].sum(), len(want))

    def test_each_model_sees_only_labels_known_in_time(self):
        ts = momentum.frame(panel(), bar="1D")
        for fit_delay, delay in (("bar", 0 * DAY), ("0s", 0 * DAY), ("4D", 4 * DAY)):
            for label in ("fwd", "tb"):
                seen = []
                cv = PurgedWalkForward("60D", "20D", fit_delay=fit_delay)
                pred = walk_forward_predict(ts, lambda X, y: seen.append((X, y)) or fit(X, y), predict, cv=cv, label=label)
                self.assertEqual(len(seen), len(pred.windows))
                known = pd.Series(ts._times(np.where(np.isinf(ts._known[label]), 0, ts._known[label])), index=ts._index)
                for (X, y), w in zip(seen, pred.windows.itertuples()):
                    self.assertTrue(X.index.equals(y.index))
                    t1 = known[X.index]
                    self.assertEqual(t1.max(), w.trained_through)
                    self.assertLessEqual(w.trained_through + delay, w.ready_by)
                    self.assertEqual(w.ready_by, w.test_start)
                    # and all of those: nothing known in time is left out
                    ok = ts._warm & np.isfinite(ts._labels[label]) & (ts._start < w.test_start.value / 1000) & (
                        ts._known[label] <= (w.ready_by - delay).value / 1000)
                    self.assertEqual(len(X), int(ok.sum()))
                self.assertTrue((pred.table["known_at"] > pred.table["window"].map(pred.windows["ready_by"])).all())

    def test_rolling_windows(self):
        ts = momentum.frame(panel(), bar="1D")
        pred = walk_forward_predict(ts, lambda X, y: X, lambda X, Z: np.zeros(len(Z)),
                                    cv=PurgedWalkForward("40D", "20D", anchored=False), label="fwd")
        for X, w in zip(pred.models, pred.windows.itertuples()):
            self.assertGreaterEqual(X.index.get_level_values(0).min(), w.test_start - pd.Timedelta("40D"))

    def test_the_predictions_are_the_models(self):
        ts = momentum.frame(panel(), bar="1D")
        pred = walk_forward_predict(ts, fit, predict, cv=CV, label="fwd")
        for w, model in enumerate(pred.models):
            mine = pred.table[pred.table["window"] == w]
            index = pd.MultiIndex.from_arrays([mine["known_at"] - DAY, mine["instrument"]])
            np.testing.assert_allclose(mine["p"], predict(model, ts.X_all.loc[index]), rtol=1e-12)

    def test_several_values_and_a_delay(self):
        ts = momentum.frame(bars(150), bar="1D")
        pred = walk_forward_predict(ts, fit, lambda m, X: np.c_[predict(m, X), np.ones(len(X))], cv=CV, label="fwd",
                                    delay="90min")
        self.assertEqual(list(pred.table.columns),
                         ["known_at", "p0", "p1", "window", "trained_through", "reported_known_at"])
        self.assertTrue((pred.table["known_at"].dt.hour == 1).all())

        @signal
        def reads(t: Time, close: Price, pred: Events(p0=Ratio, p1=Ratio, bar="1D")):
            return {"p": pred.p0, "one": pred.p1}
        df = bars(150)
        out = reads.backtest(df, pred=pred.table)
        now = walk_forward_predict(ts, fit, predict, cv=CV, label="fwd").table
        shown = pd.Series(now["p"].to_numpy(), index=now["known_at"] - DAY)
        self.assertTrue(np.isnan(out["p"][shown.index[0]]))   # a slow model's prediction comes a bar later
        np.testing.assert_array_equal(out["p"][shown.index[1:]], shown.iloc[:-1])

    def test_no_model_no_prediction(self):
        ts = momentum.frame(bars(90), bar="1D")
        with self.assertRaisesRegex(ValueError, "no test window"):
            walk_forward_predict(ts, fit, predict, cv=PurgedWalkForward("200D", "20D"), label="fwd")
        early = walk_forward_predict(ts, fit, predict, cv=PurgedWalkForward("5D", "5D"), label="fwd")
        self.assertGreater(early.windows["test_start"].iloc[0], bars(90).index[5])  # nothing is known at row 5
        self.assertTrue((early.windows["train_rows"] > 0).all())


class Truncation(unittest.TestCase):
    def check(self, make=walk_forward_predict):
        data = lanes()
        base = {label: make(momentum.frame(panel(data), bar="1D"), fit, predict, cv=CV, label=label).table for label in ("fwd", "tb")}
        rng = np.random.default_rng(0)
        for cut in (61, 75, 84, 100, 108, 120, 139):
            now = data["A"].index[cut] + DAY
            changed = {}
            for name, df in data.items():
                df = df.copy()
                late = df.index + DAY > now
                df.loc[late, ["open", "high", "low", "close"]] *= rng.uniform(0.5, 2.0, (int(late.sum()), 1))
                changed[name] = df
            ts = momentum.frame(panel(changed), bar="1D")
            for label, want in base.items():
                got = make(ts, fit, predict, cv=CV, label=label).table
                a, b = got[got["known_at"] <= now], want[want["known_at"] <= now]
                self.assertGreater(len(b), 0)
                pd.testing.assert_frame_equal(a, b, check_exact=True)
            # and with the data after it gone, not just changed (C's delisting is then the data's end, or never seen)
            short = {n: df[df.index + DAY <= now] for n, df in data.items()}
            ts = momentum.frame(panel({n: d for n, d in short.items() if len(d)}), bar="1D")
            for label, want in base.items():
                got = make(ts, fit, predict, cv=CV, label=label).table
                want = want[want["known_at"] <= now]
                pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True), check_exact=True)

    def test_what_comes_after_a_row_changes_nothing_up_to_it(self):
        self.check()

    def test_planted_bugs(self):
        """The design's: predictions stamped at the row's start, made only where the label is known, and a model trained on
        labels not known in time."""
        source = open(ml.__file__, encoding="utf-8").read()
        for name, right, wrong, how in (
                ("stamped at the row's start", '"known_at": ts._times(end[test] + late)', '"known_at": ts._times(start[test] + late)',
                 "before its window's first row"),
                ("only where the label is known", "np.flatnonzero((start >= s) & (start < e))",
                 "np.flatnonzero((start >= s) & (start < e) & ~np.isnan(ts._labels[label][ts._warm]))", None),
                ("trained on what isn't known", "train, _ = cv._known(v, s, first)", "train = v.start < s",
                 "could not have existed")):
            with self.subTest(name):
                self.assertEqual(source.count(right), 1)
                space = {"__name__": "weir.ml", "__package__": "weir", "__file__": ml.__file__}
                exec(compile(source.replace(right, wrong), "<planted>", "exec"), space)
                planted = space["walk_forward_predict"]

                def make(ts, *a, **kw):
                    ts.__class__ = space["TrainingFrame"]
                    return planted(ts, *a, cv=space["PurgedWalkForward"]("60D", "20D"), label=kw["label"])
                if how is None:
                    with self.assertRaises((AssertionError, ValueError)):  # other rows predicted, or no window left
                        self.check(make)
                else:  # refused by construction, before any test could see it
                    with self.assertRaisesRegex(ValueError, how):
                        self.check(make)


class Construction(unittest.TestCase):
    def setUp(self):
        self.pred = walk_forward_predict(momentum.frame(panel(), bar="1D"), fit, predict, cv=CV, label="fwd")

    def test_a_model_that_could_not_have_existed(self):
        p = self.pred
        Predictions(p.table, p.windows, p.models)
        with self.assertRaisesRegex(ValueError, "could not have existed"):
            Predictions(p.table, p.windows, p.models, "3D")
        w, t = p.windows.copy(), p.table.copy()
        w.loc[2, "trained_through"] = w.loc[2, "ready_by"] + pd.Timedelta("1s")
        with self.assertRaisesRegex(ValueError, "window 2's model"):
            Predictions(t, w)
        t = p.table.copy()
        t.loc[t.index[-1], "known_at"] -= pd.Timedelta("40D")
        with self.assertRaisesRegex(ValueError, "before its window's first row has ended"):
            Predictions(t, p.windows)
        t = p.table.copy()
        t["trained_through"] = t["trained_through"].iloc[0]
        with self.assertRaisesRegex(ValueError, "not its window's"):
            Predictions(t, p.windows)
        self.assertIn("trained on the past alone", repr(p))

    def test_other_splitters(self):
        ts = momentum.frame(bars(200), bar="1D")

        class Expanding:
            def __init__(self, gap):
                self.gap = gap

            def split(self, X, y=None, groups=None):
                for a in range(80, len(X) - 20, 20):
                    yield np.arange(0, a - self.gap), np.arange(a, a + 20)
        with self.assertWarnsRegex(WeirWarning, "W0981") as w:
            with self.assertRaisesRegex(ValueError, "could not have existed"):
                walk_forward_predict(ts, fit, predict, cv=Expanding(0), label="fwd")
        self.assertEqual(w.filename, __file__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            good = walk_forward_predict(ts, fit, predict, cv=Expanding(6), label="fwd")
        self.assertEqual(len(good.windows), 5)
        with self.assertRaisesRegex(ValueError, "PurgedKFold trains on data after"):
            walk_forward_predict(ts, fit, predict, cv=PurgedKFold(3, 0), label="fwd")
        with self.assertRaisesRegex(ValueError, "PurgedKFold trains on data after"):
            walk_forward_predict(ts, fit, predict, cv=PurgedKFold(3, 0).bind(ts), label="fwd")
        a = walk_forward_predict(ts, fit, predict, cv=CV.bind(ts), label="fwd")
        pd.testing.assert_frame_equal(a.table, walk_forward_predict(ts, fit, predict, cv=CV, label="fwd").table)

    def test_mistakes(self):
        ts = momentum.frame(bars(200), bar="1D")
        with self.assertRaisesRegex(TypeError, "TrainingFrame"):
            walk_forward_predict(ts.X, fit, predict, cv=CV, label="fwd")
        with self.assertRaisesRegex(ValueError, "not one of the labels"):
            walk_forward_predict(ts, fit, predict, cv=CV, label="y")
        with self.assertRaisesRegex(ValueError, "one row of values"):
            walk_forward_predict(ts, fit, lambda m, X: np.zeros(3), cv=CV, label="fwd")
        for bad in ("soon", -1, 60):
            with self.assertRaisesRegex(ValueError, "delay="):
                walk_forward_predict(ts, fit, predict, cv=CV, label="fwd", delay=bad)
        n = iter([1, 2, 1, 2, 1, 2])
        with self.assertRaisesRegex(ValueError, "in the window before"):
            walk_forward_predict(ts, fit, lambda m, X: np.zeros((len(X), next(n))), cv=CV, label="fwd")


class CrossValidationsPredictions(unittest.TestCase):
    """W0110: what a model trained on later data predicts is no strategy's input, in any form."""

    def test_refused_as_an_event_input_and_as_a_column(self):
        data = panel()
        ts = momentum.frame(data, bar="1D")
        for cv in (PurgedKFold(4, 0), CV):  # even walk-forward's: only rows whose label came to be known have one
            oof = cross_validate(ts, fit, predict, cv=cv, label="fwd", metric="mse").predictions
            self.assertIsInstance(oof, OutOfFold)
            table = oof.table.reset_index().rename(columns={"timestamp": "known_at"})
            table.attrs.update(oof.table.attrs)

            @signal
            def column(close: Price, p: Ratio):
                return close / close * p
            for name, f in {
                    "the object": lambda: follow.backtest(data, pred=oof),
                    "its table": lambda: follow.backtest(data, pred=oof.table),
                    "reshaped": lambda: follow.backtest(data, pred=table),
                    "a column": lambda: column.backtest(data, p=oof.table["p"]),
                    "live": lambda: follow.live(universe=["A"]).warmup(data, pred=oof)}.items():
                with self.subTest(cv=cv, given=name):
                    self.assertEqual(codes(f), ["W0110"])
        self.assertIn("not for trading", repr(oof))

    def test_what_they_hold(self):
        ts = momentum.frame(panel(), bar="1D")
        res = cross_validate(ts, fit, predict, cv=PurgedKFold(4, 0), label="fwd", metric="mse")
        t = res.predictions.table
        self.assertEqual(list(t.columns), ["p", "y", "fold"])
        self.assertEqual(len(res.predictions), res.scores["test_rows"].sum())
        for k, d in t.groupby("fold"):
            self.assertAlmostEqual(((d["p"] - d["y"]) ** 2).mean(), res.scores["score"][k])


class Trading(unittest.TestCase):
    def test_each_prediction_is_visible_on_its_own_row_and_fills_at_the_next_open(self):
        df = bars(150)
        pred = walk_forward_predict(momentum.frame(df, bar="1D"), fit, predict, cv=CV, label="fwd")
        p = pd.Series(pred.table["p"].to_numpy(), index=pred.table["known_at"] - DAY)
        for e in ENGINES:
            res = follow_one.backtest(df, pred=pred.table, engine=e)
            side = np.sign(p).where(p != 0, -1).replace(0, -1)
            held = np.sign(res.bars["position"])
            self.assertEqual(held[:p.index[0]].abs().sum(), 0)
            np.testing.assert_array_equal(held[p.index[1:]], side.iloc[:-1])  # decided at the close, filled at the open
        self.assertIn("reported_known_at", pred.table)  # midnights, and still times (design 0023, D2)

    def test_the_engines_agree_on_a_panel(self):
        data = panel()
        pred = walk_forward_predict(momentum.frame(data, bar="1D"), fit, predict, cv=CV, label="tb")
        got = [follow.backtest(data, pred=pred.table, engine=e) for e in ENGINES]
        self.assertGreater(len(got[0].trades), 10)
        for other in got[1:]:
            pd.testing.assert_frame_equal(other.bars, got[0].bars, check_exact=True)

    def test_live_is_the_backtest(self):
        """The design's recipe (§4): a bar ends, the features' signal steps, the window's model predicts, the prediction
        is pushed, the strategy steps. A new model takes over at each window's start."""
        df = bars(150, 7)
        ts = momentum.frame(df, bar="1D")
        pred = walk_forward_predict(ts, fit, predict, cv=CV, label="tb")
        starts = list(pred.windows["test_start"])
        for e in ENGINES:
            back = follow_one.backtest(df, pred=pred.table, engine=e)
            feat, live = momentum.features.live(engine=e), follow_one.live(engine=e, clock=lambda: 4e9)
            equity = []
            for t, row in df.iterrows():
                x = feat.update(open=row["open"], high=row["high"], low=row["low"], close=row["close"])
                w = sum(t >= s for s in starts) - 1
                if w >= 0 and not any(np.isnan(list(x.values()))):
                    X = pd.DataFrame([x], columns=ts.X.columns)
                    live.event("pred", known_at=t + DAY, p=float(predict(pred.models[w], X)[0]))
                step = live.update(t=t, open=row["open"], high=row["high"], low=row["low"], close=row["close"])
                equity.append(step["equity"])
            pushed = live.event_log["pred"]
            np.testing.assert_allclose(pushed["p"], pred.table["p"], rtol=1e-9, atol=1e-18)
            np.testing.assert_allclose(equity, back.bars["equity"], rtol=1e-12)
            again = follow_one.backtest(live.log, pred=pushed, engine=e)  # design 0023, D10: to the bit
            np.testing.assert_array_equal(again.bars["equity"], equity)


if __name__ == "__main__":
    unittest.main()
