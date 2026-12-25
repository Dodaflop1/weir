"""Do the splits find an edge that is there, and none where there is none? (design 0030, §7)

    python study.py        # about two minutes on four cores; prints the report and writes results.txt

Synthetic panels, so the truth is known: 24 where a feature predicts the next five days' return with a correlation of 0.03,
and 24 where nothing predicts anything. On each: purged k-fold, purged walk-forward, the walk-forward predictions traded by a
strategy as an event input, and the same strategy with random entries. Beside them, on data with no edge, the habits the
design replaces: shuffled k-fold, walk-forward with no gap, and an information coefficient's interval that takes overlapping
returns for independent ones.

**Many panels, not one.** On one panel without an edge the strategy can beat nearly every random run by luck: the model leans
the same way on many instruments at once, and random entries don't, so its results spread wider than theirs. The averages over
panels are what the verdict reads, and their seeds were fixed before they were run.

Everything is seeded and made here: no market data. The tests run a small version (tests/test_purged_labels_study.py).
"""

from __future__ import annotations

import math
import multiprocessing
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

import weir  # noqa: E402
from weir import (Events, Orders, Price, Ratio, Time, TrainingSet, lag, log_return, rolling_mean, rolling_std,  # noqa: E402
                  signal, strategy, training_set, units, where)
from weir.labels import fwd_return  # noqa: E402
from weir.ml import PurgedKFold, PurgedWalkForward, cross_validate, walk_forward_predict  # noqa: E402
from weir.research import ic_series, random_entry_control, walk_forward  # noqa: E402

IC = 0.03       # the planted correlation between the feature and the label
HOLD = 5        # rows the label holds: fwd_return(open, 5, skip=1), known 6 rows later
MEMORY = 0.9    # the feature's day-to-day persistence


# --- the data ------------------------------------------------------------------------------------------------
def panel(instruments: int, days: int, ic: float, seed: int) -> pd.DataFrame:
    """Daily bars whose open-to-open returns lean on yesterday's ``clue``, enough for a correlation of ``ic`` between the
    clue and the five days' return from the next open. ``ic=0``: the clue says nothing."""
    rng = np.random.default_rng(seed)
    clue = np.empty((days, instruments))
    clue[0] = rng.normal(size=instruments)
    for t in range(1, days):
        clue[t] = MEMORY * clue[t - 1] + math.sqrt(1 - MEMORY ** 2) * rng.normal(size=instruments)
    lean = ic * math.sqrt(HOLD) / sum(MEMORY ** j for j in range(HOLD))
    noise = rng.normal(size=(days, instruments))
    r = 0.01 * noise
    r[1:] += 0.01 * lean * clue[:-1]                       # the move from open t to open t + 1, known in t - 1's clue
    open_ = 100 * np.exp(np.vstack([np.zeros(instruments), np.cumsum(r, axis=0)[:-1]]))
    close = open_ * np.exp(r / 2 + rng.normal(0, 0.003, r.shape))
    index = pd.MultiIndex.from_product([pd.date_range("2015-01-01", periods=days, tz="UTC"),
                                        [f"S{j:03d}" for j in range(instruments)]], names=["timestamp", "instrument"])
    return pd.DataFrame({"open": open_.ravel(), "high": np.maximum(open_, close).ravel() * 1.001,
                         "low": np.minimum(open_, close).ravel() * 0.999, "close": close.ravel(), "clue": clue.ravel()},
                        index=index)


@training_set
def lean(open: Price, close: Price, clue: Ratio):
    vol = rolling_std(log_return(close), 20)
    return TrainingSet(features={"clue": clue, "mom_20": close / lag(close, 20) - 1.0, "vol_20": vol},
                       labels={"fwd_5": fwd_return(open, HOLD, skip=1)})


# --- a linear model, and what the honest methods say of it -------------------------------------------------------
def fit(X, y):
    """Least squares, scaled by the training rows alone."""
    m, s = X.mean(), X.std()
    A = np.c_[np.ones(len(X)), (X - m) / s]
    return m, s, np.linalg.lstsq(A, y.to_numpy(), rcond=None)[0]


def predict(model, X):
    m, s, w = model
    return w[0] + ((X - m) / s).to_numpy() @ w[1:]


def correlation(y, p) -> float:
    return float(np.corrcoef(y, p)[0, 1])


@strategy(size=units(1), sleeves=1000, capital=1e6)
def follow(t: Time, open: Price, high: Price, low: Price, close: Price, pred: Events(p=Ratio, bar="1D")) -> Orders:
    return Orders(entry=where(pred.p > 0.0, 1.0, -1.0), when_in_position="reverse")


def honest(data: pd.DataFrame, runs: int) -> dict:
    """Purged k-fold, purged walk-forward, and the walk-forward predictions traded, against random entries."""
    ts = lean.frame(data, bar="1D")
    folds = cross_validate(ts, fit, predict, cv=PurgedKFold(10), label="fwd_5", metric=correlation).scores["score"]
    pred = walk_forward_predict(ts, fit, predict, cv=PurgedWalkForward("365D", "90D"), label="fwd_5")
    values = pred.table.set_index([pred.table["known_at"] - pd.Timedelta("1D"), "instrument"])["p"].rename_axis(
        ["timestamp", "instrument"])
    score = ic_series(ts.y["fwd_5"], method="pearson")
    daily = score(values).to_frame()
    # one setting, so nothing to select: this reads the series' ratio and its interval, less the first few days
    oos = walk_forward(daily, train=score.horizon + 3, test=len(daily), score=True, horizon=score.horizon)["stats"]
    traded = random_entry_control(follow, data[["open", "high", "low", "close"]], runs=runs, periods=365, freq=None,
                                  pred=pred.table, start=365)
    return {"kfold": float(folds.mean()), "walk_forward": oos["score_mean"], "ratio": oos["sharpe"],
            "excludes_zero": float(oos["sharpe_lo"] > 0 or oos["sharpe_hi"] < 0), "traded": traded["sharpe"],
            "random": float(np.median(traded["runs"])), "percentile": traded["percentile"]}


def _one(job) -> dict:
    size, ic, seed, runs = job
    warnings.filterwarnings("ignore", "W0901")  # no instrument delists, in a market that was made up
    return honest(panel(*size, ic, seed), runs)


def over_panels(size, ic: float, seeds, runs: int, workers: int) -> dict:
    """Each statistic's mean over the panels, with its standard error."""
    jobs = [(size, ic, seed, runs) for seed in seeds]
    if workers > 1:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            got = pd.DataFrame(pool.map(_one, jobs))
    else:
        got = pd.DataFrame([_one(j) for j in jobs])
    return {k: (float(got[k].mean()), float(got[k].std(ddof=1) / math.sqrt(len(got)))) for k in got}


# --- the habits, on data with no edge -----------------------------------------------------------------------------
@training_set
def slow(close: Price):
    """Features that move slowly, so that rows near in time are near in feature space, and a 20-day label."""
    mean = rolling_mean(close, 50)
    return TrainingSet(features={"slope": mean / lag(mean, 50) - 1.0,
                                 "gap": close / mean - 1.0, "ret": close / lag(close, 50) - 1.0},
                       labels={"up": where(fwd_return(close, 20) > 0.0, 1.0, 0.0)})


def neighbours(X, y):
    """Five nearest neighbours: a model that remembers its training rows."""
    m, s = X.mean().to_numpy(), X.std().to_numpy()
    return m, s, (X.to_numpy() - m) / s, y.to_numpy()


def vote(model, X):
    m, s, seen, y = model
    out = []
    for rows in np.array_split((X.to_numpy() - m) / s, max(1, len(X) // 200)):
        d = np.abs(rows[:, None, :] - seen[None, :, :]).sum(axis=2)
        out.append(y[np.argpartition(d, 5, axis=1)[:, :5]].mean(axis=1) > 0.5)
    return np.concatenate(out).astype(float)


class Shuffled:
    """scikit-learn's ``KFold(n, shuffle=True)``."""

    def __init__(self, n):
        self.n = n

    def split(self, X, y=None, groups=None):
        order = np.random.default_rng(0).permutation(len(X))
        for test in np.array_split(order, self.n):
            yield np.setdiff1d(order, test), np.sort(test)


class NoGap:
    """Walk-forward trained on every row before the test window: ``TimeSeriesSplit``, by dates."""

    def __init__(self, like: PurgedWalkForward, ts, label):
        self.folds = [test for _, test in like.bind(ts, label).split()]

    def split(self, X, y=None, groups=None):
        for test in self.folds:
            yield np.arange(test[0]), test


def habits(paths: int, days: int) -> dict:
    """Accuracy at calling the direction of the next 20 days of random walks: the truth is 50%."""
    got = {k: [] for k in ("shuffled", "purged", "no_gap", "walk_forward")}
    rng = np.random.default_rng(11)
    cv = PurgedWalkForward("600D", "20D")
    for _ in range(paths):
        walk = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        prices = pd.DataFrame({"close": walk}, index=pd.date_range("2015-01-01", periods=days, tz="UTC"))
        ts = slow.frame(prices, bar="1D")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", weir.WeirWarning)      # W0981, which says exactly this
            for name, split in (("shuffled", Shuffled(5)), ("purged", PurgedKFold(5)), ("no_gap", NoGap(cv, ts, "up")),
                                ("walk_forward", cv)):
                scored = cross_validate(ts, neighbours, vote, cv=split, label="up")
                oof = scored.predictions.table
                got[name].append(float((oof["p"] == oof["y"]).mean()))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(paths))) for k, v in got.items()}


def intervals(panels: int, days: int) -> dict:
    """How often the 95% interval of a persistent signal with no edge, scored on 20-day returns, excludes zero."""
    def make(n):
        @signal
        def tilt(close: Price, clue: Ratio):
            return rolling_mean(clue, n)
        return tilt

    @training_set
    def scored(close: Price):
        return TrainingSet(features={"r": log_return(close)}, labels={"fwd_20": fwd_return(close, 20)})
    out = {"hansen_hodrick": 0, "iid": 0}
    for seed in range(panels):
        data = panel(20, days, 0.0, 5000 + seed)
        y = scored.frame(data, bar="1D").y["fwd_20"]
        for how in out:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", weir.WeirWarning)  # W0977 on the second
                row = weir.sweep(make, data, grid={"n": [5]}, score=ic_series(y, overlap=how), workers=1).table.iloc[0]
            out[how] += bool(row["sharpe_lo"] > 0 or row["sharpe_hi"] < 0)
    return {k: v / panels for k, v in out.items()}


# --- the report ----------------------------------------------------------------------------------------------
def run(small: bool = False, workers: int | None = None) -> dict:
    workers = 1 if small else min(4, os.cpu_count() or 1) if workers is None else workers
    size, runs, n = ((20, 600), 10, 3) if small else ((40, 900), 30, 24)
    warnings.filterwarnings("ignore", "W0901")
    return {"edge": over_panels(size, IC, range(n), runs, workers), "none": over_panels(size, 0.0, range(n), runs, workers),
            "habits": habits(4 if small else 40, 1200 if small else 1800),
            "intervals": intervals(10 if small else 200, 400 if small else 800), "panels": n, "size": size}


def verdict(res: dict) -> dict:
    """§7's rule: the honest methods recover the planted edge and find none on noise; the habits report one on noise."""
    edge, none, hab, iv = res["edge"], res["none"], res["habits"], res["intervals"]

    def z(x, truth=0.0):
        return (x[0] - truth) / x[1]
    return {
        "the planted edge is found": (all(z(edge[k]) > 3 for k in ("kfold", "walk_forward", "traded"))
                                      and abs(z(edge["kfold"], IC)) < 3 and z(edge["percentile"], 50.0) > 3),
        "none is found where there is none": (all(abs(z(none[k])) < 3 for k in ("kfold", "walk_forward", "traded"))
                                               and abs(z(none["percentile"], 50.0)) < 3),
        "purged splits read 50% on random walks": all(abs(z(hab[k], 0.5)) < 3 for k in ("purged", "walk_forward")),
        "the habits report an edge on noise": (hab["shuffled"][0] > 0.6 and z(hab["no_gap"], 0.5) > 3
                                               and iv["iid"] > 0.25 and iv["hansen_hodrick"] < 0.12)}


def report(res: dict) -> str:
    def pc(x):
        return f"{100 * x:.1f}%"
    lines = [f"Means over {res['panels']} panels each, of {res['size'][0]} instruments and {res['size'][1]} days, with standard "
             "errors:", "", f"{'':42}{'planted edge':>18}{'no edge':>18}"]
    for name, k, digits in (("purged k-fold, correlation (planted: 0.03)", "kfold", 3),
                            ("purged walk-forward, daily correlation", "walk_forward", 3),
                            ("  its yearly information ratio", "ratio", 2),
                            ("traded, yearly Sharpe ratio, no costs", "traded", 2),
                            ("  random entries, the median run's", "random", 2),
                            ("  percent of random runs beaten", "percentile", 0)):
        cells = [f"{r[k][0]:.{digits}f} ± {r[k][1]:.{digits}f}" for r in (res["edge"], res["none"])]
        lines.append(f"{name:42}{cells[0]:>18}{cells[1]:>18}")
    h, i = res["habits"], res["intervals"]
    lines += ["", "On random walks, calling the next 20 days' direction (the truth is 50%):",
              *(f"  {name:32}{pc(h[k][0]):>8} ± {pc(h[k][1])}" for name, k in (
                  ("shuffled k-fold", "shuffled"), ("purged k-fold", "purged"), ("walk-forward, no gap", "no_gap"),
                  ("purged walk-forward", "walk_forward"))),
              "", "A signal with no edge, scored on 20-day returns: how often its 95% interval excludes zero:",
              f"  {'taking days as independent':32}{pc(i['iid']):>8}",
              f"  {'reading the overlap':32}{pc(i['hansen_hodrick']):>8}", ""]
    lines += [f"{'PASS' if ok else 'FAIL'}: {what}" for what, ok in verdict(res).items()]
    return "\n".join(lines)


if __name__ == "__main__":
    text = report(run())
    print(text)
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as out:
        out.write(text + "\n")
