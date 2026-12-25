"""Training and judging a model on a training set (design 0030): the export, and splits that don't leak.

``ts = my_set.frame(data)`` (``@weir.training_set``) is a :class:`TrainingFrame`: features and labels in separate
frames, and for each row the span from when its features are known (``t0``) to when its label is (``t1``).
:class:`PurgedKFold` and :class:`PurgedWalkForward` read those spans, so that no label a model is trained on overlaps
the rows it is judged on. They follow scikit-learn's splitter protocol without needing scikit-learn, and every export
is an array or a pandas frame, which any training library takes.
"""

from __future__ import annotations

import math
import numbers
import warnings

import numpy as np

from . import durations
from .diagnostics import WeirWarning
from .engine_py import _user_stacklevel
from .events import LOG_MARK
from .frames import LABELS, OUT_OF_FOLD

__all__ = ["TrainingFrame", "PurgedKFold", "PurgedWalkForward", "cross_validate", "CrossValidation", "OutOfFold",
           "walk_forward_predict", "Predictions"]


def _duration(x, what: str) -> float:
    """A duration in µs; 0 is none."""
    if isinstance(x, numbers.Real) and not isinstance(x, bool) and x == 0:
        return 0.0
    try:
        return float(durations.parse(x, zero=True))
    except durations.DurationError as e:
        raise ValueError(f"{what} must be a duration such as \"5D\", not {x!r}: {e.hint}") from None


def _timedelta(us: float):
    import pandas as pd
    return pd.Timedelta(int(us), "us")


# ---------------------------------------------------------------------------
# The export (D11)
# ---------------------------------------------------------------------------
class TrainingFrame:
    """A training set's data, from ``training_set.frame(data)``: rows in time order, then instrument order, never
    shuffled.

    * ``X``: the features, one column each. A row is bit for bit what ``features`` gives live.
    * ``y``: the labels, a separate frame, one column each.
    * ``t0``: when each row's features are known, the end of its bar (``bar`` after its start, or its instrument's next
      row if that comes first; its last row, after its shortest spacing).
    * ``t1``: when each label is known, one column per label.
    * ``timestamp``, ``instrument`` (None for one instrument): the row.
    * ``X_all``: every row whose features are known, whether or not its labels are. A model predicts these rows.
    * ``censored``: for each label, how many rows it is unknown on because the data ends first (``data_end``), or
      because the instrument delists first (``delisted``).
    * ``dropped``: the rows left out of ``X`` and ``y``: ``features``, where a feature is missing (warm-up), and
      ``labels``, where the features are known and a label isn't.
    * ``horizons``, ``bar``, ``features`` (the signal that made ``X``).

    ``X``, ``y``, ``t0``, ``t1``, ``timestamp`` and ``instrument`` have the same rows: those where every feature and
    every label is known."""

    def __init__(self, training_set, layout, rows, index, tz, X, y):
        import pandas as pd
        self.name, self.features, self.horizons = training_set.name, training_set.features, training_set.horizons
        self.bar = _timedelta(rows.bar)
        self._layout, self._rows, self._tz, self._lookback = layout, rows, tz, None
        order = np.lexsort((rows.lane, rows.t))
        self._start = rows.us[order]
        self._end = self._start + rows.bar
        # `bar` is the longest bar's length, so `_end` is never early. A bar is also over when its instrument's next one
        # starts, which is the earliest its features can count as known: where bars differ in length the splits read
        # that for `t0`, and `_end` for `t1`, so a span is never too short at either end (one length for both would
        # cancel out of every comparison)
        gap = rows.ahead(rows.us, 1, np.inf) - rows.us
        least = np.full(rows.lanes, np.inf)
        np.minimum.at(least, rows.lane, gap)
        least[np.isinf(least)] = least.min(initial=np.inf)  # one row alone: the shortest of the others'
        gap = np.where(np.isinf(gap), least[rows.lane], gap)  # the last row has no next one: its instrument's shortest
        self._early = (rows.us + np.minimum(rows.bar, gap))[order]
        self._lane = rows.lane[order]
        self._labels = {n: np.asarray(v)[order] for n, (v, _) in y.items()}
        self._known = {n: np.asarray(k)[order] for n, (_, k) in y.items()}
        self._index = index.take(order)
        F = np.asarray(X).T[order]
        names = list(self.features.output_names)
        self._warm = ~np.isnan(F).any(axis=1)
        known = np.ones(len(order), dtype=bool)
        for v in self._labels.values():
            known &= ~np.isnan(v)
        keep = self._keep = self._warm & known
        self.X_all = pd.DataFrame(F[self._warm], index=self._index[self._warm], columns=names)
        self.X = pd.DataFrame(F[keep], index=self._index[keep], columns=names)
        self.y = pd.DataFrame({n: v[keep] for n, v in self._labels.items()}, index=self._index[keep])
        self.y.attrs[LABELS] = dict(self.horizons)
        self.t0 = pd.Series(self._times(self._early[keep]), index=self._index[keep], name="t0")
        self.t1 = pd.DataFrame({n: self._times(k[keep]) for n, k in self._known.items()}, index=self._index[keep])
        self.timestamp = pd.Series(self._times(self._start[keep]), index=self._index[keep], name="timestamp")
        self._instruments = None if layout.kind is None else layout.g.lanes
        self.instrument = (None if self._instruments is None else
                           pd.Series([self._instruments[j] for j in self._lane[keep]], index=self._index[keep],
                                     name="instrument"))
        gone = rows.delisted[self._lane]
        self.censored = pd.DataFrame(
            {"data_end": [int((np.isinf(k) & ~gone).sum()) for k in self._known.values()],
             "delisted": [int((np.isinf(k) & gone).sum()) for k in self._known.values()]}, index=list(self._known))
        self.dropped = {"features": int((~self._warm).sum()), "labels": int((self._warm & ~known).sum())}

    def _times(self, us):
        import pandas as pd
        t = pd.DatetimeIndex(us.astype(np.int64).astype("datetime64[us]"))
        return t if self._tz is None else t.tz_localize("UTC").tz_convert(self._tz)

    def __len__(self) -> int:
        return len(self.X)

    def __repr__(self) -> str:
        labels = ", ".join(f"{n} ({h})" for n, h in self.horizons.items())
        return (f"<TrainingFrame {self.name}: {len(self.X)} rows, features {', '.join(self.X.columns)}; labels (rows "
                f"until known) {labels}>")

    def to_numpy(self) -> tuple:
        """``(X, y)`` as float64 arrays, one row per row of ``X``, one column per feature and per label."""
        return self.X.to_numpy(dtype=np.float64), self.y.to_numpy(dtype=np.float64)

    def to_arrow(self) -> tuple:
        """``(X, y)`` as two ``pyarrow`` tables."""
        import pyarrow as pa
        return tuple(pa.table({c: df[c].to_numpy() for c in df.columns}) for df in (self.X, self.y))

    def _view(self, label=None) -> "_View":
        """The rows a model is fitted and judged on: ``X``'s, or, for one label, every row where that one is known."""
        if label is None:
            t1 = np.max([k[self._keep] for k in self._known.values()], axis=0)
            return _View(self.X, None, self._start[self._keep], self._early[self._keep], t1)
        if label not in self._labels:
            raise ValueError(f"label={label!r} is not one of the labels {list(self._labels)}")
        known = ~np.isnan(self._labels[label])
        at = known[self._warm]
        import pandas as pd
        rows = self._warm & known
        X = self.X_all[at]
        return _View(X, pd.Series(self._labels[label][rows], index=X.index, name=label), self._start[rows],
                     self._early[rows], self._known[label][rows])

    def _ready(self, first: float) -> float:
        """When the first row to end of those that start at ``first`` does: a model for them must exist by then."""
        return float(self._early[self._start == first].min())


class _View:
    """Rows with their spans, in µs: ``start`` the bar's start, ``t0`` its end, ``t1`` when the label is known."""

    __slots__ = ("X", "y", "start", "t0", "t1")

    def __init__(self, X, y, start, t0, t1):
        self.X, self.y, self.start, self.t0, self.t1 = X, y, start, t0, t1


# ---------------------------------------------------------------------------
# How far back the features look (§3.5)
# ---------------------------------------------------------------------------
# where each windowed op keeps its number of rows, or its span of time, in its params
_ROWS = {"rsum": 0, "rmean": 0, "rvar": 0, "rstd": 0, "rmin": 0, "rmax": 0, "rcount": 0, "irsum": 0, "rmdev": 0,
         "rwsum": 0, "rmom": 0, "rargext": 0, "rord": 1, "rco": 1}
_SPAN = {"trsum": 0, "trmean": 0, "trvar": 0, "trstd": 0, "trmin": 0, "trmax": 0, "trord": 1, "trco": 1}
_FORGOTTEN = 0.01  # an average's row counts until its weight falls below this


class _Lookback:
    """Each feature's lookback in time, per instrument: the longest time, over the rows, from the start of the earliest
    row a feature reads to the row's own (§3.5). ``us`` is the largest; ``unbounded`` maps a feature to the ops in it
    that never forget."""

    def __init__(self, frame: TrainingFrame):
        self.rows, self.layout = frame._rows, frame._layout
        r = self.rows
        self.us_lm, self.lane = r.us[r.order], r.lane[r.order]
        self.first = r.start[self.lane]  # each cell's instrument's first cell
        self.cell = np.arange(r.R)
        ir = frame.features.ir
        self.nodes, self.closed = ir.nodes, {}
        early: list = []
        never: list = []  # per node, the names of the ops below it with no end to their memory
        for n in ir.nodes:
            e, names = self._node(n, early)
            early.append(e)
            never.append(frozenset().union(names, *(never[a] for a in n.args)))
        names = list(frame.features.output_names)
        spans = [float((self.us_lm - early[o]).max(initial=0.0)) for o in ir.outputs]
        self.us = max(spans, default=0.0)
        self.unbounded = {f: sorted(never[o]) for f, o in zip(names, ir.outputs) if never[o]}

    def _back(self, early, cell):
        """The earliest time read by any row from ``cell`` on, up to the row that asks."""
        low = np.empty_like(early)
        for s, n in zip(self.rows.start, self.rows.count):
            low[s:s + n] = np.minimum.accumulate(early[s:s + n][::-1])[::-1]
        return low[cell]

    def _within(self, us: float):
        """Each cell's first row less than ``us`` before it."""
        out = np.empty(len(self.cell), dtype=np.int64)
        for s, n in zip(self.rows.start, self.rows.count):
            t = self.us_lm[s:s + n]
            out[s:s + n] = s + np.minimum(np.searchsorted(t, t - us, "right"), np.arange(n))
        return out

    def _steps(self, params, back: int):
        """The cell of the row where the clock of a timeframe (``params`` of its nodes) ticked ``back`` times before
        its last tick; the instrument's first row before that."""
        closed = self._closed(tuple(params[2:6]))
        ticks_ = np.cumsum(closed) - 1
        at = np.flatnonzero(closed)
        before = np.r_[0, np.cumsum(closed)][self.first]  # ticks of the instruments before
        j = ticks_ - back
        return np.where(j >= before, at[np.maximum(j, 0)] if len(at) else 0, self.first)

    def _closed(self, clock) -> np.ndarray:
        if clock not in self.closed:
            from .compiler import IR, Node
            from .engine_py import PyProgram
            from .timeframes import COMPLETED, KINDS
            from .units import Bool, Time
            t = next(self.nodes[n.args[1]] for n in self.nodes if n.op == "tf" and tuple(n.params[2:6]) == clock)
            col = np.asarray(self.layout.arrays[int(t.params[0])], dtype=np.float64)
            if self.layout.kind is not None and self.layout.engine[2] is not None:
                given = np.empty_like(col)
                given[self.layout.engine[2]] = col
                col = given
            col = col[self.rows.order]
            ir = IR([("t", Time)], [Node("input", (), (0.0,), Time),
                                    Node("tf", (0, 0), (float(KINDS.index("closed")), COMPLETED, *clock), Bool)], [1])
            prog = PyProgram(ir)
            self.closed[clock] = np.concatenate([prog.batch([col[s:s + n]])[0] == 1.0
                                                 for s, n in zip(self.rows.start, self.rows.count)])
        return self.closed[clock]

    def _node(self, n, early) -> tuple:
        from .events import ADJUST
        from .expr import CS_OPS, STATEFUL
        op, own = n.op, self.us_lm
        args = [early[a] for a in n.args]
        x = np.minimum.reduce(args) if args else own
        if op == "ev":  # the factors of `adjusted()` cancel in every feature; an event may be from long ago
            return own, ([] if int(n.params[1]) == ADJUST else ["an event input"])
        if op == "tf":
            if n.params[0] >= 6 or n.args[0] == n.args[1]:  # the clock's own fields
                return own, []
            return self._back(args[0], self._steps(n.params, 1 if n.params[1] == 0.0 else 0)), []
        if op in CS_OPS:  # every instrument at the timestamp
            t = self.rows.t[self.rows.order]
            low = np.full(self.rows.times, np.inf)
            np.minimum.at(low, t, x)
            return low[t], []
        if op == "scan":
            return x, ["scan"]
        if op not in STATEFUL:
            return x, []
        from .expr import _PUBLIC
        clock = None if n.gate is None else self.nodes[n.gate].params
        if op in _SPAN or op == "tema":
            span = n.params[_SPAN[op]] if op in _SPAN else n.params[0] * math.log2(1.0 / _FORGOTTEN)
            return self._back(args[0] if len(args) == 2 else np.minimum.reduce(args[:-1]), self._within(span)), \
                ([] if op in _SPAN else ["ema"])
        if op == "ema":
            keep = 1.0 - 2.0 / (n.params[0] + 1.0)
            count = 1 if keep <= 0.0 else math.ceil(math.log(_FORGOTTEN) / math.log(keep))
            never = ["ema"]
        elif op == "lag":
            count, never = int(n.params[0]) + 1, []
        elif op in _ROWS:
            count, never = int(n.params[_ROWS[op]]), []
        else:
            count, never = 1, [_PUBLIC.get(op, op)]
        cell = (np.maximum(self.cell - count + 1, self.first) if clock is None else self._steps(clock, count - 1))
        if op == "lag":  # one row, not all of them since
            return x[cell], never
        return self._back(x, cell), never


# ---------------------------------------------------------------------------
# Splits (D8, D9)
# ---------------------------------------------------------------------------
class _Splitter:
    def bind(self, ts: TrainingFrame, label: str | None = None) -> "BoundSplits":
        """These splits of ``ts``'s rows, as a scikit-learn ``cv=``: ``cross_val_score(model, ts.X, ts.y["tb"],
        cv=PurgedKFold(5).bind(ts))``. Each row's span ends when its last label is known, or ``label``'s."""
        if not isinstance(ts, TrainingFrame):
            raise TypeError(f"bind() takes a TrainingFrame (`training_set.frame(data)`), not {type(ts).__name__}")
        view = ts._view()
        if label is not None:
            if label not in ts._known:
                raise ValueError(f"label={label!r} is not one of the labels {list(ts._known)}")
            view.t1 = ts._known[label][ts._keep]
        return BoundSplits(self, view, ts)

    def split(self, X=None, y=None, groups=None):
        raise TypeError(f"{type(self).__name__} needs the rows' times: use `.bind(ts)`, which splits `ts.X`")


class BoundSplits:
    """A splitter bound to a training frame's rows. ``split()`` gives ``(train, test)`` positions in ``ts.X``."""

    def __init__(self, splitter, view, frame):
        self.splitter = splitter
        self._view = view
        self._folds = list(splitter._folds(view, frame))

    def split(self, X=None, y=None, groups=None):
        if X is not None and len(X) != len(self._view.t0):
            raise ValueError(f"these splits are of the training frame's {len(self._view.t0)} rows, and X has {len(X)}: "
                             "pass `ts.X` whole")
        for f in self._folds:
            yield f["train"].copy(), f["test"].copy()

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self._folds)

    def __repr__(self) -> str:
        return f"<{self.splitter!r} on {len(self._view.t0)} rows>"


class PurgedKFold(_Splitter):
    """K-fold cross-validation in contiguous blocks of time, purged and embargoed (López de Prado, *Advances in
    Financial Machine Learning*, ch. 7; design 0030, D8).

    A 5-row label shares its prices with its neighbours' labels, so a row trained on next to the test block has seen
    part of the answer. A training row is **purged** when its span, from ``t0`` to ``t1``, overlaps the test block's,
    and **embargoed** when it starts within ``embargo`` after it. All of a panel's instruments at a timestamp are on
    the same side.

    ``embargo``: a duration (``"5D"``), 0 for none, or ``"auto"``: how far back the features look, in time.

    **It trains on the future**: every block but the last is judged by a model fitted on later rows too. Use it to
    compare models and settings, never as a backtest; :class:`PurgedWalkForward` trains on the past alone."""

    causal = False

    def __init__(self, n_splits: int = 5, embargo="auto"):
        if isinstance(n_splits, bool) or not isinstance(n_splits, numbers.Integral) or n_splits < 2:
            raise ValueError(f"n_splits must be a whole number of at least 2, not {n_splits!r}")
        self.n_splits, self.embargo = int(n_splits), embargo
        self._embargo = None if isinstance(embargo, str) and embargo == "auto" else _duration(embargo, "embargo=")

    def __repr__(self) -> str:
        return f"PurgedKFold(n_splits={self.n_splits}, embargo={self.embargo!r})"

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def _folds(self, v: _View, frame: TrainingFrame):
        embargo = _auto_embargo(frame) if self._embargo is None else self._embargo
        times = np.unique(v.start)
        if len(times) < self.n_splits:
            raise ValueError(f"{self.n_splits} folds need at least as many timestamps, and there are {len(times)}")
        for block in np.array_split(times, self.n_splits):
            test = (v.start >= block[0]) & (v.start <= block[-1])
            a, b = v.t0[test].min(), v.t1[test].max()
            purged = ~test & (v.t0 <= b) & (v.t1 >= a)
            held = ~test & (v.t0 > b) & (v.t0 <= b + embargo)
            yield {"train": np.flatnonzero(~(test | purged | held)), "test": np.flatnonzero(test),
                   "purged": int(purged.sum()), "embargoed": int(held.sum())}


class PurgedWalkForward(_Splitter):
    """Walk-forward splits whose training rows had their labels when the model was fitted (design 0030, D9).

    Test windows of ``test`` follow each other from ``train`` after the data's first row; the last may be shorter.
    Both are durations (``"730D"``). The training rows are the earlier ones (``anchored=True``) or those of the last
    ``train`` before the window, and of these only the rows whose label was known, ``fit_delay`` before the end of the
    window's first row: a 20-row label from the day before the window ends inside it.

    ``fit_delay``: how long fitting takes. ``"bar"``, the default, is one bar: the model is fitted on what was known
    at the end of the row before its first prediction. ``"0s"`` assumes fitting takes no time."""

    causal = True

    def __init__(self, train, test, anchored: bool = True, fit_delay="bar"):
        self.train, self.test, self.anchored, self.fit_delay = train, test, bool(anchored), fit_delay
        self._train, self._test = _duration(train, "train="), _duration(test, "test=")
        if not self._train or not self._test:
            raise ValueError("train= and test= must be longer than nothing")
        self._delay = None if isinstance(fit_delay, str) and fit_delay == "bar" else _duration(fit_delay, "fit_delay=")

    def __repr__(self) -> str:
        return (f"PurgedWalkForward(train={self.train!r}, test={self.test!r}, anchored={self.anchored}, "
                f"fit_delay={self.fit_delay!r})")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        raise TypeError("how many windows there are depends on the data: use `.bind(ts)`")

    def _windows(self, frame: TrainingFrame):
        """``(start, end, first row's start)`` of each test window that has rows, in µs."""
        grid = np.unique(frame._start)
        if not len(grid):
            return
        s = grid[0] + self._train
        while s <= grid[-1]:
            a = int(np.searchsorted(grid, s))
            if grid[a] < s + self._test:
                yield s, s + self._test, float(grid[a])
            s += self._test

    def _known(self, v: _View, frame: TrainingFrame, s: float, first: float) -> tuple:
        """``(the training rows, how many were left out as not yet known)`` of the window from ``s``, whose first row
        starts at ``first``."""
        bar = frame._rows.bar
        rows = v.start < s
        if not self.anchored:
            rows &= v.start >= s - self._train
        known = v.t1 + (bar if self._delay is None else self._delay) <= frame._ready(first)
        return rows & known, int((rows & ~known).sum())

    def _folds(self, v: _View, frame: TrainingFrame):
        found = False
        for s, e, first in self._windows(frame):
            test = (v.start >= s) & (v.start < e)
            train, purged = self._known(v, frame, s, first)
            if test.any() and train.any():
                found = True
                yield {"train": np.flatnonzero(train), "test": np.flatnonzero(test), "purged": purged, "embargoed": 0}
        if not found:
            raise ValueError("no test window with rows to train on: the first training window covers the data, or no "
                             "label is known before the first test row")


def _auto_embargo(frame: TrainingFrame) -> float:
    if frame._lookback is None:
        frame._lookback = _Lookback(frame)
    back = frame._lookback
    if back.unbounded:
        who = "; ".join(f"`{f}` ({', '.join(ops)})" for f, ops in back.unbounded.items())
        warnings.warn(f"W0982: embargo=\"auto\" of `{frame.name}` can't tell how far back these features look: {who}. "
                      f"The embargo used is {_timedelta(back.us)}; pass embargo= to set it", WeirWarning,
                      stacklevel=_user_stacklevel())
    return back.us


def _overlapping(v: _View, train, test) -> np.ndarray:
    """Which rows of ``train`` have a span that meets that of a row of ``test`` other than themselves: the test
    spans that have started by the row's end, less those that had ended before its start."""
    begun = np.searchsorted(np.sort(v.t0[test]), v.t1[train], "right")
    over = np.searchsorted(np.sort(v.t1[test]), v.t0[train], "left")
    return begun > over


def _foreign(cv, v: _View, frame: TrainingFrame) -> list:
    """The folds of a splitter that isn't Weir's, checked against the labels' spans (W0981)."""
    folds, leaks = [], []
    for k, (train, test) in enumerate(cv.split(v.X, v.y, None)):
        train, test = (np.flatnonzero(a) if np.asarray(a).dtype == bool else np.asarray(a, dtype=np.int64)
                       for a in (train, test))
        n = int(_overlapping(v, train, test).sum())
        if n:
            leaks.append(f"{n:,} of {len(train):,} training rows in fold {k}")
        folds.append({"train": train, "test": test, "purged": 0, "embargoed": 0})
    if leaks:
        more = f" and in {len(leaks) - 3} more folds" if len(leaks) > 3 else ""
        warnings.warn(f"W0981: `{type(cv).__name__}` splits `{frame.name}` without reading when its labels are known: "
                      f"{', '.join(leaks[:3])}{more} have labels that overlap the test rows, so the model has seen "
                      "part of the answer. Use `weir.ml.PurgedKFold` or `PurgedWalkForward`", WeirWarning,
                      stacklevel=_user_stacklevel())
    return folds


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
METRICS = {"accuracy": lambda y, p: float(np.mean(y == p)),
           "mse": lambda y, p: float(np.mean((y - p) ** 2)),
           "mae": lambda y, p: float(np.mean(np.abs(y - p)))}


class CrossValidation:
    """The scores of :func:`cross_validate`. ``scores``: one row per fold, with its test rows' first and last
    timestamp, the rows trained on, tested, purged and embargoed, and the ``score``. ``mean``: the folds' mean score.
    ``causal``: whether every fold was trained on the past alone. K-fold isn't: it is for choosing models and
    settings, and no strategy could have earned its scores. ``predictions``: an :class:`OutOfFold`."""

    def __init__(self, scores, metric, causal, predictions):
        self.scores, self.metric, self.causal, self.predictions = scores, metric, causal, predictions

    @property
    def mean(self) -> float:
        return float(self.scores["score"].mean())

    def __repr__(self) -> str:
        how = "trained on the past alone" if self.causal else "trained on later data too: for choosing, not a backtest"
        return f"<CrossValidation: {self.metric} {self.mean:.4g} over {len(self.scores)} folds, {how}>"


class OutOfFold:
    """Cross-validation's predictions, to look at and to score, never to trade: no program takes them as an input
    (W0110). ``table``: one row per test row, with the prediction ``p``, the label ``y`` and the ``fold``."""

    def __init__(self, table):
        table.attrs[OUT_OF_FOLD] = True
        self.table = table

    def __len__(self) -> int:
        return len(self.table)

    def __repr__(self) -> str:
        return f"<OutOfFold: {len(self.table)} predictions, for judging a model, not for trading>"


def cross_validate(ts: TrainingFrame, fit, predict, *, cv, label: str, metric="accuracy") -> CrossValidation:
    """Fit and score a model on each fold of ``cv``.

    ``fit(X, y)`` gets a fold's training rows (a DataFrame and a Series) and returns a model; ``predict(model, X)``
    returns one value per test row. Scaling and everything else that learns from data belongs in ``fit``. ``label``
    names the column of ``ts.y`` to learn; every row where the features and that label are known is used. ``metric``:
    ``"accuracy"``, ``"mse"``, ``"mae"``, or a function ``(y_true, y_pred) -> float``.

    ``cv``: a :class:`PurgedKFold`, a :class:`PurgedWalkForward`, or any object with scikit-learn's ``split(X, y,
    groups)``. One that isn't Weir's doesn't read when the labels are known, so its folds are checked, and W0981 says
    how many of its training rows overlap the test rows."""
    if not isinstance(ts, TrainingFrame):
        raise TypeError(f"cross_validate takes a TrainingFrame (`training_set.frame(data)`), not {type(ts).__name__}")
    if not callable(metric) and metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(map(repr, METRICS))} or a function, not {metric!r}")
    score = metric if callable(metric) else METRICS[metric]
    v = ts._view(label)
    if isinstance(cv, BoundSplits):
        cv = cv.splitter
    folds = list(cv._folds(v, ts)) if isinstance(cv, _Splitter) else _foreign(cv, v, ts)
    import pandas as pd
    out, kept = [], []
    y = v.y.to_numpy()
    for k, f in enumerate(folds):
        train, test = f["train"], f["test"]
        if not len(train) or not len(test):
            raise ValueError(f"fold {k} has {len(train)} training and {len(test)} test rows: use fewer folds, a "
                             "shorter embargo or more data")
        model = fit(v.X.iloc[train], v.y.iloc[train])
        p = _predicted(predict(model, v.X.iloc[test]), len(test))
        kept.append(pd.DataFrame({"p": p, "y": y[test], "fold": k}, index=v.X.index[test]))
        when = ts._times(np.array([v.start[test].min(), v.start[test].max()]))
        out.append({"fold": k, "test_start": when[0], "test_end": when[1], "train_rows": len(train),
                    "test_rows": len(test), "purged": f["purged"], "embargoed": f["embargoed"],
                    "score": float(score(y[test], p))})
    causal = getattr(cv, "causal", False) if isinstance(cv, _Splitter) else False
    return CrossValidation(pd.DataFrame(out), metric if isinstance(metric, str) else getattr(metric, "__name__", "score"),
                           causal, OutOfFold(pd.concat(kept)))


def _predicted(p, n: int, several: bool = False) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    if p.shape[:1] != (n,) or p.ndim != 1 and not (several and p.ndim == 2 and p.shape[1]):
        raise ValueError(f"predict returned an array of shape {p.shape} for {n} rows: one value per row is needed"
                         f"{', or one row of values' if several else ''}")
    return p


# ---------------------------------------------------------------------------
# Predictions as an input (D10)
# ---------------------------------------------------------------------------
class Predictions:
    """Walk-forward predictions, from :func:`walk_forward_predict`, that a strategy reads as an event input::

        @strategy(...)
        def follow(t: Time, open: Price, high: Price, low: Price, close: Price,
                   pred: Events(p=Ratio, bar="1D")) -> Orders:
            return Orders(entry=where(pred.p > 0.01, 1.0, 0.0), exit=pred.p < 0.0)

        follow.backtest(data, pred=predictions.table)

    * ``table``: the event table. One row per row of the test windows whose features are known: ``instrument`` (a
      panel's), ``known_at``, the prediction ``p`` (``p0``, ``p1``, ... when the model gives several), the ``window``
      and ``trained_through``, when the last label its model was trained on was known.
    * ``windows``: one row per test window: its first and last row, ``ready_by`` (the end of its first row, when the model
      must exist), ``trained_through``, and the rows trained on and predicted.
    * ``models``: each window's model. The last one is the one to run live.

    Making one checks that every model was trained, ``fit_delay`` included, on labels known by its window's
    ``ready_by``, and that no prediction is known before it."""

    def __init__(self, table, windows, models=(), fit_delay="0s"):
        delay = _timedelta(_duration(fit_delay, "fit_delay="))
        late = windows[windows["trained_through"] + delay > windows["ready_by"]]
        if len(late):
            w = late.iloc[0]
            raise ValueError(f"window {w['window']}'s model was trained on labels known until {w['trained_through']}, but "
                             f"its first prediction is due by {w['ready_by']}: it could not have existed. Use "
                             "`PurgedWalkForward`, or leave a gap as long as the label's horizon")
        ready = table["window"].map(windows.set_index("window")["ready_by"])
        early = table[~(table["known_at"] >= ready)]
        if len(early):
            raise ValueError(f"a prediction of window {early['window'].iloc[0]} is stamped {early['known_at'].iloc[0]}, "
                             "before its window's first row has ended")
        through = table["window"].map(windows.set_index("window")["trained_through"])
        if not (table["trained_through"] == through).all():
            raise ValueError("the table's `trained_through` is not its window's")
        self.table, self.windows, self.models = table, windows, list(models)

    def __len__(self) -> int:
        return len(self.table)

    def __repr__(self) -> str:
        return f"<Predictions: {len(self.table)} rows in {len(self.windows)} windows, each model trained on the past alone>"


def walk_forward_predict(ts: TrainingFrame, fit, predict, *, cv, label: str, delay="0s") -> Predictions:
    """Fit a model per walk-forward window and predict its rows, as a live run would have: :class:`Predictions`, an
    event input for a strategy.

    ``fit(X, y)`` gets the window's training rows, those whose ``label`` was known in time (see
    :class:`PurgedWalkForward`), and returns a model; ``predict(model, X)`` gives one value per row, or one row of
    values. **Every** row of the window whose features are known is predicted, those whose label never came to be
    known included: leaving them out would tell the backtest that a delisting is coming.

    A prediction is known at the end of its row plus ``delay`` (how long the model takes). A strategy decides with it
    at that row's close, and its order fills at the next open.

    ``cv``: a :class:`PurgedWalkForward`, or another splitter whose folds train on the past, one bar before the first
    test row at the latest. One that leaks warns W0981 and is then refused."""
    import pandas as pd
    if not isinstance(ts, TrainingFrame):
        raise TypeError(f"walk_forward_predict takes a TrainingFrame (`training_set.frame(data)`), not "
                        f"{type(ts).__name__}")
    if isinstance(cv, BoundSplits):
        cv = cv.splitter
    if isinstance(cv, PurgedKFold):
        raise ValueError("PurgedKFold trains on data after its test rows, so no strategy could have had its predictions: "
                         "use PurgedWalkForward")
    late = _duration(delay, "delay=")
    v, bar = ts._view(label), ts._rows.bar
    start, end = ts._start[ts._warm], ts._end[ts._warm]
    plan = []  # (training rows of v, first row's start, the window's rows of X_all)
    if isinstance(cv, PurgedWalkForward):
        fit_delay = bar if cv._delay is None else cv._delay
        for s, e, first in cv._windows(ts):
            train, _ = cv._known(v, ts, s, first)
            plan.append((np.flatnonzero(train), first, np.flatnonzero((start >= s) & (start < e))))
    else:
        fit_delay = bar
        for f in _foreign(cv, v, ts):
            a, b = v.start[f["test"]].min(), v.start[f["test"]].max()
            plan.append((f["train"], float(a), np.flatnonzero((start >= a) & (start <= b))))
    names, rows, windows, models = None, [], [], []
    for train, first, test in plan:
        if not len(train) or not len(test):  # no model yet, or nothing to predict
            continue
        model = fit(v.X.iloc[train], v.y.iloc[train])
        p = _predicted(predict(model, ts.X_all.iloc[test]), len(test), several=True)
        got = ["p"] if p.ndim == 1 else [f"p{j}" for j in range(p.shape[1])]
        if names not in (None, got):
            raise ValueError(f"predict returned {len(got)} values per row, and {len(names)} in the window before")
        names, w = got, len(models)
        models.append(model)
        through = ts._times(np.array([v.t1[train].max()]))[0]
        rows.append(pd.DataFrame({
            **({} if ts._instruments is None else
               {"instrument": [ts._instruments[j] for j in ts._lane[ts._warm][test]]}),
            "known_at": ts._times(end[test] + late), **dict(zip(names, np.atleast_2d(p.T))), "window": w,
            "trained_through": through}))
        span = ts._times(np.array([start[test].min(), start[test].max(), ts._ready(first)]))
        windows.append({"window": w, "test_start": span[0], "test_end": span[1], "ready_by": span[2],
                        "trained_through": through, "train_rows": len(train), "rows": len(test)})
    if not rows:
        raise ValueError("no test window with rows to train on: the first training window covers the data, or no label "
                         "is known before the first test row")
    table = pd.concat(rows, ignore_index=True)
    # as in a live run's event log: these are times, not dates, even where every bar ends at midnight
    table[LOG_MARK] = table["known_at"]
    return Predictions(table, pd.DataFrame(windows), models, _timedelta(fit_delay))
