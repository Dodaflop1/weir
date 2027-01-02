"""Panels whose index is the wrong way round: (instrument, time) instead of (time, instrument).

With names for the instruments such a panel only failed, with "could not convert string to float: 'A'". With whole
numbers, such as CRSP's PERMNO, it ran: the ids were read as times and the dates as instruments. ``levels`` says which
of three it is:

- **refused**: the first level can't be times and the second holds dates; or the names of both levels say
  (instrument, time), such as ``permno`` and ``date``, and the values agree;
- **W0984**, a warning: whole numbers beside dates, and the names don't say which is which, or say what the values
  don't bear out;
- **nothing**: everything else. A first level named as a time or a count of bars, or a second one named as an
  instrument, an expiry or a contract month, is taken at its word.

The names and the levels' types settle nearly every panel; the values are read only for a panel that is suspect.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import re
import warnings

import numpy as np

CODE = "W0984"

_EXPIRY = r"expir|exdate|matur|deliver|contract"
_IDS = (r"instrument|symbol|ticker|perm(no|co)|gvkey|cusip|isin|sedol|figi|asset|stock|securit|company|firm|"
        r"issuer|coin|(^|[^a-z])(id|name|code|pair|market|ric)$|[a-z]_?id$")
_TIMES = (r"date|time|stamp|year|month|session|period|quarter|yyyymm|dt$|"
          r"(^|[^a-z])(t|ts|day|week|hour|minute|second|ym|eom)$")
_COUNTS = (r"(^|[^a-z])(bar|tick|step|row|count|seq|day|week|hour|minute|second)s?"
           r"_?(id|no|nr|num|number|index|idx|count)?$|(^|[^a-z])(i|n)$")
_INSTRUMENT = re.compile(f"{_EXPIRY}|{_IDS}")
_TIME = re.compile(_TIMES)
_TIME_OR_COUNT = re.compile(f"{_TIMES}|{_COUNTS}")
_MONTH = re.compile(r"month")

# whole microseconds since 1970, from March 1973 on: too large for an id or a count of bars
_MICROSECONDS = (1e14, 1e17)
# whole numbers that are dates: the kind, how they are written, and their range
_WRITTEN = (("days", "%Y%m%d", 19000101, 21001231), ("months", "%Y%m", 190001, 210012), ("years", "%Y", 1900, 2100))
_DATES = (_dt.date, np.datetime64)  # a datetime and a pandas Timestamp are dates too
_SLASHED = re.compile(r"\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}(?!\d)")  # the day or the month first
_OFFSET = re.compile(r"\d([+-]\d\d:?\d\d|Z)\s*$")


def _says(name, pattern) -> bool:
    return isinstance(name, str) and pattern.search(name.lower()) is not None


def _numbers(values):
    """Values that are numbers, or text of numbers, as Weir reads them for times; else None."""
    values = np.asarray(values)
    if values.dtype.kind in "biufm":
        return values.astype(np.float64)
    try:
        return np.array([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _written(x) -> str | None:
    """``"days"``, ``"months"`` or ``"years"`` if every number is a date written so, such as 20240102."""
    for kind, how, low, high in _WRITTEN:
        if len(x) and np.all((x >= low) & (x <= high) & (x == np.floor(x))):
            try:
                for v in np.unique(x):
                    _dt.datetime.strptime(str(int(v)), how)
            except ValueError:
                return None
            return kind
    return None


def _text_date(v) -> bool:
    """Whether a text is a date in any way pandas reads one, such as 02JAN2024 or 01/02/24."""
    import pandas as pd
    if not isinstance(v, str) or len(v) < 6 or sum(c.isdigit() for c in v) < 3:  # not a ticker, such as T5
        return False
    try:
        return not pd.isna(pd.Timestamp(v))
    except (ValueError, TypeError, OverflowError):
        return False


def _kind(values) -> str | None:
    """What a level's values are: ``"dates"`` (datetimes, dates, periods), ``"text"`` (dates as text), ``"days"``,
    ``"months"`` or ``"years"`` (dates as whole numbers), ``"us"`` (microseconds since 1970), ``"numbers"`` or None."""
    import pandas as pd
    if isinstance(values, (pd.DatetimeIndex, pd.PeriodIndex)):
        return "dates"
    if not len(values):
        return None
    if isinstance(values[0], (*_DATES, pd.Period)):
        return "dates" if all(isinstance(v, (*_DATES, pd.Period)) for v in values) else None
    x = _numbers(values)
    if x is None:
        return "text" if _text_date(values[0]) and _text_date(values[-1]) else None
    if values.dtype.kind == "m":  # a time since the start
        return "us"
    return _written(x) or ("us" if np.all((np.abs(x) >= _MICROSECONDS[0]) & (np.abs(x) < _MICROSECONDS[1])) else
                           "numbers")


def _span(values, kind) -> str:
    """A level's values in a few words: the lowest and the highest, or an example."""
    if kind not in (None, "text") and len(values) > 1:
        try:
            low, high = min(values), max(values)
        except TypeError:  # dates beside times, or beside times with a zone
            pass
        else:
            return " to ".join(re.sub(r" 00:00:00([+-]\d\d:\d\d)?$", "", str(v)) for v in (low, high))
    return repr(values[0]) if isinstance(values[0], str) else str(values[0])


class Order:
    """What ``levels`` found: ``sure`` (refuse) or not (warn), and the text of each."""

    def __init__(self, first, second, kinds: tuple, sure: bool, wide: bool):
        self.first, self.second, self.kinds, self.sure, self.wide = first, second, kinds, sure, wide

    def _how(self) -> tuple | None:
        """How to make timestamps of the second level: ``(code on {0}, a function that does it)``, or None."""
        import pandas as pd
        kind, values = self.kinds[1], self.second
        if kind == "dates" and isinstance(values[0], pd.Period):
            return "pd.PeriodIndex({0}).to_timestamp()", lambda v: pd.PeriodIndex(v).to_timestamp()
        if kind in ("dates", "text"):
            if kind == "dates" and all(isinstance(v, (_dt.datetime, np.datetime64)) for v in values[:1]):
                offsets = getattr(values[0], "tzinfo", None) is not None and not isinstance(values, pd.DatetimeIndex)
                if not offsets:
                    return None
            else:
                offsets = kind == "text" and any(_OFFSET.search(v) for v in values)
            if offsets:  # they can change within the data, when the clocks do
                return "pd.to_datetime({0}, utc=True)", lambda v: pd.to_datetime(v, utc=True)
            return "pd.to_datetime({0})", pd.to_datetime
        how = next((how for k, how, _, _ in _WRITTEN if k == kind), None)
        if how is None:
            return None
        whole = "" if values.dtype.kind in "iu" else '.astype("int64")'
        return (f'pd.to_datetime({{0}}{whole}.astype(str), format="{how}")',
                lambda v: pd.to_datetime(pd.Index(v).astype("int64").astype(str), format=how))

    def timestamps(self, values):
        """``values``, of the second level, as timestamps."""
        how = self._how()
        return values if how is None else how[1](values)

    def _text(self, how: tuple) -> tuple:
        """The call that reads dates written as text, and what to say of it if it can't be known to be right."""
        slashed = [_SLASHED.match(v) for v in self.second]
        if all(slashed) and not any(int(m[2]) > 12 for m in slashed):
            return how[0][:-1] + ", dayfirst=True)", " (or `dayfirst=False` if the month comes first)"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                how[1](self.second)
        except (ValueError, TypeError):
            return how[0], ' (add the `format=` they are written in, such as `format="ISO8601"`)'
        return how[0], ""

    def _swap(self, name: str) -> str:
        how = self._how()
        call, note = ("", "") if how is None else (how[0], "") if self.kinds[1] != "text" else self._text(how)
        if self.wide:
            then = f", then `{name}.index = {call.format(name + '.index')}`{note}, which makes the dates timestamps"
            return f"`{name} = {name}.T`" + (then if call else "")
        swap = f"`{name} = {name}.swaplevel().sort_index()`"
        if not call:
            return swap
        level = call.format(f"{name}.index.levels[1]")
        return (f"`{name}.index = {name}.index.set_levels({level}, level=1)`{note}, which makes the dates timestamps, "
                f"then {swap}")

    def _holds(self) -> str:
        first, second = ("its rows", "its columns") if self.wide else ("the first level", "the second")
        return (f"{first} holds {_span(self.first, self.kinds[0])}, and {second} {_span(self.second, self.kinds[1])}"
                .replace("rows holds", "rows are"))

    def error(self, what: str, name: str) -> str:
        return (f"{what} is indexed by instrument, then time: {self._holds()}. Weir reads the time first. Swap them: "
                f"{self._swap(name)}")

    def finding(self, what: str, name: str) -> tuple:
        """``(summary, advice)`` of W0984."""
        if self.sure:
            return (f"{what} is indexed by instrument, then time: {self._holds()}",
                    f"A backtest refuses it. Swap them: {self._swap(name)}")
        named = f'`{name}.index.name = "t"`' if self.wide else f'`{name}.index.names = ["t", "expiry"]`'
        return (f"{what} may be indexed by instrument, then time: {self._holds()}", (
            "Weir reads the time first, so the results are then wrong. Swap them: "
            f"{self._swap(name)}. If the first are the times, and the second name the instruments, say so with "
            f"{named}"))


def levels(index, columns=None) -> Order | None:
    """What is wrong with the order of a two-level ``index``, or None. With ``columns``, of a wide frame: ``index`` is
    its rows and ``columns`` its columns."""
    import pandas as pd
    wide = columns is not None
    names = (index.name, columns.name) if wide else tuple(index.names)
    pair = (index, columns) if wide else (index.levels[0], index.levels[1])
    if not len(pair[0]) or not len(pair[1]):
        return None
    counted = _says(names[0], _TIME_OR_COUNT)
    instrument = not counted and _says(names[0], _INSTRUMENT)
    second = _says(names[1], _INSTRUMENT) or (_says(names[1], _MONTH) and not instrument)
    named = instrument and not second and _says(names[1], _TIME)
    timely = isinstance(pair[0], (pd.DatetimeIndex, pd.PeriodIndex))
    if not named and (timely or ((counted or second) and _numbers(pair[0][:1]) is not None)):
        return None  # the first level's type says it is right, or the names do
    if not named and _kind(pair[1][:1]) not in ("dates", "text", "days", "us"):
        return None
    if not wide:  # a level can hold values that no row has, after a selection
        pair = tuple(lv[np.unique(c[c >= 0])] for lv, c in zip(index.levels, index.codes))
        if not len(pair[0]) or not len(pair[1]):
            return None
    pair = tuple(pd.Index(np.asarray(v)) if isinstance(v.dtype, pd.CategoricalDtype) else v for v in pair)
    kinds = tuple(map(_kind, pair))
    dated = kinds[1] in ("dates", "text", "days", "us") or (named and kinds[1] in ("months", "years"))
    if kinds[0] is None:  # never read as times
        return Order(*pair, kinds, True, wide) if dated or named else None
    if named:
        if kinds[0] in ("dates", "text", "days", "us"):  # these are times
            return Order(*pair, kinds, False, wide) if dated else None
        return Order(*pair, kinds, dated and not _counts(pair[0]), wide)
    if counted or second or kinds[0] in ("dates", "text", "days", "us") or not dated:
        return None
    return Order(*pair, kinds, False, wide)


def may_be(names, second) -> bool:
    """Whether ``levels`` can find anything in a panel whose first level isn't dates, from the levels' ``names`` and
    one value of the second: if not, the values needn't be kept to ask it."""
    import pandas as pd
    return (_says(names[0], _INSTRUMENT) and _says(names[1], _TIME)
            or _kind(pd.Index(second)) in ("dates", "text", "days", "us"))


def _counts(values) -> bool:
    """Whether numbers are 0, 1, 2, ... or 1, 2, 3, ...: a count of bars as well as ids."""
    x = _numbers(values)
    return x.min() in (0.0, 1.0) and x.max() - x.min() == len(x) - 1


def refuse(index, what: str = "the panel", name: str = "data", columns=None) -> Order | None:
    """Raise if the index is surely the wrong way round; else what ``levels`` found, to warn of, or None."""
    order = levels(index, columns)
    if order is not None and order.sure:
        raise ValueError(order.error(what, name))
    return order
