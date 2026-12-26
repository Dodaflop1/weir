"""Panels whose index is the wrong way round: (instrument, time) instead of (time, instrument).

With names for the instruments such a panel only failed, with "could not convert string to float: 'A'". With whole
numbers, such as CRSP's PERMNO, it ran: the ids were read as times and the dates as instruments. ``check`` looks at the
two levels and says what they are:

- **refused** when they can only be the wrong way round: dates in the second level, and in the first something that
  is no time at all, or whole numbers with evidence against them (the levels' names, or times of day in the second);
- **W0984**, a warning, when the first level's whole numbers could also count the bars, and the dates name the
  instruments, such as futures by expiry;
- nothing when the first level holds dates, or whole numbers of microseconds since 1970, or the second holds no dates.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import re

import numpy as np

CODE = "W0984"

# whole microseconds since 1970, from March 1973 on: too large for an id, a count of bars or another unit
_MICROSECONDS = (1e14, 1e17)
_TEXT_DATE = re.compile(r"\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})"
                        r"([T ]\s*\d{1,2}:\d{2}.*)?\s*$")
_EXPIRY = r"expir|exdate|matur|deliver|settle|last_?trad|notice|contract"
_EXPIRY_NAME = re.compile(_EXPIRY)
_ID_NAME = re.compile(_EXPIRY + r"|instrument|symbol|ticker|perm(no|co)|gvkey|cusip|isin|sedol|figi|asset|stock"
                      r"|securit|company|coin|(^|[^a-z])(id|name|code|pair|market|sid)$|[a-z]_?id$")
_TIME_NAME = re.compile(r"date|time|stamp|dt$|(^|[^a-z])(t|ts|day|week|month|quarter|bar|tick|step|period|row|count|seq"
                        r"|i|n|idx|index)$")
_MANY_TIMES_OF_DAY = 5  # contracts expire at a few fixed times of day; bars within a day come at many


def _role(name) -> str | None:
    """``"id"``, ``"time"`` or None: what a level's name says it holds."""
    if not isinstance(name, str):
        return None
    name = name.lower()
    return "id" if _ID_NAME.search(name) else "time" if _TIME_NAME.search(name) else None


def _numbers(values) -> np.ndarray | None:
    """Values that are numbers, or text of numbers, as Weir reads them for times; else None."""
    values = np.asarray(values)
    if values.dtype.kind in "iuf":
        return values.astype(np.float64)
    if values.dtype.kind not in "OUST" or any(isinstance(v, (bool, np.bool_)) for v in values[:1]):
        return None
    try:
        return np.array([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _day_numbers(x: np.ndarray) -> bool:
    """Whether every number reads as a date written like 20240102, over at least two dates."""
    if len(x) < 2 or not np.all((x >= 19000101) & (x <= 21001231) & (x == np.floor(x))):
        return False
    n = x.astype(np.int64)
    text = np.char.add(np.char.add(np.char.add(np.char.add((n // 10000).astype(str), "-"),
                       np.char.zfill((n // 100 % 100).astype(str), 2)), "-"), np.char.zfill((n % 100).astype(str), 2))
    try:
        text.astype("datetime64[D]")
    except ValueError:
        return False
    return True


class _Level:
    """One level's distinct values that some row uses, and what they are: ``kind`` is ``"dates"`` (datetimes, dates,
    periods), ``"text"`` (dates as text), ``"days"`` (numbers such as 20240102), ``"us"`` (whole microseconds since
    1970), ``"numbers"`` or None."""

    def __init__(self, values, name):
        import pandas as pd
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = pd.Index(np.asarray(values))
        self.values, self.role, self.name = values, _role(name), name
        self.numbers = None
        self.kind = self._kind(pd)

    def _kind(self, pd):
        v = self.values
        if not len(v):
            return None
        if isinstance(v, (pd.DatetimeIndex, pd.PeriodIndex)):
            return "dates"
        first = v[0]
        if isinstance(first, (_dt.date, np.datetime64, pd.Period)):  # a Timestamp and a datetime are dates
            return "dates" if all(isinstance(x, (_dt.date, np.datetime64, pd.Period)) for x in v) else None
        if isinstance(first, str) and _TEXT_DATE.match(first):
            return "text" if all(isinstance(x, str) and _TEXT_DATE.match(x) for x in v) else None
        x = self.numbers = _numbers(v)
        if x is None or not np.isfinite(x).all():
            return None
        if _day_numbers(x):
            return "days"
        return "us" if np.all((np.abs(x) >= _MICROSECONDS[0]) & (np.abs(x) < _MICROSECONDS[1])) else "numbers"

    def times_of_day(self) -> int:
        """How many different times of day the level's datetimes have."""
        import pandas as pd
        if self.kind != "dates":
            return 0
        try:
            at = pd.DatetimeIndex(self.values)
        except (TypeError, ValueError):  # periods, or time zones that differ
            return 0
        return len(np.unique((at - at.normalize()).asi8))

    def span(self) -> str:
        """The level's values in a few words: the lowest and the highest, or an example."""
        v = self.values
        if self.kind is not None and len(v) > 1:
            try:
                low, high = (min(v), max(v)) if self.numbers is None else (
                    v[int(np.argmin(self.numbers))], v[int(np.argmax(self.numbers))])
                return " to ".join(re.sub(r" 00:00:00([+-]\d\d:\d\d)?$", "", str(x)) for x in (low, high))
            except TypeError:  # dates beside times, or beside times with a zone
                pass
        return repr(v[0]) if isinstance(v[0], str) or self.kind is None else str(v[0])

    def dates(self, values):
        """``values``, of this level, as timestamps, as ``convert`` says to."""
        import pandas as pd
        if self.kind in ("us", "numbers") or isinstance(values, pd.DatetimeIndex):
            return values
        if isinstance(self.values, pd.PeriodIndex) or isinstance(self.values[0], pd.Period):
            return pd.PeriodIndex(values).to_timestamp()
        if self.kind == "days":
            return pd.to_datetime(pd.Index(np.asarray(values)).astype("int64").astype(str), format="%Y%m%d")
        return pd.DatetimeIndex(pd.to_datetime(values))

    def convert(self) -> str:
        """How to make datetimes of the level's values, as code on ``{0}``, or "" if they are."""
        import pandas as pd
        if isinstance(self.values, pd.DatetimeIndex):
            return ""
        if isinstance(self.values, pd.PeriodIndex) or isinstance(self.values[0], pd.Period):
            return "pd.PeriodIndex({0}).to_timestamp()"
        if self.kind == "days":
            whole = '.astype("int64")' if getattr(self.values.dtype, "kind", "O") == "f" else ""
            return "pd.to_datetime({0}" + whole + '.astype(str), format="%Y%m%d")'
        if self.kind == "us":
            return ""
        return "" if self.kind == "dates" and isinstance(self.values[0], (_dt.datetime, np.datetime64)) else \
            "pd.to_datetime({0})"


class Order:
    """What ``check`` found: ``sure`` (refuse) or not (warn), and the text of each."""

    def __init__(self, first: _Level, second: _Level, sure: bool, wide: bool):
        self.first, self.second, self.sure, self.wide = first, second, sure, wide

    def _swap(self, name: str) -> str:
        call = self.second.convert()
        if self.wide:
            how = f"`{name} = {name}.T`"
            return how + (f", and convert its index with `{name}.index = {call.format(name + '.index')}`" if call
                          else "")
        how = f"`{name} = {name}.swaplevel().sort_index()`"
        if not call:
            return how
        level = f"{name}.index.levels[1]"
        return (f"`{name}.index = {name}.index.set_levels({call.format(level)}, level=1)`, which makes the dates "
                f"timestamps, then {how}")

    def _levels(self) -> tuple:
        return ("its index", "its columns") if self.wide else ("its first level", "its second")

    def error(self, what: str, name: str = "data") -> str:
        a, b = self._levels()
        order, right = (("instruments by times", "times by instruments") if self.wide else
                        ("(instrument, time)", "(time, instrument)"))
        return (f"{what} is indexed the wrong way round, {order}: {a} holds {self.first.span()}, and {b} the dates "
                f"{self.second.span()}. Weir reads {right}. Swap them: {self._swap(name)}")

    def finding(self, what: str, name: str = "data") -> tuple:
        """``(summary, advice)`` of W0984."""
        a, b = self._levels()
        if self.sure:
            return (f"{what} is indexed the wrong way round: {a} holds {self.first.span()}, and {b} the dates "
                    f"{self.second.span()}", f"A backtest refuses it, because Weir reads the time first. Swap them: "
                    f"{self._swap(name)}")
        dates = "the dates" if self.second.kind in ("dates", "text", "days") else "what look like times,"
        return (f"{what} may be indexed the wrong way round: Weir reads {a} as the times, but it holds "
                f"{self.first.span()}, and {b} as the instruments, but it holds {dates} {self.second.span()}"), (
                f"If so, the results are wrong. Swap them: {self._swap(name)}. If the first really are times and the "
                "dates name the instruments, such as futures by expiry, silence this code")


def levels(index, columns=None) -> Order | None:
    """What is wrong with the order of a two-level ``index``, or None. With ``columns``, of a wide frame: ``index`` is
    its rows and ``columns`` its columns."""
    import pandas as pd
    wide = columns is not None
    pair = (index, columns) if wide else (index.levels[0], index.levels[1])
    names = (index.name, columns.name) if wide else tuple(index.names)
    if isinstance(pair[0], pd.DatetimeIndex) and not (_role(names[0]) == "id" and _role(names[1]) == "time"):
        return None  # the usual panel, without looking at its values
    if not len(pair[1]) or _Level(pair[1][:1], None).kind is None:
        return None
    if not wide:  # a level can hold values that no row has, after a selection
        pair = tuple(lv[np.unique(c[c >= 0])] for lv, c in zip(index.levels, index.codes))
    second = _Level(pair[1], names[1])
    if second.kind is None:
        return None
    first = _Level(pair[0], names[0])
    if not len(first.values):
        return None
    named = first.role == "id" and second.role == "time"
    if second.kind == "numbers":  # no dates to see: only the names can say so
        return Order(first, second, False, wide) if named and first.kind == "numbers" else None
    if first.kind in ("dates", "text", "days", "us"):
        return Order(first, second, False, wide) if named else None
    if first.numbers is None:  # names: they were never read as times
        return Order(first, second, True, wide)
    if first.role != "time" and (second.role == "time" or first.role == "id" and second.role is None):
        return Order(first, second, True, wide)
    if second.times_of_day() >= _MANY_TIMES_OF_DAY:
        return Order(first, second, True, wide)
    if first.role == "time" and isinstance(second.name, str) and _EXPIRY_NAME.search(second.name.lower()):
        return None  # the names say that the dates are the contracts
    return Order(first, second, False, wide)


def refuse(index, what: str = "the panel", name: str = "data", columns=None) -> Order | None:
    """Raise if the index can only be the wrong way round; else what ``levels`` found, to warn of, or None."""
    order = levels(index, columns)
    if order is not None and order.sure:
        raise ValueError(order.error(what, name))
    return order
