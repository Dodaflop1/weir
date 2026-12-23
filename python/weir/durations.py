"""The one parser for every argument that takes a duration (design 0042, D14).

A duration is one or more ``<number><unit>`` parts, with no spaces (``"5min"``, ``"1.5h"``, ``"1h30min"``, ``"1D"``,
``"1W"``; units us, ms, s, min, h, d and w, in either case), a ``timedelta`` (pandas' ``Timedelta`` is one), or a
constant built with ``minutes(5)`` and its siblings. It must be a whole number of microseconds, and is worked out
exactly: a value is never rounded to fit.

Everything else is refused, and the refusal names what to write instead. ``timeframe()``'s ``"1D"``, ``"1W"`` and
``"month"`` are calendar periods, which it reads before it asks for a duration.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import datetime as _dt
import re
from fractions import Fraction

import numpy as np

US = {"us": 1, "ms": 1_000, "s": 1_000_000, "min": 60_000_000, "h": 3_600_000_000, "d": 86_400_000_000,
      "w": 604_800_000_000}
MAX_US = 1 << 53  # the engines read durations as whole µs below 2^53 (design 0022 §5.2)
UNITS = "us, ms, s, min, h, d and w"
EXAMPLES = '`"5min"`, `"30s"`, `"250ms"`, `"1h30min"`, `"1D"`'

_PART = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)([A-Za-z]+)")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+")
_CLOCK = re.compile(r"([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?")
# Spellings that are refused, for the hint only: what each one would be written as.
_WORDS = {"us": "us", "µs": "us", "μs": "us", "usec": "us", "usecs": "us", "micro": "us", "micros": "us",
          "microsecond": "us", "microseconds": "us", "ms": "ms", "msec": "ms", "msecs": "ms", "milli": "ms",
          "millis": "ms", "millisecond": "ms", "milliseconds": "ms", "s": "s", "sec": "s", "secs": "s", "second": "s",
          "seconds": "s", "min": "min", "mins": "min", "minute": "min", "minutes": "min", "h": "h", "hr": "h",
          "hrs": "h", "hour": "h", "hours": "h", "d": "D", "day": "D", "days": "D", "w": "W", "week": "W",
          "weeks": "W"}
_LOOSE = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*([A-Za-zµμ]+)\s*")


class DurationError(ValueError):
    """Why a value is not a duration. ``kind``: ``"form"`` (a string of another form), ``"type"`` (not a string or a
    timedelta), ``"range"`` (not a whole number of microseconds, or too short) or ``"long"`` (2^53 µs or more).
    ``hint`` names what to write instead; ``us`` is the exact length, when there is one."""

    def __init__(self, kind: str, hint: str, us=None):
        super().__init__(hint)
        self.kind, self.hint, self.us = kind, hint, us


def is_duration(x) -> bool:
    """Whether ``x`` is meant as a duration rather than a count: a string, a timedelta or a ``minutes(5)`` constant.
    numpy's ``timedelta64`` counts too, so that it is refused and never read as a number: numpy calls it an integer,
    and its value is in whatever unit it carries. So does a pandas offset, whose refusal names what to write."""
    from .expr import Expr
    if isinstance(x, Expr):
        return x.ty.kind == "num" and x.ty.has_time
    return isinstance(x, (str, _dt.timedelta, np.timedelta64)) or _is_offset(x)


def _is_offset(x) -> bool:
    """A pandas ``DateOffset``, without importing pandas."""
    return hasattr(type(x), "rule_code")


def parse(x, *, zero: bool = False, number: str = "us") -> int:
    """``x`` in whole microseconds, at least 1 (0 with ``zero=True``) and below 2^53, or a :class:`DurationError`.
    ``number`` is the unit a bare number used to have in this argument, for the hint."""
    from .expr import Expr
    if isinstance(x, str):
        us = _text(x)
    elif isinstance(x, _dt.timedelta):
        us = _timedelta(x)
    elif isinstance(x, Expr):
        us = _constant(x)
    else:
        raise DurationError("type", _type_hint(x, number))
    if us != int(us):
        raise DurationError("range", "a duration is a whole number of microseconds", us)
    if us < (0 if zero else 1):
        raise DurationError("range", "a duration can't be negative" if zero else
                            "a duration is at least 1 microsecond", us)
    if us >= MAX_US:
        raise DurationError("long", "durations must be under 2^53 microseconds (about 285 years)", us)
    return int(us)


def _text(s: str) -> Fraction:
    total, at = Fraction(0), 0
    while at < len(s) or not at:
        m = _PART.match(s, at)
        unit = US.get(m.group(2).lower()) if m else None
        if unit is None or len(m.group(1)) > 40:  # 40 digits: far past the longest duration, to the last µs
            raise DurationError("form", _text_hint(s))
        total += Fraction(m.group(1)) * unit
        at = m.end()
    if "." in s and MAX_US // 2 <= total < MAX_US:
        # 0.8 read these through a float, whose last bit is a µs up here: never the same text, another length
        raise DurationError("form", f"a fraction this long isn't kept to the microsecond: write `\"{int(total)}us\"`"
                            if total == int(total) else "a duration is a whole number of microseconds")
    return total


def _timedelta(x) -> Fraction:
    # whole numbers, not a division; pandas' Timedelta keeps its nanoseconds apart
    us = (x.days * 86_400 + x.seconds) * 1_000_000 + x.microseconds
    return us + Fraction(int(getattr(x, "nanoseconds", 0)), 1_000)


def _constant(x):
    from .expr import _fold
    from .units import Duration
    if x.ty != Duration:
        raise DurationError("type", f"write e.g. {EXAMPLES} or `minutes(5)`")
    us = _fold(x)
    if us is None:
        raise DurationError("type", "a duration is fixed at compile time: a constant, not a series")
    if us != us or us in (float("inf"), float("-inf")):
        raise DurationError("range", "a duration is a whole number of microseconds")
    return Fraction(us)


def _write(text: str) -> str:
    return f'write `"{text}"`'


def _text_hint(s: str) -> str:
    """What to write instead of the refused string ``s``: its own form when it can only mean one length."""
    t = s.strip()
    if _NUMBER.fullmatch(t):
        return f'a number needs a unit: write e.g. `"{t}s"` or `"{t}min"`'
    if t.lower() in US:
        return _write("1" + _WORDS[t.lower()])
    c = _CLOCK.fullmatch(t)
    if c and c.group(3) is not None:
        parts = "".join(f"{int(n)}{u}" for n, u in zip(c.groups(), ("h", "min", "s")) if int(n))
        return _write(parts or "0s")
    if c:
        return f'`"{t}"` is a time of day: a duration is e.g. {EXAMPLES}'
    t = t[1:].lstrip() if t.startswith("+") else t
    parts, at = [], 0
    while at < len(t):
        m = _LOOSE.match(t, at)
        if not m:
            parts = []
            break
        if m.group(2).lower() == "m":
            return f'`"{m.group(2)}"` could be minutes or months: ' + _write(f"{m.group(1)}min") + " for minutes"
        unit = _WORDS.get(m.group(2).lower())
        if unit is None or len(m.group(1)) > 40:
            parts = []
            break
        parts.append(m.group(1) + unit)
        at = m.end()
    return _write("".join(parts)) if parts else f"write e.g. {EXAMPLES} (units: {UNITS})"


def _type_hint(x, number: str) -> str:
    if isinstance(x, np.timedelta64) or _is_offset(x):
        return "write `pd.Timedelta(...)` of it, or e.g. " + EXAMPLES
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        text = np.format_float_positional(x, trim="-") if isinstance(x, (float, np.floating)) else str(int(x))
        if _NUMBER.fullmatch(text) and len(text) <= 20:
            us = Fraction(text) * US[number]
            if us == int(us) and (us > 0 or number == "s"):  # what is suggested is accepted ("0s" as a deadline)
                return f"a bare number has no unit: {_write(text + number)}"
        return f"a bare number has no unit: write e.g. {EXAMPLES}"
    return f"write e.g. {EXAMPLES}, or a `timedelta`"
