"""The snapshot a run goes on from after a restart (design 0034, §3.1 step 6 and §3.3), in two files:

    state.json       after every step: the engine's state (design 0006, D7), its instruments and the step's time
    state-day.json   once a day, with the day's first step: the orders and the open trades as the day began, and how far
                     trades.csv and fills.csv went, with their hashes

It only saves time: the journal is the record, and a snapshot that is missing, damaged, older than the journal or of
another version of Weir is not used. The whole journal is then run again, and gives the same bytes. So a snapshot is
replaced whole, by a rename, and never waited for on the disk; one that can't be written is left out.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
from dataclasses import dataclass

from .book import Book, PortfolioTrades, StrategyTrades
from .errors import DataError
from .journal import sha256
from .orders import PortfolioOrders, StrategyOrders

STEP, DAY = "state.json", "state-day.json"
VERSION = 2  # of these two files: 2 since design 0036, whose entries and trades have more to keep


class Unusable(Exception):
    """Why a snapshot can't be gone on from."""


def _kinds() -> dict:
    from ..portfolio import Episodes
    return {c.__name__: c for c in (StrategyOrders, StrategyTrades, PortfolioOrders, PortfolioTrades, Episodes)}


def _plain(x):
    """The book's own objects as JSON: floats exactly, tuples as tuples, the classes above by their fields."""
    if x is None or isinstance(x, (bool, str, float)):
        return x
    if isinstance(x, int) or hasattr(x, "__index__"):
        return int(x)
    if isinstance(x, tuple):
        return {"tuple": [_plain(v) for v in x]}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {"dict": [[_plain(k), _plain(v)] for k, v in x.items()]}
    name = type(x).__name__
    if _kinds().get(name) is not type(x):
        raise TypeError(f"a run's snapshot can't hold a {name}")
    return {"object": name, "fields": _plain(vars(x))}


def _object(x):
    if isinstance(x, list):
        return [_object(v) for v in x]
    if not isinstance(x, dict):
        return x
    if "tuple" in x:
        return tuple(_object(v) for v in x["tuple"])
    if "dict" in x:
        return {_object(k): _object(v) for k, v in x["dict"]}
    out = object.__new__(_kinds()[x["object"]])
    vars(out).update(_object(x["fields"]))
    return out


def _write(path: str, content: dict) -> None:
    from .. import __version__
    body = json.dumps({"state": VERSION, "weir": __version__, **content}, separators=(",", ":"))
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    tmp = path + ".tmp"
    with contextlib.suppress(OSError):  # on Windows, another program may have the file open. The one before is kept
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{digest}\n{body}\n")
        os.replace(tmp, path)


def check_bars(run_dir: str) -> None:
    """The bars journal must still begin as it did at the snapshot, which only names what was on disk before it. Without
    this, a bar edited in a day that isn't finished could pass: the strategy isn't given it again."""
    try:
        bars = _read(os.path.join(run_dir, STEP), any_version=True).get("bars")
    except Unusable:
        return
    if bars is not None:
        day, length, digest = bars
        path = os.path.join(run_dir, "bars", f"{day}.csv")
        if sha256(path, int(length)) != digest:
            raise DataError(f"{path} was changed after the run wrote it")


def _read(path: str, any_version=False) -> dict:
    from .. import __version__
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8", newline="\n") as f:
            digest, _, body = f.read().partition("\n")
    except FileNotFoundError:
        raise Unusable(f"there is no {name}") from None
    except (OSError, UnicodeDecodeError) as e:
        raise Unusable(f"{name} can't be read: {e}") from None
    if hashlib.sha256(body[:-1].encode("utf-8")).hexdigest() != digest or body[-1:] != "\n":
        raise Unusable(f"{name} is damaged")
    content = json.loads(body)
    if any_version:
        return content
    if content["state"] != VERSION:
        raise Unusable(f"{name} is in the format of another version of Weir")
    if content["weir"] != __version__:
        raise Unusable(f"{name} is of Weir {content['weir']}")
    return content


def day_start(book: Book, held: dict, trades: tuple, fills: tuple) -> dict:
    """``state-day.json``'s content but for its day: the book, a portfolio's units and the marks of ``trades.csv`` and
    ``fills.csv``, before the day's first step."""
    return {"orders": _plain(book._orders), "trades": _plain(book._trades), "held": _plain(held),
            "files": {"trades": list(trades), "fills": list(fills)}}


def write_day(run_dir: str, day: str, start: dict) -> None:
    _write(os.path.join(run_dir, DAY), {"day": day, **start})


def write_step(run_dir: str, t: int, live, single: bool, bars: tuple) -> None:
    """The live object after the step at ``t``. ``bars``: that day, and the length and hash of its bars then."""
    stream = live._stream.snapshot() if single else live.state_bytes()
    _write(os.path.join(run_dir, STEP), {
        "t": t, "instruments": None if single else live.instruments, "universe": None if single else live.universe,
        "bars": list(bars), "engine_state": base64.b64encode(stream).decode("ascii")})


@dataclass
class Snapshot:
    """A live object after the step at ``t``, and the book and a portfolio's units as ``day`` began, at or before it."""
    t: int
    live: object
    day: str
    book: Book
    held: dict


def read(run_dir: str, strategy, fingerprint: int, engine: str, single: bool,
         instrument: str | None = None) -> Snapshot:
    """The run's snapshot, ``instrument`` a single one's name, else None. Raises ``Unusable``, saying why."""
    from ..live import load_state
    from ..snapshot import SnapshotError
    step, day = _read(os.path.join(run_dir, STEP)), _read(os.path.join(run_dir, DAY))
    for name, (length, digest) in day["files"].items():
        if sha256(os.path.join(run_dir, f"{name}.csv"), int(length)) != digest:
            raise Unusable(f"{name}.csv was changed since {day['day']} began")
    try:
        panel = {"instrument": instrument} if single else {
            "universe": step["universe"], "instruments": step["instruments"], "t": step["t"]}
        live = load_state(strategy, base64.b64decode(step["engine_state"]), engine=engine, **panel)
    except SnapshotError as e:
        raise Unusable(f"{STEP} was refused: {e}") from None
    book = Book(strategy, fingerprint)
    book._orders, book._trades = _object(day["orders"]), _object(day["trades"])
    return Snapshot(step["t"], live, day["day"], book, _object(day["held"]))
