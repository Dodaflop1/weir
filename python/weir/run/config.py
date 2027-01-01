"""A run's settings from a file: ``weir run --config FILE`` (design 0034, §4.1).

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import codecs
import os
import tomllib

TEXT, NAMES, FLAG = "text in quotes", 'a list of names, such as ["EUR_USD", "GBP_USD"]', "true or false"
NUMBER = "a number"
# (table, name) -> (the setting it gives, what it must be). Table "" is the file's top
SETTINGS = {
    ("", "strategy"): ("strategy", TEXT), ("", "run"): ("run", TEXT), ("", "bar"): ("bar", TEXT),
    ("", "calendar"): ("calendar", TEXT), ("", "universe"): ("universe", NAMES),
    ("", "instrument"): ("instrument", TEXT), ("", "engine"): ("engine", TEXT),
    ("", "clock_tolerance"): ("clock_tolerance", TEXT), ("", "until_end"): ("until_end", FLAG),
    ("bars", "source"): ("source", TEXT), ("bars", "path"): ("bars", TEXT), ("bars", "format"): ("format", TEXT),
    ("bars", "time"): ("time", TEXT), ("bars", "tz"): ("tz", TEXT),
    ("broker", "name"): ("broker", TEXT),
    ("assembler", "deadline"): ("deadline", TEXT),
    ("limits", "max_order"): ("max_order", NUMBER), ("limits", "max_order_notional"): ("max_order_notional", NUMBER),
    ("limits", "max_loss"): ("max_loss", NUMBER), ("limits", "max_session_loss"): ("max_session_loss", NUMBER),
    ("limits", "dead_man"): ("dead_man", TEXT),
    ("warmup", "path"): ("warmup", TEXT),
}
LATER = {  # what design 0034 has a name for and isn't built: refused, never ignored
    ("", "send_cutoff"): "it is for real brokers",
    ("broker", "endpoint"): "there is no real broker yet", ("warmup", "history"): "a file has no history to ask for: "
    "give the earlier bars as `path`",
}


def read(path: str) -> dict:
    """The settings in the file, by the name ``weir run`` has for each. Paths are made relative to the file. Raises
    ``ValueError`` for a name it doesn't know, a value of another kind and a setting that isn't built yet."""
    try:
        with open(path, "rb") as f:
            tables = tomllib.loads(f.read().removeprefix(codecs.BOM_UTF8).decode("utf-8"))  # Notepad may add one
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} isn't valid TOML: {e}") from None
    if "program" in tables and "fingerprint" in tables["program"]:
        raise ValueError(f"{path} is the record of a run, not settings for one: "
                         f"`weir run {os.path.dirname(path) or '.'}` continues that run")
    known = {t for t, _ in SETTINGS if t} | {t for t, name in LATER if name is None}
    out = {}
    for name, value in tables.items():
        if name in known and not isinstance(value, dict):
            raise ValueError(f"{path}: `{name}` is a table: write `[{name}]` on a line of its own")
        for key, table, v in ([(k, name, v) for k, v in value.items()] if name in known else [(name, "", value)]):
            where = f"`{key}`" + (f" in [{table}]" if table else "")
            later = LATER.get((table, key)) or LATER.get((table, None))
            if later is not None:
                raise ValueError(f"{path}: {where} isn't built yet: {later}")
            if (table, key) not in SETTINGS:
                there = ", ".join(k for t, k in SETTINGS if t == table)
                raise ValueError(f"{path}: there is no setting {where}. " + (
                    f"[{table}] has: {there}" if table else f"The file's top has: {there}; its tables are "
                    + ", ".join(f"[{t}]" for t in dict.fromkeys(t for t, _ in SETTINGS if t))))
            setting, kind = SETTINGS[table, key]
            fits = {TEXT: isinstance(v, str), FLAG: isinstance(v, bool),
                    NUMBER: isinstance(v, (int, float)) and not isinstance(v, bool),
                    NAMES: isinstance(v, list) and all(isinstance(x, str) for x in v)}[kind]
            if not fits:
                raise ValueError(f"{path}: {where} must be {kind}, not {v!r}")
            out[setting] = v
    folder = os.path.dirname(path)
    source = out.pop("source", "csv")
    if source not in ("csv", "follow"):
        raise ValueError(f"{path}: `source` in [bars] is \"csv\" (a file) or \"follow\" (a feed), not {source!r}: "
                         "connectors aren't built yet")
    if out.pop("broker", "paper") != "paper":
        raise ValueError(f"{path}: the only broker so far is \"paper\"")
    for setting in ("strategy", "run", "bars", "warmup"):
        if setting in out and (setting, out[setting]) != ("bars", "-"):
            out[setting] = os.path.normpath(os.path.join(folder, out[setting]))
    if source == "follow":
        if "bars" not in out:
            raise ValueError(f"{path}: `source = \"follow\"` needs the feed's `path` in [bars]")
        out["bars"] = f"follow:{out['bars']}"
    return out
