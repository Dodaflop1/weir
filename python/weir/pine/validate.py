"""Trade for trade against TradingView (design 0033, §6): the chart's bars and the Strategy Tester's list of trades, as
the user exported them, against the translation run on those bars. Both files stay on the user's machine.

The files' format follows TradingView's help pages. No real export had been read when this was written, so a file it
can't read is a format error that names the column, never a mismatch.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .diagnostics import _shown
from .lexer import normal

HEADER = "# Validated against TradingView: "
RELATIVE = 1e-6    # of a quantity or a P&L, after the rounding TradingView prints
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})?")


class ExportError(ValueError):
    """A file that isn't in the format TradingView's help pages describe; the message names the column."""

    def __init__(self, message: str):
        super().__init__(_shown(message))


@dataclass
class Leg:
    """One side of a trade: the entry or the exit."""
    bar: int | None
    price: float
    signal: str = ""


@dataclass
class TradingViewTrade:
    number: str
    side: int
    entry: Leg
    exit: Leg | None                 # None while the trade is open
    qty: float | None = None
    pnl: float | None = None
    decimals: tuple = (0, 0)         # printed decimals of qty and pnl


@dataclass
class Validation:
    """What ``validate`` gives back. ``verdict`` is "matched", "sizes differ" (every bar and price agrees, a quantity or
    a P&L doesn't) or "mismatch"."""
    verdict: str
    matched: int                     # trades whose side, bars and prices agree
    total: int                       # trades in TradingView's list
    message: str
    trades: list = field(default_factory=list)       # one dict per trade
    notes: list = field(default_factory=list)
    first: str = ""
    last: str = ""
    bars_sha256: str = ""
    trades_sha256: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict != "mismatch"

    def header(self) -> str:
        """The line of the output's header."""
        what = f"{self.matched} of {self.total} trades, {self.first} to {self.last}"
        if self.verdict == "sizes differ":
            what += ", on timing and prices; sizes differ"
        elif self.verdict == "mismatch":
            what = f"MISMATCH, {what}"
        return f"{HEADER}{what} (bars sha256 {self.bars_sha256}, trades sha256 {self.trades_sha256})."

    def report(self) -> str:
        return "\n".join([self.message, *(f"  = note: {n}" for n in self.notes)])

    def record(self) -> str:
        """The sidecar file: the verdict and the table of trades, as JSON."""
        return record_text({k: getattr(self, k) for k in KEPT})


KEPT = ("verdict", "matched", "total", "message", "notes", "first", "last", "bars_sha256", "trades_sha256", "trades")


def record_text(found: dict) -> str:
    return json.dumps(found, indent=1, ensure_ascii=False) + "\n"


# --- reading the two files ---------------------------------------------------------------------
def _table(source, what: str) -> tuple[list, list, str]:
    """(columns, rows of text, hash) of a CSV file or a DataFrame."""
    if hasattr(source, "columns"):
        text = source.to_csv(index=False, lineterminator="\n")
    else:
        with open(source, "rb") as f:
            data = f.read()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ExportError(f"the {what} file is not UTF-8 text") from None
    digest = hashlib.sha256(text.encode() if hasattr(source, "columns") else data).hexdigest()
    try:
        rows = [r for r in csv.reader(io.StringIO(normal(text))) if any(c.strip() for c in r)]
    except csv.Error as ex:
        raise ExportError(f"the {what} file is not a table of comma-separated values: {ex}") from None
    if not rows:
        raise ExportError(f"the {what} file is empty")
    head = [c.strip() for c in rows[0]]
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(head):
            raise ExportError(f"row {i} of the {what} file has {len(r)} values for {len(head)} columns")
    return head, rows[1:], digest


def _column(head: list, names: tuple, what: str, optional=False) -> int | None:
    """The column whose title starts with one of ``names`` (titles carry a currency: ``Price USD``)."""
    for n in names:
        for i, h in enumerate(head):
            if h.lower() == n or h.lower().startswith((n + " ", n + "(", n + ",")):
                return i
    if optional:
        return None
    raise ExportError(f"the {what} file has no column `{names[0]}`; it has {', '.join(f'`{h}`' for h in head)}")


def _number(text: str, column: str, row: int, what: str) -> tuple[float, int]:
    """A printed number and its decimals."""
    s = text.strip().replace("\u2212", "-").replace("\u00a0", "").replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", s):
        raise ExportError(f"row {row} of the {what} file: column `{column}` holds {text!r}, not a number")
    mantissa = s.lower().split("e")[0]
    return float(s), len(mantissa.partition(".")[2])


def _times(values: list, column: str, tz: str | None, what: str, option: str):
    """Timestamps as UTC (pandas), and whether each names a day only."""
    import pandas as pd
    out, days = [], []
    for row, v in enumerate(values, 2):
        s = v.strip()
        if re.fullmatch(r"\d{9,10}", s):
            out.append(pd.Timestamp(int(s), unit="s", tz="UTC"))
            days.append(False)
            continue
        if not (_DATE.fullmatch(s) or _TIME.fullmatch(s)):
            raise ExportError(f"row {row} of the {what} file: column `{column}` holds {v!r}, not a time such as "
                              "`2024-01-31 09:30`")
        try:
            t = pd.Timestamp(s)
        except ValueError:
            raise ExportError(f"row {row} of the {what} file: column `{column}` holds {v!r}, which is no time") from None
        days.append(bool(_DATE.fullmatch(s)))
        if t.tzinfo is None:
            if tz is None:
                raise ExportError(f"the times in the {what} file name no time zone: give the chart's with {option}")
            try:
                t = t.tz_localize(tz)
            except Exception:
                raise ExportError(f"row {row} of the {what} file: {v!r} is not a time in {tz} (the clocks changed)") from None
        out.append(t.tz_convert("UTC"))
    return pd.DatetimeIndex(out, tz="UTC"), days


def read_bars(source, tz=None):
    """The chart's bars: ``open``, ``high``, ``low``, ``close`` and, if given, ``volume``, indexed by time."""
    import pandas as pd
    if hasattr(source, "columns") and "time" not in [str(c).lower() for c in source.columns]:
        source = source.rename_axis("time").reset_index()
    head, rows, digest = _table(source, "bars")
    at = _column(head, ("time", "date"), "bars")
    index, days = _times([r[at] for r in rows], head[at], tz, "bars", "--trades-tz")
    data = {}
    for name in ("open", "high", "low", "close", "volume"):
        i = _column(head, (name,), "bars", optional=name == "volume")
        if i is not None:
            data[name] = [_number(r[i], head[i], k, "bars")[0] if r[i].strip().lower() not in ("", "nan", "na")
                          else math.nan for k, r in enumerate(rows, 2)]
    if not rows:
        raise ExportError("the bars file has no bars")
    df = pd.DataFrame(data, index=index)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ExportError(f"the bars file's `{head[at]}` column is not in order, or repeats a time")
    return df, any(days), digest


def read_trades(source, index, tz=None) -> tuple[list, str]:
    """The Strategy Tester's list of trades, placed on the bars of ``index``: an entry row and an exit row each."""
    head, rows, digest = _table(source, "trades")
    number, kind = _column(head, ("trade #", "trade no", "trade"), "trades"), _column(head, ("type",), "trades")
    when = _column(head, ("date/time", "date and time", "date"), "trades")
    price = _column(head, ("price",), "trades")
    signal = _column(head, ("signal",), "trades", optional=True)
    qty = _column(head, ("size (qty)", "position size (qty)", "position size", "quantity", "contracts", "qty", "size"),
                  "trades", optional=True)
    pnl = _column(head, ("net p&l", "net profit", "profit", "p&l"), "trades", optional=True)
    times, days = _times([r[when] for r in rows], head[when], tz, "trades", "--trades-tz")
    local = index.tz_convert(tz) if tz else index
    by_day = {}
    for i, d in enumerate(local.date):
        by_day.setdefault(d, i)
    gaps = np.diff(index.as_unit("s").asi8)
    length = int(np.bincount(np.unique(gaps, return_inverse=True)[1]).argmax()) if len(gaps) else None
    length = int(np.unique(gaps)[length]) if length is not None else 0      # of a bar, in seconds: the usual distance
    found: dict[str, dict] = {}
    for k, (r, t, day) in enumerate(zip(rows, times, days), 2):
        text = r[kind].strip().lower()
        m = re.fullmatch(r"(entry|exit) (long|short)", text)
        if m is None:
            raise ExportError(f"row {k} of the trades file: column `{head[kind]}` holds {r[kind]!r}, not `Entry Long`, "
                              "`Exit Long`, `Entry Short` or `Exit Short`")
        early = t < index[0]                     # a mismatch that says so, not an error
        if day:
            at = (t.tz_convert(tz) if tz else t).date()
            bar, early = by_day.get(at), at < local[0].date()
        else:
            i = int(index.searchsorted(t, side="right")) - 1
            late = (t - index[i]).total_seconds() if i >= 0 else math.inf
            bar = i if late < max(length, 1) else None
        name = r[signal].strip() if signal is not None else ""
        trade = found.setdefault(r[number].strip(), {})
        if m.group(1) in trade:
            raise ExportError(f"row {k} of the trades file: trade {r[number].strip()} has two {m.group(1)} rows")
        blank = r[price].strip() in ("", "-", "\u2014")
        if blank and m.group(1) == "entry":
            raise ExportError(f"row {k} of the trades file: column `{head[price]}` is empty")
        still = m.group(1) == "exit" and (blank or name.lower() == "open")
        if bar is None and not early and not still:
            raise ExportError(f"row {k} of the trades file: no bar of the bars file holds {r[when]!r}; it has bars from "
                              f"{local[0]:%Y-%m-%d %H:%M} to {local[-1]:%Y-%m-%d %H:%M}. Export both files from the same "
                              "chart, with the whole history loaded, and check --trades-tz")
        leg = None if still else Leg(bar, _number(r[price], head[price], k, "trades")[0], name)
        trade[m.group(1)] = leg
        trade.setdefault("side", 1 if m.group(2) == "long" else -1)
        for key_, i in (("qty", qty), ("pnl", pnl)):
            if i is not None and r[i].strip() not in ("", "-", "\u2014"):
                trade.setdefault(key_, _number(r[i], head[i], k, "trades"))
    out = []
    for name, x in found.items():
        if "entry" not in x:
            raise ExportError(f"trade {name} of the trades file has no entry row")
        q, p = x.get("qty", (None, 0)), x.get("pnl", (None, 0))
        out.append(TradingViewTrade(name, x["side"], x["entry"], x.get("exit"), abs(q[0]) if q[0] is not None else None,
                                    p[0], (q[1], p[1])))

    def order(t):
        digits = re.sub(r"\D", "", t.number)
        return (int(digits) if digits else 0, t.number)

    return sorted(out, key=order), digest


# --- the comparison ------------------------------------------------------------------------------
def _kind(price, side, row, before, half) -> str:
    """Which order an exit's price comes from, told from the bar and the levels in force (§6.2, step 3)."""
    if before is not None:
        for name, reached_down in (("stop", side > 0), ("target", side < 0)):
            level = before[name]
            if level == level:
                if abs(price - level) <= half:
                    return name
                passed = row["open"] <= level if reached_down else row["open"] >= level
                if passed and abs(price - row["open"]) <= half:
                    return name
    if abs(price - row["open"]) <= half:
        return "market"
    return "close" if abs(price - row["close"]) <= half else "unknown"


def _near(a, b, decimals) -> bool:
    return abs(a - b) <= 0.5 * 10.0 ** -decimals * (1 + 1e-9) + RELATIVE * max(abs(a), abs(b))


def validate(translation, *, bars, trades, tz=None, tick=None) -> Validation:
    """Run a translation on the chart's exported bars and compare its trades with TradingView's list (design 0033, §6).

    ``bars`` is the chart's "Export chart data" file and ``trades`` the Strategy Tester's list of trades: paths of CSV
    files, or DataFrames with their columns. ``tz`` is the chart's time zone, needed when the times name none.
    ``tick`` is the symbol's tick (default: the one given to ``translate``): sides and bars must agree exactly, and
    prices to half a tick. Quantities and P&L are compared after TradingView's rounding and reported apart.

    Returns a ``Validation``. Raises ``ExportError`` for a file it can't read. Nothing is uploaded or kept."""
    if not translation.ok:
        raise ValueError("the script was refused: there is no translation to validate")
    if translation.partial:
        raise ValueError("a partial translation is not the script's strategy: it can't be validated")
    tick = tick if tick is not None else translation._options.tick
    if tick is None:
        raise ValueError("validating needs the symbol's tick (`tick=`, or `--tick`): prices are compared to half of it")
    df, daily, bars_hash = read_bars(bars, tz)
    listed, trades_hash = read_trades(trades, df.index, tz)
    strategy = translation.make()
    names = [n for n, _ in strategy.inputs]
    if "volume" in names and "volume" not in df:
        raise ExportError("the strategy reads the volume, and the bars file has no column `volume`: add the Volume "
                          "indicator to the chart and export it again")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = strategy.backtest(df, **({"t": df.index} if "t" in names else {}))
    half = tick / 2 * (1 + 1e-9)
    b, frame = result.bars, result.trades
    mine = [dict(side=int(t.side), entry_bar=int(t.entry_bar), entry_price=float(t.entry_price), exit_bar=int(t.exit_bar),
                 exit_price=float(t.exit_price), reason=t.reason, qty=float(t.qty), pnl=float(t.pnl))
            for t in frame.itertuples()]
    if float(b["position"].iloc[-1]) != 0.0:
        at = int(np.flatnonzero(b["entry_price"].notna())[-1])
        mine.append(dict(side=int(np.sign(b["position"].iloc[-1])), entry_bar=at, entry_price=float(b["entry_price"].iloc[at]),
                         exit_bar=None, exit_price=None, reason="open", qty=abs(float(b["position"].iloc[-1])), pnl=None))

    def when(i):
        return None if i is None or i < 0 else df.index[i].strftime("%Y-%m-%d" if daily else "%Y-%m-%d %H:%M")

    ids = translation._ids
    table, first_bad, sizes = [], None, []
    for i in range(max(len(listed), len(mine))):
        tv, me = listed[i] if i < len(listed) else None, mine[i] if i < len(mine) else None
        why = []
        if tv is None or me is None:
            why.append("only Weir makes this trade" if tv is None else "only TradingView makes this trade")
        else:
            if tv.side != me["side"]:
                why.append("side")
            if tv.entry.bar != me["entry_bar"]:
                why.append("entry bar")
            elif abs(tv.entry.price - me["entry_price"]) > half:
                why.append("entry price")
            if (tv.exit is None) != (me["exit_bar"] is None):
                why.append("open on one side only")
            elif tv.exit is not None:
                if tv.exit.bar != me["exit_bar"]:
                    why.append("exit bar")
                elif abs(tv.exit.price - me["exit_price"]) > half:
                    why.append("exit price")
            wrong = _signal(tv, me, ids)
            if wrong and not why:
                why.append(wrong)
        row = {"trade": i + 1, "agrees": not why, "differs": why}
        if tv is not None:
            row["tradingview"] = {"side": tv.side, "entry": when(tv.entry.bar), "entry_price": tv.entry.price,
                                  "exit": when(tv.exit.bar) if tv.exit else None,
                                  "exit_price": tv.exit.price if tv.exit else None, "qty": tv.qty, "pnl": tv.pnl}
            if tv.exit is not None and tv.exit.bar is not None:
                x = tv.exit.bar
                before = b.iloc[x - 1] if x > 0 and (tv.entry.bar is None or tv.entry.bar < x) else None
                row["tradingview"]["exit_kind"] = _kind(tv.exit.price, tv.side, df.iloc[x], before, half)
        if me is not None:
            row["weir"] = {"side": me["side"], "entry": when(me["entry_bar"]), "entry_price": me["entry_price"],
                           "exit": when(me["exit_bar"]), "exit_price": me["exit_price"], "exit_kind": me["reason"],
                           "qty": me["qty"], "pnl": me["pnl"]}
        if why and first_bad is None:
            first_bad = i
        elif not why:
            for what, theirs, ours, d in (("quantity", tv.qty, me["qty"], tv.decimals[0]),
                                          ("P&L", tv.pnl, me["pnl"], tv.decimals[1])):
                if theirs is not None and ours is not None and not (what == "P&L" and tv.exit is None) \
                        and not _near(theirs, ours, d):
                    sizes.append((abs(theirs - ours) / max(abs(theirs), abs(ours)), what, i + 1, theirs, ours))
                    row.setdefault("sizes", []).append(what)
        table.append(row)
    good = sum(r["agrees"] for r in table)
    notes, total = [], len(listed)
    if first_bad is None and total:
        verdict = "sizes differ" if sizes else "matched"
        message = f"weir: matched TradingView, {total} of {total} trades"
        if sizes:
            worst = max(sizes)
            message += " on timing and prices; sizes differ"
            notes.append(f"{len(sizes)} quantities or P&Ls differ, by at most {worst[0]:.3g} of the value: the {worst[1]} of "
                         f"trade {worst[2]} is {worst[3]:g} on TradingView and {worst[4]:g} here")
            if "percent_of_equity" in translation.source or "notional" in translation.source:
                notes.append("likely: TradingView sizes the order at the close that decides it and rounds the quantity to "
                             "the symbol's step; Weir sizes it at the fill")
    else:
        verdict = "mismatch"
        if not total and not mine:
            message, first_bad = "weir: no trades on either side: nothing was compared", None
        else:
            message = (f"weir: MISMATCH with TradingView: {good} of {total} trades agree; the first that doesn't is trade "
                       f"{first_bad + 1} ({', '.join(table[first_bad]['differs'])})")
            notes += _explain(table[first_bad], listed, mine, first_bad, df, b, half, when)
    span = [t.entry.bar for t in listed if t.entry.bar is not None]
    return Validation(verdict, good, total, message, table, notes, str(df.index[0].date()) if not span else
                      str(df.index[min(span)].date()), str(df.index[-1].date()), bars_hash, trades_hash)


def _signal(tv: TradingViewTrade, me: dict, ids: dict) -> str:
    """The Signal column names the order that filled: a disagreement is another order of the script than expected. Any
    other text (a comment, or TradingView's own words) says nothing."""
    known = {*ids.get("entries", {}), *ids.get("exits", ())}
    if ids.get("comments") or not known:
        return ""
    if tv.entry.signal in known and tv.side not in ids["entries"].get(tv.entry.signal, set()):
        return f"the entry's Signal is {tv.entry.signal!r}"
    if tv.exit is not None and tv.exit.signal in known:
        exits = ids.get("exits", ())
        if me["reason"] in ("stop", "target") and tv.exit.signal not in exits or \
                me["reason"] == "reverse" and tv.exit.signal in exits and tv.exit.signal not in ids["entries"]:
            return f"the exit's Signal is {tv.exit.signal!r}, and Weir's exit is a {me['reason']}"
    return ""


def _explain(row, listed, mine, i, df, b, half, when) -> list:
    """The first difference side by side, the bar it is on, and the likely reason (§6.2)."""
    notes = []
    for who in ("tradingview", "weir"):
        x = row.get(who)
        if x:
            word = "long" if x["side"] > 0 else "short"
            end = f"out {x['exit']} at {x['exit_price']:g} ({x.get('exit_kind', '?')})" if x["exit_price"] is not None else \
                "still open"
            notes.append(f"{'TradingView' if who == 'tradingview' else 'Weir'}: {word}, in {x['entry']} at "
                         f"{x['entry_price']:g}, {end}")
    tv, me = listed[i] if i < len(listed) else None, mine[i] if i < len(mine) else None
    late = "exit bar" in row["differs"] or "exit price" in row["differs"]
    bars = [x for x in ((tv.exit.bar if late and tv.exit else tv.entry.bar) if tv else None,
                        (me["exit_bar"] if late else me["entry_bar"]) if me else None) if x is not None]
    if bars:
        r = df.iloc[min(bars)]
        notes.append(f"the bar of {when(min(bars))}: open {r['open']:g}, high {r['high']:g}, low {r['low']:g}, close "
                     f"{r['close']:g}")
    if tv is not None and tv.entry.bar is None:
        notes.append("likely: TradingView's first trades are before the first exported bar; export the chart with its whole "
                     "history loaded")
    if any(t.exit is not None and "margin call" in t.exit.signal.lower() for t in listed[:i + 1]):
        notes.append("likely: TradingView closed a position for lack of margin (`Margin call`); the importer doesn't "
                     "translate margin")
    pairs = [(t.entry.bar, m["entry_bar"]) for t, m in zip(listed, mine) if t.entry.bar is not None]
    shifts = {a - c for a, c in pairs}
    if len(pairs) > 1 and shifts in ({1}, {-1}):
        notes.append("likely: every trade is one bar off: the trades' time zone is another, or the bars are labelled by "
                     "their close")
    if tv is not None and me is not None and tv.exit is not None and tv.exit.bar == me["exit_bar"] and tv.exit.bar:
        r, before = df.iloc[tv.exit.bar], b.iloc[tv.exit.bar - 1]
        if r["low"] - half <= before["stop"] <= r["high"] + half and r["low"] - half <= before["target"] <= r["high"] + half:
            notes.append("likely: the bar reaches both the stop and the limit, and TradingView looked inside it (the bar "
                         "magnifier, or Deep Backtesting)")
    return notes


def with_header(source: str, result: Validation) -> str:
    """The output file with the verdict in its header."""
    lines = source.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith(HEADER))
    lines[at] = result.header()
    return "\n".join(lines)


__all__ = ["ExportError", "Validation", "read_bars", "read_trades", "validate", "with_header"]
