"""Bull flag, phase 2: a daily shadow run of the frozen strategy, forward and out of sample.

    python shadow.py                     # the latest completed NYSE session ("not a session" on a weekend/holiday)
    python shadow.py --day 2026-12-04    # one session (Yahoo serves 1-minute bars for the last 30 days)
    python shadow.py --report            # the ledger so far, against the pre-registered judgement

No broker and no keys: after the close, the day's bars come from Yahoo Finance and go through Weir's **live**
API bar by bar, as they would have arrived during the day. Each step is the study's own code, imported (not
copied) from study.py and pattern.py:

1. **The universe.** A superset, with a 5% margin, of the stocks the causal filter could pass that day (see
   `Yahoo.quick_scan`; checked against the full scan on 4 December 2026): one pass of Yahoo's screener over every listing on Nasdaq, NYSE and NYSE American with a
   common-stock symbol (fetch_data.keep_symbol), keeping those whose regular-session high reached QUICK_GAIN
   (5%) over Yahoo's previous close, with a day's range touching $1-$25. The study's filter needs a close in
   the entry window at least 10% over the previous close at $2-$20, so this keeps every stock that can pass it.
   That is ~30 requests instead of the full scan's ~4,600. The screener only knows the latest session, so a day
   it no longer knows (any quote from a later session) falls back to the full scan (`--full-scan`, ~40 minutes).
2. **Bars.** 1-minute bars of the day and 5-minute bars of the last 59 days (as the study), pre-market included, per
   candidate: the 5-minute bars give the previous close and the 10-session relative-volume baseline, exactly as
   in the study (`Sessions`), and the splits Yahoo reports through today undo its split adjustment (`Splits`).
3. **Stock-days.** `study.stock_days`: the candidates whose price and gain pass on some bar, each one sleeve.
4. **Live.** Each headline variant (`HEADLINE`: the base pattern on 1-minute and on 5-minute bars, at COST) runs
   through `strategy.live(universe=[...])`: one `update` per bar timestamp, with the stock-days present at it, and
   `_delist` on each stock-day's last bar. The trades are assembled from the fills live reports.
5. **Equality check.** The same bars through Weir's backtest must give the same broker state on every bar and the
   same trades, bit for bit, twice: a backtest of the live log, and the study's own pipeline (`eligible_panel`
   and `backtest` on the stacked clock). A difference is a Weir bug: the run stops with exit code 2, and nothing
   is written.
6. **Random-entry control** (study.py's, on the same day): CONTROL_RUNS runs of random entries on the day's
   traded stock-days; each run's P&L and R are kept so that `--report` can put the shadow run against them.
7. **Ledger** (append-only, under shadow/): ledger.csv (one row per trade), days.csv (one row per session, the
   commit record, written last), control.csv (the control runs), revisions.csv (rows a re-run replaced). The
   rules' fingerprint (`fingerprint()`) is stored on every day; under any fingerprint but the pinned
   pre-registration's (`PINNED_FINGERPRINT`), nothing is appended and the report gives no verdict.

Exit codes: 0 done (or not a session), 2 live != backtest (a Weir bug), 3 a network or data failure, 4 a missing
package or bad argument, 5 refused (the rules differ from the pre-registration), 6 the ledger is locked. 1 is left
to Python's own errors.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
import time
import tokenize

try:
    import numpy as np
    import pandas as pd
except ImportError as _e:      # exit 4, not a traceback, in an unattended run
    if __name__ == "__main__":
        print(f"MISSING PACKAGE: {_e}. Install them with `pip install numpy pandas requests exchange_calendars`")
        sys.exit(4)
    raise

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "..", "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _study():
    """study.py, loaded once under its own name (other case studies have a `study` module too), so the
    tests and this file share its objects."""
    mod = sys.modules.get("bull_flag_study")
    if mod is None:
        spec = importlib.util.spec_from_file_location("bull_flag_study", os.path.join(HERE, "study.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["bull_flag_study"] = mod
        spec.loader.exec_module(mod)
    return mod


try:
    S = _study()
except ImportError as _e:
    if __name__ == "__main__":
        print(f"MISSING PACKAGE: {_e} (study.py needs Weir: run from the repository, after scripts/build_engine.py)")
        sys.exit(4)
    raise
P = S.P
from weir.research import stats  # noqa: E402

LEDGER_DIR = os.path.join(HERE, "shadow")
REFERENCE = os.path.join(LEDGER_DIR, "backtest_R.csv")   # the backtest's trades at COST (--backtest-reference)
TZ = S.TZ

# --- the frozen strategy (pre-registered: README, "Phase 2") -------------------------------------------------
HEADLINE = {"1m pattern": ("1m", "pattern"), "5m pattern": ("5m", "pattern")}   # variant: (timeframe, study variant)
COST = "1c/share"            # study.COSTS: 1 cent a share per side; R and P&L are net of it
CONTROL_RUNS = 300           # random-entry runs per variant and day
STOP_SESSIONS = 60           # stopping rule: a variant stops at STOP_SESSIONS sessions or STOP_SETUPS setups,
STOP_SETUPS = 100            # whichever comes first
CONTROL_PCT = 97.5           # the judgement: beat this share of random runs (95% split over the two variants)
COUNT_FROM = "2026-12-07"    # the first session that counts (the owner approved the pre-registration on
                             # 6 December 2026); earlier ledger days are shown but never counted
QUICK_GAIN = 0.05            # universe: regular-session high at least 5% over Yahoo's previous close ...
QUICK_PRICE = (1.0, 25.0)    # ... and the day's range touching $1-$25 (the filter: a close 10% up at $2-$20)
HISTORY_DAYS = 59            # 5-minute bars from this many days before the day (the study's range=60d), but not
                             # before Yahoo's limit (59 days before now): a thinly traded stock needs them for
                             # RVOL_DAYS sessions with bars
QUICK_MISSING_MAX = 25       # more of the day's quotes than this without a high, low or previous close: full scan
EMPTY_MAX = 0.01             # more than 1% of the candidates without bars fails the run (they all traded that day)
BOOT = 10_000
# the fingerprint of the pre-registered rules and pipeline (`python shadow.py --fingerprint`), pinned when the
# pre-registration was approved: a run refuses to append, and the report refuses a verdict, under any other
PINNED_FINGERPRINT = "8ba095ba62282b60"

LEDGER_COLS = ["date", "run_id", "variant", "symbol", "entry_time", "exit_time", "entry_price", "exit_price", "qty", "stop",
               "target", "reason", "R", "pnl", "R_gross", "pnl_gross"]
DAY_COLS = ["date", "run_id", "scan", "symbols_scanned", "quotes_missing", "candidates", "empty_bars", "stock_days_1m", "eligible_1m", "stock_days_5m",
            "eligible_5m", "setups_1m pattern", "trades_1m pattern", "pnl_1m pattern", "setups_5m pattern",
            "trades_5m pattern", "pnl_5m pattern", "live_equals_backtest", "control_runs", "fingerprint", "run_utc",
            "late", "weir_version", "engine_lib", "research_py", "python"]
CONTROL_COLS = ["date", "run_id", "variant", "run", "pnl", "sum_R", "n_R"]
REVISION_COLS = ["revised_utc", "date", "file", "reason", "row"]

# exit codes (1 is left to Python: an uncaught error)
EXIT_OK, EXIT_PARITY, EXIT_DATA, EXIT_SETUP, EXIT_REFUSED, EXIT_LOCKED = 0, 2, 3, 4, 5, 6


class FetchError(RuntimeError):
    """The network or the data source failed: exit code 3."""


class Refused(RuntimeError):
    """The rules differ from the pinned pre-registration or from the ledger's: exit code 5."""


class ParityError(RuntimeError):
    """Live and backtest disagree on the same bars: a Weir bug, exit code 2."""


class Locked(RuntimeError):
    """Another run holds the ledger: exit code 6."""


# =============================================================================
# The rules' fingerprint
# =============================================================================
PATTERN_PARAMS = ("POLE_MIN", "HUGE_BODY", "AVG_BODY_BARS", "FLAG_MIN", "FLAG_MAX", "FLAG_MIN_RED", "RETRACE_MAX",
                  "EMA_LEN", "DOJI_BODY", "STAR_WICK")
STUDY_PARAMS = ("PRICE_MIN", "PRICE_MAX", "GAIN_MIN", "RVOL_MIN", "RVOL_DAYS", "OPEN", "CLOSE", "DAY_START",
                "ENTRY_FROM", "ENTRY_UNTIL", "SLEEVE", "STACK_DATE")


SOURCES = ("pattern.py", "study.py", "fetch_data.py", "shadow.py")   # hashed whole, comments stripped
_PIN = re.compile(r'^PINNED_FINGERPRINT = "[0-9a-f]*"', re.M)


def _strip(src: str) -> str:
    """Source without its comments, trailing whitespace or blank lines. Comments are found by tokenize's COMMENT
    tokens, whose positions every Python version agrees on (unlike its tokens for f-strings, which changed in
    3.12), so the result is the same text on any version: an edit to a comment keeps the fingerprint, any change
    to the code or a docstring changes it."""
    src = src.replace("\r\n", "\n")
    lines = src.split("\n")
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            lines[row - 1] = lines[row - 1][:col]
    return "\n".join(line.rstrip() for line in lines if line.strip())


def source_texts() -> dict:
    """{file: its text} for SOURCES, and `research_sources()` (the Sharpe and Lo's interval); shadow.py without
    the line that pins the fingerprint itself."""
    from weir import research
    paths = {"pattern.py": P.__file__, "study.py": S.__file__, "fetch_data.py": os.path.join(HERE, "fetch_data.py"),
             "shadow.py": os.path.abspath(__file__)}
    out = {}
    for name in SOURCES:
        with open(paths[name], encoding="utf-8") as f:
            out[name] = f.read()
    out["shadow.py"] = _PIN.sub('PINNED_FINGERPRINT = ""', out["shadow.py"])
    out.update(research_sources())
    return out


def research_sources() -> dict:
    """{"weir.research.NAME": source} for `weir.research.stats` and every function of weir.research it calls,
    followed transitively (stats delegates to _stats, which may call others): the code of the verdict's Sharpe
    and Lo's interval, whatever its layout."""
    import ast
    import textwrap
    from weir import research
    out, todo = {}, ["stats"]
    while todo:
        name = todo.pop()
        if f"weir.research.{name}" in out:
            continue
        src = inspect.getsource(getattr(research, name))
        out[f"weir.research.{name}"] = src
        for node in ast.walk(ast.parse(textwrap.dedent(src))):
            fn = getattr(research, node.id, None) if isinstance(node, ast.Name) else None
            if inspect.isfunction(fn) and fn.__module__ == research.__name__:
                todo.append(node.id)
    return out


def parameters() -> dict:
    """Every number the frozen strategy reads, and the headline variants with their settings."""
    return {"pattern": {k: getattr(P, k) for k in PATTERN_PARAMS},
            "study": {k: getattr(S, k) for k in STUDY_PARAMS},
            "timeframes": dict(S.TIMEFRAMES),
            "variants": {v: {"timeframe": tf, "study_variant": sv, "filters": list(S.VARIANTS[sv])}
                         for v, (tf, sv) in HEADLINE.items()},
            "cost": {"label": COST, **dataclasses.asdict(S.COSTS[COST])},
            "seed": S.SEED, "periods": S.PERIODS,
            "shadow": {"COUNT_FROM": COUNT_FROM, "STOP_SESSIONS": STOP_SESSIONS, "STOP_SETUPS": STOP_SETUPS,
                       "CONTROL_PCT": CONTROL_PCT, "CONTROL_RUNS": CONTROL_RUNS, "HISTORY_DAYS": HISTORY_DAYS,
                       "QUICK_GAIN": QUICK_GAIN, "QUICK_PRICE": list(QUICK_PRICE), "EMPTY_MAX": EMPTY_MAX,
                       "QUICK_MISSING_MAX": QUICK_MISSING_MAX,
                       "BOOT": BOOT}}


def fingerprint(texts: dict | None = None) -> str:
    """sha256 over the whole of pattern.py, study.py, fetch_data.py and shadow.py and weir.research.stats's
    source (`_strip`-ped), and `parameters()` (the numbers as the running process holds them); its first 16 hex
    digits. Weir's engine is left out, so a fix to it doesn't stop the run; it is recorded instead
    (`provenance()`), and `--report` lists any change."""
    h = hashlib.sha256()
    for name, text in sorted((texts or source_texts()).items()):
        h.update(f"{name}\n{_strip(text)}\n".encode())
    h.update(json.dumps(parameters(), sort_keys=True).encode())
    return h.hexdigest()[:16]


def _sha_file(path) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return "none"


def provenance() -> dict:
    """What the fingerprint leaves out but the results depend on, for days.csv: Weir's version, the Rust engine
    library's hash (or "none": the Python engine ran), research.py's hash, and Python's version."""
    import weir
    from weir import engine_rust, research
    lib = engine_rust._LIB_PATH if engine_rust.available() else None
    return {"weir_version": getattr(weir, "__version__", "?"), "engine_lib": _sha_file(lib) if lib else "none",
            "research_py": _sha_file(research.__file__), "python": sys.version.split()[0]}


# =============================================================================
# Sessions (Weir's exchange calendar)
# =============================================================================
_XNYS = None


def calendar():
    global _XNYS
    if _XNYS is None:
        from weir import Calendar
        _XNYS = Calendar.exchange("XNYS")
    return _XNYS


def _sessions(d0: dt.date, d1: dt.date) -> list:
    """[(date, open UTC, close UTC)] of the NYSE sessions in [d0, d1]."""
    out = []
    for o, c, _, _, d in calendar().sessions(d0, d1):
        out.append((dt.date(1970, 1, 1) + dt.timedelta(days=d), pd.Timestamp(o, unit="us", tz="UTC"),
                    pd.Timestamp(c, unit="us", tz="UTC")))
    return out


def session(day: dt.date):
    """(open, close) in UTC, or None when NYSE is closed that day (a weekend or a holiday)."""
    s = _sessions(day, day)
    return (s[0][1], s[0][2]) if s else None


def latest_session(now: pd.Timestamp) -> dt.date:
    """The latest NYSE session that has closed by `now`."""
    today = now.tz_convert(TZ).date()
    done = [d for d, _, c in _sessions(today - dt.timedelta(days=14), today) if c <= now]
    return done[-1]


# =============================================================================
# The day's data
# =============================================================================
@dataclasses.dataclass
class DayData:
    """One session's input. `b1`: 1-minute bars of the day; `b5`: 5-minute bars of the day and the sessions
    before it (for the previous close and the relative-volume baseline). Both are Yahoo-like long frames indexed
    by (timestamp UTC, symbol), prices adjusted for later splits and volumes raw, as Yahoo serves them. `splits`:
    (symbol, date, ratio) through today. `scanned`: stocks the universe step looked at; `candidates`: stocks
    whose bars were fetched; `scan`: how the universe was found; `empty`: candidates that came back without
    bars."""
    day: dt.date
    b1: pd.DataFrame
    b5: pd.DataFrame
    splits: pd.DataFrame
    scanned: int
    candidates: int
    scan: str
    empty: int = 0
    missing: int = 0           # the day's screener quotes without a high, low or previous close


def _empty_bars() -> pd.DataFrame:
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex([], tz="UTC"), pd.Index([], dtype=object)],
                                    names=["timestamp", "symbol"])
    return pd.DataFrame({c: pd.Series(dtype=float) for c in ("open", "high", "low", "close", "volume")}, index=idx)


def _long(frames: dict) -> pd.DataFrame:
    parts = [pd.DataFrame(df).assign(symbol=sym).set_index("symbol", append=True) for sym, df in frames.items()
             if len(df)]
    if not parts:
        return _empty_bars()
    out = pd.concat(parts).sort_index()
    out.attrs = {}
    return out


class Yahoo:
    """The day's data from Yahoo Finance (no account, no key): fetch_data.py's requests."""

    QUICK_FIELDS = ("regularMarketDayHigh", "regularMarketDayLow", "regularMarketPreviousClose", "regularMarketTime")

    def __init__(self, full_scan: bool = False, now: pd.Timestamp | None = None, say=print):
        import fetch_data as F
        self.F, self.full, self.say = F, full_scan, say
        self.why_full = "--full-scan" if full_scan else None
        self.now = now if now is not None else pd.Timestamp.now(tz="UTC")
        self.s = F.session()

    def __call__(self, day: dt.date) -> DayData:
        try:
            import requests
            net = (requests.RequestException,)
        except ImportError:          # a fetch_data stand-in (the tests)
            net = ()
        try:
            return self._fetch(day)
        except (*net, RuntimeError, KeyError, ValueError, TypeError) as e:
            raise FetchError(f"{type(e).__name__}: {e}") from e

    def _fetch(self, day):
        F = self.F
        if self.now - pd.Timestamp(day, tz=TZ) > pd.Timedelta(days=29):
            raise FetchError(f"{day} is more than 29 days ago: Yahoo serves 1-minute bars for the last 30 days only")
        picked = None if self.full else self.quick_scan(day)
        self.missing = 0
        if picked is None:
            syms, scanned, how = self.full_scan(day)
        else:
            syms, scanned, how = picked
        b5, b1, splits, empty = {}, {}, [], []
        t0 = time.time()
        for i, sym in enumerate(syms):
            df5, sp = self.bars_5m(sym, day)
            df1, sp1 = self.bars_1m(sym, day)
            splits += sp + sp1
            if not len(df5) or not len(df1):
                empty.append(sym)
            b5[sym], b1[sym] = df5, df1
            if i % 50 == 49:
                self.say(f"   bars: {i + 1}/{len(syms)} ({time.time() - t0:.0f} s)")
        if len(empty) > EMPTY_MAX * len(syms):
            raise FetchError(f"{len(empty)} of {len(syms)} candidates came back without bars ({', '.join(empty[:5])}"
                             f"{', ...' if len(empty) > 5 else ''}), more than {EMPTY_MAX:.0%}: every candidate traded "
                             "that day, so Yahoo refused or the network failed")
        if empty:
            self.say(f"   {len(empty)} candidates without bars: {', '.join(empty)}")
        sp = pd.DataFrame(splits, columns=["symbol", "date", "ratio"]).drop_duplicates()
        return DayData(day, _long(b1), _long(b5), sp, scanned, len(syms), how, len(empty), self.missing)

    def _universe(self, **kw):
        """fetch_data.universe, refusing a screener answer cut short (fewer listings than it reported)."""
        u = self.F.universe(self.s, **kw)
        total, listed = u.attrs.get("total", 0), u.attrs.get("listed", 0)
        if not total or listed < total:
            raise FetchError(f"the screener returned {listed} listings of the {total} it reported: cut short")
        return u

    # --- the universe ----------------------------------------------------------------------------------
    def quick_scan(self, day):
        """One screener pass over every listing (no price band: a stock that traded at $2-$20 can close
        anywhere), keeping common stocks whose regular-session high reached QUICK_GAIN over Yahoo's previous
        close with the day's range touching QUICK_PRICE. None when the screener's quotes are not all for `day`:
        it only knows the latest session, so once any stock has a quote from a later session (the next open has
        come), the day's highs are gone and the full scan has to be used."""
        u = self._universe(fields=self.QUICK_FIELDS, price=(0.0001, 1e7))
        t = pd.to_datetime(u["regularMarketTime"], unit="s", utc=True).dt.tz_convert(TZ).dt.date
        later = t[t > day]
        if len(later):
            self.why_full = f"{len(later)} screener quotes are from {later.max()}, after {day}"
            self.say(f"   {self.why_full}: full scan instead")
            return None
        on_day = (t == day).to_numpy()
        if on_day.mean() < 0.5:
            self.why_full = f"the screener's quotes are for {t.mode().iloc[0]}, not {day}"
            self.say(f"   {self.why_full}: full scan instead")
            return None
        hi, lo, pc = (u[c].astype(float).to_numpy() for c in ("regularMarketDayHigh", "regularMarketDayLow",
                                                               "regularMarketPreviousClose"))
        missing = int((on_day & (np.isnan(hi) | np.isnan(lo) | np.isnan(pc))).sum())
        if missing > QUICK_MISSING_MAX:
            self.why_full = f"{missing} of the day's screener quotes have no high, low or previous close"
            self.say(f"   {self.why_full}: full scan instead")
            return None
        self.missing = missing
        with np.errstate(invalid="ignore"):
            pick = on_day & (hi >= (1 + QUICK_GAIN) * pc) & (hi >= QUICK_PRICE[0]) & (lo <= QUICK_PRICE[1])
        syms = sorted(u["symbol"][pick])
        self.say(f"   universe: {len(u):,} common stocks listed; {len(syms)} with a high {QUICK_GAIN:.0%} over the "
                 f"previous close and a range touching ${QUICK_PRICE[0]:.0f}-${QUICK_PRICE[1]:.0f}")
        return syms, int(len(u)), "screener"

    def full_scan(self, day):
        """fetch_data.py's universe (today's listings at $0.50-$50) and every stock's 5-minute bars: the
        candidates are the stocks with a regular 5-minute bar in the entry window whose high, in the prices
        that traded, reached 10% over the previous close inside $1-$25."""
        F = self.F
        u = self._universe()
        self.say(f"   full scan: 5-minute bars of {len(u):,} stocks (about {len(u) * 0.5 / 60:.0f} minutes)")
        out, t0 = [], time.time()
        for i, sym in enumerate(u["symbol"]):
            df5, sp = self.bars_5m(sym, day)
            if len(df5) and self._could_pass(sym, df5, sp, day):
                out.append(sym)
            if i % 500 == 499:
                self.say(f"   full scan: {i + 1}/{len(u)} ({(time.time() - t0) / 60:.0f} min), {len(out)} candidates")
            time.sleep(F.PAUSE)
        return out, int(len(u)), f"full scan ({self.why_full})" if self.why_full else "full scan"

    @staticmethod
    def _could_pass(sym, df5, sp, day) -> bool:
        splits = S.Splits(pd.DataFrame(sp, columns=["symbol", "date", "ratio"]))
        ses = S.Sessions(df5.assign(symbol=sym).set_index("symbol", append=True), splits)
        pc = ses.prev_close(sym, day)
        if not np.isfinite(pc):
            return False
        t, mod, d = S.ny(df5.index)
        f = splits.factor(sym, day)
        w = (d == day) & (mod >= S.ENTRY_FROM) & (mod < S.ENTRY_UNTIL)
        hi, lo = df5["high"].to_numpy()[w] * f, df5["low"].to_numpy()[w] * f
        return bool(np.any((hi >= (1 + S.GAIN_MIN) * pc) & (hi >= QUICK_PRICE[0]) & (lo <= QUICK_PRICE[1])))

    # --- bars --------------------------------------------------------------------------------------------
    def bars_5m(self, sym, day):
        """5-minute bars from HISTORY_DAYS before `day` (but not before Yahoo's 60-day limit) until now, and the
        splits through now."""
        start = max(pd.Timestamp(day, tz=TZ) - pd.Timedelta(days=HISTORY_DAYS), self.now - pd.Timedelta(days=59))
        return self.F.chart(self.s, sym, "5m", period1=int(start.timestamp()), period2=int(self.now.timestamp()))

    def bars_1m(self, sym, day):
        d0 = pd.Timestamp(day, tz=TZ)
        return self.F.chart(self.s, sym, "1m", period1=int((d0 + pd.Timedelta(hours=4)).timestamp()),
                            period2=int((d0 + pd.Timedelta(hours=20)).timestamp()))


class Cached:
    """The study's cached download (data/, from fetch_data.py) as a fetcher: replays a past day without the
    network. The day's candidates are the stocks with a candidate stock-day on it, on either timeframe."""

    def __init__(self, data_dir: str = S.DATA):
        self.b5 = pd.read_pickle(os.path.join(data_dir, "bars_5m.pkl"))
        self.b1 = pd.read_pickle(os.path.join(data_dir, "bars_1m.pkl"))
        sp = os.path.join(data_dir, "splits.csv")
        self.splits = pd.read_csv(sp) if os.path.exists(sp) else pd.DataFrame(columns=["symbol", "date", "ratio"])
        self.d5 = S.ny(self.b5.index.get_level_values(0))[2]
        self.d1 = S.ny(self.b1.index.get_level_values(0))[2]
        self._ses = S.Sessions(self.b5, S.Splits(self.splits))
        self._cands = {}

    def days(self, tf: str) -> list:
        """The days the study trades on this timeframe."""
        if tf == "5m":
            return sorted(set(self.d5))[S.RVOL_DAYS:]
        return sorted(set(self.d1))[1:]          # the first 1-minute day is cut short by Yahoo's 30-day limit

    def candidates(self, day) -> list:
        out = set()
        for b, d, m in ((self.b5, self.d5, 5), (self.b1, self.d1, 1)):
            part = b[d == day]
            if len(part):
                c = S.stock_days(part, m, self._ses, first_day=day)
                out |= {i.split(" ")[0] for i in c.index.get_level_values("instrument").unique()}
        return sorted(out)

    def __call__(self, day: dt.date) -> DayData:
        syms = self.candidates(day)
        s5 = self.b5.index.get_level_values("symbol").isin(syms)
        s1 = self.b1.index.get_level_values("symbol").isin(syms) & (self.d1 == day)
        sp = self.splits[self.splits["symbol"].isin(syms)] if len(self.splits) else self.splits
        return DayData(day, self.b1[s1], self.b5[s5 & (self.d5 <= day)], sp,
                       int(self.b5.index.get_level_values("symbol").nunique()), len(syms), "cache")


# =============================================================================
# One day through the live API
# =============================================================================
def stock_days(data: DayData) -> dict:
    """{timeframe: the day's candidate stock-days}, from study.stock_days (stacked clock, traded prices)."""
    splits = S.Splits(data.splits if len(data.splits) else None)
    ses = S.Sessions(data.b5, splits)
    out = {}
    for tf, minutes in S.TIMEFRAMES.items():
        bars = data.b1 if tf == "1m" else data.b5
        if len(bars):
            bars = bars[S.ny(bars.index.get_level_values(0))[2] == data.day]
        out[tf] = S.stock_days(bars, minutes, ses, first_day=data.day) if len(bars) else S.stock_days(
            _empty_bars(), minutes, ses)
    return out


def real_clock(cands: pd.DataFrame) -> pd.DataFrame:
    """The stock-days on their real timestamps (live sees the day as it happened), with `_delist` on each
    stock-day's last bar: the inputs a live process sends."""
    f = cands[S.INPUTS].copy()
    f["_delist"] = S.delist_flags(cands)
    f.index = pd.MultiIndex.from_arrays([pd.DatetimeIndex(cands["real_time"]).tz_convert("UTC"),
                                         cands.index.get_level_values("instrument")], names=["timestamp", "instrument"])
    return f.sort_index()


@dataclasses.dataclass
class LiveRun:
    strategy: object
    log: pd.DataFrame
    values: pd.DataFrame       # the broker's columns per (timestamp, instrument), as live returned them
    equity: pd.Series          # the account after each cross-section
    trades: pd.DataFrame       # assembled from the fills live reported
    open: dict                 # trades still open at the end (none: every stock-day closes at its last bar)


TRADE_COLS = ["instrument", "entry_time", "exit_time", "qty", "entry_price", "exit_price", "pnl", "reason", "stop",
              "target"]


def live_run(frame: pd.DataFrame, variant: str, costs: str = COST) -> LiveRun:
    """The study's strategy, `strategy.live(universe=...)`, one `update` per timestamp: each bar as it closes."""
    insts = sorted(set(frame.index.get_level_values("instrument")))
    strat = S.make_strategy(max(1, len(insts)), variant, costs)
    live = strat.live(universe=insts)
    cols = list(frame.columns)
    arr = frame.to_numpy()
    ts = frame.index.get_level_values(0)
    names = frame.index.get_level_values(1)
    cuts = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1], True])
    rec_idx, rec_vals, eq_t, eq_v = [], [], [], []
    trades, open_ = [], {}
    broker = None
    for a, b in zip(cuts[:-1], cuts[1:]):
        t = ts[a]
        step = live.update(t, {names[i]: dict(zip(cols, arr[i])) for i in range(a, b)})
        eq_t.append(t)
        eq_v.append(step.equity)
        for inst, st in step.steps.items():
            v = st.values
            if broker is None:
                broker = list(v)
            rec_idx.append((t, inst))
            rec_vals.append([v[c] for c in broker])
            for fill in st.expected_fills:
                if fill["kind"] == "entry":
                    open_[inst] = {"instrument": inst, "entry_time": t, "qty": fill["qty"],
                                   "entry_price": fill["price"], "stop": v["stop"], "target": v["target"]}
                elif inst in open_:
                    tr = open_.pop(inst)
                    tr.update(exit_time=t, exit_price=fill["price"], pnl=fill["pnl"], reason=fill["kind"])
                    trades.append(tr)
    idx = pd.MultiIndex.from_tuples(rec_idx, names=["timestamp", "instrument"]) if rec_idx else None
    values = pd.DataFrame(rec_vals, columns=broker, index=idx) if rec_idx else pd.DataFrame()
    tr = pd.DataFrame(trades, columns=TRADE_COLS)
    return LiveRun(strat, live.log, values, pd.Series(eq_v, index=pd.Index(eq_t), dtype=float), tr, open_)


def _bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


def _same_trades(a: pd.DataFrame, b: pd.DataFrame) -> list:
    """Columns where two trade tables differ (floats bit for bit)."""
    if len(a) != len(b):
        return [f"{len(a)} trades against {len(b)}"]
    if not len(a):
        return []
    key = ["instrument", "entry_time"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    bad = []
    for c in ("instrument", "entry_time", "exit_time", "reason"):
        if list(a[c]) != list(b[c]):
            bad.append(c)
    for c in ("qty", "entry_price", "exit_price", "pnl", "stop"):
        if not _bits(np.abs(a[c].to_numpy(dtype=float)) if c == "qty" else a[c],
                     np.abs(b[c].to_numpy(dtype=float)) if c == "qty" else b[c]):
            bad.append(c)
    return bad


def check_backtest_of_log(run: LiveRun) -> list:
    """Weir's backtest of exactly what live received: the broker's columns on every bar, the account after every
    timestamp and the trades, bit for bit. Returns what differs (empty: equal)."""
    if not len(run.log):
        return []
    bt = run.strategy.backtest(run.log)
    bad = []
    if not bt.bars.index.equals(run.values.index):
        return ["the rows"]
    for c in run.values.columns:
        if not _bits(bt.bars[c], run.values[c]):
            bad.append(f"column {c}")
    if not _bits(bt.equity.to_numpy(), run.equity.to_numpy()):
        bad.append("account equity")
    t = bt.trades.copy()
    if len(t):
        t["stop"] = bt.bars["stop"].reindex(pd.MultiIndex.from_arrays([t["entry_time"], t["instrument"]])).to_numpy()
    else:
        t["stop"] = pd.Series(dtype=float)
    bad += [f"trades: {c}" for c in _same_trades(run.trades, t)]
    return bad


def study_backtest(cands: pd.DataFrame, variant: str, costs: str = COST) -> dict:
    """The study's own pipeline on the day's stock-days: eligible_panel, the setups, backtest on the stacked
    clock, trade_table; trade times put back on the real clock."""
    long, scan = S.eligible_panel(cands) if len(cands) else (cands, None)
    if not len(long):
        return {"long": long, "res": None, "setups": 0, "trades": pd.DataFrame(columns=TRADE_COLS + ["R", "R_gross"]),
                "eligible": np.zeros(0, dtype=bool)}
    sc = S.make_scanner(variant).backtest(long[S.INPUTS])
    res = S.backtest(long, variant, costs)
    tr = S.trade_table(res, long)
    stacked = tr.copy()                 # on the stacked clock, for the control's stop distances
    real = long["real_time"]
    if len(tr):
        for c in ("entry_time", "exit_time"):
            tr[c] = real.reindex(pd.MultiIndex.from_arrays([tr[c], tr["instrument"]])).to_numpy()
            tr[c] = pd.DatetimeIndex(tr[c]).tz_convert("UTC")
    return {"long": long, "res": res, "setups": int(sc["setup"].fillna(0).sum()), "trades": tr, "stacked": stacked,
            "eligible": sc["eligible"].fillna(0).to_numpy().astype(bool)}


def control(study: dict, variant: str, day: dt.date, runs: int, costs: str = COST) -> list:
    """study.py's random-entry control on this day: each run puts as many entries as the day really had on each
    traded stock-day, at random eligible bars of it, with stops at the day's real trades' distances. Returns
    [(run, P&L, sum of R, trades with an R)]."""
    long, res = study["long"], study["res"]
    plan = S.control_plan(res, study["eligible"]) if res is not None else []
    dists = S.stop_distances(study["stacked"], long) if plan else np.zeros(0)
    dists = dists[np.isfinite(dists) & (dists > 0)]
    if not plan or not len(dists):
        return [(k, 0.0, 0.0, 0) for k in range(runs)]
    vi = list(HEADLINE).index(variant)
    out = []
    for k in range(runs):
        rng = np.random.default_rng([S.SEED, day.toordinal(), vi, k])
        entry, ctl = S.control_entries(plan, dists, len(long), rng)
        r = S.backtest(long, HEADLINE[variant][1], costs, entries=entry, ctl_stop=ctl)
        pnl = float((r.bars["equity"].groupby(level="instrument").last() - S.SLEEVE).sum())
        tr = S.trade_table(r, long)
        R = tr["R"].to_numpy(dtype=float) if len(tr) else np.zeros(0)
        out.append((k, pnl, float(np.nansum(R)), int(np.isfinite(R).sum())))
    return out


def ledger_rows(day: dt.date, variant: str, run: LiveRun) -> pd.DataFrame:
    t = run.trades
    if not len(t):
        return pd.DataFrame(columns=LEDGER_COLS)
    qty = t["qty"].abs().to_numpy(dtype=float)
    risk = (t["entry_price"].to_numpy(dtype=float) - t["stop"].to_numpy(dtype=float)) * qty
    gross = (t["exit_price"].to_numpy(dtype=float) - t["entry_price"].to_numpy(dtype=float)) * qty
    hm = lambda x: [pd.Timestamp(v).tz_convert(TZ).strftime("%H:%M") for v in x]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "date": str(day), "run_id": "", "variant": variant, "symbol": [i.split(" ")[0] for i in t["instrument"]],
            "entry_time": hm(t["entry_time"]), "exit_time": hm(t["exit_time"]),
            "entry_price": t["entry_price"].to_numpy(dtype=float), "exit_price": t["exit_price"].to_numpy(dtype=float),
            "qty": qty, "stop": t["stop"].to_numpy(dtype=float), "target": t["target"].to_numpy(dtype=float),
            "reason": t["reason"].to_numpy(), "R": np.where(risk > 0, t["pnl"].to_numpy(dtype=float) / risk, np.nan),
            "pnl": t["pnl"].to_numpy(dtype=float), "R_gross": np.where(risk > 0, gross / risk, np.nan),
            "pnl_gross": gross})[LEDGER_COLS]


# =============================================================================
# The ledger
# =============================================================================
def _show(d: str) -> str:
    """A ledger directory for messages: relative to this folder when inside it."""
    try:
        r = os.path.relpath(d, HERE)
    except ValueError:            # Windows: another drive
        return d
    return d if r.startswith("..") else r


def _paths(d: str) -> dict:
    return {k: os.path.join(d, f"{k}.csv") for k in ("ledger", "days", "control", "revisions")}


def _read(path, cols) -> pd.DataFrame:
    if os.path.exists(path):
        text = {c: str for c in ("date", "run_id", "fingerprint", "engine_lib", "research_py", "weir_version", "python",
                                 "scan", "revised_utc", "row")}      # hashes stay text, even all digits
        return pd.read_csv(path, dtype=text, float_precision="round_trip")   # every digit back
    return pd.DataFrame(columns=cols)


def _committed(df: pd.DataFrame, days: pd.DataFrame) -> pd.Series:
    """Rows written by the run that days.csv records for their date (days.csv is the commit record)."""
    ok = set(zip(days["date"].astype(str), days["run_id"].astype(str)))
    return pd.Series([k in ok for k in zip(df["date"].astype(str), df["run_id"].astype(str))], index=df.index,
                     dtype=bool)


def load(ledger_dir: str) -> tuple:
    """(days, ledger, control) as committed: ledger and control rows count only when days.csv records their
    run for that date, so rows of a write cut short (a new day, or a re-run whose days.csv row never landed)
    are ignored."""
    p = _paths(ledger_dir)
    days = _read(p["days"], DAY_COLS)
    led, ctl = _read(p["ledger"], LEDGER_COLS), _read(p["control"], CONTROL_COLS)
    return days, led[_committed(led, days)], ctl[_committed(ctl, days)]


def check_fingerprint(ledger_dir: str, fp: str) -> None:
    if fp != PINNED_FINGERPRINT:
        raise Refused(f"the rules' fingerprint is {fp}, not the pre-registered {PINNED_FINGERPRINT}: the strategy, "
                      "its pipeline or the pre-registration's parameters changed. The shadow run tests the frozen "
                      "strategy, so nothing is appended. Restore them, or start a new ledger in another directory "
                      "with a new pre-registration.")
    days = _read(_paths(ledger_dir)["days"], DAY_COLS)
    have = sorted(set(days["fingerprint"].astype(str))) if len(days) else []
    if have and have != [fp]:
        raise Refused(f"the rules' fingerprint is {fp}, but the ledger was written under {', '.join(have)}; "
                      "nothing is appended")


class lock:
    """An OS lock on shadow/.lock (fcntl.flock, or msvcrt.locking on Windows), held for the whole run: a second
    run fails fast, and the lock goes with the process however it ends (SIGTERM, SIGKILL), so it never goes
    stale. The file itself stays and is never committed."""

    def __init__(self, ledger_dir: str):
        self.path = os.path.join(ledger_dir, ".lock")
        self.f = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            self.f = None
            raise Locked(f"the ledger is locked ({self.path}): another run is writing it") from None
        return self

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.close()            # releases the lock
            self.f = None
        return False


def _write_csv(df: pd.DataFrame, path: str) -> str:
    """Write to a unique temporary file next to `path`; returns its name (os.replace commits it)."""
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    with os.fdopen(fd, "w", newline="") as f:
        df.to_csv(f, index=False)
    os.chmod(tmp, 0o644)         # mkstemp makes it 0600
    return tmp


def write_day(ledger_dir: str, day: dt.date, trades: pd.DataFrame, day_row: dict, ctl: pd.DataFrame, say,
              reason: str = "re-run", now: pd.Timestamp | None = None) -> None:
    """Commit the day's rows. A day already in the ledger has its rows replaced, and the replaced rows go to
    revisions.csv (append-only) with `reason`. All files are written to temporary files first, then replaced
    with days.csv last: days.csv is the commit record, and readers ignore other rows without a days.csv row."""
    os.makedirs(ledger_dir, exist_ok=True)
    for name in os.listdir(ledger_dir):            # temporary files of a run that was killed (we hold the lock)
        if name.endswith(".tmp"):
            os.remove(os.path.join(ledger_dir, name))
    p = _paths(ledger_dir)
    days_old = _read(p["days"], DAY_COLS)
    stamp = (now if now is not None else pd.Timestamp.now(tz="UTC")).strftime("%Y-%m-%dT%H:%MZ")
    revised, out, replaced = [], {}, {}
    for key, new, cols in (("ledger", trades, LEDGER_COLS), ("control", ctl, CONTROL_COLS),
                           ("days", pd.DataFrame([day_row])[DAY_COLS], DAY_COLS)):
        old = days_old if key == "days" else _read(p[key], cols)
        ok = _committed(old, days_old) if key != "days" else pd.Series(True, index=old.index)
        mine = (old["date"].astype(str) == str(day)) & ok
        orphan = ~ok                                      # left by a write that was cut short: dropped
        if mine.any():
            replaced[key] = int(mine.sum())
            revised += [(stamp, str(day), f"{key}.csv", reason, json.dumps(r, default=str))
                        for r in old[mine].to_dict("records")]
        keep = old[~mine & ~orphan]
        df = pd.concat([x for x in (keep, new) if len(x)], ignore_index=True) if len(keep) or len(new) else new
        df = df.reindex(columns=cols)
        out[key] = df.sort_values("date", kind="stable") if len(df) else df
    tmps = {k: _write_csv(df, p[k]) for k, df in out.items()}
    if revised:
        rev = _read(p["revisions"], REVISION_COLS)
        new_rev = pd.DataFrame(revised, columns=REVISION_COLS)
        tmps["revisions"] = _write_csv(pd.concat([x for x in (rev, new_rev) if len(x)], ignore_index=True), p["revisions"])
    for k in ("revisions", "ledger", "control", "days"):     # days.csv last: the commit
        if k in tmps:
            os.replace(tmps[k], p[k])
    if replaced:
        say(f"   {day} was already in the ledger: replaced its rows (" + ", ".join(
            f"{k}.csv {n}" for k, n in replaced.items()) + f"); the old rows are in revisions.csv ({reason!r})")


# =============================================================================
# A day
# =============================================================================
def run_day(day: dt.date | None, fetcher, ledger_dir: str = LEDGER_DIR, *, now: pd.Timestamp | None = None,
            control_runs: int = CONTROL_RUNS, reason: str = "re-run", say=print) -> int:
    """One session through the live API into the ledger. Returns the exit code."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if day is None:
        today = now.tz_convert(TZ).date()
        if session(today) is None:
            say(f"{today}: not a session (NYSE is closed); nothing to do (pass --day for an earlier session)")
            return EXIT_OK
        day = latest_session(now)
    sess = session(day)
    if sess is None:
        say(f"{day}: not a session (NYSE is closed); nothing to do")
        return EXIT_OK
    if sess[1] > now:
        say(f"{day}: the session hasn't closed yet (it closes at {sess[1].tz_convert(TZ):%H:%M} New York)")
        return EXIT_DATA
    fp = fingerprint()
    try:
        check_fingerprint(ledger_dir, fp)
    except Refused as e:
        say(f"REFUSED: {e}")
        return EXIT_REFUSED
    try:
        with lock(ledger_dir):
            return _run_day(day, fetcher, ledger_dir, now, control_runs, reason, fp, say)
    except Locked as e:
        say(f"LOCKED: {e}")
        return EXIT_LOCKED
    except FetchError as e:
        say(f"NETWORK/DATA FAILURE: {e}")
        return EXIT_DATA
    except ParityError as e:
        bar = "!" * 100
        say(f"\n{bar}\nWEIR BUG: LIVE != BACKTEST on the same bars ({day}). The ledger is not written.\n{e}\n{bar}")
        return EXIT_PARITY


def _run_day(day, fetcher, ledger_dir, now, control_runs, reason, fp, say) -> int:
    say(f"BULL FLAG SHADOW RUN, {day} (rules fingerprint {fp})")
    t0 = time.time()
    data = fetcher(day)
    say(f"   data: {data.scan}, {data.scanned:,} stocks scanned, {data.candidates} candidates fetched "
        f"[{time.time() - t0:.0f} s]")
    cands = stock_days(data)
    nxt = [c for d, _, c in _sessions(day + dt.timedelta(days=1), day + dt.timedelta(days=10))]
    run_id = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")       # stamps every row this run writes
    row = {"date": str(day), "run_id": run_id, "scan": data.scan, "symbols_scanned": data.scanned,
           "quotes_missing": data.missing, "candidates": data.candidates, "empty_bars": data.empty,
           "fingerprint": fp, "run_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "control_runs": control_runs,
           "late": bool(nxt and now > nxt[0]), **provenance()}
    trades, ctl_rows, problems, summary = [], [], [], []
    for variant, (tf, sv) in HEADLINE.items():
        c = cands[tf]
        n_cand = c.index.get_level_values("instrument").nunique()
        run = live_run(real_clock(c), sv) if n_cand else None
        st = study_backtest(c, sv)
        n_el = st["long"].index.get_level_values("instrument").nunique() if len(st["long"]) else 0
        row[f"stock_days_{tf}"], row[f"eligible_{tf}"] = n_cand, n_el
        if run is not None:
            if run.open:
                problems.append(f"{variant}: {len(run.open)} trades still open after the last bar")
            problems += [f"{variant}, live vs backtest of the live log: {p}" for p in check_backtest_of_log(run)]
            problems += [f"{variant}, live vs study.py's backtest: {p}" for p in _same_trades(run.trades, st["trades"])]
            tr = ledger_rows(day, variant, run)
        else:
            if len(st["trades"]):
                problems.append(f"{variant}: the study's backtest traded with no live stock-days")
            tr = pd.DataFrame(columns=LEDGER_COLS)
        trades.append(tr)
        row[f"setups_{variant}"], row[f"trades_{variant}"] = st["setups"], len(tr)
        row[f"pnl_{variant}"] = float(tr["pnl"].sum()) if len(tr) else 0.0
        summary.append((variant, n_cand, n_el, st["setups"], tr))
        if not problems and control_runs:
            ctl_rows += [(str(day), run_id, variant, k, p, r, n)
                         for k, p, r, n in control(st, variant, day, control_runs)]
    if problems:
        raise ParityError("\n".join(f"   {p}" for p in problems))
    row["live_equals_backtest"] = True
    for variant, n_cand, n_el, setups, tr in summary:
        say(f"   {variant}: {n_cand} candidate stock-days, {n_el} eligible, {setups} setups, {len(tr)} trades, "
            f"P&L ${tr['pnl'].sum() if len(tr) else 0.0:+,.2f} ({COST})")
        for _, r in tr.iterrows():
            say(f"      {r['symbol']:<6} {r['entry_time']} ${r['entry_price']:.4g} (stop ${r['stop']:.4g}, target "
                f"${r['target']:.4g}) -> {r['exit_time']} ${r['exit_price']:.4g} {r['reason']:<6} {r['R']:+.2f} R "
                f"${r['pnl']:+,.2f}")
    say("   live == backtest, bit for bit: every broker column on every bar, the account and the trades (Weir's "
        "backtest of the live log, and study.py's pipeline)")
    led = (pd.concat([t for t in trades if len(t)], ignore_index=True) if any(len(t) for t in trades)
           else pd.DataFrame(columns=LEDGER_COLS)).assign(run_id=run_id)[LEDGER_COLS]
    write_day(ledger_dir, day, led, row, pd.DataFrame(ctl_rows, columns=CONTROL_COLS), say,
              reason, now)
    say(f"   written to {_show(ledger_dir)}/ [{time.time() - t0:.0f} s]" + ("  (a late run: after the next session's "
                                                                          "close)" if row["late"] else ""))
    return EXIT_OK


# =============================================================================
# The report
# =============================================================================
def _equity(per_day: pd.Series, K: float) -> pd.Series:
    start = pd.Series([K], index=[per_day.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, K + per_day.cumsum()])


def _sharpe(per_day: pd.Series, K: float) -> float:
    return stats(_equity(per_day, K), [], K, periods=S.PERIODS, freq=None)["sharpe"]


def reference_R(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["variant", "date", "symbol", "R"])


def counted_sessions(days: pd.DataFrame, now: pd.Timestamp) -> tuple:
    """(the sessions that count, the lost ones): every NYSE session from COUNT_FROM to the latest one closed by
    `now` (or the ledger's last day, if later), by Weir's calendar. A session with no days.csv row is lost: it
    counts toward the stopping rule as a session with no setups and no trades, so a failure, or runs that stopped
    altogether, can't push the stop back. Re-running it later (while Yahoo still serves its bars) fills it in,
    marked `late`."""
    done = sorted(d for d in days["date"].astype(str) if d >= COUNT_FROM)
    last = str(latest_session(now))
    if done and done[-1] > last:
        last = done[-1]
    if last < COUNT_FROM:
        return [], []
    cal = [str(d) for d, _, _ in _sessions(dt.date.fromisoformat(COUNT_FROM), dt.date.fromisoformat(last))]
    have = set(done)
    return cal, [d for d in cal if d not in have]


def stop_point(sessions: list, setups: dict) -> tuple:
    """(the sessions up to and including the first one where the stopping rule is met, stopped?)."""
    n = 0
    for i, d in enumerate(sessions):
        n += int(setups.get(d, 0))
        if i + 1 >= STOP_SESSIONS or n >= STOP_SETUPS:
            return sessions[:i + 1], True
    return list(sessions), False


def report(ledger_dir: str = LEDGER_DIR, say=print, now: pd.Timestamp | None = None) -> dict:
    """The counted sessions per variant, cut at its stopping point: trades, win rate, R, P&L, the Sharpe with
    Lo's interval, the random-entry control on the same sessions and the backtest's R; the verdict once a
    variant has stopped and only under the pinned fingerprint."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    days, led, ctl = load(ledger_dir)
    revisions = _read(_paths(ledger_dir)["revisions"], REVISION_COLS)
    ref = reference_R(REFERENCE)
    fp = fingerprint()
    say(f"BULL FLAG SHADOW RUN: the ledger in {_show(ledger_dir)}/ (rules fingerprint now {fp}, pre-registered "
        f"{PINNED_FINGERPRINT})")
    if not len(days):
        say("   no sessions yet")
        return {}
    early = sorted(d for d in days["date"].astype(str) if d < COUNT_FROM)
    if early:
        say(f"   {len(early)} sessions before {COUNT_FROM} (the pre-registration's start) are not counted: "
            f"{', '.join(early)}")
    sessions, lost = counted_sessions(days, now)
    days = days[days["date"].astype(str) >= COUNT_FROM]
    for col, what in (("weir_version", "Weir's version"), ("engine_lib", "the Rust engine library (none: Python)"),
                      ("research_py", "weir/research.py"), ("python", "Python")):
        vals = days[col].astype(str).unique() if col in days and len(days) else []
        if len(vals) > 1:
            first = days.groupby(days[col].astype(str))["date"].min().sort_values()
            say(f"   CHANGED across counted sessions: {what}: " + ", ".join(f"{v} from {d}" for v, d in first.items()))
    rv = revisions[revisions["date"].astype(str) >= COUNT_FROM] if len(revisions) else revisions
    if len(rv):
        g = rv.groupby(["date", "revised_utc", "reason"]).size()
        say("   revised counted sessions (old rows in revisions.csv): " + "; ".join(
            f"{d} at {t} ({r!r}, {n} rows)" for (d, t, r), n in g.items()))
    fps = sorted(set(days["fingerprint"].astype(str)))
    refused = [x for x in (f"the current rules' fingerprint is {fp}" if fp != PINNED_FINGERPRINT else None,
                           f"the ledger holds sessions under {', '.join(f for f in fps if f != PINNED_FINGERPRINT)}"
                           if any(f != PINNED_FINGERPRINT for f in fps) else None) if x]
    if refused:
        say(f"   REFUSED: no verdict, because {' and '.join(refused)}, not the pre-registered {PINNED_FINGERPRINT}")
    if not sessions:
        say(f"   no counted sessions yet (counting from {COUNT_FROM})")
        return {}
    say(f"   counted sessions {len(sessions)}, {sessions[0]} to {sessions[-1]}" + (
        f"; LOST (no ledger row, counted as sessions without trades): {', '.join(lost)}" if lost else "; none lost"))
    late = sorted(days.loc[days["late"].astype(str) == "True", "date"].astype(str)) if "late" in days else []
    if late:
        say(f"   run late (after the next session's close): {', '.join(late)}")
    out = {}
    for variant, (tf, _) in HEADLINE.items():
        setups_by = dict(zip(days["date"].astype(str), days[f"setups_{variant}"].astype(int)))
        used, stopped = stop_point(sessions, setups_by)
        dates = pd.DatetimeIndex(used)
        tr = led[(led["variant"] == variant) & led["date"].astype(str).isin(used)]
        c = ctl[(ctl["variant"] == variant) & ctl["date"].astype(str).isin(used)]
        d_used = days[days["date"].astype(str).isin(used)]
        setups = int(sum(setups_by.get(d, 0) for d in used))
        per_day = tr.groupby("date")["pnl"].sum()
        per_day.index = pd.DatetimeIndex(per_day.index)
        per_day = per_day.reindex(dates, fill_value=0.0)
        K = S.SLEEVE * max(1, int(d_used[f"eligible_{tf}"].max()) if len(d_used) else 1)
        s = stats(_equity(per_day, K), tr["pnl"].to_numpy(dtype=float), K, periods=S.PERIODS, freq=None)
        R = tr["R"].to_numpy(dtype=float)
        R = R[np.isfinite(R)]
        o = {"sessions": len(used), "lost": len([d for d in lost if d in used]), "setups": setups, "trades": len(tr),
             "win": float((tr["pnl"] > 0).mean() * 100) if len(tr) else math.nan,
             "avg_R": float(R.mean()) if len(R) else math.nan, "med_R": float(np.median(R)) if len(R) else math.nan,
             "pnl": float(tr["pnl"].sum()), "K": K, "sharpe": s["sharpe"], "sharpe_lo": s["sharpe_lo"],
             "sharpe_hi": s["sharpe_hi"], "last": used[-1]}
        say(f"\n   {variant} ({COST}): {len(used)} sessions ({o['lost']} lost), {setups} setups, {len(tr)} trades, win "
            f"{o['win']:.0f}%, avg R {o['avg_R']:+.2f} (median {o['med_R']:+.2f}), P&L ${o['pnl']:+,.0f} on "
            f"K=${K:,.0f}, Sharpe {o['sharpe']:+.2f} (Lo 95% CI {o['sharpe_lo']:+.2f} to {o['sharpe_hi']:+.2f})")
        # the random-entry control on the same sessions; a run whose Sharpe or average R is NaN counts as not beaten
        if len(c):
            runs = sorted(set(c["run"]))
            pv = c.pivot_table(index="date", columns="run", values="pnl", aggfunc="sum")
            pv.index = pd.DatetimeIndex(pv.index)
            pv = pv.reindex(index=dates, fill_value=0.0).fillna(0.0)
            sh = np.array([_sharpe(pv[k], K) for k in runs])
            g = c.groupby("run")[["sum_R", "n_R"]].sum()
            rr = (g["sum_R"] / g["n_R"].where(g["n_R"] > 0)).to_numpy(dtype=float)
            o["beats_sharpe"] = float(np.sum(sh < o["sharpe"]) / len(sh) * 100)
            o["beats_R"] = float(np.sum(rr < o["avg_R"]) / len(rr) * 100)
            med = lambda x: float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else math.nan  # noqa: E731
            say(f"      random-entry control ({len(runs)} runs on the same stock-days): Sharpe median {med(sh):+.2f}, "
                f"beaten by {o['beats_sharpe']:.1f}%; avg R median {med(rr):+.2f}, beaten by {o['beats_R']:.1f}% "
                f"(a NaN run counts as not beaten: {int(np.isnan(sh).sum())} Sharpes, {int(np.isnan(rr).sum())} R)")
        else:
            o["beats_sharpe"] = o["beats_R"] = 0.0
            say("      random-entry control: no runs (no trades)")
        # against the backtest's R distribution
        ref_R = ref.loc[ref["variant"] == variant, "R"].to_numpy(dtype=float)
        ref_R = ref_R[np.isfinite(ref_R)]
        o["vs_backtest"] = None
        if len(ref_R) and len(R):
            rng = np.random.default_rng(S.SEED)
            means = ref_R[rng.integers(0, len(ref_R), size=(BOOT, len(R)))].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            o["vs_backtest_pct"] = float((means < o["avg_R"]).mean() * 100)
            o["vs_backtest"] = "below" if o["avg_R"] < lo else "above" if o["avg_R"] > hi else "inside"
            say(f"      against the backtest ({len(ref_R)} trades, avg R {ref_R.mean():+.2f}): the average of {len(R)} "
                f"backtest trades drawn at random lies in {lo:+.2f} to {hi:+.2f} (95%); the shadow's {o['avg_R']:+.2f} "
                f"is {o['vs_backtest']} that range (above {o['vs_backtest_pct']:.0f}% of the draws)")
        o["stopped"] = stopped
        o["verdict"] = judge(o) if (stopped and not refused) else None
        say(f"      stopping rule: {len(used)}/{STOP_SESSIONS} sessions, {setups}/{STOP_SETUPS} setups: " + (
            f"STOPPED at {used[-1]} (later sessions are not used). Verdict: {o['verdict']}" if o["verdict"] else
            "stopped, but REFUSED: no verdict under other rules" if stopped else
            "running; these are interim numbers, not a verdict"))
        out[variant] = o
    return out


def judge(o: dict) -> str:
    """The pre-registered judgement (README, "Pre-registration"), applied once a variant has stopped: EDGE only
    if all three hold."""
    avg_ok = bool(o["avg_R"] > 0)
    lo_ok = bool(o["sharpe_lo"] > 0)
    ctl_ok = bool(o["beats_sharpe"] >= CONTROL_PCT)
    v = "EDGE" if (avg_ok and lo_ok and ctl_ok) else "NO EDGE"
    v += (f" (avg R {o['avg_R']:+.2f} > 0: {avg_ok}; Sharpe's Lo lower bound {o['sharpe_lo']:+.2f} > 0: {lo_ok}; "
          f"beats {o['beats_sharpe']:.1f}% of random runs >= {CONTROL_PCT}%: {ctl_ok})")
    if o.get("vs_backtest"):
        v += f"; average R {o['vs_backtest']} the backtest's range"
    return v


def backtest_reference(out: str, say=print) -> None:
    """Every trade of the study's backtest for the headline variants at COST, from the cached data (data/):
    the R distribution the shadow run is compared with."""
    b5 = S.load("5m")
    splits = S.Splits.load(os.path.join(S.DATA, "splits.csv"))
    ses = S.Sessions(b5, splits)
    rows = []
    for variant, (tf, sv) in HEADLINE.items():
        bars = b5 if tf == "5m" else S.load("1m")
        first = None
        if tf == "1m":
            first = sorted(set(S.ny(bars.index.get_level_values(0))[2]))[1]
        long, _ = S.eligible_panel(S.stock_days(bars, S.TIMEFRAMES[tf], ses, first_day=first))
        # a day with far fewer bars than usual is incomplete (Yahoo can cut the first request of its window
        # short): its missing bars would make flags that never traded, so it is left out
        per_day = pd.Series(S.ny(bars.index.get_level_values(0))[2]).value_counts()
        full = lambda d: session(d)[1].tz_convert(TZ).hour == 16    # noqa: E731  not an early close
        short = sorted(d for d, n in per_day.items()
                       if n < 0.75 * per_day.median() and (first is None or d >= first) and full(d))
        if short:
            day = S.day_of(long.index.get_level_values("instrument").unique())
            long = long[long.index.get_level_values("instrument").isin(day.index[~day.dt.date.isin(short)])]
            say(f"   {variant}: left out {len(short)} days with incomplete bars: {', '.join(map(str, short))}")
        tr = S.trade_table(S.backtest(long, sv, COST), long)
        for _, r in tr.iterrows():
            sym, day = r["instrument"].split(" ")
            rows.append((variant, day, sym, r["R"], r["pnl"]))
        say(f"   {variant}: {len(tr)} backtest trades on {S.day_of(long.index.get_level_values('instrument').unique()).nunique()} "
            f"days, avg R {np.nanmean(tr['R']):+.2f} (median {np.nanmedian(tr['R']):+.2f}, {COST})")
    pd.DataFrame(rows, columns=["variant", "date", "symbol", "R", "pnl"]).to_csv(out, index=False)
    say(f"   written to {out}")


# =============================================================================
# The daily run (shadow_daily.sh): the latest session, then a backfill, and a markdown summary
# =============================================================================
def engine_name() -> str:
    from weir import engine_rust
    return "rust" if engine_rust.available() else "python"


def _md_day(day: str, days: pd.DataFrame, led: pd.DataFrame) -> list:
    r = days[days["date"].astype(str) == day]
    if not len(r):
        return [f"No ledger row for {day}."]
    r = r.iloc[0]
    out = [f"Scan: {r['scan']}, {int(r['symbols_scanned']):,} stocks scanned, {int(r['candidates'])} candidates fetched, "
           f"{int(r['empty_bars'])} without bars. Parity: live == backtest bit for bit: **{r['live_equals_backtest']}**.",
           "", "| variant | candidate stock-days | eligible | setups | trades | P&L (1c/share) | avg R |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for variant, (tf, _) in HEADLINE.items():
        t = led[(led["date"].astype(str) == day) & (led["variant"] == variant)]
        R = t["R"].to_numpy(dtype=float)
        avg = f"{np.nanmean(R):+.2f}" if np.isfinite(R).any() else "-"
        out.append(f"| {variant} | {int(r[f'stock_days_{tf}'])} | {int(r[f'eligible_{tf}'])} | "
                   f"{int(r[f'setups_{variant}'])} | {len(t)} | ${t['pnl'].sum() if len(t) else 0.0:+,.2f} | {avg} |")
    t = led[led["date"].astype(str) == day]
    if len(t):
        out += ["", "| variant | symbol | entry | exit | exit reason | R | P&L |", "|---|---|---|---|---|---:|---:|"]
        out += [f"| {x['variant']} | {x['symbol']} | {x['entry_time']} ${x['entry_price']:.4g} | {x['exit_time']} "
                f"${x['exit_price']:.4g} | {x['reason']} | {x['R']:+.2f} | ${x['pnl']:+,.2f} |" for _, x in t.iterrows()]
    return out


def daily(fetcher, ledger_dir: str, *, day: dt.date | None = None, now: pd.Timestamp | None = None,
          summary: str | None = None, engine: str | None = None, control_runs: int = CONTROL_RUNS,
          say=print) -> tuple:
    """The scheduled run: the latest completed session (or `day`), then every session from COUNT_FROM up to it
    with no days.csv row that Yahoo still serves (29 days), oldest first; sessions older than that stay lost.
    A session already in the ledger is not run again, so a second run the same day is a no-op. Returns (exit
    code, the session the run was for, whether anything was written); writes a markdown summary to `summary`."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    engine = engine or engine_name()
    today = now.tz_convert(TZ).date()
    target = day if day is not None else latest_session(now)
    log, results, notes = [], [], []
    collect = lambda s="": (log.append(s), say(s))  # noqa: E731
    if session(today) is None and day is None:
        notes.append(f"{today} is not a session (NYSE closed); checked the ledger for {target} and the backfill.")
    have = set(load(ledger_dir)[0]["date"].astype(str))
    todo = []
    if session(target) is None:
        notes.append(f"{target} is not a session: nothing to run.")
    elif str(target) in have:
        notes.append(f"{target} is already in the ledger: nothing to do (a no-op; `--day {target} --reason ...` "
                     "re-runs it as a recorded revision).")
    else:
        todo.append(target)
    lost_old, backfill = [], []
    if session(target) is not None and str(target) > COUNT_FROM:
        for d, _, _ in _sessions(dt.date.fromisoformat(COUNT_FROM), target - dt.timedelta(days=1)):
            if str(d) in have:
                continue
            (backfill if now - pd.Timestamp(d, tz=TZ) <= pd.Timedelta(days=29) else lost_old).append(d)
    todo += backfill
    for d in todo:
        collect(f"--- {d}{' (backfill)' if d in backfill else ''}")
        code = run_day(d, fetcher, ledger_dir, now=now, control_runs=control_runs, say=collect)
        results.append((d, code))
    codes = [c for _, c in results]
    code = (EXIT_PARITY if EXIT_PARITY in codes else EXIT_DATA if EXIT_DATA in codes else
            next((c for c in codes if c), EXIT_OK))
    days, led, _ = load(ledger_dir)
    rep = []
    report(ledger_dir, say=lambda s="": rep.append(s), now=now)
    md = [f"## Bull flag shadow run: {target}", "",
          f"Engine: **{engine}**; Python {sys.version.split()[0]}, Weir {provenance()['weir_version']}. Rules "
          f"fingerprint {fingerprint()} (pre-registered {PINNED_FINGERPRINT}). "
          f"Run at {now:%Y-%m-%d %H:%M} UTC. Result: **{'OK' if code == 0 else f'FAILED (exit {code})'}**."]
    md += [""] + [f"- {n}" for n in notes] if notes else []
    for d, c in results:
        md += ["", f"### {d}{' (backfill)' if d in backfill else ''}: "
               + ("ok" if c == 0 else f"FAILED, exit {c}"), ""]
        md += _md_day(str(d), days, led) if c == 0 else ["```text"] + [x for x in log if x][-15:] + ["```"]
    failed = [str(d) for d, c in results if c]
    lost = [str(d) for d in lost_old] + [x for x in failed if x != str(target)]
    md += ["", "### Lost and backfilled sessions", "",
           f"- Backfilled: {', '.join(str(d) for d, c in results if c == 0 and d in backfill) or 'none'}",
           f"- Lost (beyond Yahoo's 30 days, or failed today): {', '.join(lost) or 'none'}"]
    md += ["", "### Cumulative report", "", "```text"] + rep + ["```"]
    text = "\n".join(md) + "\n"
    if summary:
        with open(summary, "w", encoding="utf-8") as f:
            f.write(text)
    say(text)
    return code, target, any(c == 0 for c in codes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--day", help="the session, YYYY-MM-DD (default: the latest completed NYSE session)")
    ap.add_argument("--report", action="store_true", help="the ledger so far, against the pre-registered judgement")
    ap.add_argument("--full-scan", action="store_true", help="scan every stock's 5-minute bars, not the screener")
    ap.add_argument("--cache", action="store_true", help="replay a day from the study's cached data/ (no network)")
    ap.add_argument("--ledger", default=LEDGER_DIR, help="the ledger directory (default: shadow/)")
    ap.add_argument("--daily", action="store_true", help="the scheduled run: the latest session, a backfill and a "
                    "markdown summary (shadow_daily.sh calls it)")
    ap.add_argument("--summary", help="--daily: write the markdown summary to this file")
    ap.add_argument("--reason", default="re-run", help="why a day already in the ledger is run again (revisions.csv)")
    ap.add_argument("--fingerprint", action="store_true", help="print the rules' fingerprint")
    ap.add_argument("--backtest-reference", action="store_true",
                    help="write shadow/backtest_R.csv from the study's cached data/")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    say = lambda s="": print(s, flush=True)  # noqa: E731
    if a.fingerprint:
        say(fingerprint())
        return 0
    if a.backtest_reference:
        backtest_reference(REFERENCE, say)
        return 0
    if a.report:
        report(a.ledger, say)
        return 0
    try:
        day = dt.date.fromisoformat(a.day) if a.day else None
    except ValueError:
        say(f"--day {a.day!r}: expected YYYY-MM-DD")
        return EXIT_SETUP
    try:
        calendar()
        fetcher = Cached() if a.cache else Yahoo(full_scan=a.full_scan, say=say)
    except ImportError as e:
        say(f"MISSING PACKAGE: {e}. Install them with `pip install numpy pandas requests exchange_calendars`")
        return EXIT_SETUP
    except Exception as e:   # noqa: BLE001  the calendar package missing (CalendarError) or data/ missing
        say(f"SETUP FAILURE: {type(e).__name__}: {e}")
        return EXIT_SETUP
    if a.daily:
        code, target, wrote = daily(fetcher, a.ledger, day=day, summary=a.summary, say=say)
        if a.summary:
            with open(a.summary + ".day", "w") as f:       # for shadow_daily.sh: the session, and if anything changed
                f.write(f"{target} {int(wrote)}\n")
        return code
    return run_day(day, fetcher, a.ledger, reason=a.reason, say=say)


if __name__ == "__main__":
    sys.exit(main())
