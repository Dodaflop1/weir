"""Post-earnings drift on synthetic stocks, joined correctly and joined naively (design 0023, §7.2).

Each quarter every stock reports 25 to 45 sessions after the quarter ends,
either before the open (08:00 New York) or after the close (16:05). The
surprise moves the next open by 3% per unit and then drifts for 40 sessions,
0.15% per unit on the first and 8% less on each one after (about 1.8% per
unit in all). The data plants that drift, so the correct Sharpe is
high: the point is the gap between the joins.

The rule: long a stock whose latest surprise is above +1 and short one below
-1, for 40 sessions after it becomes visible, each stock in its own equal
sleeve. In Weir the reports are an event input with their real timestamps,

    eps: Events(actual=Ratio, estimate=Ratio, bar="session", calendar=SESSIONS, period=True, vintage="pit")

on daily bars stamped at each session's open, so a row ends at the 16:00
close: a report at 16:05 is visible on the next session's row and fills at
the open after that, which is what a live process sees.

Two naive joins, built in pandas as people build them:

- **joined on the period's end**: each report on the first bar after the
  quarter it describes ends, weeks before anyone knew it;
- **a date read as 00:00**: the report's date, as `pd.to_datetime` reads it,
  so a 16:05 report is visible all day before it came out.

The script also builds Weir's join in pandas with the same rule (each report
on the first row whose 16:00 close is at or after its time) and checks that it
is the same column, bit for bit, and shows Weir's W0918 warning on the
midnight table.

The market is synthetic (weekdays, no holidays), so the calendar is a plain
`Calendar` with New York's regular hours; real NYSE data would use
`calendar="XNYS"` (`pip install weir-signals[calendars]`).

    python examples/earnings_drift.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import (Bool, Calendar, Events, Orders, Price, Ratio, Time, WeirWarning, bars_since, percent_of_equity,  # noqa: E402
                  signal, strategy, where)

N, SESSIONS_N, HOLD, SEED = 100, 2520, 40, 3
NY = "America/New_York"
SESSIONS = Calendar(NY, {d: ("09:30", "16:00") for d in range(5)}, name="weekdays 09:30-16:00 New York")
JUMP, DRIFT, DECAY = 0.03, 0.0015, 0.92


@strategy(size=percent_of_equity(95), capital=100_000.0, sleeves=N)
def drift(t: Time, open: Price, high: Price, low: Price, close: Price,
          eps: Events(actual=Ratio, estimate=Ratio, bar="session", calendar=SESSIONS, period=True,
                      vintage="pit")) -> Orders:
    surprise = eps.first(eps.actual) - eps.first(eps.estimate)   # the newest quarter, as first reported
    fresh = bars_since(eps.arrived) < HOLD                        # sessions since a report became visible
    side = where(surprise > 1.0, 1.0, where(surprise < -1.0, -1.0, 0.0))
    return Orders(entry=where(eps.arrived, side, 0.0), exit=~fresh)


@strategy(size=percent_of_equity(95), capital=100_000.0, sleeves=N)
def naive(t: Time, open: Price, high: Price, low: Price, close: Price, surprise: Ratio, arrived: Bool,
          fresh: Bool) -> Orders:
    side = where(surprise > 1.0, 1.0, where(surprise < -1.0, -1.0, 0.0))
    return Orders(entry=where(arrived, side, 0.0), exit=~fresh)


@signal
def surprise(t: Time, close: Price,
             eps: Events(actual=Ratio, estimate=Ratio, bar="session", calendar=SESSIONS, period=True,
                         vintage="pit")) -> Ratio:
    return eps.first(eps.actual) - eps.first(eps.estimate)


@signal
def surprise_from_dates(t: Time, close: Price,
                        eps: Events(actual=Ratio, estimate=Ratio, bar="session", calendar=SESSIONS, period=True,
                                    vintage="pit")) -> Ratio:
    return eps.first(eps.actual) - eps.first(eps.estimate)


# --- the synthetic market ----------------------------------------------------------------------------------------
def market(seed: int = SEED) -> tuple:
    """(bars: a long frame indexed by (t, instrument), stamped at 09:30 New York; reports: one row per report,
    with its local date, `after_close` and `known_at`)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=SESSIONS_N)
    opens = (days + pd.Timedelta(hours=9, minutes=30)).tz_localize(NY).tz_convert("UTC")
    quarter_ends = pd.date_range("2014-12-31", days[-1], freq="QE")
    frames, reports = [], []
    for j in range(N):
        gap = 0.004 * rng.standard_normal(SESSIONS_N)
        intraday = 0.0002 + 0.012 * rng.standard_normal(SESSIONS_N)
        for q in quarter_ends:
            d = int(np.searchsorted(days, q, side="right")) + int(rng.integers(25, 46))
            if d >= SESSIONS_N:
                continue
            after = bool(rng.random() < 0.5)
            s = float(rng.standard_normal())
            first = d + 1 if after else d                     # the first session that trades on it
            if first < SESSIONS_N:
                gap[first] += JUMP * s
                k = np.arange(min(HOLD, SESSIONS_N - first))
                intraday[first:first + len(k)] += DRIFT * s * DECAY ** k
            estimate = float(rng.normal(1.0, 0.3))
            local = days[d] + (pd.Timedelta(hours=16, minutes=5) if after else pd.Timedelta(hours=8))
            reports.append({"instrument": f"S{j:02d}", "period": q, "date": days[d].date(), "after_close": after,
                            "known_at": local.tz_localize(NY).tz_convert("UTC"), "actual": estimate + s,
                            "estimate": estimate})
        open_ = 50.0 * np.exp(np.cumsum(gap + np.r_[0.0, intraday[:-1]]))
        close = open_ * np.exp(intraday)
        wick = np.abs(0.004 * rng.standard_normal(SESSIONS_N))
        frames.append(pd.DataFrame({"t": opens, "instrument": f"S{j:02d}", "open": open_, "close": close,
                                    "high": np.maximum(open_, close) * (1 + wick),
                                    "low": np.minimum(open_, close) * (1 - wick)}))
    bars = pd.concat(frames).set_index(["t", "instrument"]).sort_index()
    return bars, pd.DataFrame(reports).sort_values("known_at", kind="stable").reset_index(drop=True)


# --- the joins, in pandas ----------------------------------------------------------------------------------------
def join(bars: pd.DataFrame, reports: pd.DataFrame, visible_from: pd.Series, on: str) -> pd.DataFrame:
    """Each report on the first row whose time `on` ("end": the 16:00 close; "start": the 09:30 open) is at or
    after `visible_from`: the surprise held from there, `arrived` on that row and `fresh` for HOLD sessions."""
    out = []
    rep = reports.assign(v=visible_from.to_numpy(), s=(reports["actual"] - reports["estimate"]).to_numpy())
    for inst, b in bars.groupby(level="instrument", sort=False):
        t = b.index.get_level_values("t")
        key = t + pd.Timedelta(hours=6, minutes=30) if on == "end" else t
        r = rep[rep["instrument"] == inst].sort_values(["v", "period"], kind="stable")
        row = np.searchsorted(key.to_numpy(), r["v"].to_numpy().astype(key.to_numpy().dtype), side="left")
        s = np.full(len(b), np.nan)
        arrived = np.zeros(len(b), dtype=bool)
        last = np.full(len(b), -10 ** 9)
        newest = None
        for k, (i, q, v) in enumerate(zip(row, r["period"], r["s"])):
            if i >= len(b):
                continue
            arrived[i] = True
            last[i] = i
            if newest is None or q > newest:          # a new quarter's first print; older ones don't replace it
                newest = q
                s[i:] = v
        last = np.maximum.accumulate(last)
        out.append(pd.DataFrame({"surprise": s, "arrived": arrived, "fresh": (np.arange(len(b)) - last) < HOLD},
                                index=b.index))
    return pd.concat(out).loc[bars.index]


def main() -> dict:
    bars, reports = market()
    table = reports[["instrument", "known_at", "actual", "estimate", "period"]]
    rows = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the data checks (W0930-W0934) on synthetic wicks
        res = drift.backtest(bars, eps=table)
        rows["weir"] = res
        midnight = pd.to_datetime(reports["date"]).dt.tz_localize(NY).dt.tz_convert("UTC")
        quarter = (reports["period"] + pd.Timedelta(days=1)).dt.tz_localize(NY).dt.tz_convert("UTC")
        rows["period"] = naive.backtest(bars.join(join(bars, reports, quarter, "start")))
        rows["midnight"] = naive.backtest(bars.join(join(bars, reports, midnight, "start")))
        oracle = join(bars, reports, reports["known_at"], "end")["surprise"]
        weir_s = surprise.backtest(bars, eps=table)
    same = np.array_equal(weir_s.to_numpy(), oracle.to_numpy(), equal_nan=True)

    after = reports["after_close"].to_numpy()
    print(f"{N} synthetic stocks, {SESSIONS_N:,} sessions, {len(reports):,} reports "
          f"({after.mean():.0%} after the close)")
    names = {"weir": "Weir: visible from its known_at", "period": "naive: joined on the period's end",
             "midnight": "naive: a date read as 00:00"}
    print(f"  {'join':36s} {'Sharpe (95% CI)':>24s} {'return':>8s} {'trades':>7s}")
    out = {}
    for key in ("weir", "period", "midnight"):
        s = rows[key].stats(periods=252, freq="B")
        out[key] = s
        print(f"  {names[key]:36s} {s['sharpe']:+6.2f} ({s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}) "
              f"{s['return_pct']:+7.0f}% {s['trades']:7d}")
    print(f"  Weir's surprise equals the pandas join on each row's 16:00 close, bit for bit: {same}")

    ev = res.events["eps"]
    ny = ev.assign(known=ev["known_at"].dt.tz_convert(NY), on=ev["visible_on"].dt.tz_convert(NY))
    late = ny[ny["known"].dt.hour == 16].iloc[0]
    early = ny[ny["known"].dt.hour == 8].iloc[0]
    for what, e in (("after the close", late), ("before the open", early)):
        print(f"  a report {what} ({e['known']:%a %Y-%m-%d %H:%M}) is visible on the {e['on']:%a %Y-%m-%d} row "
              f"and fills at the next session's open")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surprise_from_dates.backtest(bars, eps=table.assign(known_at=pd.to_datetime(reports["date"])))
    w = [str(c.message) for c in caught if issubclass(c.category, WeirWarning) and "W0918" in str(c.message)]
    print(f"  the same table with its dates as pandas midnights: {w[0].split(':')[0] if w else 'no warning'}"
          f" ({w[0].split(': ', 1)[1][:60] if w else ''}...)")
    return out


if __name__ == "__main__":
    main()
