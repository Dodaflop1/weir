"""The VIX as a signal, and the three ways its time stamp leaks (design 0041, phase 0; design 0023).

The VIX is computed from S&P 500 option prices, which trade until 16:15 New
York time, 15 minutes after stocks close. Cboe's daily history file gives one
close per *date*. Weir reads it as an event input:

    vol: Events(vix=Price, bar="session", calendar="XNYS", dates="end", tz="America/New_York")

- `dates="end", tz="America/New_York"`: a date means the end of that day in
  New York, so day D's close is known at midnight after D;
- `bar="session", calendar="XNYS"`: a daily row ends at its session's 16:00
  close (13:00 on a half day). Daily bars labelled by date are stamped at their
  session's open first, with `weir.calendars.restamp_daily(bars, "XNYS")`.

Day D's 16:00 row ends before D's VIX exists, so the value first shows on day
D+1's row (the next session's: Monday's for a Friday close). A strategy
decides at D+1's close and fills at the open of the session after, D+2.
Stamping the real publication time, 16:15, gives the same trades here (a
signal that reads `vol.age` or `vol.known_at` would see the difference).

The rule here: long the index from the next open while the VIX closed below
its previous close (`vol.vix < lag(vol.vix, 1)`, two VIX closes, on the
event clock), flat otherwise. The data is synthetic and plants two things a
real VIX has: it falls on days the index rises, and its last 15 minutes carry
news the index's next session continues. So the leaks have something to find:

- **a 16:00 stamp** on a 16:15 number: Weir can't know the stamp is wrong, so
  day D's value shows on day D's row, 15 minutes before it existed;
- **dates left as pandas midnights**: 00:00 on D is before D's close, so day
  D's value shows on day D's row, as with the 16:00 stamp (on a half day,
  which closes at 13:00, the 16:00 stamp happens to be late enough, and the
  midnight isn't). Weir flags the midnights (W0918);
- **close-to-close returns with `signal.shift(1)`**, the usual pandas
  backtest: day D's VIX decides the return from D's 16:00 close to D+1's, so
  it trades at a close 15 minutes before the number existed;
- **the same-day join in pandas**: day D's VIX decides day D's trade, from its
  open: the classic lookahead, which Weir can't express (an order fills at the
  next open, and a market-on-close exit can't read a value published during
  the bar).

The synthetic market trades on weekdays with no holidays, so it uses a plain
`Calendar` with New York's regular hours. With real data:

    python examples/vix_regime.py --csv VIX_History.csv --bars spy.csv

`--csv`: Cboe's VIX history (`DATE,OPEN,HIGH,LOW,CLOSE`, dates as
MM/DD/YYYY), downloaded by you from cboe.com; it isn't committed here, since
Cboe's terms weren't checked for redistribution. `--bars`: daily bars of the
index or an ETF (`date,open,high,low,close`). The real path uses
`calendar="XNYS"`, which needs `pip install weir-signals[calendars]`.

    python examples/vix_regime.py
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import (Calendar, Costs, Events, Orders, Price, Time, WeirWarning, lag, percent_of_equity,  # noqa: E402
                  strategy, where)
from weir.calendars import restamp_daily  # noqa: E402

NY = "America/New_York"
WEEKDAYS = Calendar(NY, {d: ("09:30", "16:00") for d in range(5)}, name="weekdays 09:30-16:00 New York")
COSTS = Costs(commission_pct=0.01)


def make(calendar, **when):
    """The strategy, for a calendar and a way of reading `known_at` (`dates="end", tz=...` or nothing)."""
    @strategy(size=percent_of_equity(95), costs=COSTS)
    def vol_falling(t: Time, open: Price, high: Price, low: Price, close: Price,
                    vol: Events(vix=Price, bar="session", calendar=calendar, **when)) -> Orders:
        calmer = vol.vix < lag(vol.vix, 1)          # the last VIX close below the one before it
        return Orders(entry=where(calmer, 1.0, 0.0), exit=~calmer)
    return vol_falling


# --- data ----------------------------------------------------------------------------------------------------
def synthetic(n: int = 2520, seed: int = 11) -> tuple:
    """Daily index bars labelled by date, and a VIX close per date (as Cboe's file has them)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n)
    late = 0.003 * rng.standard_normal(n)                  # 16:00 to 16:15: index futures keep trading
    intraday = 0.0001 + 0.009 * rng.standard_normal(n)
    gap = 0.003 * rng.standard_normal(n)
    gap[1:] += late[:-1]                                    # the late move shows in the next open
    intraday[1:] += 0.25 * late[:-1]                        # and the next session continues it
    open_ = 2000.0 * np.exp(np.cumsum(gap + np.r_[0.0, intraday[:-1]]))
    close = open_ * np.exp(intraday)
    wick = np.abs(0.003 * rng.standard_normal(n))
    bars = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + wick),
                         "low": np.minimum(open_, close) * (1 - wick), "close": close},
                        index=pd.DatetimeIndex(dates, name="date"))
    log_vix = np.empty(n)
    log_vix[0] = np.log(16.0)
    for d in range(1, n):
        log_vix[d] = (log_vix[d - 1] + 0.03 * (np.log(16.0) - log_vix[d - 1]) - 5.0 * (intraday[d] + late[d])
                      + 0.03 * rng.standard_normal())
    vix = pd.DataFrame({"date": dates.date, "vix": np.round(np.exp(log_vix), 2)})
    return bars, vix


def cboe(csv: str, bars_csv: str) -> tuple:
    v = pd.read_csv(csv)
    v.columns = [c.strip().upper() for c in v.columns]
    vix = pd.DataFrame({"date": pd.to_datetime(v["DATE"], format="%m/%d/%Y").dt.date, "vix": v["CLOSE"].astype(float)})
    b = pd.read_csv(bars_csv)
    b.columns = [c.strip().lower() for c in b.columns]
    bars = pd.DataFrame({c: b[c].astype(float).to_numpy() for c in ("open", "high", "low", "close")},
                        index=pd.DatetimeIndex(pd.to_datetime(b["date"]).dt.normalize(), name="date"))
    vix = vix[(vix["date"] >= bars.index[0].date()) & (vix["date"] <= bars.index[-1].date())]
    return bars, vix


# --- the joins -----------------------------------------------------------------------------------------------
def _sharpe(ret: np.ndarray) -> dict:
    r = pd.Series(ret)
    daily = float(r.mean() / r.std())
    sr, se = daily * np.sqrt(252), float(np.sqrt((1 + daily ** 2 / 2) / len(r) * 252))   # Lo's error, as stats()
    return {"sharpe": sr, "sharpe_lo": sr - 1.96 * se, "sharpe_hi": sr + 1.96 * se,
            "return_pct": float((np.prod(1 + ret) - 1) * 100)}


def _calmer(bars: pd.DataFrame, vix: pd.DataFrame) -> np.ndarray:
    """Day D's VIX close below day D-1's, on each date's row (a plain pandas join on the date)."""
    v = pd.Series(vix["vix"].to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(vix["date"])))
    v = v.reindex(bars.index.tz_localize(None) if bars.index.tz is not None else bars.index)
    return (v < v.shift(1)).to_numpy()


def same_day(bars: pd.DataFrame, vix: pd.DataFrame) -> dict:
    """The pandas lookahead: day D's VIX decides day D's trade, from D's open to D's close."""
    cost = 2 * COSTS.commission_pct / 100
    return _sharpe(np.where(_calmer(bars, vix), bars["close"].to_numpy() / bars["open"].to_numpy() - 1.0 - cost, 0.0))


def close_to_close(bars: pd.DataFrame, vix: pd.DataFrame) -> dict:
    """The usual pandas backtest: position = signal.shift(1), times close-to-close returns. Day D's VIX (16:15)
    decides the return from D's 16:00 close to D+1's close. Costs on each change of position."""
    pos = pd.Series(_calmer(bars, vix).astype(float)).shift(1).fillna(0.0).to_numpy()
    ret = pd.Series(bars["close"].to_numpy()).pct_change().fillna(0.0).to_numpy()
    turn = np.abs(np.diff(np.r_[0.0, pos]))
    return _sharpe(pos * ret - turn * COSTS.commission_pct / 100)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", help="Cboe's VIX history file (default: synthetic data)")
    ap.add_argument("--bars", help="daily bars to trade, with --csv: date,open,high,low,close")
    args = ap.parse_args(argv)
    if args.csv:
        if not args.bars:
            raise SystemExit("--csv needs --bars: the daily bars the strategy trades (an index or an ETF)")
        bars, vix = cboe(args.csv, args.bars)
        calendar, label = "XNYS", "Cboe VIX"
    else:
        bars, vix = synthetic()
        calendar, label = WEEKDAYS, "synthetic VIX"
    sessions = restamp_daily(bars, calendar)                 # each date's row at its session's open
    local = pd.to_datetime(vix["date"])
    tables = {
        "dates": vix[["date", "vix"]].rename(columns={"date": "known_at"}),
        "16:15": pd.DataFrame({"known_at": (local + pd.Timedelta(hours=16, minutes=15)).dt.tz_localize(NY),
                               "vix": vix["vix"].to_numpy()}),
        "16:00": pd.DataFrame({"known_at": (local + pd.Timedelta(hours=16)).dt.tz_localize(NY),
                               "vix": vix["vix"].to_numpy()}),
        "midnight": pd.DataFrame({"known_at": local, "vix": vix["vix"].to_numpy()}),
    }
    by_dates, by_time = make(calendar, dates="end", tz=NY), make(calendar)
    out, notes = {}, {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = {"dates": by_dates.backtest(sessions, vol=tables["dates"])}
        for key in ("16:15", "16:00"):
            res[key] = by_time.backtest(sessions, vol=tables[key])
        n_before = len(caught)
        try:
            res["midnight"] = by_time.backtest(sessions, vol=tables["midnight"])
        except ValueError as e:                              # if midnights are ever refused, say so
            notes["midnight"] = str(e).split(":")[0]
        w0918 = [str(c.message) for c in caught[n_before:]
                 if issubclass(c.category, WeirWarning) and "W0918" in str(c.message)]
    names = {"dates": 'Weir, dates="end", tz="America/New_York"', "16:15": "Weir, stamped 16:15 New York",
             "16:00": "Weir, stamped 16:00 (a wrong stamp)", "midnight": "Weir, dates as pandas midnights",
             "shift": "pandas, close to close with signal.shift(1)",
             "same_day": "pandas, the same day's VIX from its open"}
    print(f"{label}: {len(sessions):,} sessions, {len(vix):,} closes")
    print(f"  {'join':44s} {'Sharpe (95% CI)':>24s} {'return':>8s}")
    for key in ("dates", "16:15", "16:00", "midnight"):
        if key in notes:
            print(f"  {names[key]:44s} refused: {notes[key]}")
            continue
        s = res[key].stats(periods=252, freq="B")
        out[key] = s
        print(f"  {names[key]:44s} {s['sharpe']:+6.2f} ({s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}) "
              f"{s['return_pct']:+7.0f}%")
    for key, fn in (("shift", close_to_close), ("same_day", same_day)):
        out[key] = s = fn(bars, vix)
        print(f"  {names[key]:44s} {s['sharpe']:+6.2f} ({s['sharpe_lo']:+.2f} to {s['sharpe_hi']:+.2f}) "
              f"{s['return_pct']:+7.0f}%")
    same = res["dates"].bars.equals(res["16:15"].bars)
    print(f"  dates=\"end\" and 16:15 stamps give the same bars: {same}")
    if w0918:
        print(f"  dates as pandas midnights: {w0918[0].split(':')[0]}, {w0918[0].split(': ', 2)[2][:70]}...")

    ev = res["dates"].events["vol"]
    ev = ev.assign(day=pd.to_datetime(vix["date"]).to_numpy()[ev["row"].to_numpy()])
    opens = sessions.index
    for weekday in (2, 4):                                    # a Wednesday's close and a Friday's
        e = ev[ev["day"].dt.weekday == weekday].iloc[1]
        fill = opens[opens > e["row_end"]][0].tz_convert(NY)
        print(f"  the VIX of {e['day']:%a %Y-%m-%d} is visible on the {e['visible_on'].tz_convert(NY):%a %Y-%m-%d} "
              f"row (it ends {e['row_end'].tz_convert(NY):%H:%M}); a trade on it fills at the open of "
              f"{fill:%a %Y-%m-%d}")
    return out


if __name__ == "__main__":
    main()
