"""A funding-rate filter on a perpetual future, joined correctly and joined naively (design 0023, §7.1).

The rule: **long the perpetual from the next open while the last settled
funding rate is at or above the 0.01% base rate**, flat otherwise. Each
settlement's funding is charged on the position held across it.

A perpetual's funding rate is settled every eight hours (00:00, 08:00 and
16:00 UTC on Binance) and is the average premium of the perpetual over the
eight hours *before* the settlement. The common pandas mistake labels each
settlement with the start of the interval it covers, the way a resampled
table is labelled: the 08:00 rate lands on the 00:00 bar, and at 00:00 the
filter "knows" whether the next eight hours will rally. In Weir the rate is an
event input, `funding: Events(rate=Ratio, mark=Price, bar="1h")`, and each
settlement is visible from the first bar whose end reaches its `known_at`
(design 0023, D3). There is no way to join it on the period it covers.

The funding charge is the event input too: `Orders(funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))`,
the sum over the settlements that became visible on each bar of rate times mark (design 0022, D10). The
script checks that it gives exactly the charge of `weir.margin.funding_per_bar`, the column the naive version
and buy-and-hold are charged with.

By default the data is synthetic, with no network: a random walk whose
funding rate is computed from the premium over each eight-hour interval, as a
real one is, so the naive join has something to leak. With `--data DIR`, the
script reads Binance's monthly archive files for one symbol instead (USD-M
futures: `<SYMBOL>-1h-YYYY-MM.zip` klines, `<SYMBOL>-fundingRate-YYYY-MM.zip`
and the mark-price klines saved as `<SYMBOL>-markPrice-1h-YYYY-MM.zip`), as
`case-studies/crypto-intraday/funding.py fetch` downloads them. Binance's
files are under its own licence (CC BY-NC-SA 4.0), so none is committed here.

    python examples/funding_filter.py
    python examples/funding_filter.py --data case-studies/crypto-intraday/dl_binance_um --symbol ETHUSDT
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import (Costs, Events, Orders, Price, Ratio, Time, fillna, percent_of_equity, signal, strategy,  # noqa: E402
                  where)
from weir.margin import funding_per_bar  # noqa: E402

BASE = 0.0001                              # Binance's base funding rate, 0.01% per eight hours
COSTS = Costs(commission_pct=0.04)         # 0.04% per side, a taker fee
SIZE = percent_of_equity(100)


# --- the strategies --------------------------------------------------------------------------------------------
@strategy(size=SIZE, costs=COSTS, bar="1h")
def funding_filter(t: Time, open: Price, high: Price, low: Price, close: Price,
                   funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Orders:
    hot = funding.rate >= BASE                                   # the last settled rate, from its settlement
    return Orders(entry=where(hot, 1.0, 0.0), exit=~hot,
                  funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))


@strategy(size=SIZE, costs=COSTS, bar="1h")
def funding_filter_at_open(t: Time, open: Price, high: Price, low: Price, close: Price,
                           funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Orders:
    hot = funding.at_open.rate >= BASE                           # known when the bar opened: one bar later
    return Orders(entry=where(hot, 1.0, 0.0), exit=~hot,
                  funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))


@strategy(size=SIZE, costs=COSTS, bar="1h")
def naive_filter(t: Time, open: Price, high: Price, low: Price, close: Price, rate: Ratio,
                 funding: Price) -> Orders:
    hot = rate >= BASE                                           # `rate`: a column joined in pandas
    return Orders(entry=where(hot, 1.0, 0.0), exit=~hot, funding=funding)


@strategy(size=SIZE, costs=COSTS, bar="1h")
def buy_and_hold(t: Time, open: Price, high: Price, low: Price, close: Price, funding: Price) -> Orders:
    return Orders(entry=where(close > 0.0, 1.0, 0.0), exit=close < 0.0, funding=funding)


@signal
def funding_per_unit(t: Time, close: Price, funding: Events(rate=Ratio, mark=Price, bar="1h")) -> Price:
    """The funding per unit held on each bar, as the strategies above charge it."""
    return fillna(funding.new_sum(funding.rate * funding.mark), 0.0)


# --- the naive join ----------------------------------------------------------------------------------------------
def naive_rate(bars: pd.DataFrame, settlements: pd.DataFrame) -> pd.Series:
    """The bug: each settlement labelled with the start of the interval it covers (its time less the interval,
    to the hour), then joined to the bars as of that label. The 08:00 rate is on the 00:00 bar."""
    start = (settlements["known_at"] - pd.to_timedelta(settlements["interval_hours"], unit="h")).dt.floor("h")
    labelled = pd.DataFrame({"start": start.to_numpy(), "rate": settlements["rate"].to_numpy()})
    joined = pd.merge_asof(pd.DataFrame({"t": bars.index}), labelled.sort_values("start"), left_on="t",
                           right_on="start", direction="backward")
    return pd.Series(joined["rate"].to_numpy(), index=bars.index)


# --- data --------------------------------------------------------------------------------------------------------
def synthetic(years: float = 2.0, seed: int = 7) -> tuple:
    """Hourly bars and eight-hourly settlements. The rate is the base rate plus the mean hourly return over the
    interval it covers (the premium), plus noise; about a third of the settlements are stamped a few
    milliseconds after the hour, as Binance's are."""
    rng = np.random.default_rng(seed)
    H = int(years * 365 * 24)
    t = pd.date_range("2023-01-01", periods=H, freq="1h", tz="UTC")
    r = 0.00003 + 0.006 * rng.standard_normal(H)
    close = 20_000.0 * np.exp(np.cumsum(r))
    open_ = np.r_[20_000.0, close[:-1]]
    wick = np.abs(0.002 * rng.standard_normal(H))
    bars = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + wick),
                         "low": np.minimum(open_, close) * (1 - wick), "close": close}, index=t)
    ends = np.arange(8, H, 8)                                     # settlements at 08:00, 16:00, 00:00
    premium = np.array([r[e - 8:e].mean() for e in ends])
    rate = np.round(BASE + 0.004 * premium + 0.00004 * rng.standard_normal(len(ends)), 8)
    jitter = np.where(rng.random(len(ends)) < 1 / 3, rng.integers(1, 30, len(ends)), 0)
    known = t[ends] + pd.to_timedelta(jitter, unit="ms")
    mark = open_[ends] * (1 + 0.0002 * rng.standard_normal(len(ends)))
    settlements = pd.DataFrame({"known_at": known, "rate": rate, "mark": mark, "interval_hours": 8})
    return bars, settlements


def _read_zips(paths: list) -> pd.DataFrame:
    frames = []
    for p in sorted(paths):
        with zipfile.ZipFile(p) as zf:
            raw = zf.read(zf.namelist()[0])
        df = pd.read_csv(io.BytesIO(raw), header=None)
        if not str(df.iloc[0, 0]).lstrip("-").isdigit():                  # a header row
            df = pd.read_csv(io.BytesIO(raw))
            df.columns = range(df.shape[1])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _times(values) -> pd.DatetimeIndex:
    """Binance's epoch times: milliseconds, or microseconds in some 2025 files."""
    v = np.asarray(values, dtype=np.int64)
    return pd.to_datetime(np.where(v > 10 ** 14, v, v * 1000), unit="us", utc=True)


def binance(data: str, symbol: str) -> tuple:
    """Hourly bars and settlements for ``symbol`` from Binance's monthly archive files in ``data``."""
    def files(kind):
        found = glob.glob(os.path.join(data, f"{symbol}-{kind}-*.zip"))
        if not found:
            raise SystemExit(f"no {symbol}-{kind}-*.zip files in {data}: run case-studies/crypto-intraday/funding.py "
                             "fetch first")
        return found
    k = _read_zips(files("1h"))
    bars = pd.DataFrame({c: k[j].astype(float).to_numpy() for j, c in enumerate(["open", "high", "low", "close"], 1)},
                        index=_times(k[0]))
    bars = bars[~bars.index.duplicated()].sort_index()
    f = _read_zips(files("fundingRate"))              # calc_time, funding_interval_hours, last_funding_rate
    m = _read_zips(files("markPrice-1h"))
    marks = pd.Series(m[1].astype(float).to_numpy(), index=_times(m[0]))
    marks = marks[~marks.index.duplicated()].sort_index()
    known = _times(f[0])
    # the mark at a settlement: the mark-price kline that opens at its hour (its first mark price)
    mark = marks.reindex(known.floor("h")).to_numpy()
    settlements = pd.DataFrame({"known_at": known, "rate": f[2].astype(float).to_numpy(), "mark": mark,
                                "interval_hours": f[1].astype(int).to_numpy()})
    settlements = settlements.sort_values("known_at", kind="stable").reset_index(drop=True)
    return bars, settlements


# --- the comparison ----------------------------------------------------------------------------------------------
def run(bars: pd.DataFrame, settlements: pd.DataFrame, label: str) -> dict:
    events = settlements[["known_at", "rate", "mark"]]
    charge = funding_per_bar(events, bars, bar="1h")             # the per-bar funding, Σ rate · mark
    plain = bars.assign(funding=charge)
    results = {
        "weir": funding_filter.backtest(bars, funding=events),
        "at_open": funding_filter_at_open.backtest(bars, funding=events),
        "naive": naive_filter.backtest(plain.assign(rate=naive_rate(bars, settlements))),
        "hold": buy_and_hold.backtest(plain),
    }
    same = np.array_equal(funding_per_unit.backtest(bars, funding=events).to_numpy(), charge.to_numpy())
    rows = {}
    for key, res in results.items():
        s = res.stats(periods=365, freq="D")
        held = res.bars["position"].to_numpy() != 0.0
        rows[key] = {"sharpe": s["sharpe"], "lo": s["sharpe_lo"], "hi": s["sharpe_hi"], "ret": s["return_pct"],
                     "in_market": float(held.mean()), "entries": int(np.sum(held[1:] & ~held[:-1]) + held[0])}
    names = {"hold": "buy and hold, paying funding", "weir": "Weir: visible from its known_at",
             "at_open": "Weir, at_open: known when the bar opened", "naive": "naive: labelled by the period it covers"}
    print(f"{label}: {len(bars):,} hourly bars, {len(settlements):,} settlements, "
          f"{(settlements['known_at'].dt.microsecond != 0).mean():.0%} stamped after the second")
    print(f"  {'join':42s} {'Sharpe (95% CI)':>24s} {'return':>9s} {'in market':>10s} {'entries':>8s}")
    for key in ("hold", "weir", "at_open", "naive"):
        r = rows[key]
        print(f"  {names[key]:42s} {r['sharpe']:+6.2f} ({r['lo']:+.2f} to {r['hi']:+.2f}) {r['ret']:+8.0f}% "
              f"{r['in_market']:9.0%} {r['entries']:8d}")
    print(f"  the funding charged from the event input equals weir.margin.funding_per_bar on every bar: {same}")
    ev = results["weir"].events["funding"]
    late = ev[ev["known_at"].dt.microsecond != 0]
    first = pd.concat([ev.iloc[:1], late.iloc[:1]])                 # one on the hour, one a few ms after
    print("  where settlements became visible (res.events['funding']):")
    for _, e in first.iterrows():
        print(f"    known {e['known_at']:%Y-%m-%d %H:%M:%S.%f}"[:-3] + f": visible on the {e['visible_on']:%H:%M} bar, "
              f"decided at its end, {e['row_end']:%H:%M}, filled at that open; at_open from the "
              f"{e['at_open_on']:%H:%M} bar")
    return rows


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="a directory of Binance USD-M monthly files (default: synthetic data)")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start", help="first day, e.g. 2023-01-01")
    ap.add_argument("--end", help="last day, e.g. 2025-12-31")
    args = ap.parse_args(argv)
    if args.data:
        bars, settlements = binance(args.data, args.symbol)
        label = args.symbol
    else:
        bars, settlements = synthetic()
        label = "synthetic perpetual"
    if args.start:
        bars = bars[bars.index >= pd.Timestamp(args.start, tz="UTC")]
        settlements = settlements[settlements["known_at"] >= pd.Timestamp(args.start, tz="UTC")]
    if args.end:
        stop = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1)
        bars = bars[bars.index < stop]
        settlements = settlements[settlements["known_at"] < stop]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # W0930-W0934 on synthetic wicks; nothing here is about them
        return run(bars, settlements, label)


if __name__ == "__main__":
    main()
