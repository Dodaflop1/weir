"""Top-N momentum on a panel of instruments (design 0004, phase 5).

Each day, hold the 3 instruments with the strongest 20-day momentum among
those that trade. Every instrument trades its own sleeve of the account
(capital / sleeves) with its own broker, so the fills follow the same
TradingView rules as a single-instrument strategy, and the account is the
sum of the sleeves. Instruments list and delist during the history; a
position open when an instrument delists is closed at its last close.

    python examples/panel_momentum.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import Costs, Orders, Price, cs_top, lag, percent_of_equity, strategy, where  # noqa: E402

N_COINS, TOP = 12, 3


@strategy(size=percent_of_equity(95), costs=Costs(commission_pct=0.1), capital=120_000.0, sleeves=N_COINS)
def top_momentum(open: Price, high: Price, low: Price, close: Price) -> Orders:
    momentum = close / lag(close, 20) - 1.0      # each instrument, its own bars
    leader = cs_top(momentum, TOP)                # the cross-section at this close
    return Orders(entry=where(leader, 1.0, 0.0),  # buy at the next open while among the leaders
                  exit=~leader)                   # sell at the next open once it drops out


def synthetic_panel(seed: int = 7, days: int = 500) -> pd.DataFrame:
    """Daily OHLC for N_COINS instruments, some listing late and some delisting early."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    frames = []
    for j in range(N_COINS):
        start = 0 if j < 6 else int(rng.integers(30, days // 2))
        end = days if j % 4 else int(rng.integers(days // 2, days))
        drift = rng.normal(0.0005, 0.002)
        close = 10.0 * np.exp(np.cumsum(rng.normal(drift, 0.04, end - start)))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.005, end - start))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, end - start)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, end - start)))
        idx = pd.MultiIndex.from_arrays([dates[start:end], [f"COIN{j:02d}"] * (end - start)], names=["date", "coin"])
        frames.append(pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx))
    return pd.concat(frames).sort_index()


if __name__ == "__main__":
    df = synthetic_panel()
    res = top_momentum.backtest(df)               # a PanelResult
    print(res)
    st = res.stats(periods=365, freq="D")
    print(f"account: return {st['return_pct']:.1f}%, Sharpe {st['sharpe']:.2f} "
          f"[{st['sharpe_lo']:.2f}, {st['sharpe_hi']:.2f}], max drawdown {st['max_drawdown_pct']:.1f}%, "
          f"{st['trades']} trades")
    print(res.trades.groupby("instrument")["pnl"].agg(["count", "sum"]).round(2))
    delisted = res.trades[res.trades["reason"] == "close"]
    print(f"closed at a delisting: {list(delisted['instrument'])}")
    print(res["COIN00"].trades.head(3))           # one instrument's sleeve
