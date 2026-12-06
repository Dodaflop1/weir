"""A daily rotation portfolio on hourly bars, across a panel (design 0018, phase 4).

Each day, put equal weights on the half of the coins with the strongest 5-day
momentum, ranked `among=day.fresh`: only the coins whose last completed UTC day
is the latest one that has ended. The portfolio rebalances where a day
completes (`rebalance=day.closed`), decided at that hourly close and filled at
the next hourly open. A coin whose 23:00 bar is missing completes its day on its
next bar, and that bar rebalances again, now with the late coin ranked. A coin
with a stale day (an outage) gets no weight until it is fresh again.

The data is `examples/daily_filter.py`'s hourly panel.

    python examples/daily_portfolio.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from weir import Costs, Price, Time, Weights, cs_rank, cs_sum, lag, portfolio, timeframe, where  # noqa: E402

from daily_filter import hourly_panel  # noqa: E402


@portfolio(capital=100_000.0, costs=Costs(commission_pct=0.1), cash_buffer=0.02)   # long only, max_gross=1
def daily_rotation(t: Time, open: Price, close: Price) -> Weights:
    day = timeframe("1D", bar="1h")
    d_close = day.last(close)
    mom = d_close / lag(d_close, 5) - 1.0                          # on completed days
    top = where(cs_rank(mom, pct=True, among=day.fresh) > 0.5, 1.0, 0.0)   # stale coins: not ranked, weight 0
    n = cs_sum(top)
    return Weights(where(n > 0.0, top / n, 0.0), rebalance=day.closed)


if __name__ == "__main__":
    df = hourly_panel()[["open", "close"]]
    res = daily_rotation.backtest(df)
    print(res)
    st = res.stats(periods=365 * 24, freq="h")
    print(f"account: return {st['return_pct']:.1f}%, max drawdown {st['max_drawdown_pct']:.1f}%")
    fills = res.fills
    days = fills["time"].dt.floor("D")
    late = fills["time"].dt.hour == 1    # decided on a 00:00 bar: a coin whose 23:00 bar was missing completed its day
    print(f"fills: {len(fills)} on {days.nunique()} days, {int(late.sum())} of them after a late coin's day")
    print(fills.groupby("reason").size().to_dict())
