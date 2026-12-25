# Reconciling a paper or live account

A backtest assumes what a fill costs. This compares the assumption with what a broker really did: what each order cost, which ones didn't fill, and what the difference between your account and the model is made of.

It needs three things: the strategy, the bars it traded on, and a **fill record**, a CSV file of the broker's executions on your computer. Weir never asks a broker for them: nothing here connects to a network or reads a key.

## The order id

A fill is matched to the model's order by a client order id. Every intent of a live panel or portfolio carries one, and so does every expected fill: send each order under the id of the bar you send it on. Most brokers accept one (`client_order_id`, `newClientOrderId`, `clientExtensions.id`, `orderRef`).

```python
import numpy as np
import pandas as pd

import weir
from weir import Costs, Orders, Price, from_entry, lag, strategy, units, where


@strategy(size=units(100), sleeves=2, costs=Costs(slippage=0.01))
def dips(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close < lag(close, 1), 1.0, 0.0), exit=close > lag(close, 1), stop=from_entry(-0.02))


rng = np.random.default_rng(1)
times = pd.date_range("2026-01-05 14:30", periods=14, freq="30min", tz="UTC")
days = [times + pd.Timedelta(days=d) for d in range(30)]
parts = []
for name in ("AAA", "BBB"):
    close = np.round(50 + np.cumsum(rng.integers(-10, 11, 14 * 30)) * 0.01, 2)
    open_ = np.r_[close[:1], close[:-1]]
    parts.append(pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.02,
                               "low": np.minimum(open_, close) - 0.02, "close": close, "instrument": name},
                              index=days[0].append(days[1:])))
bars = pd.concat(parts).set_index("instrument", append=True).sort_index()

live = dips.live(universe=["AAA", "BBB"])
for t, rows in bars.groupby(level=0):
    step = live.update(t, {name: row.to_dict() for (_, name), row in rows.iterrows()})
    for name, orders in step.intents.items():
        for order in orders:
            pass   # your code: broker.send(name, order["side"], ..., client_order_id=order["id"])

print(order["reason"], order["id"])
```

```text
entry w91evjjt3ec11e.0
```

The part before the dot names the order, the number after it how many bars later it is sent again. So a stop you send again on every bar has a new id each time, which brokers that refuse a used id need, and is still one order in the report. If you must send an order twice within one bar, add a count: `ID.1`.

An id is the same in the backtest of the bars, so nothing else has to be written down. After `load_state`, an order that was already working has the id `None`: a snapshot doesn't hold the time it was decided. Rebuild the live object with `warmup(log)` instead and it has them all. A strategy on a single instrument has ids when it has a `Time` input, and they name the strategy, not the instrument. To compute an id yourself, use `weir.reconcile.order_id`, or `weir_signals::order_id` in Rust.

## The fill record

The file starts with the line `# weir-fills 1`, then a header, then one row per execution:

```text
# weir-fills 1
kind,time,instrument,order_id,exec_id,side,qty,price,commission
fill,2026-01-05T15:00:00.412Z,AAA,w5r0c1qk9m2fzy.0,88123,buy,100,50.03,0.35
fill,2026-01-05T15:30:01.090Z,AAA,w7n3e8v1x0ahtd.0,88140,sell,60,50.11,0.21
```

- **`kind`:** `fill`; `cancel`, `reject` or `expire` for an order that ended without one; or a charge to the account: `commission`, `funding`, `borrow`, `interest` or `fee`.
- **`time`** is UTC. **`qty`** is above 0, and `side` is `buy` or `sell`. Numbers are kept exactly as the broker wrote them.
- **`exec_id`** is the broker's own id of the execution. A row that comes again is dropped and counted. To correct one, add a row with the same `exec_id` whose `note` starts with `revises:`.
- **Optional:** `commission`, `amount` (of a charge; positive is a cost), `currency`, `order_type`, `bid` and `ask` (the quote when you sent the order), `book` (a label of yours, such as `paper` or `live`) and `note`.

A [paper run](paper-trading.md) writes this file itself (`fills.csv`). An order filled in three pieces is three rows. A line Weir can't use is refused, with its number and the reason.

## The report

There is no broker in this guide, so here is a simulated one. It charges 3 cents a share where the strategy assumed 1, misses some orders and fills others in part:

```python
from weir.reconcile import SimBroker, reconcile

broker = SimBroker(0.03, session_sd=0.005, tail="t3", noise=0.01, fill_prob=0.97, partial=0.05, latency="2s", seed=7)
fills = broker.fills(dips, live.log)

rec = reconcile(dips, live.log, fills, tz="America/New_York")   # a file: read_fills("private/fills.csv")
print(rec.outcomes)
print(rec.summary(by="instrument")[["fills", "a", "low", "high"]].round(4))
```

```text
full               379
partial             18
over                 0
real_missed          9
model_missed         0
both_missed        106
unexpected           0
sync                 0
matched_nearest      0
Name: count, dtype: int64
            fills       a     low    high
instrument                               
AAA           194  0.0269  0.0240  0.0299
BBB           203  0.0308  0.0281  0.0335
```

- **`rec.orders`** has one row per order of the model: what it asked for, what the model and the broker filled, at what price, and how it ended (`full`, `partial`, `over`, `real_missed`, `model_missed`, `both_missed`).
- **`a`** is what a unit really cost: how far the real price was from the price before costs (the open, the stop's level, the close), against you. It is the number that `Costs(slippage=, half_spread=)` stands for. `low` and `high` are its 95% interval, from resampling whole days, since the fills of one day move together.
- **`rec.summary(by=...)`** takes `"instrument"`, `"time_of_day"`, `"kind"`, `"side"`, `"participation"`, or a list of them.
- **`rec.positions`** and **`rec.divergence`**: the real position beside the model's at every close, and where they first differ.

The run above also warns **W0946**: the account isn't trading the model any more, because some orders filled in part or not at all. Weir doesn't correct that. The model goes on with its own fills, so that its backtest still equals its live run.

## What the difference is made of

```python
print(rec.gap.total.round(2))
```

```text
price         733.62
commission      0.00
quantity      -66.79
financing       0.00
gap           666.84
Name: gap, dtype: float64
```

The model's equity less that of an account with the real fills, split exactly into four causes: `price` (the same orders, filled at other prices), `commission`, `quantity` (units one side held and the other didn't) and `financing`. `rec.gap.bars` has them at every bar. If the record gives no commissions or no charges, the model's are taken and the report says so.

## Keep it private

A fill record is account data.

- It has no column for an account number or a name, and it should stay out of git. A folder that Weir makes for it ignores itself, and `read_fills` warns (`PrivacyWarning`) about a file git would add. `strict_private=True` refuses it instead.
- `rec.to_markdown()` is the report as text without money amounts or quantities, so you can share it. `to_markdown(redact=False)` has them.

## What it can't do yet

Strategies that read event inputs or `adjusted()` prices, or trade a futures chain, and portfolios that trade whole lots across a split are refused.
