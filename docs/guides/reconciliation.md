# Reconciling a paper or live account

A backtest assumes what a fill costs. This compares the assumption with what a broker really did: what each order cost, which ones didn't fill, and what the difference between your account and the model is made of.

It needs three things: the strategy, the bars it traded on, and a **fill record**, a CSV file of the broker's executions on your computer. Weir never asks a broker for them: nothing here connects to a network or reads a key.

**This is provisional.** `weir.reconcile` and `weir.reconcile_adapters` may still change in a 1.x feature release, with a changelog entry.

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

An id is the same in the backtest of the bars, so nothing else has to be written down. After `load_state`, an order that was already working has the id `None`: a snapshot doesn't hold the time it was decided. Rebuild the live object with `warmup(log)` instead and it has them all. To compute an id yourself, use `weir.reconcile.order_id`, or `weir_signals::order_id` in Rust.

**A strategy on a single instrument** has ids when it has a `Time` input. Say which market it trades, by the name your fill record has:

```python
@strategy(size=units(1000))
def trend(t: weir.Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1))


euro = trend.live(instrument="EUR_USD")   # later: reconcile(trend, bars, fills, instrument="EUR_USD")
```

A strategy without a `Time` input refuses `instrument=`, since its orders have no ids. Without `instrument=` the ids are made with the strategy's name, so the same strategy live on two markets gives both the same ids, and a broker may refuse the second order. Give `load_state` the same name after a restart.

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

Take care with a spreadsheet: it can shorten a long `exec_id` or rewrite the times when it saves. Weir refuses what it can recognise.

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
- **`a`** is what a unit really cost: how far the real price was from the price before costs (the open, the stop's level, the close), against you. It is the number that `Costs(slippage=, half_spread=)` stands for. `low` and `high` are its 95% interval, from resampling whole days, since the fills of one day move together. With order sizes that differ a lot, or few days, it is a little too narrow: it then holds the true cost about 92 to 93 times in 100, not 95.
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

The model's equity less that of an account with the real fills, split exactly into four causes: `price` (the same orders, filled at other prices), `commission`, `quantity` (units one side held and the other didn't) and `financing`. `rec.gap.bars` has them at every bar. What the record doesn't give, the model's is taken for, and the report says so: the commissions, and each of funding, borrow and interest by itself. The two sides are compared kind by kind, so a broker that calls its borrow cost interest shows it as extra interest.

If the record names currencies, say which one the account is in, `currency="USD"`. Weir doesn't guess: a fee can be paid in another one, such as BNB. Amounts in any other are left out, with a warning.

**If the log begins with a warm-up,** say when you began to send orders: `reconcile(..., start="2026-01-12 14:30")`. A time without a zone is UTC, whatever the log's zone. Orders from before are left out. Without `start=` they count as orders your broker missed.

Start where the model is flat if you can. Your account is taken to hold what the model holds at that time, and Weir warns if that isn't nothing: if your account was flat instead, the positions and the gap are wrong. An order the model decided before `start` and filled after it is still compared, so it counts as missed if you didn't send it.

Rows from before the log's first bar, or after its last, are left out and counted (`rec.outside`). Fills dated before their order was decided bring a warning: usually the record's times aren't in UTC.

## Putting the measured cost in the next backtest

```python
proposal = rec.costs()
print(proposal.table[["current", "estimate", "high", "proposed"]].round(4))
print(proposal.provenance)
```

```text
             current  estimate   high  proposed
field                                          
slippage        0.01    0.0289  0.031     0.031
half_spread     0.00       NaN    NaN     0.000
# measured 2026-01-05..2026-02-03 (30 sessions, 397 fills, book "sim"): slippage 0.0288754 per unit,
#   95% upper 0.0309579 (estimate + t(29) x session-bootstrap SE, 10000 resamples, seed 0);
#   fills sha256 6e13e42a8548af84; weir.reconcile 1
```

`proposal.costs` is a new `Costs`. **Weir never puts it into a strategy itself:** write it into your code, with the comment above it. The strategy is then another program, with another fingerprint and other order ids.

- **It proposes the upper end of the interval,** not the mean, because a cost that is too low makes every later backtest too good. `pick="estimate"` proposes the mean.
- **It refuses below 20 days or 30 fills** (W0945). `force=True` gives the number anyway, and the comment then says so.
- **The whole move becomes `slippage`,** and `half_spread` becomes 0, unless the record has the quote (`bid` and `ask`) of every fill. With prices on a tick grid the proposal is whole ticks, rounded up. A cost measured below 0 is proposed as 0.
- **With `capacity=`,** the price impact is measured beside the slippage and proposed as `proposal.capacity`, and `rec.capacity` compares what the broker filled with the volume cap.
- **Commissions aren't estimated,** since your broker's price list says what they are. `rec.commissions` tells you which of the three rates in `Costs` gives the ones you paid.

`rec.financing` puts the funding, borrow fees and interest you were charged beside the model's, per day.

## Files from a broker

`weir.reconcile_adapters` turns a file you exported yourself into a fill record:

| Function | The export |
|---|---|
| `alpaca_activities(path, orders=)` | account activities and orders, as JSON |
| `oanda_transactions(path)` | v20 transactions, as JSON |
| `binance_trades(path, orders=, income=)` | `myTrades` (spot) or `userTrades` (futures), with `allOrders` and the futures income history, as JSON |
| `ibkr_flex(path, tz=)` | a Flex query as XML: trades at the level of detail Execution, with the audit trail fields for your order ids |

Alpaca's and Binance's fills name an order by the broker's number only, so give the file of orders too: it has both ids. Without it, `reconcile(..., match="id_then_nearest")` matches a fill to the nearest order of the same instrument and side, and counts those apart. `universe=` maps the broker's symbols to yours. `fills.skipped` counts what a record has no place for, such as dividends.

These were written from the brokers' published formats and tested on made-up files, not on a real account's. Compare the first record with your statement.

## Keep it private

A fill record is account data.

- It has no column for an account number or a name, and it should stay out of git. A folder that Weir makes for it ignores itself, and `read_fills` warns (`PrivacyWarning`) about a file git would add. `strict_private=True` refuses it instead.
- `rec.to_markdown()` is the report as text without money amounts or quantities, so you can share it. `to_markdown(redact=False)` has them.

## What it can't do yet

The fragility report's `rep.program("worst_fill")` is refused, since its prices are a bound. Strategies that read event inputs or `adjusted()` prices, trade a futures chain, are paid cash dividends, or add to a trade or close it in parts (`pyramiding=`, `leg()`, `part()`), and portfolios that trade whole lots across a split are refused. So are bars where an account rule closed a position and the entry after it closed on the same bar, if the backtest can't say at what price: start after them with `start=`, or cut the log there.
