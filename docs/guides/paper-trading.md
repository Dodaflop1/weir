# Paper trading: run a strategy on paper

`weir run` feeds bars to a strategy or a portfolio one closed bar at a time, as a live process would, fills its orders on paper and keeps a record. Everything it writes can be checked: the backtest of the bars it recorded gives the same run again, bit for bit.

The bars come from a file, or from a feed that another program of yours writes. A run can be stopped, or killed, and continued. [Limits](#limits) halt it when something goes wrong. Real brokers are a later phase of [design 0034](../design/0034-paper-trading-and-connectors.md); [a simulated exchange](#a-simulated-exchange) lets you rehearse with one. Nothing here needs an account or a key, and nothing connects to a network.

**Paper trading is provisional.** `weir.run`, `weir run`, `weir replay` and `weir halt` may still change in a 1.x feature release, with a changelog entry. So may the files a run writes.

## A first run

A strategy, in a file of its own, `trend.py`:

```python
from pathlib import Path

Path("trend.py").write_text('''
from weir import Orders, Price, crossover, crossunder, ema, from_entry, percent_of_equity, strategy, where

@strategy(size=percent_of_equity(50), capital=10_000)
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 30)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow), stop=from_entry(-0.01))
''')
```

And some bars, `bars.csv`: a time column (each bar's start, UTC unless it says otherwise) and a column for each input of the strategy. These are made up:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
close = np.round(100 + np.cumsum(rng.integers(-10, 11, 2000)) * 0.01, 2)
open_ = np.r_[close[:1], close[:-1]]
bars = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.02, "low": np.minimum(open_, close) - 0.02,
                     "close": close}, index=pd.date_range("2026-01-05", periods=2000, freq="5min", tz="UTC"))
bars.to_csv("bars.csv", index_label="t")
```

From a shell:

```bash
weir run trend.py --paper --bars bars.csv --run runs/shell --bar 5min
weir replay runs/shell
```

Give `--bar` whenever you can. Without it, and with no `bar=` in the strategy, Weir doesn't know when a bar ends, and **nothing checks that a bar had closed before the strategy used it**.

If the file has no `instrument` column, say which market it is with `--instrument EUR_USD`. The name is part of every order's id. Without it the strategy's own name is used, and two runs of one strategy on two markets give their orders the same ids.

The same from Python, into a directory of its own:

```python
import sys

sys.path.insert(0, ".")   # where trend.py is

from trend import trend
from weir.run import CsvBars, Runner, replay

run = Runner(trend, bars=CsvBars("bars.csv"), run_dir="runs/first", bar="5min").until_end()
print(len(run.equity), "steps,", len(run.ledger), "closed trades")
print(replay("runs/first", trend).days, "days, the same in the backtest bit for bit")
```

```text
2000 steps, 35 closed trades
7 days, the same in the backtest bit for bit
```

`run.ledger` is the closed trades and `run.equity` the account at every step. `run.step()` runs one closed bar at a time and gives back what the strategy's `live().update()` returned; call `run.close()` when you stop early.

## Continue a run

Give the same command again. If the directory holds a run, the run goes on from where it was, whether it was stopped or killed. The bars it already has are skipped, so the file can be the same one with more in it, or only the new bars. A daily job is one command:

```bash
weir run trend.py --bars bars.csv --run runs/shell --bar 5min
```

The first line it prints says whether this is a new run or a continued one, and where it stands, so a mistyped directory shows at once. `weir run runs/shell` also works, once the run has its first bar: it takes the strategy, the settings and the file from the run. In Python, `Runner(...)` on the same `run_dir` does the same, and `run.continued` tells you which it was.

```python
again = Runner(trend, bars="bars.csv", run_dir="runs/first")
print(again.continued, len(again.equity), "steps so far")
again.close()
```

```text
True 2000 steps so far
```

- **The result is the same as if the run had never stopped,** to the last bit. After every step the run saves the strategy's state, and a restart goes on from there. If that file is missing or damaged, or was saved by another version of Weir, the strategy is given every recorded bar again instead: slower, with the same result. A step that a crash cut short is finished.
- **The strategy and the settings must be the ones the run started with.** Otherwise it refuses with exit code 5 and says which one differs. A setting you leave out is the run's own. Only the bars file may change.
- **A bar the run missed is late if a later one was already used** (W0903). It is reported and not used. A bar the run has, but with other values now, is noted in `events.csv` as revised and changes nothing.
- **If the strategy refused a bar, the run stays stopped** until you add `--skip-refused` (`skip_refused=True`). It then goes on without that bar, and `weir replay` says so. A bar the strategy refused is already in the record, so correcting it in the file doesn't help. Some bars are refused before they get there: one that overlaps the bar before it, an impossible `_split`, or, with several instruments, a price off the tick grid. The error then says that you can also put the bar right in the data, and `--skip-refused` leaves out only that instrument's bar. In a warm-up, `--skip-refused` does nothing: correct the warm-up's file, or take the bar out.
- **A day you stop in the middle of is checked at the stop, and again when it is over.** It then has two rows in `days.csv`; the last one counts. Its `late` and `refused` are those since the row before.
- **A bar that hasn't ended yet isn't used.** Many downloads include the bar that is still being made. If a bar's end is later than your computer's clock, the run leaves it out and says so, and the next start takes the finished one. So for daily bars, a job that runs right after the market closes gets that day's bar only after midnight UTC, or midnight in `--tz`'s zone. With `--calendar` (below) the bar ends at the close, and the job gets it at once. If the bars name no time zone for certain (only offsets such as `-04:00`) and you give no `--tz`, the run waits an hour more, because a day can have 25 hours.
- **A file's last line must end with a line break,** as nearly every program writes it. Without one the line may be half written (`98` of `98.23`), so the run leaves it out and says so. The bar isn't lost: the next start takes it once the line is whole. With several instruments, its step waits for it, and so do all later ones, so that the bar isn't late when it comes. If the half line doesn't say its time and the file isn't in the order of time, nothing says which step it belongs to, and the run uses none of the file's bars until the line is whole.
- **When a file ends, its last step is closed with the instruments that are there.** Don't give a panel a file that stops halfway through a step: the instruments that come later would be late. A live feed (below) is different: a step that isn't complete stays open.

## Warm up on earlier bars

A new run starts with empty averages: a 30-bar average says nothing for 30 bars. Give it earlier bars to start from:

```bash
weir run trend.py --bars follow:feed.csv --run runs/warm --bar 5min --warmup last_month.csv
```

The strategy really trades over those bars, exactly as a backtest of them does. So the run may begin with a profit or a loss, or in the middle of a trade.

- **The ledger starts when the warm-up ends.** `trades.csv`, `fills.csv`, `run.ledger` and `run.equity` hold only what happens after it. A trade opened in the warm-up and closed after it is listed.
- **The result counts from there too:** the last line gives the equity and how much of it came since the warm-up. In Python that is `run.equity.iloc[-1] - run.start_equity`.
- **The warm-up's bars are in the record,** so a replay checks them too. Bars that are also in the run's own file are skipped.
- **To continue the run, give the same command,** or leave `--warmup` out. The warm-up isn't run a second time. If the run was killed in the middle of it, it starts over, and needs the whole command again.
- **A warm-up bar that hasn't ended yet is left out,** and the run says so. It takes that bar from its own file or feed once it has ended.

## Follow a live feed

Weir doesn't connect to a data vendor. If another program of yours writes each bar to a file as it closes, the run follows that file in real time:

```bash
weir run trend.py --bars follow:feed.csv --run runs/live --bar 5min
```

It runs until you stop it with Ctrl-C (or the system asks it to end): it finishes the bar in hand, checks the day against the backtest and exits. A second Ctrl-C stops at once, and the next start puts things right. The same command continues it. In Python: `Runner(trend, bars=FollowBars("feed.csv"), run_dir="runs/live", bar="5min").forever()`.

- **The feed is one line per closed bar,** as in a bars file: CSV with a header, or JSON lines (`.jsonl`), one object per bar. It can be a file, a directory with one file per day (read one after another, in the order of their names, so don't give each instrument a file of its own), or standard input (`follow:-`). A line counts once its end is written, so half a line is never used.
- **If the file is replaced by another,** such as the next day's under the same name, the run notices, reads the new one from its beginning and notes it in `events.csv`. Bars it already has are skipped. While the run goes on, the old file is first read to its end, also when the run was busy. Four cases can lose bars:
  - **You stop the run before it has used the whole old file.** The next start reads only the new file. The stop says how many bars weren't used and which was the first, in the terminal and as `unused` in `events.csv`. To keep them, put those bars back in the file, before the new ones, and then start the run again. A second Ctrl-C, or a run that is killed, leaves no such note.
  - **The file is replaced while the run is stopped.** Bars it hadn't used are lost without a note, and so is a step it left open.
  - **The old file can't be read to its end:** on Windows, or when a program empties the file and writes into it again. `events.csv` says from when on lines may be missing.
  - **The file is replaced twice while the run is busy.** The run never sees the one in between, and nothing says so.

  A file per day in a directory has none of these problems, as long as you delete a day only after the run has used it.
- **`--bar` is required.** A bar is used only once it has ended on your computer's clock. One that comes up to 2 seconds early waits for its end; one that comes earlier than that was still being made, so the run stops.
- **With several instruments, name them:** `--universe EUR_USD,GBP_USD`. A step closes when all of them have reported. With `--deadline 5s` it closes 5 seconds after its first bar, without the ones that are missing. Without a deadline it waits until the next bar comes.
- **Bars already in the feed when the run starts are traded like any others,** in order.
- **`--until-end` takes what the feed has now and exits,** for a job that runs once a day. It's for files: on standard input, what hasn't been sent yet is left out.
- **A step that isn't complete when the run stops stays open.** Its bars are read again from the file at the next start. Standard input can't be read again: whoever writes to it must send them again, or they are missing.

## Keep the settings in a file

Instead of a long command, write the settings down once, in `live.toml`:

```toml
strategy = "trend.py:trend"
run = "runs/from-file"
bar = "5min"
calendar = "FX"
instrument = "EUR_USD"

[bars]
source = "follow"        # or "csv", a finished file
path = "feed.csv"

[warmup]
path = "last_month.csv"
```

`weir run --config live.toml` starts the run, and later continues it. Paths are relative to the file. An option on the command line wins over the file: `weir run --config live.toml --until-end`.

For several instruments, whose bars name them, write `universe = ["EUR_USD", "GBP_USD"]` instead of `instrument`, and for a deadline a table `[assembler]` with `deadline = "5s"`. The file can also have `engine`, `clock_tolerance` (how early a bar may come, 2 seconds unless you say otherwise) and `until_end`, and in `[bars]` `format`, `time` (the name of the time column) and `tz`. A table `[limits]` holds the run's [limits](#limits). Anything else is an error, so a misspelt setting can't be missed. Real brokers aren't built yet, and their settings are refused.

This is not the `run.toml` in a run's directory. That one is the run's record, and Weir writes it.

## Limits

A limit is a fuse. It never changes an order. When it is reached, the run halts: it records why, warns with W0947 and stops with exit code 7.

```python
from weir.run import Halted, Limits

limits = Limits(max_loss=0.002, max_order=60)
for trip in limits.check(trend.backtest(bars), bars):
    print(trip.t, trip.limit)
try:
    Runner(trend, bars="bars.csv", run_dir="runs/limited", bar="5min", limits=limits).until_end()
except Halted:
    print("halted")
```

```text
2026-01-05 17:50:00+00:00 max_loss
halted
```

`limits.check(...)` says where a backtest would have been halted, so you can see beforehand whether a limit is too tight. In a settings file:

```toml
[limits]
max_loss = 0.10          # of the equity the run began with; above 1 it is an amount of money
max_session_loss = 0.03  # of the equity the session began with
max_order = 500          # the largest quantity of one order
max_order_notional = 25_000
dead_man = "15min"       # the longest time without a finished bar while the market is open
```

- **No limit has a default.** If you set some of `max_order`, `max_loss` and `dead_man`, `weir run` tells you which you left out.
- **`max_order` is about orders that open a position.** One that only closes is never held up, however large. An order is checked before any order of its step is sent, at the close it is decided on. Of a reversal, only the new position counts. A strategy that sizes with `risk()` can't have `max_order`: its quantity isn't known until it fills. Nor can one whose `Orders(size=)` changes from bar to bar. On paper both can with `size_at="decision"`; a run at a broker needs a fixed size anyway. Each order that adds to a position (`pyramiding=`) is checked too.
- **Losses are looked at when a bar closes,** not inside a bar, so a loss can be larger than its limit by the time the run halts. A limit doesn't replace a stop. A bar without a close gives no equity to check: `events.csv` says `unchecked`, and the loss is checked again at the next step that has one.
- **A session is a UTC day,** or with `--calendar` a session of that calendar.
- **`dead_man` needs `--calendar`,** and must be longer than a bar. Nights and weekends don't count. If the run itself hangs for that long, a watchdog ends its process, and the next start finds it halted. The watchdog works while a run starts and in `until_end()` and `forever()`, not in a loop of your own around `step()`, and not on bars from a file. It is a thread of the same process, so it can't end a connector that is stuck inside compiled code which keeps other threads from running; `weir halt` can.
- **A halted run stays halted** until you continue it with `--clear-halt`, which is recorded. A loss counts from where the run began, so after `max_loss` a run halts again at its next step: start a new one instead.
- **`weir replay` finds the halts again** from the bars alone. Those of the clock or the operator it reads from the record.
- **On paper there is nothing to close.** `events.csv` lists the positions the strategy had and their last closes.

## Halt a run by hand

```bash
weir halt runs/live
```

The run halts at its next look at the feed, a fraction of a second later. If it doesn't answer within 10 seconds, the command stops its process and halts the run itself, so it also works on a run that hangs or has died. Give the command on the computer the run is on. If the run is held from another one, the command says so and does nothing else. `--flatten` also closes every position at the broker; a paper run has none. In Python: `weir.run.halt("runs/live")`.

## A simulated exchange

On paper the strategy's own fills are the account. At a broker they aren't: an order can be refused, fill in pieces or arrive late. `SimExchange` is a broker that exists only inside the program. It fills orders from your bars by TradingView's rules, written separately from the backtest, and misbehaves the way you tell it to:

```python
from weir import Orders, Price, crossover, crossunder, ema, from_entry, strategy, units, where
from weir.run import Faults, Halted, SimExchange

@strategy(size=units(40), capital=10_000)
def fixed(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 30)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow), stop=from_entry(-0.01))

named = bars.assign(instrument="ACME")
for name, faults in (("good", Faults()), ("bad", Faults(seed=2, reject=0.05, partial=0.3, latency="2s"))):
    sim = SimExchange(named, bar="5min", faults=faults)
    run = Runner(fixed, bars=sim, broker=sim, run_dir=f"runs/{name}", bar="5min")
    try:
        run.until_end()
    except Halted as e:
        print(name, "halted:", str(e).partition("unprotected: ")[2].partition(", so")[0])
    left = sum(e["event"] == "apart" for e in run.events)
    print(name, len(run.ledger), "trades of the strategy;", len(sim.received), "orders sent; out of step", left, "times")
```

```text
good 35 trades of the strategy; 104 orders sent; out of step 0 times
bad halted: the venue refused the stop order wdfmg8qjdqw0fd.1
bad 16 trades of the strategy; 53 orders sent; out of step 5 times
```

**The simulated exchange is kinder than a real one,** even with every fault on. Any quantity fills as soon as its price is touched, and a stop fills at its level unless the price jumps past it. There is no spread, and no slippage unless you give it (`slippage=`). It never runs out of margin, halts trading or limits how often it is called. A run that goes well here may still go badly at a broker.

The strategy never sees what the broker did, so the run is still its backtest. These rules decide what is sent, and will be the same for a real broker:

- **An instrument is in step** while the account holds what the strategy holds, or a part of it. A part is noted in `events.csv` (`partial`). Only then are its entries sent. It starts out of step, and joins when both are flat and the strategy has no entry waiting. A portfolio joins at a rebalance. Until then nothing is sent, and `events.csv` says so (`waiting`). **A strategy that is never flat, such as one that always reverses, never trades at a broker.**
- **Out of step, nothing is opened.** What the account holds and the strategy doesn't is closed at the market. A trade that was missed is not entered late. `events.csv` has a line for each change, `apart` and `joined`. With `on_divergence="halt"` the run halts instead.
- **Exits, stops and targets have the size of the account's position,** not the strategy's. When an order fills in pieces, the stop follows each piece at once. They can only make a position smaller, and a stop and a target are linked, so that one cancels the other. They stay at the broker until the position they protect is closed.
- **A position whose stop the broker doesn't take is closed.** If the broker refuses the stop, or ends it four times within a bar, or the stop is missing from its list of orders and placing it again doesn't help, the run warns (W0985), halts and closes that position. Other positions keep theirs, with their stops. If the strategy ends a position before it gave it a stop, and the closing order waits, the run only warns (W0985). A closing order that the broker refuses is sent again at the next bar; until then the stop stays, if there is one.
- **A reversal is two orders,** one that closes the old position and one that opens the new one. The old stop stays until the position is closed. If the broker takes only the first, nothing new is opened.
- **An entry waits until an older one is over,** cancelled or filled, so two can't both fill.
- **A market order is sent only shortly after its bar's close:** a tenth of a bar, at most 30 seconds (`send_cutoff=`). After a longer break it is noted as `not_sent`. A stop is placed again after any break.
- **`fills.csv` holds what the broker reported,** each execution once, however often it is told. The strategy's own fills are in `steps/`.
- **Every order is written down before it is sent,** so a run that was killed goes on without sending one twice.
- **The loss limits also watch the broker's own equity,** read at each step. While it can't be read, nothing new is opened and entries that rest at the broker are cancelled; exits, stops and targets are still sent.
- **A report that can't be true halts the run:** an execution for more than was ordered, on the wrong side, without a proper quantity or price, or told twice with different values.
- **A run has its instruments to itself.** At most brokers an account has one position per instrument, so two runs in one instrument would close each other's. A run refuses to start if the account holds something in its instruments that isn't its own, or has an order there, and halts if something turns up later. Several runs may share an account if each trades other instruments; `max_loss` then watches the equity of them all. `dedicated=False` turns these checks off. The run then can't tell its own from the rest: its closing order and its stop can both fill and sell what others hold, and after a lost report it opens nothing more in that instrument, or doesn't put a stop back, until the broker says how the order ended. `events.csv` says that in capitals (`untold`).
- **An ordinary stop cancels the entries that rest at the broker,** since nobody would place their stop. That goes for Ctrl-C, `stop()`, `close()` and the end of `--until-end`. They are placed again when the run goes on. Stops and targets stay. A market order that waits for the next open stays too. `events.csv` lists what may still fill (`still_working`). So if you start a run once a day and let it end, its limit and stop entries aren't at the broker in between: keep it running for those.
- **At every stop and halt the run compares its record with the broker's positions,** warns where they differ (W0986), and writes it in `events.csv` (`differs`).
- **After a halt** the run's own entries at the broker are cancelled, and stops and targets are left working. After a loss limit, or `weir.run.halt(..., flatten=True)`, everything is cancelled and closed; each stop stays until its position is. A step that reaches a limit still sends what closes a position, and its stops. An entry that fills while the run halts has no stop yet, since the strategy gives it at the next step: it is closed at once. If the broker tells of the fill only after the halt is over, nobody is there to hear it: the position stays open without a stop until the next start or `weir halt`, which closes it. So after a halt that says `THE ORDERS COULDN'T BE CANCELLED`, give `weir halt` again. After a report that can't be true, or when the account doesn't match, no position is closed, since the run's own count may be wrong. That holds until you clear the halt, also where such a report came while the run halted for another reason: `events.csv` has it as `doubt`. If a position is left without its stop, the halt's message says `WITHOUT A STOP AT THE VENUE`, and warns (W0985).

A strategy that a broker can't be sent exactly is refused before the run starts: one that sizes by money, percent or risk (its quantity depends on the next open; use `units(n)` or `contracts(n)`), one whose size changes from bar to bar (`Orders(size=)`), one whose size isn't already a whole number of lots (`lot=`) or whose lot is read from the data, one that adds to its position or closes it in parts (`pyramiding=`, `part()`, several `leg()` targets), one that exits at a close (`exit_on_close=`, `flat_by=`, `_delist`), one with `exits_on_fill_bar=True` and one that applies splits. So are some account rules: `max_drawdown=` and a `daily_loss=` on the equity, whose level isn't known before the entry fills, a realized `daily_loss=` for a strategy that reverses, and a `max_contracts=` below the strategy's size. A portfolio is fine. All of them run on paper.

**Two things can't be known before the fill, so they aren't refused, and the broker may hold something else than the strategy.** With a volume cap (`capacity=`), a stop, a target, a limit or a stop entry fills inside a bar, where the backtest caps it by that bar's own volume: the broker gets the whole order. With `margin=`, the backtest cuts an entry to what the account supports at the next open, or liquidates it inside a bar, and the broker goes by its own margin. The run compares the two at every step. Where the broker holds more than the strategy, or the other side, it writes `apart` in `events.csv` and closes what is too much; where it holds less, it writes `partial` and goes on. Market orders under a cap are sent at the backtest's quantity.

To connect a venue of your own, see [Writing a connector](connectors.md).

## What fills an order

On paper, the backtest's own broker does. An order decided at a bar's close fills on the next bar, at the prices, costs, caps and margin the strategy declares. There is no second fill model, so a paper run and a backtest can't fill differently. It also means a paper run says nothing about how a real broker would have filled you.

## The record

A run needs a directory of its own. The files are plain text, and nothing in them but `.lock` depends on when the run was made: the same strategy on the same bars, with the same settings and the same Weir, gives the same files. Only the paths of the strategy and the bars in `run.toml` can differ, and, for a run that was continued, the lines about its restarts. The paths are written relative to the run's directory, so they name your home folder only when the two are far apart. Move the run or the strategy, and you tell `weir replay` where it is with `--strategy`.

| File | What it holds |
|---|---|
| `run.toml` | the program's fingerprint, Weir's version, the engine and the run's settings |
| `bars/DAY.csv` | every bar the strategy was given, written before it saw the bar |
| `steps/DAY.csv` | per bar: the account, the fills on it, and the orders to have working for the next |
| `outputs/DAY.csv` | per bar: every column of the backtest's `res.bars` |
| `trades.csv` | one row per closed trade, from the end of the warm-up on |
| `fills.csv` | every fill; its `commission` is empty for a strategy, which means not given, not zero (below) |
| `closes.csv` | when each cross-section of a panel closed and why, and the late bars |
| `events.csv` | the starts, restarts, stops and halts, the end of the warm-up, and bars that were missing, repeated, revised, early, refused or not used; at a broker also every order sent, changed or cancelled |
| `.lock` | who is writing the run: its computer, process and a time. The only file that differs between two runs of the same bars from a file |
| `days.csv` | one row per finished day, with the lengths and hashes of its files |
| `state.json`, `state-day.json` | what a restart goes on from; only there to save time |

A day is the UTC date of its bars' starts. When it ends, the runner reads its files back and compares them with the backtest of all the bars so far: every output, order, fill, trade and account value. Only then does the day get its row in `days.csv`. If anything differs, the run records that, stops with exit code 2 and writes no more, and `weir replay` fails on it from then on. That would be a bug in Weir: please report it.

`weir replay` makes the same comparison later. `--engine python` replays a run of the Rust engine on the Python one, which checks the two against each other. `--against newer.csv` also lists the bars that a file downloaded again has differently; it is read with the run's `--tz`.

**Commission in `fills.csv`.** A portfolio gives each fill's commission. A strategy's broker charges its costs inside each trade's P&L and doesn't split them by fill, so the column is empty. The costs were charged all the same: `pnl` in `trades.csv` and the account are after costs, and `strategy.backtest(...).costs()` lists them by trade.

**What a replay checks, and what it can't.** Every file of a finished day is checked, and so are the counts and the account in `days.csv`. A run that was killed is checked as far as it got. The hashes are there to catch damage and slips, not cheating: someone who rewrites a run and all of its hashes makes a different run that is consistent. A bar edited in a day that isn't finished is noticed too, unless `state.json` is gone. These aren't checked:

- the settings in `run.toml`, except the program's fingerprint;
- what is added to `closes.csv` or `events.csv` after the last finished day, such as the line for the stop;
- whether the bars are true. `--against` is for that.

Weir puts a `.gitignore` in the directory, unless there is one, so a `git add .` doesn't pick the record up.

## When a bar really arrived

On a live feed, a bar arrives when the run reads it. In a file, without more information, it arrives when it ends: its start plus `--bar`. If you recorded when each one came, put it in a column `arrived`, and the replay has the same late bars:

- A bar that arrives after a later one of its instrument, or after its cross-section has closed, is dropped and reported (W0903). It is never put back into the past.
- A bar the strategy already has is ignored, and so is a corrected version of it. `events.csv` lists both.
- A missing bar stays missing, as in a backtest of the same data.
- A bar said to have arrived before its own end hadn't closed, so using it would be lookahead. Up to 2 seconds early, it waits for its end; earlier than that, the run stops.

**Times and days.** Times are dates with a time, or whole microseconds since 1970; numbers that look like seconds, milliseconds or `20240101` are refused, and so are microseconds within 49 days of 1970, which look the same: write those as dates. `--tz America/New_York` says which zone the times without one are in. For daily bars it also says when a day ends, which matters when the clocks change and a day has 23 or 25 hours. If daily bars have an `arrived` column and the file can't say which zone its days are in, the run asks for `--tz` instead of guessing.

## Missing bars

Name the market's calendar and the run knows which bars to expect:

```bash
weir run trend.py --bars follow:feed.csv --run runs/fx --bar 5min --calendar FX
```

It can be `24/7`, `FX`, or an exchange such as `XNYS` (this needs `pip install "weir-signals[calendars]"`). In Python, `calendar=` also takes a `Calendar` of your own.

- **Bars that never came are counted and reported once per trading session** (W0948), when the session is over or the run stops, with the first one. `events.csv` has the same. The strategy went on without them, as a backtest of the same data would.
- **A bar outside the calendar's hours, or not on its grid, stops the run.** For pre-market bars, take them out of the data or use a calendar that has those hours.
- **A session's last bar ends at the close,** even if it is shorter than the others: 15:30 to 16:00 with 1-hour bars.
- **Daily bars** may be stamped with their date or with the session's open. On a live feed of an exchange's daily bars, give the calendar: without it a daily bar ends at midnight, so one that comes right after the close looks unfinished and stops the run.

Without a calendar nothing tells the run that a bar is missing, and `run.toml` says so.

## Several instruments

Add an `instrument` column. A strategy needs `sleeves=`; a portfolio takes it as it is. `--universe A,B` runs some of the instruments, and `--deadline 5s` closes a cross-section 5 seconds after its first bar when an instrument is late.

In a run, as live, nobody knows which bar of an instrument is its last. A backtest does, and closes the position there. To do the same in a run, add a `_delist` column that is 1 on that bar and 0 on the others.

## What a run refuses

It says so before it starts, and writes nothing:

- a strategy that reads event inputs, including `adjusted()` prices, or trades a futures chain: a run doesn't record those yet;
- what `live()` refuses, such as a portfolio with `fills="close"`;
- a directory that holds a run of another strategy, or with other settings;
- a `--bar` that differs from the `bar=` the strategy declares.

A bar the strategy itself refuses, such as a price off its tick grid, stops the run with exit code 3. The bar stays in the record with the reason in `events.csv`. `weir replay` gives it to the strategy again, which must refuse it for the same reason, and says so.

A strategy whose broker applies splits (`splits=True`) needs a `_split` column in the bars, 1 where there is no split. One paid cash dividends (`dividends="cash"`) needs a `_cash` column too: the dividend per share on its ex-date's first bar, 0 elsewhere. A `_split`, `_cash`, `_delist` or `Category` value that isn't one stops the run with exit code 3 before the strategy sees it.

One detail when you compare a run with your own backtest of the same file: before pandas 3.1, `pandas.read_csv` can be off in the last digit of a float by default, and `CsvBars` isn't. There, read the file with `float_precision="round_trip"` and the two agree exactly. From pandas 3.1 they agree without it, and it gives a warning.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 2 | the backtest of the bars differs from the run: a bug in Weir, or `trades.csv`, `fills.csv` or an unfinished day's steps or outputs edited by hand |
| 3 | the bars can't be used: a missing column, a bar the strategy refuses, a bar said to have arrived before its end, or a finished day's files were changed |
| 4 | a bad argument, such as a mistyped command or option or a file that isn't there, or a strategy file that can't be loaded: the message names the line |
| 5 | refused: something a run doesn't support, another strategy or other settings than the run's, a halted run, or a run that stopped at a bar the strategy refused |
| 6 | another process is writing the run |
| 7 | halted by a limit or by `weir halt` |
| 8 | the run's files can't be written, such as on a full disk; what was written can still be replayed |
| 130 | stopped at once by a second Ctrl-C |
