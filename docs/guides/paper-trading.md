# Paper trading: run a strategy on paper

`weir run` feeds bars to a strategy or a portfolio one closed bar at a time, as a live process would, fills its orders on paper and keeps a record. Everything it writes can be checked: the backtest of the bars it recorded gives the same run again, bit for bit.

The bars come from a file, or from a feed that another program of yours writes. A run can be stopped, or killed, and continued. Limits and real brokers are later phases of [design 0034](../design/0034-paper-trading-and-connectors.md). Nothing here needs an account or a key, and nothing connects to a network.

**Paper trading is provisional.** `weir.run`, `weir run` and `weir replay` may still change in a 1.x feature release, with a changelog entry. So may the files a run writes.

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

For several instruments, whose bars name them, write `universe = ["EUR_USD", "GBP_USD"]` instead of `instrument`, and for a deadline a table `[assembler]` with `deadline = "5s"`. The file can also have `engine`, `clock_tolerance` (how early a bar may come, 2 seconds unless you say otherwise) and `until_end`, and in `[bars]` `format`, `time` (the name of the time column) and `tz`. Anything else is an error, so a misspelt setting can't be missed. Limits and real brokers aren't built yet, and their settings are refused.

This is not the `run.toml` in a run's directory. That one is the run's record, and Weir writes it.

## What fills an order

The backtest's own broker does. An order decided at a bar's close fills on the next bar, at the prices, costs, caps and margin the strategy declares. There is no second fill model, so a paper run and a backtest can't fill differently. It also means a paper run says nothing about how a real broker would have filled you.

## The record

A run needs a directory of its own. The files are plain text, and nothing in them depends on when the run was made: the same strategy on the same bars, with the same settings and the same Weir, gives the same files. Only the paths of the strategy and the bars in `run.toml` can differ, and, for a run that was continued, the lines about its restarts. The paths are written relative to the run's directory, so they name your home folder only when the two are far apart. Move the run or the strategy, and you tell `weir replay` where it is with `--strategy`.

| File | What it holds |
|---|---|
| `run.toml` | the program's fingerprint, Weir's version, the engine and the run's settings |
| `bars/DAY.csv` | every bar the strategy was given, written before it saw the bar |
| `steps/DAY.csv` | per bar: the account, the fills on it, and the orders to have working for the next |
| `outputs/DAY.csv` | per bar: every column of the backtest's `res.bars` |
| `trades.csv` | one row per closed trade, from the end of the warm-up on |
| `fills.csv` | every fill; its `commission` is empty for a strategy, which means not given, not zero (below) |
| `closes.csv` | when each cross-section of a panel closed and why, and the late bars |
| `events.csv` | the starts, restarts and stops, the end of the warm-up, and bars that were missing, repeated, revised, early, refused or not used |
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
| 5 | refused: something a run doesn't support, another strategy or other settings than the run's, or a run that stopped at a bar the strategy refused |
| 6 | another process is writing the run |
| 8 | the run's files can't be written, such as on a full disk; what was written can still be replayed |
| 130 | stopped at once by a second Ctrl-C |
