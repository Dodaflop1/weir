# Case study: can tomorrow's data change a decision the system already made today?

A system that makes decisions over time should only use what it knew at the moment it decided. If it quietly uses information from later, its record of past decisions looks far better than anything it could do for real. In trading this is called **lookahead bias**, and it is one of the most common reasons a strategy that looked great on past data fails when it trades for real.

I planted one realistic lookahead bug in a small trading strategy, then found it the way I would if I didn't know it was there: notice the result is suspicious, run a test that isolates the cause, trace it to one line of code, fix it, and re-check on data that wasn't used along the way. Then I planted four more kinds of leak to see which checks catch which, and ran the first bug on a clock with daylight saving. It is not a strategy that makes money: on the data used here, none can.

**[Explore it interactively →](https://dodaflop1.github.io/weir/lookahead-replay/)** Pick a cutoff and watch which past decisions change. New to Weir? [Start here](https://dodaflop1.github.io/weir/tutorial/).

- **The backtest looked convincing.** With the bug, the strategy returned **+94%** over two years, a Sharpe ratio of **1.79**, on prices where no strategy can win. After the fix: **−11%** and **−0.22**.
- **The check found it.** Changing only the prices after a cutoff changed decisions made *before* the cutoff, but only for cutoffs between 19:00 and midnight local time.
- **The pattern pointed to one line**, which read the dates of a daily price table as UTC dates when they were local dates. Each day's closing price was treated as known five hours before the day ended.
- **The fix held on fresh data:** on 50 new price histories with 4 random cutoffs each, no earlier decision or input changed in any of the 200 checks.
- **Weir's compiler didn't catch this bug, and couldn't.** The leak was in an input built in pandas before the Weir rule saw it. Written inside a Weir rule, the same kinds of leak are compile errors (W0101, W0102, W0104); one kind, a column delivered with the future already baked in, passes the compiler *and* the check.

![Two panels. Top: with the bug, the backtest climbs to +94% over two years; after the fix it ends at -11%. Bottom: changing only the prices after a cutoff changed earlier decisions at 36 of 240 cutoffs with the bug, all of them between 19:00 and 23:00 local time, and at none after the fix.](figure.png)

The full output is in [results.txt](results.txt), and the numbers on this page are copied from it. A test fails if results.txt, the website's data or the example's output below drift from what the code prints; the numbers typed into this page are checked by hand.

## A few words used below

- **Backtest:** replaying a strategy over past prices to see how it would have done.
- **Random walk:** prices where every move is random and unrelated to earlier moves. Nothing can predict the next move, so the honest long-run result for any strategy is no edge at all.
- **Sharpe ratio:** a strategy's average return divided by how much its returns swing around, scaled to a year. About 0 means no edge. Above 1 is usually called good, and above 2 over years is rare.
- **Cutoff:** a moment in the history. Everything up to it is kept; everything after it is the "future" the check changes.

## The setup

Two years of hourly prices (17,520 of them) from a random walk with seed 7, in a market that trades around the clock, stamped in the exchange's local time, five hours behind UTC. Every hour the strategy looks at three numbers and decides how much to hold:

| Input | What it measures |
|---|---|
| `momentum` | how much the price moved over the last 24 hours |
| `volatility` | how much the price has been jumping around over the last week |
| `daily_trend` | how the latest daily closing price compares with the one before |

The inputs are prepared in pandas ([pipeline.py](pipeline.py)). The decision rule is a Weir `@signal`: follow the trend when the daily trend and the momentum agree, and hold less when the market is jumpy. The daily closes come from a separate daily table, the way a data vendor ships them: one row per date, no time zone. Each local day ends at local midnight, and that is when its close becomes known.

**The bug** is one ordinary-looking line that turns each date into "the moment this close became known":

```text
return (dates + pd.Timedelta(days=1)).dt.tz_localize("UTC")   # flawed
return (dates + pd.Timedelta(days=1)).dt.tz_localize(tz)      # fixed: the exchange's local time
```

Midnight UTC is 19:00 local. So from 19:00 every evening, the strategy already knows the price at which the day will close.

**Why the result looks convincing:** it is not absurd. A Sharpe ratio of 1.79 is good, not unheard of. The curve climbs with ordinary dips, the strategy trades every day, and nothing crashes or warns.

## The check

"Can tomorrow's data change a decision already made today?" can be tested without reading the code:

1. **Replay the same history twice** and confirm every decision is identical, bit for bit. Otherwise a difference in the next step could be noise. All 17,520 matched.
2. **Change only the future.** Pick a cutoff, keep every price up to it, replace every price after it with a different random path, and rebuild everything from scratch: inputs, then decisions. In an honest system, every decision up to the cutoff stays exactly the same.
3. **If one changes,** report the first value that changed, in the decisions and in each input.

The check is [replay_check.py](replay_check.py), which works on any pipeline (see [below](#use-the-check-on-your-own-pipeline)). I ran it at every hour of 10 random days, 240 cutoffs:

- With the bug, a decision before the cutoff changed at **36 of 240** cutoffs, and an input at **50**. The earliest changed decision was 0 to 4 hours before its cutoff.
- All of them fell at local hours 19 to 23, and the only input that ever changed early was `daily_trend`.
- That pointed at the daily table. Measured directly, **3,650 of 17,520 hours** used a daily close recorded up to **5 hours later**: every hour from 19:00 to 23:00, every day.

## What changed my mind along the way

**One random check usually misses this bug.** It only shows when the cutoff falls in the last five hours of a day, about one cutoff in five. On fresh data, the decision check caught it in **32 of 200** random checks, and with 4 checks per history it was caught in only **27 of 50** histories.

**Comparing decisions alone isn't enough.** At 14 of the 50 late-evening cutoffs, the leaky input changed but no decision did: in every one, the position was already at its maximum size all evening. Comparing the inputs as well caught all 50. On the fresh data, decisions caught 32 of the 43 late-evening cutoffs, and inputs caught all 43.

**Shuffling the future isn't enough either.** My first version of the general check replaced the future by shuffling its rows. On a toy pipeline that compares each price with the average of the whole history, it caught 6 of 20 cutoffs on my machine, and those only through floating-point rounding, which can differ between machines: an average doesn't depend on the order of what it averages. The check now redraws the future rows at random, with replacement and never a row in its own place, which moves totals and averages too.

## The fix, and the re-check on fresh data

The fix reads the daily dates in the exchange's local time, which is what they are. On the same history: Sharpe ratio **−0.22** (total return −11%), no hour uses a future close, and **0 of 240** cutoffs change an earlier decision or input.

Then I re-ran the check on data that played no part in finding or fixing the bug: **50 new price histories** (seeds 1000 to 1049), each with **4 random cutoffs**.

| | With the bug | After the fix |
|---|---|---|
| Checks where an earlier decision changed | 32 of 200 | 0 of 200 |
| Checks where an earlier input changed | 43 of 200 | 0 of 200 |
| Sharpe ratio across the 50 histories: median (lowest to highest) | 2.20 (0.34 to 3.04) | 0.17 (−1.71 to 1.52) |

All 43 input catches were at the 43 cutoffs that fell between 19:00 and 23:59. The bug made money on every fresh history; after the fix, results scatter around zero.

## Four more ways to leak

The same 240 cutoffs on the same history, for five versions of the pipeline. "Reach" is how far before the cutoff the first change was.

| Version | Where the leak is | Earlier decision changed | Earlier input changed | Reach | Sharpe | Written in the Weir rule |
|---|---|---|---|---|---|---|
| 1. clock mismatch (above) | an input built in pandas | 36 of 240 | 50 of 240 | 4 hours | 1.79 | can't be written there |
| 2. whole-history average | an input built in pandas | 240 of 240 | 240 of 240 | to the start | −0.22 | refused: W0102 |
| 3. centred smoothing | an input built in pandas | 235 of 240 | 240 of 240 | 11 hours | 5.41 | refused: W0104 |
| 4. leaky column, delivered | the data itself | 0 of 240 | 0 of 240 | – | 1.79 | can't be written there |
| 5. no bug (the fix) | nowhere | 0 of 240 | 0 of 240 | – | −0.22 | compiles |

- **The whole-history average** standardises `daily_trend` with its average and spread over all two years. It leaks without flattering the backtest: the same Sharpe ratio as the fix. Every past value depends on the future, and the check finds it at every cutoff.
- **Centred smoothing** averages momentum over a window centred on each hour, half of it in the future. It is the most convincing result here, a Sharpe ratio of 5.41, and the easiest leak to catch.
- **The leaky column delivered ready-made** is the clock bug's `daily_trend`, computed from the whole history by someone else and handed over as data. It passes every check: its future was baked in before the data arrived, so changing the future changes nothing the check can see. Only knowing where the data came from would catch it.

## What the compiler catches, and what it can't

Weir checks what a rule does with its inputs. Written inside a rule, all three of these are refused; the messages are Weir's own, printed by the study (section 7 of [results.txt](results.txt)):

```text
error[W0101]: lookahead bias: this reads data from the future
error[W0102]: lookahead bias: `.mean()` summarises the whole history, including the future
error[W0104]: lookahead bias: centred window uses future ticks
```

None of the five versions above has its leak in the rule. To the rule, `daily_trend` is just a column of numbers, so every version compiled. **The replay check caught the clock bug, not the compiler**, and neither caught the delivered column. They cover different ground.

## The same bug on a real clock

New York changes its clock twice a year: UTC−5 in winter, UTC−4 in summer. On the same random moves stamped in New York time, the same line leaks five hours in winter (1,270 hours, at 19:00 to 23:00) and four in summer (1,904 hours, at 20:00 to 23:00). At every hour of 10 random winter days and 10 summer days, the check flagged 50 of 240 winter cutoffs, all at 19:00 to 23:00, and 40 of 240 summer ones, all at 20:00 to 23:00; the fixed version, none. The check needed no change: the leak follows the clock, and so do the cutoffs that expose it.

## Use the check on your own pipeline

[replay_check.py](replay_check.py) is one file that needs only numpy and pandas. Give `check` a function that runs your whole pipeline, from raw data to decisions, the data, and some cutoffs. Return the intermediate values as extra columns, not just the final decision: that's how the capped-position cases above were caught. This is [example.py](example.py):

```python
import numpy as np
import pandas as pd

from replay_check import check, random_cutoffs

# 1,000 prices from a random walk, standing in for your own data
rng = np.random.default_rng(0)
data = pd.DataFrame({"price": 100 + np.cumsum(rng.normal(0, 1, 1_000))})


def honest(d):  # each price against the average of the last 20
    return d.price - d.price.rolling(20).mean()


def leaky(d):  # each price against the average of the whole history
    return d.price - d.price.mean()


cutoffs = random_cutoffs(len(data), 50, seed=1)
print(check(honest, data, cutoffs).summary())
print()
print(check(leaky, data, cutoffs).summary())
```

```text
Same data, run twice: the output was identical over 1,000 rows.
Changed only the data after a cutoff, at 50 cutoffs: a value at or before the cutoff changed at 0 of them.
No value at or before any cutoff changed. That is evidence, not proof: the check only sees leaks that the changed data can reveal.

Same data, run twice: the output was identical over 1,000 rows.
Changed only the data after a cutoff, at 50 cutoffs: a value at or before the cutoff changed at 50 of them.
First failure: cutoff at row 115. Column 'price' changed first, at row 0 (115 rows before the cutoff).
Columns that changed before a cutoff: price.
```

`check` also takes `change_future=` for a change that suits your data (this study replaces prices with a new random path), and `columns=` to compare only some outputs.

## What this does not prove

- **Passing the check is not proof that there is no leak.** It only finds leaks that the data it changes can reveal. A column built elsewhere with hindsight, a price table revised after the fact, a list of assets chosen with hindsight or a wrong timestamp in the raw file never changes when the future does: the delivered column above passes every check.
- **The fresh re-check is evidence, not proof.** The fix passed 200 of 200 checks, but this bug shows at about one random cutoff in five, so a narrower leak could pass 200 checks too.
- **Fixing the leak doesn't make the strategy good.** On a random walk it has no edge, and one fresh history still scored a Sharpe ratio of 1.52 by luck alone. A good-looking two-year backtest can be chance.
- **The data is synthetic and simplified:** no opening hours, holidays, trading costs or real market behaviour.
- **Checked on three operating systems, not on every setup.** The printed output matched line for line on Linux, macOS and Windows, on Python 3.11 and 3.13 and with different numpy versions: Weir's tests compare it with results.txt on every change.

## Reproduce

```bash
pip install numpy pandas matplotlib
python study.py          # prints the report (results.txt is one run), redraws figure.png and site/data.js
```

Run it from this folder. It needs no download and no network, and takes about 20 seconds with the Rust engine (`python scripts/build_engine.py` from the repository root); without it Weir falls back to its Python engine, which gives the same bits more slowly. `python study.py --no-figure` skips the figure and works without matplotlib. The website is `site/`, and its data is `site/data.js`. To see it as it is published, serve the folder (`python -m http.server -d site`) and open http://localhost:8000; opened straight from disk it still works, but some browsers block its fonts and use system ones. The tests are `tests/test_lookahead_replay.py`.

## Files

| File | What it is |
|---|---|
| [pipeline.py](pipeline.py) | the system under test: data, inputs, the Weir rule and every planted bug |
| [replay_check.py](replay_check.py) | the general check, for any pipeline |
| [study.py](study.py) | the investigation, in the order above |
| [example.py](example.py) | how to use the check on your own pipeline |
| [results.txt](results.txt) | the full output of `python study.py` |
| [figure.png](figure.png) | the figure |
| [site/](site/) | the interactive website and its data |
