# Case study: the bull flag under four cost models (design 0039, phase 2)

The [bull-flag study](../bull-flag/) charges one cost for every trade: a cent a share as a fee, or 0.2% as a fee standing in for slippage. Real slippage is worse in the first minutes after the open, where the bull flag trades, and it moves the fill price, so the stops, targets and R should see it. [Design 0039](../../docs/design/0039-costs-over-time.md)'s phase 2 adds costs that change over time: a series, or a timetable by time of day (`by_time`). This study reruns the bull flag's headline pattern under four cost models (§9 of the design).

**Status: built and tested on synthetic candles; not yet run on real data.** The real-data run needs the bull-flag study's Yahoo bars, which are fetched on the owner's machine (see "Running it"). Nothing is bought. Its report will go in `results.txt` and in this README once it has run.

## The four rows

1. **A cent a share as a fee** (`commission_per_unit=0.01`): the study's own cost.
2. **A cent a share of slippage** (`slippage=0.01`): the same cent, now moving the fill price.
3. **0.2% of slippage** (`slippage_pct=0.2`), beside the study's 0.2% charged as a fee (3b).
4. **An open-heavy timetable**: three cents a share from 09:30 to 09:45 New York time, two until 10:30, then one. **These numbers are illustrative**, not measured. Real ones will come from comparing live fills with the backtest (design 0031) once there are live fills to measure.

Each fill is priced at its bar's start, which the study's bars are stamped with, so a timetable never looks at a bar before it happens.

## What the report gives

For each timeframe and row: the trades, and how many enter in each window (09:30-09:45, 09:45-10:30, later) with their average R; the average and median R after costs; the Sharpe ratio with both of the study's intervals (its formula's and the bootstrap over days); and the change against row 1. On the 1-minute study's median trade (a $3.93 entry with a 4-cent stop), a cent is a quarter of R each way, so a third cent in the opening window costs another quarter R on the trades there. How much that matters depends on how many trades fall in the window, which this run measures rather than assumes.

The bull-flag study is **read, never changed**: its files are hashed by the live shadow run, and its pre-registered rules can't change mid-run. [costs.py](costs.py) loads its `study.py` and data in place and builds the same strategy with each row's costs.

## Running it

```bash
cd case-studies/bull-flag && python fetch_data.py   # once: the study's bars (about 75 minutes, git-ignored)
cd ../costs-over-time && python costs.py            # prints the report and writes results.txt
```

The tests need no data: `python -m pytest tests/test_costs_over_time.py` runs the rows on the bull-flag tests' synthetic stock-days, and checks on a random-walk market with a planted time-of-day spread that the true timetable reproduces the planted costs exactly while a constant at their average undercharges the opening windows and overcharges the rest by a known amount.
