# Case study: the bull flag with the video's buy-stop (design 0036, phases 1 to 3)

Ross Cameron's bull flag enters with a **buy-stop at the previous candle's high**: the order fills the moment the price trades through that high, inside the breakout candle. When the [bull-flag study](../bull-flag/) was run, Weir couldn't place that order, so the study buys at the next candle's open instead. It measured what that costs: a median **0.21 R per trade on 1-minute bars and 0.08 R on 5-minute bars**, with a mean of about zero (some breakouts fall back, and the next open is then cheaper).

[Design 0036](../../docs/design/0036-order-layer-v2.md)'s phase 1 adds the order: `Orders(entry_type=stop(price), expire=1)`, a buy stop good for the next candle only. This study reruns the bull flag with it, on the bull-flag study's own data, and checks that the gap the study estimated comes out of the engine trade by trade (§9 of the design).

**Status: built and tested on synthetic candles; not yet run on real data.** The real-data run needs the bull-flag study's Yahoo bars, which are fetched on the owner's machine (see "Running it"). Its report will go in `results.txt` and in this README once it has run.

## What changes, and what doesn't

The bull-flag study is **read, never changed**: its files are hashed by the live shadow run (its README, "Pre-registration"), and its pre-registered rules can't change mid-run. [buy_stop.py](buy_stop.py) loads its `study.py`, `pattern.py` and data in place.

- **The decision moves one candle earlier.** A buy-stop has to be at the broker before the breakout candle opens, so it is decided at the close of the last flag candle. `flag_ready` is the study's pattern with every rule read one candle earlier and no breakout candle yet (a test checks, for every variant, that the study's setup at a candle is exactly "ready at the candle before, and a breakout at this one", with the same flag low). If the next candle doesn't trade above the order, the order lapses at its close (`expire=1`), the flag has one more candle, and the next close decides again at the new candle's high.
- **Same stop, target, sizing (but for the run sized by risk, below), costs and stock filter**, read at the decision candle: the stop is the flag's low, the target the high of the day so far (the study's target for a breakout on the next candle), both fixed at the fill. $10,000 per stock-day, 100% of the sleeve per trade, each stock-day closed at its last bar.
- **What the buy-stop can't do.** The study skips a setup when the breakout candle *closed* at or above the target or at or below the stop, and checks the stock filter at that close. A buy-stop is placed before that close exists, so these checks are made on the decision candle instead. The two runs therefore take overlapping but different trades: the report lists the trades only one of them takes.
- **A touch fills.** A buy stop fills when the high reaches its level (§3.2 of the design); the study's breakout needs a high strictly above the previous high. A breakout candle whose high equals the previous high fills the buy-stop and is no setup in the study.
- **Stops act from the bar after the fill**, as in the study. Phase 2 of the design adds a second run with `exits_on_fill_bar=True`: the flag's low and the target then act on the breakout candle itself, from the moment the buy-stop fills (the study's README: "a breakout candle that reverses through the flag's low"). TradingView acts on the fill bar in the same way.
- **Sized by risk.** The study puts the whole $10,000 sleeve in every trade; the video sizes by risk. Phase 3 of the design adds a third run that risks $100 a trade (1% of the sleeve), in whole shares, with the number of shares fixed when the buy-stop is placed, as a broker needs it. The prices don't depend on the size, so the trades are the same ones; only the shares and the money change.

## What the report checks

On **the trades both runs take** (the same stock-day, the buy-stop filling on the candle before the study's next-open entry):

1. the buy-stop's fill equals the price the study already computes for the video's order, `max(breakout candle's open, previous candle's high)` (with no costs), and
2. the next-open entry less the buy-stop's fill, in R of the study's trade, reproduces the study's median gap (0.21 R on 1-minute bars, 0.08 R on 5-minute bars) on those trades.

Then the trades only one run takes, with their R; then, with stops on the fill bar, how many trades exit differently (and how many of those on their breakout candle), their R before and after, and the run's statistics; then, sized by risk, how many setups were too small for one share, how many entries cost more than the sleeve, and the run's statistics; and the headline table: trades, win rate, average R, P&L and the Sharpe ratio with no costs, 1 cent a share and 0.2% per side, for each timeframe and variant, the study's next-open run beside the buy-stop run.

## Running it

```bash
cd case-studies/bull-flag && python fetch_data.py   # once: the study's bars (about 75 minutes, git-ignored)
cd ../order-layer-v2 && python buy_stop.py          # prints the report and writes results.txt
```

The tests, on synthetic candles, need no data: `python -m pytest tests/test_order_layer_v2.py`.
