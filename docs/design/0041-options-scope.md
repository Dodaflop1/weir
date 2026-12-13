# Scoping note: should Weir support options, and what is the smallest useful version? (LUC-101)

Status: **Approved** (13 December 2026): the owner accepted the recommendation and the recommended answer to each question. **Phase 0 built** with design 0023's phase 4 (LUC-136): the guide section in the README's event inputs, and `examples/vix_regime.py`. A scoping note, not a design: it says what supporting options would take and recommends how much of it to do, so the owner can decide before anyone writes a full design. The note itself is docs only: writing it built nothing, bought or downloaded no data, and opened no account anywhere (phase 0 came later, with no new engine code). It reads designs [0020](0020-adjusted-prices.md) (adjusted prices), [0021](0021-capacity.md) (capacity), [0022](0022-margin.md) (margin), [0023](0023-events.md) (event inputs), [0038](0038-futures-rolls.md) (futures rolls) and [0039](0039-costs-over-time.md) (costs over time), and refers to [0001](0001-jit.md), [0004](0004-cross-sectional.md), [0014](0014-order-layer.md), [0015](0015-portfolio-broker.md), [0031](0031-fill-reconciliation.md), [0032](0032-chunked-input.md), [0034](0034-paper-trading-and-connectors.md) and [0036](0036-order-layer-v2.md).

## Plain-language summary

**The rule this note is judged by.** Weir adds something only if it extends what Weir can do, fixes a bug, or serves the original goal: a backtest that matches live trading, fills a trader could really get, and no peeking at the future. And nothing ships half-built.

**The recommendation.** Before 1.0, do only the smallest part: **write a guide and one worked example showing how to use numbers taken from option markets as signals, with no buying or selling of options.** Examples of such numbers are the VIX (the market's expected volatility, worked out from S&P 500 option prices), the gap between short-term and longer-term expected volatility, or how much more traders pay for crash protection than for upside. Weir can already read numbers like these: each one goes in with the time it became public, and Weir won't let a strategy use it before that time. So this adds no new ability and needs no new code. It is worth doing for the "no peeking" goal alone. These numbers are easy to stamp with the wrong time. A day's closing volatility is published 15 minutes after the stock market closes. Free files carry only a date, and the usual way of reading them makes that date's number visible from midnight, before it existed. Weir enforces the timing only once the time stamp and the table's settings are right. The guide's job is to say which ones to use.

**Not before 1.0: trading options.** Buying and selling real options would need a lot of new machinery. Each stock has hundreds of option contracts that start and stop trading. Prices are quotes, with a wide gap between the price you can buy at and the price you can sell at. The backtest would also have to handle *exercise* (the buyer of an option choosing to buy or sell the stock at the agreed price), *assignment* (the seller of an option being picked to deliver), what happens on the expiry date, and the deposit a broker asks for when you sell options. And trades often combine several options into one order. Doing part of this, say buying options but never selling them, would be the half-built feature the rule forbids. There is also no free history of option prices for US stocks, so we couldn't check that the backtest's fills are realistic. **I recommend leaving option trading until after 1.0, and until two planned pieces are built: futures contracts that expire and get replaced (design 0038), and fills at the real buying and selling price instead of the midpoint (design 0039).** Options would reuse both.

**What it costs.** The small part is one piece of documentation with an example. Option trading would be four phases after that: three large ones, each about the size of the futures design or bigger, and one medium one. One optional middle phase would let Weir compute option numbers itself.

**Free data.** Free option-derived numbers are enough to test the small part: Cboe's daily volatility indexes (Cboe runs the exchange that calculates the VIX), and the crypto exchange Deribit, whose prices and volatility index anyone can read without an account. Free histories of real US option prices, contract by contract, don't exist. Yahoo shows today's options and nothing older. Data companies charge for history, and I didn't check their prices. None of this needs a paid TradingView plan.

## 1. What makes options different

Everything Weir trades today is one instrument with one price per bar: a stock, a crypto pair, a perpetual, and soon a futures chain (0038) that holds one contract at a time. Options break that in four ways:

- **Many contracts at once.** SPY lists thousands of options across dozens of expiries and hundreds of strikes, with expiries on every trading day. A strategy doesn't trade "SPY options". It trades "the 30-day put whose strike is 5% below the price", and which contract that is changes every day.
- **Quotes, not trades.** Most contracts trade rarely. The usable price is a bid and an ask, often 5% to 20% apart on cheap or far-from-the-money contracts. The midpoint is not a price anyone can trade at.
- **Derived numbers.** Implied volatility and the Greeks (delta, gamma, vega, theta) aren't in the data. They come from a pricing model that needs interest rates, dividends and, for American-style options (US single stocks and ETFs; SPX options are European-style), early exercise.
- **Life events.** An American-style contract can be exercised early. Exercises are assigned at random to short sellers, and a contract expires into stock or cash. Expiry is when the position stops existing and turns into something else.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternatives, and why not |
|---|---|---|---|
| D1 | How much of options before 1.0? | **Only the signal side: a guide and an example for option-derived series fed in as event data (0023), with no option orders** (§3). | (a) **Option trading** (§4, phases 2–5 of §6): three large phases and a medium one, with no free US data to check fills against; it would delay 1.0 by a lot. (b) **Long options only** (buy calls and puts, never sell): half the broker work, but a strategy can't hedge or spread, and selling is what most option strategies do: half-built. (c) **Nothing:** these series are easy to stamp wrongly, and the traps (§3.2) are cheap to document. |
| D2 | The shape of option data in the small version | **A fixed set of named columns in an event table**: for example `iv_30d`, `skew_25d`, `term_slope` or `vix`, each row with its `known_at`. The columns are computed outside Weir, from whatever source the user has. | (a) **A surface type** (a grid of strike by expiry per row): a new data shape in the compiler, the IR and both engines, for something a few named points already capture. (b) **Raw chains in Weir** (§6, phase 1): needs an implied-volatility solver in the engine (D4). |
| D3 | What the small version ships | **A guide section and one example script on synthetic data, with an optional path to a Cboe file the user downloads; no new API.** `tests/test_examples.py` runs every script in `examples/` with no network, so the example generates its own VIX-like series, as 0023's earnings example does (0023 §7.2). With `--csv PATH` it reads a Cboe history file the user saved. It shows each timing trap of §3.2 leaking in plain pandas and handled by Weir once declared correctly. It folds into **0023's phase 4** (validation, examples and README; not built) rather than being a separate PR. | (a) **A helper that downloads the VIX**: Weir doesn't fetch data anywhere else, a downloader breaks when the site changes, and the example test has no network. (b) **Commit Cboe's files**: their terms may not allow redistribution. (c) **Docs only, no example:** the traps are easier to see on numbers. |
| D4 | Who computes implied volatility and Greeks | **The data does, not Weir, until a later design.** A user brings them in as columns. | **Weir computes them.** Weir already has `exp` and `log`, and Rust == Python is already promised bit for bit only on programs without `log`, `exp` and `pow`, since the system maths libraries may differ in the last digit (README, "Two independent implementations agree"; 0001 §5). An implied-volatility solver iterates on those functions, so it magnifies such differences, and every option program would fall under that exclusion. Solvable (Weir's own implementations of the functions), but it is real work and belongs in a full design. |
| D5 | If option trading is wanted after 1.0, in what order? | **After 0038 and 0039 are built, as one design covering longs, shorts, expiry and assignment together, then multi-leg orders** (§6). | **Start with longs alone and add shorts later:** each phase would ship a broker that gets a common strategy (a covered call, a put sale) wrong or can't express it. |

## 3. The smallest useful version

### 3.1 What it is

Option-derived numbers enter as an event input under 0023, which is built in the Python engine (phases 1 and 2: backtests and live). Rust support comes with 0023's phase 3, with no extra work here.

```python
@strategy(size=percent_of_equity(95))
def vol_regime(t: Time, open: Price, high: Price, low: Price, close: Price,
               vol: Events(vix=Price, vix3m=Price, bar="session", calendar="XNYS",
                           dates="end", tz="America/New_York")) -> Orders:
    contango = vol.vix3m / vol.vix - 1        # > 0: the market expects calm to continue
    return Orders(entry=where(contango > 0.05, 1.0, 0.0),
                  exit=contango < 0)
```

- **The lag.** With `dates="end"`, day D's VIX is known at the end of day D, local time. A session bar for day D ends at 16:00, before that, so the value first appears on day D+1's row. The strategy decides at the end of day D+1 and fills at the open of day D+2. Stamping the real 16:15 publication time gives the same rows.
- **Daily bars.** `bar="session"` refuses bars labelled at midnight. The guide shows `calendars.restamp_daily(df, "XNYS")`, which moves date labels to session opens.
- **Surfaces.** `Events` fields are scalars, so a surface enters as the few points a strategy reads (D2), as practitioners usually reduce it: constant-maturity, constant-delta points such as 30-day implied volatility at the money, or a 25-delta put minus a 25-delta call.

Nothing new is needed in the language. The guide says, for each common source, which stamp and declaration to use.

### 3.2 The timing traps

Weir enforces the timing once the stamp and the declaration are right. It can't tell whether a stamp is honest (0023 §11). So each row below says what the user must declare, and what Weir does then.

| Trap | What goes wrong in pandas | What the user declares, and what Weir then does |
|---|---|---|
| **The day's closing implied volatility used during the day** (the issue's example) | A daily IV joined to the same date's bar lets an entry at that day's open, or a market-on-close order, use a number computed after the close. | With a true `known_at`, the value appears on the first row whose end reaches it (0023 D3), so the order fills at a later open, and a market-on-close exit can't read it (W0106, extended in 0023 D9). |
| **Options close after stocks** | Index options (SPX), options on broad ETFs (SPY, QQQ, IWM) and the VIX print until 16:15 New York time; stocks close at 16:00. A 16:15 number used for a 16:00 close order is 15 minutes in the future. | Stamp `known_at` at 16:15, or use `dates="end"`. Then a session bar ending at 16:00 doesn't see it until the next session. **Stamped 16:00, it leaks into the 16:00 close:** Weir can't know the stamp is wrong. |
| **Date-only files** | Cboe's and most free daily files carry a date. `pd.to_datetime` reads it as midnight, so the whole day sees the value. | Read the dates as true date types with `dates="end", tz="America/New_York"` (0023 D2). True date types without `dates=` are refused. **Left as pandas midnights, they only warned (W0918) and still leaked**; since 0023's phase 4 (LUC-134) such a column is refused unless declared `real_midnights=True`. |
| **Recomputed history** | A vendor's IV history recomputed later with revised rates, dividends or a new model is a "latest" table stamped with the original dates. | Caught only if declared `vintage="restated"`: values are then typed `Restated`, and reaching an order is W0220 (0023 D6). |

Two more traps belong to option trading, outside the small version: choosing contracts with hindsight (from a later file, or only from contracts still listed today; a full design would reuse 0038's rule that a choice uses only numbers public at the time), and filling at midpoints (a full design would fill at the bid or ask, §4).

### 3.3 What it is not

It doesn't let a strategy hold an option, roll one, or see an option's price as its own price. A VIX column is a number a signal reads; a strategy can't trade it. Trading VIX futures would be a futures chain under 0038, not an option.

## 4. What full support would need

Each piece, mapped to the design it would extend. "New" means no existing design covers it.

| Piece | What it needs | Closest existing design, and the gap |
|---|---|---|
| **The contract chain** | A table of contracts (underlying, expiry, strike, call or put, multiplier, exercise style, settlement), listings and expiries, and a causal selection rule ("30 days, delta 0.25, nearest strike") evaluated at each decision. | **0038** is the closest analogue: a contract table with expiries, a chain stage written into the IR, roll rules that use only numbers known at the time, and an `expiry` exit reason. The gap: 0038 holds one contract and knows the next. An option book holds many, picked from hundreds on two axes (strike and expiry). The panel lanes of 0004, with 0023's listings, show how instruments can appear in the middle of a run. |
| **Quotes and spreads** | Bid, ask and their sizes per contract per bar; fills on the quote side; stale quotes. | **0039**'s spread series charge market orders the half spread over time, and its D7 sets when limits and stops trigger on the quote. **0021** caps fills at a share of volume. Option volume is often zero, so the cap would read the quoted size instead, which today's bars don't carry: new. |
| **Implied volatility and Greeks** | A pricing model (Black-Scholes or Black-76; a tree for American exercise), rates and dividends as inputs, and a volatility solver. | **New.** Rates and dividends can come in as 0023 events. Determinism across engines is the main risk (D4). |
| **Exercise and assignment** | Early exercise of American-style options (calls before a dividend, deep in-the-money puts). Assignment of shorts, which the clearing house allocates at random, so it can only be a rule ("assigned when in the money by more than the time value left"). The option position turning into stock. | **New.** 0020's actions table would also have to adjust strikes and multipliers at splits and special dividends, as the exchanges do: an extension of **0020**, not built. |
| **Expiry** | Automatic exercise when in the money at expiry, cash settlement for index options (some on the next morning's opening prices), delivery of stock for others, pin risk. | **0038**'s `expiry` exit reason and its rule that nothing may be held past expiry. Settling into another instrument is new: the strategy broker holds one instrument per strategy or sleeve today. |
| **Margin** | Long options paid in full. Shorts and spreads on a strategy-based formula (US Reg T, for a naked short: roughly 20% of the underlying, less the amount out of the money, plus the premium received, with a floor). Portfolio margin for larger accounts. | **0022** gives the account, maintenance, liquidation and the per-contract dollar margin 0038 D7 adds. A requirement that depends on combinations of legs is new. |
| **Costs** | A per-contract commission plus exchange and regulatory fees; a spread that widens near the close and on news. | The order layer's `Costs` already takes a commission per unit and per order (0014); **0039** adds spreads and slippage that change over time. Little new. |
| **Multi-leg orders** | A spread, straddle or covered call is one order of several legs at a net price, filled together or not at all. | **0014**, **0036** and **0015** handle one instrument per order, or many independent ones. New. |
| **Data size and live** | A chain is thousands of series; live needs a broker that streams chains. | **0032** (chunked input) for size; **0034** (paper trading and connectors) for live, with an options-capable connector added. |

## 5. Free data for testing

The owner pays for nothing, so this is what exists without paying. **This session's network blocks these sites, so nothing below was downloaded or checked from here.** The descriptions are what each provider documents publicly; anything the build relies on would be checked first.

| Source | What it gives, free | Limits |
|---|---|---|
| **Cboe index history** (daily files on cboe.com) | Daily closes of VIX-family and other indexes (open, high, low and close for the VIX family: 9-day, 3-month and 6-month VIX), plus VVIX and SKEW. Decades of history for the VIX. | Daily only, stamped with dates (§3.2). Index levels, not option prices. Enough for the small version's optional real-data path. Redistribution terms not checked, so not committed (D3). |
| **Deribit public API** (crypto options) | Live option chains for BTC and ETH with bids, asks, implied volatility and Greeks; trade history including expired contracts; the DVOL volatility index in hourly or daily bars. No account needed for market data. | Crypto only, and far fewer contracts than US equities. Trade history isn't quote history, so fills on old quotes can't be checked. The best free test bed for a chain if option trading is ever built. |
| **Tardis.dev free samples** | Full order-book and quote files for Deribit options, for the first day of each month, without an API key (as its documentation states). | One day a month; the files are large, so this note didn't download any. Useful for checking quote-side fills on a few days. |
| **Yahoo Finance option chains** (as the `yfinance` package reads them) | Today's chain for a US ticker: bid, ask, last, volume, open interest and Yahoo's own implied volatility, delayed. | **No history at all.** The only free way to get US history is to save a snapshot every day from now on. That takes months before it is worth testing on, and Yahoo's terms allow personal use only. |
| **The owner's broker** | Many brokers show option chains to account holders; some export history. | Depends on the broker; market data subscriptions can cost money. Not checked. |

Not free, and not checked: historical US option quotes from Cboe DataShop, OptionMetrics, ORATS, OptionsDX and similar vendors, some of which need a sign-up even for samples. **No paid TradingView plan is needed for anything here:** none of these sources goes through TradingView.

## 6. Rough build cost, in phases

Sizes are relative to designs already written: "small" is one PR, "large" is about the size of 0038 (a design plus four or five PRs).

| Phase | What | Size | Depends on | Free data to validate it |
|---|---|---|---|---|
| **0. Option-derived signals** (recommended for 1.0) | The guide section and example of §3 (D3). No new API. | Small: part of 0023's phase 4 | 0023 phases 1–2 (built) | Synthetic; Cboe daily indexes or Deribit DVOL, downloaded by the user |
| 1. Chains as input, signals only (optional) | Weir reads a chain table and computes named points itself (30-day ATM volatility, skew), causally. Needs its own deterministic volatility solver (D4). | Medium to large | Phase 0 | Deribit chains; Yahoo snapshots saved going forward |
| 2. Single-leg options, long and short | Contract table and selection rule, quote-side fills, expiry and settlement, exercise and assignment rules, option margin for single legs, settling into stock. Shipped as one piece (D5). | Large, more than 0038 | 0038, 0039, 0022 built | Deribit only (crypto). No free US history. |
| 3. Multi-leg orders and strategy margin | Spreads, straddles, covered calls as one order; margin on combinations. | Large | Phase 2, 0036 | Deribit only |
| 4. Live | An options-capable connector under 0034; streaming chains; reconciliation (0031) per contract. | Large | Phase 3, 0034 | A paper account, if the broker offers one free |
| 5. US equity validation | The real check of fills against US quote history. | Medium | Phase 2 | **None free.** Needs bought data or months of saved snapshots. |

Option trading (phases 2 to 5) is more work than the futures designs (0020 and 0038) and the cost design (0039) put together. None of it is needed for any case study Weir has today.

## 7. Recommendation

1. **D1:** before 1.0, phase 0 only, folded into 0023's phase 4 (D3).
2. **D2 and D4:** option data as named columns computed outside Weir.
3. **D5:** no option trading before 1.0; after it, one design for single legs, long and short, once 0038 and 0039 are built. Phase 1 only if the owner wants to research with raw chains.

## 8. Out of scope for this note

- A full design for any phase. This note only sizes them.
- Options on futures (for example options on NQ), which would combine §4 with 0038's chain of underlyings.
- Volatility products that aren't options: VIX futures (a 0038 chain) and volatility ETFs (ordinary instruments, with 0020's adjustments).
- Market making and order-book simulation: Weir models a trader taking quotes, not posting them.

## 9. Questions for the owner (decided)

The owner's answers (13 December 2026): (1) options only as a signal for now; (2) phase 0, the guide section and the worked VIX example, goes in before 1.0 as part of 0023's phase 4; (3) the broker question waits until option trading comes up.

1. **Do you want to trade options yourself, or only use option markets as a signal? If you want to trade them, which ones: US stock or index options, or crypto options on Deribit?** Recommended: **only as a signal, for now.** **Decided: accepted.** That needs nothing beyond phase 0, and trading can be decided after 1.0.
2. **Should phase 0 (a guide section and a worked VIX example, no new code) go in before 1.0?** Recommended: **yes, as part of 0023's phase 4.** **Decided: accepted.** It is small, and it stops the two leaks Weir can't catch on its own: a 16:00 stamp on a 16:15 number, and dates left as midnights.
3. **If you trade options later, does your broker give you option-chain history for free?** Recommended: **check when option trading comes up, not now.** **Decided: accepted.** The answer decides whether option fills could ever be checked against real US quotes without buying data.
