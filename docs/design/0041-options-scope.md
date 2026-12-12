# Scoping note: should Weir support options, and what is the smallest useful version? (LUC-101)

Status: **Proposed, awaiting the owner's approval.** A scoping note, not a design: it says what supporting options would take and recommends how much of it to do, so the owner can decide before anyone writes a full design. Docs only: nothing is built, no data was bought or downloaded, and no account was opened anywhere. It reads designs [0020](0020-adjusted-prices.md) (adjusted prices), [0021](0021-capacity.md) (capacity), [0022](0022-margin.md) (margin), [0023](0023-events.md) (event inputs), [0038](0038-futures-rolls.md) (futures rolls) and [0039](0039-costs-over-time.md) (costs over time).

## Plain-language summary

**The rule this note is judged by.** Weir adds something only if it extends what Weir can do, fixes a bug, or serves the original goal: a backtest that matches live trading, fills a trader could really get, and no peeking at the future. And nothing ships half-built.

**The recommendation.** Before 1.0, do only the smallest part: **signals that read numbers taken from options, with no option orders.** Examples of such numbers are the VIX (the market's expected volatility, calculated from S&P 500 option prices), the gap between short-term and longer-term expected volatility, or how much more traders pay for crash protection than for upside. Weir can already read numbers like these. They come in as event data, each stamped with the moment it became public (design 0023, already built in the Python engine). So this costs a guide page and one worked example, with no new engine code. And it serves the original goal directly, because option-derived numbers are full of timing traps that Weir's rules already catch: for example, using a day's closing volatility to trade during that same day.

**Not before 1.0: trading options.** Buying and selling real option contracts would need a lot of new machinery. Each stock has hundreds of contracts that appear and expire. Prices are quotes with wide gaps between the buying and selling price. The broker must handle exercise, assignment, expiry and option margin. And trades usually combine several contracts into one order. Doing part of this, say buying calls and puts but never selling them, would be the half-built feature the rule forbids. There is also no free history of option quotes, so we couldn't check that the fills are realistic. **I recommend leaving option trading until after 1.0, and after the futures chain (0038) and quote-side fills (0039) are built, since options would reuse both.**

**What it costs.** The small part is one PR of documentation and an example. Full option trading would be five large phases, each about the size of the futures design (0038) or bigger (§6).

**Free data.** The free option-derived series are enough to test the small part: Cboe's daily volatility indexes, and Deribit's crypto volatility index and option prices, which come from a public API that needs no account. Free histories of real option quotes, contract by contract, don't exist for US stocks. Yahoo shows today's option chains and nothing older. Data vendors charge for history, and I didn't check their prices (§5). None of this needs a paid TradingView plan.

## 1. What makes options different

Everything Weir trades today is one instrument with one price per bar: a stock, a crypto pair, a perpetual, and soon a futures chain (0038) that holds one contract at a time. Options break that in four ways:

- **Many contracts at once.** SPY lists thousands of options across dozens of expiries and hundreds of strikes, with new ones listed and old ones expiring every week. A strategy doesn't trade "SPY options". It trades "the 30-day put whose strike is 5% below the price", and which contract that is changes every day.
- **Quotes, not trades.** Most contracts trade rarely. The usable price is a bid and an ask, often 5% to 20% apart on cheap or far-from-the-money contracts. The midpoint is not a price anyone can trade at.
- **Derived numbers.** Implied volatility and the Greeks (delta, gamma, vega, theta) aren't in the data. They come from a pricing model that needs interest rates, dividends and, for US single-stock options, early exercise.
- **Life events.** A contract can be exercised early, is assigned at random to a short seller, and expires into stock or cash. Expiry is when the position stops existing and turns into something else.

The lookahead risks are real, and they are where Weir helps (§3.2).

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternatives, and why not |
|---|---|---|---|
| D1 | How much of options before 1.0? | **Only the signal side: option-derived series fed in as event data (0023), with no option orders** (§3). | (a) **Full support** (§4): five large phases with no free data to check fills against; it would delay 1.0 by a lot. (b) **Long options only** (buy calls and puts, never sell): half of the broker work, but a strategy can't hedge or spread, and selling is what most option strategies do: half-built. (c) **Nothing:** gives up a cheap gain, because the main traps are timing traps that Weir already catches. |
| D2 | The shape of option data in the small version | **A fixed set of named columns in an event table**: for example `iv_30d`, `skew_25d`, `term_slope` or `vix`, each row with its `known_at`. The columns are computed outside Weir, from whatever source the user has. | (a) **A surface type** (a grid of strike by expiry per row): a new data shape in the compiler, the IR and both engines, for something a few named points already capture. (b) **Raw chains in Weir** (§6, phase 1): needs a volatility solver in the engine (D4). |
| D3 | What the small version ships | **A guide page and one worked example on free data, with no new API.** The example is a daily SPY signal on the VIX term structure. It shows each timing trap of §3.2 leaking in plain pandas and refused or handled by Weir. | (a) **A helper that downloads the VIX**: Weir doesn't fetch data anywhere else, and a downloader breaks when the site changes. (b) **Docs only, no example:** the traps are easier to see on real numbers. |
| D4 | Who computes implied volatility and Greeks | **The data does, not Weir, until a later design.** A user brings them in as columns. | **Weir computes them:** the pricing formulas use `exp`, `log` and the normal distribution. Those functions can give slightly different last digits on different platforms and libraries, which puts at risk Weir's promise that Rust and Python agree bit for bit. Solvable (Weir's own implementations of them), but it is real work and belongs in a full design. |
| D5 | If option trading is wanted after 1.0, in what order? | **After 0038 and 0039 are built, as one design covering longs, shorts, expiry and assignment together, then multi-leg orders** (§6). | **Start with longs alone and add shorts later:** each phase would ship a broker that gets a common strategy (a covered call, a put sale) wrong or can't express it. |

## 3. The smallest useful version

### 3.1 What it is

Option-derived numbers enter as an event input under 0023, which is built in the Python engine (phases 1 and 2: backtests and live). Rust support comes with 0023's phase 3, with no extra work here.

```python
@strategy(...)
def vol_regime(t: Time, close: Price,
               vol: Events(vix=Price, vix3m=Price, bar="session", calendar="XNYS")) -> ...:
    contango = vol.vix3m / vol.vix - 1        # > 0: the market expects calm to continue
    entry = where(contango > 0.05, 1, 0)      # decided at the bar's end, filled at the next open
    ...
```

The table has one row per day with a real `known_at`. The worked example (D3) builds it, and the guide says, for each common source, what time to stamp. Nothing new is needed in the language. `Events` fields are scalars, so a surface enters as the few points a strategy reads (D2), as practitioners usually reduce it: constant-maturity, constant-delta points such as 30-day implied volatility at the money, or a 25-delta put minus a 25-delta call.

### 3.2 The timing traps, and what Weir already does

| Trap | What goes wrong in pandas | What Weir does |
|---|---|---|
| **The day's closing implied volatility used during the day** (the issue's example) | A daily IV joined to the same date's bar lets an entry at that day's open, or a market-on-close order, use a number computed after the close. | The row's `known_at` is the publication time. It becomes visible on the first row whose end reaches it (0023 D3), so the order fills at the next open. A market-on-close exit can't read it (W0106, extended in 0023 D9). |
| **Options close after stocks** | US index options and the VIX print until 16:15 New York time; the stock market closes at 16:00. A 16:15 number used for a 16:00 close order is 15 minutes in the future. | Stamp `known_at` at 16:15. On a session bar that ends at 16:00 it isn't visible until the next session's row. |
| **Date-only files** | Cboe's and most free daily files carry a date. `pd.to_datetime` reads it as midnight, so the whole day can see it. | A date `known_at` is refused unless the table says `dates="end", tz=...` (0023 D2). A column of midnights warns W0918. |
| **Recomputed history** | A vendor's IV history recomputed later with revised rates, dividends or a new model is a "latest" table stamped with the original dates. | Declare it `vintage="restated"`: values are typed `Restated` and reaching an order is W0220 (0023 D6). |
| **Choosing contracts with hindsight** | Picking "the contract that was most traded" from a later file, or only from contracts still listed today (expired ones are missing from free sources, as with futures in 0038 §8). | Out of the small version: it takes no contracts, only series. A full design reuses 0038's rule that a choice uses only numbers public at the time. |
| **Midpoints as fills** | Option backtests that fill at the mid look far better than real trading. | Out of the small version: no option orders. A full design fills at the bid or the ask (0039 D7). |

### 3.3 What it is not

It doesn't let a strategy hold an option, roll one, or see an option's price as its own price. A VIX column is a number a signal reads; a strategy can't trade it. Trading VIX futures would be a futures chain under 0038, not an option.

## 4. What full support would need

Each piece, mapped to the design it would extend. "New" means no existing design covers it.

| Piece | What it needs | Closest existing design, and the gap |
|---|---|---|
| **The contract chain** | A table of contracts (underlying, expiry, strike, call or put, multiplier, exercise style, settlement), listings and expiries, and a causal selection rule ("30 days, delta 0.25, nearest strike") evaluated at each decision. | **0038** is the closest analogue: a contract table with expiries, a chain stage written into the IR, roll rules that use only numbers known at the time, and the `expiry` exit reason (11). The gap: 0038 holds one contract and knows the next. An option book holds many, picked from hundreds on two axes (strike and expiry). The panel lanes of 0004, with 0023's listings, show how instruments can appear in the middle of a run. |
| **Quotes and spreads** | Bid, ask and their sizes per contract per bar; fills on the quote side; stale quotes. | **0039** D7 (quote-side fills) and its spread series give the fill rules. **0021** caps fills at a share of volume. Option volume is often zero, so the cap would read the quoted size instead, which today's bars don't carry: new. |
| **Implied volatility and Greeks** | A pricing model (Black-Scholes or Black-76; a tree for American exercise), rates and dividends as inputs, and a volatility solver. | **New.** Rates and dividends can come in as 0023 events. Determinism across engines is the main risk (D4). |
| **Exercise and assignment** | Early exercise (calls before a dividend, deep in-the-money puts). Assignment of shorts, which the clearing house allocates at random, so it can only be a rule ("assigned when in the money by more than the time value left"). The option position turning into stock. | **New.** 0020's actions table would also have to adjust strikes and multipliers at splits and special dividends, as the exchanges do: an extension of **0020**, not built. |
| **Expiry** | Automatic exercise when in the money at expiry, cash settlement for index options (some on the next morning's opening prices), delivery of stock for others, pin risk. | **0038**'s `expiry` exit reason and its rule that nothing may be held past expiry. Settling into another instrument is new: the broker holds one instrument per strategy today. |
| **Margin** | Long options paid in full. Shorts and spreads on a strategy-based formula (US Reg T: for a naked short, roughly 20% of the underlying, less the amount out of the money, with a floor). Portfolio margin for larger accounts. | **0022** gives the account, maintenance, liquidation and the per-contract dollar margin 0038 D7 adds. A requirement that depends on combinations of legs is new. |
| **Costs** | A per-contract commission plus exchange and regulatory fees; a spread that widens near the close and on news. | The order layer's `Costs` already takes a commission per unit and per order (0014); **0039** adds spreads and slippage that change over time. Little new. |
| **Multi-leg orders** | A spread, straddle or covered call is one order of several legs at a net price, filled together or not at all. | **0014**, **0036** and **0015** handle one instrument per order, or many independent ones. New. |
| **Data size and live** | A chain is thousands of series; live needs a broker that streams chains. | **0032** (chunked input) for size; **0034** (paper trading and connectors) for live, with an options-capable connector added. |

## 5. Free data for testing

The owner pays for nothing, so this is what exists without paying. **This session's network blocks these sites, so nothing below was downloaded or checked from here.** The descriptions are what each provider documents publicly; anything the build relies on would be checked first.

| Source | What it gives, free | Limits |
|---|---|---|
| **Cboe index history** (daily files on cboe.com) | Daily open, high, low and close of the VIX and its relatives: 9-day, 3-month and 6-month VIX, VVIX, SKEW, and others. Decades of history for the VIX. | Daily only, stamped with dates (§3.2). Index levels, not option prices. Enough for the small version and its worked example. |
| **Deribit public API** (crypto options) | Live option chains for BTC and ETH with bids, asks, implied volatility and Greeks; trade history including expired contracts; the DVOL volatility index in hourly or daily bars. No account needed for market data. | Crypto only, and far fewer contracts than US equities. Trade history isn't quote history, so fills on old quotes can't be checked. The best free test bed for a chain if option trading is ever built. |
| **Tardis.dev free samples** | Full order-book and quote files for Deribit options, for the first day of each month, without an API key (as its documentation states). | One day a month; the files are large, so this note didn't download any. Useful for checking quote-side fills on a few days. |
| **Yahoo Finance option chains** (as the `yfinance` package reads them) | Today's chain for a US ticker: bid, ask, last, volume, open interest and Yahoo's own implied volatility, delayed. | **No history at all.** The only free way to get US history is to save a snapshot every day from now on. That takes months before it is worth testing on, and Yahoo's terms allow personal use only. |
| **The owner's broker** | Many brokers show option chains to account holders; some export history. | Depends on the broker; market data subscriptions can cost money. Not checked. |

Not free, and not checked: historical US option quotes from Cboe DataShop, OptionMetrics, ORATS, OptionsDX and similar vendors, some of which need a sign-up even for samples. **No paid TradingView plan is needed for anything here:** none of these sources goes through TradingView.

## 6. Rough build cost, in phases

Sizes are relative to designs already written: "small" is one PR, "large" is about the size of 0038 (a design plus four or five PRs).

| Phase | What | Size | Depends on | Free data to validate it |
|---|---|---|---|---|
| **0. Option-derived signals** (recommended for 1.0) | The guide page and worked example of §3 (D3). No new API. | Small: one PR | 0023 phases 1–2 (built) | Cboe daily indexes, Deribit DVOL |
| 1. Chains as input, signals only | Weir reads a chain table and computes named points itself (30-day ATM volatility, skew), causally. Needs its own deterministic volatility solver (D4). | Medium to large | Phase 0 | Deribit chains; Yahoo snapshots saved going forward |
| 2. Single-leg options, long and short | Contract table and selection rule, quote-side fills, expiry and settlement, exercise and assignment rules, option margin for single legs, settling into stock. Shipped as one piece (D5). | Large, more than 0038 | 0038, 0039, 0022 built | Deribit only (crypto). No free US history. |
| 3. Multi-leg orders and strategy margin | Spreads, straddles, covered calls as one order; margin on combinations. | Large | Phase 2, 0036 | Deribit only |
| 4. Live | An options-capable connector under 0034; streaming chains; reconciliation (0031) per contract. | Large | Phase 3, 0034 | A paper account, if the broker offers one free |
| 5. US equity validation | The real check of fills against US quote history. | Medium | Phase 2 | **None free.** Needs bought data or months of saved snapshots. |

Phases 1 to 5 together are roughly the futures work (0020, 0038) and the cost work (0039) combined, again. None of it is needed for any case study Weir has today.

## 7. Recommendation

1. **Before 1.0: phase 0 only.** It extends scope (strategies that react to option markets) at almost no cost, and it serves the no-lookahead goal directly, since every trap in §3.2 is one Weir already catches. Nothing is half-built, because it claims to do only what 0023 already does well.
2. **Not before 1.0: option trading (phases 2 to 5).** Any part of it alone would be half-built (D1 (b), D5), and its fills couldn't be checked against free US data, so it can't yet meet the "realistic fills" goal.
3. **Phase 1 is optional.** Worth doing after 1.0 if the owner wants to research with raw chains; skip it otherwise. Phase 0 with columns computed outside Weir covers most research.
4. **Revisit after 1.0**, once 0038 and 0039 are built, if the owner wants to trade options. That decision then deserves a full design, starting from §4.

## 8. Out of scope for this note

- A full design for any phase. This note only sizes them.
- Options on futures (for example options on NQ), which would combine §4 with 0038's chain of underlyings.
- Volatility products that aren't options: VIX futures (a 0038 chain) and volatility ETFs (ordinary instruments, with 0020's adjustments).
- Market making and order-book simulation: Weir models a trader taking quotes, not posting them.

## 9. Questions for the owner

1. **Do you want to trade options yourself, or only use option markets as a signal?** If only as a signal, phase 0 is all there is to do. If you want to trade them, which ones: US stock or index options, or crypto options on Deribit?
2. **Is phase 0 (a guide page and a worked VIX example, no new code) worth a slot before 1.0?** It is small. Without it, everything still works, but nobody is shown the timing traps.
3. **If you trade options later, does your broker give you option-chain history for free?** That decides whether phase 5 can ever be checked without buying data.
