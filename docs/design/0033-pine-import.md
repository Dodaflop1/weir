# Design: importing Pine Script strategies (`weir import-pine`) (LUC-96)

Status: **Approved** (owner, 11 Dec 2026): every decision as recommended, with the answers to the open questions recorded in §13 and one change from an earlier owner decision: no check may depend on a paid TradingView plan (§9.4). **Phases 1 to 4 built** (§14, §15). Proposed in LUC-96 on 8 December 2026. A throwaway prototype (§10, not committed) parsed, classified and translated Pine reconstructions of the case study's five scripts, and compared the Weir source it wrote with the hand ports. Revised on 9 December 2026 after review: calls with history in conditional code are refused (§3.2.1), a translated `scan` never skips a bar (§4.3, §4.4), `ta.valuewhen` is a latch, the exit kind is inferred from prices (§6.2), and a corpus of real scripts is held outside the repository (§9.5). Two things could not be done from this session and are marked where they matter: `tradingview.com` was not reachable, so the published scripts' own text was not read (§10.1) and TradingView's terms were checked only through search-result excerpts (§7).

## 1. Problem

TradingView has the largest audience of people who write trading strategies, and their strategies are Pine scripts. Weir already follows TradingView's broker emulator ([0014](0014-order-layer.md), [0016](0016-two-exits-per-bar.md)), and [the case study](../../case-studies/tradingview-strategies/) ported five of the most-boosted scripts by hand and re-tested them with real costs, confidence intervals, a random-entry control and the overfitting statistics of [0017](0017-parameter-sweeps.md). None showed a reliable edge.

Each hand port took a careful reading of the Pine source, and the study's first caveat is still open: *"the ports are faithful readings of the published Pine source, but they have not been verified trade by trade against TradingView."* A port is also where the errors listed in [0019](0019-indicators.md) §1 came from (approved and built): an RSI seeded differently, a true range that starts one bar late.

**Goal:** `weir import-pine script.pine` does the port. The user pastes a Pine strategy and gets a Weir strategy as source they can read, with every Weir check applied to it (no lookahead, units, backtest == live). They can then check the translation against TradingView's own list of trades, and run the honest test on it. What the importer can't translate faithfully it refuses, naming the line and the reason. It never guesses.

Three things make this harder than a syntax conversion:

- **Pine runs a script once per bar, top to bottom, with mutable variables.** Weir is a dataflow language with no assignment across bars. State has to become `scan`.
- **Pine strategies read their own position** (`strategy.position_size`, `strategy.position_avg_price`). Weir's rules can't (0014 D1): position-dependent behaviour is in the broker's policies.
- **Pine lets a backtest differ from live** (repainting): a higher-timeframe request that returns the developing bar in real time, recalculation on every tick, `lookahead_on`. Weir is built so that this can't be written. The importer must say which is which.

### 1.1 What the five hand ports needed

From `strategies.py`, `ut_bot.py` and the Pine transcriptions in `reference_sims.py` and `ut_bot.pine_reference`:

| Script | What the port had to turn into Weir | What it could not |
|---|---|---|
| UT Bot | a series defined from its own previous value (`x := f(nz(x[1]))`) → `scan`; a crossover; two `strategy.entry` calls → `when_in_position="reverse"`. The published script is Pine **v4** and an **indicator**; the study trades "its strategy version" | — |
| EWO/RSI | SMA, RSI, MFI, a rolling high; a `var` latch and a one-signal-per-leg rule → one `scan` with two state variables | — |
| Momentum Sequence | history references in a loop over the last *n* bars; a bracket fixed at the signal bar → `frozen=True` | — |
| ATR Trend | EMA, ATR, `barssince`; a `var` trend state; exits relative to the entry price → `from_entry(...)` | **arrays**: the percentile of the last 500 trends' excursions runs in a Python loop |
| TASC 1% a Week | weekday and session rules; a resting limit entry; a market-on-close exit | the script's own bookkeeping of fills (when the target is sent, when it moves to break-even) became `breakeven=` and a NaN-gated `target=`, by a human who understood the intent |

So `scan`, the bracket forms and `timeframe` are enough for the language; the open questions are the two in the right-hand column, and how to know a translation is right.

### 1.2 Conventions this builds on

- **TradingView's fill rules are Weir's default** (0014 §4, 0016): market orders at the next open, brackets active from the bar after they are placed, gaps at the open, the nearer extreme first when a bar touches both levels, one position, limit entries that rest until filled.
- **Rules couldn't read their position** (0014 D1) when this was designed; design 0036 has since added `Trade`, which the importer doesn't use (proposed wording). `when_in_position=`, `from_entry(r)`, `frozen=`, `breakeven=` and `exit_on_close=` are what it writes.
- **`scan`** (issue #13): fixed state, a step that sees the previous state and current values; on a tick where a state-free value it reads is NaN, it outputs NaN and keeps its state.
- **Comparisons with NaN are NaN** in Weir, not false, so `where` stays undefined during warm-up.
- **`timeframe`** ([0018](0018-timeframes.md)): completed higher bars only, visible on the base row whose end reaches the bucket's end; `so_far` is a separate, named operator.
- **`weir.ta`** ([0019](0019-indicators.md), built: `weir.ta` is on main): TradingView's `ta.*` conventions by default, each definition frozen.
- **A parameter is an argument of a factory function** (0017 D1), which is what makes a strategy sweepable.
- **Diagnostics** are rustc-style, with a stable code, a caret under the source and `help` lines (`diagnostics.py`), and `weir explain <code>` prints the long form.

## 2. Decisions to approve

The recommended option is first.

| # | Question | Recommendation | Alternative, and why not |
|---|---|---|---|
| D1 | What the importer is | **A source-to-source translator, run once, offline:** `weir import-pine script.pine` reads Pine and writes a Python file that defines a Weir `@strategy`. After that the Pine file is not needed and the importer is not on any execution path: the output is ordinary Weir, compiled, checked and run like a hand-written strategy. Nothing changes in the engines, the IR or the FFI. | (a) **A Pine interpreter** that runs scripts bar by bar: a second execution engine with none of Weir's guarantees, and the lookahead and unit checks would never see the strategy. (b) **Pine → IR directly:** the user gets a program they can't read, fix or sweep (D12). |
| D2 | Pine versions | **v5 and v6.** A script with `//@version=4` or lower, or with no version line, is refused (**P0001**), and the message says to convert it in TradingView's Pine Editor first (from memory, the editor's "Convert code" command; the wording is confirmed in phase 1). Where v5 and v6 differ in meaning, the importer follows the script's declared version (§3.1). | (a) **v4 too:** UT Bot's published script is v4, so one of the five is refused as published. But v4 → v5 is about a hundred renames (`study` → `indicator`, `security` → `request.security`, `iff`, `ta.`/`math.` namespaces) that TradingView's own converter performs, and a second rename table would have to track it. Add it in phase 6 if refusals show demand. (b) **v3 and lower:** different defaults (v1 and v2 `security` looked ahead by default), no `var`. |
| D3 | Script kinds | **Strategies (`strategy(...)`) first.** An **indicator** is refused in phases 1–5 (**P0003**) and becomes a `@signal` in phase 6 (its outputs are the series it passes to `alertcondition` and `plot`). Libraries are refused. | Indicators from the start: the expression rules are the same, but an indicator has no trades to validate against (D13), and the goal is the strategy audience. |
| D4 | The covered language | **Calls with history only where Pine runs them on every bar (§3.2.1, P0110); otherwise:** **series arithmetic, comparisons, `?:`, `and`/`or`/`not`, history references with a constant offset, `nz`/`na`/`fixnan`, `if`/`else` on series or constants, `for` loops with bounds known at import, `var`, `:=` and compound assignment, `input.*`, user functions without state (inlined), tuples from built-ins.** §3 lists every construct and its Weir form. | A smaller subset without `if` blocks and loops: neither Momentum Sequence nor any `var` logic would translate. |
| D5 | Mutable state | **Every `var` variable, and every variable assigned from its own history, becomes state of a `scan`.** The statements that write the state, and those between them that read it, become the step, in script order, in static single assignment form; an `if` becomes a `where`. Variables with unrelated state get separate `scan`s. One general rule, no pattern library (§4.4). | Recognise idioms and emit the short form (`ffill(where(cond, x, NAN))` for a latch): shorter output for the common cases, but two translations of the same Pine, and the general rule is still needed for the rest. A later peephole pass can shorten the output without changing a bit. |
| D6 | Pine's `na` | **Follow Pine where it differs from Weir's NaN, explicitly in the output:** a condition that Pine reads as false when its operands are `na` is wrapped in `known(cond)` (`fillna(cond, False)`), at the root of each `if` and `?:` condition and at every comparison under an `or` or a `not` (§4.3). **A translated `scan` never skips a bar:** every value its step reads from outside is made NaN-free before it enters (Bools through `known`, numbers through a held value and a mask, §4.4), because Weir's `scan` otherwise freezes *all* of its state on any bar where *any* outside value is NaN. The one place the importer still can't follow Pine, a variable that Pine sets to `na` and then reads back without `nz`, is reported (**P0901**) by variable and bar count. | (a) **Leave Weir's NaN rule:** `not (a > b)` is true in Pine and NaN in Weir while `a` warms up, so a `barssince(not x)` or a latch can start differently. (b) **Wrap every comparison:** correct, and much noisier output. |
| D7 | `ta.*`, `math.*` | **A table from Pine's built-ins to `weir.ta` (0019) with its `"tradingview"` convention, and to Weir's operators** (§3.3). Pine's implicit series are written out (`ta.atr(14)` → `ta.atr(high, low, close, 14)`). A built-in with no entry is refused (**P0104**) by name. This design depends on 0019's phases 3–4; until then the table holds only the functions that are plain Weir operators. | The importer carrying its own indicator definitions: a second copy of what 0019 freezes and tests against TradingView. |
| D8 | Orders | **`strategy.entry`, `strategy.exit` and `strategy.close` / `close_all`, mapped onto `Orders`** (§4.6): entries to `entry` (+ `entry_type=limit(...)`), `strategy.exit(stop=, limit=)` to `stop`/`target`, `strategy.close` to `exit`, `close_all(immediately=true)` to `exit_on_close`. `when_in_position` is inferred. Sizing, costs and capital come from the `strategy(...)` call, with TradingView's defaults written out when the script sets none. **Refused:** pyramiding, partial exits (`qty`, `qty_percent`), trailing stops (`trail_*`), stop entries, `strategy.order`, exits in ticks (`profit=`, `loss=`), `strategy.cancel`, `strategy.risk.*`, per-order `qty=` series, `process_orders_on_close`. | Map more of them approximately (a trailing stop as a `scan` level): TradingView's trailing stop activates intrabar, so the trades would differ, and D13 would fail for a reason the user can't fix. Each is an order-layer feature first (§12). |
| D9 | Reads of the position | **A short list of recognised forms, everything else refused (P0301).** Recognised: a flat guard on an entry (`strategy.position_size == 0` → `when_in_position="ignore"`); an in-position guard on an exit (dropped: exits only act in a position); the side (`strategy.position_size > 0 ? 1 : -1`); exit levels of the form `strategy.position_avg_price * (1 ± side * r)` → `from_entry(±r)`; `not na(level)` guards on those levels (Weir already keeps the old levels on NaN). A variable *computed from* the position (a fill detector, a bars-in-trade counter, a break-even flag) is refused, with everything that depends on it. | (a) **Full feedback first** (rules as a `scan` over broker state, the alternative 0014 D1 deferred): the general answer, and it would translate TASC. It is a change to the core of the order layer and its tests, not an importer feature. (b) **A larger idiom catalogue now** (break-even, time stops, scale-outs): each idiom needs its TradingView behaviour pinned by fixtures; add them one at a time as refusals show which matter (phase 6). |
| D10 | `request.security` | **To `timeframe` (0018), same symbol only** (§4.7). `request.security(syminfo.tickerid, "D", expr)` evaluates `expr` on the daily clock: `close` → `day.last(close)`, `high` → `day.max(high)`, `ta.sma(close, 20)` → a 20-day SMA by 0018's clock inference. The usual non-repainting form (`expr[1]` with `lookahead_on`) is the same value one base bar later, `lag(..., 1, on="bar")`. `bar=` and `calendar=` come from the command line (D17). Another symbol, `request.security_lower_tf` and `request.financial`/`dividends`/`splits`/`earnings`/`economic`/`seed` are refused (**P0401**–**P0403**). | Other symbols as extra input columns: that is "inputs at their own times" (0018 §10, 0023), with an arrival-time question the script doesn't answer. |
| D11 | Repainting and lookahead | **Two classes** (§4.8). **(a) The backtest itself reads the future: refused, with a P02xx error that names the Weir lookahead error it would be.** `lookahead_on` without an offset (W0101), `calc_on_order_fills` (W0101), `process_orders_on_close` (W0106), logic that reaches an order through `barstate.islast`, `last_bar_index` or `last_bar_time` (W0105), `timenow`. **(b) Only real time differs from the backtest: translated as the backtest behaves, with a warning** (P092x) that says the TradingView strategy could not have matched its own backtest live: `calc_on_every_tick`, `varip`, `barstate.isrealtime`/`isnew`/`isconfirmed`, a default `request.security` (developing bar in real time). | (a) **Refuse class (b) too:** safest, but the Weir translation of these scripts is exactly TradingView's historical backtest and is causal, so the refusal would withhold a correct result. The warning says what the user needs to know. (b) **Translate class (a) "as TradingView computes it":** Weir can't express it, by design. |
| D12 | The output | **Readable Weir source in one Python file** (§5.3): a header with the provenance and the licence, `SIZE`, `COSTS` and `CAPITAL` constants, and `make(**inputs)` returning the `@strategy`, with the script's `input.*` values as keyword defaults (so `weir.sweep(make, ...)` works at once). The script's own names are kept. Display code (plots, labels, tables, alerts, and variables that only feed them) is dropped and counted. The file is deterministic: the same Pine and options give the same bytes. The importer compiles it before writing it, so a file that exists passed Weir's checks. | (a) **A saved program (`.weir-ir`):** runs, but can't be read, reviewed, fixed, swept or licensed as source. (b) **A long-lived binding** (`weir.pine.load("s.pine")` returning a strategy): hides the translation, and a later importer version could silently change a strategy that is trading. The file is what the user owns. |
| D13 | How a translation is checked | **Three layers** (§6). (1) **Weir's compiler**: lookahead, units and order checks on the output, always. (2) **Trade for trade against TradingView**: the user exports the chart's bars and the Strategy Tester's list of trades; `--bars` and `--trades` run the translation on those bars and compare every trade's side, entry and exit bar and price exactly (to half a tick), and quantities and P&L within a stated tolerance. The result is written into the output's header and a sidecar record. (3) Without an export the output is labelled **unvalidated**, in its header and in every report made from it. | (a) **Validate against TradingView's summary numbers** (net profit, trade count): two different trade lists can share them. (b) **Fetch TradingView's results automatically:** no API for it, and automated collection is what its terms prohibit (D15). (c) **No external check:** then the case study's caveat stays open for every import. |
| D14 | The parser | **Hand-written: a tokenizer, an indentation pass and a recursive-descent parser, in the standard library only.** Pine's grammar is small, and its awkward part is layout (a line continues the previous one when its indent is not a multiple of four, or inside brackets), which is a few lines by hand. Errors carry line and column for D16's carets. The prototype's lexer and parser are about 250 lines and take under 2 ms per script. No new runtime dependency. | (a) **A parser generator or grammar library** (lark, ANTLR, tree-sitter): a runtime dependency for a core package whose only one is numpy, no official Pine grammar to start from, and the layout rule still needs a custom lexer. (b) **Line-by-line regex rewriting:** can't handle nesting, wrapped lines or scoping. (c) **A language model doing the translation:** not deterministic, needs a network or a model, and its output can't be trusted without D13 anyway. Anyone may translate that way and still use `--bars`/`--trades` to check the result. |
| D15 | Licensing and TradingView's terms | **Pasted in by the user, never fetched** (§7). The importer has no network code; a URL as the argument is an error (**P0005**) that says to copy the source from the script's page. Weir's repository holds no published script's code and no TradingView export: tests use Pine written for them. The output carries the script's licence and author lines; a script under the MPL 2.0 (TradingView's default for open-source scripts) gives an MPL 2.0 output file, as the hand ports already are. | Fetch by URL or script id: TradingView's support pages prohibit automated data collection, it would add network code and a scraper to maintain, and the user who can see a script can copy it. |
| D16 | Diagnostics | **Their own family, `P0xxx`,** rendered like Weir's (code, caret under the *Pine* source, label, `help`), in their own table in the importer package, and reachable through `weir explain P0301`. Ranges: **P00xx** source and version, **P01xx** language, **P02xx** lookahead and repainting, **P03xx** orders and position, **P04xx** requests and timeframes, **P05xx** market facts the script doesn't state, **P09xx** warnings (as W09xx are). A Weir error raised by the generated file is reported with both locations: the W code and the Pine line it came from. | W codes: the owner ruled them out, and W codes mean "this Weir source is wrong", which an imported script isn't. |
| D17 | What a script doesn't say | **Market facts come from the command line, never from a guess:** `--tick` (slippage in ticks, `syminfo.mintick`), `--point-value` (futures), `--tz` and `--session` or `--calendar` (`dayofweek`, `session.*`, `hour`), `--bar` (the chart's timeframe, needed by `timeframe`). A script that needs one that wasn't given is refused (**P0501**) naming the flag. They are recorded in the output's header. | Infer them from the data at run time (the median bar spacing, the smallest price step): full-sample statistics (W0102's family), and wrong on thin data. |
| D18 | Refusal policy | **All or nothing by default.** If any statement that reaches an order is refused, no file is written; every refusal is listed with its line, its code and the statements that depend on it, then a coverage line (§5.4). **`--partial`** writes the translated part, with each refused *value* turned into a named input column the user must supply, and the header says the file is partial. `--check` only reports. | Always write what translates: a strategy missing its exit rule looks like a strategy, and would be backtested as one. |
| D19 | The honest test | **`--report`, a later phase:** on `--bars`, print what the case study prints: `stats()` with the 95% interval and the halves, with the script's own costs and with `--costs`, the random-entry control, and, given `--grid` (or a documented default grid around the `input.*` defaults), 0017's sweep statistics: the published setting's percentile, DSR, the max-statistic p-value, PBO, walk-forward. It states whether the translation was validated (D13). | Leave it to the user: the functions exist, but "paste a script and see if it survives" is the point of the feature, and a fixed report keeps the comparison honest (the same statistics for every script). |

## 3. The covered subset

### 3.1 Versions and script kinds

- **`//@version=5` and `//@version=6`**, `strategy(...)` scripts (D2, D3).
- **Where v6 changed meaning**, the importer follows the declared version. From memory of the v6 migration guide, to be confirmed in phase 1 against the guide itself (it was not reachable from here): booleans can't be `na` and comparisons with `na` are false (v5 had a third state, read as false by `if`); `and`/`or` evaluate lazily, which changes results when the right-hand side holds a built-in with history (§3.2.1); a constant integer division is fractional in v6 and truncates in v5; `when=` is gone from order calls; defaults for margin differ. D6's rule gives the same translation for both versions wherever a condition is only *used* as a condition.
- A **library**, an `import`, or a script with no declaration is refused (P0003, P0107).

### 3.2 Language

| Pine | Weir output | Notes |
|---|---|---|
| `open`, `high`, `low`, `close`, `volume` | the strategy's inputs (`Price` ×4, `Volume`) | `volume` is an input only if used |
| `hl2`, `hlc3`, `ohlc4`, `hlcc4` | a line at the top: `hl2 = (high + low) / 2.0` | |
| `+ - * /`, unary `-` | the same | `%` is refused (P0109): Weir has no modulo |
| `== != < > <= >=` | the same, parenthesised under `&` and `\|` | NaN rule: §4.3 |
| `and`, `or`, `not` | `&`, `\|`, `~` | Python's own on import-time constants. In v6 the right-hand side may not hold a call with history (§3.2.1) |
| `c ? a : b` | `where(known(c), a, b)` | a constant `c` is folded. A branch may not hold a call with history (§3.2.1) |
| `x[n]`, *n* constant | `lag(x, n)` | `x[0]` is `x`; a loop variable or input as *n* gives `hist(x, n)` |
| `x[n]`, *n* a series | refused (P0102) | needs a variable-length buffer |
| `nz(x)`, `nz(x, y)`, `na(x)`, `fixnan(x)` | `fillna(x, 0.0)`, `fillna(x, y)`, `isnan(x)`, `ffill(x)` | |
| `name = expr`, typed or not | `name = expr` | types are dropped; units are inferred (§4.9) |
| `name := expr`, `+=` … (no state) | rebinding: `name = expr`; under a series `if`, `name = where(cond, expr, name)` | |
| `var name = init` and its writes; `x := f(x[1])` | state of a `scan` | §4.4 |
| `if` / `else if` / `else` | `where` per assignment and per order (series condition); a Python `if` (constant condition) | `if` used as an expression is covered the same way |
| `for i = a to b` | a Python `for` over `range(a, b + 1)` | bounds from literals and inputs; no state written inside (else P0103) |
| `while`, `for … in`, `switch` | refused (P0103) in v1; `switch` on series is a chain of `where` in phase 6 | |
| `f(x, y) => expr` or a block | inlined at each call | a function that writes state, recurses or calls `strategy.*` is refused (P0106). One that holds a call with history is itself a call with history (§3.2.1) |
| `[a, b, c] = ta.macd(...)` | tuple unpacking of 0019's `NamedTuple`s | from built-ins only |
| `input.int/float/bool(...)`, `input(...)` | a keyword argument of `make()` with the default | `input.source` takes its default series; `input.string`, `input.timeframe`, `input.session` are fixed at import (§4.5) |
| arrays, matrices, maps, user-defined types, methods, objects | refused (P0101) | |
| strings | allowed in display code and as order ids; refused where they reach an order condition (P0105) | |
| `plot*`, `bgcolor`, `barcolor`, `fill`, `hline`, `alert*`, `label.*`, `line.*`, `box.*`, `table.*`, `color.*`, `log.*`, and variables that only feed them | dropped, counted in the coverage line | |

### 3.2.1 Calls with history must run on every bar

Pine runs a built-in only on the bars where the code around it runs. `ta.ema`, `ta.sma`, `ta.crossover`, `ta.barssince` and every other built-in that keeps history then see only those bars: an SMA called inside an `if` averages the last 20 bars *on which the branch ran*. Pine's own compiler warns about this. A Weir operator steps on every bar, so `where(c, ta.sma(close, 20), x)` would compute a different average, and the trades would differ with nothing to say so.

**The rule: a call with history that Pine would run only on some bars is refused (P0110).** "A call with history" is any `ta.*` function that reads earlier bars or keeps a running value (nearly all of them; the table of §3.3 marks each), the history operator on an expression computed in place (`(a + b)[1]`), and a user function whose body holds either. "Only on some bars" is:

- the body of an `if` or `else` whose condition is a series (a constant condition is folded first, §4.1);
- either branch of a `?:` whose condition is a series;
- in v6, the right-hand side of `and` or `or` (v5 evaluates both sides, so it is allowed there);
- a `for` loop body whose trip count is not an import-time constant (already P0103);
- a user function called from any of those places.

`cond and ta.crossover(close, ta.sma(close, 20))` in a v6 script is therefore P0110, with the help line "move the call to its own line above (`x = ta.crossover(...)`), as Pine's compiler also recommends; that changes what the script computes on TradingView too". The importer does not hoist the call itself: the hoisted script is a different strategy from the one TradingView ran, and D13's comparison would fail for a reason the user couldn't see.

History of a *variable* (`x[1]` where `x` is assigned on every bar) is not affected: the variable's series has every bar whatever runs around the reference.

None of the prototype's five reconstructions holds such a call, and its classifier did not check for one. Real scripts do (`a and ta.crossover(...)` is common), so this refusal will lower the coverage phase 1 measures on them.

### 3.3 Built-ins

| Pine | Weir | 
|---|---|
| `ta.sma`, `ta.ema`, `ta.rma`, `ta.wma`, `ta.vwma`, `ta.hma`, `ta.alma`, `ta.swma` | `ta.sma`, … (0019 §3.5–3.6) |
| `ta.rsi`, `ta.atr(n)`, `ta.tr`, `ta.macd`, `ta.bb`, `ta.kc`, `ta.stoch`, `ta.cci`, `ta.mfi`, `ta.dmi`, `ta.supertrend`, `ta.obv`, `ta.roc`, `ta.mom`, `ta.stdev`, `ta.linreg`, `ta.correlation`, `ta.percentrank`, `ta.median`, `ta.percentile_*` | the same names in `weir.ta`, implicit `high`/`low`/`close`/`volume` written out |
| `ta.wpr`, `ta.dev` | `ta.willr`, `rolling_meandev` (0019's names) |
| `ta.highest`, `ta.lowest`, `ta.change`, `ta.cum`, `ta.barssince` | `rolling_max`, `rolling_min`, `diff`, `cumsum`, `bars_since` |
| `ta.crossover(a, b)`, `ta.crossunder`, `ta.cross` | `ta.crossover` … if 0019's library has them, else written out: `(a > b) & (lag(a, 1) <= lag(b, 1))` |
| `ta.valuewhen(c, x, 0)` | a one-slot `scan` latch that stores `x` as it is on bars where `c` holds, `na` included (§4.4's rule for a numeric input that can be NaN), so a bar where `c` holds and `x` is `na` gives NaN, as Pine does. Not `ffill(where(c, x, NAN))`, which would return an older value there. An occurrence other than 0 is refused (P0104) |
| `ta.rising`/`falling` | compositions of `rolling_min`/`max` of `diff` |
| `ta.pivothigh`/`pivotlow`, `ta.highestbars`/`lowestbars`, `ta.vwap` (anchored), anything else | refused (P0104) until `weir.ta` has it |
| `math.max`, `min`, `abs`, `log`, `exp`, `sqrt`, `sign`, `pow`, `round`, `floor`, `ceil` | `maximum`, `minimum`, `abs`, `log`, `exp`, `sqrt`, `sign`; the rest refused (P0109) unless Weir has the operator when this is built |
| `dayofweek`, `hour`, `minute`, `dayofmonth`, `month`, `year` | `weekday(t, tz)` (Pine counts Sunday = 1; the constants are remapped), `hour(t, tz)`, … with `--tz` |
| `session.isfirstbar_regular`, `session.islastbar_regular` | `session_open(t, open, tz)`, `session_close(t, close, tz, bar=)` with `--session` or `--calendar` (phase 4) |
| `time >= timestamp(...)` as a date-range gate on entries | dropped, with its bounds reported (**P0902**): the range is the data the user runs on. Any other arithmetic on `time` is refused (P0109) |
| `bar_index` | refused where it reaches an order, except `bar_index > n` warm-up guards (dropped, P0902) |
| `syminfo.mintick`, `syminfo.pointvalue` | the `--tick` and `--point-value` constants |

### 3.4 Orders

| Pine | Weir |
|---|---|
| `strategy(...)`: `default_qty_type`/`value` | `SIZE = percent_of_equity(v)`, `notional(v)` (`strategy.cash`) or `units(v)` / `contracts(v, point_value=)` (`strategy.fixed`) |
| `commission_type`/`value`, `slippage` | `COSTS = Costs(commission_pct=…)`, `commission_per_unit`, `commission_per_order`; `slippage=` ticks × `--tick` |
| `initial_capital` | `CAPITAL` |
| nothing set | TradingView's defaults, written out with a comment: 1 unit, 1,000,000 of capital, no costs |
| `pyramiding > 0`, `calc_on_order_fills`, `process_orders_on_close`, `close_entries_rule`, `use_bar_magnifier` | refused (P0302, P0202, P0203, P0302), except the bar magnifier, a warning (**P0923**: fills on bars that touch both levels may differ) |
| `margin_long`, `margin_short`, `currency`, `risk_free_rate` | ignored with a warning (P0903) until design 0022 is built |
| `strategy.entry(id, strategy.long \| short)` | `entry` = +1 / −1 on the bars where the call's conditions hold; a later call in the script wins a bar |
| `strategy.entry(..., limit=p)` | `entry_type=limit(p)` |
| `strategy.exit(id, from_entry, stop=, limit=)` | `stop=`, `target=`, by the two forms of §4.6 |
| `strategy.close(id)`, `strategy.close_all()` | `exit=cond` (one-sided scripts, or `close_all`) |
| `strategy.close_all(immediately=true)` | `exit_on_close=cond`, which Weir then checks with W0106 |

### 3.5 What is refused, in one table

| Code | Refused | Why |
|---|---|---|
| P0001 | Pine v4 and lower, no version line | D2 |
| P0002 | a syntax error | reported at its line and column |
| P0003 | an indicator or a library | D3 |
| P0005 | a URL instead of a file | D15 |
| P0101 | arrays, matrices, maps, types, methods, drawing objects that reach an order | no variable-length state in Weir |
| P0102 | a history reference with a series offset; history of an expression that depends on `scan` state beyond one bar | |
| P0103 | `while`, loops over series bounds, loops that write state | can't be unrolled at import |
| P0104 | a built-in with no entry in the table | named, with the nearest `weir.ta` function if any |
| P0105–P0109 | strings in conditions; stateful or recursive user functions; imports; a unit error Pine allows (§4.9); an operator Weir lacks | |
| P0110 | a call with history that Pine runs only on some bars: inside a series `if`, a `?:` branch, or the right-hand side of a v6 `and`/`or` (§3.2.1) | Weir's operators step on every bar; the translation would compute a different value silently |
| P0201–P0206 | lookahead in the backtest, and synthetic charts (D11 a, §4.8) | each names its W01xx |
| P0301 | a variable computed from the position | D9 |
| P0302 | pyramiding, `close_entries_rule` | one entry at a time is what the importer translates; Weir has `pyramiding=` since 0036 (proposed wording) |
| P0303, P0304 | partial exits (`qty`, `qty_percent`); trailing stops (`trail_*`) | D8 |
| P0305 | stop entries, `strategy.order`, `strategy.cancel`, a per-order `qty=` series, `strategy.risk.*` | D8 |
| P0306 | exits at a distance in ticks (`profit=`, `loss=`) | `from_entry` is a ratio of the fill price |
| P0307 | an order shape §4.6 doesn't recognise: an exit that fits neither form, mixed guards, a side-specific `strategy.close` in a two-sided script | |
| P0401–P0403 | another symbol; lower-timeframe requests; `request.*` other than `security` | D10 |
| P0404 | a timeframe 0018 refuses (`"3D"`), or one not longer than `--bar` | W0212's rule |
| P0501 | a market fact the script needs and the command line didn't give | D17 |

## 4. Translation rules

### 4.1 Pipeline

1. **Tokenize and parse** into a tree, keeping line and column on every node.
2. **Resolve**: the version, the `strategy(...)` call, the inputs (constants), each name's definitions and uses.
3. **Fold constants**: a `?:` or `if` on an input takes its branch, so a refused construct behind a switch that is off (UT Bot's Heikin-Ashi `request.security`) is never reached. An input folded this way is fixed at its default and is not a `make()` argument; **P0904** says so.
4. **Slice**: keep the statements that reach an order call, through assignments and the conditions around them. The rest is display, dropped.
5. **Refuse**: mark statements with a refused construct, then everything that depends on a refused value, to a fixpoint. If any remain and `--partial` is off, stop with the report.
6. **Group state** (§4.4) and **infer units** (§4.9).
7. **Emit** the file and **compile it** in process (execute the text as a module, call `make()`), mapping any Weir error back to its Pine line.
8. **Validate** if `--bars` and `--trades` are given (§6), and write.

### 4.2 Expressions and history

Expressions translate node for node (§3.2). Pine's `x[1]` on an expression is `lag(expr, 1)`. Precedence is re-derived for Python, where `&` and `|` bind tighter than comparisons: every comparison under them is parenthesised. Integer literals in series arithmetic are written as floats; in window lengths, offsets and loop bounds they stay integers.

### 4.3 `na` and NaN

Pine and Weir agree on arithmetic (`na` propagates) and on `nz`. They differ on conditions:

| | Pine | Weir |
|---|---|---|
| `a > b` with `a` not yet defined | false (v6), or `na` read as false by `if` (v5) | NaN |
| `not (a > b)` | true | NaN |
| `x or (a > b)` with `x` true | true | NaN |
| `if a > b` … `else` … | the `else` branch | `where` gives NaN |

**The rule.** `known(c)` is `fillna(c, False)`, a public helper in `weir.pine`. The importer writes it:

- at the root of every `if` and `?:` condition, and of every order condition;
- at every comparison, Bool variable or Bool call under an `or` or a `not`, where a NaN would otherwise survive to the root.

Under `and` alone the root wrap is enough (a NaN operand makes the conjunction NaN, which the root reads as false, as Pine does). A Bool that can't be NaN (a `scan` state initialised to `True`/`False`, a value already wrapped) is not wrapped again.

**A `scan` must never skip.** Weir's `scan` outputs NaN and keeps *all* of its state on a bar where *any* value its step reads from outside is NaN. Pine has no such rule: each statement runs, and only the statements that touch the `na` value are affected. Left alone, the skip is much wider than the `na`: a step that reads one slow indicator would ignore every other update for that indicator's whole warm-up. A latch armed during those bars would never be armed, and the first trades after warm-up would differ. Checked on main: a step that sets a latch from one Bool and reads a second Bool that is NaN for three bars loses a latch set on bar 1; with the second Bool wrapped in `known`, it keeps it.

So the importer makes every outside value NaN-free before the step reads it (§4.4):

- **A Bool** is wrapped in `known` outside the step, whatever is above it inside. This is in addition to the rule above, which is about what the condition means; this one is about the `scan` not skipping.
- **A number that can be NaN** (anything with a warm-up, any input column) enters as two values computed outside: `v0 = fillna(v, 0.0)` and `v_ok = ~isnan(v)`. A comparison on it inside the step is false where `v_ok` is false, as in Pine.
- **A state variable assigned from such a number** (`x := close - atr`): Pine stores `na`. The translated step keeps the old value on those bars (`x = where(v_ok, close - v0, x)`), and every read of `x` *after* the step is masked (`where(v_ok, x, NAN)`), so what the rest of the script sees is NaN on those bars, as in Pine. Checked on main: the other slots of the same `scan` keep stepping.

**What still can't be followed.** Inside the step, the next bar's `x[1]` reads the held value where Pine reads `na`. The two agree when the script writes `nz(x[1], d)` with `d` equal to the value held (UT Bot: both are 0 during warm-up), or doesn't read `x[1]` on those bars. Otherwise they can differ, for that variable and what is computed from it, on the bars where the number was NaN and until the variable is next assigned. The importer knows which variables these are and for how many bars, and reports each (**P0901**: "`trail` is set from `atr` while it is undefined (bars 0–13); TradingView stores na there and Weir keeps the previous value"). It is a warning, not a refusal, because the common guarded forms are exact; phase 2's differential test (§9.2) asserts that any difference is confined to the variables and bars P0901 names.

**The prototype did not do this.** Its `known` wraps followed only the first rule, and its `scan`s captured raw values, so they skip on NaN as the hand ports' do. That is why it matched the hand ports bit for bit, and why the wraps changed nothing there. It says nothing about whether either matches TradingView on the first bars: phase 3's exports settle that.

### 4.4 State: `var` and self-reference become `scan`

**Which variables are state.** A variable declared with `var`, or assigned from its own history (`x := … x[1] …`).

**Which statements are the step.** Every statement that writes a state variable, and every statement between the first and the last such write that reads state (directly or through another such statement). Statements that read no state stay outside and are captured by the step, as `scan` requires, **after being made NaN-free** (§4.3): a Bool through `known`, a number that can be NaN as a filled value and its mask. A state-free sub-expression of a statement inside the step (`ta.crossover(fast, slow)` in `goLong = ta.crossover(fast, slow) and armed`) is lifted to its own line outside for the same reason; it runs on every bar in Pine too, since §3.2.1 has already refused the cases where it wouldn't.

**The step function**, built in script order:

- its parameters are the previous bar's final values, `<name>_prev`;
- a `var` variable starts the bar as `name = name_prev`; a non-`var` one starts at its initial expression;
- `name[1]` inside the step is `name_prev`. A longer history of a state variable (`name[3]`) is carried as two more state slots, and beyond a small bound it is refused (P0102);
- an assignment under `if c` is `name = where(known(c), value, name)`; nested conditions are `&`-ed; an `else` is the negation;
- a value computed inside the step and needed after it (a `goLong` that both updates the state and places the order) is returned as an extra slot, as the EWO hand port's `action` is;
- no value the step reads from outside can be NaN, so the `scan` steps on every bar and its outputs are never NaN from a skip.

**After the step**, `name` is the `scan`'s output and `name[k]` is `lag(name, k)`.

**Groups.** Two state variables are in one `scan` only if one's update reads the other. Otherwise they get separate `scan`s, which keeps each step small and lets Weir's own clock inference (0018) treat them separately.

**Units** of each slot are inferred (§4.9) and written as `unit=`.

This is static single assignment plus if-conversion, applied to the stateful slice of the script. It is sound for the covered subset because nothing in it has side effects other than assignment and order calls, and order calls are handled by §4.6.

### 4.5 Loops, constants and inputs

- An `input.*` call becomes a keyword argument of `make()` with the script's default; the title is a trailing comment.
- An expression of literals, inputs and loop variables is an import-time constant and stays ordinary Python (`n - 1`, `i < n - 1`).
- A `for` loop over constant bounds is emitted as a Python loop that builds the expression, which is how the Momentum hand port is written. Changing `n` in `make(n=7)` re-runs the loop, so a sweep over `n` works.
- An input that selects structure (a moving-average type by string, a timeframe) is folded at its default (§4.1 step 3).

### 4.6 Orders and the position

**Entries.** Each `strategy.entry` contributes `(condition, side)`; `entry` is built in script order, so a later call wins a bar: `entry = where(c_short, -1.0, where(c_long, 1.0, 0.0))`. On TradingView two opposite entries on one bar both fill at the next open, leaving a zero-length trade; Weir takes the later one. The importer warns (**P0905**) when the two conditions aren't provably exclusive.

**`when_in_position`.**

- every entry has a flat guard → `"ignore"`, guard dropped;
- entries on one side only → `"ignore"` (TradingView's default `pyramiding = 0` ignores a repeated entry);
- entries on both sides without flat guards → `"reverse"` (an opposite `strategy.entry` reverses on TradingView);
- a mix → refused (P0307).

**Exits: two forms.**

- **Placed with the entry.** `strategy.exit` in the same block as its `strategy.entry`, under a flat guard, with levels computed on the signal bar: `stop=level, target=level, frozen=True`. Without the flat guard a later signal would move the levels on TradingView while Weir's `frozen` keeps them, so the guard is required.
- **Re-issued every bar while in the position**, with levels relative to the entry price: `stop=from_entry(-r)`, `target=from_entry(r)`, not frozen. `r` may be a series (ATR Trend's percentiles), and 0014's rule "a NaN level keeps the old ones" stands in for the script's `not na(...)` guards.

Any other shape is refused (P0307). `breakeven=` exists in Weir and TASC needs it, but recognising a break-even from a script's own flags is exactly the idiom catalogue D9 postpones.

**Sizing differences to expect.** From memory of TradingView's documentation, to be pinned by phase 3's fixtures: a percent-of-equity order is sized at the signal bar's close and rounded to the symbol's quantity step, where Weir sizes at the fill. Entry and exit bars and prices are unaffected; quantities and P&L differ slightly, and §6 compares them with a tolerance and says why.

### 4.7 `request.security` → `timeframe`

```pine
dClose = request.security(syminfo.tickerid, "D", close)
dSma   = request.security(syminfo.tickerid, "D", ta.sma(close, 20))
prevHi = request.security(syminfo.tickerid, "D", high[1], lookahead = barmerge.lookahead_on)
```

```python
day = timeframe("1D", bar=BAR, calendar=CALENDAR)       # from --bar and --calendar
dClose = day.last(close)
dSma = ta.sma(day.last(close), 20)                      # steps once per completed day (0018 D7)
prevHi = lag(day.max(high), 1, on="bar")                # the completed day, one base bar later
```

- **The expression is evaluated on the higher clock**: `open` → `day.first(open)`, `high` → `day.max(high)`, `low` → `day.min(low)`, `close` → `day.last(close)`, `volume` → `day.sum(volume)`; stateful functions then step once per completed bar by 0018's inference. A `var` inside the requested expression is a `scan` on that clock.
- **Default `lookahead_off`.** On historical bars TradingView returns a higher bar's value from the chart bar that closes it, which is 0018's rule (from memory of Pine's documentation; phase 4's fixtures pin this form and the next). In real time it returns the developing bar: P0921 (D11 b).
- **`expr[1]` with `lookahead_on`** shows the previous higher bar from the first chart bar of the new one: Weir's completed value lagged by one base bar.
- **`lookahead_on` with no offset** is P0201.
- **Timeframe strings**: `"D"`/`"1D"`, `"W"`, `"M"` (`"month"`), minutes as numbers (`"60"` → `"1h"`, `"240"` → `"4h"`); `timeframe.period` is the chart's own and the request is the identity. Multi-day and multi-week strings are P0404, as 0018 refuses them.
- **`gaps_on`** is `where(day.closed, value, NAN)`.
- **The calendar matters.** TradingView's daily bar for a stock is the exchange session, for crypto the UTC day. `--calendar` must say which (0018 D3); there is no default when a script requests a higher timeframe (P0501).

### 4.8 Repainting and lookahead

| Pine | Class | Diagnostic | Names |
|---|---|---|---|
| `request.security(..., lookahead=barmerge.lookahead_on)` with no `[1]` on the expression | a | **P0201**, error | W0101: the chart bar reads the higher bar's final value before it has closed |
| `calc_on_order_fills = true` | a | **P0202**, error | W0101: the script is re-run after a fill and can act on the rest of that bar |
| `process_orders_on_close = true` | a | **P0203**, error | W0106: an order decided from a bar's close fills at that close. Weir's `exit_on_close` may read only what is known before the close; there is no entry at the signal's own close (0014 §4) |
| `barstate.islast`, `last_bar_index`, `last_bar_time` reaching an order | a | **P0204**, error | W0105: knowing where the data ends |
| `timenow`, `request.security_lower_tf` | a | **P0205**, **P0402**, error | wall-clock time and intrabar data: not reproducible from bars |
| `request.security` with `lookahead_off` (the default) | b | **P0921**, warning | on TradingView's real-time bars this returned the developing bar |
| `calc_on_every_tick = true` | b | **P0922**, warning | TradingView acted intrabar in real time and at the close in the backtest |
| `varip`, `barstate.isrealtime` / `ishistory` / `isnew` / `isconfirmed` | b | **P0922**, warning | translated with their historical values (`var`; false / true / true / true) |
| Heikin-Ashi, Renko and other synthetic charts (`ticker.heikinashi`, …) | a | **P0206**, error | fills on prices that never traded |
| `plot(..., offset = -n)`, future-dated lines and labels | display | dropped | |

A class (b) translation is what TradingView's Strategy Tester computed on history, and it is causal. The warning text is fixed: *"On TradingView this script behaved differently on real-time bars than in its backtest. The Weir strategy behaves the same in both: as the backtest did."*

### 4.9 Units

Pine has no units; Weir requires them. The importer infers each value's unit with Weir's own algebra (prices from `open`…`close`, `Volume` from `volume`, `Ratio` for pure numbers, `Bool` for conditions) and writes `unit=` on each `scan`. Because the output is compiled before it is written, any disagreement is Weir's own error, reported at the Pine line.

A script that compares or adds unlike quantities (`close > volume`, `rsi + close`) is legal Pine and W0201/W0202 in Weir. The importer refuses it (**P0108**) and shows both. Weir has no cast that erases a unit, and adding one for the importer's sake would weaken the check for everyone.

### 4.10 A worked example

A script written for this document (not a published one):

```pine
//@version=6
strategy("Armed crossover", overlay = true, initial_capital = 10000, default_qty_type = strategy.percent_of_equity,
     default_qty_value = 10, commission_type = strategy.commission.percent, commission_value = 0.05)

fastLen = input.int(20, "Fast EMA")
slowLen = input.int(50, "Slow EMA")
riskAtr = input.float(2.0, "Stop, in ATRs")

fast = ta.ema(close, fastLen)
slow = ta.ema(close, slowLen)
atr  = ta.atr(14)

var bool armed = false                       // armed by an oversold RSI, used up by the next entry
if ta.rsi(close, 14) < 30
    armed := true
goLong = ta.crossover(fast, slow) and armed
if goLong
    armed := false

if goLong and strategy.position_size == 0
    strategy.entry("L", strategy.long)
    strategy.exit("X", "L", stop = close - riskAtr * atr, limit = close + 2 * riskAtr * atr)
if ta.crossunder(fast, slow)
    strategy.close("L")

plot(fast, "Fast", color.teal)
plot(slow, "Slow", color.orange)
bgcolor(armed ? color.new(color.green, 90) : na)
```

The output for it. The body is the prototype's, with two changes made by hand to follow §4.3 and §4.4 as revised (the prototype read `ta.crossover(fast, slow)` raw inside the step): the two outside Bools are lifted and wrapped in `known`, so the `scan` steps on every bar. The header and imports are as §5.3 designs them:

```python
# Imported by `weir import-pine` <version> from armed_crossover.pine (Pine v6, sha256 <of the input>).
# Options: none. Translated: 10 of 10 statements that reach an order; 3 display statements dropped.
# Validated against TradingView: no (run with --bars and --trades).
# Licence: the script carries no licence line; its author holds the rights to it.
from weir import Bool, Costs, Orders, Price, percent_of_equity, scan, strategy, ta, where
from weir.pine import known

SIZE = percent_of_equity(10)                 # default_qty_type, default_qty_value
COSTS = Costs(commission_pct=0.05)           # commission_type, commission_value
CAPITAL = 10_000.0                           # initial_capital


def make(fastLen=20, slowLen=50, riskAtr=2.0):
    @strategy(size=SIZE, costs=COSTS, capital=CAPITAL)
    def armed_crossover(open: Price, high: Price, low: Price, close: Price) -> Orders:
        fast = ta.ema(close, fastLen)                                    # pine:9-11
        slow = ta.ema(close, slowLen)
        atr = ta.atr(high, low, close, 14)
        oversold = known(ta.rsi(close, 14) < 30.0)                       # pine:14
        crossed = known(ta.crossover(fast, slow))                        # pine:16

        def step(armed_prev, _goLong):                                   # pine:13-18
            armed = armed_prev
            armed = where(oversold, True, armed)
            goLong = crossed & armed
            armed = where(goLong, False, armed)
            return armed, goLong

        armed, goLong = scan((False, False), step, unit=(Bool, Bool))

        entry = where(goLong, 1.0, 0.0)                                  # pine:20-21
        return Orders(entry=entry, when_in_position="ignore",
                      stop=close - riskAtr * atr, target=close + 2.0 * riskAtr * atr, frozen=True,   # pine:22
                      exit=known(ta.crossunder(fast, slow)))             # pine:23-24

    return armed_crossover
```

The prototype's own version compiled and ran with its stand-in for `weir.ta` (28 trades on one synthetic series; 33 with `make(fastLen=10, slowLen=30)`). The difference matters here: `armed := true` runs in Pine on any bar with a low RSI, including bars where the crossover is still undefined. With the raw read, the `scan` would skip those bars and lose the arming; `stop` and `target` are read by the broker, not by the step, so their warm-up doesn't matter. The stand-in's EMAs are defined from the first bar, so only bar 0 was affected in that run; under a convention with a longer warm-up it would be every bar until the slow EMA is defined.

## 5. API and output

### 5.1 Command line

```
weir import-pine SCRIPT.pine [-o OUT.py] [--check] [--partial]
                 [--tick 0.25] [--point-value 20] [--bar 15min] [--calendar XNYS | --tz ZONE --session 09:30-16:00]
                 [--bars CHART.csv --trades TRADES.csv [--trades-tz ZONE]]
                 [--report [--costs ...] [--grid ...]]
```

- `SCRIPT.pine` is a file, or `-` for standard input (a paste). A URL is P0005.
- Default output: `SCRIPT.py` next to the input; it refuses to overwrite a file whose header says it was edited by hand (the header's own hash no longer matches the body) unless `--force`.
- `--check` prints the refusals and the coverage line and writes nothing. Exit status: 0 translated, 1 refused, 2 translated but the validation found a mismatch.

### 5.2 Python

```python
from weir import pine
t = pine.translate(source, tick=0.25, bar="15min", calendar="24/7", partial=False)
t.source          # the Weir file's text, or None if refused
t.diagnostics     # P-coded, each with its Pine location
t.coverage        # statements: total, declaration and inputs, display, reaching an order, translated, refused
t.make            # the factory, compiled from t.source
v = pine.validate(t, bars=chart_df, trades="trades.csv", tz="America/New_York")   # §6
```

`weir.pine` also holds the two helpers the output imports (`known`, `hist`). They are public and frozen like `weir.ta`'s definitions: an output file must mean the same thing under a later Weir.

### 5.3 The output file

- **Header** (comments): importer version, input file name and hash, Pine version, options, the coverage line, the validation status (D13), `partial` if so, the licence and author lines copied from the script (§7), and a hash of the body below it.
- **`SIZE`, `COSTS`, `CAPITAL`**, each with the `strategy(...)` argument it came from, or "TradingView's default".
- **`make(**inputs)`** returning the `@strategy`. One function: a script is one strategy.
- **Body** in the script's order and with its names (a name that collides with a Weir or Python name gets a trailing underscore). Each block ends with a `# pine:<lines>` comment; `--map` writes the full line map as JSON instead.
- **Nothing else**: no runner, no data loading. `weir check OUT.py` works on it as on any file.

### 5.4 How a refusal reads

```
error[P0301]: a variable is computed from the strategy's own position
  --> script.pine:17:13
   |
17 | filledNow = inPos and not inPos[1]
   |             ^^^^^^^^^^^^^^^^^^^^^^ `inPos` is `strategy.position_size > 0` (line 16)
   |
   = help: the importer recognises a flat or in-position guard on an order, the position's side, and exit
           levels relative to the entry price. To write other rules by hand, give the strategy a `Trade` parameter
   = note: 8 more statements depend on this one (lines 13, 14, 23-32) and are refused with it

weir: import refused (1 error). 7 of 16 statements that reach an order translate; 3 display statements dropped.
      `weir explain P0301` lists the recognised forms. `--partial` writes the translated part.
```

- One diagnostic per *root* refusal; dependents are a `note`, not more errors.
- The last line is always the coverage line, so two scripts' refusals can be compared.
- A Weir error on the generated code is printed as Weir prints it, followed by `= note: generated from script.pine:23`.

## 6. Validation: trade for trade against TradingView

### 6.1 What the user exports

1. **The bars**: the chart's "Export chart data" CSV, on the symbol and timeframe the strategy ran on, with the whole loaded history.
2. **The trades**: the Strategy Tester's "List of trades", downloaded as CSV. TradingView's help pages describe the download and list the table's fields as Trade #, Type, Date/Time, Signal, Price, Position size, Net P&L, Run-up and Drawdown.

Not verified from here: the CSV's exact headers, whether Date/Time carries a zone (from memory it is in the chart's time zone and carries none, hence `--trades-tz`), and which plans can export. Phase 3 starts by reading real exports.

Both files stay on the user's machine. The importer reads them and never uploads or stores them; the sidecar record holds their hashes, not their contents.

### 6.2 The comparison

1. Run the translated strategy on the exported bars (`engine="auto"`; the two engines already agree bit for bit).
2. Pair TradingView's rows (an entry row and an exit row per Trade #) with `Result.trades`, in order.
3. For each pair compare: **side**; **entry bar** and **exit bar** (the bar containing TradingView's timestamp); **entry price** and **exit price**, to half of `--tick`; These must match exactly. `--tick` is required whenever `--trades` is given (P0501).
   - **The exit kind is inferred, not read.** TradingView's Signal column probably shows the exit order's id or comment (`"X"`, `"TP/SL"`), not whether the stop or the limit filled; phase 3 confirms this on real exports. So the validator derives the kind on both sides from the prices: an exit at Weir's stop level (or at the open beyond it) is a stop, at its target level a target, at the bar's open otherwise a market exit, at the close a market-on-close. Since the exit bar and price already must match, the kind adds no pass/fail of its own; it is reported, and it is what the mismatch classes below use. The Signal text is matched against the script's order ids only as a consistency check (the exit came from the `strategy.exit` call the translation thinks it did), and a disagreement there is a mismatch.
4. Compare **quantity** and **P&L** to a relative tolerance (default 1e-6 after TradingView's printed rounding) and report them separately, because the known differences are there (§4.6: sizing at the signal bar, quantity steps).
5. Verdict:
   - **matched**: every trade agrees on step 3, and step 4 is within tolerance;
   - **matched on timing and prices; sizes differ**: step 3 agrees, step 4 doesn't. The report states the largest difference and the likely rule;
   - **matched except where P0901 said**: allowed only when the import raised P0901, and only if every differing trade is entered or exited from a variable P0901 named, on the bars it named or before that variable's next assignment after them. The verdict lists those trades. A difference anywhere else, early or not, is a **mismatch**: there is no general "the first *k* bars don't count" verdict, because a state that starts wrong can stay wrong (a latch never armed) and its first visible effect may come long after warm-up;
   - **mismatch**: the first differing trade, both versions side by side, the bar's OHLC, and the likely class below.

**Mismatch classes the validator can name:** the export doesn't start where TradingView's backtest did (its first trades have no bars); a row TradingView marks as a margin call (Weir has no margin until 0022); a bar that touches both levels (the bar magnifier or Deep Backtesting was on); a one-bar shift in every trade (the trades' time zone, or bars labelled by their close); an open trade at the end (compared on its entry only).

### 6.3 What the record says, and what it doesn't

The output's header gets one line: `Validated against TradingView: 187 of 187 trades, 2024-01-02 to 2026-11-30 (bars sha256 …, trades sha256 …)`, or the verdict above. `OUT.validation.json` holds the per-trade table.

A match shows that the Weir strategy and the Pine script make the same trades **on those bars**. It doesn't show an edge, and it says nothing about other data: the case study's BTC results are on Binance bars, TradingView's on Bitstamp's. That is what `--report` is for, after the translation is known to be right.

### 6.4 How the importer itself is tested without TradingView

See §9: a reference interpreter of the Pine subset as a differential oracle, the hand ports, and a maintainer-run set of TradingView fixtures.

## 7. Licensing and TradingView's terms

This section is a reading by an engineer, not legal advice.

### 7.1 What could be verified, and how

`tradingview.com` and `mozilla.org` were not reachable from this session, so nothing below was read on the pages themselves. The TradingView points are from search-result excerpts of TradingView's own pages, fetched on 8 December 2026; the MPL points are from the licence text as I know it.

| Claim | Source | Status |
|---|---|---|
| Open-source scripts published on TradingView are under the **Mozilla Public License 2.0 by default** when the author picks no licence | "Script publishing rules" (support article 43000590599), excerpt | excerpt only |
| A script that **reuses open-source code must itself be published open-source** on TradingView, unless the author permits otherwise or the code is public domain and insignificant; these rules "preempt any license used by the author", the MPL included | the same article, excerpt | excerpt only. They are rules for publishing *on TradingView* |
| **Automated data collection is prohibited**: the excerpt lists scripts, APIs, screen scraping, data mining and robots | "Why is my account banned due to suspicious activity?" (support article 43000674726), excerpt | excerpt only |
| TradingView's policies restrict **building products on its content or market data** | the Terms of Use page (`/policies/`), excerpt | excerpt only, wording not seen |
| The Strategy Tester's data **can be downloaded as CSV**, per tab, the list of trades included | "How to export strategy data" (support article 43000613680), excerpt | excerpt only; plan requirements unknown |
| MPL 2.0 is file-level copyleft: a file that contains or is derived from covered code stays under the MPL; other files of a larger work may have any licence | the MPL 2.0 text (§1.10 "Modifications", §3.3 "Distribution of a Larger Work"), from memory | not re-read today |

### 7.2 Positions this design takes

- **The importer is a tool and contains no script.** It is MIT like the rest of Weir. Its test corpus is Pine written for the tests (as 0019 §6.3's fixture is), never a published script.
- **The output is a translation of the user's input, and carries the input's licence.** A script with TradingView's default header (the MPL notice and the `©` author line) produces a file with the same notice and author, plus "translated to Weir by …". That is how `strategies.py`, `sweeps.py`, `ut_bot.py` and `reference_sims.py` are already handled. A script with another licence line keeps that line. With no licence line, the header says so and claims nothing.
- **Paste, don't fetch** (D15). The user who can open a script's source on TradingView can copy it; closed-source and invite-only scripts can't be pasted and so can't be imported, which is right.
- **Nothing of TradingView's enters the repository**: no script, no export of bars or trades (the owner's answer to 0019's question 2 was to commit only hashes of TradingView-produced values; the same here).
- **Exports are the user's own**, used locally to check a translation.
- **Naming.** "Pine Script" is TradingView's trademark. `import-pine` and "imports strategies written in Pine Script" describe what the tool reads; the README should say Weir is not affiliated with TradingView.

### 7.3 For the owner to check

1. **The Terms of Use themselves** (`tradingview.com/policies`), in a browser: the exact wording on automated access and on using TradingView content or data to build products, and whether anything there reaches a tool that reads Pine source a user supplies. The excerpts above are consistent with D15 but are not the text.
2. **Whether the export's terms limit what a user may do with the list of trades and the chart data** (personal use is all this design needs).
3. **The MPL reading**: that a translated file is a "Modification" and so MPL, and that a user may keep such a file in a private or MIT repository alongside other code (the case study already does). A lawyer's view matters if a hosted or commercial version is ever planned.
4. **A hosted importer** (a web page where people paste scripts) would make Weir's operator a holder and distributor of other people's code, and is out of scope (§12).
5. **The case study's pool.** Its README says the pool was "all 1,000 open-source strategies in TradingView's Most popular feed". I don't know how that list was gathered. If it was gathered automatically, the support article above is about that; nothing in this design repeats it.

## 8. Implementation plan

A new package, `python/weir/pine/`, and nothing in the engines, the IR, `compiler.py` or `engine_py.py`.

| File | Contents |
|---|---|
| `lexer.py` | tokens with line and column; the layout pass (blocks, wrapped lines) |
| `parser.py` | recursive descent into a small tree (`Decl`, `Assign`, `If`, `For`, `Call`, `Hist`, `Ternary`, `Binary`, …) |
| `tables.py` | the built-in tables of §3.3 and §3.4, each row with its Pine name, Weir form, the Pine versions it applies to and the `weir.ta` convention it relies on. Data, not code, so coverage can be listed and tested row by row |
| `analysis.py` | resolution, constant folding, slicing, refusals and their dependents, state groups, unit inference |
| `orders.py` | §4.6: entries, the two exit forms, the position forms |
| `emit.py` | the output file; precedence-aware printing; the line map |
| `validate.py` | §6: reading the two exports (`csv` from the standard library), pairing, verdicts |
| `diagnostics.py` | the P table and its long-form explanations; rendering reuses `weir.diagnostics.render` with a Pine location |
| `__init__.py` | `translate`, `validate`, `known`, `hist` |
| `interp.py` (under `tests/`) | the reference interpreter (§9.2) |

Outside the package: a subcommand in `__main__.py`, one line in `explain_error` to consult the P table, and the README section. `weir.ta` (0019) is a dependency of phase 2's table; the importer adds nothing to it.

**Not on the tick path.** The importer runs before a strategy exists. Its output goes through `@strategy`, so the tick-path guarantees are the existing ones.

**Versioning.** The importer has a version, printed in every header. A later version may translate *more*; it must not change the output for a script it already translated, except through a recorded fix: the golden outputs (§9.1) are generated once and never regenerated, as 0019 freezes its definitions.

## 9. Testing

### 9.1 Parser and translation goldens

- **A corpus of Pine written for the tests**, one file per construct of §3 and per refusal of §3.5, plus about twenty whole strategies in the styles the case study met (a reversal system, brackets fixed at entry, entry-relative brackets, a latch, a loop over history, a limit entry, a market-on-close, a daily filter in each of the three forms of §4.7).
- **Golden outputs**: the exact file text for each, generated once.
- **Golden refusals**: the exact rendered diagnostics, with their carets.
- **Layout**: wrapped lines at every legal indent, tabs, comments in odd places, CRLF, a byte-order mark; a fuzz target that feeds the lexer and parser random bytes and mutated corpus files (it may refuse, never crash or hang).
- **Determinism**: the same input and options give the same bytes, on every platform.

### 9.2 The reference interpreter

A direct, slow interpreter of the covered subset, for tests only: it runs the parsed script once per bar, top to bottom, with Pine's `na` rules, `var` persistence and history buffers, and records the order calls; 0014's naive replay matcher (written from TradingView's rules, independent of the broker) turns them into trades. It shares the parser with the translator and nothing else.

- **Differential test:** for every corpus strategy and for random scripts from a generator (random expressions, `if` nests, state variables, loops, order calls in the two exit forms), on random OHLCV with gaps and NaN: the interpreter's trades equal the translated Weir strategy's trades, exactly, on both engines. This is what checks §4.3, §4.4 and §4.6 without TradingView.
- **Pine's per-call rule.** The interpreter gives every call site its own history and advances it only on the bars where that site runs, as Pine does (§3.2.1): a `ta.sma` inside an `if` averages the bars on which the branch ran. It does this for scripts the translator refuses too, so two things can be tested: the translator refuses (P0110) exactly the scripts in which some call with history skips a bar under the interpreter, checked on generated scripts that put such calls in every conditional position; and for those scripts the every-bar reading really does give different trades, which is the reason for the refusal.
- **Where they may differ** (§4.3: a variable set from `na` and read back): the generator marks such scripts, and the test asserts that any difference is confined to the variables and bars P0901 names.
- **No skipped bars:** on every translated script, no `scan` output is NaN on a bar where the interpreter's state is defined (warm-up included), with data that has NaN in every input column.

### 9.3 Against the hand ports

The prototype's check, kept: Pine written from the case study's transcriptions, translated, must equal the hand ports' equity bit for bit and their trades, on synthetic data (§10.3 has the prototype's numbers). After 0019's phase 4 moves the ports onto `weir.ta`, both sides use the same indicator definitions.

### 9.4 Against TradingView: nothing required needs a paid plan

The owner has no paid TradingView plan and has decided not to buy one (decided for design 0019, whose phase 3 merged without TradingView's export; [0019 §12](0019-indicators.md)). Exporting chart data needs a paid plan; whether the Strategy Tester's list of trades can be downloaded on a free account is not known. So no required check in this design depends on an export.

**References that need no plan, and are required:**

- **Pine's reference manual and user manual, transcribed into the tests**: the execution model (once per bar, `var`, history, per-call history, `na` in conditions), the order calls, and the broker emulator's documented rules. The reference interpreter (§9.2) is written from them, each rule with the manual passage it follows, and it is the importer's oracle.
- **`weir.ta`'s own tests** (0019 §12): every indicator the importer maps to is already checked there against the manual's transcription and, where the definitions agree, TA-Lib. The importer's table test checks only that each Pine name reaches the right `weir.ta` function with the right arguments.
- **0014's and 0016's broker tests**, with their replay matcher written from TradingView's documented fill rules.
- **The hand ports** (§9.3).

**What stays unverified against TradingView, and says so.** Each behaviour this document marks "from memory" or "to confirm" follows the manual and is labelled *unverified against TradingView* in the importer's documentation and in the `weir explain` text of the diagnostic it concerns, as `weir.ta` does for its three departures: the first bars' `na` behaviour (§4.3), percent-of-equity sizing (§4.6), `request.security`'s two forms (§4.7), and the list of trades' columns, time zone and Signal text (§6.1, §6.2). Where this document says phase 3's or phase 4's fixtures settle one of these, read: the manual decides, and an export confirms it if one ever exists.

**Optional, run only if an export is available:**

- **With the free account, if it can download the list of trades:** the maintainer runs about a dozen corpus strategies on TradingView and saves each list of trades. Without the chart's bars §6's comparison can't be run on TradingView's own data, so the check is weaker: on bars from another source for the same symbol and period, the trade count, sides and entry and exit bars should agree where the two sources' bars do, and each difference is traced to a bar that differs. It reads the real file format, which is the main gain.
- **With a paid plan, if one is ever available:** the full check: bars and trades exported, `tests/test_pine_tradingview.py` runs §6 and requires **matched**. Strategies fill on the chart's real bars (0019's synthetic-series trick works for indicators, not for the broker), so the exports hold TradingView's data and are never committed: their hashes are.
- Both tests are built with the validator, skip while their files are absent, and are not a condition of any phase.

**The user's own validation (D13) is unchanged**: a user whose plan can export gets the trade-for-trade check. Until a real export has been read, the validator's parser follows TradingView's help pages, says so, and reports a file it can't read as a format error naming the column, never as a mismatch.

### 9.5 A corpus of real scripts, held outside the repository

Every script above is written for the tests, by people who know what the translator supports. The prototype's inputs were rebuilt from the hand ports, so its coverage and its bit-for-bit results show that the translator reproduces the porter's reading of those five, not that it handles what people publish.

- **The corpus:** real, popular, open-source TradingView strategies, pasted by a maintainer into a directory outside the repository: the case study's five as published, then the most-boosted open-source strategies the maintainer can open, aiming for 50 by the end of phase 2 and 200 by phase 6. Chosen by rank, not by whether they translate.
- **What is committed:** a manifest only. Per script: the sha256 of its text, its Pine version, and the expected result: refused or translated, the refusal codes with their line numbers, the coverage counts, and the sha256 of the output file when one is written. No title, author, URL or line of any script: nothing is redistributed, and the manifest alone can't reconstruct one.
- **The test** (`tests/test_pine_real_corpus.py`) runs the importer on each file whose hash is in the manifest and compares; it skips files that are absent, so CI without the corpus passes and a maintainer with it sees every change.
- **Re-run in every phase.** Each phase's PR states the corpus totals before and after: scripts fully translated, scripts refused by each code, median coverage. A change in any expected result is reviewed line by line: a script moving from refused to translated is the point of the phase; an output hash changing for a script that already translated is a regression unless it is a recorded fix (§8).
- **What it steers.** The refusal counts by code decide what phase 6 builds (which position forms, which order features, whether v4), instead of guesses from five scripts.
- **No export needed.** The corpus measures parsing, refusals, coverage and output stability, none of which needs TradingView. Collecting it needs only a free account (a script's source is visible on its page). Adding §6's verdict for a corpus script is optional, under §9.4's terms.

### 9.6 The guarantees

Every corpus strategy's output goes through the existing harnesses as a strategy: backtest == live bit for bit, Rust == Python, future noise and prefix equality, snapshots. Nothing new is needed; the test is that imported strategies are ordinary ones.

### 9.7 Planted bugs

Each caught, then reverted: a `ta.sma` inside a series `if` translated as `where(c, ta.sma(...), x)` instead of refused (the differential test against the interpreter's per-call history, and the P0110 golden); the same on the right of a v6 `and`; a Bool read raw inside a step (the no-skipped-bars test: a latch set during another indicator's warm-up is lost); the mask left off a variable set from a NaN number; `ta.valuewhen` as `ffill(where(...))` (a bar where the condition holds and the value is `na`); an `else` branch not negated; a `var` variable reset each bar; `x[1]` of a state variable read as the current value; the `known` wrap left off under a `not`; a later entry not winning the bar; `"ignore"` and `"reverse"` swapped; `from_entry` with the wrong sign for shorts; `frozen` dropped; `day.last` used where the lagged form is required; `lookahead_on` without an offset accepted; a display variable's state kept in the `scan`; Sunday = 0 in `weekday`; a refused statement's dependent translated anyway.

## 10. The prototype (not committed)

Three throwaway files outside the repository, about 1,060 lines of Python: a lexer, parser and classifier (560), a generator of Weir source (443) and a small runtime (57: `known`, `hist`, and a stand-in for `weir.ta` that follows the hand ports' conventions, so that outputs can be compared with them bit for bit).

### 10.1 What it ran on

**Not the published text.** `tradingview.com` was unreachable from this session, and fetching scripts is what D15 rules out. The inputs are Pine **reconstructions** written for the prototype:

- **UT Bot:** the published v4 indicator as I know it, and a v5 strategy version of it (the renames TradingView's converter makes, plus two `strategy.entry` calls, which is how the study trades it).
- **The other four:** Pine written from the hand ports and from `reference_sims.py`'s transcriptions, in ordinary Pine style, with inputs and a plausible amount of display code. Their versions are my choice (v5 or v6); the published ones' are unknown.

So the logic and the constructs are the case study's, and the text is not the authors'. Published scripts will have more display code, more inputs and more incidental constructs than these. **Phase 1's first task is to re-measure on the five originals, pasted in by the owner.**

### 10.2 Coverage

"Reaching an order" counts the leaf statements (declarations, assignments, order calls) whose values flow into a `strategy.*` call; display statements and the declaration and inputs are counted apart.

| Script (reconstruction) | Statements | Declaration and inputs | Display, dropped | Reaching an order | Translated | Refused | Translated |
|---|---:|---:|---:|---:|---:|---:|---:|
| UT Bot, v4 indicator as published | 42 lines | | | | | whole script | **0%** (P0001; also P0003) |
| UT Bot, v5 strategy version | 27 | 4 | 11 | 12 | 12 | 0 | **100%** |
| EWO/RSI Exhaustion | 39 | 11 | 6 | 22 | 22 | 0 | **100%** |
| Momentum Sequence | 17 | 4 | 5 | 8 | 8 | 0 | **100%** |
| ATR Trend + MA | 59 | 6 | 9 | 44 | 35 | 9 | **80%** |
| TASC 1% a Week | 23 | 4 | 3 | 16 | 7 | 9 | **44%** |

- **ATR Trend's nine refusals** are the two arrays, four `array.push`/`shift` calls, two `array.percentile_linear_interpolation` calls (P0101), and the `strategy.exit` that depends on them. With `--partial` the two percentile values become input columns, the exit translates through the entry-relative form, and 36 of 44 translate: the same split the hand port made.
- **TASC's nine refusals** are one root (P0301: `filledNow`, computed from the position) and the eight statements that depend on it: the two flags, their writes and both `strategy.exit` calls. Its calendar rules, limit entry and market-on-close are classified as translatable, but the prototype's generator has no calendar mapping, so no TASC output was produced or checked.
- **Three of the five translate completely, as strategies.** Counting UT Bot as published, two do.

### 10.3 Checked against the hand ports

The generated files were run against the hand ports on 20 synthetic series of 6,000 bars (120,000 bars each strategy), with each script's own sizing and costs (UT Bot's sizing set to the study's 100% of equity on both sides):

| Strategy | Equity, bit for bit | Trades identical | Trades |
|---|---|---|---:|
| UT Bot (generated) vs `ut_bot_strategy()` | 20 of 20 series | 20 of 20 | 17,306 |
| EWO/RSI vs `ewo_strategy()` | 20 of 20 | 20 of 20 | 661 |
| Momentum Sequence vs `momentum_strategy()` | 20 of 20 | 20 of 20 | 564 |
| ATR Trend, `--partial`, vs `atr_trend_strategy()`, both given `trend_targets()`' columns | 20 of 20 | 20 of 20 | 683 |

This checks the translation rules against a human's reading of the same logic, on inputs written from that reading: the 100% rows and the bit-for-bit matches were close to guaranteed by construction, and say little about published scripts (§9.5 is the answer to that). It doesn't check either against TradingView: the hand ports were never verified there (the case study's first caveat), and the stand-in `ta` copies their conventions.

### 10.4 What building it showed

- **Layout.** UT Bot wraps its long expressions with a three-space indent; the "not a multiple of four" rule is needed from the first script.
- **Constant folding before refusing.** UT Bot's `request.security(ticker.heikinashi(...))` sits behind an input that is off. Without folding, the script is refused for a branch it never takes.
- **Display is a large share**, and it has state: 11 of UT Bot's 27 statements, including a self-referencing `pos` variable that only colours bars. Slicing from the order calls drops it; translating everything would have put it in the `scan`.
- **Values that leave the step.** EWO's `goLong` and `goShort` are computed between state writes and used by the orders, so they became extra `scan` slots (§4.4), as the hand port's `action` did.
- **Both sides on one bar.** EWO can signal long and short together; "the later call wins" reproduces the hand port's "a sell on the same bar wins".
- **The loop is better as a loop.** Momentum's `for` became a Python `for` over `range(0, n)`, and `make(n=7)` works.
- **Position reads were the dividing line.** The four forms of D9 covered Momentum (flat guard) and ATR Trend (in-position guard, side, entry-relative levels, `not na` guards). TASC's fill detector is none of them.
- **Facts the script doesn't hold.** Momentum's slippage is in ticks and its size in contracts: `--tick 0.25 --point-value 20`. ATR Trend's slippage needed `--tick` too.
- **`na`.** The `known` wraps changed nothing on this data, and the prototype's `scan`s still skip on NaN like the hand ports' (§4.3), so this run doesn't test the revised rule.
- **Not checked by the prototype:** calls with history in conditional code (§3.2.1). None of the reconstructions has one.
- **Speed.** 1.7 ms to parse, classify and generate EWO.

## 11. Phases

Each phase is a PR that leaves main green.

1. **Parser, analysis, diagnostics, `--check`.** The real-script corpus and its manifest (§9.5) start here. The lexer and parser, resolution, folding, slicing, every refusal of §3.5 with its rendering, the coverage line, the corpus's parse and refusal goldens, the fuzz target. No output yet. **First task: coverage on the five published scripts, pasted in by the owner**, and on any others the owner wants measured; D2 (v4) and D9 (the position forms) are revisited with those numbers.
2. **Translation on one timeframe.** §4.2–§4.6 and §4.9, the output file, the compile-before-write step, `--partial`, `weir.pine`'s helpers, the reference interpreter and the differential tests, the hand-port check, the guarantee harnesses, the planted bugs. Needs 0019's phase 3 for the `ta` table; without it, only the functions that are plain Weir operators.
3. **Validation.** `--bars` and `--trades`, the verdicts and the sidecar, tested on export files written for the tests in the documented format. The optional TradingView checks of §9.4 are built here and skip without their files; if an export exists by then, what it shows about §4.3's first bars, §4.6's sizing rule and §6.1's formats goes into this document.
4. **Timeframes and calendars.** §4.7, `--bar`, `--calendar`, `session.*`, the three `request.security` forms against fixtures on a 24/7 symbol and an exchange session.
5. **`--report`** (D19), on top of `stats()`, `random_entry_control` and `weir.sweep`, with the validation status printed first.
6. **Wider coverage, by measured demand:** indicators as `@signal`s, `switch`, further position forms (break-even first, which would bring TASC in), Pine v4 if refusals justify it.

## 12. Out of scope

- **Arrays, matrices, maps and objects.** A bounded array used as a queue of event values with a percentile over it (ATR Trend) is really a rolling quantile on an event clock; that is an engine feature (0019's order statistics, gated by a condition), not an importer one.
- **Rules that read their position in general** (Weir has them since 0036, as `Trade`; proposed wording), and with them most trade-management logic: time stops, scale-outs, re-entries after a stop.
- **Orders the importer doesn't translate** (proposed wording): pyramiding, partial exits and stop entries, which Weir's broker has; and trailing stops that activate intrabar, exits at a fixed distance in ticks and fills at the signal bar's close, which it doesn't.
- **Margin and liquidation** as TradingView simulates them, until 0022 is built; the validator names margin-call rows instead.
- **Other symbols, lower timeframes, fundamentals and events** in `request.*` (0018 §10, 0023).
- **Fetching scripts, results or data from TradingView**, and a hosted importer (§7.3).
- **Weir → Pine**, and importers for other platforms' languages. The analysis and emitter are Pine-specific; the validator's trade-list comparison is not, and could be reused.
- **Alerts and live routing** (`alert()`, webhooks): Weir's live side is 0014 D2's paper mirror.
- **Reproducing TradingView's performance summary.** `stats()` is Weir's; the list of trades is the common ground.

## 13. Owner's decisions, 11 Dec 2026

The owner accepted every recommended answer, with one change (8), which follows an earlier decision.

1. **Pine v4** (D2): **refused**, with a pointer to TradingView's converter. Revisit in phase 6 if the real-script corpus shows many v4 refusals.
2. **Indicators** (D3): **phase 6.** Phases 1–5 import strategies only.
3. **Scripts that look at their own position** (D9), for example "am I in a trade?" or "what was my entry price?": **the four common patterns first.** Anything else that depends on the position is refused. Letting any Weir rule see its position is a separate order-layer design, not part of this one.
4. **Realtime-only repainting** (D11 b): **translated as the backtest behaves, with a warning.**
5. **`--partial`** (D18): **offered.** The default stays all or nothing.
6. **TradingView's terms** (§7.3): **the owner's action.** The owner reads the Terms of Use page and the two support articles in a browser and confirms three things: nothing forbids a tool that reads script source a user pastes in; a user may use their own exported trades and chart data locally; and a translated file may be kept under the MPL next to MIT code. It is done when phase 3 is built, the first phase that asks users to export anything; the coordinator asks the owner then. Phases 1 and 2 touch nothing of TradingView's and don't wait for it.
7. **The five published scripts: the owner's action.** The owner opens each script's page, copies the source and saves the five files in a folder outside the repository. It is done when phase 1 is built, which reports coverage on them; the coordinator asks the owner then. They are the first entries of §9.5's corpus.
8. **A TradingView account for test exports: no paid plan.** The recommendation was to buy a month of a plan if the existing account couldn't export. The owner has no paid plan and has decided not to buy one (as for 0019). So: the free account is used if it can export; otherwise the references are the ones that need no plan (the Pine manuals transcribed into the tests, `weir.ta`'s own tests, TA-Lib through them); every export-based check is optional and runs only if a plan is ever available (§9.4).

## 14. Phases 1 and 2, as built

`python/weir/pine/`, as §8 lays it out, with three more files: `ssa.py` (which assignment each read sees, the groups that become a `scan`, units), `importer.py` (the pipeline of §4.1) and `cli.py`. Nothing changed in the engines, the IR or the compiler.

**Where main had moved on since the design was written:**

- **Brackets act on the fill bar.** Design 0036 (D6, §14) found that TradingView acts on a stop or target on its entry's fill bar and asks an imported strategy to set `exits_on_fill_bar=True`. The importer writes it for a `strategy.exit` placed with its entry. An exit given again on each bar from `strategy.position_avg_price` doesn't exist on TradingView until the fill bar has closed, so there it is left off.
- **Operators of design 0040.** `ta.crossover`, `ta.crossunder`, `ta.valuewhen(c, x, 0)`, `math.floor` and `math.ceil` map to Weir's own, whose definitions are Pine's. `%`, `math.round`, `ta.highestbars` and `ta.lowestbars` stay refused: Weir has them with another rule for signs, halves or ties.

**Where the build departs from the text above, and why:**

- **Amendment, approved by the owner, 31 December 2026: `na` inside a step is exact, and P0901 is never raised (§4.3, D6, §6.2, §9.2).** One extra state variable that is always true lets the step rebuild the `na` of a value it reads (`x_in = where(x_ok & on, x_0, NAN)`): the expression depends on the state, so it stays in the step and the `scan` still steps on every bar. A variable set from `na` then holds `na` until it is next set, as in Pine, and the first bars follow Pine's rule with nothing to report. The code stays reserved, and `weir explain P0901` says it is no longer raised. Tested against the reference interpreter on both engines, in a backtest, live, and with the state saved and moved to the other engine after every bar.
- **Groups of state are the strongly connected ones (§4.4).** Assignments go into one `scan` only if each depends on the other through the previous bar. A statement that only reads state between two writes stays outside and reads the value as an extra output of the step.
- **Refused beyond §3.5's table, because the translation would not be faithful:** a call with history inside any loop, whose passes share one history in Pine (P0110); `ta.rising` and `ta.falling`, whose definition in Pine's manual isn't §3.3's (P0104); a limit entry with a flat guard, since Weir's limit entries are also placed in a position, and one whose price can be `na`, which TradingView sends as a market order (P0307); an exit relative to the entry price that could reach the entry that reverses the position, or whose distance can go back to `na`, since TradingView then drops the order (P0307); a limit on dates around an exit, or a different one for each entry (P0109).
- **Refused after an independent review** found scripts that were accepted and traded differently, or crashed the importer. Each is a test now (`tests/test_pine_review.py`):
  - an average or another window over a value that can go back to `na` (P0109): Pine leaves those bars out of the window, and Weir's result is NaN while one is in it. A value that is `na` only on its first bars translates;
  - `/` between two whole numbers in v5, unless both are written out in the script (P0109): v5 drops the fraction, and whether a number is whole isn't always known;
  - a `for` whose limits come from anything but constants and inputs, or that its own body changes (P0103), and orders placed in a function (P0106);
  - history with an offset that can be 0, of a variable that is assigned again later (P0102);
  - a variable that a position guard or an exit level reads and that changes after it (P0301, P0307);
  - facts about the chart in a comparison, such as `timeframe.period` (P0105); `runtime.error` (P0109); a function defined twice (P0106);
  - a name assigned before its declaration or declared twice (P0002), even where no order depends on it, since TradingView doesn't compile such a script.
- **Comparisons are exact, and Pine's may not be: approved by the owner, 31 December 2026.** Pine's manual (type system) says comparison operators round `float` operands to nine fractional digits; a third-party probe reports an absolute band of 1e-10 instead. Weir compares exactly. In the tests' interpreter, rounding to nine digits changed the trades of 1 run in 160, a random script. The guide says so. Until the February export settles which rule TradingView follows, nothing is changed; then comparisons between calculated values can be written with that rule.
- **The script's hash is of its text,** with `\n` line endings and no byte-order mark, so that one script gives one file on every system, from the command line and from Python. A change of line endings in the output isn't an edit by hand. The hashes of the exported bars and trades (§6.3) are of the files as they are.
- **Limits against hostile input.** One expression may have 20,000 parts once what it reads is written out, a script 5,000 statements and 20,000 calls of its own functions, a text 10,000 characters, a translation 5,000 lines (P0106, P0109). Without them, a few lines that each use the one before twice took exponential time. A report cuts very long lines, shows at most 100 errors and prints no control characters.
- **Margin in v6.** v6 asks for 100% margin by default, so TradingView can cut or refuse an order, or close part of a position. The importer warns (P0903) about every v6 script that doesn't set both margins. That v5's default was 0 is from memory.
- **Refused after a second review** (its cases are tests in `tests/test_pine_review.py`):
  - **`na` from a calculation, not only from the script** (P0109). `x / 0`, `math.sqrt` of a negative number, `math.log`, `math.pow` and `ta.roc` can lose their value on bars that have prices, and a window over them then differs from Pine's. The importer now works out, for each value, whether it can go back to `na`, can be 0, negative or infinite, and on which bar it begins (`Facts` in `ssa.py`). Prices count as above 0. What it isn't sure of, it refuses. Checked against real values on random formulas over prices that stand still now and then.
  - **`ta.stoch` and `ta.cci` in a window warn instead** (P0109 as a warning): they are `na` only while all values of their window are equal, and a smoothed stochastic is too common to refuse. How Pine's averages skip `na` isn't known for certain, so it isn't imitated.
  - **What it costs:** of 24 common formulas, 8 that translated before are refused, among them WaveTrend, a stochastic, RSI or z-score written by hand without a check for 0 and then smoothed, and averages of `volume / ta.sma(volume, 20)`. With the check they translate. 4 warn.
  - **`request.security`'s `currency`** (P0403) unless it is `na` or the chart's own. `calc_bars_count` warns (P0902). `ignore_invalid_symbol` must be a constant and is otherwise passed over: the chart's own symbol is always valid. No argument of any function is accepted unread, except those in `tables.NO_EFFECT`, and a test goes through all of them.
  - **A size in money with `--point-value`** (P0302): Weir's `notional` and `percent_of_equity` have no point value.
  - **An `input.*` argument that isn't Pine's, or a default outside its own limits** (P0002). The lists and order of these arguments are from memory, not from the manual.
- **`else if` chains** of more than 8 conditions name the conditions already passed (`otherwise`), so that a long chain takes linear time. Conditions on a loop's own variable stay outside that name. A third review found that an early one was taken for the name and the later branches then ran on the wrong bars; chains of every length are now compared with each other and with the interpreter, in loops, nested and as values.
- **What the `na` analysis can prove, after the third review:** a variable that every branch of an `if` sets, a `var` that keeps its value elsewhere, `high - low` and `ta.highest(high, n) - ta.lowest(low, n)` as at least 0 (so adding a small number makes a safe divisor), and the middle line of `ta.bb` and `ta.kc` as above 0. The averages `hlc3`, `ohlc4` and `hlcc4` can round a last digit above the high or below the low, and a `math.sum` can end below 0, so neither proves anything. An input counts for all the values its limits allow; where only its default is safe it is fixed there (P0904). Two things are assumed: prices are above 0, and no calculation is too large for a float. Values from one timeframe begin together only if their own calculations do, and `ta.dmi` begins once a bar has had a range.
- **`ta.supertrend`, `ta.mfi`, `ta.obv` and the other functions of §3.3 that `weir.ta` doesn't have yet** are refused by name (P0104), as D7 says.

**Tests.** The reference interpreter (`tests/pine_interp.py`) shares only the parser with the importer, and runs each indicator as one live Weir signal per call site, so that a site advances only on the bars where it runs. Compared with it, on data with and without gaps, on both engines: the corpus, random scripts, and the corpus with its words and lines swapped at random. Beyond the trades §9.2 asks for, every variable must hold Pine's value on every bar. The interpreter computes its averages with `weir.ta`, so a window with `na` inside is a point where it can't disagree with the importer; that is why the importer refuses it, and why the random scripts are compared without that refusal. The four hand ports the design expected match bit for bit, ATR Trend with `--partial`.

**Indicator definitions.** The interpreter shares `weir.ta` with the translation, so each definition was looked up by hand in Pine's reference manual. Only search-result excerpts could be read. They confirm `ta.atr`, `ta.rma`'s weight and `ta.kc`; the guide lists what stays open, `ta.ema`'s seed, `ta.rsi` on a flat start and the whole of `ta.dmi` first among them. No definition was found wrong.

**Brought up to 0.9.0 (30 December 2026).** Before and after the merge of main, 150 scripts on both engines, with and without gaps, gave the same bars and trades to the last bit. Main's correction for windows of equal prices moves imports closer to TradingView: the average of equal prices is now that price, so `close > ta.sma(close, 14)` is false while the price stands still.

**Not done:** coverage on real scripts. `tests/test_pine_real_corpus.py` measures and records them (§9.5); its manifest is empty until the owner has saved the five published scripts (§13, answer 7).

## 15. Phases 3 and 4, as built

**Validation (`validate.py`).** `pine.validate(t, bars=, trades=, tz=, tick=)` and `--bars`, `--trades`, `--trades-tz`. It follows §6, with these choices where §6 left room:

- **The verdicts are three:** matched, sizes differ, and mismatch. "Matched except where P0901 said" went with P0901 (§14).
- **The Signal column** counts as a disagreement only when it names another order of the script than the one Weir filled. A comment, or TradingView's own words, says nothing; a script whose orders have comments isn't checked on it.
- **A list that names days** (a daily chart) is matched to the bar of that local date, since the bar itself starts at the session's open.
- **Nothing to compare is a mismatch,** never a match: a list with no trades beside a translation with none.
- **Times without a zone need `--trades-tz`.** There is no default.
- A `--partial` translation can't be validated.
- **A trade past the end of its bar is an error,** whether after the last bar or where bars are missing; a bar's length is the usual distance between bars. A trade before the first bar stays a mismatch with that reason, as §6.2 lists it.
- **The files beside the output** (`.map.json`, `.validation.json`) are overwritten only if this command wrote them, or with `--force`.

No real export has been read, so the columns' names are those of TradingView's help pages. A column it can't find or read is an error that names it. `tests/test_pine_tradingview.py` runs real exports, when the maintainer has some, against the hashes in `tests/pine/tradingview.json` (empty now). §13's answer 6, the owner's reading of TradingView's terms, is due with this phase.

**Timeframes.** `--bar`, `--calendar`, or `--tz` with `--session`. §4.7's three forms, and `session.isfirstbar_regular` and `session.islastbar_regular`.

- **What the request reads is computed on the higher bars,** the script's own variables included, by writing their formulas out inside the request. A variable that is assigned more than once or keeps state is refused there (P0403); §4.7's "a `var` inside the requested expression is a `scan` on that clock" is not built.
- **Back on the chart, history counts the chart's bars.** In Pine, `d[1]` of a daily value `d` is its value one chart bar ago, and `ta.sma(d, 5)` averages five chart bars. Weir's clock inference (0018) would step such an operator once a day, so the importer writes `on="bar"` on every operator that keeps history, and on every `scan`, that reads a value from another timeframe.
- **`x[k]` with lookahead on** is the value `k - 1` higher bars before the completed one, one chart bar later.
- `gaps_on` together with `lookahead_on` is refused (P0403).

**Tests.** The forms are compared with bars resampled in the test with pandas, on a 24/7 market and on a New York session across a change of the clocks, and random scripts use daily and weekly values everywhere on the chart. Files for the validator are written from the interpreter's trades in the documented format.
