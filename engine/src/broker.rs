//! The order layer's broker (#14): one position, TradingView fill rules.
//!
//! A line-for-line mirror of `Broker` in `python/weir/engine_py.py`, which is
//! the specification. Every arithmetic expression keeps the Python order of
//! operations so the two engines agree bit for bit.
//!
//! A capacity broker (design 0021, IR 15) caps every fill of a bar by a share
//! of a reference volume, carries an exit's unfilled rest to the next open and
//! prices each fill with square-root impact (§3.1 there). It is the same
//! broker with bit 0 of design 0022's flag word set: three more args, three
//! more params, four more outputs and one more state flag (`exiting`).
//!
//! A broker with margin (bit 2) or financing (bit 3) of design 0022 (IR 16)
//! cuts entries to the initial margin, liquidates on the bar's adverse extreme
//! through the exact level of §3.2, and charges funding, borrow and carry at
//! each close (§3.2 step 4 there). Its outputs and args are laid out here at
//! fixed positions, whichever blocks it has (`O_*`, `A_*`), and packed into
//! the file's order (each set bit's in bit order) for `outputs()`.
//!
//! A broker with entry orders (bit 7, design 0036 phase 1, IR 19) has stop
//! and stop-limit entries, `expire` and `cancel`: two more params (the stop
//! type and `expire`), two more args (the stop level and `cancel`), three more
//! outputs and two more state values (the resting stop level and the age).
//!
//! A broker with percent costs (bit 8, design 0039 phase 1, IR 21) adds a
//! percent of each fill's raw price to its adverse move (`Broker::adverse`,
//! §3.2 there), rounded up once per fill on a tick grid: four more params (the
//! slippage and half-spread fractions, the off-grid constant slippage and half
//! spread), no arg, one more output per slot (the adverse move as charged) and
//! no state.
//!
//! A broker with trade management (bit 9, design 0036 phase 2, IR 22) lets
//! its brackets act on the entry's fill bar along TradingView's intrabar path
//! (`tv_path`, `path_exit`), trails its stop behind the best price since the
//! fill, and floors its stop at the entry price once a breakeven trigger
//! trades: five more params (fill-bar brackets, the trail flag, the
//! activation level's mode, breakeven-moves-the-stop, the offset's mode), two
//! more args (the activation level and the offset), two more outputs
//! (`best_price`, `stop_floor`) and four more state values (the best price,
//! the trail flag, the trail's decided distance, the floor).
//! A broker with cost series (bit 10, design 0039 phase 2, IR 23) reads
//! slippage, half spread and their percents as series latched at each close
//! (§3.3 there) or as timetables looked up at each fill's bar start (§3.4):
//! ten more params (the scale, `max_age`, and each field's kind and
//! timetable), one arg per series field and `t` with a timetable, the values
//! each field gives the bar's fills and three counts as outputs, and each
//! series field's latch as state.
//!
//! A broker with account rules (bit 11, design 0037 phase 2, IR 25) plays a prop-firm evaluation's rules: the
//! daily loss and trailing drawdown as a level on the bar's path, the flat-by time, the trade and contract
//! limits, and the pass (`account`, a child module): eighteen more params (the calendar table and flat-by table
//! they name among them), one more arg (the bar's time), sixteen more outputs and the evaluation's state.
//!
//! A broker with trade state (bit 15, design 0036 phase 4, IR 30) has its step split between two nodes: the program's
//! `trade` node (`Trade`, `ir::Op::Trade`) runs the bar's fills (`Broker::fill`) and gives the rules the trade as it
//! stands at the close, and the broker's own node then places the orders they return. No params and no outputs of its
//! own, one more arg (the `trade` node) and seven more state values. Every broker's step is those two halves
//! (`fills`, `orders`), called one after the other without the bit.
//!
//! A broker with scaling (bit 16, design 0036 phase 5, IR 31) adds to its position and closes it in parts (`scaling`, a
//! child module): five more params, four more args, up to twenty-four more outputs, and the entries and legs as state.
//!
//! A broker with the worst fill (bit 5, design 0026 phase 2, IR 33) prices market orders and triggered stops at the
//! bar's high (a buy) or low (a sell), and fills the stop on a bar that reaches both brackets: a bound for a backtest
//! only, with no params, args, outputs or state. One with a delay (bit 6, IR 33; one param, its bars) reads the order
//! args the rules gave that many bars before (`DelayLine`, its state).
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters). No `mul_add`: every product and
//! sum is rounded on its own, as in Python.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

mod account;
mod scaling;

pub(crate) use account::{AccountRules, ACCOUNT_PARAMS};
pub(crate) use scaling::{Scaling, SCALING_PARAMS};
use scaling::{ScaleState, SCALING_ARGS, SCALING_OUTPUTS};
use account::{AcctBar, Evaluation, Walk, ACCOUNT_OUTPUTS};

use crate::calendar::Timetable;
use crate::cs::{planted, Bug};
use crate::kernels::{fractional, Overflow, TickScale, LEVEL_SNAP, NAN, MAX_TICKS};
use crate::portfolio::{lot_scale, lot_units};
use crate::snapshot::{Reader, SnapshotError, Writer};

/// The width of `Broker::out`, every output a broker can have at its fixed
/// position: 0016's 18, capacity's 4 (`O_CAPACITY`), margin's 5 (`O_MARGIN`),
/// financing's 4 (`O_FINANCING`), entry orders' 3 (`O_ENTRY_ORDERS`), percent
/// costs' 3 (`O_ADVERSE`) and, with capacity too, 3 more (`O_IMPACT`), trade
/// management's 2 (`O_MANAGEMENT`), then cost series' 4 values (`O_COSTS`) and
/// 3 counts (`O_COST_COUNTS`), account rules' 16 (`O_ACCOUNT`), the futures roll block's 4 (`O_ROLL`)
/// sizing's 4 (`O_SIZING`) and scaling's 24 (`O_SCALING`). `Broker::outputs`
/// gives the broker's own `n_out` of them in the file's order.
pub const N_OUT: usize = 73 + SCALING_OUTPUTS;
/// The outputs of a capacity broker (design 0021) without margin or financing.
#[cfg(test)]
pub const N_OUT_CAPACITY: usize = 22;
/// The outputs of a broker with two exit slots (design 0016) and no optional block.
pub const N_OUT_TWO_EXITS: usize = 18;
/// The outputs of a broker that can't exit twice in a bar.
pub const N_OUT_ONE_EXIT: usize = 15;
/// The outputs `split_tests` reads (design 0020, phase 3): the 15 of every broker.
#[cfg(test)]
pub(crate) const O_SPLIT_TEST_OUTPUTS: usize = N_OUT_ONE_EXIT;
/// The args of a broker without an optional block.
pub const N_ARGS: usize = 11;
/// The args of a capacity broker: the 11, then the open reference volume, the
/// bar's `volume` and the delisting flag (design 0021, D13).
pub const N_ARGS_CAPACITY: usize = 14;
/// The most args a broker can have (every block of design 0022's flag word
/// that this engine runs): also the width of the row `step_with_overflow`
/// reads, in the file's order.
pub const N_ARGS_MAX: usize = N_ARGS + 3 + 1 + 2 + 3 + 2 + 2 + 5 + 1 + 3 + 2 + 1 + SCALING_ARGS + 1;
pub const N_PARAMS: usize = 15;
/// The params of a capacity broker (design 0021, D13): the 15, the tick pair
/// (`0 0` off a grid), the flag word, then max participation, `k` and the open
/// reference.
pub const N_PARAMS_CAPACITY: usize = N_PARAMS + 2 + 1 + 3;

// The fixed positions of each block's outputs in `Broker::out` (design 0022, §5.1 and §12).
/// Capacity's: `entry_req`, `exit_qty`, `exit2_qty`, `impact`.
const O_CAPACITY: usize = 18;
/// Margin's: `liq_price`, `maintenance`, `margin_capped`, `margin_clamped`, `forgiven`.
const O_MARGIN: usize = 22;
const O_LIQ: usize = O_MARGIN;
const O_MAINT: usize = O_MARGIN + 1;
const O_CAPPED: usize = O_MARGIN + 2;
const O_CLAMPED: usize = O_MARGIN + 3;
const O_FORGIVEN: usize = O_MARGIN + 4;
/// Financing's: cumulative `funding`, `borrow`, `carry`, and `borrow_refused`.
const O_FINANCING: usize = 27;
const O_REFUSED: usize = O_FINANCING + 3;
/// Entry orders' (design 0036): `entry_stop`, `entry_bars_left`, `stop_limit_refused`.
const O_ENTRY_ORDERS: usize = 31;
/// Percent costs' (design 0039): `entry_adverse`, `exit_adverse`, `exit2_adverse` (the last with two exit slots).
const O_ADVERSE: usize = 34;
/// With capacity too: `entry_impact`, `exit_impact`, `exit2_impact`, each fill's impact per unit (a price, before
/// a tick grid's round-up).
const O_IMPACT: usize = 37;
/// Trade management's (design 0036, phase 2): `best_price`, `stop_floor`.
const O_MANAGEMENT: usize = 40;
/// Cost series' (design 0039, phase 2): the value each of slippage, half spread and their percents gives the bar's
/// fills (the broker's own fields only), then `cost_held`, `cost_unseen`, `cost_stale`.
const O_COSTS: usize = 42;
const O_COST_COUNTS: usize = 46;
/// Account rules' (design 0037): `eval_state` to `trades_left` (`engine_py.ACCOUNT_OUTPUT_NAMES`).
const O_ACCOUNT: usize = 49;
/// `rule_level`, the sixth of them.
const O_RULE_LEVEL: usize = O_ACCOUNT + 5;
/// The futures roll block's (design 0038): `roll_old_price`, `roll_new_price`, `roll_cost`, `zero_size`.
const O_ROLL: usize = 65;
/// Sizing's (design 0036, phase 3): `entry_size`, `size_invalid`, `size_zero`, `cash_short`.
const O_SIZING: usize = 69;
/// Scaling's (design 0036, phase 5): `scaling`'s own layout.
const O_SCALING: usize = 73;

// The fixed positions of each block's args in the row `step` reads after `Broker::arg_pos` placed them.
const A_ON_CLOSE: usize = 9;
const A_CAPACITY: usize = N_ARGS;
const A_MARGIN: usize = A_CAPACITY + 3;
const A_FINANCING: usize = A_MARGIN + 2;
const A_ENTRY_ORDERS: usize = A_FINANCING + 3;
const A_MANAGEMENT: usize = A_ENTRY_ORDERS + 2;
/// Cost series: each series field's series at `A_SERIES + field`, then `t` (`A_SERIES + 4`).
const A_SERIES: usize = A_MANAGEMENT + 2;
/// Splits (design 0020, phase 3): the bar's `_split`, after every other block's (its file position is after
/// capacity's, in bit order; `arg_pos` places it here).
const A_SPLIT: usize = A_SERIES + 5;
/// Account rules: the bar's time (design 0037), after the split's.
const A_ACCOUNT: usize = A_SERIES + 6;
/// The futures roll block (design 0038): `_roll`, `_roll_old_open`, `_expire`, after the account rules' time.
const A_ROLL: usize = A_ACCOUNT + 1;
/// Sizing (design 0036, phase 3): the size and the lot, after the roll block's.
const A_SIZING: usize = A_ROLL + 3;
/// Trade state (design 0036, phase 4): the `trade` node, after sizing's (its value is never read).
const A_TRADE: usize = A_SIZING + 2;
/// Scaling (design 0036, phase 5): the legs' fractions and levels, after the `trade` node.
const A_SCALING: usize = A_TRADE + 1;
/// Cash dividends (design 0020, phase 4): the bar's `_cash`, after every other block's (its file position is after
/// financing's, in bit order).
const A_DIVIDEND: usize = A_SCALING + SCALING_ARGS;

/// The `trade` node's outputs (`engine_py.TRADE_FIELDS`): position, side, in_position, entry_price, bars, entries,
/// filled, exited, exit_reason, open_profit, open_pnl, open_r, best, worst, stop, target, pending.
pub(crate) const N_TRADE: usize = 17;
/// The most args a `trade` node can have: open, high, low, close, exit on close, then in bit order capacity's 3, the
/// split, financing's 3, the bar's cash dividend, the cost timetables' clock, the account rules' clock and the roll's 3.
pub(crate) const N_TRADE_ARGS_MAX: usize = 5 + 3 + 1 + 3 + 1 + 1 + 1 + 3;

// exit_reason codes
const STOP: f64 = 1.0;
const TARGET: f64 = 2.0;
const EXIT: f64 = 3.0;
const REVERSE: f64 = 4.0;
const CLOSE: f64 = 5.0;
/// An exit's carried rest, filled at a later open (design 0021, D5).
const REST: f64 = 6.0;
/// A liquidation (design 0022, D6).
const LIQUIDATION: f64 = 7.0;
/// An account rule's forced flatten, and the flat-by flatten (design 0037, D5 and D6).
const ACCOUNT_EXIT: f64 = 8.0;
const FLAT_TIME: f64 = 9.0;
/// Design 0038: a position closed because its contract can't be rolled in time (W0967).
const EXPIRY: f64 = 11.0;
/// Phase 1's refusal, kept (design 0037, §13).
const CAPACITY_REFUSED: &str = "`broker`: account rules with capacity are not supported yet (a capped exit would \
                                leave a rest on the account level's path)";

/// The first IR version whose brokers may have two exit slots: the "reverse"
/// policy with a market-on-close argument (design 0016, D7).
pub(crate) const TWO_EXITS_VERSION: u32 = 10;

/// The first IR version with capacity brokers (design 0021, D13): bit 0 of the
/// broker flag word.
pub(crate) const CAPACITY_VERSION: u32 = 15;

/// The first IR version with margin and financing (design 0022): bits 2 and 3
/// of the broker flag word.
pub(crate) const MARGIN_VERSION: u32 = 16;

/// The first IR version with entry orders (design 0036, phase 1): bit 7 of the
/// broker flag word. IR 17 is event inputs (design 0023); IR 18 is adjusted
/// prices (design 0020): the signal's in phase 2, the broker's bit 1 (splits)
/// in phase 3 (`SPLIT_VERSION`), and its bit 4 (cash dividends, phase 4) came
/// with IR 28 (`DIVIDEND_VERSION`).
pub(crate) const ENTRY_ORDERS_VERSION: u32 = 19;

/// The first IR version with splits in the broker (design 0020, phase 3): bit 1 of the broker flag word, which
/// design 0022 gave IR 18's slot.
pub(crate) const SPLIT_VERSION: u32 = 18;

/// The first IR version with percent costs (design 0039, phase 1): bit 8 of the
/// broker flag word.
pub(crate) const PERCENT_COSTS_VERSION: u32 = 21;

/// The first IR version with trade management (design 0036, phase 2): bit 9 of
/// the broker flag word.
pub(crate) const MANAGEMENT_VERSION: u32 = 22;
/// The first IR version with cost series (design 0039, phase 2): bit 10 of the broker flag word. IR 24 (calendar
/// fields, LUC-119) adds no bit, so the newest version this engine reads (`ir::MAX_VERSION`) is one above it.
pub(crate) const COST_SERIES_VERSION: u32 = 23;
/// The first IR version with account rules (design 0037, phase 2): bit 11 of the broker flag word. IR 24 is
/// calendar fields (LUC-119).
pub(crate) const ACCOUNT_RULES_VERSION: u32 = 25;
/// The first IR version with the futures roll block (design 0038, phase 3): bit 12 of the flag word.
pub(crate) const ROLL_VERSION: u32 = 26;
/// The first IR version with funding on a part-filled exit's rest (LUC-178): bit 13 of the flag word.
pub(crate) const REST_FUNDING_VERSION: u32 = 27;
/// The first IR version with cash dividends in the broker and the portfolio (design 0020, phase 4): bit 4 of the flag
/// word. Design 0022 had given the bit IR 18's slot, but the engines released since read IR 18 without it.
pub(crate) const DIVIDEND_VERSION: u32 = 28;
/// The first IR version with sizing (design 0036, phase 3): bit 14 of the flag word.
pub(crate) const SIZING_VERSION: u32 = 29;
/// The first IR version with trade state (design 0036, phase 4): bit 15 of the flag word and the `trade` op.
pub(crate) const TRADE_VERSION: u32 = 30;
/// The first IR version with scaling (design 0036, phase 5): bit 16 of the flag word.
pub(crate) const SCALING_VERSION: u32 = 31;

/// The first IR version with the worst fill and the delay (design 0026, phase 2): bits 5 and 6 of the flag word.
pub(crate) const STRESSED_VERSION: u32 = 33;

/// Bit 0 of the broker flag word (design 0022, §5.1): capacity (design 0021).
pub(crate) const FLAG_CAPACITY: u64 = 1;
/// Bit 1: splits (design 0020, phase 3): one arg, the bar's `_split`, and no params.
pub(crate) const FLAG_SPLIT: u64 = 2;
/// Bit 2: margin (design 0022).
pub(crate) const FLAG_MARGIN: u64 = 4;
/// Bit 3: financing (design 0022).
pub(crate) const FLAG_FINANCING: u64 = 8;
/// Bit 4: cash dividends (design 0020, phase 4): one arg, the bar's `_cash`, and no params.
pub(crate) const FLAG_DIVIDEND: u64 = 16;
/// Bit 5: the worst fill (design 0026): no params, args or outputs.
pub(crate) const FLAG_WORST_FILL: u64 = 32;
/// Bit 6: the delay (design 0026): one param, the bars every order is late.
pub(crate) const FLAG_DELAY: u64 = 64;
/// Bit 7: entry orders (design 0036): stop and stop-limit entries, expiry and cancel.
pub(crate) const FLAG_ENTRY_ORDERS: u64 = 128;
/// Bit 8: percent costs (design 0039): `slippage_pct` and `half_spread_pct`.
pub(crate) const FLAG_PERCENT_COSTS: u64 = 256;
/// Bit 9: trade management (design 0036, phase 2): fill-bar brackets, `trail()`, `Breakeven(moves="stop")`.
pub(crate) const FLAG_MANAGEMENT: u64 = 512;
/// Bit 10: cost series (design 0039, phase 2): costs as series or timetables, and `max_age`.
pub(crate) const FLAG_COST_SERIES: u64 = 1024;
/// Bit 11: account rules (design 0037): daily loss, trailing drawdown, flat-by time, trade and contract limits.
pub(crate) const FLAG_ACCOUNT: u64 = 2048;
/// Bit 12: the futures roll block (design 0038): nine params, three args, four outputs.
pub(crate) const FLAG_ROLL: u64 = 4096;
/// Bit 13: the rest of a stop or target part-filled at the open pays the bar's funding (LUC-178): no params, args or
/// outputs. A program saved before IR 27 doesn't have it, and charges the rest nothing on that bar.
pub(crate) const FLAG_REST_FUNDING: u64 = 8192;
/// Bit 14: sizing (design 0036, phase 3): a size series, the quantity fixed at the decision, lots.
pub(crate) const FLAG_SIZING: u64 = 16384;
/// Bit 15: trade state (design 0036, phase 4): the step split with a `trade` node.
pub(crate) const FLAG_TRADE: u64 = 32768;
/// Bit 16: scaling (design 0036, phase 5): pyramiding, `part()` exits, target legs.
pub(crate) const FLAG_SCALING: u64 = 65536;
/// The bits this engine runs.
const FLAG_RUN: u64 = FLAG_CAPACITY | FLAG_SPLIT | FLAG_MARGIN | FLAG_FINANCING | FLAG_DIVIDEND | FLAG_WORST_FILL
    | FLAG_DELAY | FLAG_ENTRY_ORDERS
    | FLAG_PERCENT_COSTS | FLAG_MANAGEMENT | FLAG_COST_SERIES | FLAG_ACCOUNT | FLAG_ROLL | FLAG_REST_FUNDING
    | FLAG_SIZING | FLAG_TRADE | FLAG_SCALING;

/// The params each block this engine runs adds, in bit order (design 0022, §5.1).
pub(crate) const CAPACITY_PARAMS: usize = 3;
pub(crate) const MARGIN_PARAMS: usize = 6;
pub(crate) const FINANCING_PARAMS: usize = 5;
pub(crate) const DELAY_PARAMS: usize = 1;
pub(crate) const ENTRY_ORDERS_PARAMS: usize = 2;
pub(crate) const PERCENT_COSTS_PARAMS: usize = 4;
pub(crate) const MANAGEMENT_PARAMS: usize = 5;
pub(crate) const COST_SERIES_PARAMS: usize = 10;
pub(crate) const ROLL_PARAMS: usize = 9;
pub(crate) const SIZING_PARAMS: usize = 2;

/// The sizing block (design 0036, phase 3, bit 14): whether the size is a series, read from the block's first arg
/// (D4), and whether the quantity is fixed at the decision close (D5). A lot is the second arg, NaN for none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sizing {
    pub series: bool,
    pub at_decision: bool,
}

impl Sizing {
    /// The two params as written, each 0 or 1.
    pub(crate) fn new(p: &[f64]) -> Result<Sizing, String> {
        match p {
            [s, d] if (*s == 0.0 || *s == 1.0) && (*d == 0.0 || *d == 1.0) => {
                Ok(Sizing { series: *s == 1.0, at_decision: *d == 1.0 })
            }
            _ => Err(format!("`broker`: invalid sizing block {p:?} ({SIZING_PARAMS} params, each 0 or 1)")),
        }
    }
}

/// The futures roll block (design 0038, §4.1, bit 12): whether `roll_costs` is given, its adverse move (slippage
/// plus half spread: a price, whole ticks on a grid), commission rate, per unit and per order, its percent
/// fractions summed and the off-grid constants a grid rounds with them, `roll_fill` (spread), and whether the
/// margin rates are per contract (divided by the roll's factor at its fill).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RollBlock {
    pub given: bool,
    pub adv: f64,
    pub comm: Commission,
    pub fsum: f64,
    pub off: f64,
    pub spread: bool,
    pub per_contract: bool,
    /// With a daily loss on closed trades only (design 0037, D3): the rolls' costs are kept with the entry's
    /// commission, apart from the open trade's profit that the rolls move into the cash.
    pub costs_paid: bool,
}

impl RollBlock {
    /// The nine params as written, checked as `engine_py.Broker` checks them.
    pub(crate) fn new(p: &[f64]) -> Result<RollBlock, String> {
        let [given, adv, rate, unit, order, fsum, off, mode, per_contract] = match p {
            [a, b, c, d, e, f, g, h, i] => [*a, *b, *c, *d, *e, *f, *g, *h, *i],
            _ => return Err(format!("`broker`: the roll block takes {ROLL_PARAMS} params")),
        };
        let flag = |v: f64| v == 0.0 || v == 1.0;
        if !flag(given) || !flag(mode) || (mode == 1.0 && given == 0.0) || !flag(per_contract) {
            return Err(format!("`broker`: invalid roll block {p:?} (roll_fill=\"spread\" needs roll_costs, W0242)"));
        }
        let ok = |x: f64| (0.0..f64::INFINITY).contains(&x);
        if ![adv, rate, unit, order, off].into_iter().all(ok) || !(0.0..2.0).contains(&fsum) {
            return Err(format!("`broker`: invalid roll costs {:?}", &p[..8]));
        }
        Ok(RollBlock { given: given == 1.0, adv, comm: Commission { rate, unit, order }, fsum, off, spread: mode == 1.0,
                       per_contract: per_contract == 1.0, costs_paid: false })
    }
}

/// The bits of the broker flag word that designs have claimed (design 0022,
/// §5.1; design 0026 claims bits 5 and 6, design 0036 bits 7, 9 and 14 to 16, design
/// 0039 bits 8 and 10, design 0037 bit 11, design 0038 bit 12), each with its
/// block's name and the first IR version that has it (`None`: not yet
/// assigned; LUC-178 has bit 13). Bits 17 to 52 are reserved and must be 0.
pub(crate) const FLAG_BITS: [(u32, &str, Option<u32>); 17] = [
    (0, "capacity (design 0021)", Some(CAPACITY_VERSION)),
    (1, "split adjustment (design 0020)", Some(SPLIT_VERSION)),
    (2, "margin (design 0022)", Some(MARGIN_VERSION)),
    (3, "financing (design 0022)", Some(MARGIN_VERSION)),
    (4, "cash dividends (design 0020)", Some(DIVIDEND_VERSION)),
    (5, "worst fill (design 0026)", Some(STRESSED_VERSION)),
    (6, "delay (design 0026)", Some(STRESSED_VERSION)),
    (7, "entry orders (design 0036)", Some(ENTRY_ORDERS_VERSION)),
    (8, "percent costs (design 0039)", Some(PERCENT_COSTS_VERSION)),
    (9, "trade management (design 0036)", Some(MANAGEMENT_VERSION)),
    (10, "cost series (design 0039)", Some(COST_SERIES_VERSION)),
    (11, "account rules (design 0037)", Some(ACCOUNT_RULES_VERSION)),
    (12, "futures rolls (design 0038)", Some(ROLL_VERSION)),
    (13, "funding on a part-filled exit's rest (LUC-178)", Some(REST_FUNDING_VERSION)),
    (14, "sizing (design 0036)", Some(SIZING_VERSION)),
    (15, "trade state (design 0036)", Some(TRADE_VERSION)),
    (16, "scaling (design 0036)", Some(SCALING_VERSION)),
];

/// A flag word is a whole number below 2^53 (design 0022, §5.1).
const FLAG_WORD_LIMIT: f64 = 9_007_199_254_740_992.0;

/// The broker flag word of IR `version`, as written (`token`): its bits, or a
/// message saying which bit this file can't have. Every count of the line
/// follows from the bits, so the caller reads nothing else before this.
pub(crate) fn parse_flag_word(token: &str, version: u32) -> Result<u64, String> {
    let v: f64 = token.parse().map_err(|_| format!("`broker`: bad flag word {token:?}"))?;
    if !((1.0..FLAG_WORD_LIMIT).contains(&v) && v.fract() == 0.0) {
        return Err(format!("`broker`: invalid flag word {token} (a whole number from 1 to 2^53 - 1; a broker \
                            with no optional block writes none)"));
    }
    let word = v as u64;
    let mut rest = word;
    for (bit, name, first) in FLAG_BITS {
        let mask = 1u64 << bit;
        if word & mask == 0 {
            continue;
        }
        rest &= !mask;
        match first {
            Some(first) if version >= first && mask & FLAG_RUN != 0 => {}
            Some(first) if version < first => {
                return Err(format!("`broker`: flag bit {bit}, {name}, needs IR {first} or later (this file is \
                                    IR {version})"));
            }
            _ => {
                return Err(format!("`broker`: flag bit {bit}, {name}, isn't in any IR version this engine reads \
                                    (this file is IR {version})"));
            }
        }
    }
    if rest != 0 {
        return Err(format!("`broker`: flag word {word} sets reserved bits ({rest:#x}): bits 17 to 52 must be 0"));
    }
    Ok(word)
}

/// The param count of a broker line whose flag word is `flags`: the 15, the
/// tick pair, the word, then each set bit's block (design 0022, §5.1).
pub(crate) fn flagged_params(flags: u64) -> usize {
    let mut n = N_PARAMS + 3;
    for (bit, count) in [(FLAG_CAPACITY, CAPACITY_PARAMS), (FLAG_MARGIN, MARGIN_PARAMS),
                         (FLAG_FINANCING, FINANCING_PARAMS), (FLAG_DELAY, DELAY_PARAMS), (FLAG_ENTRY_ORDERS, ENTRY_ORDERS_PARAMS),
                         (FLAG_PERCENT_COSTS, PERCENT_COSTS_PARAMS), (FLAG_MANAGEMENT, MANAGEMENT_PARAMS),
                         (FLAG_COST_SERIES, COST_SERIES_PARAMS), (FLAG_ACCOUNT, ACCOUNT_PARAMS),
                         (FLAG_ROLL, ROLL_PARAMS), (FLAG_SIZING, SIZING_PARAMS),
                         (FLAG_SCALING, SCALING_PARAMS)] {
        if flags & bit != 0 {
            n += count;
        }
    }
    n
}

/// A capacity broker's three params (design 0021, D13).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Capacity {
    /// The participation cap, in (0, 1], or `+inf` for none.
    pub cap: f64,
    /// The impact coefficient `k`, finite and at least 0.
    pub k: f64,
    /// Fills at the open read the fill bar's own volume (`open_from="fill_bar"`, backtest only).
    pub fill_bar: bool,
}

impl Capacity {
    /// The params as written, checked as `Capacity.params` checks them in Python.
    pub(crate) fn new(cap: f64, k: f64, open_from: f64) -> Result<Capacity, String> {
        if !((cap > 0.0 && cap <= 1.0) || cap == f64::INFINITY) {
            return Err(format!("`broker`: invalid max participation {cap} (a fraction in (0, 1], or inf for none)"));
        }
        if !(k >= 0.0 && k.is_finite()) {
            return Err(format!("`broker`: invalid impact coefficient {k} (finite, at least 0)"));
        }
        if open_from != 0.0 && open_from != 1.0 {
            return Err(format!("`broker`: invalid open reference {open_from} (0 the decision bar, 1 the fill bar)"));
        }
        Ok(Capacity { cap, k, fill_bar: open_from == 1.0 })
    }
}

/// A broker's margin block (design 0022, §5.1): the constant rates of each
/// side, the liquidation fee (a fraction of the notional) and the deficit rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Margin {
    /// The long side's initial and maintenance rates, and the short side's.
    initial: f64,
    maintenance: f64,
    initial_short: f64,
    maintenance_short: f64,
    /// Whether the short side's rates were given (`initial_short`, `maintenance_short` not NaN): then they win
    /// over a series for shorts (§3.1).
    own_is: bool,
    own_ms: bool,
    liq_fee: f64,
    /// `deficit="forgive"` (D8): the equity is floored at 0 after a liquidation.
    forgive: bool,
}

/// A whole number of microseconds, at least 0 and below 2^53.
fn whole_us(v: f64) -> bool {
    (0.0..FLAG_WORD_LIMIT).contains(&v) && v.fract() == 0.0
}

impl Margin {
    /// The six params as written, checked as `Margin.params` checks them in Python (§5.2): finite, `0 <
    /// initial`, `0 <= maintenance <= initial`, `maintenance < 1` for each side (a short rate NaN is "the same
    /// as long"), a fee at least 0, and `deficit` 0 (owe) or 1 (forgive).
    pub(crate) fn new(p: &[f64]) -> Result<Margin, String> {
        let [i, m, i_s, m_s, fee, deficit] = match p {
            [a, b, c, d, e, f] => [*a, *b, *c, *d, *e, *f],
            _ => return Err(format!("`broker`: the margin block has {MARGIN_PARAMS} params")),
        };
        let initial = |v: f64, what: &str| -> Result<f64, String> {
            if v.is_finite() && v > 0.0 {
                Ok(v)
            } else {
                Err(format!("`broker`: invalid {what} {v} (finite, above 0)"))
            }
        };
        let maintenance = |v: f64, what: &str| -> Result<f64, String> {
            if v.is_finite() && (0.0..1.0).contains(&v) {
                Ok(v)
            } else {
                Err(format!("`broker`: invalid {what} {v} (finite, at least 0 and below 1)"))
            }
        };
        let i = initial(i, "initial margin")?;
        let m = maintenance(m, "maintenance margin")?;
        let c_is = if i_s.is_nan() { i } else { initial(i_s, "initial margin for shorts")? };
        let c_ms = if m_s.is_nan() { m } else { maintenance(m_s, "maintenance margin for shorts")? };
        if m > i || c_ms > c_is {
            return Err("`broker`: a maintenance margin above its initial margin".into());
        }
        if !(fee.is_finite() && fee >= 0.0) {
            return Err(format!("`broker`: invalid liquidation fee {fee} (finite, at least 0)"));
        }
        if deficit != 0.0 && deficit != 1.0 {
            return Err(format!("`broker`: invalid deficit rule {deficit} (0 owe, 1 forgive)"));
        }
        Ok(Margin { initial: i, maintenance: m, initial_short: c_is, maintenance_short: c_ms, own_is: !i_s.is_nan(),
                    own_ms: !m_s.is_nan(), liq_fee: fee, forgive: deficit == 1.0 })
    }
}

/// A broker's financing block (design 0022, §5.1): borrow and carry (fractions
/// a year), funding (a fraction per settlement) on a UTC grid of `every` µs,
/// and the bar length in µs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Financing {
    borrow: f64,
    carry: f64,
    funding: f64,
    every: f64,
    bar: f64,
}

impl Financing {
    /// The five params as written, checked as §5.2 says: rates finite (borrow and carry at least 0), the
    /// durations whole numbers of µs below 2^53, and both positive when constant funding is on.
    pub(crate) fn new(p: &[f64]) -> Result<Financing, String> {
        let [borrow, carry, funding, every, bar] = match p {
            [a, b, c, d, e] => [*a, *b, *c, *d, *e],
            _ => return Err(format!("`broker`: the financing block has {FINANCING_PARAMS} params")),
        };
        for (v, what) in [(borrow, "borrow rate"), (carry, "carry rate")] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("`broker`: invalid {what} {v} (finite, at least 0)"));
            }
        }
        if !funding.is_finite() {
            return Err(format!("`broker`: invalid funding rate {funding} (finite)"));
        }
        for (v, what) in [(every, "funding interval"), (bar, "bar length")] {
            if !whole_us(v) {
                return Err(format!("`broker`: invalid {what} {v} (whole microseconds, at least 0 and below 2^53)"));
            }
        }
        if (funding != 0.0 || every != 0.0) && !(every > 0.0 && bar > 0.0) {
            return Err("`broker`: constant funding needs a positive funding interval and bar length".into());
        }
        Ok(Financing { borrow, carry, funding, every, bar })
    }
}

/// A broker's entry-orders block (design 0036, phase 1): the stop type (0 none,
/// 1 an absolute stop level, 2 a stop level in ticks) and `expire` (0 for none,
/// else the bars a resting entry may fill on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EntryOrders {
    stop_type: f64,
    expire: f64,
}

/// `expire`'s largest value (design 0036, D3).
const MAX_EXPIRE: f64 = 65_536.0;

impl EntryOrders {
    /// The two params as written, checked as `engine_py.Broker` checks them: a stop type of 0, 1 or (on a tick
    /// grid, set later by the broker) 2, and `expire` 0 or a whole number from 1 to 2^16.
    pub(crate) fn new(p: &[f64]) -> Result<EntryOrders, String> {
        let [stop_type, expire] = match p {
            [a, b] => [*a, *b],
            _ => return Err(format!("`broker`: the entry-orders block has {ENTRY_ORDERS_PARAMS} params")),
        };
        if !(stop_type == 0.0 || stop_type == 1.0 || stop_type == 2.0) {
            return Err(format!("`broker`: invalid stop type {stop_type}"));
        }
        if !(expire == 0.0 || ((1.0..=MAX_EXPIRE).contains(&expire) && expire.fract() == 0.0)) {
            return Err(format!("`broker`: invalid expire {expire} (0 for none, else a whole number from 1 to 2^16)"));
        }
        Ok(EntryOrders { stop_type, expire })
    }
}

/// A broker's percent-costs block (design 0039, phase 1): the constant
/// `slippage_pct` and `half_spread_pct` as fractions, and on a tick grid the
/// off-grid constant slippage and half spread (prices) that a fill's cost
/// rounds with (D9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PercentCosts {
    fs: f64,
    fh: f64,
    a_s: f64,
    a_h: f64,
}

impl PercentCosts {
    /// The four params as written, checked as `engine_py.Broker` checks them: fractions at least 0 and below 1,
    /// the off-grid amounts finite and at least 0 (and 0 off a grid, which the broker checks).
    pub(crate) fn new(p: &[f64]) -> Result<PercentCosts, String> {
        let [fs, fh, a_s, a_h] = match p {
            [a, b, c, d] => [*a, *b, *c, *d],
            _ => return Err(format!("`broker`: the percent-costs block has {PERCENT_COSTS_PARAMS} params")),
        };
        if !((0.0..1.0).contains(&fs) && (0.0..1.0).contains(&fh)) {
            return Err(format!("`broker`: invalid percent costs {fs}, {fh} (fractions at least 0 and below 1)"));
        }
        if !(a_s >= 0.0 && a_s.is_finite() && a_h >= 0.0 && a_h.is_finite()) {
            return Err(format!("`broker`: invalid off-grid costs {a_s}, {a_h} (finite, at least 0)"));
        }
        Ok(PercentCosts { fs, fh, a_s, a_h })
    }
}

/// A broker's trade-management block (design 0036, phase 2): fill-bar brackets
/// (D6), the trail flag (D7: the `stop` arg is then a distance, in the form the
/// stop mode gives), the activation level's mode, breakeven-moves-the-stop (D8)
/// and the offset's mode (0: none, the floor is the entry price itself).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Management {
    fill_bar: bool,
    trail: bool,
    act_mode: f64,
    be_stop: bool,
    off_mode: f64,
}

impl Management {
    /// The five params as written, checked as `engine_py.Broker` checks them: three flags of 0 or 1 and two modes
    /// from 0 to 3 (a mode of 3, in ticks, needs a tick grid, which the broker checks), an activation level only
    /// with a trail and an offset only with a breakeven that moves the stop.
    pub(crate) fn new(p: &[f64]) -> Result<Management, String> {
        let [fb, tr, am, bs, om] = match p {
            [a, b, c, d, e] => [*a, *b, *c, *d, *e],
            _ => return Err(format!("`broker`: the trade-management block has {MANAGEMENT_PARAMS} params")),
        };
        let flag = |v: f64| v == 0.0 || v == 1.0;
        let mode = |v: f64| (0.0..=3.0).contains(&v) && v.fract() == 0.0;
        if !(flag(fb) && flag(tr) && flag(bs) && mode(am) && mode(om)) || (am != 0.0 && tr == 0.0)
            || (om != 0.0 && bs == 0.0) {
            return Err(format!("`broker`: invalid trade management block {p:?}"));
        }
        Ok(Management { fill_bar: fb == 1.0, trail: tr == 1.0, act_mode: am, be_stop: bs == 1.0, off_mode: om })
    }
}

/// The kind of a field in the cost-series block (design 0039, phase 2): a constant (not in the block), a series
/// in price units (or a percent), a series in tick counts, or a timetable.
const KIND_SERIES: f64 = 1.0;
const KIND_TICKS: f64 = 2.0;
const KIND_TIMETABLE: f64 = 3.0;
/// `max_age` is 0 (none) or a whole number of bars up to 2^32.
const MAX_AGE_LIMIT: f64 = 4_294_967_296.0;

/// A broker's cost-series block (design 0039, phase 2): the scale of its series and timetables (0026's stresses),
/// `max_age` (0: none), and for slippage, half spread, slippage percent and half-spread percent, each one's kind
/// and timetable.
#[derive(Clone, Debug)]
pub(crate) struct CostSeries {
    scale: f64,
    max_age: f64,
    kinds: [f64; 4],
    tables: [Option<Timetable>; 4],
}

impl CostSeries {
    /// The ten params as written, checked as `engine_py.Broker` checks them, with the program's timetables (a
    /// timetable field names one by its id; its values must suit the field: a percent below 100).
    pub(crate) fn new(p: &[f64], timetables: &[Timetable]) -> Result<CostSeries, String> {
        if p.len() != COST_SERIES_PARAMS {
            return Err(format!("`broker`: the cost-series block has {COST_SERIES_PARAMS} params"));
        }
        let (scale, max_age) = (p[0], p[1]);
        if !(scale >= 0.0 && scale.is_finite()) {
            return Err(format!("`broker`: invalid cost scale {scale} (finite, at least 0)"));
        }
        if !(max_age == 0.0 || ((1.0..=MAX_AGE_LIMIT).contains(&max_age) && max_age.fract() == 0.0)) {
            return Err(format!("`broker`: invalid max_age {max_age} (0 for none, else a whole number from 1 to 2^32)"));
        }
        let mut kinds = [0.0; 4];
        let mut tables: [Option<Timetable>; 4] = [None, None, None, None];
        for j in 0..4 {
            let (k, id) = (p[2 + 2 * j], p[3 + 2 * j]);
            let ok = match k {
                KIND_TIMETABLE => id >= 0.0 && id.fract() == 0.0,
                0.0 | KIND_SERIES => id == -1.0,
                KIND_TICKS => id == -1.0 && j < 2,
                _ => false,
            };
            if !ok {
                return Err(format!("`broker`: invalid cost series kind {k} (timetable {id}) for field {j}"));
            }
            if k == KIND_TIMETABLE {
                let tt = timetables.get(id as usize)
                    .ok_or_else(|| format!("`broker`: timetable {id} is not defined"))?;
                if j >= 2 && tt.values.iter().any(|v| *v >= 100.0) {
                    return Err(format!("`broker`: timetable {id} has a percent of 100 or more"));
                }
                tables[j] = Some(tt.clone());
            }
            kinds[j] = k;
        }
        let series = kinds.iter().any(|k| *k == KIND_SERIES || *k == KIND_TICKS);
        if max_age != 0.0 && !series {
            return Err("`broker`: max_age without a cost series".into());
        }
        if kinds.iter().all(|k| *k == 0.0) {
            return Err("`broker`: a cost-series block with no series or timetable".into());
        }
        Ok(CostSeries { scale, max_age, kinds, tables })
    }

    /// Whether a field is a timetable (so the broker reads `t`).
    pub(crate) fn timetabled(&self) -> bool {
        self.kinds.contains(&KIND_TIMETABLE)
    }
}

/// The longest delay, in bars (design 0026, D4).
pub(crate) const MAX_DELAY: usize = 64;
/// The most order args a broker has (`DelayLine::PLACES`).
const N_ORDER_ARGS: usize = 10;

/// Design 0026, §3.2: the order args of the last `d` bars with prices, allocated with the broker and never again. A step swaps this
/// bar's for those of `d` bars before; before the first of them there is no entry, no exit and no level.
#[derive(Clone, Debug)]
pub(crate) struct DelayLine {
    rows: Box<[[f64; N_ORDER_ARGS]]>,
    at: usize,
}

impl DelayLine {
    /// Where the order args are in the row `step_fixed` reads (`A_*`): entry, exit, stop, target, limit, break-even;
    /// with entry orders the stop level and `cancel`; with trade management the activation level and the offset. Not the
    /// market-on-close, nor any arg that is the market's.
    const PLACES: [usize; N_ORDER_ARGS] = [4, 5, 6, 7, 8, 10, A_ENTRY_ORDERS, A_ENTRY_ORDERS + 1, A_MANAGEMENT,
                                           A_MANAGEMENT + 1];
    /// What a broker reads before the first decision.
    const EMPTY: [f64; N_ORDER_ARGS] = [0.0, 0.0, NAN, NAN, NAN, NAN, NAN, 0.0, NAN, NAN];

    /// The one param as written, checked as `engine_py.Broker` checks it: a whole number of bars from 1 to 64.
    pub(crate) fn new(d: f64) -> Result<DelayLine, String> {
        if !((1.0..=MAX_DELAY as f64).contains(&d) && d.fract() == 0.0) {
            return Err(format!("`broker`: invalid delay {d} (a whole number of bars from 1 to {MAX_DELAY})"));
        }
        Ok(DelayLine { rows: vec![Self::EMPTY; d as usize].into_boxed_slice(), at: 0 })
    }

    /// Puts this bar's order args in the line and those of `d` bars before in the row `x`.
    fn swap(&mut self, x: &mut [f64; N_ARGS_MAX]) {
        let n = self.rows.len().max(1);
        let at = if planted(Bug::DelayReadEarly) { (self.at + 1) % n } else { self.at };
        let mut waiting = self.rows.get(at).copied().unwrap_or(Self::EMPTY);
        if planted(Bug::DelayedExitStartsTrue) && waiting[2].is_nan() && waiting[0] == 0.0 {
            waiting[1] = 1.0;
        }
        if let Some(row) = self.rows.get_mut(self.at) {
            for (v, &p) in row.iter_mut().zip(&Self::PLACES) {
                *v = x[p];
            }
        }
        for (v, &p) in waiting.iter().zip(&Self::PLACES) {
            x[p] = *v;
        }
        self.at = (self.at + 1) % n;
    }
}

/// The optional blocks of a broker (design 0022's flag word): each `None` when its bit is clear.
#[derive(Clone, Debug, Default)]
pub(crate) struct Blocks {
    pub capacity: Option<Capacity>,
    /// Design 0020, phase 3: bit 1, splits (no params).
    pub split: bool,
    /// Design 0020, phase 4: bit 4, cash dividends (no params).
    pub dividend: bool,
    pub margin: Option<Margin>,
    pub financing: Option<Financing>,
    /// Design 0026: bit 5, the worst fill (no params), and bit 6, the delay.
    pub worst_fill: bool,
    pub delay: Option<DelayLine>,
    pub entry_orders: Option<EntryOrders>,
    pub percent_costs: Option<PercentCosts>,
    pub management: Option<Management>,
    pub cost_series: Option<CostSeries>,
    pub account: Option<AccountRules>,
    /// Design 0038, phase 3: bit 12, the futures roll block.
    pub roll: Option<RollBlock>,
    /// LUC-178: bit 13, funding on a part-filled exit's rest (no params).
    pub rest_funding: bool,
    /// Design 0036, phase 3: bit 14, sizing.
    pub sizing: Option<Sizing>,
    /// Design 0036, phase 4: bit 15, trade state (no params): its step is split with a `trade` node.
    pub trade: bool,
    /// Design 0036, phase 5: bit 16, scaling.
    pub scaling: Option<Scaling>,
}

/// The split a bar's `_split` arg gives the broker: `q` when finite and above 0, else 1 (no split). A NaN is a bar
/// with no split; Python refuses every other bad value before a run (design 0020, §6.3).
#[inline]
pub(crate) fn split_ratio(q: f64) -> f64 {
    if q > 0.0 && q < f64::INFINITY { q } else { 1.0 }
}

/// The dividend a bar's `_cash` arg gives the broker: the cash per share when finite and above 0, else 0 (none), as
/// `split_ratio` reads `_split` (design 0020, phase 4).
#[inline]
pub(crate) fn dividend_cash(d: f64) -> f64 {
    if d > 0.0 && d < f64::INFINITY { d } else { 0.0 }
}

/// Design 0021's §3.1 YEAR: borrow, carry accrue per year of 365.25 days (in µs).
const YEAR_US: f64 = 365.25 * 86_400_000_000.0;
/// Design 0022, §3.1: the smallest initial rate a series may give, and the largest maintenance.
const MIN_INITIAL: f64 = 1e-6;
const MAX_MAINTENANCE: f64 = 1.0 - 1e-6;
/// A long's liquidation level at most this fraction of its average price is no level (§12: an unlevered
/// long can't be liquidated, and rounding leaves a fully funded long's exact 0 a few ulps above it).
const NO_LONG_LEVEL: f64 = 1e-9;
/// LUC-177: a relative allowance on the entry cut where the initial margin is dollars per contract.
const POINTS_SNAP: f64 = 1e-12;

#[derive(Clone, Debug)]
pub struct Broker {
    /// Node indices of its args in the file's order: open, high, low, close,
    /// entry, exit, stop, target, limit price, exit on close, break-even
    /// trigger; then each set bit's (capacity: the open reference volume, the
    /// bar's volume, the delisting flag; margin: the initial and maintenance
    /// series; financing: `t`, the borrow and funding series). Only the first
    /// `n_args` are read (`Broker::args`).
    args: [usize; N_ARGS_MAX],
    n_args: usize,
    /// Where each of the file's args goes in the row `step` reads (`A_*`).
    arg_pos: [u8; N_ARGS_MAX],
    /// Every output at its fixed position (`O_*`); `outputs()` packs the broker's own.
    pub out: [f64; N_OUT],
    /// The outputs in the file's order, when that isn't a prefix of `out` (a broker with margin or financing).
    packed: [f64; N_OUT],
    /// Where each of the file's outputs is in `out`.
    out_pos: [u8; N_OUT],
    n_out: usize,
    /// Whether `out_pos` is the identity (no packing needed).
    in_place: bool,
    /// The "reverse" policy with a market-on-close argument: 18 outputs, a
    /// second exit slot in `out[15..18]` (design 0016, D3).
    two_exits: bool,
    /// Exits filled in the current step (0, 1 or 2): picks the slot (§3.1).
    exits: u8,
    /// A market-on-close argument is given (param 14).
    moc: bool,
    // params (see engine_py.py)
    policy: f64,
    size_mode: f64,
    size_value: f64,
    pv: f64,
    adv: f64,
    comm: Commission,
    stop_mode: f64,
    target_mode: f64,
    frozen: f64,
    entry_type: f64,
    be_mode: f64,
    tick: Option<TickScale>,
    /// Design 0021: the volume cap and impact; 22 outputs.
    capacity: Option<Capacity>,
    /// Design 0020, phase 3: the bar's split (`_split`) rescales the position and its levels first (§6.3).
    split: bool,
    /// Design 0020: the product of the splits since the last bar the broker stepped, which latched the open
    /// reference volume (design 0021, D2) in the shares before them (saved only with capacity).
    ref_q: f64,
    /// Design 0020, phase 4: the position is paid the bar's cash dividend (`_cash`) after its split.
    dividend: bool,
    /// The dividends of the open trade so far (a short's below 0), added to its P&L when it closes.
    div: f64,
    /// Design 0022: margin and liquidation.
    margin: Option<Margin>,
    /// Design 0022: funding, borrow and carry.
    financing: Option<Financing>,
    /// Design 0026: market orders and stops fill at the bar's worst price; the delay's line (saved only with it).
    worst_fill: bool,
    line: Option<DelayLine>,
    /// Design 0036: stop entries, expiry and cancel.
    entry_orders: bool,
    /// Design 0036: the stop type (0 none, 1 absolute, 2 in ticks) and `expire` (0: none).
    stop_type: f64,
    expire: f64,
    /// Design 0039: percent costs. `fsum` is the fractions' sum (§3.2), `off` the off-grid constants'
    /// (`A_s + A_h`, on a tick grid only).
    percent: bool,
    /// The rest of an exit part-filled at the open pays the bar's funding (LUC-178, flag bit 13).
    rest_funding: bool,
    fsum: f64,
    off: f64,
    /// Design 0036, phase 2: trade management, and its block's params (all off without it).
    management: bool,
    mgmt: Management,
    /// Design 0039: either cost bit (each fill's adverse move is an output; impact joins the round-up).
    costbits: bool,
    /// Design 0039, phase 2: cost series. Per field (slippage, half spread, their percents): its kind and its
    /// timetable; the value latched at the last close with prices, whether one was ever valid, and the closes
    /// with prices since (saved for series fields);
    /// per step the values the bar's fills read (`v_bar`), a market-on-close's (`v_close`) and the current fill's.
    series: Option<CostSeries>,
    latched: [f64; 4],
    seen: [bool; 4],
    ages: [f64; 4],
    v_bar: [f64; 4],
    v_close: [f64; 4],
    v_fill: [f64; 4],
    /// Design 0037: account rules, and the evaluation's state (saved only with them).
    acct: Option<AccountRules>,
    ev: Evaluation,
    /// Design 0038: the futures roll block, and its state (saved only with it): the open trade's cash from its rolls
    /// (each roll's legs, adjustment and costs; the costs are in `entry_comm` with `costs_paid`), its rolls so far, whether an expiry closed the contract (no entry
    /// fills until the next one is held), the last stepped close (an expiry with no bar fills there), and per step
    /// whether the bar is a roll's fill bar.
    roll: Option<RollBlock>,
    roll_cash: f64,
    rolls: f64,
    expired: bool,
    last_c: f64,
    fill_bar_roll: bool,
    /// Design 0036, phase 3: sizing, and its block's params; the waiting entry's size and lot, read at its decision,
    /// and its quantity when the decision fixes it (saved only with sizing).
    sizing: bool,
    size_series: bool,
    at_decision: bool,
    pend_size: f64,
    pend_lot: f64,
    pend_qty: f64,
    /// Design 0036, phase 4: trade state. Where each of the `trade` node's args goes in the row the fills read
    /// (`A_*`), and what the bar's fills hand to its orders.
    trade: bool,
    /// Design 0036, phase 5: scaling, its params, and its state (saved only with it).
    scaling: bool,
    scale: Scaling,
    sc: ScaleState,
    fill_pos: [u8; N_TRADE_ARGS_MAX],
    n_fill: usize,
    carry: Carry,
    /// The trade's running values (saved only with trade state; `best` is phase 2's): the bars since the fill, the
    /// worst price since it, R per unit, the stop and target last shown, the entry side the last bar began with;
    /// and per step the reason of the bar's last exit fill (0: none).
    t_bars: f64,
    t_worst: f64,
    r_unit: f64,
    t_stop: f64,
    t_target: f64,
    t_pend: f64,
    t_reason: f64,
    // state
    cash: f64,
    qty: f64,
    avg: f64,
    entry_comm: f64,
    pend: f64,
    pend_limit: f64,
    pend_exit: bool,
    pend_stop: f64,
    pend_target: f64,
    stop: f64,
    target: f64,
    pinned: bool,
    /// Design 0036: the resting entry's stop level (NaN for a limit, or a triggered stop-limit), and the closes
    /// with prices since it was placed (saved only with entry orders).
    pend_trigger: f64,
    age: f64,
    /// Design 0036, phase 2 (saved only with trade management): the most favourable price since the fill, whether
    /// the trail is on (it waits for its activation level), the trail's distance decided with the entry (read when
    /// `frozen`), and the breakeven floor.
    best: f64,
    trail_on: bool,
    trail_d: f64,
    floor: f64,
    /// Design 0021: an exit's rest is pending (saved only by a capacity broker).
    exiting: bool,
    // design 0022's margin state: the rates read at the last close (saved only with margin)
    i_l: f64,
    i_s: f64,
    m_l: f64,
    /// Per step: the per-contract initial and maintenance dollars in force before this close, as points of price
    /// (LUC-177).
    points: (f64, f64),
    m_s: f64,
    // design 0022's financing state (saved only with financing): the open trade's financing so far, the last
    // stepped bar's time, the funding per unit of bars skipped since, and the cumulative totals
    fin: f64,
    t_prev: f64,
    g_skip: f64,
    cum_funding: f64,
    cum_borrow: f64,
    cum_carry: f64,
    // per step (design 0021): the units filled on this bar so far, and whether an exit due on it left a position
    u: f64,
    due: bool,
    // per step (design 0022): the slot whose fill last brought a trade to 0, and whether a liquidation filled
    closed_slot: Option<usize>,
    liquidated: bool,
}

/// What a bar's fills (`Broker::fills`) hand to its orders (`Broker::orders`): whether the bar had prices, its
/// market-on-close flag, whether an exit's rest was pending when it began, and the best price it gave the position
/// held at its close (NaN without trade management or trade state).
#[derive(Clone, Copy, Debug)]
struct Carry {
    priced: bool,
    moc: bool,
    resting: bool,
    bar_best: f64,
}

const NOT_PRICED: Carry = Carry { priced: false, moc: false, resting: false, bar_best: NAN };

/// What a close gives the sizing of its entry (design 0036, phase 3): the size and the lot, and what a cost series
/// reads there (its clock, and the series' values on this bar).
struct SizeInputs {
    size: f64,
    lot: f64,
    t_cost: f64,
    now: [f64; 4],
}

/// Design 0038, D7: a size in whole contracts, rounded toward zero (NaN and infinities as they are).
#[inline]
fn whole_contracts(q: f64) -> f64 {
    if q.abs() < f64::INFINITY { q.trunc() + 0.0 } else { q }
}

/// A tick count as an integer, as Python's `int(x)` for the values the
/// engine is given (whole numbers within ±2^53), and saturating beyond `i64`
/// (NaN is 0). Held in an `i128`, so differences of two never overflow, for
/// any input bits.
#[inline]
fn ticks(x: f64) -> i128 {
    i128::from(x as i64)
}

/// A fill's price: `raw` moved by `offset` against the trader. On a tick grid
/// both are tick counts and the sum is checked against ±2^53 (NaN and one
/// overflow counted beyond it); otherwise a float sum. Shared by the broker
/// and the portfolio (design 0015, §5.2).
#[inline]
pub(crate) fn fill_price(raw: f64, offset: f64, ticked: bool, overflow: &mut Overflow, row: usize) -> f64 {
    if ticked {
        overflow.checked(raw as i64 as i128 + offset as i64 as i128, row)
    } else {
        raw + offset
    }
}

/// 0014's commission rates: a fraction of the notional, an amount per unit
/// and one per order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Commission {
    pub rate: f64,
    pub unit: f64,
    pub order: f64,
}

impl Commission {
    /// The commission on `q` units (either sign) of point value `pv` filled at
    /// `price` (a price, not ticks), in this order of operations (the Python engine's):
    /// `((|q| * pv) * |price|) * rate + |q| * unit + order`. The percent is of the notional's size, so it is a cost at
    /// a negative price too (LUC-175).
    #[inline]
    pub(crate) fn on(&self, q: f64, pv: f64, price: f64) -> f64 {
        let a = q.abs();
        ((a * pv) * price.abs()) * self.rate + a * self.unit + self.order
    }
}

/// The NaN-bar rule of the #14 broker: a bar with a NaN price is skipped (no
/// fills, no decisions). The portfolio applies it to the open and the close.
#[inline]
pub(crate) fn any_nan(prices: &[f64]) -> bool {
    prices.iter().any(|p| p.is_nan())
}

/// TradingView's broker emulator for one bar with an active stop and/or
/// target: `path_exit` from the open of `tv_path` (which never reads the
/// close: the open stands in for it). Mirrors `tv_exit_fill` in engine_py.py;
/// returns (price, reason).
#[inline]
fn tv_exit_fill(side: f64, o: f64, h: f64, l: f64, stop: f64, target: f64, ticked: bool) -> Option<(f64, f64)> {
    tv_exit_at(side, o, h, l, stop, target, ticked).map(|(fill, why, _)| (fill, why))
}

/// `tv_exit_fill` with the point of the path where the exit happens, as `path_exit_at` gives it. Mirrors
/// `tv_exit_at`.
#[inline]
fn tv_exit_at(side: f64, o: f64, h: f64, l: f64, stop: f64, target: f64, ticked: bool) -> Option<(f64, f64, usize)> {
    let path = tv_path(o, h, l, o, ticked);
    path_exit_at(side, &path, 0, o, stop, target, if path[1] == h { 1 } else { 2 })
}

/// TradingView's intrabar path (design 0036, §3.4): open, the extreme nearer
/// the open, the other extreme, close, with the high first only when strictly
/// nearer (in ticks on a grid). Mirrors `tv_path` in engine_py.py.
fn tv_path(o: f64, h: f64, l: f64, c: f64, ticked: bool) -> [f64; 4] {
    let high_first = if ticked { ticks(h) - ticks(o) < ticks(o) - ticks(l) } else { (h - o) < (o - l) };
    if high_first != planted(Bug::NearExtremeWrongWay) { [o, h, l, c] } else { [o, l, h, c] }
}

/// The first segment of `path` that reaches `level` (where an entry filled inside the bar at `level` filled);
/// the last one if none does. Mirrors `path_segment`.
fn path_segment(path: &[f64; 4], level: f64) -> usize {
    for k in 0..3 {
        let (a, b) = (path[k], path[k + 1]);
        if if a <= b { a <= level && level <= b } else { b <= level && level <= a } {
            return k;
        }
    }
    2
}

/// The first bracket level a position on `side` reaches along `path` from `start` on segment `seg`: a level
/// already passed at `start` fills there (the stop checked first), else the points after `start` in the path's
/// order, each extreme against its own level (a long's stop against the low, its target against the high) and
/// the close against the level the last leg moves toward, filling at the level; `high` is the index of the bar's
/// high in `path` (1 or 2). Mirrors `path_exit`; from the open it is `tv_exit_fill`, also on a bar whose high is
/// below its low.
fn path_exit(side: f64, path: &[f64; 4], seg: usize, start: f64, stop: f64, target: f64, high: usize)
             -> Option<(f64, f64)> {
    path_exit_at(side, path, seg, start, stop, target, high).map(|(fill, why, _)| (fill, why))
}

/// `path_exit` with the point of `path` where the exit happens: 0 at `start` (a level already passed there), else
/// the point after it that reaches the level. Mirrors `path_exit_at`.
fn path_exit_at(side: f64, path: &[f64; 4], seg: usize, start: f64, stop: f64, target: f64, high: usize)
                -> Option<(f64, f64, usize)> {
    let has_s = stop.is_finite();
    let has_t = target.is_finite();
    if side > 0.0 {
        if has_s && start <= stop {
            return Some((start, STOP, 0));
        }
        if has_t && start >= target {
            return Some((start, TARGET, 0));
        }
    } else {
        if has_s && start >= stop {
            return Some((start, STOP, 0));
        }
        if has_t && start <= target {
            return Some((start, TARGET, 0));
        }
    }
    for (k, &b) in path.iter().enumerate().skip(seg + 1) {
        if path_favourable(k, high, side) {
            if has_t && if side > 0.0 { b >= target } else { b <= target } {
                return Some((target, TARGET, k));
            }
        } else if has_s && if side > 0.0 { b <= stop } else { b >= stop } {
            return Some((stop, STOP, k));
        }
    }
    None
}

/// `path_exit_at` for the worst fill (design 0026, §3.3): when the path from `start` on reaches both levels, the stop
/// fills first, whatever the order. A target already passed at `start` still fills there. Mirrors `worst_exit_at`.
fn worst_exit_at(side: f64, path: &[f64; 4], seg: usize, start: f64, stop: f64, target: f64, high: usize)
                 -> Option<(f64, f64, usize)> {
    let (fill, why, k) = path_exit_at(side, path, seg, start, stop, target, high)?;
    if why == TARGET && k != 0 && !planted(Bug::WorstNearerTheOpen) {
        if let Some(first) = path_exit_at(side, path, seg, start, stop, NAN, high) {
            return Some(first);
        }
    }
    Some((fill, why, k))
}

/// Whether point `k` (1 to 3) of a path whose high is point `high` (1 or 2) is favourable for a position on
/// `side`: the target's extreme (a long's high, a short's low), or the close when the last leg moves away from the
/// other extreme. Mirrors `path_favourable`.
#[inline]
fn path_favourable(k: usize, high: usize, side: f64) -> bool {
    (if k < 3 { k == high } else { high != 2 }) == (side > 0.0)
}

/// The most favourable price of `path` from `start` on segment `seg` on (§3.5): the highest for a long, the
/// lowest for a short. Mirrors `path_best`.
fn path_best(side: f64, path: &[f64; 4], seg: usize, start: f64) -> f64 {
    let mut best = start;
    for &b in &path[(seg + 1).min(4)..] {
        if if side > 0.0 { b > best } else { b < best } {
            best = b;
        }
    }
    best
}

/// What `Broker::request` gives: the entry's price before impact, whether it
/// is valid, the stop a `risk()` size reads, the requested quantity, and the
/// adverse move per unit it was priced with.
struct Request {
    px: f64,
    valid: bool,
    stop: f64,
    q: f64,
    adverse: f64,
}

impl Broker {
    pub fn new(args: &[usize], p: &[f64]) -> Result<Broker, String> {
        Self::with_ticks(args, p, None)
    }

    pub(crate) fn with_ticks(args: &[usize], p: &[f64], tick: Option<TickScale>) -> Result<Broker, String> {
        Self::with_blocks(args, p, tick, Blocks::default())
    }

    /// A broker with 15 params `p`, on the tick grid `tick`, and with design
    /// 0021's volume cap when `capacity` is given (then it takes 14 args).
    #[cfg(test)]
    pub(crate) fn with_options(args: &[usize], p: &[f64], tick: Option<TickScale>, capacity: Option<Capacity>)
                               -> Result<Broker, String> {
        Self::with_blocks(args, p, tick, Blocks { capacity, ..Blocks::default() })
    }

    /// A broker with 15 params `p`, on the tick grid `tick`, with the optional
    /// blocks of design 0022's flag word: 11 args, then 3 with capacity, 2 with
    /// margin and 3 with financing, in that order.
    pub(crate) fn with_blocks(args: &[usize], p: &[f64], tick: Option<TickScale>, blocks: Blocks)
                              -> Result<Broker, String> {
        let no_blocks = blocks.capacity.is_none() && !blocks.split && !blocks.dividend && blocks.margin.is_none()
            && blocks.financing.is_none() && blocks.entry_orders.is_none() && blocks.percent_costs.is_none()
            && blocks.management.is_none() && blocks.cost_series.is_none() && blocks.account.is_none()
            && blocks.roll.is_none() && !blocks.rest_funding && blocks.sizing.is_none() && !blocks.trade
            && blocks.scaling.is_none() && !blocks.worst_fill && blocks.delay.is_none();
        let Blocks { capacity, split, dividend, margin, financing, worst_fill, delay, entry_orders, percent_costs, management, cost_series,
                     account, roll, rest_funding, sizing, trade, scaling } =
            blocks;
        if rest_funding && (capacity.is_none() || financing.is_none()) {
            return Err("`broker`: flag bit 13 (funding on a part-filled exit's rest) needs capacity and financing"
                .into());
        }
        if (worst_fill || delay.is_some()) && roll.is_some() {
            return Err("`broker`: the delay and the worst fill (design 0026) are not supported with futures rolls"
                .into());
        }
        if (worst_fill || delay.is_some()) && (sizing.is_some() || trade || scaling.is_some()) {
            return Err("`broker`: the delay and the worst fill (design 0026) are not supported with sizing, trade state \
                        or scaling (design 0036)".into());
        }
        let mut arg_pos = [0u8; N_ARGS_MAX];
        let mut n_args = 0;
        for (on, first, count) in [(true, 0, N_ARGS), (capacity.is_some(), A_CAPACITY, 3), (split, A_SPLIT, 1),
                                   (margin.is_some(), A_MARGIN, 2),
                                   (financing.is_some(), A_FINANCING, 3), (dividend, A_DIVIDEND, 1),
                                   (entry_orders.is_some(), A_ENTRY_ORDERS, 2),
                                   (management.is_some(), A_MANAGEMENT, 2)] {
            if on {
                for k in 0..count {
                    arg_pos[n_args] = (first + k) as u8;
                    n_args += 1;
                }
            }
        }
        if let Some(cs) = &cost_series {
            // one arg per series field, then `t` with a timetable
            for (j, k) in cs.kinds.iter().enumerate() {
                if *k == KIND_SERIES || *k == KIND_TICKS {
                    arg_pos[n_args] = (A_SERIES + j) as u8;
                    n_args += 1;
                }
            }
            if cs.timetabled() {
                arg_pos[n_args] = (A_SERIES + 4) as u8;
                n_args += 1;
            }
            if cs.kinds.contains(&KIND_TICKS) && tick.is_none() {
                return Err("`broker`: a cost series in ticks needs a tick grid".into());
            }
        }
        if account.is_some() {
            // design 0037: the bar's time, after every other block's args
            arg_pos[n_args] = A_ACCOUNT as u8;
            n_args += 1;
            if capacity.is_some() {
                return Err(CAPACITY_REFUSED.into());
            }
        }
        if let Some(rb) = &roll {
            // design 0038: `_roll`, `_roll_old_open`, `_expire`, after every other block's args
            for k in 0..3 {
                arg_pos[n_args] = (A_ROLL + k) as u8;
                n_args += 1;
            }
            if capacity.is_some() || financing.is_some() {
                return Err("`broker`: a futures roll block with capacity or financing is not supported".into());
            }
            if rb.per_contract && margin.is_none() {
                return Err("`broker`: per-contract margin in the roll block needs margin".into());
            }
            if tick.is_none() && rb.off != 0.0 {
                return Err(format!("`broker`: invalid roll costs (off-grid constants {} without a tick grid)", rb.off));
            }
        }
        if sizing.is_some() {
            // design 0036, phase 3: the size and the lot, after every other block's args
            for k in 0..2 {
                arg_pos[n_args] = (A_SIZING + k) as u8;
                n_args += 1;
            }
        }
        if trade {
            // design 0036, phase 4: the `trade` node
            arg_pos[n_args] = A_TRADE as u8;
            n_args += 1;
        }
        if let Some(s) = &scaling {
            // design 0036, phase 5: the legs' fractions and levels, last
            for k in 0..SCALING_ARGS {
                arg_pos[n_args] = (A_SCALING + k) as u8;
                n_args += 1;
            }
            if capacity.is_some() || margin.is_some() {
                return Err("`broker`: pyramiding or partial exits with capacity or margin are not supported (design \
                            0036, D16)".into());
            }
            let in_ticks = tick.is_none() && s.modes.contains(&3.0);
            let pins = p.get(13).map_or(false, |m| *m != 0.0) && !management.map_or(false, |m| m.be_stop);
            if in_ticks || (s.legs > 1 && (p.get(10) == Some(&0.0) || pins)) {
                return Err("`broker`: invalid scaling block (legs need a target and no breakeven that moves it, and a \
                            level in ticks a tick grid)".into());
            }
        }
        // what the bar's fills read (`engine_py.broker_fill_args`): the `trade` node's own args, in this order
        let mut fill_pos = [0u8; N_TRADE_ARGS_MAX];
        let mut n_fill = 0;
        for (on, first, count) in [(true, 0, 4), (true, A_ON_CLOSE, 1), (capacity.is_some(), A_CAPACITY, 3),
                                   (split, A_SPLIT, 1), (financing.is_some(), A_FINANCING, 3),
                                   (dividend, A_DIVIDEND, 1),
                                   (cost_series.as_ref().map_or(false, CostSeries::timetabled), A_SERIES + 4, 1),
                                   (account.is_some(), A_ACCOUNT, 1), (roll.is_some(), A_ROLL, 3)] {
            if on {
                for k in 0..count {
                    fill_pos[n_fill] = (first + k) as u8;
                    n_fill += 1;
                }
            }
        }
        if args.len() != n_args || p.len() != N_PARAMS {
            return Err(if no_blocks {
                format!("`broker` takes {N_ARGS} args and {N_PARAMS} params")
            } else if margin.is_none() && financing.is_none() && !split && !dividend {
                format!("a capacity `broker` takes {N_ARGS_CAPACITY} args and {N_PARAMS_CAPACITY} params")
            } else {
                format!("this `broker` takes {n_args} args and {N_PARAMS} params before its tick pair")
            });
        }
        let mode = |v: f64, hi: f64, what: &str| -> Result<f64, String> {
            if v >= 0.0 && v <= hi && v.fract() == 0.0 {
                Ok(v)
            } else {
                Err(format!("`broker`: invalid {what} {v}"))
            }
        };
        let policy = mode(p[0], 1.0, "policy")?;
        let level_mode = if tick.is_some() { 3.0 } else { 2.0 };
        let entry_type = mode(p[12], level_mode - 1.0, "entry type")?;
        let moc = mode(p[14], 1.0, "market-on-close flag")?;
        if policy != 0.0 && entry_type != 0.0 {
            // design 0016, §3.4: refused in every IR version
            return Err("`broker`: a reversing limit entry is not supported: use the 'ignore' policy, \
                        or a market entry".into());
        }
        let (stop_type, expire) = entry_orders.map_or((0.0, 0.0), |e| (e.stop_type, e.expire));
        if stop_type > level_mode - 1.0 {
            return Err(format!("`broker`: invalid stop type {stop_type}"));
        }
        if policy != 0.0 && stop_type != 0.0 {
            // design 0036, D1
            return Err("`broker`: a reversing stop entry is not supported: use the 'ignore' policy, \
                        or a market entry".into());
        }
        if tick.is_some() && !(p[5].abs() <= MAX_TICKS as f64 && p[5].fract() == 0.0) {
            return Err("`broker`: costs must be whole ticks within ±2^53".into());
        }
        let (fsum, off) = percent_costs.map_or((0.0, 0.0), |c| (c.fs + c.fh, c.a_s + c.a_h));
        let costbits = percent_costs.is_some() || cost_series.is_some();
        if tick.is_none() && percent_costs.map_or(false, |c| c.a_s != 0.0 || c.a_h != 0.0) {
            return Err("`broker`: off-grid constant costs need a tick grid".into());
        }
        let fill_bar = management.map_or(false, |m| m.fill_bar);
        if let Some(m) = &management {
            if m.act_mode > level_mode || m.off_mode > level_mode {
                return Err("`broker`: a trade-management level in ticks needs a tick grid".into());
            }
            if (m.trail && p[9] == 0.0) || (m.be_stop && p[13] == 0.0) {
                return Err("`broker`: a trail needs a stop mode and a breakeven that moves the stop a trigger mode"
                    .into());
            }
            if m.fill_bar && capacity.is_some() && policy != 0.0 {
                // design 0036, D6: a reversal, a capped stop of the new position and a market-on-close for its
                // rest would be three exits in one bar
                return Err("`broker`: fill-bar brackets with the 'reverse' policy are not supported with capacity"
                    .into());
            }
        }
        let mut all = [0usize; N_ARGS_MAX];
        all[..n_args].copy_from_slice(args);
        // design 0021, §3.5: a carried rest and a market-on-close are two exits even without reversals; design
        // 0022, D14: so are a reversal at the open and a liquidation of the new position intrabar; design 0036,
        // D6: and a reversal at the open and a fill-bar stop or target of the new position; design 0037, D13: and a
        // reversal at the open and an `account` or `flat_time` flatten of the new position
        // (design 0036, D15: a scaling broker has a slot more than its legs, so two at least)
        let two_exits = scaling.is_some() || (policy == 1.0 && moc == 1.0) || capacity.is_some() || (policy == 1.0 && margin.is_some())
            || (policy == 1.0 && fill_bar) || (policy == 1.0 && account.is_some());
        let mut out_pos = [0u8; N_OUT];
        let mut n_out = 0;
        for (on, first, count) in [(true, 0, if two_exits { N_OUT_TWO_EXITS } else { N_OUT_ONE_EXIT }),
                                   (capacity.is_some(), O_CAPACITY, 4), (margin.is_some(), O_MARGIN, 5),
                                   (financing.is_some(), O_FINANCING, 4), (entry_orders.is_some(), O_ENTRY_ORDERS, 3),
                                   (costbits, O_ADVERSE, if two_exits { 3 } else { 2 }),
                                   (costbits && capacity.is_some(), O_IMPACT, 3),
                                   (management.is_some(), O_MANAGEMENT, 2)] {
            if on {
                for k in 0..count {
                    out_pos[n_out] = (first + k) as u8;
                    n_out += 1;
                }
            }
        }
        if let Some(cs) = &cost_series {
            for (j, k) in cs.kinds.iter().enumerate() {
                if *k != 0.0 {
                    out_pos[n_out] = (O_COSTS + j) as u8;
                    n_out += 1;
                }
            }
            for k in 0..3 {
                out_pos[n_out] = (O_COST_COUNTS + k) as u8;
                n_out += 1;
            }
        }
        if account.is_some() {
            for k in 0..ACCOUNT_OUTPUTS {
                out_pos[n_out] = (O_ACCOUNT + k) as u8;
                n_out += 1;
            }
        }
        if roll.is_some() {
            for k in 0..4 {
                out_pos[n_out] = (O_ROLL + k) as u8;
                n_out += 1;
            }
        }
        if sizing.is_some() {
            for k in 0..4 {
                out_pos[n_out] = (O_SIZING + k) as u8;
                n_out += 1;
            }
        }
        if let Some(s) = &scaling {
            scaling::scaling_positions(s.legs, costbits, roll.is_some(), |k| {
                out_pos[n_out] = k as u8;
                n_out += 1;
            });
        }
        let in_place = out_pos[..n_out].iter().enumerate().all(|(j, &k)| usize::from(k) == j);
        let (i_l, i_s, m_l, m_s) = match &margin {
            Some(m) => (m.initial, m.initial_short, m.maintenance, m.maintenance_short),
            None => (NAN, NAN, NAN, NAN),
        };
        Ok(Broker {
            args: all,
            n_args,
            arg_pos,
            out: [NAN; N_OUT],
            packed: [NAN; N_OUT],
            out_pos,
            n_out,
            in_place,
            two_exits,
            exits: 0,
            moc: moc == 1.0,
            policy,
            size_mode: mode(p[1], 3.0, "size mode")?,
            size_value: p[2],
            pv: p[3],
            adv: p[5],
            comm: Commission { rate: p[6], unit: p[7], order: p[8] },
            stop_mode: mode(p[9], level_mode, "stop mode")?,
            target_mode: mode(p[10], level_mode, "target mode")?,
            frozen: p[11],
            entry_type,
            be_mode: mode(p[13], level_mode, "break-even mode")?,
            tick,
            capacity,
            split,
            ref_q: 1.0,
            dividend,
            div: 0.0,
            margin,
            financing,
            worst_fill,
            line: delay,
            entry_orders: entry_orders.is_some(),
            stop_type,
            expire,
            percent: percent_costs.is_some(),
            rest_funding,
            fsum,
            off,
            management: management.is_some(),
            mgmt: management.unwrap_or_default(),
            costbits,
            series: cost_series,
            latched: [NAN; 4],
            seen: [false; 4],
            ages: [0.0; 4],
            v_bar: [0.0; 4],
            v_close: [0.0; 4],
            v_fill: [0.0; 4],
            roll: roll.map(|r| RollBlock { costs_paid: account.as_ref().map_or(false, |a| a.realized), ..r }),
            acct: account,
            ev: Evaluation::default(),
            roll_cash: 0.0,
            rolls: 0.0,
            expired: false,
            last_c: NAN,
            fill_bar_roll: false,
            sizing: sizing.is_some(),
            size_series: sizing.map_or(false, |z| z.series),
            at_decision: sizing.map_or(false, |z| z.at_decision),
            pend_size: NAN,
            pend_lot: NAN,
            pend_qty: NAN,
            trade,
            scaling: scaling.is_some(),
            scale: scaling.unwrap_or(Scaling { legs: 1, ..Scaling::default() }),
            sc: ScaleState::default(),
            fill_pos,
            n_fill,
            carry: NOT_PRICED,
            t_bars: NAN,
            t_worst: NAN,
            r_unit: NAN,
            t_stop: NAN,
            t_target: NAN,
            t_pend: 0.0,
            t_reason: 0.0,
            cash: p[4],
            qty: 0.0,
            avg: NAN,
            entry_comm: 0.0,
            pend: 0.0,
            pend_limit: NAN,
            pend_exit: false,
            pend_stop: NAN,
            pend_target: NAN,
            stop: NAN,
            target: NAN,
            pinned: false,
            pend_trigger: NAN,
            age: 0.0,
            best: NAN,
            trail_on: false,
            trail_d: NAN,
            floor: NAN,
            exiting: false,
            i_l,
            i_s,
            m_l,
            points: (NAN, NAN),
            m_s,
            fin: 0.0,
            t_prev: NAN,
            g_skip: 0.0,
            cum_funding: 0.0,
            cum_borrow: 0.0,
            cum_carry: 0.0,
            u: 0.0,
            due: false,
            closed_slot: None,
            liquidated: false,
        })
    }

    /// Whether it rescales across splits (flag bit 1, design 0020 phase 3).
    #[inline]
    pub(crate) fn splits(&self) -> bool {
        self.split
    }

    /// Whether it is paid cash dividends (flag bit 4, design 0020 phase 4).
    #[inline]
    pub(crate) fn dividends(&self) -> bool {
        self.dividend
    }

    /// The node indices it reads, in the file's order: 11, then each set bit's.
    #[inline]
    pub(crate) fn args(&self) -> &[usize] {
        &self.args[..self.n_args.min(N_ARGS_MAX)]
    }

    /// Whether its step is split with a `trade` node (flag bit 15, design 0036 phase 4).
    #[inline]
    pub(crate) fn trade_state(&self) -> bool {
        self.trade
    }

    /// The `trade` node among its args.
    pub(crate) fn trade_arg(&self) -> Option<usize> {
        let k = self.arg_pos[..self.n_args].iter().position(|&p| usize::from(p) == A_TRADE)?;
        self.args.get(k).copied()
    }

    /// The nodes its bar's fills read, in the order its `trade` node has them.
    pub(crate) fn fill_args(&self) -> Vec<usize> {
        self.fill_pos[..self.n_fill].iter().filter_map(|p| {
            let k = self.arg_pos[..self.n_args].iter().position(|q| q == p)?;
            self.args.get(k).copied()
        }).collect()
    }

    /// Its output count: 15, or 18 with two exit slots (design 0016, D3), plus
    /// 4 with capacity (design 0021, §3.5), 5 with margin and 4 with financing
    /// (design 0022, §12).
    #[inline]
    pub(crate) fn n_out(&self) -> usize {
        self.n_out
    }

    /// The outputs of the last step, in the file's order (`n_out` of them).
    #[inline]
    pub(crate) fn outputs(&self) -> &[f64] {
        let n = self.n_out.min(N_OUT);
        if self.in_place { &self.out[..n] } else { &self.packed[..n] }
    }

    /// Refuse a two-exit broker in a file older than IR 10: no engine before
    /// design 0016 loaded one, so such a file can't have been written by Weir.
    /// A capacity broker needs IR 15 and one with margin or financing IR 16
    /// (the flag word's parser refuses them earlier, and this keeps a broker
    /// built otherwise honest).
    pub(crate) fn check_version(&self, version: u32) -> Result<(), String> {
        if self.scaling && version < SCALING_VERSION {
            return Err(format!("`broker`: a broker with scaling (design 0036, phase 5) needs IR {SCALING_VERSION} or \
                                later (this file is IR {version})"));
        }
        if self.trade && version < TRADE_VERSION {
            return Err(format!("`broker`: a broker with trade state (design 0036, phase 4) needs IR {TRADE_VERSION} \
                                or later (this file is IR {version})"));
        }
        if self.sizing && version < SIZING_VERSION {
            return Err(format!("`broker`: a broker with sizing (design 0036, phase 3) needs IR {SIZING_VERSION} or \
                                later (this file is IR {version})"));
        }
        if (self.worst_fill || self.line.is_some()) && version < STRESSED_VERSION {
            return Err(format!("`broker`: a broker with a delay or the worst fill (design 0026) needs IR \
                                {STRESSED_VERSION} or later (this file is IR {version})"));
        }
        if self.rest_funding && version < REST_FUNDING_VERSION {
            return Err(format!("`broker`: a broker that charges funding on a part-filled exit's rest (LUC-178) needs \
                                IR {REST_FUNDING_VERSION} or later (this file is IR {version})"));
        }
        if self.roll.is_some() && version < ROLL_VERSION {
            return Err(format!("`broker`: a broker that rolls futures (design 0038) needs IR {ROLL_VERSION} or later \
                                (this file is IR {version})"));
        }
        if self.acct.is_some() && version < ACCOUNT_RULES_VERSION {
            return Err(format!("`broker`: a broker with account rules (design 0037) needs IR {ACCOUNT_RULES_VERSION} \
                                or later (this file is IR {version})"));
        }
        if self.dividend && version < DIVIDEND_VERSION {
            return Err(format!("`broker`: a broker with cash dividends (design 0020) needs IR {DIVIDEND_VERSION} or \
                                later (this file is IR {version})"));
        }
        if self.split && version < SPLIT_VERSION {
            return Err(format!("`broker`: a broker with splits (design 0020) needs IR {SPLIT_VERSION} or later \
                                (this file is IR {version})"));
        }
        if self.management && version < MANAGEMENT_VERSION {
            return Err(format!("`broker`: a broker with trade management (design 0036, phase 2) needs IR \
                                {MANAGEMENT_VERSION} or later (this file is IR {version})"));
        }
        if self.series.is_some() && version < COST_SERIES_VERSION {
            return Err(format!("`broker`: a broker with cost series (design 0039) needs IR {COST_SERIES_VERSION} or \
                                later (this file is IR {version})"));
        }
        if self.percent && version < PERCENT_COSTS_VERSION {
            return Err(format!("`broker`: a broker with percent costs (design 0039) needs IR \
                                {PERCENT_COSTS_VERSION} or later (this file is IR {version})"));
        }
        if self.entry_orders && version < ENTRY_ORDERS_VERSION {
            return Err(format!("`broker`: a broker with entry orders (design 0036) needs IR \
                                {ENTRY_ORDERS_VERSION} or later (this file is IR {version})"));
        }
        if (self.margin.is_some() || self.financing.is_some()) && version < MARGIN_VERSION {
            return Err(format!("`broker`: a broker with margin or financing (design 0022) needs IR \
                                {MARGIN_VERSION} or later (this file is IR {version})"));
        }
        if self.capacity.is_some() && version < CAPACITY_VERSION {
            return Err(format!("`broker`: a capacity broker (design 0021) needs IR {CAPACITY_VERSION} or later \
                                (this file is IR {version})"));
        }
        if self.two_exits && version < TWO_EXITS_VERSION {
            return Err(format!("`broker`: a reversing broker with a market-on-close argument (two exits per \
                                bar) needs IR {TWO_EXITS_VERSION} or later (this file is IR {version})"));
        }
        Ok(())
    }

    // --- design 0020, phase 3: a split (§6.3) ------------------------------------------

    /// A level held as a price (a tick count on a grid) in the shares after a split of `q`: `x / q`, and on a grid
    /// back on it by direction (`up` for a level reached by a rise), with 0002 D7's snap.
    fn split_level(&self, x: f64, q: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if x.is_nan() || self.tick.is_none() {
            return x / q;
        }
        if planted(Bug::SplitRoundsNearest) {
            return self.tick.as_ref().map_or(x / q, |t| t.price_to_ticks(self.price(x) / q, overflow, row));
        }
        self.round_level(self.price(x) / q, up, overflow, row)
    }

    /// A pending stop or target (the rules' raw argument) after a split: an absolute price (mode 1) divided by
    /// `q`, a tick count (mode 3) divided and re-rounded by direction, a `from_entry` ratio (mode 2) unchanged.
    #[allow(clippy::too_many_arguments)]
    fn split_arg(&self, v: f64, mode: f64, q: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if mode == 1.0 {
            v / q
        } else if mode == 3.0 {
            self.split_level(v, q, up, overflow, row)
        } else {
            v
        }
    }

    /// The bar's split, `q` new shares per old (not 1), before anything else on the row (design 0020, §6.3): the
    /// quantity is multiplied by `q` and every price-valued field divided by it; cash, the entry's commission and
    /// so equity don't change (`engine_py.Broker._split`, operation for operation).
    fn split(&mut self, q: f64, overflow: &mut Overflow, row: usize) {
        self.qty = if planted(Bug::SplitDividesQuantity) { self.qty / q } else { self.qty * q };
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let levels = !planted(Bug::SplitKeepsLevels);
        if self.qty != 0.0 {
            self.avg /= q;
            if levels {
                self.stop = self.split_level(self.stop, q, stop_up(side), overflow, row);
                self.target = self.split_level(self.target, q, target_up(side), overflow, row);
            }
            self.best = self.split_level(self.best, q, stop_up(side), overflow, row);
            self.floor = self.split_level(self.floor, q, stop_up(side), overflow, row);
            if self.mgmt.trail {
                self.trail_d = self.split_arg(self.trail_d, self.stop_mode, q, true, overflow, row);
            }
            if self.trade {
                // design 0036, phase 4: the trade's prices, rounded as the stop and target
                self.t_worst = self.split_level(self.t_worst, q, stop_up(side), overflow, row);
                self.r_unit /= q;
                self.t_stop = self.split_level(self.t_stop, q, stop_up(side), overflow, row);
                self.t_target = self.split_level(self.t_target, q, target_up(side), overflow, row);
            }
        }
        let ps = if self.pend != 0.0 { self.pend } else if self.qty != 0.0 { side } else { 1.0 };
        if !planted(Bug::SplitKeepsPending) {
            let up = if self.mgmt.trail { true } else { stop_up(ps) };
            let stop_mode = if planted(Bug::SplitDividesRatios) && self.stop_mode == 2.0 { 1.0 } else { self.stop_mode };
            self.pend_stop = self.split_arg(self.pend_stop, stop_mode, q, up, overflow, row);
            self.pend_target = self.split_arg(self.pend_target, self.target_mode, q, target_up(ps), overflow, row);
            // a stop-limit's limit takes its stop's rounding, as at a roll (`rescale`): never on its stop's wrong side
            let stop_limit = !self.pend_trigger.is_nan() && !self.pend_limit.is_nan();
            let up = if stop_limit { target_up(ps) } else { stop_up(ps) };
            self.pend_limit = self.split_level(self.pend_limit, q, up, overflow, row);
            self.pend_trigger = self.split_level(self.pend_trigger, q, target_up(ps), overflow, row);
            if self.sizing {
                // design 0036, phase 3: a quantity read or decided before the split is in the old shares
                if self.size_series && self.size_mode == 0.0 {
                    self.pend_size *= q;
                }
                self.pend_qty = lot_units(self.pend_qty * q, self.pend_lot);
            }
        }
        if self.scaling {
            self.split_scaling(q, side, ps, overflow, row);
        }
        for j in 0..2 {
            // design 0039: a latched slippage or half spread is per unit (a price, or ticks rounded up)
            let kind = self.series.as_ref().map_or(0.0, |cs| cs.kinds[j]);
            if kind == KIND_SERIES {
                self.latched[j] /= q;
            } else if kind == KIND_TICKS {
                self.latched[j] = self.split_level(self.latched[j], q, true, overflow, row);
            }
        }
        self.g_skip /= q; // design 0022: funding per unit, carried from skipped bars
        self.ref_q *= q;
        if let Some(mut line) = self.line.take() {
            if !planted(Bug::SplitKeepsDelayed) {
                self.split_line(&mut line, q, overflow, row);
            }
            self.line = Some(line);
        }
    }

    // --- design 0026: the delay (§3.2) and the worst fill (§3.3) ---------------------------

    /// The delay's waiting rows across a split, in the order their turns come. A row's levels are its own entry's (not
    /// one the policy will ignore), else those of the position held when its turn comes, as far as the orders ahead of
    /// it say: a market entry placed or waiting ahead (nor one ignored), else the position unless an exit is, else a
    /// resting entry, which fills only once flat. Mirrors `Broker._split_line`.
    fn split_line(&self, line: &mut DelayLine, q: f64, overflow: &mut Overflow, row: usize) {
        let sign = |x: f64| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }; // 0 for a NaN too
        let resting = self.entry_type != 0.0 || self.stop_type != 0.0;
        let mut rest = if self.rests() { self.pend } else { 0.0 };
        let mut held = if self.pend != 0.0 && rest == 0.0 {
            self.pend
        } else if self.pend_exit {
            0.0
        } else {
            sign(self.qty)
        };
        let at = line.at.min(line.rows.len());
        let (later, next) = line.rows.split_at_mut(at);
        for v in next.iter_mut().chain(later) {
            let own = sign(v[0]);
            let taken = own != 0.0 && (resting || held == 0.0 || self.policy == 1.0);
            let first = if taken { own } else { held };
            let side = [first, rest].into_iter().find(|s| *s != 0.0).unwrap_or(1.0);
            // frozen levels are read with an entry only: this one's, should the position close before its turn
            let bracket = if self.frozen != 0.0 && own != 0.0 { own } else { side };
            self.split_row(v, q, side, bracket, overflow, row);
            if taken && !resting && held != own {
                held = own;
                continue;
            }
            if own != 0.0 && resting {
                rest = own;
            }
            if !v[1].is_nan() && v[1] != 0.0 {
                held = 0.0;
            }
        }
    }

    /// A waiting row of the delay across a split (design 0020, §6.3): its prices as `split` rescales the pending ones,
    /// for a trade on `own` (its stop and target for one on `bracket`). Mirrors `Broker._split_row`.
    fn split_row(&self, v: &mut [f64; N_ORDER_ARGS], q: f64, own: f64, bracket: f64, overflow: &mut Overflow,
                 row: usize) {
        let (su, tu) = (stop_up(own), target_up(own));
        // the entry's own levels count their modes 1 (a price) and 2 (ticks)
        let resting = |kind: f64| if kind == 2.0 { 3.0 } else { kind };
        v[2] = self.split_arg(v[2], self.stop_mode, q, self.mgmt.trail || stop_up(bracket), overflow, row);
        v[3] = self.split_arg(v[3], self.target_mode, q, target_up(bracket), overflow, row);
        // a stop-limit's limit takes its stop's rounding, as the pending one's (`split`)
        let stop_limit = self.stop_type != 0.0 && self.entry_type != 0.0;
        let behind = stop_limit && self.crossed(own, v[6], v[4]);
        v[4] = self.split_arg(v[4], resting(self.entry_type), q, if stop_limit { tu } else { su }, overflow, row);
        v[5] = self.split_arg(v[5], self.be_mode, q, if self.mgmt.be_stop { tu } else { su }, overflow, row);
        if self.entry_orders {
            v[6] = self.split_arg(v[6], resting(self.stop_type), q, tu, overflow, row);
            if stop_limit && !behind && self.crossed(own, v[6], v[4]) {
                // only the stop's rounding did that
                v[4] = if self.entry_type == 1.0 { self.price(v[6]) } else { v[6] };
            }
        }
        if self.management {
            v[8] = self.split_arg(v[8], self.mgmt.act_mode, q, tu, overflow, row);
            v[9] = self.split_arg(v[9], self.mgmt.off_mode, q, false, overflow, row); // the floor rounds as a stop does
        }
    }

    /// Whether a stop-limit's limit is on the wrong side of its stop, as `place_rest` compares them (prices). Mirrors
    /// `Broker._crossed`.
    fn crossed(&self, side: f64, stop_in: f64, limit_in: f64) -> bool {
        let s_px = if self.stop_type == 2.0 { self.price(stop_in) } else { stop_in };
        let l_px = if self.entry_type == 2.0 { self.price(limit_in) } else { limit_in };
        if side > 0.0 { l_px < s_px } else { l_px > s_px }
    }

    /// The price before costs of a fill at the open or at a stop (`side`: +1 a buy): the bar's high for a buy and its
    /// low for a sell with the worst fill, else `raw`. Mirrors `Broker._worst`.
    #[inline]
    fn worst(&self, side: f64, raw: f64, h: f64, l: f64) -> f64 {
        if !self.worst_fill {
            raw
        } else if side > 0.0 {
            h
        } else {
            l
        }
    }

    /// `worst` for a resting entry filled at `raw`, after `rest_fill`: a stop's; a limit's price stays (a stop-limit its
    /// gap triggered is one), and a stop-limit's is never past its limit. Mirrors `Broker._worst_rest`.
    fn worst_rest(&self, side: f64, raw: f64, h: f64, l: f64) -> f64 {
        if !self.worst_fill || self.pend_trigger.is_nan() {
            return raw;
        }
        let (px, lim) = (self.worst(side, raw, h, l), self.pend_limit);
        if if side > 0.0 { px > lim } else { px < lim } { lim } else { px }
    }

    /// `worst` for a bracket filled at `fill` for `why`: a stop's; a target and a liquidation keep theirs.
    #[inline]
    fn worst_bracket(&self, side: f64, fill: f64, why: f64, h: f64, l: f64) -> f64 {
        if why == STOP || (planted(Bug::WorstFillOnTarget) && why == TARGET) { self.worst(-side, fill, h, l) } else { fill }
    }

    /// The bar's cash dividend, `d` per share now trading (not 0), after its split and before anything else on the row
    /// (design 0020, phase 4): `d` times the position, credited on a long and debited on a short. Levels are not
    /// moved (`engine_py.Broker._pay_dividend`, operation for operation).
    fn pay_dividend(&mut self, d: f64) {
        if self.qty == 0.0 {
            return;
        }
        let qty = if planted(Bug::DividendCreditsShorts) { self.qty.abs() } else { self.qty };
        let money = (qty * self.pv) * d;
        if planted(Bug::DividendMovesLevels) {
            self.stop -= d;
            self.target -= d;
        }
        self.cash += money;
        if !planted(Bug::DividendNotInTrade) {
            self.div += money;
        }
    }

    // --- design 0038: a futures roll (§4.1) ---------------------------------------------

    /// A level held as a price (a tick count on a grid) in the new contract: `x * r`, and on a grid back on it by
    /// direction (`up` for a level reached by a rise), with 0002 D7's snap.
    fn roll_level(&self, x: f64, r: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if x.is_nan() || self.tick.is_none() {
            return x * r;
        }
        self.round_level(self.price(x) * r, up, overflow, row)
    }

    /// A pending stop or target after a roll: an absolute price (mode 1) times `r`, a tick count (mode 3)
    /// rescaled and re-rounded by direction, a `from_entry` ratio (mode 2) unchanged.
    fn roll_arg(&self, v: f64, mode: f64, r: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if mode == 1.0 {
            v * r
        } else if mode == 3.0 {
            self.roll_level(v, r, up, overflow, row)
        } else {
            v
        }
    }

    /// §4.1 step 2: every price-valued field times `r`, levels re-rounded by direction on a grid
    /// (`engine_py.Broker._rescale`, operation for operation).
    fn rescale(&mut self, r: f64, held: bool, overflow: &mut Overflow, row: usize) {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        if held {
            self.avg *= r;
            self.stop = self.roll_level(self.stop, r, stop_up(side), overflow, row);
            self.target = self.roll_level(self.target, r, target_up(side), overflow, row);
            self.best = self.roll_level(self.best, r, stop_up(side), overflow, row);
            self.floor = self.roll_level(self.floor, r, stop_up(side), overflow, row);
            if self.trade {
                // design 0036, phase 4
                self.t_worst = self.roll_level(self.t_worst, r, stop_up(side), overflow, row);
                self.r_unit *= r;
                self.t_stop = self.roll_level(self.t_stop, r, stop_up(side), overflow, row);
                self.t_target = self.roll_level(self.t_target, r, target_up(side), overflow, row);
            }
        }
        let ps = if self.pend != 0.0 { self.pend } else if self.qty != 0.0 { side } else { 1.0 };
        if !self.mgmt.trail {
            self.pend_stop = self.roll_arg(self.pend_stop, self.stop_mode, r, stop_up(ps), overflow, row);
        }
        self.pend_target = self.roll_arg(self.pend_target, self.target_mode, r, target_up(ps), overflow, row);
        let stop_limit = !self.pend_trigger.is_nan() && !self.pend_limit.is_nan();
        let up = if stop_limit { target_up(ps) } else { stop_up(ps) };
        self.pend_limit = self.roll_level(self.pend_limit, r, up, overflow, row);
        self.pend_trigger = self.roll_level(self.pend_trigger, r, target_up(ps), overflow, row);
        self.roll_scaling(r, held, side, ps, overflow, row);
    }

    /// The adverse move per unit of a roll leg at `raw` under `roll_costs` (in ticks on a grid): design 0039's
    /// percent costs with the roll's own constants (`engine_py.percent_adverse`).
    fn rc_adverse(&self, rb: &RollBlock, raw: f64, overflow: &mut Overflow, row: usize) -> f64 {
        let r = self.price(raw).abs();
        match &self.tick {
            None => rb.adv + r * rb.fsum,
            Some(tick) => {
                let x = (rb.off + r * rb.fsum) + 0.0;
                let n = if x > 0.0 { tick.level_to_ticks(x, true, overflow, row) } else { 0.0 };
                if n.is_nan() {
                    return NAN;
                }
                overflow.checked(ticks(rb.adv) + ticks(n), row)
            }
        }
    }

    /// The money `|q|` units pay for an adverse move of `a` per unit (ticks on a grid).
    fn adv_money(&self, q: f64, a: f64) -> f64 {
        let weight = q.abs() * self.pv;
        match &self.tick {
            None => weight * a,
            Some(tick) => tick.money_move(weight, ticks(a)),
        }
    }

    /// §4.1 steps 1 to 3: the old contract closed at its open, the levels rescaled, the same count bought (sold) at
    /// the new open. Returns false (nothing traded) when a ticked fill overflows.
    fn roll_legs(&mut self, rb: &RollBlock, r: f64, old_open: f64, o: f64, overflow: &mut Overflow, row: usize) -> bool {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let q = self.qty;
        let (a_old, a_new) = if rb.spread {
            (0.0, self.rc_adverse(rb, o, overflow, row))
        } else if rb.given {
            (self.rc_adverse(rb, old_open, overflow, row), self.rc_adverse(rb, o, overflow, row))
        } else {
            (self.adverse(old_open, 0.0, overflow, row), self.adverse(o, 0.0, overflow, row))
        };
        let f_old = self.fill_price(old_open, -side * a_old, overflow, row);
        let f_new = self.fill_price(o, side * a_new, overflow, row);
        if self.tick.is_some() && (f_old.is_nan() || f_new.is_nan()) {
            return false;
        }
        let (c_old, c_new) = if rb.spread {
            (0.0, rb.comm.on(q, self.pv, self.price(f_new)))
        } else if rb.given {
            (rb.comm.on(q, self.pv, self.price(f_old)), rb.comm.on(q, self.pv, self.price(f_new)))
        } else {
            (self.comm(q, f_old), self.comm(q, f_new))
        };
        let before = self.cash;
        self.cash += self.money_move(q, f_old) - c_old; // the old leg's P&L, realised
        self.rescale(r, true, overflow, row);
        self.cash -= self.money_move(q, f_new); // u * pv * (avg * r - f)
        self.cash -= c_new;
        let mut moved = self.cash - before;
        let cost = (c_old + c_new) + (self.adv_money(q, a_old) + self.adv_money(q, a_new));
        if rb.costs_paid {
            moved += cost;
            self.entry_comm += cost;
        }
        self.roll_cash += moved;
        self.rolls += 1.0;
        self.out[O_ROLL] = f_old;
        self.out[O_ROLL + 1] = f_new;
        self.out[scaling::O_ROLL_QTY] = q; // read only by a scaling broker
        self.out[O_ROLL + 2] = cost;
        if self.acct.is_some() {
            self.acct_filled();
        }
        true
    }

    /// §4.1 on a roll's fill bar, at the open (`engine_py.Broker._roll_open`).
    fn roll_open(&mut self, r: f64, old_open: f64, o: f64, overflow: &mut Overflow, row: usize) {
        let Some(rb) = self.roll else { return };
        let no_factor = r.is_nan();
        let r = if no_factor { 1.0 } else { r };
        if self.qty != 0.0 && old_open.is_nan() && !self.last_c.is_nan() {
            let c = self.last_c;
            self.close(c, EXPIRY, NAN, false, overflow, row); // nothing to roll from: the old contract's last close
        }
        let mut roll = false;
        if self.qty != 0.0 && !old_open.is_nan() && self.part_pending() {
            // design 0036, phase 5: a part closes at the old contract's open; the rest rolls
            self.pend_exit = false;
            self.exit_part(old_open, overflow, row);
        }
        if self.qty != 0.0 && !old_open.is_nan() {
            let replaced = self.pend_exit || (self.pend != 0.0 && !self.rests() && !self.adds());
            if !replaced && self.scaling {
                roll = !self.scaled_gap(old_open, overflow, row);
            } else if !replaced {
                let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
                let (stop, is_liq) = if self.margin.is_some() { self.with_level(side, self.stop) } else { (self.stop, false) };
                match tv_exit_fill(side, old_open, old_open, old_open, stop, self.target, self.tick.is_some()) {
                    Some((fill, why)) => {
                        // step 0: the old contract gapped through a level
                        if why == STOP && is_liq {
                            self.liquidate(fill, NAN, overflow, row);
                        } else {
                            self.close(fill, why, NAN, false, overflow, row);
                        }
                        if self.acct.is_some() {
                            self.post_fill(fill);
                        }
                    }
                    None => roll = true,
                }
            }
        }
        self.roll_rates(&rb, if no_factor { self.no_factor_ratio(o) } else { r });
        if roll && self.roll_legs(&rb, r, old_open, o, overflow, row) {
            self.expired = false;
            if self.acct.is_some() {
                self.roll_check(o, overflow, row); // D10: the roll is indivisible; its costs count after both legs
            }
            return;
        }
        self.rescale(r, false, overflow, row);
        self.expired = false;
    }

    /// What a roll with no factor divides per-contract rates by (LUC-175): where a price is below 0, the size of the
    /// new contract's open `o` over the old one's last close, else 1, as when either is 0 or missing.
    fn no_factor_ratio(&self, o: f64) -> f64 {
        let c = self.last_c;
        if o.is_nan() || c.is_nan() || o == 0.0 || c == 0.0 || !(o < 0.0 || c < 0.0) {
            return 1.0;
        }
        (o / c).abs()
    }

    /// Per-contract margin (D7, §4.3): from the new contract's open on, the rates read at the decision close are
    /// divided by `r`, so they give the stated dollars on the new contract until the next close reads its own.
    fn roll_rates(&mut self, rb: &RollBlock, r: f64) {
        if self.margin.is_some() && rb.per_contract && r != 1.0 {
            if self.m_l < 0.0 {
                return; // the dollars themselves (`rates`, LUC-177), the same on any contract
            }
            self.i_l /= r;
            self.m_l /= r;
            self.i_s /= r;
            self.m_s /= r;
        }
    }

    /// §3.3 / W0967: a position closed at this open (reason `expiry`), and no entry until the chain holds the next
    /// contract: a market entry waiting for this open is dropped, a resting one stays.
    fn expire_open(&mut self, o: f64, overflow: &mut Overflow, row: usize) {
        if self.qty != 0.0 {
            self.pend_exit = false;
            if self.close(o, EXPIRY, NAN, false, overflow, row) && self.acct.is_some() {
                self.post_fill(o);
            }
        }
        self.expired = true;
        if self.pend != 0.0 && !self.rests() {
            self.pend = 0.0;
        }
    }

    /// A row without full prices on a roll or expiry bar (`engine_py.Broker._roll_skipped`): the contract changes
    /// all the same.
    fn roll_skipped(&mut self, roll_r: f64, old_open: f64, o: f64, expire: bool, overflow: &mut Overflow, row: usize) {
        if expire {
            if self.qty != 0.0 && !self.last_c.is_nan() {
                self.pend_exit = false;
                let c = self.last_c;
                self.close(c, EXPIRY, NAN, false, overflow, row);
            }
            self.expired = true;
            if self.pend != 0.0 && !self.rests() {
                self.pend = 0.0;
            }
        } else if self.fill_bar_roll {
            if !o.is_nan() {
                let mut acct = self.acct.take();
                self.roll_open(roll_r, old_open, o, overflow, row);
                if self.qty != 0.0 && !old_open.is_nan()
                    && (self.pend_exit || (self.pend != 0.0 && !self.rests() && !self.adds())) {
                    // a pending exit or reversal replaced the roll (§4.1): the old contract closes at its open here
                    let reverse = self.pend != 0.0 && !self.rests();
                    self.pend_exit = false;
                    if self.close(old_open, if reverse { REVERSE } else { EXIT }, NAN, false, overflow, row) && reverse
                        && self.qty == 0.0 && !self.expired {
                        let (side, e) = (self.pend, self.cash);
                        // the entry's own account rules (the contract limit, the day's trades) need no price of this
                        // row but its open; the checks of the equity wait for the next row with prices
                        // (not `min_days`: the row's day only starts on the next row with prices)
                        self.acct = acct.take();
                        let days = self.trading_days();
                        self.open(side, o, NAN, e, overflow, row);
                        self.set_trading_days(days);
                        self.opened_today();
                        self.account_outputs(NAN);
                    }
                }
                if acct.is_some() {
                    self.acct = acct;
                }
            } else {
                self.rescale(if roll_r.is_nan() { 1.0 } else { roll_r }, false, overflow, row);
                self.expired = false;
            }
        }
        self.out[0] = self.qty;
        self.out[1] = self.avg;
        self.out[2] = self.cash;
        if self.exits > 0 && self.qty == 0.0 {
            self.out[3] = self.cash; // closed here: no later row may count the exit
        }
        self.out[8] = self.pend;
        self.out[10] = self.stop;
        self.out[11] = self.target;
        self.out[13] = self.pend_limit;
        if self.fill_bar_roll || expire {
            // the levels in force from here on, the new contract's, or none once closed at an expiry: liq_price,
            // entry_stop, best_price, stop_floor, rule_level
            if self.margin.is_some() {
                self.out[O_LIQ] = self.liq_shown(NAN);
            }
            self.out[O_ENTRY_ORDERS] = self.pend_trigger;
            self.out[O_MANAGEMENT] = self.best;
            self.out[O_MANAGEMENT + 1] = self.floor;
            if self.acct.is_some() {
                self.out[O_RULE_LEVEL] = self.rule_level();
            }
        }
    }

    /// The average price as a level (a breakeven floor, a target pinned at the entry): itself, but on a tick grid
    /// after a split, where it is a fraction of a tick (design 0020), back on the grid by direction.
    fn avg_level(&self, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if self.tick.is_some() && (self.scaling || fractional(self.avg)) {
            return self.round_level(self.avg_price(), up, overflow, row);
        }
        self.avg
    }

    #[inline]
    fn price(&self, px: f64) -> f64 {
        match &self.tick {
            Some(tick) if fractional(px) => tick.count_to_price(px), // design 0020: an average after a split
            Some(tick) if !px.is_nan() => tick.ticks_to_price(ticks(px)),
            _ => px,
        }
    }

    /// A float level to ticks: `up` for a level reached by a rise (a buy
    /// stop, a sell limit), else down (`TickScale::level_to_ticks`).
    #[inline]
    fn round_level(&self, px: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        self.tick.as_ref().map_or(px, |tick| tick.level_to_ticks(px, up, overflow, row))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn level(&self, mode: f64, v: f64, side: f64, px: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if mode == 3.0 {
            v
        } else if mode == 1.0 {
            self.round_level(v, up, overflow, row)
        } else if mode == 2.0 {
            let p = self.price(px);
            // LUC-175's rule for `from_entry`: a fraction of the fill price's size, so below 0 the sign turns
            self.round_level(p * if p < 0.0 { 1.0 - side * v } else { 1.0 + side * v }, up, overflow, row)
        } else {
            NAN
        }
    }

    /// `level` for the position held, at its average.
    fn level_avg(&self, mode: f64, v: f64, side: f64, up: bool, overflow: &mut Overflow, row: usize) -> f64 {
        if self.scaling && mode == 2.0 {
            let p = self.avg;
            return self.round_level(p * if p < 0.0 { 1.0 - side * v } else { 1.0 + side * v }, up, overflow, row);
        }
        self.level(mode, v, side, self.avg, up, overflow, row)
    }

    // --- design 0036, phase 2: the trail's and the breakeven floor's levels ---------------

    /// A trailing stop `d` behind `best` (D7), on the grid the way a stop rounds: `d` a float price (stop mode 1),
    /// `from_entry`'s fraction of `refp`, the fill price or average as a price (mode 2), or whole ticks (mode 3). A distance
    /// that is NaN, negative or infinite gives no level. Mirrors `Broker._trail_level`.
    #[allow(clippy::too_many_arguments)]
    fn trail_level(&self, best: f64, d: f64, side: f64, refp: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if !(0.0..f64::INFINITY).contains(&d) || best.is_nan() {
            return NAN;
        }
        if self.stop_mode == 3.0 {
            return overflow.checked(ticks(best) - ticks(side * d), row);
        }
        let dist = if self.stop_mode == 1.0 { d } else { refp.abs() * d };
        self.round_level(self.price(best) - side * dist, stop_up(side), overflow, row)
    }

    /// The stop a position filled at `px` (`raw` before costs) starts with, from the decision's value `v`: a
    /// trail's level behind `raw`, the fill point where its best price starts (none while it waits for its
    /// activation level), else the bracket's, priced from `px`. Mirrors `Broker._entry_stop`.
    #[allow(clippy::too_many_arguments)]
    fn entry_stop(&self, v: f64, side: f64, px: f64, raw: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if self.mgmt.trail {
            if self.mgmt.act_mode == 0.0 { self.trail_level(raw, v, side, self.price(px), overflow, row) } else { NAN }
        } else {
            self.level(self.stop_mode, v, side, px, stop_up(side), overflow, row)
        }
    }

    /// The breakeven floor (D8): the entry price, plus `off` in the trade's favour (a float price, a fraction of
    /// the average, or whole ticks), on the grid the way a stop rounds. Mirrors `Broker._floor_level`.
    fn floor_level(&self, off: f64, side: f64, overflow: &mut Overflow, row: usize) -> f64 {
        let m = self.mgmt.off_mode;
        if m == 0.0 {
            self.avg_level(stop_up(side), overflow, row)
        } else if m == 3.0 {
            if off.abs() < f64::INFINITY {
                let base = self.avg_level(stop_up(side), overflow, row);
                overflow.checked(ticks(base) + ticks(side * off), row)
            } else {
                NAN
            }
        } else if m == 2.0 {
            self.level_avg(2.0, off, side, stop_up(side), overflow, row)
        } else {
            self.round_level(self.avg_price() + side * off, stop_up(side), overflow, row)
        }
    }

    /// The stop after this close's ratchet (D7): the trail's level from `best` with distance `d`, never looser
    /// than the stop in force; the stop unchanged while the trail waits for its activation level.
    fn trailed(&self, side: f64, d: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if !self.trail_on {
            return self.stop;
        }
        let level = self.trail_level(self.best, d, side, self.avg_price(), overflow, row);
        if planted(Bug::TrailLoosens) && !level.is_nan() {
            return level;
        }
        tighter(side, self.stop, level)
    }

    /// Design 0036, D6 (§3.4): the brackets of the position just filled, on the path after its fill (from `start`
    /// on segment `seg`); with margin, design 0022's rule wins where it liquidates on an extreme from before the
    /// fill. Returns the position held across the bar. Mirrors `Broker._fill_bar_exits`.
    #[allow(clippy::too_many_arguments)]
    fn fill_bar_exits(&mut self, path: &[f64; 4], seg: usize, start: f64, h: f64, l: f64, w_open: f64, w_bar: f64,
                      mut u_open: f64, overflow: &mut Overflow, row: usize) -> f64 {
        let Some((fill, why, at)) = self.fill_bar_decide(path, seg, start, h, l) else {
            return u_open;
        };
        let at_open = start == path[0] && fill == path[0];
        let w = if at_open { w_open } else { w_bar };
        if why == LIQUIDATION {
            self.liquidate(fill, w, overflow, row);
        } else {
            self.close(self.worst_bracket(self.qty, fill, why, h, l), why, w, false, overflow, row);
        }
        if at_open {
            u_open = self.held_after_open();
        }
        if self.margin.is_some() && self.capacity.is_some() && self.qty != 0.0 {
            // the cap cut it
            u_open = self.liquidate_rest(path, at.saturating_sub(1).max(seg), fill, at_open, h, w_open, w_bar, u_open,
                                         overflow, row);
        }
        u_open
    }

    /// What is left of a position whose stop or target the volume cap cut (or filled nothing of) keeps its
    /// liquidation level (design 0022, §3.6 and §13): checked on the rest of the bar's path, from that exit's price
    /// before costs `start` on segment `seg`, and liquidated whole there, never capped, in the bar's second exit
    /// slot. `at_open`: that exit filled at the open (a price equal to the open's can also be reached later). Returns
    /// the position held across the bar (0 when it is liquidated at the open). Mirrors
    /// `Broker._liquidate_rest`.
    #[allow(clippy::too_many_arguments)]
    fn liquidate_rest(&mut self, path: &[f64; 4], seg: usize, start: f64, at_open: bool, h: f64, w_open: f64,
                      w_bar: f64, u_open: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if planted(Bug::LiquidationOnClose) {
            return u_open;
        }
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let (liq, _) = self.with_level(side, NAN);
        let Some((fill, _)) = path_exit(side, path, seg, start, liq, NAN, if path[1] == h { 1 } else { 2 }) else {
            return u_open;
        };
        let at_open = at_open && fill == start;
        self.liquidate(fill, if at_open { w_open } else { w_bar }, overflow, row);
        if at_open { 0.0 } else { u_open }
    }

    /// The position held across the bar after a stop, target or liquidation filled at its open (design 0022, D10):
    /// what is left, since capacity can cut the fill (LUC-178). Mirrors `Broker._held_after_open`.
    #[inline]
    fn held_after_open(&self) -> f64 {
        if self.rest_funding { self.qty } else { 0.0 }
    }

    /// `fill_bar_exits`' choice, `(fill, reason, k)`, without filling it (`k` as `path_exit_at` gives it). Mirrors
    /// `Broker._fill_bar_decide`.
    fn fill_bar_decide(&self, path: &[f64; 4], seg: usize, start: f64, h: f64, l: f64) -> Option<(f64, f64, usize)> {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let ticked = self.tick.is_some();
        let hi = if path[1] == h { 1 } else { 2 }; // where the bar's high is on the path
        let (mut stop, mut is_liq) = (self.stop, false);
        if self.margin.is_some() {
            (stop, is_liq) = self.with_level(side, self.stop);
            let liq = self.liq_check();
            if !liq.is_nan() {
                if let Some((f0, _)) = tv_exit_fill(side, start, h, l, liq, NAN, ticked) {
                    if path_exit(side, path, seg, start, liq, NAN, hi).is_none() {
                        // only an extreme from before the fill reached it: design 0022's rule wins
                        return Some((f0, LIQUIDATION, 0));
                    }
                }
            }
        }
        let walk = if self.worst_fill { worst_exit_at } else { path_exit_at };
        walk(side, path, seg, start, stop, self.target, hi)
            .map(|(fill, why, k)| (fill, if why == STOP && is_liq { LIQUIDATION } else { why }, k))
    }

    #[inline]
    fn fill_price(&self, raw: f64, offset: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if self.tick.is_some() && offset.is_nan() {
            return NAN; // a cost beyond ±2^53 ticks (design 0039, already counted): no fill
        }
        fill_price(raw, offset, self.tick.is_some(), overflow, row)
    }

    /// Design 0039, §3.2: the adverse move per unit of a fill at `raw` (its price before costs, D2). `adv`
    /// without percent costs (impact is then added apart). With them, off a grid `adv + |raw| * fsum`; on a
    /// grid the float part `(A_s + A_h) + |price(raw)| * fsum`, plus 0021's impact before rounding (`imp`),
    /// rounded up once to whole ticks after 0002's snap and added to `adv`'s whole ticks, checked against
    /// ±2^53 (NaN beyond).
    #[inline]
    fn adverse(&self, raw: f64, imp: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if !self.costbits {
            return self.adv;
        }
        // design 0039, phase 2: `k * (S + H)` and `(fs_c + fh_c) + k * (fs_s + fh_s)` (§3.2); 0 and `fsum` without
        // cost series, which are then left out so a program without them keeps its bits
        let (ser, fsum) = match &self.series {
            Some(cs) => {
                let [s, h, fs, fh] = self.v_fill;
                let k = if planted(Bug::ScaleOnConstants) { 1.0 } else { cs.scale };
                let fsum = if planted(Bug::ScaleOnConstants) { cs.scale * self.fsum + (fs + fh) } else { self.fsum + k * (fs + fh) };
                (Some(k * (s + h)), fsum)
            }
            None => (None, self.fsum),
        };
        // the price a percent is of: |price(raw)| (planted bugs: the signed price, the price after the constant)
        let of = |r: f64| {
            if planted(Bug::PercentOfSignedPrice) {
                r
            } else if planted(Bug::PercentAfterCosts) {
                (r + self.adv).abs()
            } else {
                r.abs()
            }
        };
        match &self.tick {
            None => match ser {
                Some(ser) => (self.adv + ser) + of(raw) * fsum,
                None => self.adv + of(raw) * fsum,
            },
            Some(tick) => {
                let x = match ser {
                    Some(ser) => (self.off + ser) + of(self.price(raw)) * fsum,
                    None => self.off + of(self.price(raw)) * fsum,
                };
                let x = x + imp;
                let n = if x > 0.0 {
                    if planted(Bug::CostRoundedDown) {
                        tick.level_to_ticks(x, false, overflow, row)
                    } else if planted(Bug::CostSnapSkipped) {
                        let n = tick.level_ticks_raw(x, true);
                        if tick.ticks_to_price(ticks(n)) < x { n + 1.0 } else { n }
                    } else {
                        tick.level_to_ticks(x, true, overflow, row)
                    }
                } else {
                    0.0 // a NaN or a sum at or below 0 rounds to no tick
                };
                if n.is_nan() {
                    return NAN;
                }
                overflow.checked(ticks(self.adv) + ticks(n), row)
            }
        }
    }

    #[inline]
    fn money_move(&self, q: f64, px: f64) -> f64 {
        let weight = q * self.pv;
        if self.scaling {
            return weight * (self.price(px) - self.avg); // design 0036, §3.7: the average is a price
        }
        match &self.tick {
            // design 0020: a fractional average after a split
            Some(tick) if fractional(self.avg) => tick.money_move_frac(weight, px - self.avg),
            Some(tick) => tick.money_move(weight, ticks(px) - ticks(self.avg)),
            None => weight * (px - self.avg),
        }
    }

    #[inline]
    fn comm(&self, q: f64, px: f64) -> f64 {
        self.comm.on(q, self.pv, self.price(px))
    }

    #[inline]
    fn size(&self, side: f64, px: f64, stop: f64) -> f64 {
        // the size and the lot read at the decision (design 0036, D4, D5)
        let size = if self.size_series { self.pend_size } else { self.size_value };
        // an add (design 0036, phase 5) takes a percentage of the equity marked at its own fill
        let equity = if self.scaling { self.equity_at(px) } else { self.cash };
        self.whole_lots(self.size_units(side, px, stop, size, equity), self.pend_lot)
    }

    /// `q` toward zero to whole contracts (design 0038, D7) and to whole lots (design 0036, §3.6: 0015 D8's rule);
    /// itself for a broker with neither.
    #[inline]
    fn whole_lots(&self, q: f64, lot: f64) -> f64 {
        let q = if self.roll.is_some() { whole_contracts(q) } else { q };
        if self.sizing && q.abs() < f64::INFINITY { lot_units(q, lot) } else { q }
    }

    /// An entry's quantity after a margin cut or a volume cap, toward zero to whole lots again (design 0036, §18): a
    /// venue doesn't fill part of a lot. Nothing left is an entry of 0 lots (W0953). Exits are never rounded.
    #[inline]
    fn cut_lots(&mut self, q: f64) -> f64 {
        if !self.sizing || q == 0.0 || planted(Bug::PartOfALotAfterACut) {
            return q;
        }
        let cut = self.whole_lots(q, self.pend_lot);
        if cut == 0.0 {
            self.zero_lots();
        }
        cut
    }

    #[inline]
    fn size_units(&self, side: f64, px: f64, stop: f64, size: f64, equity: f64) -> f64 {
        let m = self.size_mode;
        if m == 0.0 {
            side * size
        } else if m == 1.0 || m == 2.0 {
            let value = if m == 1.0 { size } else { size * equity };
            if m == 2.0 && equity <= 0.0 && self.margin.is_none() && !planted(Bug::SizedFromNegativeEquity) {
                // LUC-128: no equity to take a percentage of (the negative one flipped the side); with margin,
                // the initial-margin cut already refuses it, and counts it (design 0022, D8)
                return NAN;
            }
            let denom = self.price(px) * self.pv;
            if planted(Bug::SizedAtNonPositivePrice) {
                return if self.tick.is_some() && denom == 0.0 { NAN } else { side * (value / denom) };
            }
            // LUC-111: no size at a price at or below 0 (a negative one would flip the side), nor where the
            // division overflows (a subnormal price): NaN, no entry
            if denom.is_nan() || denom <= 0.0 {
                return NAN;
            }
            let q = value / denom;
            if q.abs() < f64::INFINITY { side * q } else { NAN }
        } else {
            let distance = match &self.tick {
                Some(tick) if !stop.is_nan() => tick.ticks_to_price((ticks(px) - ticks(stop)).abs()),
                _ => (px - stop).abs(),
            };
            let dist = distance * self.pv;
            if dist.is_nan() || dist <= 0.0 {
                return NAN;
            }
            let q = size / dist;
            // LUC-111: a subnormal distance overflows: no entry
            if q.abs() < f64::INFINITY || planted(Bug::SizedAtNonPositivePrice) { side * q } else { NAN }
        }
    }

    // --- design 0036, phase 3: sizes and lots read at the decision close (D4, D5, §3.6) -----------

    /// This close's size for an entry on `side` that will fill near `raw` (its level, or the close for a market
    /// entry), as `(size, lot, quantity)` to keep with the order, or `None` when it places nothing: the size is NaN,
    /// 0, negative or infinite, or the lot isn't one (W0952), or the quantity rounds to 0 lots (W0953). The quantity
    /// is NaN when the fill sizes it. Mirrors `Broker._sized`.
    #[allow(clippy::too_many_arguments)]
    fn sized(&mut self, side: f64, raw: f64, stop_in: f64, c: f64, ins: &SizeInputs, overflow: &mut Overflow,
             row: usize) -> Option<(f64, f64, f64)> {
        let size = if self.size_series { ins.size } else { self.size_value };
        let lot = ins.lot;
        let good = |q: f64| q > 0.0 && q < f64::INFINITY;
        let bad_lot = !(lot.is_nan() || lot == 0.0) && lot_scale(lot).is_none();
        if bad_lot || (self.size_series && !good(size)) {
            self.out[O_SIZING + 1] = 1.0;
            return None;
        }
        if !self.at_decision {
            return Some((size, lot, NAN));
        }
        let mut q = self.decided(side, raw, stop_in, size, c, ins, overflow, row);
        if !good(side * q) {
            self.out[O_SIZING + 1] = 1.0;
            return None;
        }
        q = self.whole_lots(q, lot);
        if self.acct.is_some() && !q.is_nan() {
            // design 0037, §9: the contract limit after the lot, toward zero to the lot
            let cut = self.contract_cut(q);
            q = self.whole_lots(cut, lot);
        }
        if q.is_nan() {
            self.out[O_SIZING + 1] = 1.0; // more lots than a double counts
            return None;
        }
        if q == 0.0 {
            if !self.at_limit(side) {
                self.zero_lots();
            }
            return None;
        }
        Some((size, lot, q))
    }

    /// §3.6: the quantity at the decision close, before lots: the entry's price `raw` moved by the adverse costs
    /// known at this close (a cost series' value just latched; a timetable's at this bar), the equity marked at this
    /// close, and for `risk()` the stop priced from that price as the fill prices it. Mirrors `Broker._decided`.
    #[allow(clippy::too_many_arguments)]
    fn decided(&mut self, side: f64, raw: f64, stop_in: f64, size: f64, c: f64, ins: &SizeInputs,
               overflow: &mut Overflow, row: usize) -> f64 {
        if self.series.is_some() {
            self.v_fill = self.field_values(ins.t_cost, false, ins.now);
        }
        let adverse = self.adverse(raw, 0.0, overflow, row);
        let px = self.fill_price(raw, side * adverse, overflow, row);
        if self.tick.is_some() && px.is_nan() {
            return NAN;
        }
        let stop = if self.size_mode != 3.0 {
            NAN
        } else if self.adding(side) {
            self.stop // an add's risk is to the stop in force (design 0036, §3.7)
        } else {
            self.entry_stop(stop_in, side, px, raw, overflow, row)
        };
        let equity = self.cash + if self.qty != 0.0 { self.money_move(self.qty, c) } else { 0.0 };
        if self.size_mode == 2.0 && (equity.is_nan() || equity <= 0.0) {
            return NAN; // nothing to take a percentage of, with margin too: the order can't be sized
        }
        self.size_units(side, px, stop, size, equity)
    }

    /// An entry whose quantity is 0 lots (W0953), or 0 whole contracts (design 0038, D7).
    #[inline]
    fn zero_lots(&mut self) {
        self.out[O_SIZING + 2] = 1.0;
        if self.roll.is_some() {
            self.out[O_ROLL + 3] = 1.0;
        }
    }

    /// D5: whether a buy sized at the decision costs more at its fill than the account's cash (W0954). Without
    /// margin, and not for contracts, which are margined and not paid for (a point value other than 1, or a futures
    /// chain).
    fn cash_short(&self, q: f64, fill: f64, comm: f64) -> bool {
        q > 0.0 && self.margin.is_none() && self.roll.is_none() && self.pv == 1.0
            && (q * self.price(fill) + if self.scaling && self.qty != 0.0 { self.qty * self.avg } else { 0.0 }) + comm
                > self.cash
    }

    /// `entry_size`: the quantity decided for the entry waiting or resting now, NaN without one.
    #[inline]
    fn entry_size(&self) -> f64 {
        if self.at_decision && self.pend != 0.0 { self.pend_qty } else { NAN }
    }

    // --- design 0021: the volume cap and price impact (§3.1) ---------------------

    /// `sign(r) * min(|r|, max(0, B - u))` with the budget `B = cap * W`: 0
    /// when `W` is NaN, zero or negative (even with no cap, D3), +inf when `W`
    /// is +inf. `r` itself whenever it fits, so an uncapped fill is today's
    /// quantity bit for bit. Room of at most 2^-36 of what the bar has already
    /// filled is only the rounding of `cap * W` and `u`: none.
    #[inline]
    fn capped(&self, cap: &Capacity, r: f64, w: f64) -> f64 {
        let w = if planted(Bug::NanVolumeNoCap) && w.is_nan() { f64::INFINITY } else { w };
        let budget = if w > 0.0 {
            if w == f64::INFINITY { f64::INFINITY } else { cap.cap * w }
        } else {
            0.0
        };
        let u = if planted(Bug::BudgetNotShared) { 0.0 } else { self.u };
        let room = budget - u;
        if room.is_nan() || room <= 0.0 {
            // max(0, B - u), and a NaN (inf - inf) is no room
            return 0.0;
        }
        if r.abs() <= room {
            r
        } else if room <= u * LEVEL_SNAP {
            0.0
        } else {
            room.copysign(r)
        }
    }

    /// The impact of a fill that brings the bar's filled total to `u` (D8):
    /// `price(raw) * (k * sqrt(p))` with the participation `p = u / W`, 0 for
    /// `W = +inf` and 1 for a forced fill with no usable volume (D3), or one
    /// whose `u / W` overflows (LUC-108); `k = 0` is no impact at all. `p` is
    /// never negative (`u >= 0`, and `W > 0` where it divides). On a tick grid,
    /// a whole number of ticks rounded up (against the trader) after 0002's
    /// snap.
    #[inline]
    fn impact(&self, cap: &Capacity, raw: f64, w: f64, u: f64, overflow: &mut Overflow, row: usize) -> f64 {
        if cap.k == 0.0 {
            return 0.0; // no impact, whatever the volume (LUC-108)
        }
        let u = if planted(Bug::ImpactOnOwnFill) { u - self.u } else { u };
        let part = if w > 0.0 && w < f64::INFINITY {
            u / w
        } else if w == f64::INFINITY {
            0.0
        } else {
            1.0
        };
        // a forced fill on a volume so small that u / W overflows: D3's floor, as with no volume
        let part = if part.is_finite() { part } else { 1.0 };
        let part = if planted(Bug::NanImpactWithoutVolume) && (w.is_nan() || w <= 0.0) { NAN } else { part };
        // of |price(raw)|, so it is always a cost (design 0039 §3.7 with percent costs, LUC-175 without)
        let impact = self.price(raw).abs() * (cap.k * part.sqrt());
        match &self.tick {
            // with percent costs, a tick grid rounds the impact with them, once (design 0039, D9)
            Some(_) if self.costbits && !planted(Bug::CostRoundedApart) => impact,
            Some(tick) if planted(Bug::ImpactNearestTick) => tick.price_to_ticks(impact, overflow, row),
            Some(tick) => tick.level_to_ticks(impact, true, overflow, row),
            None => impact,
        }
    }

    /// (the fill, its adverse move per unit): `raw + side * (adv + impact)`; on a tick grid in whole ticks,
    /// checked against ±2^53. With percent costs, `adv` is the fill's own adverse move (§3.2), and on a tick
    /// grid the impact rounds up with its float part.
    #[inline]
    fn impact_price(&self, raw: f64, side: f64, imp: f64, overflow: &mut Overflow, row: usize) -> (f64, f64) {
        if self.tick.is_some() {
            if imp.is_nan() {
                return (NAN, NAN);
            }
            let off = if self.costbits && !planted(Bug::CostRoundedApart) {
                let a = self.adverse(raw, imp, overflow, row);
                if a.is_nan() {
                    return (NAN, NAN);
                }
                ticks(a)
            } else if self.costbits {
                ticks(self.adverse(raw, 0.0, overflow, row)) + ticks(imp)
            } else {
                ticks(self.adv) + ticks(imp)
            };
            (overflow.checked(ticks(raw) + if side > 0.0 { off } else { -off }, row), off as f64)
        } else {
            let off = self.adverse(raw, 0.0, overflow, row) + imp;
            (raw + side * off, off)
        }
    }

    /// The money `|q|` units paid in impact (`money_move`'s formula on a tick grid; with percent costs the
    /// impact before the grid's round-up, a price).
    #[inline]
    fn impact_money(&self, q: f64, imp: f64) -> f64 {
        let weight = q.abs() * self.pv;
        match &self.tick {
            Some(tick) if !self.costbits => tick.money_move(weight, ticks(imp)),
            _ => weight * imp,
        }
    }

    // --- design 0022: margin and financing ------------------------------------------

    /// D3 / §3.3: the entry needs `E - commission >= i * |q| * px` at the
    /// price before impact `px`, with `E` the equity just before it (the
    /// account is flat here, so its cash) and `i` the initial rate read at
    /// the decision close. A larger entry is cut to `q_max = (E - per_order) /
    /// (px * (i + rate) + unit)`; the cut is counted (W0914) unless the request
    /// fit before its commission. An entry on an equity at or below 0 places
    /// nothing and is counted, and so does one at a price at or below 0 (or whose notional underflows to 0),
    /// where no initial margin is defined. `e` is the equity (`self.cash` but for a
    /// planted bug).
    fn margin_cut(&mut self, q: f64, px: f64, e: f64) -> f64 {
        let i = if q > 0.0 { self.i_l } else { self.i_s };
        let notional = self.price(px) * self.pv;
        if e.is_nan() || e <= 0.0 {
            // an entry on an equity at or below 0 places nothing, whatever its size: counted
            self.out[O_CAPPED] = 1.0;
            return 0.0;
        }
        if q == 0.0 {
            return q;
        }
        // LUC-177: below 0, the initial margin is dollars per contract, whatever the price
        let denom = if i < 0.0 { notional * self.comm.rate - i * self.pv } else { notional * (i + self.comm.rate) }
            + self.comm.unit;
        if !(notional > 0.0 && denom > 0.0) && !planted(Bug::NonPositivePriceTraded) {
            // no initial margin is defined at a price at or below 0 (or a notional that underflows to 0): nothing
            // placed, counted
            self.out[O_CAPPED] = 1.0;
            return 0.0;
        }
        let mut q_max = (e - self.comm.order) / denom;
        if i < 0.0 {
            // the dollars were read back from a rate, so exactly the stated ones can come out a few ulps short
            q_max *= 1.0 + POINTS_SNAP;
        }
        let q_max = if q_max > 0.0 { q_max } else { 0.0 };
        if q.abs() <= q_max {
            return q;
        }
        let need = if i < 0.0 { -i * (q.abs() * self.pv) } else { i * (q.abs() * notional) };
        if need > e || planted(Bug::CommissionOnlyCutCounted) {
            // not only the commission's room
            self.out[O_CAPPED] = 1.0;
        }
        q_max.copysign(q)
    }

    /// §3.2 step 2: the price at which equity meets the maintenance
    /// requirement, with the position, average and cash now. A long's level
    /// `(u * avg - cash) / (u * (1 - m))` (none when at most `NO_LONG_LEVEL`
    /// times its average price), a short's `(cash + s * avg) / (s * (1 + m))`
    /// (with `below`, over `s * (1 - m)` when that is below 0, LUC-175);
    /// on a tick grid rounded against the trader (up for a long, down for a
    /// short), a level beyond ±2^53 ticks "always reached" for a long and
    /// "none" for a short, never a tick overflow. NaN: no level.
    fn liq_level(&self, below: bool) -> f64 {
        if self.qty == 0.0 {
            return NAN;
        }
        let avg = self.price(self.avg);
        let level = if (if self.qty > 0.0 { self.m_l } else { self.m_s }) < 0.0 {
            // LUC-177: dollars per contract
            let level = self.points_level();
            if self.qty > 0.0 && (level.is_nan() || level <= NO_LONG_LEVEL * avg) {
                return NAN;
            }
            level
        } else if self.qty > 0.0 {
            let w = self.qty * self.pv;
            let d = w * (1.0 - self.m_l);
            if d.is_nan() || d <= 0.0 {
                return NAN; // a subnormal position (times its point value) can round the divisor to 0: no level
            }
            let level = if planted(Bug::LevelOnEntryPrice) {
                (w * avg - self.cash + self.m_l * (w * avg)) / w
            } else {
                (w * avg - self.cash) / d
            };
            let floor = if planted(Bug::RoundingResidueLevel) { 0.0 } else { NO_LONG_LEVEL * avg };
            if level.is_nan() || level <= floor {
                // before the grid: a rounding residue isn't a level
                return NAN;
            }
            level
        } else {
            let w = -self.qty * self.pv;
            let have = self.cash + w * avg;
            let d = w * if below && have < 0.0 { 1.0 - self.m_s } else { 1.0 + self.m_s };
            if d.is_nan() || d <= 0.0 {
                return NAN;
            }
            if planted(Bug::LevelOnEntryPrice) {
                (self.cash + w * avg - self.m_s * (w * avg)) / w
            } else {
                have / d
            }
        };
        if !(level > f64::NEG_INFINITY && level < f64::INFINITY) {
            return NAN;
        }
        match &self.tick {
            Some(tick) => {
                let up = (self.qty > 0.0) != planted(Bug::LevelRoundedWithTrader);
                let n = tick.level_ticks_raw(level, up);
                if n.is_nan() || n.abs() > MAX_TICKS as f64 {
                    // beyond the grid: a long's level is always reached, a short's never
                    if self.qty > 0.0 && !n.is_nan() { MAX_TICKS as f64 } else { NAN }
                } else {
                    n
                }
            }
            None => level,
        }
    }

    /// The price at which equity meets a maintenance in dollars per contract, `D` points of price (`-m`, `rates`):
    /// `avg + D - cash / u` for a long, `avg + cash / s - D` for a short (LUC-177). Mirrors `Broker._points_level`.
    fn points_level(&self) -> f64 {
        let avg = self.price(self.avg);
        if self.qty > 0.0 {
            let w = self.qty * self.pv;
            return if w > 0.0 { avg - self.m_l - self.cash / w } else { NAN };
        }
        let w = -self.qty * self.pv;
        if w > 0.0 { avg + self.cash / w + self.m_s } else { NAN }
    }

    /// `liq_price`: `liq_level`, a short's below 0 on the value's size only where a price in use, the close `c` or the
    /// average, is below 0: above 0 the column keeps its old bits, though charges can leave an account with a level
    /// below 0 there (it is past it either way).
    fn liq_shown(&self, c: f64) -> f64 {
        self.liq_level(self.price(c) < 0.0 || self.price(self.avg) < 0.0)
    }

    /// The level the price is checked against: `liq_level`'s, or for a long whose level is at or below 0, which
    /// `liq_price` doesn't show, `(u * avg - cash) / (u * (1 + m))`: there the requirement is on the value's size
    /// (LUC-175). A fully funded long's is 0, a rounding residue on either side included. NaN: no level.
    fn liq_check(&self) -> f64 {
        if self.qty.is_nan() || self.qty <= 0.0 {
            return self.liq_level(true);
        }
        let avg = self.price(self.avg);
        let w = self.qty * self.pv;
        let floor = if planted(Bug::RoundingResidueLevel) { 0.0 } else { (NO_LONG_LEVEL * avg).max(0.0) };
        let level = if self.m_l < 0.0 {
            // LUC-177: dollars per contract
            let level = self.points_level();
            if level > floor {
                return self.liq_level(false);
            }
            level
        } else {
            let mut owed = w * avg - self.cash;
            if owed.is_nan() {
                return NAN;
            }
            let d = w * (1.0 - self.m_l);
            if d > 0.0 && owed / d > floor {
                return self.liq_level(false);
            }
            if owed > -NO_LONG_LEVEL * (w * avg).abs() {
                owed = 0.0;
            }
            let d = w * (1.0 + self.m_l);
            if d.is_nan() || d <= 0.0 {
                return NAN;
            }
            owed / d
        };
        if level.is_nan() || level == f64::NEG_INFINITY {
            return NAN;
        }
        match &self.tick {
            Some(tick) => {
                let n = tick.level_ticks_raw(level, true);
                if n.is_nan() || n.abs() > MAX_TICKS as f64 { NAN } else { n }
            }
            None => level,
        }
    }

    /// (the adverse level the path checks, whether it is the liquidation level `L`): the bracket stop or `L`,
    /// whichever the price reaches first; a stop exactly at `L` wins (the trader's own order, §3.2).
    fn with_level(&self, side: f64, stop: f64) -> (f64, bool) {
        let liq = self.liq_check();
        if liq.is_nan() {
            return (stop, false);
        }
        if stop.is_nan() {
            return (liq, true);
        }
        let nearer = if side > 0.0 { liq > stop } else { liq < stop };
        if nearer { (liq, true) } else { (stop, false) }
    }

    /// The margin rates read at this close (§3.1, as the owner decided on LUC-106). For each side, a series
    /// value applies where it is given and not NaN, except that an explicit `initial_short` /
    /// `maintenance_short` wins for shorts; otherwise the side's constant. A series value out of range
    /// (`initial` below 1e-6, `maintenance` negative, at or above 1 - 1e-6, or above the side's initial) is
    /// treated as missing on that bar (the side's constant applies) and counted (W0916). If a valid initial
    /// from a series is below the side's constant maintenance, the constant initial applies too.
    ///
    /// With `Margin.per_contract` the series is dollars over the close `c`'s value. Where the dollars are at least what
    /// the contract is worth, both margins are kept as the dollars themselves (LUC-177): minus their points of price, for
    /// both sides (a rate is never below 0); at a close of 0, the points in force before it.
    #[allow(clippy::too_many_arguments)]
    fn rates(&mut self, m: &Margin, i_series: f64, m_series: f64, c: f64, overflow: &mut Overflow, row: usize) {
        // LUC-175: dollars per contract over a negative close are still those dollars
        let dollars = self.roll.as_ref().map_or(false, |rb| rb.per_contract);
        let (i_series, m_series) = if dollars { (i_series.abs(), m_series.abs()) } else { (i_series, m_series) };
        if dollars && m_series > MAX_MAINTENANCE {
            let px = self.price(c).abs();
            let (mut i, mut mm) = (i_series * px, m_series * px);
            if i.is_nan() || i == f64::INFINITY {
                (i, mm) = self.points;
            }
            if 0.0 < mm && mm <= i && i < f64::INFINITY {
                self.i_l = -i;
                self.i_s = -i;
                self.m_l = -mm;
                self.m_s = -mm;
                return;
            }
        }
        let mut bad = false;
        let mut rates = [0.0; 4];
        let short_wins = !planted(Bug::SeriesOverShortConstants);
        for (k, (ci, cm, own_i, own_m)) in [(m.initial, m.maintenance, false, false),
                                            (m.initial_short, m.maintenance_short, m.own_is && short_wins,
                                             m.own_ms && short_wins)].into_iter().enumerate() {
            let (mut i, mut mm) = (ci, cm);
            if !own_i && !i_series.is_nan() {
                if i_series >= MIN_INITIAL {
                    i = i_series;
                } else {
                    bad = true;
                    if planted(Bug::OutOfRangeClamped) {
                        i = MIN_INITIAL;
                    }
                }
            }
            if !own_m && !m_series.is_nan() {
                if (0.0..=MAX_MAINTENANCE).contains(&m_series) && m_series <= i {
                    mm = m_series;
                } else {
                    bad = true;
                    if planted(Bug::OutOfRangeClamped) {
                        mm = m_series.clamp(0.0, MAX_MAINTENANCE).min(i);
                    }
                }
            }
            if mm > i {
                // a series initial below the constant maintenance: that initial is out of range too
                i = ci;
                bad = true;
            }
            rates[2 * k] = i;
            rates[2 * k + 1] = mm;
        }
        [self.i_l, self.m_l, self.i_s, self.m_s] = rates;
        if bad {
            if planted(Bug::ClampCountedAsOverflow) {
                overflow.record(row);
            } else {
                self.out[O_CLAMPED] = 1.0;
            }
        }
    }

    /// Constant funding's settlements visible on the bar at `t` and not on the last stepped bar (0023's rule,
    /// `t + bar >= known_at`, on a UTC grid of `every`), in integer microseconds. Python's `int()` truncates
    /// and its `//` floors: here `as i64` (saturating; a NaN time is 0) and `div_euclid` with a positive `every`.
    fn settlements(&self, f: &Financing, t: f64) -> f64 {
        let (every, bar) = (f.every as i64 as i128, f.bar as i64 as i128);
        if every <= 0 {
            return 0.0;
        }
        let end = ticks(t) + bar;
        let start = if self.t_prev.is_nan() { ticks(t) } else { ticks(self.t_prev) + bar };
        if end <= start {
            return 0.0;
        }
        let (end, start) = if planted(Bug::SettlementOnBarEndToNextBar) { (end - 1, start - 1) } else { (end, start) };
        (end.div_euclid(every) - start.div_euclid(every)) as f64
    }

    /// §3.2 step 4: funding on the position after the open's fills, borrow and carry on the position held now
    /// for the time since the last stepped bar, each rounded once, taken from cash in that order.
    #[allow(clippy::too_many_arguments)]
    fn financing(&mut self, f: &Financing, t: f64, u_open: f64, c: f64, borrow_in: f64, funding_in: f64) {
        let funding_in = if funding_in.is_nan() && !planted(Bug::NanFundingPropagated) { 0.0 } else { funding_in };
        let mut g = funding_in + self.g_skip;
        if f.funding != 0.0 && f.every > 0.0 {
            g += (f.funding * self.settlements(f, t)) * self.price(c).abs(); // LUC-175: longs pay a positive rate
        }
        let g = if planted(Bug::FundingSignFlipped) { -g } else { g };
        let (g, deferred) = if planted(Bug::FundingAfterNextOpen) { (self.g_skip, g - self.g_skip) } else { (g, 0.0) };
        let u_open = if planted(Bug::FundingOnClosePosition) { self.qty } else { u_open };
        let funding = if u_open != 0.0 { (u_open * self.pv) * g } else { 0.0 };
        let (mut borrow, mut carry) = (0.0, 0.0);
        if self.qty != 0.0 && !self.t_prev.is_nan() {
            let dt = t - self.t_prev;
            let notional = (self.qty * self.pv) * self.price(c);
            if self.qty < 0.0 || planted(Bug::BorrowOnLongs) {
                let b = if borrow_in.is_nan() { f.borrow } else { borrow_in / 100.0 };
                borrow = ((b * dt) / YEAR_US) * notional.abs(); // LUC-175: always a cost
            } else if f.carry != 0.0 {
                let equity = self.cash + self.money_move(self.qty, c);
                let owed = notional - equity;
                carry = if owed > 0.0 { ((f.carry * dt) / YEAR_US) * owed } else { 0.0 };
            }
        }
        self.cash -= funding;
        self.cash -= borrow;
        self.cash -= carry;
        self.cum_funding += funding;
        self.cum_borrow += borrow;
        self.cum_carry += carry;
        if self.qty != 0.0 {
            // the open trade's: it holds the position after the open (or opened since)
            self.fin = self.fin + funding + borrow + carry;
        } else if let Some(slot) = self.closed_slot.filter(|_| funding != 0.0) {
            // the trade that held it closed in this bar: its last slot
            self.out[slot + 2] -= funding;
            let forgive = self.margin.map_or(false, |m| m.forgive) && !planted(Bug::NoForgivenessAfterFunding);
            if self.liquidated && forgive && self.cash < 0.0 {
                self.out[O_FORGIVEN] -= self.cash;
                self.out[slot + 2] -= self.cash;
                self.cash = 0.0;
            }
        }
        self.t_prev = t;
        self.g_skip = deferred;
    }

    /// The entry's price before impact (`raw ± adv`), whether it is valid,
    /// the stop a `risk()` size reads, and the requested quantity (D10: sized
    /// from the price without impact).
    fn request(&self, side: f64, raw: f64, overflow: &mut Overflow, row: usize) -> Request {
        let adverse = self.adverse(raw, 0.0, overflow, row);
        let px = self.fill_price(raw, side * adverse, overflow, row);
        let valid = self.tick.is_none() || !px.is_nan();
        let stop = if valid && self.size_mode == 3.0 && self.scaling && self.qty != 0.0 {
            self.stop // an add's risk is to the stop in force (design 0036, §3.7)
        } else if valid && self.size_mode == 3.0 {
            self.entry_stop(self.pend_stop, side, px, raw, overflow, row)
        } else {
            NAN
        };
        let decided = self.at_decision && !planted(Bug::DecidedSizeRecomputed);
        let mut q = if !valid { NAN } else if decided { self.pend_qty } else { self.size(side, px, stop) };
        if let Some(cap) = &self.capacity {
            if planted(Bug::SizingWithImpact) && valid && (self.size_mode == 1.0 || self.size_mode == 2.0)
                && !q.is_nan() {
                q = side * (q.abs() * (1.0 - cap.k)); // a size smaller by the impact it expects
            }
        }
        Request { px, valid, stop, q, adverse }
    }

    /// Fill the pending entry at `raw` (before costs). A capacity broker fills
    /// what the budget of `w` allows and cancels the rest (D4). With margin,
    /// the entry is first cut to what the equity `e` supports (§3.3).
    #[allow(clippy::too_many_arguments)]
    fn open(&mut self, side: f64, raw: f64, w: f64, e: f64, overflow: &mut Overflow, row: usize) {
        let Request { px, valid, stop, mut q, mut adverse } = self.request(side, raw, overflow, row);
        if self.acct.is_some() && valid && !planted(Bug::AccountContractCutAfterMargin) {
            // design 0037, D7: the contract limit, then margin, then capacity
            q = self.contract_cut(q);
            if self.roll.is_some() {
                q = whole_contracts(q); // design 0038, D7: the cut rounds toward zero, to whole contracts
            }
            if self.sizing {
                q = lot_units(q, self.pend_lot); // design 0036, phase 3: and to whole lots
            }
        }
        if self.sizing && q == 0.0 && !self.at_limit(side) {
            self.zero_lots();
        }
        if self.margin.is_some() && valid && !q.is_nan() {
            // design 0022, §3.3: after the size, before the volume cap, at the price before impact
            let at = match &self.capacity {
                Some(cap) if planted(Bug::CutAfterImpact) => {
                    let imp = self.impact(cap, raw, w, self.u + q.abs(), overflow, row);
                    self.impact_price(raw, side, imp, overflow, row).0
                }
                _ => px,
            };
            q = self.margin_cut(q, at, e);
            if self.acct.is_some() && planted(Bug::AccountContractCutAfterMargin) {
                q = self.contract_cut(q);
            }
            if self.roll.is_some() {
                q = q.trunc() + 0.0; // design 0038, D7: the cut rounds toward zero, to whole contracts
            }
            q = self.cut_lots(q);
        }
        if self.roll.is_some() && valid && q == 0.0 && !self.at_limit(side) {
            self.out[O_ROLL + 3] = 1.0; // design 0038, D7: a size that rounds to 0 contracts places nothing
        }
        let capacity = self.capacity;
        if capacity.is_some() && valid {
            self.out[O_CAPACITY] = q;
        }
        let (mut fill, mut imp) = (px, NAN);
        if let Some(cap) = &capacity {
            if !q.is_nan() && q != 0.0 {
                q = self.capped(cap, q, w);
                q = self.cut_lots(q);
                if q != 0.0 {
                    let u = self.u + q.abs();
                    imp = self.impact(cap, raw, w, u, overflow, row);
                    (fill, adverse) = self.impact_price(raw, side, imp, overflow, row);
                    if self.tick.is_some() && fill.is_nan() {
                        q = 0.0;
                    } else {
                        self.u = u;
                        self.out[21] += self.impact_money(q, imp);
                    }
                }
            }
        }
        if !q.is_nan() && q != 0.0 {
            let comm = self.comm(q, fill);
            if self.at_decision && self.cash_short(q, fill, comm) {
                self.out[O_SIZING + 3] = 1.0;
            }
            self.cash -= comm;
            if self.scaling {
                self.entry_place();
                if self.qty != 0.0 {
                    self.add_fill(q, fill, comm, adverse);
                    self.drop_rest();
                    return;
                }
            }
            self.qty = q;
            self.avg = if self.scaling { self.price(fill) } else { fill };
            self.entry_comm = comm;
            self.roll_cash = 0.0;
            self.rolls = 0.0;
            self.pinned = false;
            if self.acct.is_some() {
                // design 0037, D6: an entry fill counts toward the day's trades and trading days
                self.acct_entry_filled(self.exits > 0);
            }
            if self.management {
                // design 0036, phase 2: the trade's own state starts at its fill
                self.best = NAN;
                self.floor = NAN;
                self.trail_d = self.pend_stop;
                self.trail_on = self.mgmt.trail && self.mgmt.act_mode == 0.0;
            }
            if self.trade {
                // design 0036, phase 4
                self.best = NAN;
                self.t_worst = NAN;
                self.t_stop = NAN;
                self.t_target = NAN;
                self.t_bars = -1.0;
                self.r_unit = self.initial_r(side, fill, raw, row);
            }
            if self.frozen != 0.0 || self.mgmt.fill_bar {
                // brackets from_entry are relative to the fill price, impact included (D10); with fill-bar brackets
                // (design 0036, D6) they act from the fill on at these levels, re-read at the close unless frozen
                self.stop = if self.mgmt.trail {
                    // a trail from the fill point (D7, §3.5): on the fill bar's path only, once on
                    if self.mgmt.fill_bar && self.trail_on {
                        self.trail_level(raw, self.pend_stop, side, self.price(fill), overflow, row)
                    } else {
                        NAN
                    }
                } else if self.size_mode == 3.0 && fill == px {
                    stop
                } else {
                    self.level(self.stop_mode, self.pend_stop, side, fill, stop_up(side), overflow, row)
                };
                self.target = self.level(self.target_mode, self.pend_target, side, fill, target_up(side), overflow, row);
            }
            if self.scaling {
                self.first_entry(side, fill, overflow, row);
            }
            self.out[4] = fill;
            self.out[12] = q;
            if self.costbits {
                self.out[O_ADVERSE] = adverse;
                self.out[O_IMPACT] = imp;
            }
            if capacity.is_some() && planted(Bug::EntryRestCarried) && self.out[O_CAPACITY].abs() > q.abs() {
                self.pend = side;
                self.pend_limit = NAN;
                return;
            }
        }
        self.pend = 0.0;
        self.pend_limit = NAN;
        self.pend_trigger = NAN;
    }

    /// The first empty exit slot (design 0016, §3.1): 5, or 15 for a bar's
    /// second exit. `exits` is 1 at most here on a 15-output broker (§1.1),
    /// so its slot 2 is never written.
    #[inline]
    fn slot(&self) -> usize {
        if self.exits == 0 || planted(Bug::SecondExitOverSlot1) { 5 } else { 15 }
    }

    /// Close the position at `px` (before costs). A capacity broker closes
    /// what the budget of `w` allows (all of it when `forced`: a delisting,
    /// D7, or a liquidation) and keeps the rest (D5). Returns false only when a
    /// ticked fill price overflows (nothing happens); an exit capped to nothing
    /// returns true, writes only its reason and a quantity of 0 in its slot (no
    /// price, P&L or commission), and the rest carries.
    #[allow(clippy::too_many_arguments)]
    fn close(&mut self, px: f64, reason: f64, w: f64, forced: bool, overflow: &mut Overflow, row: usize) -> bool {
        if self.scaling {
            return self.close_units(px, reason, f64::INFINITY, overflow, row);
        }
        match self.capacity {
            Some(cap) => self.close_capped(&cap, px, reason, w, forced, overflow, row),
            None => self.close_whole(px, reason, overflow, row),
        }
    }

    fn close_whole(&mut self, px: f64, reason: f64, overflow: &mut Overflow, row: usize) -> bool {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let raw = px;
        let adverse = self.adverse(raw, 0.0, overflow, row);
        let px = self.fill_price(raw, -side * adverse, overflow, row);
        if self.tick.is_some() && px.is_nan() {
            return false;
        }
        let gross = self.money_move(self.qty, px);
        let pnl = if planted(Bug::ReversalChargedNewEntry) && reason == REVERSE {
            // the new entry's commission, as if it filled first
            let new_px = self.fill_price(raw, self.pend * adverse, overflow, row);
            gross - self.comm(self.size(self.pend, new_px, NAN), new_px)
        } else {
            gross - self.comm(self.qty, px)
        };
        let q = -self.qty;
        let slot = self.settle(px, reason, q, pnl, true, true);
        self.adverse_out(slot, adverse, NAN);
        true
    }

    /// Design 0039: an exit slot's adverse move per unit as charged, and its impact per unit (slot 5 the first,
    /// 15 the second). The impact columns exist only with capacity, and only they are read there.
    #[inline]
    fn adverse_out(&mut self, slot: usize, adverse: f64, imp: f64) {
        if self.costbits {
            let k = if slot == 5 { 1 } else { 2 };
            self.out[O_ADVERSE + k] = adverse;
            self.out[O_IMPACT + k] = imp;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn close_capped(&mut self, cap: &Capacity, px: f64, reason: f64, w: f64, forced: bool, overflow: &mut Overflow,
                    row: usize) -> bool {
        let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
        let forced = if planted(Bug::DelistingCapped) || (planted(Bug::LiquidationCapped) && reason == LIQUIDATION) {
            false
        } else {
            forced || (planted(Bug::DelistingFromMarketOnClose) && reason == CLOSE)
        };
        let mut q = -self.qty;
        if !forced {
            q = self.capped(cap, q, w);
            if q.abs() >= self.qty.abs() * (1.0 - LEVEL_SNAP) {
                q = -self.qty; // what the cap would leave is only the rounding of the fills before: a full close
            }
        }
        if q == 0.0 {
            // due, but nothing fills: the reason and a 0 quantity mark the slot, no price or P&L
            self.due = true;
            let slot = self.slot();
            self.out[slot + 1] = reason;
            self.out[if slot == 5 { 19 } else { 20 }] = 0.0;
            self.exits += 1;
            return true;
        }
        let u = self.u + q.abs();
        let imp = self.impact(cap, px, w, u, overflow, row);
        let (px, adverse) = self.impact_price(px, -side, imp, overflow, row);
        if self.tick.is_some() && px.is_nan() {
            return false;
        }
        // a full close is flat, an infinite position too (`inf + -inf` would be NaN)
        let left = if q == -self.qty { 0.0 } else { self.qty + q };
        // an exit that leaves part of the position starts a rest (a full close, e.g. a reversal's, does not)
        self.u = u;
        self.due = self.due || (left != 0.0 && !planted(Bug::ExitRestCancelled));
        self.out[21] += self.impact_money(q, imp);
        let gross = self.money_move(-q, px);
        let pnl = gross - self.comm(q, px);
        // the entry commission is subtracted in the slot of the fill that brings the position to 0 (§3.3)
        let first_partial = planted(Bug::EntryCommissionOnFirstPartial) && left != 0.0;
        let slot = self.settle(px, reason, q, pnl, left == 0.0, left == 0.0 || first_partial);
        if first_partial {
            self.entry_comm = 0.0;
        }
        self.out[if slot == 5 { 19 } else { 20 }] = q;
        self.adverse_out(slot, adverse, imp);
        if left != 0.0 {
            self.qty = left;
        }
        true
    }

    /// The rest of a fill of `q` units at `px` whose P&L before the liquidation fee is `pnl`: the fee (design
    /// 0022, D6), the cash, the slot's price, reason and P&L (the entry commission and the trade's financing
    /// subtracted in the slot of the fill that brings the position to 0, `closing`), the deficit forgiven,
    /// and the position flat when `closing`. `charge_entry` is `closing` but for a planted bug. Returns the slot.
    fn settle(&mut self, px: f64, reason: f64, q: f64, pnl: f64, closing: bool, charge_entry: bool) -> usize {
        let mut pnl = pnl;
        let fee = if reason == LIQUIDATION { self.margin.map_or(0.0, |m| m.liq_fee) } else { 0.0 };
        if reason == LIQUIDATION {
            // design 0022, D6: the fee, a fraction of the fill's notional
            pnl -= fee * ((q.abs() * self.pv) * self.price(px).abs());
        }
        self.cash += pnl;
        let slot = self.slot();
        let mut value = if charge_entry { pnl - self.entry_comm } else { pnl };
        if closing {
            if self.financing.is_some() {
                if !planted(Bug::FinancingNotInTrades) {
                    value -= self.fin;
                }
                self.fin = 0.0;
            }
            if self.roll.is_some() {
                // design 0038, §4.2: the trade's P&L carries its rolls' legs and costs
                value += self.roll_cash;
                self.roll_cash = 0.0;
            }
            if self.dividend {
                value += self.div; // design 0020, phase 4: and its dividends
                self.div = 0.0;
            }
            self.closed_slot = Some(slot);
        } else if self.dividend {
            // an exit cut by the volume cap takes its share of the dividends paid so far, as a part or a leg does
            let share = self.div * (q.abs() / self.qty.abs());
            value += share;
            self.div -= share;
        }
        self.out[slot] = px;
        self.out[slot + 1] = reason;
        self.out[slot + 2] = value;
        if reason == LIQUIDATION && self.cash < 0.0 {
            let forgive = self.margin.map_or(false, |m| m.forgive) || planted(Bug::OweFlooredAtZero);
            if forgive {
                // deficit="forgive" (D8): the account is floored at 0 and the amount forgiven counted
                self.out[O_FORGIVEN] -= self.cash;
                self.out[slot + 2] -= self.cash;
                self.cash = 0.0;
            }
        }
        self.exits += 1;
        if self.acct.is_some() {
            self.acct_filled(); // design 0037: a fill makes today a trading day
        }
        if closing {
            self.qty = 0.0;
            self.avg = NAN;
            self.entry_comm = 0.0;
            self.best = NAN;
            self.t_bars = NAN;
            self.t_worst = NAN;
            self.r_unit = NAN;
            self.t_stop = NAN;
            self.t_target = NAN;
        }
        self.t_reason = reason;
        self.stop = NAN;
        self.target = NAN;
        self.pinned = false;
        self.trail_on = false;
        self.floor = NAN;
        slot
    }

    /// A liquidation (D6, D7): the whole position at `px` (`L` or the open), forced (never capped by design
    /// 0021's budget, never carried), with the fee; the pending market exit dropped.
    fn liquidate(&mut self, px: f64, w: f64, overflow: &mut Overflow, row: usize) {
        self.close(px, LIQUIDATION, w, true, overflow, row);
        self.liquidated = true;
        self.pend_exit = false;
    }

    // --- design 0036, phase 4: the trade as the rules read it (D9, §3.9) ------------------------

    /// R per unit (D9): the distance from the entry's fill to the decision's stop priced from it, or NaN without a
    /// stop. Read only by the trade, so a level beyond the grid's range isn't counted a second time here.
    fn initial_r(&self, side: f64, fill: f64, raw: f64, row: usize) -> f64 {
        if self.stop_mode == 0.0 {
            return NAN;
        }
        let stop = self.entry_stop(self.pend_stop, side, fill, raw, &mut Overflow::default(), row);
        if stop.is_nan() { NAN } else { self.price(fill - stop).abs() }
    }

    /// The `trade` node's outputs after the bar's fills, `c` its close (NaN on a bar without prices: no mark).
    fn trade_values(&self, c: f64) -> [f64; N_TRADE] {
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let side = if self.qty == 0.0 { 0.0 } else if self.qty > 0.0 { 1.0 } else { -1.0 };
        let (mut profit, mut pnl, mut r) = (NAN, NAN, NAN);
        if self.qty != 0.0 && !c.is_nan() {
            profit = side * if self.scaling { self.price(c) - self.avg } else { self.price(c - self.avg) };
            pnl = self.money_move(self.qty, c) - self.entry_comm;
            if self.financing.is_some() {
                pnl -= self.fin;
            }
            if self.roll.is_some() {
                pnl += self.roll_cash;
            }
            if self.dividend {
                pnl += self.div; // design 0020, phase 4
            }
            if self.r_unit > 0.0 && self.r_unit < f64::INFINITY {
                r = profit / self.r_unit;
            }
        }
        let held = flag(self.qty != 0.0);
        let entries = if self.scaling { self.entries_held() } else { held };
        [self.qty, side, held, self.avg, self.t_bars, entries, flag(!self.out[4].is_nan()), flag(self.t_reason != 0.0),
         self.t_reason, profit, pnl, r, self.best, self.t_worst, self.t_stop, self.t_target, self.t_pend]
    }

    /// The `trade` node's step: the bar's fills, from its own args `a` (`fill_args`), and the trade after them. The
    /// broker node's step then places this close's orders.
    pub(crate) fn fill(&mut self, a: &[f64; N_TRADE_ARGS_MAX], overflow: &mut Overflow, row: usize)
                       -> [f64; N_TRADE] {
        let mut x = [NAN; N_ARGS_MAX];
        for (&p, &v) in self.fill_pos.iter().zip(a).take(self.n_fill) {
            x[usize::from(p) % N_ARGS_MAX] = v;
        }
        let late = if planted(Bug::TradeStateLate) { Some(self.trade_values(x[3])) } else { None };
        self.carry = self.fills_after_split(&x, overflow, row);
        late.unwrap_or_else(|| self.trade_values(if self.carry.priced { x[3] } else { NAN }))
    }

    /// Its position, cash, pending orders and brackets: everything a bar
    /// changes but `out`, which each bar rewrites before reading it. A
    /// capacity broker then writes `exiting` (design 0021, §5.2); one with
    /// margin its four rates read at the last close, one with financing its
    /// six values (design 0022, §12).
    pub(crate) fn save(&self, w: &mut Writer) {
        for v in [self.cash, self.qty, self.avg, self.entry_comm, self.pend, self.pend_limit, self.pend_stop,
                  self.pend_target, self.stop, self.target] {
            w.f64(v);
        }
        w.bool(self.pend_exit);
        w.bool(self.pinned);
        if self.capacity.is_some() {
            w.bool(self.exiting);
        }
        if self.split && self.capacity.is_some() {
            w.f64(self.ref_q); // design 0020: the open reference's pending split factor
        }
        if planted(Bug::MarginStateNotSaved) {
            return;
        }
        if self.margin.is_some() {
            for v in [self.i_l, self.i_s, self.m_l, self.m_s] {
                w.f64(v);
            }
        }
        if self.financing.is_some() {
            for v in [self.fin, self.t_prev, self.g_skip, self.cum_funding, self.cum_borrow, self.cum_carry] {
                w.f64(v);
            }
        }
        if self.dividend && !planted(Bug::DividendNotSaved) {
            w.f64(self.div); // design 0020, phase 4: the open trade's dividends
        }
        if self.entry_orders {
            w.f64(self.pend_trigger);
            w.f64(self.age);
        }
        if self.management {
            w.f64(self.best);
            w.bool(self.trail_on);
            w.f64(self.trail_d);
            w.f64(self.floor);
        }
        for j in 0..4 {
            if self.is_series(j) && !planted(Bug::CostLatchNotSaved) {
                // design 0039, §3.3: each series field's latch
                w.f64(self.latched[j]);
                w.f64(self.ages[j]);
                w.bool(self.seen[j]);
            }
        }
        if self.acct.is_some() {
            // design 0037: the evaluation's state, after design 0039's latches
            self.save_account(w);
        }
        if self.roll.is_some() {
            // design 0038, phase 3: the open trade's roll cash and count, the last close, the expiry flag
            w.f64(self.roll_cash);
            w.f64(self.rolls);
            w.f64(self.last_c);
            w.bool(self.expired);
        }
        if self.sizing {
            // design 0036, phase 3: the waiting entry's size, lot and decided quantity
            for v in [self.pend_size, self.pend_lot, self.pend_qty] {
                w.f64(v);
            }
        }
        if self.trade {
            // design 0036, phase 4: the trade's running values (`best` is saved once, by phase 2's block)
            if !self.management {
                w.f64(self.best);
            }
            for v in [self.t_bars, self.t_worst, self.r_unit, self.t_stop, self.t_target, self.t_pend] {
                w.f64(v);
            }
        }
        if self.scaling {
            self.save_scaling(w);
        }
        if let Some(line) = &self.line {
            // design 0026: where the line's next row goes, then its rows as they are held, the broker's own args
            w.f64(line.at as f64);
            for waiting in line.rows.iter() {
                for (j, v) in waiting.iter().enumerate() {
                    if self.has_order_arg(j) {
                        w.f64(*v);
                    }
                }
            }
        }
    }

    /// Whether it has the order arg at `DelayLine::PLACES[j]`: the last four come with entry orders and management.
    #[inline]
    fn has_order_arg(&self, j: usize) -> bool {
        j < 6 || if j < 8 { self.entry_orders } else { self.management }
    }

    /// The node a cost timetable is looked up at (its `t` arg), if the broker has a timetable.
    pub(crate) fn timetable_clock(&self) -> Option<usize> {
        match &self.series {
            Some(cs) if cs.timetabled() => self.before_roll().last().copied(),
            _ => None,
        }
    }

    /// The ranges of its cost timetables, `[lo, hi)`.
    pub(crate) fn timetable_ranges(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.series.iter().flat_map(|cs| cs.tables.iter().flatten().map(|tt| (tt.lo, tt.hi)))
    }

    /// Whether field `j` (slippage, half spread, their percents) is given as a series (not a constant or a
    /// timetable).
    #[inline]
    fn is_series(&self, j: usize) -> bool {
        self.series.as_ref().map_or(false, |cs| cs.kinds[j] == KIND_SERIES || cs.kinds[j] == KIND_TICKS)
    }

    pub(crate) fn load(&mut self, r: &mut Reader) -> Result<(), SnapshotError> {
        for v in [&mut self.cash, &mut self.qty, &mut self.avg, &mut self.entry_comm, &mut self.pend,
                  &mut self.pend_limit, &mut self.pend_stop, &mut self.pend_target, &mut self.stop, &mut self.target] {
            *v = r.f64()?;
        }
        self.pend_exit = r.bool()?;
        self.pinned = r.bool()?;
        if self.capacity.is_some() {
            self.exiting = r.bool()?;
        }
        if self.split && self.capacity.is_some() {
            self.ref_q = r.f64()?;
            r.check(self.ref_q > 0.0 && self.ref_q.is_finite(), "a broker's split factor out of range")?;
        }
        if planted(Bug::MarginStateNotSaved) {
            return Ok(());
        }
        if self.margin.is_some() {
            for v in [&mut self.i_l, &mut self.i_s, &mut self.m_l, &mut self.m_s] {
                *v = r.f64()?;
            }
        }
        if self.financing.is_some() {
            for v in [&mut self.fin, &mut self.t_prev, &mut self.g_skip, &mut self.cum_funding, &mut self.cum_borrow,
                      &mut self.cum_carry] {
                *v = r.f64()?;
            }
        }
        if self.dividend && !planted(Bug::DividendNotSaved) {
            self.div = r.f64()?;
        }
        if self.entry_orders {
            self.pend_trigger = r.f64()?;
            self.age = r.f64()?;
            r.check(self.age >= 0.0 && self.age <= self.expire && self.age.fract() == 0.0,
                    "a broker's resting entry age out of range")?;
            r.check(self.stop_type != 0.0 || self.pend_trigger.is_nan(), "a stop level on a broker without stops")?;
        }
        if self.management {
            self.best = r.f64()?;
            self.trail_on = r.bool()?;
            self.trail_d = r.f64()?;
            self.floor = r.f64()?;
            // design 0036, phase 2: the trail is on only for a broker with a trail (as Python checks)
            r.check(self.mgmt.trail || !self.trail_on, "a trail on a broker without one")?;
        }
        for j in 0..4 {
            if !self.is_series(j) || planted(Bug::CostLatchNotSaved) {
                continue;
            }
            self.latched[j] = r.f64()?;
            self.ages[j] = r.f64()?;
            self.seen[j] = r.bool()?;
            let (v, a) = (self.latched[j], self.ages[j]);
            let ok = if self.seen[j] { v >= 0.0 && v.is_finite() && (j < 2 || v < 100.0) } else { v.is_nan() && a == 0.0 };
            r.check(ok && (0.0..9_007_199_254_740_992.0).contains(&a) && a.fract() == 0.0,
                    "a broker's cost latch out of range")?;
        }
        if self.acct.is_some() {
            self.load_account(r)?;
        }
        if self.roll.is_some() {
            self.roll_cash = r.f64()?;
            self.rolls = r.f64()?;
            self.last_c = r.f64()?;
            self.expired = r.bool()?;
            r.check(self.rolls >= 0.0 && self.rolls.fract() == 0.0 && self.rolls < 9_007_199_254_740_992.0,
                    "a broker's roll count out of range")?;
        }
        if self.sizing {
            for v in [&mut self.pend_size, &mut self.pend_lot, &mut self.pend_qty] {
                *v = r.f64()?;
            }
            // a waiting entry's decided quantity is on its side and finite (0 only after a split), as Python checks
            let ok = !self.at_decision || self.pend == 0.0
                || (0.0..f64::INFINITY).contains(&(self.pend * self.pend_qty));
            r.check(ok, "a broker's decided size out of range")?;
        }
        if self.trade {
            if !self.management {
                self.best = r.f64()?;
            }
            for v in [&mut self.t_bars, &mut self.t_worst, &mut self.r_unit, &mut self.t_stop, &mut self.t_target,
                      &mut self.t_pend] {
                *v = r.f64()?;
            }
            // in a position the bars since its fill are a whole number, flat there are none (as Python checks)
            let ok = if self.qty == 0.0 {
                self.t_bars.is_nan()
            } else {
                (0.0..9_007_199_254_740_992.0).contains(&self.t_bars) && self.t_bars.fract() == 0.0
            };
            r.check(ok, "a broker's bars in the trade out of range")?;
            r.check([-1.0, 0.0, 1.0].contains(&self.t_pend), "a broker's pending side out of range")?;
        }
        if self.scaling {
            self.load_scaling(r)?;
        }
        let has: [bool; N_ORDER_ARGS] = std::array::from_fn(|j| self.has_order_arg(j));
        if let Some(line) = &mut self.line {
            let at = r.f64()?;
            // -0.0 too: it would be saved back as 0.0
            r.check((0.0..line.rows.len() as f64).contains(&at) && at.fract() == 0.0 && at.is_sign_positive(),
                    "a broker's delay line out of range")?;
            line.at = at as usize;
            for waiting in line.rows.iter_mut() {
                for (v, _) in waiting.iter_mut().zip(has).filter(|(_, has)| *has) {
                    *v = r.f64()?;
                }
            }
        }
        Ok(())
    }

    /// The node the account rules read the bar's time at (their `t` arg), if the broker has them (design 0037).
    pub(crate) fn account_clock(&self) -> Option<usize> {
        self.acct.as_ref().and_then(|_| self.before_roll().last().copied())
    }

    /// Its args before the roll block's three (design 0038), sizing's two, the trade's one and scaling's four (design 0036): all of
    /// them without.
    fn before_roll(&self) -> &[usize] {
        let a = self.args();
        let after = if self.roll.is_some() { 3 } else { 0 } + if self.sizing { 2 } else { 0 }
            + usize::from(self.trade) + if self.scaling { SCALING_ARGS } else { 0 };
        &a[..a.len().saturating_sub(after)]
    }

    /// The range of the account rules' calendar table and their start, `(lo, hi, start)`.
    pub(crate) fn account_range(&self) -> Option<(f64, f64, f64)> {
        self.acct.as_ref().map(AccountRules::range)
    }

    /// One bar without fixed-point overflow tracking (tests only): the args in
    /// the file's order (NaN where not given).
    #[cfg(test)]
    pub fn step(&mut self, a: &[f64]) {
        let mut row = [NAN; N_ARGS_MAX];
        row[..a.len()].copy_from_slice(a);
        self.step_with_overflow(&row, &mut Overflow::default(), 0);
    }

    /// One bar. `a` holds the args in the file's order (`args()`): the 11,
    /// then each set bit's; the rest is never read. With trade state, only the
    /// bar's orders: its `trade` node ran the fills (`fill`).
    pub(crate) fn step_with_overflow(&mut self, a: &[f64; N_ARGS_MAX], overflow: &mut Overflow, row: usize) {
        let mut x = [NAN; N_ARGS_MAX];
        for (k, &v) in a.iter().enumerate().take(self.n_args.min(N_ARGS_MAX)) {
            x[usize::from(self.arg_pos[k]) % N_ARGS_MAX] = v;
        }
        let carry = if self.trade { self.carry } else { self.fills_after_split(&x, overflow, row) };
        if carry.priced {
            if let Some(line) = &mut self.line {
                // design 0026, §3.2: on every bar with prices (the fills read none of the order args). The broker places
                // no order on a row without them, so the orders waiting keep their turn
                line.swap(&mut x);
            }
            self.orders(&x, carry, overflow, row);
        }
        let q = if self.split { split_ratio(x[A_SPLIT]) } else { 1.0 };
        let d = if self.dividend { dividend_cash(x[A_DIVIDEND]) } else { 0.0 };
        if d != 0.0 && planted(Bug::DividendAfterTheOpen) {
            self.pay_dividend(d);
        }
        if q != 1.0 && planted(Bug::SplitAfterTheOpen) {
            self.split(q, overflow, row);
        }
        if !self.in_place {
            for (p, &k) in self.packed.iter_mut().zip(&self.out_pos).take(self.n_out.min(N_OUT)) {
                *p = self.out[usize::from(k) % N_OUT];
            }
        }
    }

    /// The first half of a bar, its args at their fixed positions (`A_*`): its split, then its fills.
    #[inline(always)]
    fn fills_after_split(&mut self, a: &[f64; N_ARGS_MAX], overflow: &mut Overflow, row: usize) -> Carry {
        let q = if self.split { split_ratio(a[A_SPLIT]) } else { 1.0 };
        let d = if self.dividend { dividend_cash(a[A_DIVIDEND]) } else { 0.0 };
        if d != 0.0 && planted(Bug::DividendBeforeSplit) {
            self.pay_dividend(d);
        }
        if q != 1.0 && !planted(Bug::SplitAfterTheOpen) {
            // design 0020, §6.3: before anything else on the row, a bar with NaN prices included
            self.split(q, overflow, row);
        }
        if d != 0.0 && !planted(Bug::DividendBeforeSplit) && !planted(Bug::DividendAfterTheOpen) {
            // phase 4: the ex-date's dividend, on the shares held into the bar, in the bar's shares
            self.pay_dividend(d);
        }
        self.fills(a, overflow, row)
    }

    /// The optional blocks' outputs before a bar's fills, but for scaling's. A broker with none of them doesn't show
    /// these positions, and leaves them alone: they are most of the row, on every bar.
    fn reset_blocks(&mut self) {
        let liq = if self.margin.is_some() { self.liq_shown(NAN) } else { NAN };
        #[rustfmt::skip]
        let out = [
            // design 0022: liq_price (the level for the next bar), maintenance, and this bar's counts
            liq, NAN, 0.0, 0.0, 0.0,
            self.cum_funding, self.cum_borrow, self.cum_carry, 0.0,
            // design 0036: entry_stop, entry_bars_left, stop_limit_refused
            self.pend_trigger, self.bars_left(), 0.0,
            // design 0039: entry_adverse, exit_adverse, exit2_adverse, then entry_impact, exit_impact, exit2_impact
            NAN, NAN, NAN, NAN, NAN, NAN,
            // design 0036, phase 2: best_price, stop_floor
            self.best, self.floor,
            // design 0039, phase 2: the values the bar's fills read, then cost_held, cost_unseen, cost_stale
            NAN, NAN, NAN, NAN, 0.0, 0.0, 0.0,
            // design 0037: the account rules' outputs (written below when the broker has them)
            NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN,
            // design 0038: roll_old_price, roll_new_price, roll_cost, zero_size
            NAN, NAN, 0.0, 0.0,
            // design 0036, phase 3: entry_size, size_invalid, size_zero, cash_short
            self.entry_size(), 0.0, 0.0, 0.0];
        self.out[O_MARGIN..O_SCALING].copy_from_slice(&out);
    }

    /// The first half of a bar (§3.1 of design 0036, steps 1 to 4): every fill, the financing and the trade's
    /// running values, from the args known by then (`fill_args`; a `trade` node has no other).
    #[inline(always)]
    fn fills(&mut self, a: &[f64; N_ARGS_MAX], overflow: &mut Overflow, row: usize) -> Carry {
        let [o, h, l, c, _, _, _, _, _, on_close, _, open_ref, volume, delisting, _, _, t, borrow_in, funding_in, _, _,
             _, _, s0, s1, s2, s3, t_cost, _, t_acct, roll_r, old_open, expire_in, _, _, _,
             _, _, _, _, _] = *a;
        #[rustfmt::skip]
        let base = [self.qty, self.avg, self.cash, NAN, NAN, NAN, 0.0, NAN, self.pend, 0.0, self.stop, self.target,
                    NAN, self.pend_limit, 0.0, NAN, 0.0, NAN, NAN, NAN, NAN, 0.0];
        self.out[..O_MARGIN].copy_from_slice(&base);
        if !(self.in_place && self.n_out <= O_MARGIN) {
            self.reset_blocks();
        }
        if self.scaling {
            self.start_bar();
            self.scaling_outputs();
        }
        self.exits = 0;
        self.t_reason = 0.0;
        if self.series.is_some() {
            let now = [s0, s1, s2, s3];
            self.v_bar = self.field_values(t_cost, false, now);
            self.v_close = if self.moc { self.field_values(t_cost, true, now) } else { self.v_bar };
            self.v_fill = self.v_bar;
            for j in 0..4 {
                self.out[O_COSTS + j] = if j >= 2 { self.v_bar[j] * 100.0 } else { self.v_bar[j] };
            }
        }
        let acct = self.acct.is_some();
        if acct {
            // design 0037: the evaluation's outputs; a row without prices decides the next bar's entries from its time
            self.acct_scratch();
            if any_nan(&[o, h, l, c]) {
                self.acct_unpriced(t_acct);
            }
            self.account_outputs(NAN);
        }
        let mut expire = false;
        if self.roll.is_some() {
            // design 0038: a roll's fill bar: a factor other than 1, the old contract's open, or the next contract
            // held after an expiry (`_expire` 2); a factor of exactly 1 (no carry) still trades both legs
            expire = expire_in == 1.0;
            self.fill_bar_roll = expire_in == 2.0 || !old_open.is_nan() || roll_r != 1.0;
        }
        if any_nan(&[o, h, l, c]) {
            if self.roll.is_some() {
                self.roll_skipped(roll_r, old_open, o, expire, overflow, row);
                self.out[O_SIZING] = self.entry_size(); // a roll or an expiry can drop the entry on such a row
            }
            self.out[9] = if self.pend_exit { 1.0 } else { 0.0 };
            if planted(Bug::ExpiryOnNanBars) && self.expire != 0.0 && self.rests() && self.age + 1.0 < self.expire {
                self.age += 1.0; // a bar without prices counted as a chance to fill
            }
            if self.financing.is_some() && !funding_in.is_nan() {
                // a skipped bar charges nothing; its funding goes to the next stepped bar (§3.2)
                self.g_skip += funding_in;
            }
            if self.trade && self.t_bars == -1.0 {
                // a futures roll's reversal opened a position on a row without prices
                self.t_bars = 0.0;
                self.t_stop = self.stop;
                self.t_target = self.shown_target();
            }
            if self.scaling {
                self.show_scaling();
            }
            return NOT_PRICED;
        }
        self.t_pend = self.pend; // the entry the last close left pending or resting

        // design 0021: the two reference volumes (D1). A fill at the open reads the open reference, known at the
        // decision close (or, with the backtest-only open_from="fill_bar", this bar's volume); a fill inside the
        // bar or at its close reads this bar's volume. `u` counts the units filled on this bar, at any time.
        let (mut w_open, mut w_bar, mut delist) = (NAN, NAN, false);
        let resting = self.exiting;
        if let Some(cap) = &self.capacity {
            w_bar = volume;
            // the open reference latched at the decision close is in the shares before any split since (design 0020)
            w_open = if cap.fill_bar || planted(Bug::OpenFillsReadTheBar) {
                w_bar
            } else if self.ref_q != 1.0 {
                open_ref * self.ref_q
            } else {
                open_ref
            };
            delist = !delisting.is_nan() && delisting != 0.0;
            self.u = 0.0;
            self.due = false;
        }
        self.ref_q = 1.0; // this bar latches the next open's reference, in the shares now trading
        self.closed_slot = None;
        self.liquidated = false;
        let mut u_open = self.qty; // design 0022 (D10): the position after the open's fills
        let ticked = self.tick.is_some();
        // design 0038, §4.1: on a roll's fill bar, a position still held is the old contract's, so what closes it at
        // this open (a pending exit, a reversal's closing leg, an account rule's flatten) fills at the old open
        let rolling = self.roll.is_some() && self.fill_bar_roll;
        if self.margin.is_some() && self.roll.as_ref().map_or(false, |rb| rb.per_contract) {
            // LUC-177: the dollars in force, as points of price
            let k = if self.m_l < 0.0 { -1.0 } else { self.price(self.last_c).abs() };
            self.points = (self.i_l * k, self.m_l * k);
        }
        let o_close = if rolling && self.qty != 0.0 && !old_open.is_nan() { old_open } else { o };
        if acct {
            // design 0037, §3.2 step 0: the evaluation's start or a new day, then a forced flatten
            let late = self.account_roll(t_acct);
            if self.forced_open(self.worst(-self.qty, o_close, h, l), t_acct, late, overflow, row) {
                u_open = 0.0;
            }
        }
        if self.roll.is_some() {
            if expire {
                // design 0038, §3.3: the contract can't be rolled in time: closed at this open, entries stop
                self.expire_open(o, overflow, row);
                u_open = self.qty;
            } else if rolling {
                self.roll_open(roll_r, old_open, o, overflow, row);
                u_open = self.qty;
            }
            self.last_c = c;
        }
        let bar = AcctBar { o, h, l, w_open, w_bar };

        // 1. the open, then intrabar
        let mut brackets = false;
        let mut start = o; // design 0022: where the path after the fills starts (a limit filled inside the bar)
        let mut filled_at_open = false; // (a planted bug: the level inactive on the fill bar)
        // design 0036, phase 2: the bar's intrabar path, and the segment of it where this bar's entry filled
        let walks = self.management || acct || self.trade || self.scaling;
        let mut path = if walks { tv_path(o, h, l, c, ticked) } else { [o, h, l, c] };
        let mut seg = None;
        if self.expired && self.pend != 0.0 && !self.rests() {
            self.pend = 0.0; // design 0038: no entry from an expiry until the next contract is held
        }
        if self.pend != 0.0 && !self.rests() {
            let side = self.pend;
            let before = self.cash;
            let held = self.qty != 0.0;
            let add = self.adds(); // design 0036, D13: it joins the position
            let closed = add || self.qty == 0.0
                || self.close(self.worst(-self.qty, o_close, h, l), REVERSE, w_open, false, overflow, row);
            if acct && held && closed && !add {
                // design 0037: a breach on the closing leg cancels the new leg (D5)
                self.post_fill(o_close);
            }
            if add {
                if acct && self.refuse_entry(t_acct) {
                    self.pend = 0.0;
                } else {
                    let e = self.cash;
                    self.open(side, o, NAN, e, overflow, row);
                }
                let walk = Walk { path, seg: 0, start: o };
                (u_open, _) = self.scaled_bar(&bar, walk, true, NAN, t_acct, true, overflow, row);
                brackets = true;
            } else if acct && closed && self.qty == 0.0 && (self.pend == 0.0 || self.refuse_entry(t_acct)) {
                self.pend = 0.0;
            } else if closed && self.qty == 0.0 {
                let e = if planted(Bug::CutBeforeReversalClose) { before } else { self.cash };
                self.open(side, self.worst(side, o, h, l), w_open, e, overflow, row);
                filled_at_open = true;
                seg = Some(0);
            } else {
                if closed && self.capacity.is_some() {
                    // the close leg filled in part: the new entry is cancelled (D6), its request recorded
                    let r = self.request(side, self.worst(side, o, h, l), overflow, row);
                    if r.valid {
                        self.out[O_CAPACITY] = r.q;
                    }
                }
                self.pend = 0.0;
            }
            if !add {
                u_open = self.qty;
            }
        } else if self.pend != 0.0 && self.qty == 0.0 && self.stale() && !planted(Bug::StaleRestFills) {
            // design 0039, D4: while a cost is older than max_age a resting entry is a new trade that can't open:
            // it keeps resting (its age still counts at the close), and the bar is counted (W0972)
            self.out[O_COST_COUNTS + 2] = 1.0;
        } else if self.pend != 0.0 && self.qty == 0.0 {
            // a resting entry (a limit, a stop or a stop-limit): at the open on a gap (the open reference), else at
            // its level (the bar's volume)
            let side = self.pend;
            // design 0038: from an expiry on it rests, and neither fills nor triggers until the next contract is held
            let mut raw = if self.expired { NAN } else { self.rest_fill(o, h, l) };
            if acct && !raw.is_nan() && self.refuse_entry(t_acct) {
                raw = NAN; // design 0037: it stays resting, and fills only once entries are allowed again
            }
            let w = if raw == o { w_open } else { w_bar };
            if !raw.is_nan() {
                let e = self.cash;
                self.open(side, self.worst_rest(side, raw, h, l), w, e, overflow, row);
                filled_at_open = true;
                seg = Some(if raw == o || !walks { 0 } else { path_segment(&path, raw) });
                if raw == o {
                    // filled at the open; a limit filled inside the bar holds nothing across it (D10)
                    u_open = self.qty;
                } else if !planted(Bug::LimitLevelFromOpen) {
                    start = raw; // its position exists from the limit on: the level's path starts there
                }
            }
        } else if self.scaling && self.qty != 0.0 && (!self.pend_exit || self.part_pending()) {
            // design 0036, phase 5: a part at the open, then the brackets, the legs and a resting add along the path
            if self.pend_exit {
                self.exit_part(o_close, overflow, row);
            }
            u_open = 0.0;
            if self.qty != 0.0 {
                // a stale cost keeps an add waiting, as it does an entry: it neither fills nor triggers (0039, D4)
                let waits = self.adds() && self.rests() && !self.stale_add();
                let raw = if waits { self.rest_fill(o, h, l) } else { NAN };
                let walk = Walk { path, seg: 0, start: o };
                (u_open, _) = self.scaled_bar(&bar, walk, true, raw, t_acct, true, overflow, row);
            }
            brackets = true;
        } else if self.pend_exit && self.qty != 0.0 {
            let px = self.worst(-self.qty, o_close, h, l);
            if self.close(px, if resting { REST } else { EXIT }, w_open, false, overflow, row) && acct {
                self.post_fill(o_close);
            }
            u_open = self.qty;
        } else if self.qty != 0.0 && acct {
            // design 0037: the brackets with the account level on the path
            brackets = true;
            (u_open, _) = self.account_bar(&bar, Walk { path, seg: 0, start: o }, u_open, true, false, overflow, row);
        } else if self.qty != 0.0 {
            // brackets: never on the bar the entry filled (the branches above)
            brackets = true;
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let (stop, is_liq) = if self.margin.is_some() && !planted(Bug::LiquidationOnClose) {
                self.with_level(side, self.stop)
            } else {
                (self.stop, false)
            };
            let hit = if self.worst_fill {
                let path = tv_path(o, h, l, o, ticked);
                worst_exit_at(side, &path, 0, o, stop, self.target, if path[1] == h { 1 } else { 2 })
            } else {
                tv_exit_at(side, o, h, l, stop, self.target, ticked)
            };
            if let Some((fill, why, at)) = hit {
                let why = if why == STOP && is_liq { LIQUIDATION } else { why };
                // a gap through the level fills at the open; a level crossed inside the bar, at the level
                let w = if fill == o { w_open } else { w_bar };
                if why == LIQUIDATION {
                    self.liquidate(fill, w, overflow, row);
                } else {
                    self.close(self.worst_bracket(side, fill, why, h, l), why, w, false, overflow, row);
                }
                if fill == o {
                    u_open = self.held_after_open();
                }
                if self.margin.is_some() && self.capacity.is_some() && self.qty != 0.0 {
                    // the cap cut it
                    let path = tv_path(o, h, l, c, ticked);
                    u_open = self.liquidate_rest(&path, at.saturating_sub(1), fill, fill == o, h, w_open, w_bar, u_open,
                                                 overflow, row);
                }
            }
        }
        let level_on = !(planted(Bug::LevelInactiveOnFillBar) && filled_at_open)
            && !planted(Bug::LiquidationOnClose);
        if self.scaling {
            if !brackets && self.qty != 0.0 {
                let walk = Walk { path, seg: seg.unwrap_or(0), start };
                let fill_bar = self.mgmt.fill_bar && seg.is_some();
                let (u, taken) = self.scaled_bar(&bar, walk, fill_bar, NAN, t_acct, true, overflow, row);
                u_open = u;
                if seg.is_some() {
                    path = taken.path;
                    seg = Some(taken.seg);
                }
            }
        } else if acct {
            if !brackets && self.qty != 0.0 {
                // D2: the account level acts on the fill bar too; with `path="worst"` the walk may take the other
                // order, and the rest of the bar (the best price since the fill) follows it
                let walk = Walk { path, seg: seg.unwrap_or(0), start };
                let fill_bar = self.mgmt.fill_bar && seg.is_some();
                let (u, taken) = self.account_bar(&bar, walk, u_open, false, fill_bar, overflow, row);
                u_open = u;
                if seg.is_some() {
                    path = taken.path;
                    seg = Some(taken.seg);
                }
            }
        } else if let (true, Some(k), true) = (self.mgmt.fill_bar, seg, self.qty != 0.0) {
            // design 0036, D6: the brackets act on the rest of the fill bar's path, from the fill on
            let (k, from) = if planted(Bug::FillBarPathFromOpen) { (0, o) } else { (k, start) };
            u_open = self.fill_bar_exits(&path, k, from, h, l, w_open, w_bar, u_open, overflow, row);
        } else if self.margin.is_some() && !brackets && self.qty != 0.0 && level_on {
            // design 0022 (D4): the level is active on every bar, including the one the position filled on
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let (liq, _) = self.with_level(side, NAN);
            // from the open, or from a limit's fill inside the bar: a level already passed there fills at that price
            if let Some((fill, _)) = tv_exit_fill(side, start, h, l, liq, NAN, ticked) {
                let at_open = start == o && fill == o;
                if at_open {
                    u_open = 0.0;
                }
                self.liquidate(fill, if at_open { w_open } else { w_bar }, overflow, row);
            }
        }
        if self.margin.is_some() && planted(Bug::LiquidationOnClose) && self.qty != 0.0 {
            // the bug: the level checked against the close only
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let (liq, _) = self.with_level(side, NAN);
            if (side > 0.0 && c <= liq) || (side < 0.0 && c >= liq) {
                self.liquidate(c, w_bar, overflow, row);
            }
        }
        self.pend_exit = false;

        // 2. the close: a delisting close is forced (D7)
        let moc = !on_close.is_nan() && on_close != 0.0;
        if moc && self.qty != 0.0 && !(planted(Bug::CloseSkippedAfterReversal) && self.exits == 1) {
            self.v_fill = self.v_close;
            let closed = self.close(c, CLOSE, w_bar, delist, overflow, row);
            self.v_fill = self.v_bar;
            if closed && acct {
                self.post_fill(c);
            }
        }
        if acct {
            // design 0037, §3.2 step 3: the flat-by flatten at this close, at the close's costs
            if self.series.is_some() {
                self.v_fill = if self.moc { self.v_close } else { self.field_values(t_cost, true, [s0, s1, s2, s3]) };
            }
            self.flat_close(c, t_acct, overflow, row);
            if self.series.is_some() {
                self.v_fill = self.v_bar;
            }
        }

        // design 0022, §3.2 step 4: financing, charged at the close
        if let Some(f) = self.financing {
            self.financing(&f, t, u_open, c, borrow_in, funding_in);
        }
        if acct {
            // design 0037, §3.2 steps 3 and 4: equity at the close, then the day's close
            self.account_close(c, t_acct);
        }
        // design 0036, §3.5: the best (and worst) price since the fill (on the fill bar, the path after the fill)
        let mut bar_best = NAN;
        if (self.management || self.trade) && self.qty != 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let after = seg.filter(|_| !planted(Bug::BestBeforeFill));
            bar_best = match after {
                Some(k) => path_best(side, &path, k, start),
                None => if side > 0.0 { h } else { l },
            };
            self.best = tighter(side, self.best, bar_best); // the more favourable of the two
            if self.trade {
                let worst = match after {
                    Some(k) => path_best(-side, &path, k, start),
                    None => if side > 0.0 { l } else { h },
                };
                self.t_worst = tighter(-side, self.t_worst, worst);
                self.t_bars += 1.0;
                self.t_stop = self.stop;
                self.t_target = self.shown_target();
            }
        }
        Carry { priced: true, moc, resting, bar_best }
    }

    /// The second half of a bar with prices (§3.1 of design 0036, steps 5 to 10): what its close decides for the
    /// next one, and the outputs.
    #[inline]
    fn orders(&mut self, a: &[f64; N_ARGS_MAX], carry: Carry, overflow: &mut Overflow, row: usize) {
        let [_, h, l, c, entry, exit, stop_in, target_in, limit_in, _, be_in, _, _, _, i_series, m_series, _, borrow_in,
             _, trigger_in, cancel_in, act_in, off_in, s0, s1, s2, s3, t_cost, _, _, _, _, _, size, lot, _, _, _, _,
             _, _] = *a;
        let Carry { moc, resting, bar_best, .. } = carry;
        let acct = self.acct.is_some();

        // 3. the rest (design 0021, D5): an exit due on this bar, or a rest that was pending, that left a position
        // carries it to the next open, with the brackets off and no new entry until flat
        if self.capacity.is_some() {
            if self.qty != 0.0 && (self.due || resting) {
                self.exiting = true;
                if !planted(Bug::BracketWhileExiting) {
                    self.stop = NAN;
                    self.target = NAN;
                }
                self.pinned = false;
                self.trail_on = false;
                self.floor = NAN;
            } else if self.qty == 0.0 {
                self.exiting = false;
            }
        }
        if self.mgmt.trail && self.qty != 0.0 && !self.trail_on && !self.exiting {
            // design 0036, phase 2: the trail's activation by this bar
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let act = self.level_avg(self.mgmt.act_mode, act_in, side, target_up(side), overflow, row);
            if if side > 0.0 { bar_best > act } else { bar_best < act } {
                // false for a NaN level
                self.trail_on = true;
            }
        }
        if self.exiting {
            self.pend_exit = true;
        } else if self.qty != 0.0 && self.frozen == 0.0 {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let s_on = self.stop_mode != 0.0;
            let t_on = self.target_mode != 0.0;
            // a leg that has filled has no level left to move (design 0036, D14)
            let t1 = t_on && !self.first_leg_done();
            let any_nan = (s_on && stop_in.is_nan()) || (t1 && target_in.is_nan()) || self.legs_nan(a);
            if (s_on || t_on) && !any_nan {
                let stop = if self.mgmt.trail {
                    // the ratchet (D7): a trail level that is NaN keeps the stop, and blocks nothing
                    self.trailed(side, stop_in, overflow, row)
                } else {
                    self.level_avg(self.stop_mode, stop_in, side, stop_up(side), overflow, row)
                };
                let target = if !self.pinned && t1 {
                    self.level_avg(self.target_mode, target_in, side, target_up(side), overflow, row)
                } else {
                    self.target
                };
                let (levels, bad_leg) = self.leg_targets(a, side, overflow, row);
                let invalid = bad_leg || (s_on && !self.mgmt.trail && stop.is_nan()) || (t1 && !self.pinned && target.is_nan());
                if self.tick.is_none() || !invalid {
                    if s_on {
                        self.stop = stop;
                    }
                    if t_on && !self.pinned {
                        self.target = target;
                    }
                    self.set_leg_targets(levels);
                }
            }
        } else if self.added_now() && self.qty != 0.0 && !self.mgmt.trail {
            self.replace_levels(overflow, row);
        } else if self.qty != 0.0 && self.mgmt.trail {
            // a frozen trail: the distance decided with the entry
            if self.added_now() {
                self.replace_levels(overflow, row);
            }
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            self.stop = self.trailed(side, self.trail_d, overflow, row);
        }
        if self.mgmt.be_stop && self.qty != 0.0 && !self.exiting {
            // design 0036, D8: once a bar trades beyond the trigger in the trade's favour (on the fill bar, the path
            // after the fill), the stop is floored at the entry price plus the offset, for the rest of the trade
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            let mut fired = false;
            if self.floor.is_nan() {
                let trigger = self.level_avg(self.be_mode, be_in, side, target_up(side), overflow, row);
                if if side > 0.0 { bar_best > trigger } else { bar_best < trigger } {
                    // false for a NaN trigger
                    self.floor = self.floor_level(off_in, side, overflow, row);
                    fired = true;
                }
            }
            if fired || !planted(Bug::FloorLostOnUpdate) {
                self.stop = tighter(side, self.stop, self.floor);
            }
        }
        if self.qty != 0.0 && self.be_mode != 0.0 && !self.mgmt.be_stop && !self.pinned && !self.exiting {
            let side = if self.qty > 0.0 { 1.0 } else { -1.0 };
            // reached by a fall for a long
            let trigger = self.level_avg(self.be_mode, be_in, side, stop_up(side), overflow, row);
            if if side > 0.0 { l < trigger } else { h > trigger } {
                // false for a NaN trigger
                self.target = self.avg_level(target_up(side), overflow, row);
                self.pinned = true;
            }
        }
        if self.entry_orders {
            // design 0036, §3.3: a resting entry placed at an earlier close ages by one at each close with prices,
            // and is cancelled when its age reaches `expire`; then `cancel` cancels it, before this close's request
            if self.expire != 0.0 && self.rests() {
                self.age += 1.0;
                if self.age >= self.expire || (planted(Bug::ExpiryOffByOne) && self.age + 1.0 >= self.expire) {
                    self.drop_rest();
                }
            }
            if self.rests() && !cancel_in.is_nan() && cancel_in != 0.0 {
                self.drop_rest();
            }
        }
        if self.series.is_some() {
            // design 0039, §3.3: after every fill of the bar, before this close's requests
            self.latch([s0, s1, s2, s3]);
        }
        let ins = SizeInputs { size, lot, t_cost, now: [s0, s1, s2, s3] };
        let resting_type = self.entry_type != 0.0 || self.stop_type != 0.0;
        let unborrowable = self.financing.is_some() && borrow_in.is_nan();
        let mut wants_exit = !exit.is_nan() && exit != 0.0;
        let mut part = (NAN, NAN);
        if wants_exit && self.takes_parts() {
            part = self.part_units(exit, lot);
            wants_exit = part.0 != 0.0;
        }
        if !entry.is_nan() && entry != 0.0 && !self.exiting {
            // an exit in progress finishes first (D5)
            let side = if entry > 0.0 { 1.0 } else { -1.0 };
            let mut held = if self.qty == 0.0 { 0.0 } else if self.qty > 0.0 { 1.0 } else { -1.0 };
            if self.adding(side) && (!wants_exit || resting_type) {
                held = 0.0; // design 0036, D13: an add is placed as an entry from flat is, but not over a market exit
            }
            if side < 0.0 && unborrowable
                && (resting_type || held == 0.0 || (self.policy == 1.0 && held != side)) {
                // design 0022 (D9): a NaN borrow rate at the decision close means the instrument can't be
                // borrowed: the short entry is refused (a reversal too: the long is kept), and counted
                self.out[O_REFUSED] = 1.0;
            } else if self.series.is_some() && (resting_type || held == 0.0 || (self.policy == 1.0 && held != side))
                && self.cost_refused() {
                // design 0039, D4: no entry without a valid cost, nor with one older than max_age
            } else if resting_type {
                // a limit, stop or stop-limit rests even while in a position, and fills once flat
                if self.placing(true) {
                    self.place_rest(side, limit_in, trigger_in, stop_in, target_in, c, &ins, a, overflow, row);
                }
            } else if held == 0.0 || (self.policy == 1.0 && held != side) {
                if self.placing(false) {
                    let sized = if self.sizing {
                        self.sized(side, c, stop_in, c, &ins, overflow, row)
                    } else {
                        Some((NAN, NAN, NAN))
                    };
                    if let Some(sized) = sized {
                        // design 0036, D4: an entry without a size is not placed (a reversal too)
                        self.pend = side;
                        self.pend_stop = stop_in;
                        self.pend_target = target_in;
                        (self.pend_size, self.pend_lot, self.pend_qty) = sized;
                        self.decide_legs(a);
                    }
                } else if held != 0.0 && self.armed() {
                    // design 0037: a reversal whose new leg the account rules refuse still closes the position, as
                    // a market exit at the next open
                    self.pend_exit = true;
                }
            }
        }
        if unborrowable && self.pend < 0.0 && self.rests() && !planted(Bug::ShortLimitKeptWhenUnborrowable) {
            // a short limit resting from an earlier bar can't fill while the instrument isn't borrowable (D9): the
            // rate read at this close is the one its next fill would rely on, so it is cancelled here, and counted
            self.drop_rest();
            self.out[O_REFUSED] = 1.0;
        }
        let market_entry = self.pend != 0.0 && !self.rests();
        if !market_entry && self.qty != 0.0 && wants_exit {
            self.pend_exit = true;
            if self.takes_parts() {
                self.set_part(part);
            }
        }

        let equity = self.cash + if self.qty != 0.0 { self.money_move(self.qty, c) } else { 0.0 };
        self.out[0] = self.qty;
        self.out[1] = self.avg;
        self.out[2] = self.cash;
        self.out[3] = equity;
        self.out[8] = self.pend;
        self.out[9] = if self.pend_exit { 1.0 } else { 0.0 };
        self.out[10] = self.stop;
        self.out[11] = self.target;
        self.out[13] = self.pend_limit;
        self.out[14] = if moc { 1.0 } else { 0.0 };
        if let Some(m) = self.margin {
            // read at this close: the next bar's entries and level
            self.rates(&m, i_series, m_series, c, overflow, row);
            self.out[O_LIQ] = self.liq_shown(c);
            let mm = if self.qty > 0.0 { self.m_l } else { self.m_s };
            let held = self.qty.abs() * self.pv;
            self.out[O_MAINT] = if self.qty == 0.0 {
                0.0
            } else if mm < 0.0 {
                -mm * held
            } else {
                mm * (held * self.price(c).abs())
            };
        }
        if self.financing.is_some() {
            self.out[O_FINANCING] = self.cum_funding;
            self.out[O_FINANCING + 1] = self.cum_borrow;
            self.out[O_FINANCING + 2] = self.cum_carry;
        }
        if self.entry_orders {
            self.out[O_ENTRY_ORDERS] = self.pend_trigger;
            self.out[O_ENTRY_ORDERS + 1] = self.bars_left();
        }
        if self.management {
            self.out[O_MANAGEMENT] = self.best;
            self.out[O_MANAGEMENT + 1] = self.floor;
        }
        if acct {
            self.account_outputs(equity);
        }
        if self.sizing {
            self.out[O_SIZING] = self.entry_size();
        }
        if self.scaling {
            self.show_scaling();
        }
    }

    // ------------------------------------------------ design 0039, phase 2: costs as series and timetables
    /// (S, H, fs, fh) for this bar's fills (§3.3, §3.4): a series field's value latched at the last close (a
    /// price, a tick count converted, or a percent as a fraction), a timetable's at the bar's start `t` (with
    /// `at_end`, at its last instant, for a market-on-close with `bar=`), 0 for a constant field.
    fn field_values(&self, t: f64, at_end: bool, now: [f64; 4]) -> [f64; 4] {
        let mut out = [0.0; 4];
        let Some(cs) = &self.series else { return out };
        for j in 0..4 {
            // a planted bug (design 0039, §8): the fill bar's own value, known only at its close
            let latched = if planted(Bug::SeriesReadAtFillBar) { now[j] } else { self.latched[j] };
            let v = match cs.kinds[j] {
                KIND_SERIES => latched,
                KIND_TICKS => match &self.tick {
                    Some(tick) => tick.count_to_price(latched),
                    None => NAN,
                },
                KIND_TIMETABLE => match &cs.tables[j] {
                    Some(tt) if at_end && tt.bar != 0.0 => tt.value(t + (tt.bar - 1.0)),
                    // a planted bug (design 0039, §8): every fill priced at its bar's end
                    Some(tt) if planted(Bug::TimetableAtBarEnd) && tt.bar != 0.0 => tt.value(t + (tt.bar - 1.0)),
                    Some(tt) => tt.value(t),
                    None => NAN,
                },
                _ => continue,
            };
            out[j] = if j >= 2 { v / 100.0 } else { v };
        }
        out
    }

    /// At each close with prices, after the bar's fills (§3.3): each series field latches a valid value (finite,
    /// at least 0, a percent below 100); an invalid one keeps the last valid value and ages it; before any valid
    /// value nothing moves (warm-up).
    fn latch(&mut self, v: [f64; 4]) {
        let mut held = 0.0;
        for (j, &x) in v.iter().enumerate() {
            if !self.is_series(j) {
                continue;
            }
            let valid = (0.0..f64::INFINITY).contains(&x) && (j < 2 || x < 100.0);
            // a planted bug (design 0039, §8): an invalid value latched as 0
            let (valid, x) = if planted(Bug::InvalidLatchedAsZero) && !valid { (true, 0.0) } else { (valid, x) };
            if valid {
                self.latched[j] = x;
                self.seen[j] = true;
                self.ages[j] = 0.0;
            } else if self.seen[j] || planted(Bug::WarmupCountedAsHeld) {
                self.ages[j] += 1.0;
                held += 1.0;
            }
        }
        self.out[O_COST_COUNTS] = held;
    }

    /// Whether this close's entry is refused (D4): a series field has had no valid value yet (W0971), or a
    /// latched value is older than `max_age` (W0972); counted.
    fn cost_refused(&mut self) -> bool {
        if (0..4).any(|j| self.is_series(j) && !self.seen[j]) {
            self.out[O_COST_COUNTS + 1] = 1.0;
            return true;
        }
        if self.stale() {
            self.out[O_COST_COUNTS + 2] = 1.0;
            return true;
        }
        false
    }

    /// Whether a series field's latched value is older than `max_age` (D4); false without cost series.
    #[inline]
    fn stale(&self) -> bool {
        let max_age = self.series.as_ref().map_or(0.0, |cs| cs.max_age);
        max_age != 0.0 && (0..4).any(|j| self.is_series(j) && self.ages[j] > max_age)
    }

    // ------------------------------------------------ design 0036, phase 1: stop entries, expiry and cancel
    /// Whether the pending entry is a resting one (a limit, a stop or a stop-limit), not a market entry.
    #[inline]
    fn rests(&self) -> bool {
        self.pend != 0.0 && !(self.pend_limit.is_nan() && self.pend_trigger.is_nan())
    }

    #[inline]
    fn drop_rest(&mut self) {
        self.pend = 0.0;
        self.pend_limit = NAN;
        self.pend_trigger = NAN;
    }

    /// The bars a resting entry may still fill on (`expire - age`), NaN without one or without `expire`.
    #[inline]
    fn bars_left(&self) -> f64 {
        if self.expire != 0.0 && self.rests() { self.expire - self.age } else { NAN }
    }

    /// The raw fill price of the resting entry on this bar (§3.2), or NaN. Mirrors `Broker._rest_fill`.
    fn rest_fill(&mut self, o: f64, h: f64, l: f64) -> f64 {
        let (side, mut stop, lim) = (self.pend, self.pend_trigger, self.pend_limit);
        let buy = side > 0.0;
        if planted(Bug::StopLimitAboveCap) && buy && !stop.is_nan() && !lim.is_nan() && o > lim {
            return o; // filled at the gapped open, above its cap
        }
        if !stop.is_nan() && !lim.is_nan() && (if buy { o > lim } else { o < lim }) {
            // triggered: from here on a limit at `lim`
            if !planted(Bug::StopLimitForgetsTrigger) {
                self.pend_trigger = NAN;
            }
            stop = NAN;
        }
        if stop.is_nan() {
            // a limit
            return if buy {
                if o <= lim { o } else if l <= lim { lim } else { NAN }
            } else if o >= lim {
                o
            } else if h >= lim {
                lim
            } else {
                NAN
            };
        }
        let gap = if planted(Bug::GapAtTheLevel) { stop } else { o };
        if buy {
            if o >= stop { gap } else if h >= stop { stop } else { NAN }
        } else if o <= stop {
            gap
        } else if l <= stop {
            stop
        } else {
            NAN
        }
    }

    /// This close's resting entry request (§3.2). Mirrors `Broker._place_rest`.
    #[allow(clippy::too_many_arguments)]
    fn place_rest(&mut self, side: f64, limit_in: f64, trigger_in: f64, stop_in: f64, target_in: f64, c: f64,
                  ins: &SizeInputs, a: &[f64; N_ARGS_MAX], overflow: &mut Overflow, row: usize) {
        let mut stop = NAN;
        if self.stop_type != 0.0 {
            // a buy stop is reached by a rise, a sell stop by a fall
            let up = (side > 0.0) != planted(Bug::BuyStopRoundedDown);
            stop = if self.stop_type == 2.0 { trigger_in } else { self.round_level(trigger_in, up, overflow, row) };
        }
        let mut lim = NAN;
        if self.entry_type != 0.0 {
            // a buy limit is reached by a fall, a sell limit by a rise
            lim = if self.entry_type == 2.0 { limit_in } else { self.round_level(limit_in, stop_up(side), overflow, row) };
        }
        if self.stop_type != 0.0 && self.entry_type != 0.0 && stop.is_finite() && !lim.is_nan() {
            let s_px = if self.stop_type == 2.0 { self.price(trigger_in) } else { trigger_in };
            let l_px = if self.entry_type == 2.0 { self.price(limit_in) } else { limit_in };
            if if side > 0.0 { l_px < s_px } else { l_px > s_px } {
                self.out[O_ENTRY_ORDERS + 2] = 1.0;
                return;
            }
            if if side > 0.0 { lim < stop } else { lim > stop } {
                lim = stop; // only the rounding crossed them
            }
        }
        // a stop level that is NaN or infinite places nothing (an infinite one could never be reached); a limit keeps
        // 0014's rule (NaN places nothing), so a stop-limit with an infinite cap off a grid is a plain stop
        if (self.stop_type != 0.0 && !stop.is_finite()) || (self.entry_type != 0.0 && lim.is_nan()) {
            return;
        }
        if self.sizing {
            // design 0036, §3.6: sized at its own level (a stop-limit at its stop)
            let level = if self.stop_type == 0.0 { lim } else { stop };
            let Some(sized) = self.sized(side, level, stop_in, c, ins, overflow, row) else { return };
            (self.pend_size, self.pend_lot, self.pend_qty) = sized;
        }
        self.pend = side;
        self.pend_limit = lim;
        self.pend_trigger = stop;
        self.pend_stop = stop_in;
        self.pend_target = target_in;
        self.decide_legs(a);
        self.age = 0.0;
    }
}

// Which way each level rounds, for a position or entry on `side`: the way price
// must move to reach it. A long's stop (a sell stop), break-even trigger and
// entry limit (a buy limit) are reached by a fall; its target (a sell limit) by
// a rise. A short's are the mirror image.
#[inline]
fn stop_up(side: f64) -> bool {
    side < 0.0
}

#[inline]
fn target_up(side: f64) -> bool {
    side > 0.0
}

/// The tighter of two stop levels for a position on `side` (the higher for a long); a NaN is no level. Mirrors
/// `Broker._tighter`.
#[inline]
fn tighter(side: f64, a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if side > 0.0 {
        if b > a { b } else { a }
    } else if b < a {
        b
    } else {
        a
    }
}

#[cfg(test)]
// `side * (adv + impact)` with side -1 is written as §3.1 writes it
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable, clippy::neg_multiply)]
mod tests {
    use super::*;

    /// units(1), no costs, a limit entry (`entry_type` 1), a relative target
    /// and break-even trigger (mode 2), and the market-on-close flag.
    fn limit_broker() -> Broker {
        let p = [0.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 1.0];
        Broker::new(&[0; N_ARGS], &p).unwrap()
    }

    fn bar(b: &mut Broker, ohlc: [f64; 4], entry: f64, limit: f64, moc: f64) -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        b.step(&[o, h, l, c, entry, 0.0, NAN, 0.01, limit, moc, -0.005]);
        b.out
    }

    #[test]
    fn limit_entry_rests_then_fills_at_the_limit_or_the_open() {
        let mut b = limit_broker();
        assert_eq!(bar(&mut b, [100.0, 101.0, 98.0, 100.0], 1.0, 99.0, 0.0)[13], 99.0); // not on its own bar
        assert!(bar(&mut b, [100.0, 100.5, 99.5, 100.0], 0.0, NAN, 0.0)[4].is_nan());
        assert_eq!(bar(&mut b, [99.5, 100.0, 98.5, 99.0], 0.0, NAN, 0.0)[4], 99.0); // touched
        let mut g = limit_broker();
        bar(&mut g, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        assert_eq!(bar(&mut g, [97.0, 98.0, 96.0, 97.5], 0.0, NAN, 0.0)[4], 97.0); // gap: the open
    }

    #[test]
    fn market_on_close_and_break_even() {
        let mut b = limit_broker();
        bar(&mut b, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        let out = bar(&mut b, [99.5, 100.0, 98.0, 99.5], 0.0, NAN, 1.0); // fills at 99, out at the close
        assert_eq!((out[4], out[5], out[6], out[7], out[0]), (99.0, 99.5, CLOSE, 0.5, 0.0));
        let mut e = limit_broker();
        bar(&mut e, [100.0, 101.0, 99.5, 100.0], 1.0, 99.0, 0.0);
        let out = bar(&mut e, [99.5, 99.6, 98.4, 98.6], 0.0, NAN, 0.0); // 98.4 < 99 * 0.995: break-even
        assert_eq!(out[11], 99.0);
        let out = bar(&mut e, [98.6, 99.2, 98.5, 99.0], 0.0, NAN, 0.0);
        assert_eq!((out[5], out[6]), (99.0, TARGET));
    }

    #[test]
    fn levels_round_the_way_price_must_move_to_reach_them() {
        // TradingView's broker at tick 0.01 (design 0002, D7): (asked, up, ticks)
        let cent = TickScale::new(1, 100).unwrap();
        let mut overflow = Overflow::default();
        for (asked, up, ticks) in [
            (718.755, true, 71876.0),       // buy stop, a tie
            (718.845, true, 71885.0),       // buy stop, a tie
            (26247.763, true, 2624777.0),   // buy stop
            (718.645, false, 71864.0),      // buy limit, a tie
            (718.843, true, 71885.0),       // sell limit
            (718.647, false, 71864.0),      // sell stop
            (100.22999999999999, false, 10023.0), // float noise below the grid: snapped, not floored
            (106.47000000000001, true, 10647.0),  // float noise above the grid: snapped, not ceiled
            (-718.645, true, -71864.0),
            (-718.645, false, -71865.0),
        ] {
            assert_eq!(cent.level_to_ticks(asked, up, &mut overflow, 0), ticks, "{asked} up={up}");
        }
        assert!(cent.level_to_ticks(NAN, true, &mut overflow, 0).is_nan());
        assert_eq!(overflow.count, 0);
        assert!(cent.level_to_ticks(1e300, true, &mut overflow, 0).is_nan());
        assert_eq!(overflow.count, 1);
    }

    #[test]
    fn extreme_tick_counts_do_not_overflow() {
        // on a tick grid, a raw stop level (mode 3) and the close are tick
        // counts fed as given: any bits must not overflow the integer maths
        // (design 0006, D6; in a debug build an overflow is a panic)
        let p = [0.0, 3.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for extreme in [-1e300, 1e300, f64::MIN, f64::MAX, -9.3e18, 9.3e18] {
            let mut b = Broker::with_ticks(&[0; N_ARGS], &p, TickScale::new(1, 100)).unwrap();
            let bar = |b: &mut Broker, px: f64, entry: f64, stop: f64| {
                b.step(&[px, px, px, px, entry, 0.0, stop, NAN, NAN, 0.0, NAN]);
                b.out
            };
            bar(&mut b, -100.0, 1.0, extreme); // enter long, risk sized against the stop
            bar(&mut b, -100.0, 0.0, extreme);
            let out = bar(&mut b, extreme, 0.0, extreme); // marked to an extreme close
            assert!(!out[3].is_nan() || out[0] == 0.0, "{extreme}: {out:?}");
        }
    }

    #[test]
    fn a_reversing_limit_entry_is_refused_and_reverse_with_market_on_close_has_two_slots() {
        // design 0016: a reversing limit entry is refused in every IR version (§3.4) ...
        let mut p = [0.0, 0.0, 1.0, 1.0, 10_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        p[0] = 1.0;
        let e = Broker::new(&[0; N_ARGS], &p).unwrap_err();
        assert!(e.contains("reversing limit entry"), "{e}");
        // ... and "reverse" with a market-on-close argument has a second exit slot, from IR 10 (D3, D7)
        p[12] = 0.0;
        p[14] = 1.0;
        let b = Broker::new(&[0; N_ARGS], &p).unwrap();
        assert_eq!(b.n_out(), 18);
        assert!(b.check_version(TWO_EXITS_VERSION).is_ok());
        let e = b.check_version(TWO_EXITS_VERSION - 1).unwrap_err();
        assert!(e.contains("needs IR 10 or later (this file is IR 9)"), "{e}");
        for (policy, moc) in [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)] {
            p[0] = policy;
            p[14] = moc;
            let b = Broker::new(&[0; N_ARGS], &p).unwrap();
            assert_eq!(b.n_out(), N_OUT_ONE_EXIT);
            assert!(b.check_version(1).is_ok());
        }
    }

    /// `tests/test_two_exits.py`'s hand case: units(3), commission 0.07% +
    /// 0.013 per unit + 0.7 per order, slippage 0.03, the "reverse" policy and
    /// a market-on-close argument.
    fn flip_on_close() -> Broker {
        let p = [1.0, 0.0, 3.0, 1.0, 10_000.0, 0.03, 0.07 / 100.0, 0.013, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        Broker::new(&[0; N_ARGS], &p).unwrap()
    }

    #[test]
    fn a_reversal_then_a_market_on_close_fills_both_slots() {
        // (open, high, low, close, entry, on_close): long at bar 1's open, reversed at bar 2's open and the
        // short closed at bar 2's close
        let rows = [[100.1, 100.9, 99.7, 100.3, 1.0, 0.0], [100.37, 101.9, 100.2, 101.71, -1.0, 0.0],
                    [101.21, 101.5, 98.6, 98.83, 0.0, 1.0], [99.0, 99.5, 98.5, 99.2, 0.0, 0.0]];
        let mut b = flip_on_close();
        let mut outs = Vec::new();
        for [o, h, l, c, entry, moc] in rows {
            b.step(&[o, h, l, c, entry, 0.0, NAN, NAN, NAN, moc, NAN]);
            outs.push(b.out);
        }
        // design 0016, §3.1's arithmetic, written out
        let (a, q, cap) = (0.03, 3.0, 10_000.0);
        let comm = |px: f64| ((q * 1.0) * px) * (0.07 / 100.0) + q * 0.013 + 0.7;
        let e1 = rows[1][0] + a;
        let cash1 = cap - comm(e1);
        let x1 = rows[2][0] - a;
        let pnl1 = (q * 1.0) * (x1 - e1) - comm(x1);
        let e2 = rows[2][0] - a;
        let x2 = rows[2][3] + a;
        let pnl2 = (-q * 1.0) * (x2 - e2) - comm(x2);
        let cash2 = ((cash1 + pnl1) - comm(e2)) + pnl2;
        assert_eq!(outs[1][2], cash1);
        let o = outs[2];
        assert_eq!((o[5], o[6], o[7]), (x1, REVERSE, pnl1 - comm(e1)));
        assert_eq!((o[4], o[12]), (e2, -3.0));
        assert_eq!((o[15], o[16], o[17]), (x2, CLOSE, pnl2 - comm(e2)));
        assert_eq!((o[0], o[2], o[3]), (0.0, cash2, cash2));
        for (t, o) in outs.iter().enumerate().filter(|(t, _)| *t != 2) {
            assert!(o[15].is_nan() && o[16] == 0.0 && o[17].is_nan(), "bar {t}: {o:?}");
        }
    }

    // ---------------------------------------------------------- planted bugs (design 0016, §6)

    /// `tests/golden/v10_reverse_on_close`: Python's bits through both schedules.
    fn single_golden_mismatch() -> Option<String> {
        golden_mismatch("v10_reverse_on_close")
    }

    /// A single-instrument golden file: Python's bits through both schedules.
    fn golden_mismatch(name: &str) -> Option<String> {
        let dir = crate::panel_tests::golden_dir();
        let program = crate::Program::load(dir.join(format!("{name}.weir-ir"))).unwrap();
        let text = std::fs::read_to_string(dir.join(format!("{name}.golden"))).unwrap();
        let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let n_in = program.inputs().len();
        let (mut cols, mut want): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![Vec::new(); n_in], Vec::new());
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let (ins, outs) = line.split_once("->").unwrap();
            for (c, v) in cols.iter_mut().zip(ins.split_whitespace()) {
                c.push(hex(v));
            }
            want.push(outs.split_whitespace().map(hex).collect());
        }
        let (t, k) = (want.len(), program.outputs().len());
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut batch = vec![0.0; t * k];
        program.backtest(&refs, &mut batch).unwrap();
        let mut stream = program.stream();
        let mut live = vec![0.0; k];
        for (r, row) in want.iter().enumerate() {
            let ins: Vec<f64> = cols.iter().map(|c| c[r]).collect();
            stream.update_into(&ins, &mut live).unwrap();
            for (j, &w) in row.iter().enumerate() {
                let got = [batch[j * t + r], live[j]];
                if !got.iter().all(|&g| crate::panel_tests::same(g, w)) {
                    return Some(format!("{name}: output {j} at row {r}: {got:?} != {w}"));
                }
            }
        }
        None
    }

    /// Both two-exit goldens: one instrument, and the panel among the panel goldens.
    fn two_exit_goldens_mismatch() -> Option<String> {
        single_golden_mismatch().or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_second_exit_over_slot_1_is_caught() {
        crate::panel_tests::assert_caught(Bug::SecondExitOverSlot1, two_exit_goldens_mismatch);
        crate::panel_tests::assert_caught(Bug::SecondExitOverSlot1, single_golden_mismatch);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_close_skipped_after_a_reversal_is_caught() {
        crate::panel_tests::assert_caught(Bug::CloseSkippedAfterReversal, single_golden_mismatch);
        crate::panel_tests::assert_caught(Bug::CloseSkippedAfterReversal, crate::panel_tests::check_goldens);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_reversal_charged_the_new_entrys_commission_is_caught() {
        crate::panel_tests::assert_caught(Bug::ReversalChargedNewEntry, single_golden_mismatch);
        crate::panel_tests::assert_caught(Bug::ReversalChargedNewEntry, crate::panel_tests::check_goldens);
    }

    // ---------------------------------------------------------- capacity (design 0021)

    /// The 15 params: a policy, units of `size`, $1M, commission per order `c_order`, absolute stops (mode 1).
    fn params(policy: f64, size: f64, c_order: f64) -> [f64; N_PARAMS] {
        [policy, 0.0, size, 1.0, 1_000_000.0, 0.0, 0.0, 0.0, c_order, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    fn cap_broker(p: [f64; N_PARAMS], tick: Option<TickScale>, cap: f64, k: f64) -> Broker {
        Broker::with_options(&[0; N_ARGS_CAPACITY], &p, tick, Some(Capacity::new(cap, k, 0.0).unwrap())).unwrap()
    }

    /// One bar: OHLC, the entry side, a stop level, the market-on-close flag, the open reference (its value at
    /// the decision bar), the bar's volume and the delisting flag.
    #[allow(clippy::too_many_arguments)]
    fn cap_bar(b: &mut Broker, ohlc: [f64; 4], entry: f64, stop: f64, moc: f64, open_ref: f64, volume: f64,
               delist: f64) -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        b.step(&[o, h, l, c, entry, 0.0, stop, NAN, NAN, moc, NAN, open_ref, volume, delist]);
        b.out
    }

    fn flat(px: f64) -> [f64; 4] {
        [px; 4]
    }

    const INF: f64 = f64::INFINITY;

    /// `Some(message)` unless `a == b`, bit for bit (NaN matches NaN).
    fn differs(what: &str, a: f64, b: f64) -> Option<String> {
        (!crate::panel_tests::same(a, b)).then(|| format!("{what}: {a:?} != {b:?}"))
    }

    /// §3.2: 2,500 requested at $4.00 on a cent grid, the decision bar traded 12,000, cap 10%, k = 0.02: 1,200
    /// fill, impact 4.00 * 0.02 * sqrt(0.1) = 2.53 ticks, rounded up to 3: $4.03. The rest is cancelled.
    fn capped_entry_on_a_cent_grid() -> Option<String> {
        let mut b = cap_broker(params(0.0, 2_500.0, 0.0), TickScale::new(1, 100), 0.1, 0.02);
        cap_bar(&mut b, flat(400.0), 1.0, NAN, 0.0, NAN, 1e9, 0.0);
        let o = cap_bar(&mut b, flat(400.0), 0.0, NAN, 0.0, 12_000.0, 1e9, 0.0);
        differs("entry_req", o[18], 2_500.0)
            .or_else(|| differs("entry_qty", o[12], 1_200.0))
            .or_else(|| differs("entry_price (ticks)", o[4], 403.0))
            .or_else(|| differs("impact ($)", o[21], (1_200.0 * (3.0 * 1.0)) / 100.0))
            .or_else(|| differs("position", o[0], 1_200.0))
            .or_else(|| differs("next_entry", cap_bar(&mut b, flat(400.0), 0.0, NAN, 0.0, 1e9, 1e9, 0.0)[12], NAN))
    }

    /// §3.2: 1,200 held, the stop at $3.90 crossed inside a bar that trades 8,000: 800 fill at the level less its
    /// impact, reason stop; the 400 left are carried and fill at the next open against the stop bar's volume
    /// (the decision bar's), reason rest. The entry commission goes in the slot that brings the position to 0.
    fn carried_stop() -> Option<String> {
        let mut b = cap_broker(params(0.0, 1_200.0, 1.5), None, 0.1, 0.02);
        cap_bar(&mut b, flat(4.0), 1.0, NAN, 0.0, NAN, INF, 0.0);
        let o = cap_bar(&mut b, flat(4.0), 0.0, 3.90, 0.0, INF, INF, 0.0);
        if let Some(m) = differs("entry", o[12], 1_200.0).or_else(|| differs("stop", o[10], 3.90)) {
            return Some(m);
        }
        let o = cap_bar(&mut b, [3.95, 3.96, 3.88, 3.89], 1.0, 3.90, 0.0, 1e9, 8_000.0, 0.0);
        let px1 = 3.90 + -1.0 * (0.0 + 3.90 * (0.02 * (800.0f64 / 8_000.0).sqrt()));
        let pnl1 = (800.0 * 1.0) * (px1 - 4.0) - 1.5;
        let m = differs("stop qty", o[19], -800.0)
            .or_else(|| differs("stop price", o[5], px1))
            .or_else(|| differs("stop reason", o[6], STOP))
            .or_else(|| differs("stop pnl (no entry commission yet)", o[7], pnl1))
            .or_else(|| differs("position", o[0], 400.0))
            .or_else(|| differs("rest pending", o[9], 1.0))
            .or_else(|| differs("no stop while exiting", o[10], NAN))
            .or_else(|| differs("no entry placed while exiting", o[8], 0.0));
        if m.is_some() {
            return m;
        }
        let o = cap_bar(&mut b, [3.85, 3.86, 3.70, 3.71], 0.0, 3.90, 0.0, 8_000.0, 1e9, 0.0);
        let px2 = 3.85 + -1.0 * (0.0 + 3.85 * (0.02 * (400.0f64 / 8_000.0).sqrt()));
        let pnl2 = ((400.0 * 1.0) * (px2 - 4.0) - 1.5) - 1.5;
        differs("rest qty", o[19], -400.0)
            .or_else(|| differs("rest price", o[5], px2))
            .or_else(|| differs("rest reason", o[6], REST))
            .or_else(|| differs("rest pnl (with the entry commission)", o[7], pnl2))
            .or_else(|| differs("flat", o[0], 0.0))
    }

    /// §3.2: long 300, a sell pending, the decision bar traded 5,000, cap 10%, k = 0.01, open $10: the close leg
    /// fills 300 (u = 300); the short entry asks for 500 and gets the 200 left, at the bar's total participation.
    /// With a decision volume of 2,000 the close leg fills only 200: the entry is cancelled and 100 carried.
    fn reversals() -> Option<String> {
        let start = |open_ref: f64| {
            let mut b = cap_broker(params(1.0, 500.0, 0.0), None, 0.1, 0.01);
            cap_bar(&mut b, flat(10.0), 1.0, NAN, 0.0, NAN, 1e9, 0.0);
            let o = cap_bar(&mut b, flat(10.0), -1.0, NAN, 0.0, 3_000.0, 1e9, 0.0);
            let o2 = cap_bar(&mut b, flat(10.0), 0.0, NAN, 0.0, open_ref, 1e9, 0.0);
            (b, o, o2)
        };
        let (_, o1, o) = start(5_000.0);
        let avg = 10.0 + 1.0 * (0.0 + 10.0 * (0.01 * (300.0f64 / 3_000.0).sqrt()));
        let x = 10.0 + -1.0 * (0.0 + 10.0 * (0.01 * (300.0f64 / 5_000.0).sqrt()));
        let e = 10.0 + -1.0 * (0.0 + 10.0 * (0.01 * (500.0f64 / 5_000.0).sqrt()));
        let m = differs("first entry", o1[12], 300.0)
            .or_else(|| differs("first entry price", o1[4], avg))
            .or_else(|| differs("close leg", o[19], -300.0))
            .or_else(|| differs("close leg price", o[5], x))
            .or_else(|| differs("close leg reason", o[6], REVERSE))
            .or_else(|| differs("new entry request", o[18], -500.0))
            .or_else(|| differs("new entry", o[12], -200.0))
            .or_else(|| differs("new entry price", o[4], e))
            .or_else(|| differs("position", o[0], -200.0));
        if m.is_some() {
            return m;
        }
        let (mut b, _, o) = start(2_000.0);
        let m = differs("partial close leg", o[19], -200.0)
            .or_else(|| differs("entry cancelled, its request kept", o[18], -500.0))
            .or_else(|| differs("no new entry", o[12], NAN))
            .or_else(|| differs("position", o[0], 100.0))
            .or_else(|| differs("rest pending", o[9], 1.0))
            .or_else(|| differs("entry not pending", o[8], 0.0));
        if m.is_some() {
            return m;
        }
        let o = cap_bar(&mut b, flat(10.0), -1.0, NAN, 0.0, 1e9, 1e9, 0.0);
        differs("rest", o[19], -100.0).or_else(|| differs("rest reason", o[6], REST))
            .or_else(|| differs("flat", o[0], 0.0))
    }

    /// D3 and D7: a market-on-close on a bar with volume 0 fills nothing (its slot shows the reason and a 0
    /// quantity) and is carried; a delisting close is forced, its impact at a participation of 1: k * price.
    fn closes_on_a_bar_without_volume() -> Option<String> {
        let mut b = cap_broker(params(0.0, 100.0, 0.0), None, 0.1, 0.02);
        cap_bar(&mut b, flat(20.0), 1.0, NAN, 0.0, NAN, INF, 0.0);
        cap_bar(&mut b, flat(20.0), 0.0, NAN, 0.0, INF, INF, 0.0);
        let o = cap_bar(&mut b, flat(20.0), 0.0, NAN, 1.0, INF, 0.0, 0.0);
        let m = differs("starved close: reason", o[6], CLOSE)
            .or_else(|| differs("starved close: qty", o[19], 0.0))
            .or_else(|| differs("starved close: no price", o[5], NAN))
            .or_else(|| differs("starved close: no pnl", o[7], NAN))
            .or_else(|| differs("still held", o[0], 100.0))
            .or_else(|| differs("carried", o[9], 1.0));
        if m.is_some() {
            return m;
        }
        // the rest at the next open reads that bar's volume, 0: starved again; then the delisting close is forced
        let o = cap_bar(&mut b, flat(20.0), 0.0, NAN, 1.0, 0.0, NAN, 1.0);
        let px = 20.0 + -1.0 * (0.0 + 20.0 * (0.02 * 1.0f64.sqrt()));
        differs("rest starved", o[19], 0.0)
            .or_else(|| differs("rest reason", o[6], REST))
            .or_else(|| differs("forced close", o[20], -100.0))
            .or_else(|| differs("forced close price", o[15], px))
            .or_else(|| differs("forced reason", o[16], CLOSE))
            .or_else(|| differs("impact", o[21], (100.0 * 1.0) * (20.0 * (0.02 * 1.0f64.sqrt()))))
            .or_else(|| differs("flat", o[0], 0.0))
    }

    /// On a tick grid, impact is whole ticks rounded up after 0002's snap: a hair (2^-40) over 2 ticks is 2,
    /// 2.0001 ticks and 2.4 ticks are 3.
    fn ticked_impact_rounding() -> Option<String> {
        let impact = |k: f64| {
            let b = cap_broker(params(0.0, 1.0, 0.0), TickScale::new(1, 100), 0.5, k);
            // a raw price of 100 ticks of 0.01 ($1.00) and a participation of 1 (no usable volume): k dollars
            b.impact(&b.capacity.unwrap(), 100.0, NAN, 1.0, &mut Overflow::default(), 0)
        };
        differs("2 + 2^-40", impact(0.02 * (1.0 + 2f64.powi(-40))), 2.0)
            .or_else(|| differs("2.4", impact(0.024), 3.0))
            .or_else(|| differs("2.0001", impact(0.020001), 3.0))
            .or_else(|| differs("2", impact(0.02), 2.0))
    }

    /// D10: an entry is sized from the price without impact (notional $10,000 at $10: 1,000 requested).
    fn sized_without_impact() -> Option<String> {
        let mut p = params(0.0, 10_000.0, 0.0);
        p[1] = 1.0; // notional
        let mut b = cap_broker(p, None, 1.0, 0.1);
        cap_bar(&mut b, flat(10.0), 1.0, NAN, 0.0, NAN, 1e9, 0.0);
        let o = cap_bar(&mut b, flat(10.0), 0.0, NAN, 0.0, 4_000.0, 1e9, 0.0);
        differs("request", o[18], 1_000.0).or_else(|| differs("filled", o[12], 1_000.0))
    }

    /// D3: NaN, zero and negative volume give no fill even with no cap; `+inf` lifts the cap and the impact.
    fn reference_volumes() -> Option<String> {
        for (w, want, cap) in [(NAN, NAN, 0.5), (0.0, NAN, INF), (-5.0, NAN, 0.5), (INF, 700.0, 0.01)] {
            let mut b = cap_broker(params(0.0, 700.0, 0.0), None, cap, 0.05);
            cap_bar(&mut b, flat(10.0), 1.0, NAN, 0.0, NAN, 1e9, 0.0);
            let o = cap_bar(&mut b, flat(10.0), 0.0, NAN, 0.0, w, 1e9, 0.0);
            if let Some(m) = differs(&format!("volume {w}: entry"), o[12], want)
                .or_else(|| differs(&format!("volume {w}: request"), o[18], 700.0))
                .or_else(|| (w == INF).then(|| differs("+inf: no impact", o[4], 10.0)).flatten()) {
                return Some(m);
            }
        }
        None
    }

    /// A forced fill (a delisting close) on a volume so small that `u / W` overflows takes D3's participation
    /// floor of 1, as volume 0 does; `k = 0` is no impact at all (never `0 * inf`). A very large finite
    /// participation (W = 1e-300) is taken literally.
    fn forced_fills_on_tiny_volumes() -> Option<String> {
        for (w, k) in [(5e-324, 0.0), (5e-324, 0.02), (1e-300, 0.0), (1e-300, 0.02), (0.0, 0.02)] {
            let mut b = cap_broker(params(0.0, 1_000.0, 0.0), None, 0.1, k);
            cap_bar(&mut b, flat(10.0), 1.0, NAN, 0.0, NAN, INF, 0.0);
            cap_bar(&mut b, flat(10.0), 0.0, NAN, 0.0, INF, INF, 0.0);
            let o = cap_bar(&mut b, flat(10.0), 0.0, NAN, 1.0, INF, w, 1.0);
            let part = 1_000.0 / w;
            let part = if w > 0.0 && part.is_finite() { part } else { 1.0 };
            let imp = if k == 0.0 { 0.0 } else { 10.0 * (k * part.sqrt()) };
            let px = 10.0 + -1.0 * (0.0 + imp);
            let m = differs(&format!("W {w:e}, k {k}: price"), o[5], px)
                .or_else(|| differs(&format!("W {w:e}, k {k}: qty"), o[19], -1_000.0))
                .or_else(|| differs(&format!("W {w:e}, k {k}: flat"), o[0], 0.0))
                .or_else(|| (!o[2].is_finite()).then(|| format!("W {w:e}, k {k}: cash {}", o[2])));
            if m.is_some() {
                return m;
            }
        }
        None
    }

    /// A resting limit entry gapped through at the open fills at the open against the open reference (known at
    /// the decision); one touched inside the bar fills at its limit against the bar's own volume (D1).
    fn limit_entries() -> Option<String> {
        let mut p = params(0.0, 500.0, 0.0);
        p[12] = 1.0; // an absolute limit
        for (ohlc, open_ref, volume, want_px, want_qty) in [
            ([9.0, 9.2, 8.9, 9.1], 2_000.0, 1e9, 9.0, 200.0),  // gapped through: the open reference's 10%
            ([10.0, 10.0, 9.4, 9.8], 1e9, 3_000.0, 9.5, 300.0), // touched: the bar's own volume's 10%
        ] {
            let mut b = cap_broker(p, None, 0.1, 0.0);
            let [o, h, l, c] = [10.0; 4];
            b.step(&[o, h, l, c, 1.0, 0.0, NAN, NAN, 9.5, 0.0, NAN, NAN, 1e9, 0.0]);
            let [o, h, l, c] = ohlc;
            b.step(&[o, h, l, c, 0.0, 0.0, NAN, NAN, NAN, 0.0, NAN, open_ref, volume, 0.0]);
            let m = differs(&format!("limit {ohlc:?}: price"), b.out[4], want_px)
                .or_else(|| differs(&format!("limit {ohlc:?}: qty"), b.out[12], want_qty))
                .or_else(|| differs(&format!("limit {ohlc:?}: request"), b.out[18], 500.0));
            if m.is_some() {
                return m;
            }
        }
        None
    }

    fn hand_mismatch() -> Option<String> {
        capped_entry_on_a_cent_grid()
            .or_else(forced_fills_on_tiny_volumes)
            .or_else(limit_entries)
            .or_else(carried_stop)
            .or_else(reversals)
            .or_else(closes_on_a_bar_without_volume)
            .or_else(ticked_impact_rounding)
            .or_else(sized_without_impact)
            .or_else(reference_volumes)
    }

    #[test]
    fn capacity_hand_cases() {
        assert_eq!(hand_mismatch(), None);
    }

    /// The hand cases, the single golden and the panel golden (sleeves, delistings forced over the cap).
    fn capacity_mismatch() -> Option<String> {
        hand_mismatch()
            .or_else(|| golden_mismatch("v15_capacity"))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_capacity_goldens_hold() {
        assert_eq!(golden_mismatch("v15_capacity"), None);
        assert_eq!(crate::panel_tests::check_goldens(), None);
    }

    #[test]
    fn a_capacity_broker_has_22_outputs_and_saves_exiting() {
        let mut b = cap_broker(params(0.0, 1_200.0, 0.0), None, 0.1, 0.0);
        assert_eq!(b.n_out(), N_OUT_CAPACITY);
        assert!(b.check_version(CAPACITY_VERSION).is_ok());
        let e = b.check_version(CAPACITY_VERSION - 1).unwrap_err();
        assert!(e.contains("needs IR 15 or later (this file is IR 14)"), "{e}");
        cap_bar(&mut b, flat(4.0), 1.0, NAN, 0.0, NAN, INF, 0.0);
        cap_bar(&mut b, flat(4.0), 0.0, 3.9, 0.0, INF, INF, 0.0);
        cap_bar(&mut b, [3.95, 3.96, 3.88, 3.89], 0.0, 3.9, 0.0, 1e9, 8_000.0, 0.0); // a rest pending
        let mut bytes = [0u8; 256];
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        let mut plain = Writer::new(&mut []);
        Broker::new(&[0; N_ARGS], &params(0.0, 1.0, 0.0)).unwrap().save(&mut plain);
        assert_eq!(n, plain.written() + 1, "one more byte: `exiting`");
        assert_eq!(bytes[n - 1], 1, "`exiting` is set");
        let mut again = cap_broker(params(0.0, 1_200.0, 0.0), None, 0.1, 0.0);
        again.load(&mut Reader::body(&bytes[..n])).unwrap();
        let a = cap_bar(&mut b, flat(3.85), 0.0, 3.9, 0.0, 8_000.0, 1e9, 0.0);
        let r = cap_bar(&mut again, flat(3.85), 0.0, 3.9, 0.0, 8_000.0, 1e9, 0.0);
        assert!(a.iter().zip(&r).all(|(x, y)| crate::panel_tests::same(*x, *y)), "{a:?} != {r:?}");
        assert_eq!((r[6], r[0]), (REST, 0.0));
    }

    #[test]
    fn capacity_params_and_args_are_checked() {
        let p = params(0.0, 1.0, 0.0);
        for (cap, k, from) in [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (NAN, 0.0, 0.0), (-INF, 0.0, 0.0), (0.1, -0.1, 0.0),
                               (0.1, INF, 0.0), (0.1, NAN, 0.0), (0.1, 0.0, 0.5), (0.1, 0.0, 2.0)] {
            assert!(Capacity::new(cap, k, from).is_err(), "{cap} {k} {from}");
        }
        assert!(Capacity::new(INF, 0.0, 1.0).unwrap().fill_bar);
        let c = Capacity::new(1.0, 0.0, 0.0).ok();
        assert!(Broker::with_options(&[0; N_ARGS], &p, None, c).is_err(), "a capacity broker takes 14 args");
        assert!(Broker::with_options(&[0; N_ARGS_CAPACITY], &p, None, None).is_err());
    }

    #[test]
    fn the_flag_word() {
        assert_eq!(parse_flag_word("1", 15), Ok(1));
        assert_eq!(parse_flag_word("1.0", 15), Ok(1));
        let err = |t: &str, v: u32| parse_flag_word(t, v).unwrap_err();
        assert!(err("1", 14).contains("bit 0, capacity (design 0021), needs IR 15 or later (this file is IR 14)"));
        assert!(err("4", 15).contains("bit 2, margin (design 0022), needs IR 16"));
        assert!(err("8", 15).contains("bit 3, financing (design 0022), needs IR 16"));
        assert!(err("2", 15).contains("bit 1, split adjustment (design 0020), needs IR 18"));
        assert!(err("16", 15).contains(&format!("bit 4, cash dividends (design 0020), needs IR {DIVIDEND_VERSION}")));
        assert!(err("32", 15).contains("bit 5, worst fill (design 0026), needs IR 33"));
        assert!(err("64", 15).contains("bit 6, delay (design 0026), needs IR 33"));
        assert!(err("129", 15).contains("bit 7, entry orders (design 0036), needs IR 19 or later (this file is IR 15)"));
        assert!(err("257", 19).contains("bit 8, percent costs (design 0039), needs IR 21 or later (this file is IR 19)"));
        assert!(err("513", 21)
            .contains("bit 9, trade management (design 0036), needs IR 22 or later (this file is IR 21)"));
        assert!(err("1025", 22)
            .contains("bit 10, cost series (design 0039), needs IR 23 or later (this file is IR 22)"));
        assert!(err("2049", 24)
            .contains("bit 11, account rules (design 0037), needs IR 25 or later (this file is IR 24)"));
        assert!(err("8193", 26).contains(
            "bit 13, funding on a part-filled exit's rest (LUC-178), needs IR 27 or later (this file is IR 26)"));
        assert!(err("16385", 27).contains("flag bit 14, sizing (design 0036), needs IR 29"));
        assert!(err("131073", 27).contains("reserved bits (0x20000)"));
        assert!(err(&format!("{}", (1u64 << 52) + 1), 15).contains("reserved"));
        for bad in ["0", "-1", "0.5", "9007199254740992", "1e300", "inf", "nan", "", "one"] {
            assert!(err(bad, 15).contains("flag word"), "{bad}");
        }
    }

    // ---------------------------------------------------------- planted bugs (design 0021, §6)

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_capacity_bugs_are_caught() {
        for bug in [Bug::BudgetNotShared, Bug::ImpactOnOwnFill, Bug::EntryRestCarried, Bug::ExitRestCancelled,
                    Bug::EntryCommissionOnFirstPartial, Bug::BracketWhileExiting, Bug::DelistingCapped,
                    Bug::NanVolumeNoCap, Bug::OpenFillsReadTheBar, Bug::DelistingFromMarketOnClose,
                    Bug::NanImpactWithoutVolume, Bug::ImpactNearestTick, Bug::SizingWithImpact] {
            crate::panel_tests::assert_caught(bug, capacity_mismatch);
        }
    }

    /// Which checks see each bug: the hand cases alone, or the goldens alone, where §6 names them.
    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_capacity_bugs_are_caught_where_section_6_says() {
        let goldens = || golden_mismatch("v15_capacity").or_else(crate::panel_tests::check_goldens);
        for bug in [Bug::BudgetNotShared, Bug::ImpactOnOwnFill, Bug::ExitRestCancelled,
                    Bug::EntryCommissionOnFirstPartial, Bug::NanVolumeNoCap, Bug::NanImpactWithoutVolume,
                    Bug::ImpactNearestTick, Bug::SizingWithImpact] {
            crate::panel_tests::assert_caught(bug, hand_mismatch);
        }
        for bug in [Bug::EntryRestCarried, Bug::ExitRestCancelled, Bug::BracketWhileExiting, Bug::DelistingCapped,
                    Bug::OpenFillsReadTheBar, Bug::DelistingFromMarketOnClose] {
            crate::panel_tests::assert_caught(bug, goldens);
        }
    }
    // ---------------------------------------------------------- margin and financing (design 0022)

    /// A single-instrument golden split by a snapshot every `every` rows: the stream is snapshotted, restored
    /// into a fresh one, and continues with the golden's bits.
    fn golden_split_mismatch(name: &str, every: usize) -> Option<String> {
        let dir = crate::panel_tests::golden_dir();
        let program = crate::Program::load(dir.join(format!("{name}.weir-ir"))).unwrap();
        let text = std::fs::read_to_string(dir.join(format!("{name}.golden"))).unwrap();
        let hex = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let k = program.outputs().len();
        let mut stream = program.stream();
        let mut live = vec![0.0; k];
        for (r, line) in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).enumerate() {
            if r > 0 && r % every == 0 {
                stream = crate::Stream::restore(&program, &stream.snapshot()).unwrap();
            }
            let (ins, outs) = line.split_once("->").unwrap();
            let ins: Vec<f64> = ins.split_whitespace().map(hex).collect();
            stream.update_into(&ins, &mut live).unwrap();
            for (j, w) in outs.split_whitespace().map(hex).enumerate() {
                if !crate::panel_tests::same(live[j], w) {
                    return Some(format!("{name} split every {every}: output {j} at row {r}: {} != {w}", live[j]));
                }
            }
        }
        None
    }

    /// The margin goldens: one instrument (both schedules, and split by snapshots) and the panel among the
    /// panel goldens.
    fn margin_goldens_mismatch() -> Option<String> {
        golden_mismatch("v16_margin")
            .or_else(|| golden_split_mismatch("v16_margin", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_margin_goldens_hold() {
        assert_eq!(margin_goldens_mismatch(), None);
    }

    /// A broker with margin (`m`: initial, maintenance, the short pair or NaN, the fee as a fraction, deficit)
    /// and / or financing (`f`: borrow, carry, funding, interval, bar), and `p`'s 15 params.
    fn mbroker(p: [f64; N_PARAMS], tick: Option<TickScale>, m: Option<[f64; 6]>, f: Option<[f64; 5]>) -> Broker {
        let blocks = Blocks { capacity: None, margin: m.map(|m| Margin::new(&m).unwrap()),
                              financing: f.map(|f| Financing::new(&f).unwrap()), ..Blocks::default() };
        let n = N_ARGS + if m.is_some() { 2 } else { 0 } + if f.is_some() { 3 } else { 0 };
        Broker::with_blocks(&vec![0; n], &p, tick, blocks).unwrap()
    }

    /// One bar of a margin broker: `[o, h, l, c]`, the entry and limit, then (in the file's order) the margin
    /// series `im`, `mm` and the financing args `t`, borrow, funding, as the broker has them.
    #[allow(clippy::too_many_arguments)]
    fn mbar(b: &mut Broker, ohlc: [f64; 4], entry: f64, limit: f64, im: f64, mm: f64, t: f64, brw: f64, fund: f64)
            -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        let mut row = vec![o, h, l, c, entry, 0.0, NAN, NAN, limit, 0.0, NAN];
        if b.margin.is_some() {
            row.extend([im, mm]);
        }
        if b.financing.is_some() {
            row.extend([t, brw, fund]);
        }
        b.step(&row);
        b.out
    }

    const DAY: f64 = 86_400_000_000.0;
    const T0: f64 = 1_704_067_200_000_000.0; // 2024-01-01 in µs

    /// `params` with an entry type, slippage and commission rate.
    fn mparams(policy: f64, size_mode: f64, size: f64, adv: f64, rate: f64, entry_type: f64) -> [f64; N_PARAMS] {
        [policy, size_mode, size, 1.0, 10_000.0, adv, rate, 0.0, 0.0, 0.0, 0.0, 0.0, entry_type, 0.0, 0.0]
    }

    fn differs_bits(what: &str, got: f64, want: f64) -> Option<String> {
        (!crate::panel_tests::same(got, want)).then(|| format!("{what}: {got} != {want}"))
    }

    /// §8.1: a short of 100 at 100, maintenance 10%, fee 1%, liquidated intrabar at L; the same short gapping
    /// through at 200, owed (cash -200) or forgiven (0, 200 counted).
    fn short_liquidations() -> Option<String> {
        let l = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1));
        for (deficit, gap) in [(0.0, false), (0.0, true), (1.0, true)] {
            let mut b = mbroker(mparams(0.0, 0.0, 100.0, 0.0, 0.0, 0.0), None, Some([0.5, 0.1, NAN, NAN, 0.01, deficit]),
                                None);
            mbar(&mut b, [100.0; 4], -1.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let o1 = mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let bar = if gap { [200.0, 210.0, 200.0, 205.0] } else { [150.0, 190.0, 150.0, 170.0] };
            let o2 = mbar(&mut b, bar, 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let px = if gap { 200.0 } else { l };
            let cash = 10_000.0 + (-100.0 * (px - 100.0) - 0.01 * (100.0 * px));
            let (cash, forgiven) = if deficit == 1.0 && cash < 0.0 { (0.0, -cash) } else { (cash, 0.0) };
            let m = differs_bits("level", o1[O_LIQ], l)
                .or_else(|| differs_bits("reason", o2[6], LIQUIDATION))
                .or_else(|| differs_bits("price", o2[5], px))
                .or_else(|| differs_bits("cash", o2[2], cash))
                .or_else(|| differs_bits("forgiven", o2[O_FORGIVEN], forgiven));
            if m.is_some() {
                return m.map(|m| format!("short (deficit {deficit}, gap {gap}): {m}"));
            }
        }
        None
    }

    /// Phase 1's hand case: a limit filled inside the bar starts its level's path at the fill. 9,000 units,
    /// initial 1.1%, maintenance 1%, slippage 0.5, a buy limit at 99.5; the bar opens at 99.8 and trades to 99.4:
    /// filled at 100.0, already past L = 99.888..., so liquidated at 99.5 - 0.5 = 99.0 with 1,000 left (from the
    /// open: 99.3 and 3,700). The short mirror: a sell limit at 100.5, liquidated at 101.0.
    fn limit_paths() -> Option<String> {
        for (side, lim, bar, exit) in [(1.0, 99.5, [99.8, 99.8, 99.4, 99.6], 99.0),
                                       (-1.0, 100.5, [100.2, 100.6, 100.2, 100.4], 101.0)] {
            let mut b = mbroker(mparams(0.0, 0.0, 9_000.0, 0.5, 0.0, 1.0), None,
                                Some([0.011, 0.01, NAN, NAN, 0.0, 0.0]), None);
            mbar(&mut b, [100.0; 4], side, lim, NAN, NAN, NAN, NAN, NAN);
            let o = mbar(&mut b, bar, 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let m = differs_bits("entry", o[4], 100.0)
                .or_else(|| differs_bits("reason", o[6], LIQUIDATION))
                .or_else(|| differs_bits("exit", o[5], exit))
                .or_else(|| differs_bits("cash", o[2], 1_000.0));
            if m.is_some() {
                return m.map(|m| format!("limit {side}: {m}"));
            }
        }
        None
    }

    /// Phase 1's hand case: a short of 100 at 100, maintenance 10%, fee 9%, liquidated at L with 181.82 left;
    /// the bar's funding of -5 per unit costs it 500 (it held the position after the open): floored at 0 with
    /// `deficit="forgive"`, 318.18 forgiven, and the trade lost exactly the 10,000.
    fn forgiven_after_funding() -> Option<String> {
        let mut b = mbroker(mparams(0.0, 0.0, 100.0, 0.0, 0.0, 0.0), None, Some([0.5, 0.1, NAN, NAN, 0.09, 1.0]),
                            Some([0.0, 0.0, 0.0, 0.0, DAY]));
        mbar(&mut b, [100.0; 4], -1.0, NAN, NAN, NAN, T0, 0.0, 0.0);
        mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, T0 + DAY, 0.0, 0.0);
        let o = mbar(&mut b, [150.0, 190.0, 150.0, 170.0], 0.0, NAN, NAN, NAN, T0 + 2.0 * DAY, 0.0, -5.0);
        let l = (10_000.0 + 100.0 * 100.0) / (100.0 * (1.0 + 0.1));
        let left = 10_000.0 - 100.0 * (l - 100.0) - 0.09 * (100.0 * l);
        differs_bits("reason", o[6], LIQUIDATION)
            .or_else(|| differs_bits("cash", o[2], 0.0))
            .or_else(|| ((o[O_FORGIVEN] - (500.0 - left)).abs() > 1e-9).then(|| format!("forgiven {}", o[O_FORGIVEN])))
            .or_else(|| ((o[7] + 10_000.0).abs() > 1e-9).then(|| format!("trade P&L {}", o[7])))
    }

    /// Phase 1's hand case: a sell limit placed while borrowable, then a close with a NaN borrow rate: cancelled
    /// there (counted), so a later bar that reaches it fills nothing; borrowable throughout, it fills at 105.
    fn unborrowable_limit() -> Option<String> {
        for nan_rate in [true, false] {
            let mut b = mbroker(mparams(0.0, 0.0, 100.0, 0.0, 0.0, 1.0), None, None, Some([0.05, 0.0, 0.0, 0.0, 0.0]));
            let rows = [([100.0; 4], -1.0, 105.0, 5.0), ([100.0, 101.0, 99.0, 100.0], 0.0, NAN, if nan_rate { NAN } else { 5.0 }),
                        ([104.0, 110.0, 103.0, 106.0], 0.0, NAN, 5.0), ([106.0; 4], 0.0, NAN, 5.0)];
            let outs: Vec<[f64; N_OUT]> = rows.iter().enumerate().map(|(i, &(bar, e, lim, brw))| {
                mbar(&mut b, bar, e, lim, NAN, NAN, T0 + i as f64 * DAY, brw, 0.0)
            }).collect();
            let refused: Vec<f64> = outs.iter().map(|o| o[O_REFUSED]).collect();
            let want = if nan_rate { [0.0, 1.0, 0.0, 0.0] } else { [0.0; 4] };
            if refused != want {
                return Some(format!("refused {refused:?} != {want:?}"));
            }
            let m = differs_bits("entry at bar 2", outs[2][4], if nan_rate { NAN } else { 105.0 });
            if m.is_some() {
                return m;
            }
        }
        None
    }

    /// §8.1: `percent_of_equity(100)` at initial 1 with 0.1% commission is cut to `E / (px * 1.001)` and not
    /// counted (only the commission's room was cut); at initial 0.5 with 300% it is cut to `E / (px * 0.501)`
    /// and counted.
    fn initial_margin_cuts() -> Option<String> {
        for (size, i, q, counted) in [(1.0, 1.0, 10_000.0 / (100.0 * (1.0 + 0.001)), 0.0),
                                      (3.0, 0.5, 10_000.0 / (100.0 * (0.5 + 0.001)), 1.0)] {
            let mut b = mbroker(mparams(0.0, 2.0, size, 0.0, 0.001, 0.0), None, Some([i, 0.1, NAN, NAN, 0.01, 0.0]),
                                None);
            mbar(&mut b, [100.0; 4], 1.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let o = mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let m = differs_bits("entry_qty", o[12], q).or_else(|| differs_bits("capped", o[O_CAPPED], counted));
            if m.is_some() {
                return m.map(|m| format!("initial {i}: {m}"));
            }
        }
        None
    }

    /// LUC-106's review: `Margin(initial=1)` with an entry cut to the largest size funds a long fully, so its
    /// exact level is 0, but rounding can leave `u * avg - cash` a few ulps above 0, which a quarter grid would
    /// round up to a whole tick. On every such entry (several found among these prices and capitals) the
    /// broker has no level.
    fn fully_funded_longs() -> Option<String> {
        let quarter = TickScale::new(1, 4);
        let mut residues = 0;
        for capital in [10_000.0, 9_999.37, 12_345.678, 7_777.77, 31_415.926_5] {
            for px in 300..420 {
                let mut p = mparams(0.0, 2.0, 1.0, 0.0, 0.0007, 0.0);
                p[4] = capital;
                let mut b = mbroker(p, quarter, Some([1.0, 0.5, NAN, NAN, 0.0, 0.0]), None);
                let px = f64::from(px);
                mbar(&mut b, [px; 4], 1.0, NAN, NAN, NAN, NAN, NAN, NAN);
                let o = mbar(&mut b, [px; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
                let w = b.qty * b.pv;
                if w * b.price(b.avg) - b.cash > 0.0 {
                    residues += 1;
                }
                if !o[O_LIQ].is_nan() {
                    return Some(format!("capital {capital}, {px} ticks: a level {}", o[O_LIQ]));
                }
            }
        }
        (residues < 3).then(|| format!("only {residues} entries left a residue above 0"))
    }

    /// LUC-110's review: no initial margin is defined at a price at or below 0, or where the notional
    /// underflows to 0. An open of 0, a short whose open equals its slippage, a negative price with a per-unit
    /// commission that zeroes the divisor, a negative long and a subnormal price: nothing placed, counted.
    fn non_positive_prices() -> Option<String> {
        for (what, side, open, adv, unit) in [("open of 0", 1.0, 0.0, 0.0, 0.0), ("short at its slippage", -1.0, 0.5, 0.5, 0.0),
                                              ("zero divisor", 1.0, -1.0, 0.0, 0.5), ("negative long", 1.0, -1.0, 0.0, 0.0),
                                              ("subnormal", 1.0, 5e-324, 0.0, 0.0)] {
            let mut p = mparams(0.0, 0.0, 100.0, adv, 0.0, 0.0);
            p[7] = unit;
            let mut b = mbroker(p, None, Some([0.5, 0.1, NAN, NAN, 0.01, 0.0]), None);
            mbar(&mut b, [100.0; 4], side, NAN, NAN, NAN, NAN, NAN, NAN);
            let o = mbar(&mut b, [open; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let m = differs_bits("entry", o[4], NAN)
                .or_else(|| differs_bits("position", o[0], 0.0))
                .or_else(|| differs_bits("capped", o[O_CAPPED], 1.0));
            if m.is_some() {
                return m.map(|m| format!("{what}: {m}"));
            }
        }
        None
    }

    /// The margin hand cases (phase 1's, by hand): each `None` when the broker gives the numbers.
    fn margin_hand_mismatch() -> Option<String> {
        non_positive_prices()
            .or_else(short_liquidations)
            .or_else(limit_paths)
            .or_else(forgiven_after_funding)
            .or_else(unborrowable_limit)
            .or_else(initial_margin_cuts)
            .or_else(fully_funded_longs)
    }

    #[test]
    fn margin_hand_cases() {
        assert_eq!(margin_hand_mismatch(), None);
    }

    /// Every margin check: the hand cases and the goldens.
    fn margin_mismatch() -> Option<String> {
        margin_hand_mismatch().or_else(margin_goldens_mismatch)
    }

    const MARGIN_BUGS: [Bug; 25] = [
        Bug::LiquidationOnClose, Bug::LevelOnEntryPrice, Bug::LevelRoundedWithTrader, Bug::LevelInactiveOnFillBar,
        Bug::LimitLevelFromOpen, Bug::FundingSignFlipped, Bug::FundingOnClosePosition,
        Bug::SettlementOnBarEndToNextBar, Bug::FundingAfterNextOpen, Bug::NanFundingPropagated, Bug::BorrowOnLongs,
        Bug::FinancingNotInTrades, Bug::CutBeforeReversalClose, Bug::OweFlooredAtZero, Bug::LiquidationCapped,
        Bug::CutAfterImpact, Bug::CommissionOnlyCutCounted, Bug::ClampCountedAsOverflow,
        Bug::NoForgivenessAfterFunding, Bug::ShortLimitKeptWhenUnborrowable, Bug::SeriesOverShortConstants,
        Bug::RoundingResidueLevel, Bug::OutOfRangeClamped, Bug::MarginStateNotSaved, Bug::NonPositivePriceTraded,
    ];

    /// §8.5's planted bugs that the Rust broker can hold, each caught by the hand cases or the goldens (split
    /// by snapshots too), then reverted. (The trade table's order, `funding_per_bar`'s and the portfolio's
    /// are Python's and phase 3's.)
    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_margin_bugs_are_caught() {
        for bug in MARGIN_BUGS {
            crate::panel_tests::assert_caught(bug, margin_mismatch);
        }
    }

    /// Which checks see each bug: the hand cases alone, or the goldens alone.
    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_margin_bugs_are_caught_where_expected() {
        for bug in [Bug::LimitLevelFromOpen, Bug::CommissionOnlyCutCounted, Bug::NoForgivenessAfterFunding,
                    Bug::ShortLimitKeptWhenUnborrowable, Bug::OweFlooredAtZero, Bug::RoundingResidueLevel,
                    Bug::NonPositivePriceTraded] {
            crate::panel_tests::assert_caught(bug, margin_hand_mismatch);
        }
        for bug in [Bug::LiquidationOnClose, Bug::LevelOnEntryPrice, Bug::LevelRoundedWithTrader,
                    Bug::LevelInactiveOnFillBar, Bug::FundingSignFlipped, Bug::FundingOnClosePosition,
                    Bug::SettlementOnBarEndToNextBar, Bug::FundingAfterNextOpen, Bug::NanFundingPropagated,
                    Bug::BorrowOnLongs, Bug::FinancingNotInTrades, Bug::CutBeforeReversalClose,
                    Bug::OweFlooredAtZero, Bug::LiquidationCapped, Bug::CutAfterImpact, Bug::ClampCountedAsOverflow,
                    Bug::SeriesOverShortConstants, Bug::RoundingResidueLevel, Bug::OutOfRangeClamped,
                    Bug::MarginStateNotSaved] {
            crate::panel_tests::assert_caught(bug, margin_goldens_mismatch);
        }
    }

    /// LUC-128: `percent_of_equity()` (mode 2, 10%) with cash at or below 0 enters nothing, long or short; the
    /// negative base used to flip the side. With margin the initial-margin cut refused it already (and counts
    /// it, as the margin goldens pin). A control with cash above 0 sizes 10.
    fn sizing_from_non_positive_equity() -> Option<String> {
        for m in [None, Some([0.5, 0.1, NAN, NAN, 0.01, 0.0])] {
            for capital in [-1_000.0, 0.0] {
                for side in [1.0, -1.0] {
                    let mut p = mparams(0.0, 2.0, 0.1, 0.0, 0.0, 0.0);
                    p[4] = capital;
                    let mut b = mbroker(p, None, m, None);
                    mbar(&mut b, [100.0; 4], side, NAN, NAN, NAN, NAN, NAN, NAN);
                    let o = mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
                    let what = format!("capital {capital}, side {side}, margin {}", m.is_some());
                    let bad = differs_bits(&format!("{what}: position"), o[0], 0.0)
                        .or_else(|| differs_bits(&format!("{what}: entry"), o[4], NAN))
                        .or_else(|| differs_bits(&format!("{what}: cash"), o[2], capital));
                    if bad.is_some() {
                        return bad;
                    }
                }
            }
            let mut b = mbroker(mparams(0.0, 2.0, 0.1, 0.0, 0.0, 0.0), None, m, None);
            mbar(&mut b, [100.0; 4], -1.0, NAN, NAN, NAN, NAN, NAN, NAN);
            let o = mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
            if let Some(bad) = differs_bits("control", o[0], -10.0) {
                return Some(bad);
            }
        }
        None
    }

    #[test]
    fn percent_of_equity_with_no_equity_enters_nothing() {
        assert_eq!(sizing_from_non_positive_equity(), None);
        crate::panel_tests::assert_caught(Bug::SizedFromNegativeEquity, sizing_from_non_positive_equity);
    }

    // ---------------------------------------------------------- sizing at a price at or below 0 (LUC-111)

    /// `notional()` (mode 1, $1,000) and `percent_of_equity()` (mode 2, 10%) at a price at or below 0, or one
    /// whose division overflows: no entry (NaN size), with and without margin, on and off a quarter grid. An
    /// open of 0; a short whose open equals its slippage; a subnormal open; a negative open, long and short (the
    /// old division flipped the side); a limit at 0 on a bar whose low is 0. A control at 100 still sizes 10.
    fn sizing_at_non_positive_prices() -> Option<String> {
        sizing_failures().into_iter().next()
    }

    /// Every case of `sizing_at_non_positive_prices` that fails, each named.
    fn sizing_failures() -> Vec<String> {
        let mut failures = Vec::new();
        let quarter = TickScale::new(1, 4);
        // (what, side, open, low, slippage, limit, tick)
        let cases = [
            ("open of 0", 1.0, 0.0, 0.0, 0.0, NAN, None),
            ("short at its slippage", -1.0, 0.5, 0.5, 0.5, NAN, None),
            ("subnormal open", 1.0, 5e-324, 5e-324, 0.0, NAN, None),
            ("negative long", 1.0, -2.0, -3.0, 0.0, NAN, None),
            ("negative short", -1.0, -2.0, -3.0, 0.0, NAN, None),
            ("limit at 0", 1.0, 1.0, 0.0, 0.0, 0.0, None),
            ("open of 0 on a grid", 1.0, 0.0, 0.0, 0.0, NAN, quarter),
            ("negative long on a grid", 1.0, -2.0, -3.0, 0.0, NAN, quarter),
            ("negative short on a grid", -1.0, -2.0, -3.0, 0.0, NAN, quarter),
        ];
        for (mode, size) in [(1.0, 1_000.0), (2.0, 0.1)] {
            for m in [None, Some([0.5, 0.1, NAN, NAN, 0.01, 0.0])] {
                for (what, side, open, low, adv, limit, tick) in cases {
                    let entry_type = if limit.is_nan() { 0.0 } else { 1.0 };
                    let mut b = mbroker(mparams(0.0, mode, size, adv, 0.0, entry_type), tick, m, None);
                    mbar(&mut b, [100.0; 4], side, limit, NAN, NAN, NAN, NAN, NAN);
                    let o = mbar(&mut b, [open, 1.0_f64.max(open), low, 1.0], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
                    let mut bad = differs_bits("entry", o[4], NAN)
                        .or_else(|| differs_bits("position", o[0], 0.0))
                        .or_else(|| differs_bits("cash", o[2], 10_000.0))
                        .or_else(|| differs_bits("equity", o[3], 10_000.0));
                    if m.is_some() {
                        bad = bad.or_else(|| differs_bits("capped", o[O_CAPPED], 0.0));
                    }
                    if let Some(bad) = bad {
                        failures.push(format!("mode {mode}, margin {}, {what}: {bad}", m.is_some()));
                    }
                }
                // a control: a price above 0 still sizes, bit for bit as before
                let mut b = mbroker(mparams(0.0, mode, size, 0.0, 0.0, 0.0), None, m, None);
                mbar(&mut b, [100.0; 4], 1.0, NAN, NAN, NAN, NAN, NAN, NAN);
                let o = mbar(&mut b, [100.0; 4], 0.0, NAN, NAN, NAN, NAN, NAN, NAN);
                if let Some(bad) = differs_bits("control", o[0], 10.0) {
                    failures.push(format!("mode {mode}, margin {}: {bad}", m.is_some()));
                }
            }
        }
        failures
    }

    /// `risk()` (mode 3, $100) with a stop a subnormal distance away: the division overflows, no entry. A
    /// distance of 1 still sizes 100.
    fn risk_overflow() -> Option<String> {
        let b = mbroker(mparams(0.0, 3.0, 100.0, 0.0, 0.0, 0.0), None, None, None);
        differs_bits("subnormal distance", b.size(1.0, 1e-310, 0.0), NAN)
            .or_else(|| differs_bits("short, subnormal distance", b.size(-1.0, 5e-324, 0.0), NAN))
            .or_else(|| differs_bits("distance of 1", b.size(-1.0, 101.0, 100.0), -100.0))
    }

    #[test]
    fn risk_sizing_that_overflows_enters_nothing() {
        assert_eq!(risk_overflow(), None);
        crate::panel_tests::assert_caught(Bug::SizedAtNonPositivePrice, risk_overflow);
    }

    #[test]
    fn sizing_at_non_positive_prices_enters_nothing() {
        assert_eq!(sizing_at_non_positive_prices(), None);
    }

    /// The old division (an infinite size at an open of 0 or a subnormal one, a flipped side at a negative one).
    #[test]
    fn planted_sizing_at_a_non_positive_price_is_caught() {
        crate::panel_tests::assert_caught(Bug::SizedAtNonPositivePrice, sizing_at_non_positive_prices);
        // and by every case but the open of 0 on a grid, which the old division already refused: 8 cases, 2
        // modes, with and without margin
        crate::cs::plant(Some(Bug::SizedAtNonPositivePrice));
        let caught = sizing_failures();
        crate::cs::plant(None);
        assert_eq!(caught.len(), 32, "{caught:#?}");
        assert!(caught.iter().all(|f| !f.contains("open of 0 on a grid") && !f.contains("control")), "{caught:#?}");
    }

    #[test]
    fn margin_and_financing_lay_out_their_outputs_and_args_in_bit_order() {
        let p = mparams(0.0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let m = Some([0.5, 0.1, NAN, NAN, 0.01, 0.0]);
        let f = Some([0.05, 0.0, 0.0, 0.0, 0.0]);
        for (m, f, n_args, n_out) in [(m, None, 13, 20), (None, f, 14, 19), (m, f, 16, 24)] {
            let b = mbroker(p, None, m, f);
            assert_eq!((b.args().len(), b.n_out()), (n_args, n_out));
            assert!(b.check_version(MARGIN_VERSION).is_ok());
            let e = b.check_version(MARGIN_VERSION - 1).unwrap_err();
            assert!(e.contains("needs IR 16 or later (this file is IR 15)"), "{e}");
        }
        // a reversing broker with margin has two exit slots (design 0022, D14); with financing alone it doesn't
        let mut r = p;
        r[0] = 1.0;
        assert_eq!(mbroker(r, None, m, None).n_out(), 18 + 5);
        assert_eq!(mbroker(r, None, None, f).n_out(), 15 + 4);
        // the packed outputs: margin's after the 15, financing's after margin's
        let mut b = mbroker(p, None, m, f);
        let o = mbar(&mut b, [100.0; 4], -1.0, NAN, NAN, NAN, T0, NAN, 0.0);
        let packed = b.outputs();
        assert_eq!(packed.len(), 24);
        assert!(packed[..15].iter().zip(&o[..15]).all(|(a, b)| crate::panel_tests::same(*a, *b)));
        assert!(packed[15..20].iter().zip(&o[O_MARGIN..O_MARGIN + 5]).all(|(a, b)| crate::panel_tests::same(*a, *b)));
        assert_eq!(&packed[20..], &o[O_FINANCING..O_FINANCING + 4]);
        assert_eq!(packed[23], 1.0, "a NaN borrow rate refuses the short");
        // capacity, splits, margin, financing, dividends, entry orders, percent costs and trade management: every
        // output, in bit order (no packing)
        let blocks = Blocks { capacity: Capacity::new(INF, 0.0, 0.0).ok(), split: true, dividend: true, worst_fill: false, delay: None,
                              margin: m.map(|m| Margin::new(&m).unwrap()),
                              financing: f.map(|f| Financing::new(&f).unwrap()),
                              entry_orders: EntryOrders::new(&[1.0, 3.0]).ok(),
                              percent_costs: PercentCosts::new(&[0.001, 0.0, 0.0, 0.0]).ok(),
                              management: Management::new(&[1.0, 0.0, 0.0, 0.0, 0.0]).ok(),
                              // every field a series: all but the timetable clock's arg
                              cost_series: CostSeries::new(&[1.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
                                                           &[]).ok(),
                              // account rules refuse capacity (design 0037, §13): their outputs follow, tested apart
                              // and so do futures rolls (design 0038): theirs follow the account rules', and
                              // sizing's (design 0036, phase 3) theirs
                              account: None, roll: None, rest_funding: false, sizing: None, trade: false,
                              scaling: None }; // refused with capacity and margin (design 0036, D16)
        let all = Broker::with_blocks(&[0; N_ARGS_MAX - 8 - SCALING_ARGS], &p, None, blocks).unwrap();
        assert_eq!((all.n_out(), all.in_place), (N_OUT - ACCOUNT_OUTPUTS - 8 - SCALING_OUTPUTS, true));
    }

    #[test]
    fn margin_and_financing_params_are_checked() {
        for bad in [[0.0, 0.0, NAN, NAN, 0.0, 0.0], [-0.5, 0.1, NAN, NAN, 0.0, 0.0], [0.5, 0.6, NAN, NAN, 0.0, 0.0],
                    [2.0, 1.0, NAN, NAN, 0.0, 0.0], [0.5, -0.1, NAN, NAN, 0.0, 0.0], [INF, 0.1, NAN, NAN, 0.0, 0.0],
                    [0.5, 0.1, 0.1, 0.2, 0.0, 0.0], [0.5, 0.1, NAN, 0.6, 0.0, 0.0], [0.5, 0.1, 0.0, NAN, 0.0, 0.0],
                    [0.5, 0.1, NAN, NAN, -0.01, 0.0], [0.5, 0.1, NAN, NAN, NAN, 0.0], [0.5, 0.1, NAN, NAN, 0.0, 0.5],
                    [0.5, 0.1, NAN, NAN, 0.0, 2.0], [NAN, 0.1, NAN, NAN, 0.0, 0.0]] {
            assert!(Margin::new(&bad).is_err(), "{bad:?}");
        }
        assert!(Margin::new(&[1e-9, 0.0, 3.0, 0.999, 0.0, 1.0]).is_ok());
        assert!(Margin::new(&[0.5, 0.1]).is_err());
        let h = 3_600_000_000.0;
        for bad in [[-0.1, 0.0, 0.0, 0.0, 0.0], [0.0, NAN, 0.0, 0.0, 0.0], [0.0, 0.0, INF, 8.0 * h, h],
                    [0.0, 0.0, 0.0001, 0.0, h], [0.0, 0.0, 0.0001, 8.0 * h, 0.0], [0.0, 0.0, 0.0, 8.0 * h, 0.0],
                    [0.0, 0.0, 0.0, 1.5, h], [0.0, 0.0, 0.0, -h, h], [0.0, 0.0, 0.0, 0.0, -1.0],
                    [0.0, 0.0, 0.0, 0.0, 9_007_199_254_740_992.0]] {
            assert!(Financing::new(&bad).is_err(), "{bad:?}");
        }
        for good in [[0.0, 0.0, 0.0, 0.0, 0.0], [0.05, 0.08, -0.0003, 8.0 * h, h], [0.0, 0.0, 0.0, 0.0, h]] {
            assert!(Financing::new(&good).is_ok(), "{good:?}");
        }
    }

    #[test]
    fn the_flag_word_at_ir_16() {
        for (word, bits) in [("4", 4), ("8", 8), ("12", 12), ("13", 13), ("5", 5), ("9", 9)] {
            assert_eq!(parse_flag_word(word, 16), Ok(bits));
        }
        let err = |t: &str, v: u32| parse_flag_word(t, v).unwrap_err();
        assert!(err("4", 15).contains("bit 2, margin (design 0022), needs IR 16 or later (this file is IR 15)"));
        assert!(err("8", 15).contains("bit 3, financing (design 0022), needs IR 16 or later"));
        assert!(err("2", 16).contains("bit 1, split adjustment (design 0020), needs IR 18"));
        assert!(err("16", 16).contains(&format!("bit 4, cash dividends (design 0020), needs IR {DIVIDEND_VERSION}")));
        assert!(err("32", 16).contains("bit 5, worst fill (design 0026), needs IR 33"));
        assert!(err("64", 27).contains("bit 6, delay (design 0026), needs IR 33"));
        assert!(err("140", 16).contains("bit 7, entry orders (design 0036), needs IR 19"));
        assert!(err("268", 16).contains("bit 8, percent costs (design 0039), needs IR 21"));
        assert!(err("524", 16).contains("bit 9, trade management (design 0036), needs IR 22"));
        assert!(err("1036", 16).contains("bit 10, cost series (design 0039), needs IR 23"));
        assert!(err("2060", 16).contains("bit 11, account rules (design 0037), needs IR 25"));
        assert!(err("8204", 16).contains("bit 13, funding on a part-filled exit's rest (LUC-178), needs IR 27"));
        assert!(err("16396", 16).contains("flag bit 14, sizing (design 0036), needs IR 29"));
        assert!(err("131084", 16).contains("reserved bits (0x20000)"));
        assert_eq!(flagged_params(1), N_PARAMS_CAPACITY);
        assert_eq!((flagged_params(4), flagged_params(8), flagged_params(13)), (24, 23, 32));
    }

    #[test]
    fn a_margin_broker_saves_its_rates_and_financing() {
        let m = Some([0.5, 0.1, 0.6, 0.2, 0.01, 0.0]);
        let f = Some([0.05, 0.08, 0.0001, 8.0 * 3_600_000_000.0, 3_600_000_000.0]);
        let p = mparams(1.0, 2.0, 2.0, 0.0, 0.0005, 0.0);
        let mut b = mbroker(p, None, m, f);
        let rows = [([100.0; 4], 1.0, 0.25, 0.2, 50.0, 1.0), ([101.0, 103.0, 99.0, 102.0], 0.0, NAN, 0.3, 9.0, NAN),
                    ([102.0, 104.0, 101.0, 103.0], -1.0, 0.4, NAN, 7.0, 2.0)];
        for (i, (bar, e, im, mm, brw, fund)) in rows.into_iter().enumerate() {
            mbar(&mut b, bar, e, NAN, im, mm, T0 + i as f64 * 3_600_000_000.0, brw, fund);
        }
        let mut bytes = [0u8; 512];
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        let mut plain = Writer::new(&mut []);
        Broker::new(&[0; N_ARGS], &p).unwrap().save(&mut plain);
        assert_eq!(n, plain.written() + 8 * (4 + 6), "four rates and six financing values");
        let mut again = mbroker(p, None, m, f);
        again.load(&mut Reader::body(&bytes[..n])).unwrap();
        let t = T0 + 3.0 * 3_600_000_000.0;
        let a = mbar(&mut b, [104.0, 106.0, 103.0, 105.0], 0.0, NAN, NAN, NAN, t, 20.0, 1.5);
        let r = mbar(&mut again, [104.0, 106.0, 103.0, 105.0], 0.0, NAN, NAN, NAN, t, 20.0, 1.5);
        assert!(a.iter().zip(&r).all(|(x, y)| crate::panel_tests::same(*x, *y)), "{a:?} != {r:?}");
        assert!(a[O_FINANCING] != 0.0 && a[O_FINANCING + 1] != 0.0);
    }

    // ---------------------------------------------------------- entry orders (design 0036, phase 1)

    /// A broker with entry orders: `p`'s 15 params (`p[12]`: the limit's mode), the stop type and `expire`.
    fn ebroker(p: [f64; N_PARAMS], tick: Option<TickScale>, stop_type: f64, expire: f64) -> Broker {
        let blocks = Blocks { entry_orders: Some(EntryOrders::new(&[stop_type, expire]).unwrap()), ..Blocks::default() };
        Broker::with_blocks(&[0; N_ARGS + 2], &p, tick, blocks).unwrap()
    }

    /// One bar: OHLC, the entry, the limit, the stop level and `cancel`.
    fn ebar(b: &mut Broker, ohlc: [f64; 4], entry: f64, limit: f64, stop: f64, cancel: f64) -> [f64; N_OUT] {
        let mut a = [NAN; N_ARGS + 2];
        a[..4].copy_from_slice(&ohlc);
        a[4] = entry;
        a[8] = limit;
        a[11] = stop;
        a[12] = cancel;
        b.step(&a);
        b.out
    }

    /// 100 units, no costs; `limit` mode for `p[12]`.
    fn eparams(limit_mode: f64) -> [f64; N_PARAMS] {
        let mut p = params(0.0, 100.0, 0.0);
        p[12] = limit_mode;
        p
    }

    const OES: usize = O_ENTRY_ORDERS;

    /// §3.2's table for a buy stop at 10 (and the mirror sell stop at 10): a gap through it fills at the open, a
    /// touch at the level, a bar that doesn't reach it leaves it resting.
    fn stop_table() -> Option<String> {
        for (side, bar, want) in [(1.0, [10.2, 10.5, 10.1, 10.3], 10.2), (1.0, [9.9, 10.1, 9.8, 10.0], 10.0),
                                  (1.0, [9.5, 9.9, 9.4, 9.8], NAN), (-1.0, [9.8, 9.9, 9.5, 9.6], 9.8),
                                  (-1.0, [10.1, 10.2, 9.9, 10.0], 10.0), (-1.0, [10.5, 10.6, 10.1, 10.2], NAN)] {
            let mut b = ebroker(eparams(0.0), None, 1.0, 0.0);
            let placed = ebar(&mut b, [10.0; 4], side, NAN, 10.0, 0.0);
            let o = ebar(&mut b, bar, 0.0, NAN, NAN, 0.0);
            let m = differs_bits("placed", placed[OES], 10.0)
                .or_else(|| differs_bits("fill", o[4], want))
                .or_else(|| differs_bits("still resting", o[OES], if want.is_nan() { 10.0 } else { NAN }));
            if m.is_some() {
                return m.map(|m| format!("stop {side} on {bar:?}: {m}"));
            }
        }
        None
    }

    /// §3.2's stop-limit rows for a buy at (10, 10.2): between them at the open, below the stop and reached, gapped
    /// past the cap (filled at the cap if the low comes back, else resting as a limit), not reached.
    fn stop_limit_table() -> Option<String> {
        for (bar, want, resting) in [([10.1, 10.3, 10.0, 10.2], 10.1, (NAN, NAN)),
                                     ([9.9, 10.1, 9.8, 10.0], 10.0, (NAN, NAN)),
                                     ([10.4, 10.5, 10.15, 10.3], 10.2, (NAN, NAN)),
                                     ([10.4, 10.5, 10.3, 10.4], NAN, (NAN, 10.2)),
                                     ([9.5, 9.9, 9.4, 9.8], NAN, (10.0, 10.2))] {
            let mut b = ebroker(eparams(1.0), None, 1.0, 0.0);
            ebar(&mut b, [10.0; 4], 1.0, 10.2, 10.0, 0.0);
            let o = ebar(&mut b, bar, 0.0, NAN, NAN, 0.0);
            let m = differs_bits("fill", o[4], want)
                .or_else(|| differs_bits("stop resting", o[OES], resting.0))
                .or_else(|| differs_bits("limit resting", o[13], resting.1));
            if m.is_some() {
                return m.map(|m| format!("stop-limit on {bar:?}: {m}"));
            }
        }
        None
    }

    /// §8's hand case: a buy stop-limit (10, 10.2) gapped past its cap rests as a limit at 10.2 and fills two bars
    /// later at the open of a bar that opens below the stop (a stop-limit would have waited for the stop).
    fn stop_limit_filled_later() -> Option<String> {
        let mut b = ebroker(eparams(1.0), None, 1.0, 0.0);
        ebar(&mut b, [10.0; 4], 1.0, 10.2, 10.0, 0.0);
        let o1 = ebar(&mut b, [10.5, 10.6, 10.4, 10.5], 0.0, NAN, NAN, 0.0);
        let o2 = ebar(&mut b, [10.5, 10.7, 10.3, 10.6], 0.0, NAN, NAN, 0.0);
        let o3 = ebar(&mut b, [9.8, 9.9, 9.7, 9.8], 0.0, NAN, NAN, 0.0);
        differs_bits("triggered: no fill", o1[4], NAN)
            .or_else(|| differs_bits("triggered: a limit", o1[13], 10.2))
            .or_else(|| differs_bits("triggered: no stop", o1[OES], NAN))
            .or_else(|| differs_bits("bar 2: no fill", o2[4], NAN))
            .or_else(|| differs_bits("bar 3: at the open", o3[4], 9.8))
    }

    /// On a 0.01 grid: `stop_limit(10.005, 10.005)` rounds to a stop of 10.01 and a limit of 10.00, so the limit is
    /// set to the rounded stop; a limit on the wrong side before rounding places nothing and is counted (W0955);
    /// a buy stop rounds up, a sell stop down.
    fn stop_limit_rounding() -> Option<String> {
        let cent = TickScale::new(1, 100);
        let mut b = ebroker(eparams(1.0), cent, 1.0, 0.0);
        let o = ebar(&mut b, [1000.0; 4], 1.0, 10.005, 10.005, 0.0);
        let m = differs_bits("stop", o[OES], 1001.0)
            .or_else(|| differs_bits("limit", o[13], 1001.0))
            .or_else(|| differs_bits("not refused", o[OES + 2], 0.0));
        if m.is_some() {
            return m;
        }
        let o = ebar(&mut b, [1000.0; 4], 1.0, 9.99, 10.0, 0.0);
        let m = differs_bits("refused", o[OES + 2], 1.0).or_else(|| differs_bits("the old one rests", o[OES], 1001.0));
        if m.is_some() {
            return m;
        }
        let mut b = ebroker(eparams(0.0), cent, 1.0, 0.0);
        let up = ebar(&mut b, [1000.0; 4], 1.0, NAN, 10.001, 0.0);
        let down = ebar(&mut b, [1000.0; 4], -1.0, NAN, 9.999, 0.0);
        differs_bits("buy stop up", up[OES], 1001.0).or_else(|| differs_bits("sell stop down", down[OES], 999.0))
    }

    /// `expire=2`: the entry can fill on the two bars with prices after its decision (a bar without prices doesn't
    /// count), and is cancelled at the second one's close; `expire=1` placed while in a position never fills.
    fn expiry() -> Option<String> {
        let mut b = ebroker(eparams(0.0), None, 1.0, 2.0);
        let o0 = ebar(&mut b, [10.0; 4], 1.0, NAN, 11.0, 0.0);
        let o1 = ebar(&mut b, [NAN; 4], 0.0, NAN, NAN, 0.0);
        let o2 = ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 0.0);
        let o3 = ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 0.0);
        let m = differs_bits("bars left", o0[OES + 1], 2.0)
            .or_else(|| differs_bits("a NaN bar doesn't count", o1[OES + 1], 2.0))
            .or_else(|| differs_bits("one left", o2[OES + 1], 1.0))
            .or_else(|| differs_bits("expired", o3[OES], NAN))
            .or_else(|| differs_bits("nothing pending", o3[8], 0.0));
        if m.is_some() {
            return m;
        }
        let mut b = ebroker(eparams(0.0), None, 1.0, 1.0);
        ebar(&mut b, [10.0; 4], 1.0, NAN, 9.0, 0.0);
        let held = ebar(&mut b, [10.0; 4], 1.0, NAN, 9.0, 0.0); // filled at the open (10 >= 9); a new stop at 9
        let o = ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 0.0);
        differs_bits("held", held[0], 100.0)
            .or_else(|| differs_bits("placed in a position", held[OES], 9.0))
            .or_else(|| differs_bits("expired while blocked", o[OES], NAN))
    }

    /// `cancel` at a close cancels the resting entry; the same close's request is then placed.
    fn cancel() -> Option<String> {
        let mut b = ebroker(eparams(0.0), None, 1.0, 0.0);
        ebar(&mut b, [10.0; 4], 1.0, NAN, 11.0, 0.0);
        let o = ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 1.0);
        let m = differs_bits("cancelled", o[OES], NAN).or_else(|| differs_bits("no side", o[8], 0.0));
        if m.is_some() {
            return m;
        }
        let o = ebar(&mut b, [10.0; 4], -1.0, NAN, 9.0, 1.0);
        differs_bits("then placed", o[OES], 9.0).or_else(|| differs_bits("short", o[8], -1.0))
    }

    /// An infinite stop level places nothing (it could never be reached); a stop-limit with an infinite cap off a
    /// grid is a plain stop.
    fn infinite_levels() -> Option<String> {
        let mut b = ebroker(eparams(0.0), None, 1.0, 0.0);
        let o = ebar(&mut b, [10.0; 4], 1.0, NAN, INF, 0.0);
        let m = differs_bits("stop(inf)", o[8], 0.0);
        if m.is_some() {
            return m;
        }
        let mut b = ebroker(eparams(1.0), None, 1.0, 0.0);
        ebar(&mut b, [10.0; 4], 1.0, INF, 10.5, 0.0);
        let o = ebar(&mut b, [11.0, 11.5, 10.9, 11.2], 0.0, NAN, NAN, 0.0);
        let m = differs_bits("an uncapped stop-limit at the gapped open", o[4], 11.0);
        if m.is_some() {
            return m;
        }
        // an infinite stop on a stop-limit is a NaN one: nothing placed, and no W0955 count
        for (side, stop) in [(1.0, INF), (-1.0, -INF), (1.0, -INF), (-1.0, INF)] {
            let mut b = ebroker(eparams(1.0), None, 1.0, 0.0);
            let o = ebar(&mut b, [10.0; 4], side, 10.5, stop, 0.0);
            let m = differs_bits("nothing placed", o[8], 0.0).or_else(|| differs_bits("not counted", o[OES + 2], 0.0));
            if m.is_some() {
                return m.map(|m| format!("stop_limit({stop}, 10.5) side {side}: {m}"));
            }
        }
        None
    }

    fn entry_orders_hand_mismatch() -> Option<String> {
        infinite_levels().or_else(stop_table)
            .or_else(stop_limit_table)
            .or_else(stop_limit_filled_later)
            .or_else(stop_limit_rounding)
            .or_else(expiry)
            .or_else(cancel)
    }

    fn entry_orders_goldens_mismatch() -> Option<String> {
        golden_mismatch("v19_entry_orders")
            .or_else(|| golden_split_mismatch("v19_entry_orders", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn entry_orders_hand_cases() {
        assert_eq!(entry_orders_hand_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_entry_orders_goldens_hold() {
        assert_eq!(entry_orders_goldens_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_entry_order_bugs_are_caught() {
        for bug in [Bug::BuyStopRoundedDown, Bug::GapAtTheLevel, Bug::StopLimitAboveCap, Bug::StopLimitForgetsTrigger,
                    Bug::ExpiryOnNanBars, Bug::ExpiryOffByOne] {
            crate::panel_tests::assert_caught(bug, entry_orders_hand_mismatch);
            crate::panel_tests::assert_caught(bug, entry_orders_goldens_mismatch);
        }
    }

    #[test]
    fn entry_orders_lay_out_their_params_args_and_outputs() {
        let b = ebroker(eparams(0.0), None, 1.0, 3.0);
        assert_eq!((b.n_out(), b.args().len()), (15 + 3, N_ARGS + 2));
        // after margin and financing, in bit order
        let blocks = Blocks { margin: Margin::new(&[0.5, 0.1, NAN, NAN, 0.0, 0.0]).ok(),
                              entry_orders: EntryOrders::new(&[1.0, 0.0]).ok(), ..Blocks::default() };
        let mut b = Broker::with_blocks(&[0; N_ARGS + 4], &eparams(0.0), None, blocks).unwrap();
        let mut a = [NAN; N_ARGS_MAX];
        a[..4].copy_from_slice(&[10.0; 4]);
        a[4] = 1.0;
        a[13] = 11.0; // the stop level comes after margin's two args
        b.step_with_overflow(&a, &mut Overflow::default(), 0);
        let packed = b.outputs();
        assert_eq!(packed.len(), 15 + 5 + 3);
        assert_eq!(packed[20], 11.0);
        // the params are checked
        for bad in [[3.0, 0.0], [1.0, -1.0], [1.0, 1.5], [1.0, 65_537.0], [NAN, 0.0], [1.0, INF]] {
            assert!(EntryOrders::new(&bad).is_err(), "{bad:?}");
        }
        assert!(EntryOrders::new(&[2.0, 65_536.0]).is_ok());
        assert!(EntryOrders::new(&[1.0]).is_err());
        let ticks_off_grid = Blocks { entry_orders: EntryOrders::new(&[2.0, 0.0]).ok(), ..Blocks::default() };
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &eparams(0.0), None, ticks_off_grid).is_err());
        let mut rev = eparams(0.0);
        rev[0] = 1.0;
        let stop = Blocks { entry_orders: EntryOrders::new(&[1.0, 0.0]).ok(), ..Blocks::default() };
        let err = Broker::with_blocks(&[0; N_ARGS + 2], &rev, None, stop).unwrap_err();
        assert!(err.contains("reversing stop entry"), "{err}");
        // expire and cancel alone, with a reversing market broker, are legal (they act on nothing)
        let expiry = Blocks { entry_orders: EntryOrders::new(&[0.0, 1.0]).ok(), ..Blocks::default() };
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &rev, None, expiry).is_ok());
        assert!(b.check_version(16).unwrap_err().contains("needs IR 19"));
        assert!(b.check_version(19).is_ok());
    }

    #[test]
    fn the_flag_word_at_ir_19() {
        for (word, bits) in [("128", 128), ("129", 129), ("140", 140), ("141", 141)] {
            assert_eq!(parse_flag_word(word, 19), Ok(bits));
        }
        assert_eq!((flagged_params(128), flagged_params(141)), (N_PARAMS + 3 + 2, N_PARAMS + 3 + 3 + 6 + 5 + 2));
    }

    #[test]
    fn an_entry_orders_broker_saves_its_stop_and_age() {
        let p = eparams(1.0);
        let mut b = ebroker(p, None, 1.0, 4.0);
        ebar(&mut b, [10.0; 4], 1.0, 11.5, 11.0, 0.0);
        ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 0.0);
        let mut bytes = [0u8; 256];
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        let mut plain = Writer::new(&mut []);
        Broker::new(&[0; N_ARGS], &p).unwrap().save(&mut plain);
        assert_eq!(n, plain.written() + 8 * 2, "the stop level and the age");
        let mut again = ebroker(p, None, 1.0, 4.0);
        again.load(&mut Reader::body(&bytes[..n])).unwrap();
        for _ in 0..3 {
            let x = ebar(&mut b, [10.0; 4], 0.0, NAN, NAN, 0.0);
            let y = ebar(&mut again, [10.0; 4], 0.0, NAN, NAN, 0.0);
            assert!(x.iter().zip(&y).all(|(a, b)| crate::panel_tests::same(*a, *b)), "{x:?} != {y:?}");
        }
        // an age beyond `expire` is no state a stream can be in
        let mut bad = bytes;
        bad[n - 8..n].copy_from_slice(&5.0f64.to_le_bytes());
        assert!(ebroker(p, None, 1.0, 4.0).load(&mut Reader::body(&bad[..n])).is_err());
        // nor a stop level on a broker without stops (expire alone)
        let mut b = ebroker(p, None, 0.0, 4.0);
        b.pend_trigger = 11.0;
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        assert!(ebroker(p, None, 0.0, 4.0).load(&mut Reader::body(&bytes[..n])).is_err());
    }

    // ---------------------------------------------------------- percent costs (design 0039, phase 1)

    /// A broker with percent costs (`c`: the slippage and half-spread fractions, the off-grid constant slippage
    /// and half spread) and `p`'s 15 params; with design 0021's capacity (no cap, impact `k`) when `k` is given.
    fn pbroker(p: [f64; N_PARAMS], tick: Option<TickScale>, c: [f64; 4], k: Option<f64>) -> Broker {
        let blocks = Blocks { capacity: k.map(|k| Capacity::new(INF, k, 0.0).unwrap()),
                              percent_costs: Some(PercentCosts::new(&c).unwrap()), ..Blocks::default() };
        Broker::with_blocks(&vec![0; if k.is_some() { N_ARGS_CAPACITY } else { N_ARGS }], &p, tick, blocks).unwrap()
    }

    /// One bar: OHLC (prices, or ticks on a grid), the entry, an absolute stop and the market-on-close flag; with
    /// capacity, the open reference and the bar's volume (1 each).
    fn pbar(b: &mut Broker, ohlc: [f64; 4], entry: f64, stop: f64, moc: f64) -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        let mut row = vec![o, h, l, c, entry, 0.0, stop, NAN, NAN, moc, NAN];
        if b.capacity.is_some() {
            row.extend([1.0, 1.0, 0.0]);
        }
        b.step(&row);
        b.out
    }

    /// 10 units, constant slippage `adv` (ticks on a grid), an absolute stop (mode 1), the "reverse" policy.
    fn pparams(adv: f64) -> [f64; N_PARAMS] {
        [1.0, 0.0, 10.0, 1.0, 100_000.0, adv, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    }

    const OAD: usize = O_ADVERSE;

    /// §3.2 off a grid: `adv + |raw| * (fs + fh)`, of the open on a market fill and a gap through a stop, of the
    /// level inside the bar, of the close on a market-on-close; a negative price pays a cost too.
    fn percent_off_grid() -> Option<String> {
        let (adv, fs, fh) = (0.01, 0.001, 0.0005);
        let a = |raw: f64| adv + raw.abs() * (fs + fh);
        let mut b = pbroker(pparams(adv), None, [fs, fh, 0.0, 0.0], None);
        pbar(&mut b, [100.0; 4], 1.0, 95.0, 0.0);
        let o = pbar(&mut b, [101.0, 102.0, 100.5, 101.5], 0.0, 95.0, 0.0);
        let m = differs_bits("buy at the open", o[4], 101.0 + a(101.0))
            .or_else(|| differs_bits("its adverse move", o[OAD], a(101.0)));
        if m.is_some() {
            return m;
        }
        let o = pbar(&mut b, [100.0, 100.5, 94.0, 96.0], 0.0, 95.0, 0.0); // the stop inside the bar
        let m = differs_bits("stop at the level", o[5], 95.0 - a(95.0))
            .or_else(|| differs_bits("exit adverse", o[OAD + 1], a(95.0)));
        if m.is_some() {
            return m;
        }
        let mut b = pbroker(pparams(adv), None, [fs, fh, 0.0, 0.0], None);
        pbar(&mut b, [100.0; 4], -1.0, 110.0, 0.0);
        pbar(&mut b, [100.0; 4], 0.0, 110.0, 0.0);
        let o = pbar(&mut b, [120.0, 121.0, 119.0, 120.0], 0.0, 110.0, 0.0); // a gap through a short's stop
        let m = differs_bits("gap: of the open", o[5], 120.0 + a(120.0));
        if m.is_some() {
            return m;
        }
        let mut b = pbroker(pparams(adv), None, [fs, fh, 0.0, 0.0], None);
        pbar(&mut b, [-10.0; 4], 1.0, NAN, 0.0);
        let o = pbar(&mut b, [-10.0, -9.0, -11.0, -9.5], 0.0, NAN, 1.0); // WTI, April 2020: |raw|
        differs_bits("a negative open", o[4], -10.0 + a(-10.0))
            .or_else(|| differs_bits("a market-on-close of the close", o[5], -9.5 - a(-9.5)))
            .or_else(|| differs_bits("its slot", o[OAD + 1], a(-9.5)))
    }

    /// D9 on a grid: everything off the grid summed and rounded up once, after the snap; whole ticks added apart.
    fn percent_on_grid() -> Option<String> {
        let quarter = TickScale::new(1, 4);
        // 0.1 (an off-grid half spread) + 400 * 0.0005 = 0.3: two ticks, plus one whole tick of slippage
        let mut b = pbroker(pparams(1.0), quarter, [0.0005, 0.0, 0.0, 0.1], None);
        pbar(&mut b, [1600.0; 4], 1.0, NAN, 0.0);
        let o = pbar(&mut b, [1600.0; 4], 0.0, NAN, 0.0);
        let m = differs_bits("one round-up", o[4], 1603.0).or_else(|| differs_bits("its slot", o[OAD], 3.0));
        if m.is_some() {
            return m;
        }
        // a few ulps over a tick (300 * 0.0001 = 0.030000000000000002) snaps to that tick, not one more
        let cent = TickScale::new(1, 100);
        let mut b = pbroker(pparams(0.0), cent, [0.0001, 0.0, 0.0, 0.0], None);
        pbar(&mut b, [30_000.0; 4], 1.0, NAN, 0.0);
        let o = pbar(&mut b, [30_000.0; 4], 0.0, NAN, 0.0);
        let m = differs_bits("snapped", o[4], 30_003.0);
        if m.is_some() {
            return m;
        }
        // a half-tick spread on a one-tick market costs a tick, and so does half a tick of slippage with it
        for c in [[0.0, 0.0, 0.0, 0.125], [0.0, 0.0, 0.125, 0.125], [1e-9, 0.0, 0.0, 0.0]] {
            let mut b = pbroker(pparams(0.0), quarter, c, None);
            pbar(&mut b, [400.0; 4], -1.0, NAN, 0.0);
            let o = pbar(&mut b, [400.0; 4], 0.0, NAN, 0.0);
            let m = differs_bits("a tick", o[4], 399.0);
            if m.is_some() {
                return m.map(|m| format!("{c:?}: {m}"));
            }
        }
        None
    }

    /// 0021's impact joins the one round-up under percent costs: 0.1 of half spread and 0.1 of impact are one
    /// tick together, two when rounded apart.
    fn percent_with_impact() -> Option<String> {
        let quarter = TickScale::new(1, 4);
        // impact = price(raw) * k * sqrt(u / W) = 100 * 0.001 * sqrt(10 / 1) ≈ 0.316, + 0.1 = 0.416: two ticks
        let mut b = pbroker(pparams(0.0), quarter, [0.0, 0.0, 0.0, 0.1], Some(0.001));
        pbar(&mut b, [400.0; 4], 1.0, NAN, 0.0);
        let o = pbar(&mut b, [400.0; 4], 0.0, NAN, 0.0);
        let imp = 100.0 * (0.001 * 10.0f64.sqrt());
        differs_bits("joint round-up", o[4], 402.0)
            .or_else(|| differs_bits("the impact before rounding", o[21], 10.0 * imp))
    }

    fn percent_hand_mismatch() -> Option<String> {
        percent_off_grid().or_else(percent_on_grid).or_else(percent_with_impact)
    }

    fn percent_goldens_mismatch() -> Option<String> {
        golden_mismatch("v21_percent_costs")
            .or_else(|| golden_split_mismatch("v21_percent_costs", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn percent_cost_hand_cases() {
        assert_eq!(percent_hand_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_percent_cost_goldens_hold() {
        assert_eq!(percent_goldens_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_percent_cost_bugs_are_caught() {
        for bug in [Bug::PercentOfSignedPrice, Bug::PercentAfterCosts, Bug::CostRoundedDown, Bug::CostSnapSkipped,
                    Bug::CostRoundedApart] {
            crate::panel_tests::assert_caught(bug, percent_hand_mismatch);
        }
        for bug in [Bug::PercentAfterCosts, Bug::CostRoundedDown, Bug::CostRoundedApart] {
            crate::panel_tests::assert_caught(bug, percent_goldens_mismatch);
        }
    }

    // ------------------------------------------------ design 0039, phase 2: cost series

    /// A broker with a cost-series block: `kinds` per field (slippage, half spread, their percents; 1 a series),
    /// the scale and `max_age`, and the constant percents `fs`, `fh` (a percent block when either is set).
    fn sbroker(kinds: [f64; 4], scale: f64, max_age: f64, fs: f64, fh: f64) -> Broker {
        let mut p = [scale, max_age, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0];
        for (j, k) in kinds.iter().enumerate() {
            p[2 + 2 * j] = *k;
        }
        let n = kinds.iter().filter(|k| **k == 1.0).count();
        let blocks = Blocks { percent_costs: if fs != 0.0 || fh != 0.0 { PercentCosts::new(&[fs, fh, 0.0, 0.0]).ok() }
                                             else { None },
                              cost_series: Some(CostSeries::new(&p, &[]).unwrap()), ..Blocks::default() };
        let mut one = pparams(0.01);
        one[0] = 0.0; // the "ignore" policy
        Broker::with_blocks(&vec![0; N_ARGS + n], &one, None, blocks).unwrap()
    }

    /// One bar: OHLC, the entry, an absolute stop, then the series values (in field order).
    fn sbar(b: &mut Broker, px: f64, entry: f64, stop: f64, series: &[f64]) -> [f64; N_OUT] {
        let mut row = vec![px, px, px, px, entry, 0.0, stop, NAN, NAN, 0.0, NAN];
        row.extend_from_slice(series);
        b.step(&row);
        b.out
    }

    /// §3.3: a series read at a close prices the next bar's fills; invalid values are held (warm-up isn't);
    /// warm-up and `max_age` refuse entries; the scale multiplies the series only.
    fn series_hand_mismatch() -> Option<String> {
        let check = |what: &str, got: f64, want: f64| (got != want).then(|| format!("{what}: {got} != {want}"));
        // a slippage series: 0.02 at bar 0's close prices bar 1's entry; bar 1's own 0.5 waits for its close
        let mut b = sbroker([1.0, 0.0, 0.0, 0.0], 1.0, 0.0, 0.0, 0.0);
        sbar(&mut b, 10.0, 1.0, NAN, &[0.02]);
        let out = sbar(&mut b, 10.0, 0.0, NAN, &[0.5]);
        if let Some(m) = check("entry", out[4], 10.0 + (0.01 + 0.02))
            .or_else(|| check("adverse", out[O_ADVERSE], 0.01 + 0.02))
            .or_else(|| check("value", out[O_COSTS], 0.02)) {
            return Some(m);
        }
        // warm-up: NaN, NaN refuse two entries and are not held; then NaN, -1, inf are held at 0.03
        let mut b = sbroker([1.0, 0.0, 0.0, 0.0], 1.0, 0.0, 0.0, 0.0);
        let (mut held, mut unseen) = (Vec::new(), Vec::new());
        for v in [NAN, NAN, 0.03, NAN, -1.0, INF, 0.05] {
            let out = sbar(&mut b, 10.0, if unseen.len() < 2 { 1.0 } else { 0.0 }, NAN, &[v]);
            held.push(out[O_COST_COUNTS]);
            unseen.push(out[O_COST_COUNTS + 1]);
        }
        if held != [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0] || unseen[..2] != [1.0, 1.0] {
            return Some(format!("held {held:?}, unseen {unseen:?}"));
        }
        // max_age = 1: an entry decided with a value two closes old is refused; the stop still fills at it
        let mut b = sbroker([1.0, 0.0, 0.0, 0.0], 1.0, 1.0, 0.0, 0.0);
        sbar(&mut b, 10.0, 0.0, NAN, &[0.02]);
        sbar(&mut b, 10.0, 0.0, NAN, &[NAN]);
        let out = sbar(&mut b, 10.0, 1.0, NAN, &[NAN]);
        if let Some(m) = check("stale", out[O_COST_COUNTS + 2], 1.0).or_else(|| check("pend", out[8], 0.0)) {
            return Some(m);
        }
        let mut b = sbroker([1.0, 0.0, 0.0, 0.0], 1.0, 1.0, 0.0, 0.0);
        sbar(&mut b, 10.0, 1.0, 9.0, &[0.02]);
        sbar(&mut b, 10.0, 0.0, 9.0, &[NAN]);
        sbar(&mut b, 10.0, 0.0, 9.0, &[NAN]);
        let out = sbar(&mut b, 8.0, 0.0, 9.0, &[NAN]);
        if let Some(m) = check("stop", out[5], 8.0 - (0.01 + 0.02)) {
            return Some(m);
        }
        // max_age = 1 and a resting limit at 9: placed while fresh, held back on the two stale bars (counted),
        // filled on the first bar after a fresh value, at that value
        let blocks = Blocks { cost_series: CostSeries::new(&[1.0, 1.0, 0.0, -1.0, 1.0, -1.0, 0.0, -1.0, 0.0, -1.0], &[])
                                  .ok(), ..Blocks::default() };
        let mut p = pparams(0.0);
        p[0] = 0.0;
        p[12] = 1.0; // a limit entry
        let mut b = Broker::with_blocks(&[0; N_ARGS + 1], &p, None, blocks).unwrap();
        let (mut stale, mut filled) = (Vec::new(), Vec::new());
        for (i, (low, h)) in [(10.0, 0.01), (9.5, NAN), (9.5, NAN), (8.0, NAN), (8.0, 0.02), (8.0, 0.02), (8.0, 0.02)]
            .into_iter().enumerate() {
            b.step(&[10.0, 10.0, low, 10.0, if i == 0 { 1.0 } else { 0.0 }, 0.0, NAN, NAN, 9.0, 0.0, NAN, h]);
            stale.push(b.out[O_COST_COUNTS + 2]);
            filled.push(b.out[4]);
        }
        if stale != [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0] || filled[5] != 9.0 + 0.02 || filled[..5].iter().any(|f| !f.is_nan()) {
            return Some(format!("a stale resting entry: stale {stale:?}, fills {filled:?}"));
        }
        // the scale doubles the series (slippage and slippage percent), never the constant half-spread percent
        let mut b = sbroker([1.0, 0.0, 1.0, 0.0], 2.0, 0.0, 0.0, 0.001);
        sbar(&mut b, 100.0, 1.0, NAN, &[0.02, 0.1]);
        let out = sbar(&mut b, 100.0, 0.0, NAN, &[0.02, 0.1]);
        let want = (0.01 + 2.0 * (0.02 + 0.0)) + 100.0 * (0.001 + 2.0 * (0.1 / 100.0 + 0.0));
        check("scaled", out[O_ADVERSE], want)
    }

    fn series_goldens_mismatch() -> Option<String> {
        golden_mismatch("v23_cost_series")
            .or_else(|| golden_split_mismatch("v23_cost_series", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn cost_series_hand_cases() {
        assert_eq!(series_hand_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_cost_series_goldens_hold() {
        assert_eq!(series_goldens_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_cost_series_bugs_are_caught() {
        for bug in [Bug::SeriesReadAtFillBar, Bug::InvalidLatchedAsZero, Bug::WarmupCountedAsHeld,
                    Bug::ScaleOnConstants, Bug::StaleRestFills] {
            crate::panel_tests::assert_caught(bug, series_hand_mismatch);
        }
        for bug in [Bug::SeriesReadAtFillBar, Bug::InvalidLatchedAsZero, Bug::TimetableAtBarEnd,
                    Bug::CostLatchNotSaved] {
            crate::panel_tests::assert_caught(bug, series_goldens_mismatch);
        }
    }

    #[test]
    fn cost_series_check_their_params() {
        let ok = [1.0, 0.0, 1.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0];
        assert!(CostSeries::new(&ok, &[]).is_ok());
        for (k, v) in [(0, -1.0), (0, INF), (1, 0.5), (1, -1.0), (2, 4.0), (2, 3.0), (3, 0.0), (6, 2.0)] {
            let mut bad = ok;
            bad[k] = v;
            assert!(CostSeries::new(&bad, &[]).is_err(), "{k} {v}");
        }
        let none = [1.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0];
        assert!(CostSeries::new(&none, &[]).unwrap_err().contains("no series"));
        let aged = [1.0, 3.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 3.0, 0.0];
        assert!(CostSeries::new(&aged, &[]).is_err()); // timetable 0 is not defined (and max_age has no series)
        // a series in ticks needs a grid
        let ticks = Blocks { cost_series: CostSeries::new(&[1.0, 0.0, 2.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0], &[])
                                 .ok(), ..Blocks::default() };
        assert!(Broker::with_blocks(&[0; N_ARGS + 1], &pparams(0.0), None, ticks.clone()).is_err());
        assert!(Broker::with_blocks(&[0; N_ARGS + 1], &pparams(0.0), TickScale::new(1, 4), ticks).is_ok());
        // the args follow the kinds; the version is IR 23
        let b = sbroker([1.0, 1.0, 0.0, 1.0], 1.0, 0.0, 0.0, 0.0);
        assert_eq!((b.args().len(), b.n_out()), (N_ARGS + 3, 15 + 2 + 3 + 3));
        assert!(b.check_version(21).unwrap_err().contains("needs IR 23"));
        assert!(b.check_version(23).is_ok());
    }

    #[test]
    fn percent_costs_lay_out_their_params_and_outputs() {
        // no args; one output per slot, after every other block's
        let b = pbroker(pparams(0.0), None, [0.001, 0.0, 0.0, 0.0], None);
        assert_eq!((b.n_out(), b.args().len()), (18 + 3, N_ARGS));
        let mut one = pparams(0.0);
        one[0] = 0.0;
        let b = pbroker(one, None, [0.001, 0.0, 0.0, 0.0], None);
        assert_eq!(b.n_out(), 15 + 2);
        let blocks = Blocks { entry_orders: EntryOrders::new(&[0.0, 0.0]).ok(),
                              percent_costs: PercentCosts::new(&[0.001, 0.0, 0.0, 0.0]).ok(), ..Blocks::default() };
        let mut b = Broker::with_blocks(&[0; N_ARGS + 2], &one, None, blocks).unwrap();
        let mut a = [NAN; N_ARGS_MAX];
        a[..4].copy_from_slice(&[10.0; 4]);
        a[4] = 1.0;
        b.step_with_overflow(&a, &mut Overflow::default(), 0);
        let mut a2 = a;
        a2[4] = 0.0;
        b.step_with_overflow(&a2, &mut Overflow::default(), 1);
        assert_eq!(b.outputs().len(), 15 + 3 + 2);
        assert_eq!(b.outputs()[18], 10.0 * 0.001, "entry_adverse after entry orders' three");
        // the params are checked
        for bad in [[1.0, 0.0, 0.0, 0.0], [-0.1, 0.0, 0.0, 0.0], [0.0, NAN, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, INF]] {
            assert!(PercentCosts::new(&bad).is_err(), "{bad:?}");
        }
        assert!(PercentCosts::new(&[0.0; 3]).is_err());
        let off_grid = Blocks { percent_costs: PercentCosts::new(&[0.0, 0.0, 0.1, 0.0]).ok(), ..Blocks::default() };
        assert!(Broker::with_blocks(&[0; N_ARGS], &one, None, off_grid.clone()).is_err());
        assert!(Broker::with_blocks(&[0; N_ARGS], &one, TickScale::new(1, 4), off_grid).is_ok());
        assert!(b.check_version(19).unwrap_err().contains("needs IR 21"));
        assert!(b.check_version(21).is_ok());
    }

    #[test]
    fn the_flag_word_at_ir_21() {
        assert_eq!(parse_flag_word("256", 21), Ok(256));
        assert_eq!(parse_flag_word("397", 21), Ok(397));
        assert!(parse_flag_word("256", 19).unwrap_err().contains("needs IR 21"));
        assert!(parse_flag_word("512", 21).unwrap_err().contains("needs IR 22"));
        assert!(parse_flag_word("1024", 22).unwrap_err().contains("needs IR 23"));
        assert!(parse_flag_word("2048", 23).unwrap_err().contains("needs IR 25"));
        assert!(parse_flag_word("16384", 27).unwrap_err().contains("needs IR 29"));
        assert_eq!(parse_flag_word("16384", 29), Ok(FLAG_SIZING));
        assert!(parse_flag_word("32768", 29).unwrap_err().contains("needs IR 30"));
        assert_eq!(parse_flag_word("32768", 30), Ok(32768));
        assert_eq!(flagged_params(32768), N_PARAMS + 3); // trade state adds no params
        assert!(parse_flag_word("131072", 31).unwrap_err().contains("bits 17 to 52"));
        assert!(parse_flag_word("4096", 25).unwrap_err().contains("needs IR 26"));
        assert_eq!(flagged_params(256), N_PARAMS + 3 + 4);
    }

    #[test]
    fn the_flag_word_at_ir_23() {
        // IR 24: calendar fields, no broker bit; IR 25: account rules, bit 11
        assert_eq!(crate::ir::MAX_VERSION, STRESSED_VERSION); // IR 33: design 0026, bits 5 and 6; IR 32: design 0024's `cs_*` ops, no broker bit; IR 31: scaling, bit 16; IR 30: trade state, bit 15; IR 29: sizing, bit 14; IR 27: LUC-178, bit 13; IR 26: rolls, bit 12
        assert_eq!(parse_flag_word("18", 28), Ok(18));
        assert_eq!(flagged_params(18), flagged_params(2)); // no params
        assert_eq!(parse_flag_word("8201", 27), Ok(8201));
        assert_eq!(flagged_params(8201), flagged_params(9)); // the bit adds no params
        assert_eq!(parse_flag_word("4096", 26), Ok(4096));
        assert_eq!(flagged_params(4096), N_PARAMS + 3 + ROLL_PARAMS);
        assert_eq!(ACCOUNT_RULES_VERSION, COST_SERIES_VERSION + 2);
        assert!(parse_flag_word("2048", 24).unwrap_err().contains("needs IR 25"));
        assert_eq!(parse_flag_word("2048", 25), Ok(2048));
        assert_eq!(flagged_params(2048), N_PARAMS + 3 + ACCOUNT_PARAMS);
        assert_eq!(parse_flag_word("1024", 23), Ok(1024));
        assert_eq!(parse_flag_word("1280", 23), Ok(1280));
        assert!(parse_flag_word("1024", 21).unwrap_err().contains("needs IR 23"));
        assert_eq!(parse_flag_word("1536", 23), Ok(1536)); // with trade management (bit 9)
        assert!(parse_flag_word("2048", 23).unwrap_err().contains("needs IR 25"));
        assert_eq!(flagged_params(1024), N_PARAMS + 3 + 10);
        assert_eq!(flagged_params(1280), N_PARAMS + 3 + 4 + 10);
        assert_eq!(flagged_params(1536), N_PARAMS + 3 + 5 + 10);
    }

    #[test]
    fn a_cost_beyond_the_grid_fills_nothing() {
        // `adv` plus the percent's ticks beyond 2^53: no fill, counted
        let max = MAX_TICKS as f64;
        let mut b = pbroker(pparams(max), TickScale::new(1, 1), [0.5, 0.0, 0.0, 0.0], None);
        let mut overflow = Overflow::default();
        let mut a = [NAN; N_ARGS_MAX];
        a[..4].copy_from_slice(&[10.0; 4]);
        a[4] = 1.0;
        b.step_with_overflow(&a, &mut overflow, 0);
        a[4] = 0.0;
        b.step_with_overflow(&a, &mut overflow, 1);
        assert!(b.out[4].is_nan() && b.qty == 0.0);
        assert!(overflow.count >= 1);
    }

    // ---------------------------------------------------------- trade management (design 0036, phase 2)

    /// A broker with trade management (`m`: fill-bar brackets, the trail flag, the activation level's mode,
    /// breakeven-moves-the-stop, the offset's mode), with entry orders (stop type 1) when `stops`, and `p`'s 15
    /// params.
    fn mgbroker(p: [f64; N_PARAMS], tick: Option<TickScale>, m: [f64; 5], stops: bool) -> Broker {
        let blocks = Blocks { entry_orders: stops.then(|| EntryOrders::new(&[1.0, 0.0]).unwrap()),
                              management: Some(Management::new(&m).unwrap()), ..Blocks::default() };
        Broker::with_blocks(&vec![0; N_ARGS + 2 + if stops { 2 } else { 0 }], &p, tick, blocks).unwrap()
    }

    /// One bar: OHLC, the entry, the stop, the target, the limit, the break-even trigger, the entry's stop level
    /// (with entry orders), the activation level and the offset.
    #[allow(clippy::too_many_arguments)]
    fn mgbar(b: &mut Broker, ohlc: [f64; 4], entry: f64, stop: f64, target: f64, limit: f64, be: f64, level: f64,
             act: f64, off: f64) -> [f64; N_OUT] {
        let mut a = [NAN; N_ARGS_MAX];
        a[..4].copy_from_slice(&ohlc);
        a[4] = entry;
        a[6] = stop;
        a[7] = target;
        a[8] = limit;
        a[10] = be;
        let at = if b.entry_orders {
            a[N_ARGS] = level;
            N_ARGS + 2
        } else {
            N_ARGS
        };
        a[at] = act;
        a[at + 1] = off;
        b.step(&a[..at + 2]);
        b.out
    }

    /// 100 units, no costs; the stop mode, target mode, frozen, the entry type and the break-even mode.
    fn mgparams(stop_mode: f64, target_mode: f64, frozen: f64, entry_type: f64, be_mode: f64) -> [f64; N_PARAMS] {
        let mut p = params(0.0, 100.0, 0.0);
        (p[9], p[10], p[11], p[12], p[13]) = (stop_mode, target_mode, frozen, entry_type, be_mode);
        p
    }

    const OM: usize = O_MANAGEMENT;

    /// §3.4's two worked bars: a buy stop at 10.00 with a stop at 9.90 decided with it. On 9.95 / 10.20 / 9.85 the
    /// path goes to the low first, the entry fills at 10.00 after it and the trade survives the bar; on 9.95 /
    /// 10.05 / 9.80 it fills on the way up and is stopped at 9.90 on the way down, in the same bar. Without
    /// fill-bar brackets the second bar keeps its position.
    fn worked_bars() -> Option<String> {
        for (bar, fill_bar, exit) in [([9.95, 10.20, 9.85, 10.10], 1.0, NAN), ([9.95, 10.05, 9.80, 9.90], 1.0, 9.90),
                                      ([9.95, 10.05, 9.80, 9.90], 0.0, NAN)] {
            let mut b = mgbroker(mgparams(1.0, 0.0, 0.0, 0.0, 0.0), None, [fill_bar, 0.0, 0.0, 0.0, 0.0], true);
            mgbar(&mut b, [9.95; 4], 1.0, 9.90, NAN, NAN, NAN, 10.0, NAN, NAN);
            let o = mgbar(&mut b, bar, 0.0, 9.90, NAN, NAN, NAN, NAN, NAN, NAN);
            let m = differs_bits("entry", o[4], 10.0)
                .or_else(|| differs_bits("exit", o[5], exit))
                .or_else(|| differs_bits("reason", o[6], if exit.is_nan() { 0.0 } else { STOP }))
                .or_else(|| differs_bits("position", o[0], if exit.is_nan() { 100.0 } else { 0.0 }));
            if m.is_some() {
                return m.map(|m| format!("{bar:?} fill_bar {fill_bar}: {m}"));
            }
        }
        None
    }

    /// A fill-bar stop already passed at an intrabar fill fills at the fill point: a buy stop at 10 filled on the
    /// way up from the low (9.9 / 10.2 / 9.8, low first) with a stop at 10.05 decided with it exits at 10.
    fn passed_at_the_fill() -> Option<String> {
        let mut b = mgbroker(mgparams(1.0, 0.0, 0.0, 0.0, 0.0), None, [1.0, 0.0, 0.0, 0.0, 0.0], true);
        mgbar(&mut b, [9.9; 4], 1.0, 10.05, NAN, NAN, NAN, 10.0, NAN, NAN);
        let o = mgbar(&mut b, [9.9, 10.2, 9.8, 10.1], 0.0, NAN, NAN, NAN, NAN, NAN, NAN, NAN);
        differs_bits("entry", o[4], 10.0).or_else(|| differs_bits("exit at the fill point", o[5], 10.0))
    }

    /// A trail re-read at each close: a long from 100 whose bar reaches 102, with a distance of 1, trails at 101;
    /// a distance of 2 on the next bar doesn't loosen it to 100; a low through it stops the trade there. A trail
    /// of 1% of the fill price trails at 101 from the same best price.
    fn trail_ratchets() -> Option<String> {
        let mut b = mgbroker(mgparams(1.0, 0.0, 0.0, 0.0, 0.0), None, [0.0, 1.0, 0.0, 0.0, 0.0], false);
        mgbar(&mut b, [100.0; 4], 1.0, 1.0, NAN, NAN, NAN, NAN, NAN, NAN);
        let o1 = mgbar(&mut b, [100.0, 102.0, 99.5, 101.5], 0.0, 1.0, NAN, NAN, NAN, NAN, NAN, NAN);
        let o2 = mgbar(&mut b, [101.4, 101.5, 101.2, 101.3], 0.0, 2.0, NAN, NAN, NAN, NAN, NAN, NAN);
        let o3 = mgbar(&mut b, [101.2, 101.3, 100.5, 100.8], 0.0, 2.0, NAN, NAN, NAN, NAN, NAN, NAN);
        let m = differs_bits("best", o1[OM], 102.0)
            .or_else(|| differs_bits("trailed", o1[10], 101.0))
            .or_else(|| differs_bits("not loosened", o2[10], 101.0))
            .or_else(|| differs_bits("stopped", o3[5], 101.0));
        if m.is_some() {
            return m;
        }
        let mut b = mgbroker(mgparams(2.0, 0.0, 0.0, 0.0, 0.0), None, [0.0, 1.0, 0.0, 0.0, 0.0], false);
        mgbar(&mut b, [100.0; 4], 1.0, 0.01, NAN, NAN, NAN, NAN, NAN, NAN);
        let o = mgbar(&mut b, [100.0, 102.0, 99.5, 101.5], 0.0, 0.01, NAN, NAN, NAN, NAN, NAN, NAN);
        differs_bits("1% of the fill", o[10], 101.0)
    }

    /// `Breakeven(101, moves="stop")`: a bar through 101 floors the stop at the entry price, 100; the rules' stop
    /// at 95, then 90, can't lower it.
    fn floor_holds() -> Option<String> {
        let mut b = mgbroker(mgparams(1.0, 0.0, 0.0, 0.0, 1.0), None, [0.0, 0.0, 0.0, 1.0, 0.0], false);
        mgbar(&mut b, [100.0; 4], 1.0, 95.0, NAN, NAN, 101.0, NAN, NAN, NAN);
        let o1 = mgbar(&mut b, [100.0, 101.5, 99.0, 101.0], 0.0, 95.0, NAN, NAN, 101.0, NAN, NAN, NAN);
        let o2 = mgbar(&mut b, [101.0, 101.2, 100.5, 101.0], 0.0, 90.0, NAN, NAN, 101.0, NAN, NAN, NAN);
        differs_bits("floor", o1[OM + 1], 100.0)
            .or_else(|| differs_bits("floored", o1[10], 100.0))
            .or_else(|| differs_bits("still floored", o2[10], 100.0))
    }

    /// The best price on the fill bar counts only the path after the fill: a buy limit at 10 on 10.5 / 10.8 / 9.8
    /// / 9.9 (high first) fills on the way down, after the high, so its best is 10 and a 0.5 trail sits at 9.5.
    fn best_after_the_fill() -> Option<String> {
        let mut b = mgbroker(mgparams(1.0, 0.0, 0.0, 1.0, 0.0), None, [0.0, 1.0, 0.0, 0.0, 0.0], false);
        mgbar(&mut b, [10.5; 4], 1.0, 0.5, NAN, 10.0, NAN, NAN, NAN, NAN);
        let o = mgbar(&mut b, [10.5, 10.8, 9.8, 9.9], 0.0, 0.5, NAN, NAN, NAN, NAN, NAN, NAN);
        differs_bits("entry", o[4], 10.0)
            .or_else(|| differs_bits("best", o[OM], 10.0))
            .or_else(|| differs_bits("trail", o[10], 9.5))
    }

    /// A fill-bar trail starts at the fill point, not at the fill price after costs: a buy at the open of 10 with
    /// 0.05 of slippage and a trail of 0.1 trails at 10.02 - 0.1 from its fill bar's close, as without fill-bar
    /// brackets.
    fn trail_from_the_fill_point() -> Option<String> {
        let mut p = mgparams(1.0, 0.0, 0.0, 0.0, 0.0);
        p[5] = 0.05;
        let mut out = [0.0; 2];
        for (k, fill_bar) in [1.0, 0.0].into_iter().enumerate() {
            let mut b = mgbroker(p, None, [fill_bar, 1.0, 0.0, 0.0, 0.0], false);
            mgbar(&mut b, [10.0; 4], 1.0, 0.1, NAN, NAN, NAN, NAN, NAN, NAN);
            out[k] = mgbar(&mut b, [10.0, 10.02, 9.97, 10.0], 0.0, 0.1, NAN, NAN, NAN, NAN, NAN, NAN)[10];
        }
        differs_bits("with fill-bar brackets", out[0], 10.02 - 0.1).or_else(|| differs_bits("without", out[1], 10.02 - 0.1))
    }

    fn management_hand_mismatch() -> Option<String> {
        worked_bars().or_else(passed_at_the_fill)
            .or_else(trail_from_the_fill_point)
            .or_else(trail_ratchets)
            .or_else(floor_holds)
            .or_else(best_after_the_fill)
    }

    // ------------------------------------------------ design 0036, phase 3: sizing
    /// A broker with sizing: `size_mode` as param 1, a constant size of 0 when `series`, no costs.
    fn zbroker(size_mode: f64, entry_type: f64, sizing: Sizing) -> Broker {
        let mut p = eparams(entry_type);
        p[1] = size_mode;
        p[2] = 0.0;
        let args: Vec<usize> = (0..N_ARGS + 2).collect();
        Broker::with_blocks(&args, &p, None, Blocks { sizing: Some(sizing), ..Blocks::default() }).unwrap()
    }

    /// One bar of it: prices, entry, limit level, the size and the lot.
    fn zbar(b: &mut Broker, px: f64, entry: f64, limit: f64, size: f64, lot: f64) -> [f64; N_OUT] {
        b.step(&[px, px, px, px, entry, 0.0, NAN, NAN, limit, 0.0, NAN, size, lot]);
        b.out
    }

    /// $1,000 at a close of 40 is 25 units whatever the next open; at the fill, 20 at 50. A buy limit at 25 is sized
    /// at 25. Lots round toward zero on both sides; a size of 0 lots and a NaN one place nothing and are counted.
    fn sizing_hand_mismatch() -> Option<String> {
        let decide = Sizing { series: true, at_decision: true };
        let mut b = zbroker(1.0, 0.0, decide);
        let o1 = zbar(&mut b, 40.0, 1.0, NAN, 1_000.0, NAN);
        let o2 = zbar(&mut b, 50.0, 0.0, NAN, 7.0, NAN);
        let mut f = zbroker(1.0, 0.0, Sizing { series: true, at_decision: false });
        zbar(&mut f, 40.0, 1.0, NAN, 1_000.0, NAN);
        let o3 = zbar(&mut f, 50.0, 0.0, NAN, 7.0, NAN);
        let mut l = zbroker(1.0, 1.0, decide);
        let o4 = zbar(&mut l, 40.0, 1.0, 25.0, 1_000.0, NAN);
        let mut s = zbroker(1.0, 0.0, decide);
        let o5 = zbar(&mut s, 30.0, -1.0, NAN, 1_000.0, 1.0);
        let mut z = zbroker(1.0, 0.0, decide);
        let o6 = zbar(&mut z, 30.0, 1.0, NAN, 20.0, 1.0);
        let o7 = zbar(&mut z, 30.0, 1.0, NAN, NAN, 1.0);
        differs_bits("decided", o1[O_SIZING], 25.0)
            .or_else(|| differs_bits("filled as decided", o2[12], 25.0))
            .or_else(|| differs_bits("dearer than the cash? no", o2[O_SIZING + 3], 0.0))
            .or_else(|| differs_bits("sized at the fill", o3[12], 20.0))
            .or_else(|| differs_bits("a limit at its level", o4[O_SIZING], 40.0))
            .or_else(|| differs_bits("a sell's lots toward zero", o5[O_SIZING], -33.0))
            .or_else(|| differs_bits("0 lots counted", o6[O_SIZING + 2], 1.0))
            .or_else(|| differs_bits("0 lots placed nothing", o6[8], 0.0))
            .or_else(|| differs_bits("a NaN size counted", o7[O_SIZING + 1], 1.0))
    }

    /// 500 units asked in lots of 100: 10% of 1,234 is one lot, 10% of 600 none, counted; $1,000 at 50% margin and
    /// $7 is two. An exit is never rounded.
    fn cut_lots_mismatch() -> Option<String> {
        let sizing = Some(Sizing { series: true, at_decision: false });
        let args: Vec<usize> = (0..N_ARGS + 5).collect();
        let run = |volumes: [f64; 3]| {
            let capacity = Some(Capacity::new(0.1, 0.0, 0.0).unwrap());
            let mut b = Broker::with_blocks(&args, &eparams(0.0), None, Blocks { capacity, sizing, ..Blocks::default() })
                .unwrap();
            let mut last = NAN;
            volumes.map(|v| {
                let (entry, exit) = if last.is_nan() { (1.0, 0.0) } else { (0.0, 1.0) };
                b.step(&[7.0, 7.0, 7.0, 7.0, entry, exit, NAN, NAN, NAN, 0.0, NAN, last, v, 0.0, 500.0, 100.0]);
                last = v;
                b.out
            })
        };
        let some = run([1_234.0, 333.0, 1_000.0]);
        let none = run([600.0, 600.0, 600.0]);
        let margin = Margin::new(&[0.5, 0.1, NAN, NAN, 0.0, 0.0]).ok();
        let mut p = eparams(0.0);
        p[4] = 1_000.0;
        let mut m = Broker::with_blocks(&args[1..], &p, None, Blocks { margin, sizing, ..Blocks::default() }).unwrap();
        let mut cut = [NAN; N_OUT];
        for entry in [1.0, 0.0] {
            m.step(&[7.0, 7.0, 7.0, 7.0, entry, 0.0, NAN, NAN, NAN, 0.0, NAN, NAN, NAN, 500.0, 100.0]);
            cut = m.out;
        }
        differs_bits("a volume cap", some[1][12], 100.0)
            .or_else(|| differs_bits("its exit, capped at 33.3", some[2][O_CAPACITY + 1], -(0.1 * 333.0)))
            .or_else(|| differs_bits("nothing left", none[1][12], NAN))
            .or_else(|| differs_bits("nothing left is 0 lots", none[1][O_SIZING + 2], 1.0))
            .or_else(|| differs_bits("a margin cut", cut[12], 200.0))
    }

    #[test]
    fn a_cut_entry_is_whole_lots_again() {
        assert_eq!(cut_lots_mismatch(), None);
        crate::panel_tests::assert_caught(Bug::PartOfALotAfterACut, cut_lots_mismatch);
    }

    fn sizing_goldens_mismatch() -> Option<String> {
        golden_mismatch("v29_sizing")
            .or_else(|| golden_split_mismatch("v29_sizing", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn sizing_hand_cases() {
        assert_eq!(sizing_hand_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_sizing_goldens_hold() {
        assert_eq!(sizing_goldens_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_sizing_bugs_are_caught() {
        for bug in [Bug::DecidedSizeRecomputed, Bug::LotsNearest] {
            crate::panel_tests::assert_caught(bug, sizing_hand_mismatch);
            crate::panel_tests::assert_caught(bug, sizing_goldens_mismatch);
        }
    }

    #[test]
    fn the_sizing_block_is_checked() {
        for p in [&[2.0, 0.0][..], &[0.0, NAN], &[1.0], &[0.0, 1.0, 0.0]] {
            assert!(Sizing::new(p).unwrap_err().contains("invalid sizing block"), "{p:?}");
        }
        assert_eq!(Sizing::new(&[1.0, 1.0]), Ok(Sizing { series: true, at_decision: true }));
        let b = zbroker(0.0, 0.0, Sizing { series: true, at_decision: true });
        assert!(b.check_version(28).unwrap_err().contains("needs IR 29"));
        assert_eq!((b.n_out(), b.args().len()), (N_OUT_ONE_EXIT + 4, N_ARGS + 2));
    }

    /// A snapshot whose waiting entry has a quantity on the other side, infinite or missing is refused.
    #[test]
    fn a_decided_size_out_of_range_is_refused() {
        let mut b = zbroker(0.0, 0.0, Sizing { series: true, at_decision: true });
        zbar(&mut b, 10.0, 1.0, NAN, 5.0, NAN);
        for (q, ok) in [(5.0, true), (0.0, true), (-5.0, false), (f64::INFINITY, false), (NAN, false)] {
            b.pend_qty = q;
            let mut bytes = [0u8; 256];
            let mut w = Writer::new(&mut bytes);
            b.save(&mut w);
            let n = w.written();
            let mut c = zbroker(0.0, 0.0, Sizing { series: true, at_decision: true });
            assert_eq!(c.load(&mut Reader::body(&bytes[..n])).is_ok(), ok, "{q}");
        }
    }

    fn management_goldens_mismatch() -> Option<String> {
        golden_mismatch("v22_trade_management")
            .or_else(|| golden_split_mismatch("v22_trade_management", 7))
            .or_else(crate::panel_tests::check_goldens)
    }

    #[test]
    fn management_hand_cases() {
        assert_eq!(management_hand_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_management_goldens_hold() {
        assert_eq!(management_goldens_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_management_bugs_are_caught() {
        for bug in [Bug::FillBarPathFromOpen, Bug::NearExtremeWrongWay, Bug::TrailLoosens, Bug::FloorLostOnUpdate,
                    Bug::BestBeforeFill] {
            crate::panel_tests::assert_caught(bug, management_hand_mismatch);
            crate::panel_tests::assert_caught(bug, management_goldens_mismatch);
        }
    }

    #[test]
    fn management_lays_out_its_params_args_and_outputs() {
        let b = mgbroker(mgparams(2.0, 0.0, 0.0, 0.0, 1.0), None, [1.0, 1.0, 1.0, 1.0, 2.0], false);
        assert_eq!((b.n_out(), b.args().len()), (15 + 2, N_ARGS + 2));
        assert!(b.check_version(21).unwrap_err().contains("needs IR 22"));
        assert!(b.check_version(22).is_ok());
        // after entry orders, in bit order: the activation level and offset are the last two args
        let mut b = mgbroker(mgparams(2.0, 0.0, 0.0, 0.0, 1.0), None, [0.0, 0.0, 0.0, 1.0, 0.0], true);
        let o = mgbar(&mut b, [10.0; 4], 1.0, -0.01, NAN, NAN, 10.5, 11.0, NAN, NAN);
        assert_eq!(o[O_ENTRY_ORDERS], 11.0);
        assert_eq!(b.outputs().len(), 15 + 3 + 2);
        // the params are checked
        for bad in [[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, -1.0],
                    [NAN, 0.0, 0.0, 0.0, 0.0]] {
            assert!(Management::new(&bad).is_err(), "{bad:?}");
        }
        assert!(Management::new(&[1.0; 4]).is_err());
        let blocks = |m: [f64; 5]| Blocks { management: Management::new(&m).ok(), ..Blocks::default() };
        let one = mgparams(1.0, 0.0, 0.0, 0.0, 1.0);
        // a level in ticks needs a grid; a trail needs a stop mode, a floor a trigger mode
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &one, None, blocks([0.0, 1.0, 3.0, 0.0, 0.0])).is_err());
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &one, TickScale::new(1, 4), blocks([0.0, 1.0, 3.0, 0.0, 0.0]))
            .is_ok());
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &mgparams(0.0, 0.0, 0.0, 0.0, 1.0), None,
                                    blocks([0.0, 1.0, 0.0, 0.0, 0.0])).is_err());
        assert!(Broker::with_blocks(&[0; N_ARGS + 2], &mgparams(1.0, 0.0, 0.0, 0.0, 0.0), None,
                                    blocks([0.0, 0.0, 0.0, 1.0, 0.0])).is_err());
        // fill-bar brackets with "reverse": two exit slots; refused with capacity
        let mut rev = one;
        rev[0] = 1.0;
        let b = Broker::with_blocks(&[0; N_ARGS + 2], &rev, None, blocks([1.0, 0.0, 0.0, 0.0, 0.0])).unwrap();
        assert_eq!(b.n_out(), 18 + 2);
        let both = Blocks { capacity: Capacity::new(INF, 0.0, 0.0).ok(), ..blocks([1.0, 0.0, 0.0, 0.0, 0.0]) };
        let err = Broker::with_blocks(&[0; N_ARGS + 5], &rev, None, both).unwrap_err();
        assert!(err.contains("not supported with capacity"), "{err}");
    }

    /// `tv_exit_fill` as it was before design 0036's phase 2, frozen here as the oracle for `path_exit`.
    fn old_tv_exit_fill(side: f64, o: f64, h: f64, l: f64, stop: f64, target: f64, ticked: bool)
                        -> Option<(f64, f64)> {
        let has_s = stop.is_finite();
        let has_t = target.is_finite();
        let (hit_s, hit_t);
        if side > 0.0 {
            if has_s && o <= stop {
                return Some((o, STOP));
            }
            if has_t && o >= target {
                return Some((o, TARGET));
            }
            hit_s = has_s && l <= stop;
            hit_t = has_t && h >= target;
        } else {
            if has_s && o >= stop {
                return Some((o, STOP));
            }
            if has_t && o <= target {
                return Some((o, TARGET));
            }
            hit_s = has_s && h >= stop;
            hit_t = has_t && l <= target;
        }
        if hit_s && hit_t {
            let high_first = if ticked { ticks(h) - ticks(o) < ticks(o) - ticks(l) } else { (h - o) < (o - l) };
            return Some(if (side > 0.0) == high_first { (target, TARGET) } else { (stop, STOP) });
        }
        if hit_s {
            return Some((stop, STOP));
        }
        if hit_t {
            return Some((target, TARGET));
        }
        None
    }

    /// `tv_exit_fill` (now `path_exit` from the open) gives exactly the old results on random bars, including a
    /// high below the low, an open outside the bar, NaN, infinite and equal levels, and tick counts.
    #[test]
    #[cfg_attr(miri, ignore = "over 2 minutes under Miri")]
    fn tv_exit_fill_is_the_old_rule() {
        fn pick(rng: &mut crate::panel_tests::Rng, ticked: bool) -> f64 {
            let r = rng.next();
            if ticked {
                (90 + r % 21) as f64
            } else {
                [100.0, 99.5, 100.5, 90.0 + (r % 2000) as f64 / 100.0][(r >> 20) as usize % 4]
            }
        }
        let mut rng = crate::panel_tests::Rng(0x9e37_79b9_7f4a_7c15);
        let mut inverted = 0;
        for _ in 0..500_000 {
            let ticked = rng.next() % 3 == 0;
            let (o, a, b) = (pick(&mut rng, ticked), pick(&mut rng, ticked), pick(&mut rng, ticked));
            let flip = rng.next() % 10 < 3;
            let (h, l) = if flip { (a, b) } else { (a.max(b), a.min(b)) };
            inverted += usize::from(h < l);
            let levels = [pick(&mut rng, ticked), pick(&mut rng, ticked), NAN, INF, -INF, o, h, l];
            let stop = levels[rng.next() as usize % levels.len()];
            let target = levels[rng.next() as usize % levels.len()];
            let side = if rng.next() % 2 == 0 { 1.0 } else { -1.0 };
            let (got, want) = (tv_exit_fill(side, o, h, l, stop, target, ticked),
                               old_tv_exit_fill(side, o, h, l, stop, target, ticked));
            assert_eq!(got, want, "{side} {o} {h} {l} {stop} {target} {ticked}");
        }
        assert!(inverted > 50_000, "{inverted}");
        // the review's bar: a long, stop 98, target 100.5, on 99 / 96 / 100: held
        assert_eq!(tv_exit_fill(1.0, 99.0, 96.0, 100.0, 98.0, 100.5, false), None);
    }

    #[test]
    fn the_flag_word_at_ir_22() {
        assert_eq!((MANAGEMENT_VERSION, COST_SERIES_VERSION), (22, 23));
        assert_eq!(parse_flag_word("512", 22), Ok(512));
        assert_eq!(parse_flag_word("909", 22), Ok(909));
        assert!(parse_flag_word("1024", 22).unwrap_err().contains("needs IR 23"));
        assert_eq!(flagged_params(512), N_PARAMS + 3 + 5);
        assert_eq!(flagged_params(909), N_PARAMS + 3 + 3 + 6 + 5 + 2 + 4 + 5);
    }

    #[test]
    fn a_management_broker_saves_its_trade_state() {
        let p = mgparams(2.0, 0.0, 1.0, 0.0, 1.0);
        let m = [1.0, 1.0, 1.0, 1.0, 2.0];
        let mut b = mgbroker(p, None, m, false);
        mgbar(&mut b, [100.0; 4], 1.0, 0.01, NAN, NAN, 101.0, NAN, 100.5, 0.001);
        mgbar(&mut b, [100.0, 101.5, 99.8, 101.2], 0.0, 0.01, NAN, NAN, 101.0, NAN, 100.5, 0.001);
        assert!(b.trail_on && !b.floor.is_nan() && !b.best.is_nan());
        let mut bytes = [0u8; 256];
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        let mut plain = Writer::new(&mut []);
        Broker::new(&[0; N_ARGS], &p).unwrap().save(&mut plain);
        assert_eq!(n, plain.written() + 8 * 3 + 1, "the best price, the trail flag, its distance, the floor");
        let mut again = mgbroker(p, None, m, false);
        again.load(&mut Reader::body(&bytes[..n])).unwrap();
        for bar in [[101.2, 102.5, 101.0, 102.0], [102.0, 102.1, 100.9, 101.0]] {
            let x = mgbar(&mut b, bar, 0.0, 0.01, NAN, NAN, 101.0, NAN, 100.5, 0.001);
            let y = mgbar(&mut again, bar, 0.0, 0.01, NAN, NAN, 101.0, NAN, 100.5, 0.001);
            assert!(x.iter().zip(&y).all(|(a, b)| crate::panel_tests::same(*a, *b)), "{x:?} != {y:?}");
        }
        // a trail on a broker without one is no state a stream can be in
        let p = mgparams(1.0, 0.0, 0.0, 0.0, 1.0);
        let mut b = mgbroker(p, None, [0.0, 0.0, 0.0, 1.0, 0.0], false);
        b.trail_on = true;
        let mut w = Writer::new(&mut bytes);
        b.save(&mut w);
        let n = w.written();
        assert!(mgbroker(p, None, [0.0, 0.0, 0.0, 1.0, 0.0], false).load(&mut Reader::body(&bytes[..n])).is_err());
    }

    // ---------------------------------------------------------- account rules (design 0037)

    /// The account-rules goldens (IR 25), written by the Python engine (`tests/account_rules_golden_program.py`).
    const ACCOUNT_GOLDENS: [&str; 4] =
        ["v25_account_rules", "v25_account_eod", "v25_account_worst", "v25_account_cases"];

    /// Each account golden through both schedules, and split by snapshots every 7 rows.
    fn account_goldens_mismatch() -> Option<String> {
        ACCOUNT_GOLDENS.iter().find_map(|g| golden_mismatch(g).or_else(|| golden_split_mismatch(g, 7)))
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn the_account_goldens_hold() {
        assert_eq!(account_goldens_mismatch(), None);
    }

    /// §8.3's planted bugs that the Rust broker can hold, each caught by the goldens, then reverted.
    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_account_bugs_are_caught() {
        let bugs = [Bug::AccountCheckAtClose, Bug::AccountLevelInactiveOnFillBar, Bug::AccountLevelRoundedWithTrader,
                    Bug::AccountDailyFloorAtMidnight, Bug::AccountLateDayClosedOnNextClose,
                    Bug::AccountLevelAboveOpenDiscarded, Bug::AccountReversalLegAfterBreach,
                    Bug::AccountForcedFlattenCancelledByRoll, Bug::AccountPeakBeforeAdverseSegment,
                    Bug::AccountEodPeakIntraday, Bug::AccountLockIgnored, Bug::AccountThresholdFalls,
                    Bug::AccountTargetWithPositionOpen, Bug::AccountPausedDayCarried, Bug::AccountRestKeptAfterPause,
                    Bug::AccountWorstAvoidsRule, Bug::AccountMissedReportedAsReached,
                    Bug::AccountEntriesRefusedOnlyAtFill, Bug::AccountAmbiguitySkippedAfterIntrabarFill,
                    Bug::AccountFlatOnBarContainingInstant, Bug::AccountNewLegCountedTwice,
                    Bug::AccountContractCutAfterMargin, Bug::AccountStopAtLevelNotRecorded,
                    Bug::AccountPausedLimitFiresAgain];
        assert_eq!(account_goldens_mismatch(), None);
        let mut missed = Vec::new();
        for bug in bugs {
            crate::cs::plant(Some(bug));
            let caught = account_goldens_mismatch();
            crate::cs::plant(None);
            if caught.is_none() {
                missed.push(bug);
            }
        }
        assert_eq!(missed, [], "planted bugs the account goldens miss");
        assert_eq!(account_goldens_mismatch(), None);
    }

    // ---------------------------------------------------------- design 0026, phase 2: the delay and the worst fill

    /// A broker with 15 params `p` and the stresses: `delay` bars (0: none) and the worst fill.
    fn xbroker(p: [f64; N_PARAMS], tick: Option<TickScale>, delay: f64, worst_fill: bool, stops: bool) -> Broker {
        let delay = if delay == 0.0 { None } else { Some(DelayLine::new(delay).unwrap()) };
        let entry_orders = if stops { Some(EntryOrders::new(&[1.0, 0.0]).unwrap()) } else { None };
        let n = N_ARGS + if stops { 2 } else { 0 };
        Broker::with_blocks(&[0; N_ARGS + 2][..n], &p, tick,
                            Blocks { delay, worst_fill, entry_orders, ..Blocks::default() }).unwrap()
    }

    /// units(1), a cost of 0.25 a unit, absolute stop and target.
    fn xparams(policy: f64, entry_type: f64) -> [f64; N_PARAMS] {
        [policy, 0.0, 1.0, 1.0, 10_000.0, 0.25, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, entry_type, 0.0, 1.0]
    }

    /// One bar: (open, high, low, close), then entry, exit, stop, target, market-on-close.
    fn xbar(b: &mut Broker, ohlc: [f64; 4], entry: f64, exit: f64, stop: f64, target: f64, moc: f64) -> [f64; N_OUT] {
        let [o, h, l, c] = ohlc;
        b.step(&[o, h, l, c, entry, exit, stop, target, NAN, moc, NAN]);
        b.out
    }

    const WIDE: [f64; 4] = [100.0, 103.0, 98.0, 101.0];

    /// §3.3's table: the price of each fill, before the cost of 0.25.
    fn worst_table() -> Option<String> {
        let mut b = xbroker(xparams(1.0, 0.0), None, 0.0, true, false);
        xbar(&mut b, WIDE, 1.0, 0.0, NAN, NAN, 0.0);
        let o = xbar(&mut b, WIDE, -1.0, 0.0, NAN, NAN, 0.0);
        let mut m = differs("a market buy", o[4], 103.25);
        let o = xbar(&mut b, WIDE, 0.0, 1.0, NAN, NAN, 0.0); // reversed: both legs sell
        m = m.or_else(|| differs("the reversal's close", o[5], 97.75)).or_else(|| differs("its entry", o[4], 97.75));
        let o = xbar(&mut b, WIDE, 1.0, 0.0, 90.0, 120.0, 0.0);
        m = m.or_else(|| differs("a market exit of a short", o[5], 103.25));
        xbar(&mut b, WIDE, 0.0, 0.0, 99.0, 102.0, 0.0); // long again, its brackets placed at this close
        let o = xbar(&mut b, WIDE, 0.0, 0.0, NAN, NAN, 0.0); // reaches both (the low nearer: the stop first either way)
        m = m.or_else(|| differs("a stop", o[5], 97.75)).or_else(|| differs("its reason", o[6], STOP));
        // the high nearer the open: the target first today, the stop first here
        for (bar, px, why) in [([100.0, 102.5, 97.0, 98.0], 96.75, STOP), ([100.0, 102.5, 99.5, 100.0], 101.75, TARGET),
                               ([102.5, 104.0, 97.0, 98.0], 102.25, TARGET), ([98.5, 104.0, 97.0, 98.0], 96.75, STOP)] {
            let mut b = xbroker(xparams(0.0, 0.0), None, 0.0, true, false);
            xbar(&mut b, WIDE, 1.0, 0.0, NAN, NAN, 0.0);
            xbar(&mut b, WIDE, 0.0, 0.0, 99.0, 102.0, 0.0);
            let o = xbar(&mut b, bar, 0.0, 0.0, NAN, NAN, 0.0);
            m = m.or_else(|| differs("a bracket", o[5], px)).or_else(|| differs("its reason", o[6], why));
        }
        let mut b = xbroker(xparams(0.0, 0.0), None, 0.0, true, false);
        xbar(&mut b, WIDE, 1.0, 0.0, NAN, NAN, 0.0);
        let o = xbar(&mut b, WIDE, 0.0, 0.0, NAN, NAN, 1.0);
        m.or_else(|| differs("a market-on-close", o[5], 100.75))
    }

    /// The entries that rest: a limit keeps its level, a stop fills at the extreme, a stop-limit no further than its
    /// limit. (side, limit, stop, the bar, the price before the cost)
    fn worst_rests() -> Option<String> {
        let mut m = None;
        for (side, limit, stop, bar, px) in [
            (1.0, 99.0, NAN, WIDE, 99.0), (1.0, 101.0, NAN, WIDE, 100.0), (-1.0, 102.0, NAN, WIDE, 102.0),
            (1.0, NAN, 102.0, WIDE, 103.0), (1.0, NAN, 99.0, WIDE, 103.0), (-1.0, NAN, 99.0, WIDE, 98.0),
            (1.0, 102.5, 102.0, WIDE, 102.5), (1.0, 104.0, 102.0, WIDE, 103.0), (-1.0, 98.5, 99.0, WIDE, 98.5),
            (1.0, 99.5, 99.0, WIDE, 99.5), // its gap triggers it: a limit
        ] {
            let mut p = xparams(0.0, if limit.is_nan() { 0.0 } else { 1.0 });
            p[14] = 0.0;
            let mut b = Broker::with_blocks(&[0; N_ARGS + 2], &p, None, Blocks {
                worst_fill: true,
                entry_orders: EntryOrders::new(&[if f64::is_nan(stop) { 0.0 } else { 1.0 }, 0.0]).ok(),
                ..Blocks::default() }).unwrap();
            let [o, h, l, c] = [100.0, 100.0, 100.0, 100.0];
            b.step(&[o, h, l, c, side, 0.0, NAN, NAN, limit, 0.0, NAN, stop, 0.0]);
            let [o, h, l, c] = bar;
            b.step(&[o, h, l, c, 0.0, 0.0, NAN, NAN, NAN, 0.0, NAN, NAN, 0.0]);
            m = m.or_else(|| differs(&format!("side {side}, limit {limit}, stop {stop}"), b.out[4], px + side * 0.25));
        }
        m
    }

    /// A delay of `d` bars against the same broker fed the args `d` bars late, on bars that decide every order; the
    /// market-on-close is not late.
    fn delay_by_hand() -> Option<String> {
        for d in [1usize, 2, 5] {
            let mut late = xbroker(xparams(1.0, 0.0), None, d as f64, false, false);
            let mut plain = xbroker(xparams(1.0, 0.0), None, 0.0, false, false);
            let row = |t: usize| {
                let c = 100.0 + ((t * 7) % 11) as f64;
                let args = [[1.0, 0.0, -1.0, 0.0, 0.0][t % 5], f64::from(u8::from(t % 7 == 3)), c - 4.0, c + 3.0];
                ([c - 1.0, if t % 13 == 12 { NAN } else { c + 2.0 }, c - 2.0, c], args, f64::from(u8::from(t % 9 == 8)))
            };
            let mut priced = Vec::new(); // the bars with prices so far: those the delay counts
            for t in 0..60 {
                let (bar, [e, x, s, g], moc) = row(t);
                let got = xbar(&mut late, bar, e, x, s, g, moc);
                if !bar[1].is_nan() {
                    priced.push(t);
                }
                let [e, x, s, g] = match priced.len().checked_sub(d + 1) {
                    Some(k) => row(priced[k]).1,
                    None => [0.0, 0.0, NAN, NAN],
                };
                let want = xbar(&mut plain, bar, e, x, s, g, moc);
                if let Some(j) = (0..N_OUT).find(|&j| !crate::panel_tests::same(got[j], want[j])) {
                    return Some(format!("delay {d}, output {j} on bar {t}: {} != {}", got[j], want[j]));
                }
            }
        }
        None
    }

    /// What the broker reads before the first decision (the account is flat then, so no output shows a wrong exit).
    fn first_reads() -> Option<String> {
        let mut line = DelayLine::new(2.0).unwrap();
        for k in 0..3 {
            let mut x = [7.0 + f64::from(k); N_ARGS_MAX];
            line.swap(&mut x);
            for (j, (&p, empty)) in DelayLine::PLACES.iter().zip(DelayLine::EMPTY).enumerate() {
                let want = if k < 2 { empty } else { 7.0 };
                if !crate::panel_tests::same(x[p], want) {
                    return Some(format!("order arg {j} on bar {k}: {} != {want}", x[p]));
                }
            }
            if x[9] != 7.0 + f64::from(k) {
                return Some("the market-on-close is late".into());
            }
        }
        None
    }

    fn stressed_mismatch() -> Option<String> {
        worst_table()
            .or_else(first_reads)
            .or_else(worst_rests)
            .or_else(delay_by_hand)
            .or_else(|| ["v33_delay", "v33_worst_fill"].iter()
                .find_map(|g| golden_mismatch(g).or_else(|| golden_split_mismatch(g, 7))))
    }

    #[test]
    #[cfg_attr(miri, ignore = "replays golden files: over 2 minutes under Miri")]
    fn stressed_brokers_hold() {
        assert_eq!(stressed_mismatch(), None);
    }

    #[test]
    #[cfg_attr(miri, ignore = "re-runs its checks with a bug planted: over 2 minutes under Miri")]
    fn planted_stress_bugs_are_caught() {
        for bug in [Bug::DelayReadEarly, Bug::DelayedExitStartsTrue, Bug::SplitKeepsDelayed, Bug::WorstFillOnTarget,
                    Bug::WorstNearerTheOpen] {
            crate::cs::plant(Some(bug));
            let caught = stressed_mismatch();
            crate::cs::plant(None);
            assert!(caught.is_some(), "{bug:?} was not caught");
        }
        assert_eq!(stressed_mismatch(), None);
    }

    #[test]
    fn the_stresses_are_checked() {
        for d in [0.0, 65.0, 1.5, -1.0, NAN, f64::INFINITY] {
            assert!(DelayLine::new(d).unwrap_err().contains("from 1 to 64"), "{d}");
        }
        let b = xbroker(xparams(0.0, 0.0), None, 64.0, true, false);
        assert_eq!(b.n_out(), N_OUT_ONE_EXIT); // no outputs of their own
        assert!(b.check_version(27).unwrap_err().contains("needs IR 33"));
        assert!(b.check_version(33).is_ok());
        assert_eq!((parse_flag_word("96", 33), flagged_params(96), flagged_params(32)),
                   (Ok(96), N_PARAMS + 4, N_PARAMS + 3));
        let roll = RollBlock::new(&[0.0; ROLL_PARAMS]).ok();
        for (worst_fill, delay) in [(true, None), (false, DelayLine::new(1.0).ok())] {
            let e = Broker::with_blocks(&[0; N_ARGS + 3], &xparams(0.0, 0.0), None,
                                        Blocks { worst_fill, delay, roll, ..Blocks::default() }).unwrap_err();
            assert!(e.contains("futures rolls"), "{e}");
        }
    }

    #[test]
    fn a_delayed_broker_saves_its_line() {
        for stops in [false, true] {
            let mut b = xbroker(xparams(0.0, 0.0), None, 3.0, false, stops);
            for k in 0..5 {
                xbar(&mut b, WIDE, f64::from(k), 0.0, 90.0, NAN, 0.0);
            }
            let save = |b: &Broker| {
                let mut bytes = vec![0u8; 1024];
                let mut w = Writer::new(&mut bytes);
                b.save(&mut w);
                let n = w.written();
                bytes.truncate(n);
                bytes
            };
            let bytes = save(&b);
            let plain = 10 * 8 + 2 + if stops { 16 } else { 0 };
            let line = 8 + 3 * 8 * if stops { 8 } else { 6 };
            assert_eq!(bytes.len(), plain + line);
            let mut again = xbroker(xparams(0.0, 0.0), None, 3.0, false, stops);
            again.load(&mut Reader::body(&bytes)).unwrap();
            assert_eq!(save(&again), bytes);
            for at in [3.0f64, -1.0, 0.5, NAN] {
                let mut bad = bytes.clone();
                bad[plain..plain + 8].copy_from_slice(&at.to_le_bytes());
                assert!(again.load(&mut Reader::body(&bad)).is_err(), "{at}");
            }
        }
    }
}
