//! Cross-sectional ops (design 0004): one row of a `cs_*` node over N lanes.
//!
//! This mirrors `cs_row` / `_cs_group` in `python/weir/engine_py.py`
//! operation for operation, so the two engines give the same bits:
//!
//! - A lane is in the cross-section if it is present, its value is not NaN,
//!   its group (`by`) is not NaN and its filter (`among`) is neither NaN nor
//!   zero. Every other lane gets NaN.
//! - Groups are the distinct `by` values (`-0.0` and `0.0` are one group).
//! - Sums run over a group's members **in lane order**, with the same
//!   Neumaier compensation as the windows.
//! - Ranks and `cs_top` / `cs_bottom` sort `(value, lane)` pairs, so ties are
//!   deterministic; ranks average over ties (pandas `method="average"`).
//! - `cs_zscore` is the two-pass sample z-score (`ddof`), NaN for fewer than
//!   `ddof + 1` members or when every member is exactly equal.
//!
//! - `cs_account` (design 0004, phase 5) is the account total of a panel
//!   strategy: each lane's *latest* non-NaN value, held while the lane is
//!   absent, summed in lane order, plus `sleeve` for each of the `n_sleeves`
//!   sleeves no lane has filled yet. It is the one `cs` op with state (the
//!   held value, one per lane, in `Cs::held`); see `account_sum`.
//!
//! - The research ops (design 0024): `cs_quantile` and `cs_winsorize` read the
//!   members' values in total order, `cs_bucket` the ranks' tie runs in whole
//!   numbers, and `cs_reg` fits a regression per group (`cs_reg_row`).
//!
//! The functions never allocate: the caller passes scratch slices, sized by
//! the number of lanes and of a regression's exposures.
//!
//! On the tick path (design 0006, §4.2): no `unwrap`, `expect`, `panic!` or
//! `unreachable!` (denied below); indexing is in range by construction (the
//! parser's checks, noted where it matters).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreachable)]

use std::cmp::Ordering;

use crate::kernels::{Neumaier, NAN};
use crate::rolling::{quantile_of, NEAREST_RANK_TOL};

/// The most exposures of a `cs_reg` (design 0024, D9): its matrices live on the stack.
pub(crate) const MAX_EXPOSURES: usize = 16;

/// `cs_reg` kinds (design 0024, §5.2).
pub(crate) const REG_SLOPE: u8 = 0;
pub(crate) const REG_INTERCEPT: u8 = 1;
pub(crate) const REG_FITTED: u8 = 2;
pub(crate) const REG_RESIDUAL: u8 = 3;
pub(crate) const REG_R2: u8 = 4;
pub(crate) const REG_STATUS: u8 = 5;

/// A pivot at or below this share of its exposure's variation is collinear: 2^-26 (§3.4).
const PIVOT_TOL: f64 = 1.0 / (1u64 << 26) as f64;

/// An exposure whose variation is at or below this share of its own squares, about 1e-12 of its size, is rounding
/// around a constant, not a spread: 2^-80.
const LEVEL_TOL: f64 = 1.0 / (1u128 << 80) as f64;

/// Which cross-sectional op, with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CsOp {
    Rank { pct: bool },
    Mean,
    Demean,
    Zscore { ddof: usize },
    Count,
    Sum,
    Top(usize),
    Bottom(usize),
    /// `cs_account`: `n` sleeves of `sleeve` each (the bits of an `f64`, so the enum stays `Eq`).
    Account { n: usize, sleeve: u64 },
    // design 0024; floats as bits, as `sleeve` is
    Quantile { q: u64, interp: u8 },
    Std { ddof: usize },
    Winsorize { lower: u64, upper: u64 },
    /// `cs_bucket` into this many buckets.
    Bucket(usize),
    /// `cs_reg`: output `kind` (`REG_*`) of the regression on `p` exposures (1 to `MAX_EXPOSURES`), for exposure
    /// `i < p` when it is a slope, in groups of at least `min` members.
    Reg { kind: u8, i: u8, p: u8, min: usize },
}

/// A `cs_*` node: the op, its value argument, and its optional group and
/// filter arguments (an empty slot in the IR is a constant NaN, read here as
/// `None`).
#[derive(Clone, Debug)]
pub(crate) struct Cs {
    pub op: CsOp,
    pub x: usize,
    pub by: Option<usize>,
    pub among: Option<usize>,
    /// The three argument nodes as written, empty slots included.
    pub args: [usize; 3],
    /// `cs_reg` only: its `absorb` argument as written, then its exposures. Empty for every other op.
    pub more: Box<[usize]>,
    /// `cs_reg` only: whether `absorb` (`more[0]`) is given.
    pub absorbs: bool,
    /// `cs_account` only: this lane's latest non-NaN value, NaN until it has
    /// one. Each lane keeps its own copy of the node, so this is per lane.
    pub held: f64,
}

/// Bugs the unit tests plant in the panel kernels to check that the tests
/// catch them (design 0004, §5). Outside `cfg(test)` nothing is ever planted
/// and every check compiles to `false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Bug {
    /// An absent lane steps its per-lane kernels with NaN inputs.
    AbsentStepsNan,
    /// A cross-sectional sum adds the members smallest first, not in lane order.
    ValueOrderSum,
    /// `cs_rank` ranks ties one after another by value instead of averaging them.
    TiesByValue,
    /// `cs_count` counts absent lanes (with whatever value they held last).
    AbsentCounted,
    /// A lane added to a live panel copies lane 0's state instead of starting fresh.
    StaleNewLane,
    /// An absent lane's broker steps again on the lane's last present bar (a
    /// forward-filled gap), in the live schedule only.
    AbsentBrokerStepped,
    /// `cs_account` adds the sleeves smallest first instead of in lane order.
    SleevesInValueOrder,
    // the portfolio (design 0015, §8); `StaleNewLane` covers its new lanes too
    /// The portfolio's account sums the holdings smallest first, not in lane order.
    PortfolioValueOrder,
    /// The portfolio fills its buys before its sells.
    BuysBeforeSells,
    /// The cost solve stops after its first step (fees on the pre-trade equity) in `"solve"` mode.
    SolvePreTrade,
    /// The solve's two-cycle resolves to the larger iterate.
    TwoCycleMax,
    /// An absent lane trades at its stale mark in `"hold"` mode.
    AbsentTradesAtMark,
    /// A delisting lane's position is left open.
    DelistingLeftOpen,
    /// The rebalance flag is read from lane 0 only.
    RebalanceLaneZero,
    /// The portfolio rebalances on every bar (drifted weights reset to target).
    RebalanceEveryBar,
    /// A live panel's snapshot leaves the portfolio's state out (and its restore reads none).
    PortfolioNotSaved,
    /// The portfolio sizes its orders against the units after this row's open fills, counted again.
    OrdersFromPostFillPositions,
    /// Lots are rounded to the nearest instead of toward zero (design 0015, D8).
    LotsNearest,
    /// A buy scaled for a cash shortfall isn't checked against the minimum notional again.
    ScaledBuyNotChecked,
    /// A scaled buy's order is rounded to the lot instead of the position it leaves.
    ScaledOrderRounded,
    // the broker's two exit slots (design 0016, §6)
    /// A bar's second exit is written over slot 1 (the overwrite before 0016).
    SecondExitOverSlot1,
    /// The market-on-close is skipped after a reversal at the same bar's open.
    CloseSkippedAfterReversal,
    /// The reversal's close is charged the new entry's commission.
    ReversalChargedNewEntry,
    // the long panel layout (LUC-57)
    /// A long panel's row-to-lane map is off by one: cell i is put in the lane of cell i - 1.
    LongLaneOffByOne,
    /// A long panel's outputs are scattered back from the next step: cell i gets step `pos[i] + 1` (LUC-71).
    LongScatterNextStep,
    /// A `cs` node of the batch schedule reads each lane's previous row (another timestamp) instead of this one.
    CsReadsOtherRow,
    // a backtest in chunks (design 0032, §4)
    /// A `BatchRun` or `PanelBatchRun` starts every call with fresh kernels.
    BatchRunStartsAfresh,
    /// A `PanelBatchRun` numbers each chunk's lanes in the order the chunk first shows them.
    ChunkRenumbersLanes,
    // output selection on the long layout (design 0017, phase 5)
    /// A selected output is written to the next selected output's column.
    SelectedOutputShifted,
    // higher timeframes (design 0018, §6)
    /// The table cursor moves one bucket per row, so it doesn't get past a gap.
    CursorStuckAtGap,
    /// A gated node steps on rows where its gate is false.
    GateStepsOnFalse,
    /// The last bucket of every run is decoded one period (one step) late.
    RunOffByOnePeriod,
    /// A bucket's accumulators are reset after its opening row instead of before it.
    SoFarResetWrongRow,
    // `fresh` (design 0018, phase 4)
    /// `fresh` compares a lane's completed bucket with the newest one any lane has completed (state
    /// shared across lanes) instead of the calendar's latest ended bucket.
    FreshAcrossLanes,
    /// `fresh` is true only where the lane itself had the closing row: a bucket finished by the gap
    /// rule (its last bar missing, closed on the lane's next row) is never fresh.
    FreshOnlyOnClosingRow,
    /// A restored `fresh` kernel doesn't find the bucket after its completed one again (`next_end`
    /// left as a fresh kernel has it).
    FreshNotRestored,
    /// `fresh` holds for one bucket length after the completed bucket's end, instead of until the
    /// calendar's next bucket ends: wrong across nights, weekends and holidays.
    FreshByBucketLength,
    // rolling order statistics and co-moments (design 0019, §6.4 and §11)
    /// A leaving value is removed by numeric order (`<`) instead of total order: -0.0 and +0.0 confused.
    RemovedByNumericOrder,
    /// A leaving value isn't removed when the window holds a duplicate of it.
    LeavingKeptBesideDuplicate,
    /// A NaN is inserted into the sorted window.
    NanInserted,
    /// A time window's `pct` rank divides by its ticks, NaN ones included, instead of its values.
    PctCountsNanTicks,
    /// Linear interpolation written `(1 - f)·a + f·b` instead of pandas' `a + (b - a)·f`.
    LinearWrittenOtherwise,
    /// The co-moments are never recomputed exactly.
    NoRecompute,
    /// The recompute keeps the old pivots.
    PivotNotMoved,
    /// A pair with only x NaN is treated as complete.
    OnlyXNanComplete,
    /// x enters the moments unshifted (its pivot pinned at 0).
    XNotShifted,
    /// `cov` divides by k (ddof = 0).
    CovDdof0,
    /// `corr` is not clamped to [-1, 1].
    CorrNotClamped,
    /// `r2` is not clamped to at most 1.
    R2NotClamped,
    /// No run counter: a window constant by sliding keeps a rounding residue.
    NoRunCounter,
    /// The sorted window is written to the snapshot and read back instead of rebuilt from the ring.
    SortedWindowSaved,
    /// The regression's row counter is saved as 0.
    RegressionCounterNotSaved,
    // the capacity broker (design 0021, §6)
    /// Each fill capped alone (the bar's running total ignored): a reversal's legs each get the whole budget.
    BudgetNotShared,
    /// Impact on the fill's own participation `q / W` instead of the bar's `u / W`.
    ImpactOnOwnFill,
    /// An entry's cut part kept pending for the next open.
    EntryRestCarried,
    /// An exit's unfilled rest cancelled (no rest carried).
    ExitRestCancelled,
    /// The entry commission subtracted on the first partial exit.
    EntryCommissionOnFirstPartial,
    /// The brackets left active while a rest is pending.
    BracketWhileExiting,
    /// The delisting close capped like any exit.
    DelistingCapped,
    /// A NaN volume read as no cap.
    NanVolumeNoCap,
    /// Fills at the open capped by the fill bar's own volume (the open reference ignored).
    OpenFillsReadTheBar,
    /// Every market-on-close forced, the user's own too (the delisting read from the market-on-close argument).
    DelistingFromMarketOnClose,
    /// A forced fill with no usable volume gives a NaN impact.
    NanImpactWithoutVolume,
    /// Impact rounded to the nearest tick instead of up.
    ImpactNearestTick,
    /// An entry sized with the impact it expects included.
    SizingWithImpact,
    // margin and financing (design 0022, §8.5)
    /// The liquidation checked on the close instead of on the bar's adverse extreme.
    LiquidationOnClose,
    /// The level computed with the maintenance on the entry price instead of on the level itself.
    LevelOnEntryPrice,
    /// The level rounded with the trader on a tick grid (down for a long, up for a short).
    LevelRoundedWithTrader,
    /// The level inactive on the bar the position filled.
    LevelInactiveOnFillBar,
    /// A limit filled inside the bar has its level's path read from the open.
    LimitLevelFromOpen,
    /// Funding's sign flipped (longs paid by a positive rate).
    FundingSignFlipped,
    /// Funding charged on the position at the close instead of after the open's fills.
    FundingOnClosePosition,
    /// A settlement on the bar's end given to the next bar (constant funding's grid).
    SettlementOnBarEndToNextBar,
    /// A bar's funding charged on the next bar, on the position after its open's fills.
    FundingAfterNextOpen,
    /// A NaN funding value propagated into cash instead of read as 0.
    NanFundingPropagated,
    /// Borrow charged on longs too.
    BorrowOnLongs,
    /// Financing left out of `trade_pnl`.
    FinancingNotInTrades,
    /// The initial margin checked on the cash before a reversal's close.
    CutBeforeReversalClose,
    /// `deficit="owe"` floored at zero like "forgive".
    OweFlooredAtZero,
    /// A liquidation capped by the participation limit like any exit (design 0021).
    LiquidationCapped,
    /// The margin cut at the price after impact.
    CutAfterImpact,
    /// A cut that only makes room for the commission counted as W0914.
    CommissionOnlyCutCounted,
    /// A clamped margin series value counted as a tick overflow.
    ClampCountedAsOverflow,
    /// No forgiveness after the bar's funding.
    NoForgivenessAfterFunding,
    /// A resting short limit kept when the instrument isn't borrowable.
    ShortLimitKeptWhenUnborrowable,
    /// A series over an explicit short constant.
    SeriesOverShortConstants,
    /// A long's rounding residue taken as a level (no `NO_LONG_LEVEL`).
    RoundingResidueLevel,
    /// An out-of-range series value clamped into range instead of falling back to the constant.
    OutOfRangeClamped,
    /// The margin and financing state left out of a snapshot (and its restore reads none).
    MarginStateNotSaved,
    /// An entry at a price at or below 0 traded (its initial margin undefined) instead of placing nothing.
    NonPositivePriceTraded,
    /// `percent_of_equity()` sized from a negative cash balance, flipping the entry's side (LUC-128).
    SizedFromNegativeEquity,
    /// A quantity fixed at the decision (`size_at="decision"`, design 0036 phase 3) sized again at the fill.
    DecidedSizeRecomputed,
    /// The trade's state written after the bar's orders (design 0036 phase 4): the rules read last bar's trade.
    TradeStateLate,
    /// The feedback region run node by node over a block of rows, like any other column (design 0036, D11).
    RegionColumnwise,
    // pyramiding and partial exits (design 0036 phase 5, §8)
    /// An add's average price computed in another order of operations.
    AddAverageReordered,
    /// The entry commissions subtracted at the first part closed instead of the fill that leaves the position flat.
    EntryCommissionOnFirstPart,
    /// A target leg that fills once more after it has filled.
    LegFillsTwice,
    /// After an add inside a bar, the path still ends at the open: a leg the add gave units to fills at a price the
    /// bar passed before it, or never, instead of on the rest of the path.
    HeldFromOpenAfterAdd,
    /// An entry cut by margin or a volume cap left at a fraction of a lot.
    PartOfALotAfterACut,
    /// The legs' quantities kept when the position adds.
    LegsNotResizedByAdd,
    /// `from_entry` levels fixed with the first entry kept after an add, instead of priced from the new average.
    LevelsKeptAfterAdd,
    /// A resting add filled before a stop that the bar's path reaches first.
    AddBeforeTheStop,
    /// A resting add kept as a new entry once its position has closed.
    AddKeptAfterExit,
    /// What a part left of the position kept after the account's limit was reached by that part's fill.
    RestKeptAfterBreach,
    /// `notional()` / `percent_of_equity()` sized at a price at or below 0, or one whose division overflows, and
    /// `risk()` at a distance whose division overflows (the old division): an infinite or side-flipped entry
    /// instead of none (LUC-111).
    SizedAtNonPositivePrice,
    // entry orders (design 0036, §8)
    /// A buy stop's level rounded down on a tick grid (a sell stop's up).
    BuyStopRoundedDown,
    /// A gap through a stop filled at the level instead of the open.
    GapAtTheLevel,
    /// A buy stop-limit that gaps past its cap filled at the open, above its limit.
    StopLimitAboveCap,
    /// A stop-limit that gaps past its cap and doesn't fill forgets it triggered (it rests as a stop-limit).
    StopLimitForgetsTrigger,
    /// A bar without prices counted toward expiry.
    ExpiryOnNanBars,
    /// Expiry one bar early.
    ExpiryOffByOne,
    // event inputs (design 0023, §6)
    /// A global event input's events stepped once per present lane instead of once (D7: one shared state).
    GlobalSteppedPerLane,
    /// An event input's queue left out of a snapshot (and its restore reads none).
    EventQueueNotSaved,
    // adjusted prices (design 0020, phase 2)
    /// The adjust kernel's pending actions left out of a snapshot (and its restore reads none).
    PendingActionsNotSaved,
    /// The batch's adjust kernel applies an action as soon as it is visible, not at its effective time.
    ActionAppliedWhenVisible,
    // back-adjusted prices (design 0020, phase 5)
    /// The sum of the difference rolls' gaps left out of a snapshot (a restore reads 0).
    GapsNotSaved,
    /// A late difference roll moves the row before it is due (its gap added when taken).
    GapAddedWhenTaken,
    // percent costs (design 0039, §8)
    /// A percent taken of the signed price (a negative price pays the trader).
    PercentOfSignedPrice,
    /// A percent taken of the price after the constant costs, not the raw price.
    PercentAfterCosts,
    /// A fill's float cost rounded down to whole ticks.
    CostRoundedDown,
    /// A fill's float cost rounded up to whole ticks without 0002's snap.
    CostSnapSkipped,
    /// The impact rounded up on its own, apart from the percent costs (two round-ups per fill).
    CostRoundedApart,
    // trade management (design 0036 phase 2, §8)
    /// Fill-bar brackets checked from the open for an entry filled inside the bar.
    FillBarPathFromOpen,
    /// The intrabar path to the extreme farther from the open first.
    NearExtremeWrongWay,
    /// A trailing stop that loosens when the best price less the distance falls.
    TrailLoosens,
    /// The breakeven floor applied only on the close it triggers, lost on later stop updates.
    FloorLostOnUpdate,
    /// The best price on the fill bar counting the bar's extreme from before the fill.
    BestBeforeFill,
    // cost series (design 0039 phase 2, §8)
    /// A cost series read at the fill bar's own close (lookahead) instead of the value latched at the close before.
    SeriesReadAtFillBar,
    /// An invalid series value latched as 0.
    InvalidLatchedAsZero,
    /// Warm-up bars before a series' first valid value counted as held.
    WarmupCountedAsHeld,
    /// The cost scale applied to the constant percents instead of the series.
    ScaleOnConstants,
    /// A timetable read at the bar's end for every fill.
    TimetableAtBarEnd,
    /// A series field's latch left out of snapshots.
    CostLatchNotSaved,
    /// A resting entry filled while a cost was older than `max_age`.
    StaleRestFills,
    // account rules (design 0037 phase 2, §8.3)
    /// The account level never acts on the bar's path: the rules are checked at the close only.
    AccountCheckAtClose,
    /// The account level inactive on the bar the position filled on.
    AccountLevelInactiveOnFillBar,
    /// The account level rounded the trader's way on a tick grid.
    AccountLevelRoundedWithTrader,
    /// The day taken as the UTC calendar date, so the daily floor resets at midnight, not at the session roll.
    AccountDailyFloorAtMidnight,
    /// A day whose closing row is missing left unclosed (as if the next session's close closed it).
    AccountLateDayClosedOnNextClose,
    /// An account level above a long's open (below a short's) discarded on the path.
    AccountLevelAboveOpenDiscarded,
    /// A reversal's closing leg not checked, so its new leg opens after a breach.
    AccountReversalLegAfterBreach,
    /// A pending forced flatten cancelled by the day roll.
    AccountForcedFlattenCancelledByRoll,
    /// The intraday peak taken at the bar's best point before the adverse segment it should follow.
    AccountPeakBeforeAdverseSegment,
    /// The end-of-day peak raised at every close.
    AccountEodPeakIntraday,
    /// The trailing threshold's lock ignored.
    AccountLockIgnored,
    /// The end-of-day threshold allowed to fall (the peak set to each day's close).
    AccountThresholdFalls,
    /// The profit target counted on equity with a position open.
    AccountTargetWithPositionOpen,
    /// A paused day carried into the next session.
    AccountPausedDayCarried,
    /// Resting entries kept after a pause.
    AccountRestKeptAfterPause,
    /// `path="worst"` taking the order that avoids the rule.
    AccountWorstAvoidsRule,
    /// A bar whose path missed a breach the other order reaches reported as reached (kind 1, not 2).
    AccountMissedReportedAsReached,
    /// Entries refused only at the fill, not decided at the close (the flat window, the trade limit).
    AccountEntriesRefusedOnlyAtFill,
    /// The other order of the high and low judged only for a position held from the open.
    AccountAmbiguitySkippedAfterIntrabarFill,
    /// The flat-by flatten on the bar containing the flat-by instant instead of the bar before it.
    AccountFlatOnBarContainingInstant,
    /// A reversal's new leg counted as two trades.
    AccountNewLegCountedTwice,
    /// The contract cut applied after the margin cut.
    AccountContractCutAfterMargin,
    /// A breach by an exit fill at the account level (a stop) not recorded.
    AccountStopAtLevelNotRecorded,
    /// A paused day's daily limit checked again at each close.
    AccountPausedLimitFiresAgain,
    // splits in the broker (design 0020 phase 3, §7)
    /// A split divides the quantity instead of multiplying it.
    SplitDividesQuantity,
    /// A split leaves the active stop and target in the old shares.
    SplitKeepsLevels,
    /// A split leaves the pending stop, target, limit and stop entry in the old shares.
    SplitKeepsPending,
    /// A split divides a `from_entry` pending stop (a ratio: a 2% stop becomes 1%).
    SplitDividesRatios,
    /// A split applied after the bar (its open's fills read the old shares).
    SplitAfterTheOpen,
    /// A split's ticked levels re-rounded to the nearest tick instead of by direction.
    SplitRoundsNearest,
    // cash dividends in the broker (design 0020 phase 4)
    /// A dividend credited on a short as on a long.
    DividendCreditsShorts,
    /// A dividend paid on the shares held after the bar's fills, not on those held into it.
    DividendAfterTheOpen,
    /// A dividend paid on the shares before the same bar's split.
    DividendBeforeSplit,
    /// A dividend lowering the active stop and target.
    DividendMovesLevels,
    /// A dividend left out of its trade's P&L.
    DividendNotInTrade,
    /// The open trade's dividends left out of a snapshot.
    DividendNotSaved,
    // cross-sectional research (design 0024, §6.3)
    /// `cs_bucket` rounds `k * r / n` down instead of up.
    BucketByFloor,
    /// `cs_bucket` gives ties one bucket after another instead of one.
    BucketTiesByLane,
    /// `cs_winsorize` counts its tails from the present lanes instead of the members.
    WinsorizeCountsPresent,
    /// `cs_winsorize` clips at interpolated quantiles.
    WinsorizeInterpolates,
    /// `cs_std` gives NaN when every member is equal.
    StdNanAtZeroSpread,
    /// `cs_reg`'s moments summed from uncentred values.
    RegUncentred,
    /// `cs_reg` solves whatever its pivots are.
    RegNoPivotTest,
    /// `cs_reg` fits a slope to the rounding of a constant exposure.
    RegNoLevelTest,
    /// `cs_reg` demeans each absorbed group by the pooled mean.
    RegPooledMean,
    /// `cs_reg` writes a residual for lanes outside `among`.
    RegIgnoresAmong,
    /// `cs_reg`'s moments summed smallest first instead of in lane order.
    RegValueOrder,
    // design 0026, phase 2: the delay and the worst fill
    /// The delay's line is read at `t - d + 1`.
    DelayReadEarly,
    /// Before the first decision, a delayed broker reads an exit.
    DelayedExitStartsTrue,
    /// A split leaves the waiting order args in the old shares.
    SplitKeepsDelayed,
    /// The worst fill prices a target at the bar's extreme too.
    WorstFillOnTarget,
    /// With the worst fill, a bar that reaches both brackets still fills the one nearer the open.
    WorstNearerTheOpen,
}

#[cfg(test)]
thread_local! {
    static PLANTED: std::cell::Cell<Option<Bug>> = const { std::cell::Cell::new(None) };
}

/// Plant `bug` on this thread (`None` reverts).
#[cfg(test)]
pub(crate) fn plant(bug: Option<Bug>) {
    PLANTED.with(|p| p.set(bug));
}

/// Whether `bug` is planted on this thread. Always false outside the unit tests.
#[inline(always)]
pub(crate) fn planted(bug: Bug) -> bool {
    #[cfg(test)]
    {
        PLANTED.with(|p| p.get() == Some(bug))
    }
    #[cfg(not(test))]
    {
        let _ = bug;
        false
    }
}

/// `a` before `b` for non-NaN values, the way Python orders them: `-0.0` and
/// `0.0` are equal.
#[inline]
fn cmp_values(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// One row of a cs op over N lanes: `x`, `by`, `among` and `present` hold one
/// value per lane (`by` / `among` are `None` when not given) and `out` gets
/// one value per lane. `members` and `keys` are scratch space for at least N
/// values each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cs_row(
    op: CsOp,
    x: &[f64],
    by: Option<&[f64]>,
    among: Option<&[f64]>,
    present: &[bool],
    out: &mut [f64],
    members: &mut [usize],
    keys: &mut [f64],
) {
    let n = x.len();
    debug_assert!(present.len() == n && out.len() == n && members.len() >= n && keys.len() >= n);
    out.fill(NAN);
    let count_absent = op == CsOp::Count && planted(Bug::AbsentCounted);
    let mut m = 0;
    for j in 0..n {
        if (!present[j] && !count_absent) || x[j].is_nan() {
            continue;
        }
        if let Some(a) = among {
            if a[j].is_nan() || a[j] == 0.0 {
                continue;
            }
        }
        if let Some(b) = by {
            if b[j].is_nan() {
                continue;
            }
        }
        members[m] = j;
        m += 1;
    }
    if m == 0 {
        return; // an empty cross-section: NaN everywhere
    }
    let members = &mut members[..m];
    match by {
        None => group(op, x, members, out, keys),
        Some(b) => {
            // group members by key, keeping lane order inside each group
            members.sort_unstable_by(|&i, &j| cmp_values(b[i], b[j]).then(i.cmp(&j)));
            let mut start = 0;
            while start < m {
                let key = b[members[start]];
                let mut end = start + 1;
                while end < m && b[members[end]] == key {
                    end += 1;
                }
                group(op, x, &mut members[start..end], out, keys);
                start = end;
            }
        }
    }
}

/// Neumaier sum of `x` over `lanes`, in lane order.
fn lane_sum(x: &[f64], lanes: &mut [usize]) -> f64 {
    if planted(Bug::ValueOrderSum) {
        lanes.sort_by(|&i, &j| cmp_values(x[i], x[j]));
    }
    let mut acc = Neumaier::default();
    for &j in lanes.iter() {
        acc.add(x[j]);
    }
    acc.value()
}

/// One group of the cross-section: `lanes` (in lane order, may be reordered
/// here) are its members, never empty.
fn group(op: CsOp, x: &[f64], lanes: &mut [usize], out: &mut [f64], keys: &mut [f64]) {
    let n = lanes.len();
    match op {
        CsOp::Quantile { q, interp } => {
            let v = quantile_of(sorted(x, lanes, keys), f64::from_bits(q), interp);
            for &j in lanes.iter() {
                out[j] = v;
            }
        }
        CsOp::Winsorize { lower, upper } => {
            let (lower, upper) = (f64::from_bits(lower), f64::from_bits(upper));
            let of = if planted(Bug::WinsorizeCountsPresent) { x.len() } else { n } as f64;
            let s = sorted(x, lanes, keys);
            // a tail is below 0.5 (the parser checks), so each count is at most n / 2
            let (cl, cu) = (snap_floor(lower * of).min(n - 1), snap_floor(upper * of).min(n - 1));
            let (mut lo, mut hi) = (s[cl], s[n - 1 - cu]);
            if planted(Bug::WinsorizeInterpolates) {
                (lo, hi) = (quantile_of(s, lower, 0), quantile_of(s, 1.0 - upper, 0));
            }
            for &j in lanes.iter() {
                // `min2(max2(x, lo), hi)`, as `clip`
                let v = if x[j] >= lo { x[j] } else { lo };
                out[j] = if v <= hi { v } else { hi };
            }
        }
        CsOp::Bucket(buckets) => {
            lanes.sort_unstable_by(|&i, &j| cmp_values(x[i], x[j]).then(i.cmp(&j)));
            let (b, m) = (buckets as u64, n as u64);
            let mut i = 0;
            while i < n {
                let mut k = i + 1;
                while k < n && x[lanes[k]] == x[lanes[i]] && !planted(Bug::BucketTiesByLane) {
                    k += 1;
                }
                // twice the average rank of positions i..k-1, a whole number; then ceil(b * rank / n)
                let twice = (i + 1 + k) as u64;
                let up = if planted(Bug::BucketByFloor) { 0 } else { 2 * m - 1 };
                let v = ((b * twice + up) / (2 * m)) as f64;
                for &j in &lanes[i..k] {
                    out[j] = v;
                }
                i = k;
            }
        }
        CsOp::Reg { .. } => {} // it reads several values per lane: `cs_reg_row`
        CsOp::Count => {
            for &j in lanes.iter() {
                out[j] = n as f64;
            }
        }
        CsOp::Sum | CsOp::Mean | CsOp::Demean | CsOp::Zscore { .. } | CsOp::Std { .. } => {
            let total = lane_sum(x, lanes);
            if op == CsOp::Sum {
                for &j in lanes.iter() {
                    out[j] = total;
                }
                return;
            }
            let mean = total / n as f64;
            match op {
                CsOp::Mean => {
                    for &j in lanes.iter() {
                        out[j] = mean;
                    }
                }
                CsOp::Demean => {
                    for &j in lanes.iter() {
                        out[j] = x[j] - mean;
                    }
                }
                CsOp::Zscore { ddof } | CsOp::Std { ddof } => {
                    // two-pass sample std, squares summed in lane order;
                    // zero spread means every member is exactly equal
                    let first = x[lanes[0]];
                    let is_std = matches!(op, CsOp::Std { .. });
                    if n <= ddof || lanes.iter().all(|&j| x[j] == first) {
                        // no spread is a spread of exactly 0, but infinities have none (inf - inf), as in pandas
                        if is_std && n > ddof && first.is_finite() && !planted(Bug::StdNanAtZeroSpread) {
                            for &j in lanes.iter() {
                                out[j] = 0.0;
                            }
                        }
                        return;
                    }
                    let mut acc = Neumaier::default();
                    for &j in lanes.iter() {
                        let d = x[j] - mean;
                        acc.add(d * d);
                    }
                    let var = acc.value() / (n - ddof) as f64;
                    let sd = if var.is_nan() || var < 0.0 { NAN } else { var.sqrt() };
                    if is_std {
                        for &j in lanes.iter() {
                            out[j] = sd;
                        }
                        return;
                    }
                    if sd.is_nan() || sd <= 0.0 {
                        return; // the squares underflowed
                    }
                    for &j in lanes.iter() {
                        out[j] = (x[j] - mean) / sd;
                    }
                }
                _ => {} // Sum returned above; the other ops are matched outside
            }
        }
        CsOp::Rank { pct } => {
            if planted(Bug::TiesByValue) {
                lanes.sort_by(|&i, &j| cmp_values(x[i], x[j]));
                for (k, &j) in lanes.iter().enumerate() {
                    let r = (k + 1) as f64;
                    out[j] = if pct { r / n as f64 } else { r };
                }
                return;
            }
            lanes.sort_unstable_by(|&i, &j| cmp_values(x[i], x[j]).then(i.cmp(&j)));
            let mut i = 0;
            while i < n {
                let mut k = i + 1;
                while k < n && x[lanes[k]] == x[lanes[i]] {
                    k += 1;
                }
                // positions i..k-1 (0-based) share the average of ranks i+1..k
                let mut r = (i + 1 + k) as f64 / 2.0;
                if pct {
                    r /= n as f64;
                }
                for &j in &lanes[i..k] {
                    out[j] = r;
                }
                i = k;
            }
        }
        CsOp::Account { .. } => {} // it has state: the schedules run it through `account_sum`
        CsOp::Top(take) | CsOp::Bottom(take) => {
            if matches!(op, CsOp::Top(_)) {
                lanes.sort_unstable_by(|&i, &j| cmp_values(x[j], x[i]).then(i.cmp(&j)));
            } else {
                lanes.sort_unstable_by(|&i, &j| cmp_values(x[i], x[j]).then(i.cmp(&j)));
            }
            let take = take.min(n);
            for (k, &j) in lanes.iter().enumerate() {
                out[j] = if k < take { 1.0 } else { 0.0 };
            }
        }
    }
}

/// The members' values in total order (-0.0 before +0.0), in `keys`.
fn sorted<'a>(x: &[f64], lanes: &[usize], keys: &'a mut [f64]) -> &'a [f64] {
    let keys = &mut keys[..lanes.len()];
    for (k, &j) in keys.iter_mut().zip(lanes) {
        *k = x[j];
    }
    keys.sort_unstable_by(f64::total_cmp);
    keys
}

/// `floor(v)` for `v >= 0`, but the whole number just above `v` when `v` is
/// within a few ulps below it (design 0024, §3.2): `0.29 * 100` is
/// 28.999999999999996 and gives 29.
fn snap_floor(v: f64) -> usize {
    let r = (v + 0.5).floor();
    (if (v - r).abs() <= NEAREST_RANK_TOL * v.max(1.0) { r } else { v.floor() }) as usize
}

/// The values a `cs_reg` node reads besides `y`: `absorb` (when given) and the
/// exposures, lane by lane, exposure `e`'s at `xs[e * n..(e + 1) * n]`.
#[derive(Clone, Copy)]
pub(crate) struct Exposures<'a> {
    pub absorb: Option<&'a [f64]>,
    pub xs: &'a [f64],
}

/// The scratch values a `cs_reg` row over `n` lanes needs: the centred `y`,
/// each lane's mean of `y`, and the centred exposures.
pub(crate) const fn reg_work(n: usize, p: usize) -> usize {
    n * (p + 2)
}

/// One row of a `cs_reg` node over N lanes (`cs_reg_row` in `engine_py.py`):
/// the regression of `y` on the exposures in each group. A lane is a member as
/// in `cs_row`, and also needs every exposure, and `absorb` if given, to be
/// non-NaN. `work` is scratch space for at least `reg_work(N, p)` values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cs_reg_row(
    op: CsOp,
    y: &[f64],
    by: Option<&[f64]>,
    among: Option<&[f64]>,
    e: Exposures,
    present: &[bool],
    out: &mut [f64],
    members: &mut [usize],
    work: &mut [f64],
) {
    let n = y.len();
    out.fill(NAN);
    let CsOp::Reg { kind, i, p, min } = op else {
        return;
    };
    let fit = Fit { kind, i: i as usize, p: p as usize, min };
    debug_assert!(present.len() == n && out.len() == n && members.len() >= n);
    debug_assert!(fit.p <= MAX_EXPOSURES && e.xs.len() == n * fit.p && work.len() >= reg_work(n, fit.p));
    let mut m = 0;
    for j in 0..n {
        if !present[j] || y[j].is_nan() || (0..fit.p).any(|k| e.xs[k * n + j].is_nan()) {
            continue;
        }
        if let Some(a) = among {
            if (a[j].is_nan() || a[j] == 0.0) && !planted(Bug::RegIgnoresAmong) {
                continue;
            }
        }
        if e.absorb.map_or(false, |a| a[j].is_nan()) || by.map_or(false, |b| b[j].is_nan()) {
            continue;
        }
        members[m] = j;
        m += 1;
    }
    let members = &mut members[..m];
    let Some(b) = by else {
        if m > 0 {
            fit.group(y, e, members, out, work);
        }
        return;
    };
    // group members by key, keeping lane order inside each group
    members.sort_unstable_by(|&i, &j| cmp_values(b[i], b[j]).then(i.cmp(&j)));
    let mut start = 0;
    while start < m {
        let end = run_end(b, members, start);
        fit.group(y, e, &mut members[start..end], out, work);
        start = end;
    }
}

/// The end of the run of lanes from `start` with `lanes[start]`'s key.
fn run_end(key: &[f64], lanes: &[usize], start: usize) -> usize {
    let first = key[lanes[start]];
    start + lanes[start..].iter().take_while(|&&j| key[j] == first).count()
}

/// A `cs_reg` node's parameters.
struct Fit {
    kind: u8,
    i: usize,
    p: usize,
    min: usize,
}

impl Fit {
    /// One group's fit, in design 0024's fixed order (§3.4): `lanes` (in lane order, never empty) are its members.
    #[allow(clippy::needless_range_loop)] // the matrices are read by index, as the design writes them
    fn group(&self, y: &[f64], e: Exposures, lanes: &mut [usize], out: &mut [f64], work: &mut [f64]) {
        let (n, p, nl) = (lanes.len(), self.p, y.len());
        let mut parts = 1;
        if let Some(a) = e.absorb {
            // each absorb group has its own intercept: its members together, in lane order
            lanes.sort_unstable_by(|&i, &j| cmp_values(a[i], a[j]).then(i.cmp(&j)));
            parts = 0;
            let mut start = 0;
            while start < n {
                start = run_end(a, lanes, start);
                parts += 1;
            }
        }
        if n < self.min.max(parts + p) {
            return;
        }
        let (yc, rest) = work.split_at_mut(nl);
        let (ybar, xc) = rest.split_at_mut(nl);
        // 1. Shift by the part's first member, then centre: a constant exposure centres to exact zeros.
        let mut line = [0.0; MAX_EXPOSURES]; // each exposure's mean, for the intercept (one part only)
        let mut start = 0;
        while start < n {
            let end = e.absorb.map_or(n, |a| run_end(a, lanes, start));
            let part = &lanes[start..end];
            let py = y[part[0]];
            let my = shifted_mean(y, py, part);
            for &j in part {
                yc[j] = (y[j] - py) - my;
                ybar[j] = my + py;
            }
            for k in 0..p {
                let (x, c) = (&e.xs[k * nl..(k + 1) * nl], &mut xc[k * nl..(k + 1) * nl]);
                let px = x[part[0]];
                let mx = shifted_mean(x, px, if planted(Bug::RegPooledMean) { lanes } else { part });
                for &j in part {
                    c[j] = (x[j] - px) - mx;
                }
                line[k] = mx + px;
            }
            start = end;
        }
        if e.absorb.is_some() {
            lanes.sort_unstable(); // the moments are summed in lane order
        }
        let lanes = &*lanes;
        let xc = |k: usize| &xc[k * nl..(k + 1) * nl];
        // 2. The centred moments, each summed in lane order.
        let mut cc = [[0.0; MAX_EXPOSURES]; MAX_EXPOSURES];
        let mut c = [0.0; MAX_EXPOSURES];
        for a in 0..p {
            for b in 0..=a {
                cc[a][b] = if planted(Bug::RegUncentred) {
                    let x = |k: usize| &e.xs[k * nl..(k + 1) * nl];
                    lane_dot(x(a), x(b), lanes) - line[a] * line[b] * n as f64
                } else {
                    lane_dot(xc(a), xc(b), lanes)
                };
            }
            c[a] = lane_dot(xc(a), yc, lanes);
        }
        // 3. LDL' without square roots.
        let mut l = [[0.0; MAX_EXPOSURES]; MAX_EXPOSURES];
        let mut d = [0.0; MAX_EXPOSURES];
        for j in 0..p {
            let mut s = 0.0;
            for k in 0..j {
                s += l[j][k] * l[j][k] * d[k];
            }
            d[j] = cc[j][j] - s;
            let x = &e.xs[j * nl..(j + 1) * nl];
            // an absorbed group in which it is constant (one member, say) adds no variation, so none that is rounding
            let mut squares = Neumaier::default();
            for &m in lanes {
                if e.absorb.is_none() || xc(j)[m] != 0.0 {
                    squares.add(x[m] * x[m]);
                }
            }
            let level = LEVEL_TOL * squares.value();
            // false for a constant, and for a NaN: an infinite exposure
            let solvable = d[j] > PIVOT_TOL * cc[j][j] && (cc[j][j] > level || planted(Bug::RegNoLevelTest));
            if !solvable && !planted(Bug::RegNoPivotTest) {
                if self.kind == REG_STATUS {
                    for &m in lanes {
                        out[m] = 0.0;
                    }
                }
                return; // collinear
            }
            for i in j + 1..p {
                let mut s = 0.0;
                for k in 0..j {
                    s += l[i][k] * l[j][k] * d[k];
                }
                l[i][j] = (cc[i][j] - s) / d[j];
            }
        }
        // 4. Forward, diagonal, back.
        let mut beta = [0.0; MAX_EXPOSURES];
        for i in 0..p {
            let mut s = 0.0;
            for k in 0..i {
                s += l[i][k] * beta[k];
            }
            beta[i] = c[i] - s;
        }
        for i in 0..p {
            beta[i] /= d[i];
        }
        for i in (0..p).rev() {
            let mut s = 0.0;
            for k in i + 1..p {
                s += l[k][i] * beta[k];
            }
            beta[i] -= s;
        }
        // 5. The outputs.
        let v = match self.kind {
            REG_FITTED | REG_RESIDUAL => {
                for &j in lanes {
                    let mut acc = Neumaier::default();
                    for k in 0..p {
                        acc.add(beta[k] * xc(k)[j]);
                    }
                    let fitted = ybar[j] + acc.value();
                    out[j] = if self.kind == REG_FITTED { fitted } else { y[j] - fitted };
                }
                return;
            }
            REG_SLOPE => beta[self.i],
            REG_INTERCEPT => {
                let mut acc = Neumaier::default();
                for k in 0..p {
                    acc.add(beta[k] * line[k]);
                }
                ybar[lanes[0]] - acc.value()
            }
            REG_R2 => {
                let cyy = lane_dot(yc, yc, lanes);
                let v = if cyy <= 0.0 {
                    NAN
                } else if p == 1 {
                    c[0] * c[0] / (cc[0][0] * cyy)
                } else {
                    let mut acc = Neumaier::default();
                    for k in 0..p {
                        acc.add(beta[k] * c[k]);
                    }
                    acc.value() / cyy
                };
                v.clamp(0.0, 1.0) // a NaN stays one
            }
            _ => 1.0, // the status of a fit
        };
        for &j in lanes {
            out[j] = v;
        }
    }
}

/// The mean of `x - pivot` over `lanes`, summed in lane order.
fn shifted_mean(x: &[f64], pivot: f64, lanes: &[usize]) -> f64 {
    let mut acc = Neumaier::default();
    for &j in lanes {
        acc.add(x[j] - pivot);
    }
    acc.value() / lanes.len() as f64
}

/// The sum of `a * b` over `lanes`, in lane order.
fn lane_dot(a: &[f64], b: &[f64], lanes: &[usize]) -> f64 {
    #[cfg(test)]
    if planted(Bug::RegValueOrder) {
        let mut lanes = lanes.to_vec();
        lanes.sort_by(|&i, &j| cmp_values(a[i], a[j]));
        return lanes.iter().fold(Neumaier::default(), |mut acc, &j| {
            acc.add(a[j] * b[j]);
            acc
        }).value();
    }
    let mut acc = Neumaier::default();
    for &j in lanes {
        acc.add(a[j] * b[j]);
    }
    acc.value()
}

/// The account total of `cs_account` over the lanes' held values (`held[l]`
/// NaN for a lane with no value yet): the non-NaN ones summed in lane order
/// with Neumaier compensation, then `(n_sleeves - m) * sleeve` for the
/// sleeves not yet held by a lane, when `m` lanes hold one and `m < n_sleeves`.
/// Summing only the lanes that hold a value makes the total independent of
/// how many not-yet-listed lanes a panel has, so a backtest's grid and a live
/// panel that adds lanes as they list add the same numbers in the same order.
/// `members` is scratch space for at least `held.len()` indices.
pub(crate) fn account_sum(held: &[f64], n_sleeves: usize, sleeve: f64, members: &mut [usize]) -> f64 {
    let mut m = 0;
    for (j, v) in held.iter().enumerate() {
        if !v.is_nan() {
            members[m] = j;
            m += 1;
        }
    }
    let lanes = &mut members[..m];
    if planted(Bug::SleevesInValueOrder) {
        lanes.sort_by(|&i, &j| cmp_values(held[i], held[j]));
    }
    let mut acc = Neumaier::default();
    for &j in lanes.iter() {
        acc.add(held[j]);
    }
    if n_sleeves > m {
        acc.add((n_sleeves - m) as f64 * sleeve);
    }
    acc.value()
}

/// The op on a single lane, always present: what a panel program computes
/// on one instrument.
/// `cs_account` updates the node's held value first.
#[inline]
pub(crate) fn cs_one(c: &mut Cs, x: f64, by: Option<f64>, among: Option<f64>) -> f64 {
    let op = c.op;
    if let CsOp::Account { n, sleeve } = op {
        if !x.is_nan() {
            c.held = x;
        }
        return account_sum(&[c.held], n, f64::from_bits(sleeve), &mut [0]);
    }
    if matches!(op, CsOp::Reg { .. }) {
        return NAN; // one member is below the floor of any regression (`min >= p + 1 >= 2`, which the parser checks)
    }
    let (by, among) = (by.map(|b| [b]), among.map(|a| [a]));
    let mut out = [NAN];
    cs_row(op, &[x], by.as_ref().map(|b| &b[..]), among.as_ref().map(|a| &a[..]), &[true], &mut out, &mut [0],
           &mut [NAN]);
    out[0]
}
