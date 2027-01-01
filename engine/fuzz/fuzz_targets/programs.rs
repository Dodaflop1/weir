//! The fixed programs the `update` and `panel_update` targets drive: golden
//! files of every op family (windows, scans, time windows, conditions, fixed
//! point, strategies, `cs_*` ops, a panel strategy, a portfolio, and higher
//! timeframes on calendar tables with gated nodes and `fresh` on a panel, and
//! design 0019's rolling ops on count and time windows and a timeframe,
//! design 0021's capacity brokers, design 0022's margin and financing
//! brokers, design 0036's entry orders, trade management, sizing and trade state, design 0039's
//! percent costs and cost series, on one instrument and with sleeves,
//! LUC-119's calendar fields, design 0020's brokers and portfolio across
//! splits, design 0037's account rules, and design 0024's cross-sectional
//! research ops).

use weir_signals::Program;

macro_rules! golden {
    ($($name:literal),* $(,)?) => {
        &[$(include_str!(concat!("../../../tests/golden/", $name, ".weir-ir"))),*]
    };
}

// a slice, so the list can't disagree with a count (LUC-144)
const TEXTS: &[&str] = golden![
    "v1_windows", "v2_scan", "v3_time_windows", "v4_conditions", "v5_fixed_point", "v6_panel", "v7_fixed_point",
    "v7_mean_rev", "v7_scan", "v7_strategy", "v7_panel_cs", "v7_panel_ticked", "v8_panel_strategy", "v9_portfolio",
    "v10_reverse_on_close", "v10_panel_reverse", "v9_portfolio_lots", "v11_portfolio_ticks", "v12_utc", "v12_dst",
    "v12_xnys", "v12_cmes", "v12_xhkg", "v13_timeframes", "v14_rolling", "v15_capacity", "v15_capacity_panel",
    "v16_margin", "v16_margin_panel", "v19_entry_orders", "v19_entry_orders_panel", "v21_percent_costs",
    "v21_percent_costs_panel", "v22_trade_management", "v22_trade_management_panel", "v23_cost_series",
    "v23_cost_series_panel", "v24_calendar_fields", "v18_splits", "v18_splits_panel", "v18_portfolio_splits",
    "v28_dividends", "v28_dividends_panel", "v28_portfolio_dividends", "v28_back_adjusted",
    "v28_back_adjusted_panel",
    "v25_account_rules", "v25_account_eod", "v25_account_worst", "v25_account_cases", "v29_sizing", "v29_sizing_panel",
    "v30_trade_state", "v30_trade_state_panel",
    "v32_panel_cs_research",
];

/// Where a program with timeframes (IR 12 to 14) starts its timestamps: inside
/// every golden's calendar table (29 May 2024).
const TF_T0: f64 = 1.717e15;

/// A timestamp after `last` for `program`: `Bytes::time`, or for a program
/// with timeframes steps of 15 minutes to 2 hours (whole bars, or too close,
/// or past the table now and then), so that most ticks are accepted.
pub fn tick_time(b: &mut Bytes, program: &Program, last: f64) -> f64 {
    // IR 15's to 22's goldens have no timeframes; IR 23's timetables cover 2000 to 2040, IR 24's calendar
    // table all of 2024 (IR 29's, 30's and 32's have none) and IR 25's and 31's account rules' calendars 2024 too (some 1970 to 2099), around `TF_T0`
    if program.ir_version() < 12 || (15..23).contains(&program.ir_version()) || [30, 31, 32].contains(&program.ir_version()) {
        return b.time(last);
    }
    let base = if last.is_finite() && last >= TF_T0 { last } else { TF_T0 };
    match b.u8() % 8 {
        0 => b.f64(),
        1 => base + f64::from(b.u8()) * 1e6,
        _ => base + 9e8 * f64::from(1 + b.u8() % 8),
    }
}

/// The IR 17 goldens (design 0023): event inputs on one instrument, and on a panel with a global input;
/// and the IR 18 goldens (design 0020): adjusted prices from corporate actions, alone and on a panel.
const EVENT_TEXTS: &[&str] = golden!["v17_events", "v17_events_panel", "v18_adjusted", "v18_adjusted_panel"];

/// The programs with event inputs (the `events` and `restore` targets).
pub fn event_programs() -> &'static [Program] {
    static PROGRAMS: std::sync::OnceLock<Vec<Program>> = std::sync::OnceLock::new();
    PROGRAMS.get_or_init(|| {
        EVENT_TEXTS.iter().map(|t| Program::from_ir(t).expect("a golden program loads")).collect()
    })
}

pub fn programs() -> &'static [Program] {
    static PROGRAMS: std::sync::OnceLock<Vec<Program>> = std::sync::OnceLock::new();
    PROGRAMS.get_or_init(|| {
        let v: Vec<Program> = TEXTS.iter().map(|t| Program::from_ir(t).expect("a golden program loads")).collect();
        // the capacity broker (design 0021) is among the programs the targets drive
        assert!(v.iter().any(|p| p.ir_version() == 15), "no capacity program");
        v
    })
}

/// Reads the fuzzer's bytes as numbers; runs out gracefully (zeros).
pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn u8(&mut self) -> u8 {
        let (&b, rest) = self.0.split_first().unwrap_or((&0, &[]));
        self.0 = rest;
        b
    }

    pub fn u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        let n = self.0.len().min(8);
        b[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        u64::from_le_bytes(b)
    }

    /// Any `f64` bit pattern.
    pub fn f64(&mut self) -> f64 {
        f64::from_bits(self.u64())
    }

    /// A timestamp after `last`: mostly a small step, sometimes any bits
    /// (backwards, NaN, ±inf), which the engine must reject or accept cleanly.
    pub fn time(&mut self, last: f64) -> f64 {
        match self.u8() % 8 {
            0 => self.f64(),
            1 => last,
            _ => (if last.is_finite() { last } else { 0.0 }) + f64::from(self.u8()) * 1e5,
        }
    }
}

/// Bits equal, NaNs included: every output NaN is the same NaN (LUC-137).
pub fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}
