//! The fixed programs the `update` and `panel_update` targets drive: golden
//! files of every op family (windows, scans, time windows, conditions, fixed
//! point, strategies, `cs_*` ops, a panel strategy and a portfolio).

use weir_signals::Program;

macro_rules! golden {
    ($($name:literal),* $(,)?) => {
        [$(include_str!(concat!("../../../tests/golden/", $name, ".weir-ir"))),*]
    };
}

const TEXTS: [&str; 18] = golden![
    "v1_windows", "v2_scan", "v3_time_windows", "v4_conditions", "v5_fixed_point", "v6_panel", "v7_fixed_point",
    "v7_mean_rev", "v7_scan", "v7_strategy", "v7_panel_cs", "v7_panel_ticked", "v8_panel_strategy", "v9_portfolio",
    "v10_reverse_on_close", "v10_panel_reverse", "v9_portfolio_lots", "v11_portfolio_ticks",
];

pub fn programs() -> &'static [Program] {
    static PROGRAMS: std::sync::OnceLock<Vec<Program>> = std::sync::OnceLock::new();
    PROGRAMS.get_or_init(|| TEXTS.iter().map(|t| Program::from_ir(t).expect("a golden program loads")).collect())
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

/// Bits equal, NaN equal to any NaN.
pub fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}
