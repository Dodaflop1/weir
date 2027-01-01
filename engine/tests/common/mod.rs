//! Shared by the integration tests: a dependency-free random number
//! generator, random input values (NaN, ±inf, ±0, subnormals, extremes), the
//! golden programs, and a generator of random valid programs covering every
//! op family: element-wise ops, windows, scans, time windows, fixed point,
//! the broker (plain and on a tick grid, with one exit slot or two), strategies,
//! `cs_*` ops and panel strategies (`cs_account`), and higher timeframes
//! (design 0018): `tf` accessors on `fmod` buckets and on calendar tables
//! (sessions with a lunch break, sub-buckets, a holiday, a shift of an hour),
//! stateful nodes gated with `on`, and `fresh` (IR 13), also as a `cs_*`
//! op's `among`.
#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

/// xorshift64*: deterministic random numbers without a dependency.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }

    /// A value for an input: mostly ordinary numbers, often the awkward ones.
    pub fn value(&mut self) -> f64 {
        match self.below(16) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => f64::from_bits(self.next()), // any bits, NaN payloads included
            4 => 0.0,
            5 => -0.0,
            6 => f64::from_bits(1 + self.next() % 0x000f_ffff_ffff_ffff), // subnormal
            7 => [f64::MAX, f64::MIN, f64::MIN_POSITIVE, -f64::MIN_POSITIVE][self.below(4)],
            _ => (self.next() % 2_000_000) as f64 / 1000.0 - 1000.0,
        }
    }

    /// A price-like value: a random walk step around 100, sometimes awkward.
    pub fn price(&mut self) -> f64 {
        if self.below(12) == 0 {
            self.value()
        } else {
            100.0 + (self.next() % 2000) as f64 / 100.0 - 10.0
        }
    }
}

pub fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("golden")
}

/// Every `.weir-ir` file in `tests/golden/`, sorted by name.
pub fn golden_files() -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = fs::read_dir(golden_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "weir-ir"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), fs::read(&p).unwrap()))
        .collect();
    v.sort();
    assert!(v.len() >= 10);
    v
}

/// What kind of program to generate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A signal: any ops but `cs_*`, with brokers among them now and then.
    Signal,
    /// A strategy: a broker on OHLC inputs, its 15 or 18 outputs.
    Strategy,
    /// A panel signal: `cs_*` ops too.
    Panel,
    /// A panel strategy (IR 8): a broker per lane and the account totals.
    PanelStrategy,
    /// A portfolio (IR 9, design 0015): target weights and one shared account.
    Portfolio,
    /// A signal with higher timeframes (IR 12, design 0018): `tf` nodes, calendar tables and gates;
    /// IR 13 when it reads `fresh`.
    Timeframe,
    /// A panel signal with higher timeframes: each lane gates on its own rows.
    PanelTimeframe,
    /// A signal with design 0019's rolling ops (IR 14): order statistics, co-moments and regression,
    /// mean deviations and weighted sums, on count and time windows.
    Rolling,
    /// A panel signal with design 0019's rolling ops: each lane keeps its own windows.
    PanelRolling,
    /// A strategy whose brokers cap their fills by volume (IR 15, design 0021): three more args (the open
    /// reference volume, the volume and the delisting flag, from any nodes, so NaN, zero, negative and
    /// infinite volumes too), the flag word and three more params, 22 outputs.
    Capacity,
    /// A panel strategy with a capacity broker per lane and the account totals (IR 15).
    PanelCapacity,
    /// A strategy whose broker has margin and / or financing (IR 16, design 0022), and capacity now and then:
    /// the flag word with bits 2 and 3, their params (valid, at the edges of their ranges) and args (from any
    /// nodes, so NaN and out-of-range margin rates, NaN borrow rates and funding, and the clock for `t`).
    Margin,
    /// A panel strategy with a margin broker per lane and the account totals (IR 16).
    PanelMargin,
    /// A strategy whose broker has entry orders (IR 19, design 0036): bit 7 of the flag word, the stop type and
    /// `expire` (valid, at the edges of their ranges), the stop level and `cancel` from any nodes, and capacity,
    /// margin and financing now and then.
    EntryOrders,
    /// A panel strategy with an entry-orders broker per lane and the account totals (IR 19).
    PanelEntryOrders,
    /// A signal with design 0040's everyday operators (IR 20): `mod`, `floor`, `ceil`, `round`, `cumprod`,
    /// skew and kurtosis (`rmom`), bars since the high or low (`rargext`) and `valuewhen`.
    Operators,
    /// A panel signal with design 0040's operators: each lane keeps its own state.
    PanelOperators,
    /// A panel signal with design 0024's cross-sectional research ops (IR 32), regressions among them.
    PanelResearch,
    /// A strategy whose broker has percent costs (IR 21, design 0039): bit 8 of the flag word, the fractions at
    /// the edges of their range, off-grid constants on a tick grid, and the other blocks now and then.
    PercentCosts,
    /// A panel strategy with a percent-costs broker per lane and the account totals (IR 21).
    PanelPercentCosts,
    /// A strategy whose broker has trade management (IR 22, design 0036 phase 2): bit 9 of the flag word,
    /// fill-bar brackets, trails with activation levels, breakevens that move the stop, and the other blocks now
    /// and then.
    Management,
    /// A panel strategy with a trade-management broker per lane and the account totals (IR 22).
    PanelManagement,
    /// A strategy whose broker has cost series (IR 23, design 0039 phase 2): bit 10 of the flag word, series from
    /// any node, a timetable over a daily table now and then, `max_age`, a scale, and the other blocks now and then.
    CostSeries,
    /// A panel strategy with a cost-series broker per lane and the account totals (IR 23).
    PanelCostSeries,
    /// A strategy whose broker has account rules (IR 25, design 0037 phase 2): bit 11 of the flag word, a
    /// generated calendar table read at the timeframe clock, every rule at the edges of its range (no rule, a
    /// limit too small or too large to matter, `before_close`, `start=`), and margin, financing, entry orders,
    /// percent costs and trade management now and then. Not on panels: sleeves with account rules are refused
    /// (W0238, phase 3).
    Account,
    /// A strategy whose broker has sizing (IR 29, design 0036 phase 3): bit 14 of the flag word, a size series and
    /// lots from any nodes, sizing at the decision, and the other blocks now and then.
    Sizing,
    /// A panel strategy with a sizing broker per lane and the account totals (IR 29).
    PanelSizing,
    /// A strategy whose rules read their trade (IR 30, design 0036 phase 4): a `trade` node on the args its broker's
    /// fills read, random nodes that may read its outputs (windows, scans and other brokers among them), then the broker
    /// with bit 15 of the flag word, and the other blocks now and then.
    TradeState,
    /// A panel strategy whose rules read each lane's trade, and the account totals (IR 30).
    PanelTradeState,
    /// A strategy whose broker adds to a position or closes it in parts (IR 31, design 0036 phase 5): bit 16 of the
    /// flag word, up to 16 entries, `part()` exits, up to three legs from any nodes, and the other blocks now and then
    /// (never capacity or margin, which are refused), a `trade` node among them.
    Scaling,
    /// A panel strategy with a scaling broker per lane and the account totals (IR 31).
    PanelScaling,
    /// A strategy whose broker has design 0026's stresses (IR 33): bits 5 (the worst fill) and 6 (the delay, 1 to 64
    /// bars) of the flag word, one or both, and capacity, splits, margin, financing, entry orders, percent costs and
    /// trade management now and then.
    Stressed,
    /// A panel strategy with a stressed broker per lane and the account totals (IR 33).
    PanelStressed,
}

pub const KINDS: [Kind; 33] = [Kind::Signal, Kind::Strategy, Kind::Panel, Kind::PanelStrategy, Kind::Portfolio,
                               Kind::Timeframe, Kind::PanelTimeframe, Kind::Rolling, Kind::PanelRolling,
                               Kind::Capacity, Kind::PanelCapacity, Kind::Margin, Kind::PanelMargin,
                               Kind::EntryOrders, Kind::PanelEntryOrders, Kind::Operators, Kind::PanelOperators,
                               Kind::PanelResearch,
                               Kind::PercentCosts, Kind::PanelPercentCosts, Kind::Management, Kind::PanelManagement,
                               Kind::CostSeries, Kind::PanelCostSeries, Kind::Account, Kind::Sizing, Kind::PanelSizing,
                               Kind::TradeState, Kind::PanelTradeState, Kind::Scaling, Kind::PanelScaling,
                               Kind::Stressed, Kind::PanelStressed];

/// Where `random_rows` starts an IR 12 golden (15 January 2024): inside every golden's calendar.
const GOLDEN_TF_T0: f64 = 1.7052768e15;

/// The timestamp input of a program with timeframes, which `random_rows`
/// steps by whole bars (`TF_BAR`, one minute) with gaps of hours and days.
pub const TF_CLOCK: &str = "clock";
pub const TF_BAR: f64 = 60_000_000.0;
const H: i64 = 3_600_000_000;
const DAY: i64 = 24 * H;

const UNARY: [&str; 8] = ["neg", "abs", "sign", "log", "exp", "sqrt", "not", "isnan"];
const BINARY: [&str; 14] = ["add", "sub", "mul", "div", "min2", "max2", "gt", "ge", "lt", "le", "eq", "ne", "and", "or"];
const WINDOWED: [&str; 9] = ["lag", "rsum", "rmean", "rvar", "rstd", "rmin", "rmax", "ema", "rcount"];
const CUMULATIVE: [&str; 7] = ["cumsum", "cummax", "cummin", "expmean", "expstd", "ffill", "barssince"];
const TIMED: [&str; 7] = ["trsum", "trmean", "trvar", "trstd", "trmin", "trmax", "tema"];
const DURATIONS: [f64; 4] = [1.0, 2e6, 1e7, 6e7];
const CONSTS: [&str; 8] = ["0.0", "1.0", "-2.5", "0.5", "nan", "1e300", "-0.0", "100.0"];

struct Gen<'a> {
    rng: &'a mut Rng,
    lines: Vec<String>,
    /// Nodes at the top level so far.
    n: usize,
    time_node: usize,
    panel: bool,
    /// Whether a broker has two exit slots (design 0016): the program is IR 10.
    two_exits: bool,
    /// A portfolio on a tick grid was drawn (IR 11).
    ticked: bool,
    /// Higher timeframes may be drawn (IR 12): their tables' lines, the line of each node.
    tf: bool,
    /// A `fresh` accessor was drawn (IR 13, design 0018 phase 4).
    fresh: bool,
    tables: Vec<String>,
    n_tables: usize,
    node_line: Vec<usize>,
    /// Design 0019's rolling ops may be drawn (IR 14).
    rolling: bool,
    /// Design 0024's cross-sectional ops may be drawn (IR 32).
    research: bool,
    /// Design 0040's operators may be drawn (IR 20).
    operators: bool,
    /// Brokers are capacity brokers (IR 15, design 0021).
    capacity: bool,
    /// Brokers have margin and / or financing (IR 16, design 0022).
    margin: bool,
    /// Brokers have entry orders (IR 19, design 0036).
    entry_orders: bool,
    /// Brokers have percent costs (IR 21, design 0039).
    percent: bool,
    /// Brokers have trade management (IR 22, design 0036 phase 2).
    management: bool,
    /// Brokers have cost series (IR 23, design 0039 phase 2).
    series: bool,
    /// Brokers have account rules (IR 25, design 0037 phase 2).
    account: bool,
    /// Brokers have a delay or the worst fill (IR 33, design 0026 phase 2).
    stressed: bool,
    /// Brokers have sizing (IR 29, design 0036 phase 3).
    sizing: bool,
    /// Brokers have scaling (IR 31, design 0036 phase 5).
    scaling: bool,
    /// The next broker is the drawn `trade` node's (IR 30, design 0036 phase 4).
    trade: Option<TradeNode>,
}

/// A drawn `trade` node, its broker's flag word, and the args of the broker's blocks that it reads too.
#[derive(Clone)]
struct TradeNode {
    node: usize,
    flags: usize,
    capacity: [usize; 3],
    financing: [usize; 3],
}

impl Gen<'_> {
    fn push(&mut self, line: String) -> usize {
        self.node_line.push(self.lines.len());
        self.lines.push(line);
        self.n += 1;
        self.n - 1
    }

    fn any(&mut self) -> usize {
        self.rng.below(self.n)
    }

    fn window(&mut self) -> usize {
        1 + self.rng.below(8)
    }

    /// One random node (or a multi-output node with its slots); returns the first index.
    fn node(&mut self) -> usize {
        if self.rolling && self.rng.below(5) < 2 {
            return self.rolling_node();
        }
        if self.operators && self.rng.below(5) < 2 {
            return self.operator_node();
        }
        let r = self.rng.below(if self.tf { 115 } else if self.panel { 100 } else { 90 });
        match r {
            90..=114 if self.tf && (r >= 100 || !self.panel) => self.timeframe(),
            0..=7 => {
                let c = *self.rng.pick(&CONSTS);
                self.push(format!("const 0 1 {c}"))
            }
            8..=19 => {
                let (op, a) = (*self.rng.pick(&UNARY), self.any());
                self.push(format!("{op} 1 {a} 0"))
            }
            20..=21 => {
                let (a, k) = (self.any(), *self.rng.pick(&["2.0", "0.5", "3.0"]));
                self.push(format!("pow 1 {a} 1 {k}"))
            }
            22..=35 => {
                let (op, a, b) = (*self.rng.pick(&BINARY), self.any(), self.any());
                self.push(format!("{op} 2 {a} {b} 0"))
            }
            36..=38 => {
                let (c, a, b) = (self.any(), self.any(), self.any());
                self.push(format!("where 3 {c} {a} {b} 0"))
            }
            39..=50 => {
                let (op, a) = (*self.rng.pick(&WINDOWED), self.any());
                let w = self.window() + usize::from(op == "rvar" || op == "rstd");
                self.push(format!("{op} 1 {a} 1 {w}.0"))
            }
            51..=55 => {
                let (op, a) = (*self.rng.pick(&CUMULATIVE), self.any());
                self.push(format!("{op} 1 {a} 0"))
            }
            56..=67 => {
                let (op, a, t) = (*self.rng.pick(&TIMED), self.any(), self.time_node);
                let d = *self.rng.pick(&DURATIONS);
                self.push(format!("{op} 2 {a} {t} 1 {d:.1}"))
            }
            68..=73 => self.fixed(),
            74..=81 => self.scan(),
            82..=89 => {
                let args: Vec<usize> = (0..11).map(|_| self.any()).collect();
                self.broker(&args).0
            }
            _ => self.cs(),
        }
    }

    /// One of design 0019's ops (IR 14), on a count or a time window.
    fn rolling_node(&mut self) -> usize {
        let (a, t) = (self.any(), self.time_node);
        let d = *self.rng.pick(&DURATIONS);
        match self.rng.below(6) {
            0 | 1 => {
                let kind = self.rng.below(3);
                let q = *self.rng.pick(&["0.0", "0.07", "0.3", "0.5", "1.0"]);
                let (interp, method) = (self.rng.below(6), self.rng.below(3));
                let (asc, pct) = (self.rng.below(2), self.rng.below(2));
                let rest = format!("{q} {interp}.0 {method}.0 {asc}.0 {pct}.0");
                if self.rng.below(2) == 0 {
                    let n = self.window();
                    self.push(format!("rord 1 {a} 7 {kind}.0 {n}.0 {rest}"))
                } else {
                    self.push(format!("trord 2 {a} {t} 7 {kind}.0 {d:.1} {rest}"))
                }
            }
            2 | 3 => {
                let (kind, has_x) = (self.rng.below(7), self.rng.below(2));
                let x = if has_x == 1 { self.any() } else { self.nan_const() };
                if self.rng.below(2) == 0 {
                    let n = 1 + self.window();
                    self.push(format!("rco 2 {a} {x} 3 {kind}.0 {n}.0 {has_x}.0"))
                } else {
                    self.push(format!("trco 3 {a} {x} {t} 3 {kind}.0 {d:.1} {has_x}.0"))
                }
            }
            4 => {
                let n = self.window();
                self.push(format!("rmdev 1 {a} 1 {n}.0"))
            }
            _ => {
                let n = self.window();
                let w: Vec<&str> = (0..n).map(|_| *self.rng.pick(&["0.5", "-1.0", "2.0", "0.25"])).collect();
                self.push(format!("rwsum 1 {a} {} {n}.0 {}", n + 1, w.join(" ")))
            }
        }
    }

    /// One of design 0040's ops (IR 20).
    fn operator_node(&mut self) -> usize {
        let (a, b) = (self.any(), self.any());
        match self.rng.below(8) {
            0 => self.push(format!("mod 2 {a} {b} 0")),
            1 => self.push(format!("floor 1 {a} 0")),
            2 => self.push(format!("ceil 1 {a} 0")),
            3 => {
                let d = *self.rng.pick(&["-2.0", "-1.0", "0.0", "1.0", "2.0", "15.0"]);
                self.push(format!("round 1 {a} 1 {d}"))
            }
            4 => self.push(format!("cumprod 1 {a} 0")),
            5 => {
                let kind = self.rng.below(2);
                let n = 3 + kind + self.rng.below(6);
                self.push(format!("rmom 1 {a} 2 {n}.0 {kind}.0"))
            }
            6 => {
                let (n, is_max) = (self.window(), self.rng.below(2));
                self.push(format!("rargext 1 {a} 2 {n}.0 {is_max}.0"))
            }
            _ => {
                let k = self.rng.below(4);
                self.push(format!("valuewhen 2 {a} {b} 1 {k}.0"))
            }
        }
    }

    fn fixed(&mut self) -> usize {
        let a = self.any();
        let line = match self.rng.below(7) {
            0 => format!("iadd 2 {a} {} 0", self.any()),
            1 => format!("isub 2 {a} {} 0", self.any()),
            2 => format!("imul 1 {a} 1 {}", self.rng.pick(&["3", "-2", "9007199254740993", "-99999999999999999999"])),
            3 => format!("icumsum 1 {a} 0"),
            4 => format!("irsum 1 {a} 1 {}.0", self.window()),
            5 => format!("t2p 1 {a} 2 1 {}", self.rng.pick(&["100", "4", "3"])),
            _ => match self.rng.below(2) {
                0 => format!("p2t 1 {a} 3 1 100 0"),
                _ => format!("p2t 1 {a} 5 1 20 0 1 100"),
            },
        };
        self.push(line)
    }

    /// A scan of 1 or 2 state variables over 1 or 2 captures. Its body is
    /// pure element-wise ops, or (half the time) also keeps kernel state
    /// (lags, EMAs, rolling sums and maxima).
    fn scan(&mut self) -> usize {
        let caps: Vec<usize> = (0..1 + self.rng.below(2)).map(|_| self.any()).collect();
        let k = 1 + self.rng.below(2);
        let init: Vec<&str> = (0..k).map(|_| *self.rng.pick(&["0.0", "1.0", "nan", "-3.0"])).collect();
        let n_body = k + caps.len();
        let mut body: Vec<String> = (0..n_body).map(|j| format!("  input 0 1 {j}.0")).collect();
        let stateful = self.rng.below(2) == 0;
        for _ in 0..1 + self.rng.below(5) {
            let m = body.len();
            let (a, b, c) = (self.rng.below(m), self.rng.below(m), self.rng.below(m));
            body.push(match self.rng.below(if stateful { 8 } else { 4 }) {
                0 => format!("  {} 1 {a} 0", self.rng.pick(&UNARY)),
                1 => format!("  {} 2 {a} {b} 0", self.rng.pick(&BINARY)),
                2 => format!("  where 3 {a} {b} {c} 0"),
                3 => format!("  const 0 1 {}", self.rng.pick(&CONSTS)),
                4 => format!("  lag 1 {a} 1 {}.0", 1 + self.rng.below(3)),
                5 => format!("  ema 1 {a} 1 {}.0", 1 + self.rng.below(5)),
                6 => format!("  rsum 1 {a} 1 {}.0", 1 + self.rng.below(4)),
                _ => format!("  rmax 1 {a} 1 {}.0", 1 + self.rng.below(4)),
            });
        }
        let m = body.len();
        let yields: Vec<String> = (0..k).map(|_| self.rng.below(m).to_string()).collect();
        let caps_s: Vec<String> = caps.iter().map(usize::to_string).collect();
        let first = self.push(format!("scan {} {} {k} {}", caps.len(), caps_s.join(" "), init.join(" ")));
        self.lines.push("{".into());
        self.lines.extend(body);
        self.lines.push(format!("  yield {k} {}", yields.join(" ")));
        self.lines.push("}".into());
        for j in 1..k {
            self.push(format!("slot 1 {first} 1 {j}.0"));
        }
        first
    }

    /// A broker over `args` (11 nodes), with random valid parameters, on a
    /// tick grid now and then; then its 14 slots, or 17 for a broker with two
    /// exit slots ("reverse" with a market-on-close argument, design 0016),
    /// or 21 for a capacity broker (design 0021: three more args from any
    /// nodes, the tick pair always, the flag word and the cap, `k` and the
    /// open reference). Returns its first node and its output count.
    fn broker(&mut self, args: &[usize]) -> (usize, usize) {
        if self.margin || self.entry_orders || self.percent || self.management || self.series || self.account
            || self.sizing || self.trade.is_some() || self.scaling || self.stressed {
            return self.margin_broker(args);
        }
        if self.capacity {
            return self.capacity_broker(args);
        }
        let ticked = self.rng.below(4) == 0;
        let r = &mut *self.rng;
        let policy = r.below(2);
        let level = if ticked { 4 } else { 3 }; // modes 0..level
        let entry_type = if policy == 0 { r.below(level - 1) } else { 0 };
        let moc = r.below(2);
        let n_out = if policy == 1 && moc == 1 { 18 } else { 15 };
        self.two_exits |= n_out == 18;
        let p: [f64; 15] = [
            policy as f64,
            r.below(4) as f64,
            *r.pick(&[1.0, 0.5, 100.0, 0.01]),
            *r.pick(&[1.0, 50.0]),
            10_000.0,
            if ticked { r.below(2) as f64 } else { *r.pick(&[0.0, 0.01]) },
            *r.pick(&[0.0, 0.001]),
            *r.pick(&[0.0, 0.5]),
            *r.pick(&[0.0, 1.0]),
            r.below(level) as f64,
            r.below(level) as f64,
            r.below(2) as f64,
            entry_type as f64,
            r.below(level) as f64,
            moc as f64,
        ];
        let args_s: Vec<String> = args.iter().map(usize::to_string).collect();
        let p_s: Vec<String> = p.iter().map(|v| format!("{v:?}")).collect();
        let (np, tick) = if ticked { (17, " 1 100") } else { (15, "") };
        let first = self.push(format!("broker 11 {} {np} {}{tick}", args_s.join(" "), p_s.join(" ")));
        for j in 1..n_out {
            self.push(format!("slot 1 {first} 1 {j}.0"));
        }
        (first, n_out)
    }

    /// A capacity broker (design 0021, IR 15) over `args` and three more nodes.
    fn capacity_broker(&mut self, args: &[usize]) -> (usize, usize) {
        let extra = [self.any(), self.any(), self.any()];
        let ticked = self.rng.below(3) == 0;
        let r = &mut *self.rng;
        let policy = r.below(2);
        let level = if ticked { 4 } else { 3 };
        let entry_type = if policy == 0 { r.below(level - 1) } else { 0 };
        let p: [f64; 15] = [
            policy as f64,
            r.below(4) as f64,
            *r.pick(&[1.0, 0.5, 100.0, 0.01, 5_000.0]),
            *r.pick(&[1.0, 50.0]),
            10_000.0,
            if ticked { r.below(2) as f64 } else { *r.pick(&[0.0, 0.01]) },
            *r.pick(&[0.0, 0.001]),
            *r.pick(&[0.0, 0.5]),
            *r.pick(&[0.0, 1.0]),
            r.below(level) as f64,
            r.below(level) as f64,
            r.below(2) as f64,
            entry_type as f64,
            r.below(level) as f64,
            r.below(2) as f64,
        ];
        let cap = *r.pick(&["0.01", "0.1", "0.5", "1.0", "inf"]);
        let k = *r.pick(&["0.0", "0.02", "0.1", "3.0"]);
        let open_from = *r.pick(&["0.0", "0.0", "1.0"]);
        let args_s: Vec<String> = args.iter().chain(&extra).map(usize::to_string).collect();
        let p_s: Vec<String> = p.iter().map(|v| format!("{v:?}")).collect();
        let tick = if ticked { "1 100" } else { "0 0" };
        let first = self.push(format!("broker 14 {} 21 {} {tick} 1 {cap} {k} {open_from}", args_s.join(" "),
                                      p_s.join(" ")));
        for j in 1..22 {
            self.push(format!("slot 1 {first} 1 {j}.0"));
        }
        (first, 22)
    }

    /// A broker with design 0022's margin and / or financing (IR 16) over `args`: each block's params valid and
    /// often at the edge of their ranges, its args from any nodes (the clock for `t`), and capacity a third of
    /// the time; then its slots (15 or 18, plus 4, 5 and 4 for each block). With entry orders (IR 19, design
    /// 0036), bit 7 always and the others now and then, its stop level and `cancel` from any nodes, and 3 more slots.
    /// With percent costs (IR 21, design 0039), bit 8 always and the others now and then, no arg, and 2 or 3
    /// more slots (3 more with capacity too). With trade management (IR 22, design 0036 phase 2), bit 9 always
    /// and the others now and then, its activation level and offset from any nodes, and 2 more slots.
    fn margin_broker(&mut self, args: &[usize]) -> (usize, usize) {
        let trade = self.trade.take();
        let flags = if let Some(t) = &trade {
            t.flags
        } else if self.scaling {
            // never with cost series, as under account rules (the Python tests cover them)
            65536 | [0, 0, 8, 128, 128, 256, 512, 640, 256, 2048, 16384, 17024][self.rng.below(12)]
        } else if self.sizing {
            16384 | [0, 0, 1, 4, 8, 128, 129, 256, 512, 640, 1024, 132][self.rng.below(12)]
        } else if self.stressed && !self.account {
            let stress = [32, 64, 96][self.rng.below(3)];
            stress | [0, 0, 1, 2, 4, 8, 12, 128, 131, 256, 512, 640, 642, 513][self.rng.below(14)]
        } else if self.account {
            // never with capacity (refused) or cost series (their timetable would come before the calendar table)
            // design 0026's stresses now and then: then the program is IR 33
            let stress = [0, 0, 0, 32, 64, 96][self.rng.below(6)];
            self.stressed |= stress != 0; // the program may have two brokers
            2048 | stress | [0, 0, 4, 8, 12, 128, 256, 512, 640, 136][self.rng.below(10)]
        } else if self.series {
            // now and then with trade management too (design 0036 phase 2's block before this one's)
            1024 | [0, 0, 256, 1, 4, 128, 257, 384, 512, 640, 516][self.rng.below(11)]
        } else if self.management {
            512 | [0, 0, 1, 4, 8, 12, 128, 129, 256, 133][self.rng.below(10)]
        } else if self.percent {
            256 | [0, 0, 1, 4, 8, 128, 129, 141][self.rng.below(8)]
        } else if self.entry_orders {
            128 | [0, 0, 1, 4, 8, 12, 13][self.rng.below(7)]
        } else {
            (match self.rng.below(3) {
                0 => 4,
                1 => 8,
                _ => 12,
            }) | if self.rng.below(3) == 0 { 1 } else { 0 }
        };
        let mut extra = Vec::new();
        if flags & 1 != 0 {
            extra.extend(match &trade {
                Some(t) => t.capacity,
                None => [self.any(), self.any(), self.any()],
            });
        }
        if flags & 2 != 0 {
            // the bar's split: 2-for-1 or 1-for-2 by any node, none where it is NaN
            let (up, down, by) = (self.push("const 0 1 2.0".into()), self.push("const 0 1 0.5".into()), self.any());
            extra.push(self.push(format!("where 3 {by} {up} {down} 0")));
        }
        if flags & 4 != 0 {
            extra.extend([self.any(), self.any()]);
        }
        if flags & 8 != 0 {
            let t = self.time_node;
            extra.extend(match &trade {
                Some(t) => t.financing,
                None => [t, self.any(), self.any()],
            });
        }
        if flags & 128 != 0 {
            extra.extend([self.any(), self.any()]);
        }
        if flags & 512 != 0 {
            extra.extend([self.any(), self.any()]);
        }
        // cost series: each field a constant, a series from any node (1) or the daily timetable (3), at least one
        let mut kinds = [0usize; 4];
        if flags & 1024 != 0 {
            while kinds.iter().all(|k| *k == 0) {
                for k in kinds.iter_mut() {
                    *k = [0, 1, 1, 3][self.rng.below(4)];
                }
            }
            for k in kinds {
                if k == 1 {
                    extra.push(self.any());
                }
            }
            if kinds.contains(&3) {
                extra.push(self.time_node);
                if self.tables.is_empty() {
                    // one hour a day (from midnight UTC) at the timetable's second value, else its first, for
                    // 100,000 days from 1970
                    let mut tt = "timetable 0 0 8640000000000000 0 2 1 7\nvalues 0.01 0.05\noffset 0 0".to_string();
                    for d in 0..7u64 {
                        tt.push_str(&format!("\npart {} {} 1", d * 86_400_000_000, d * 86_400_000_000 + 3_600_000_000));
                    }
                    self.tables.push(tt);
                }
            }
        }
        // account rules: `flat_by="HH:MM"` now and then, with a flat-by table of the calendar table
        let mut flat_tod = None;
        if flags & 2048 != 0 {
            // the clock, and a generated calendar table (the first, so it is table 0)
            extra.push(self.time_node);
            if self.n_tables == 0 {
                let text = self.table(0);
                self.tables.push(text);
                self.n_tables = 1;
            }
            // a second broker reuses the program's flat-by table (one per calendar and time)
            let drawn = self.tables.iter().find_map(|t| t.strip_prefix("flatby 0 0 "))
                .and_then(|t| t.split(' ').next()).and_then(|t| t.parse::<f64>().ok());
            if drawn.is_some() {
                flat_tod = drawn.filter(|_| self.rng.below(2) == 0);
            } else if self.rng.below(3) == 0 {
                // the table's start is its first run's first bucket; one entry (a constant `before`) or two
                let lo = self.tables[0].lines().find_map(|l| l.strip_prefix("run ")).and_then(|r| r.split(' ').nth(1))
                    .unwrap_or("0").to_string();
                let tod = 9 * H + self.rng.below(4) as i64 * H / 2;
                let before = *self.rng.pick(&[0, H / 2, 2 * H]);
                let text = if self.rng.below(2) == 0 {
                    format!("flatby 0 0 {tod} 1\nfrom {lo} {before}")
                } else {
                    let later = lo.parse::<i64>().unwrap_or(0) + 400 * DAY;
                    format!("flatby 0 0 {tod} 2\nfrom {lo} {before}\nfrom {later} {}", before + H / 4)
                };
                self.tables.push(text);
                flat_tod = Some(tod as f64);
            }
        }
        if flags & 16384 != 0 {
            // the size, then the lot: none, a constant or any node
            let size = self.any();
            let lot = match self.rng.below(4) {
                0 => self.nan_const(),
                1 | 2 => {
                    let v = *self.rng.pick(&[0.01, 1.0, 5.0, 0.3, -1.0]);
                    self.push(format!("const 0 1 {v:?}"))
                }
                _ => self.any(),
            };
            extra.extend([size, lot]);
        }
        if let Some(t) = &trade {
            extra.push(t.node);
        }
        if flags & 65536 != 0 {
            // the first two legs' fractions (constants now and then, 0 and above 1 among them), then the other levels
            for _ in 0..2 {
                let x = if self.rng.below(2) == 0 {
                    let v = *self.rng.pick(&[0.25, 0.5, 0.0, 1.0, 3.0, 1e-9]);
                    self.push(format!("const 0 1 {v:?}"))
                } else {
                    self.any()
                };
                extra.push(x);
            }
            extra.extend([self.any(), self.any()]);
        }
        let ticked = self.rng.below(3) == 0;
        let r = &mut *self.rng;
        let level = if ticked { 4 } else { 3 };
        let stop_type = if flags & 128 != 0 { r.below(level - 1) } else { 0 };
        let policy = if stop_type != 0 { 0 } else { r.below(2) };
        let entry_type = if policy == 0 { r.below(level - 1) } else { 0 };
        let moc = r.below(2);
        let p: [f64; 15] = [
            policy as f64,
            r.below(4) as f64,
            *r.pick(&[1.0, 0.5, 100.0, 0.01, 5_000.0, 3.0]),
            *r.pick(&[1.0, 50.0]),
            10_000.0,
            if ticked { r.below(2) as f64 } else { *r.pick(&[0.0, 0.01]) },
            *r.pick(&[0.0, 0.001]),
            *r.pick(&[0.0, 0.5]),
            *r.pick(&[0.0, 1.0]),
            r.below(level) as f64,
            r.below(level) as f64,
            r.below(2) as f64,
            entry_type as f64,
            r.below(level) as f64,
            moc as f64,
        ];
        let mut block: Vec<String> = Vec::new();
        if flags & 1 != 0 {
            block.extend([*r.pick(&["0.1", "1.0", "inf"]), *r.pick(&["0.0", "0.02"]), "0.0"].map(String::from));
        }
        if flags & 4 != 0 {
            let i: f64 = *r.pick(&[1e-9, 0.05, 0.2, 0.5, 1.0, 3.0]);
            let m = i.min(0.999) * *r.pick(&[0.0, 0.5, 0.999]);
            let (i_s, m_s) = if r.below(2) == 0 { (f64::NAN, f64::NAN) } else { (i * 2.0, m.min(0.9)) };
            block.extend([i, m, i_s, m_s, *r.pick(&[0.0, 0.01, 0.5]), r.below(2) as f64].map(|v| format!("{v:?}")));
        }
        if flags & 8 != 0 {
            let funding = *r.pick(&[0.0, 0.0001, -0.0003]);
            let (every, bar) = if funding != 0.0 || r.below(3) == 0 {
                (*r.pick(&[1e6, 2.88e10]), *r.pick(&[1e6, 3.6e9]))
            } else {
                (0.0, *r.pick(&[0.0, 1e6]))
            };
            block.extend([*r.pick(&[0.0, 0.05, 4.0]), *r.pick(&[0.0, 0.1]), funding, every, bar]
                .map(|v| format!("{v:?}")));
        }
        if flags & 64 != 0 {
            block.push(r.pick(&["1.0", "2.0", "5.0", "64.0"]).to_string());
        }
        if flags & 128 != 0 {
            block.extend([stop_type as f64, *r.pick(&[0.0, 1.0, 2.0, 3.0, 65_536.0])].map(|v| format!("{v:?}")));
        }
        if flags & 256 != 0 {
            let off: [f64; 2] = if ticked { [*r.pick(&[0.0, 0.005, 0.5]), *r.pick(&[0.0, 0.0049])] } else { [0.0; 2] };
            block.extend([*r.pick(&[0.0, 1e-7, 0.001, 0.5, 0.999]), *r.pick(&[0.0, 0.0002]), off[0], off[1]]
                .map(|v| format!("{v:?}")));
        }
        let (mut fill_bar, mut be_stop) = (0, 0);
        if flags & 512 != 0 {
            // a trail needs a stop mode, a breakeven that moves the stop a trigger mode; fill-bar brackets with
            // "reverse" are refused with capacity
            fill_bar = if policy == 1 && flags & 1 != 0 { 0 } else { r.below(2) };
            let trail = if p[9] != 0.0 { r.below(2) } else { 0 };
            let act = if trail == 1 { r.below(level) } else { 0 };
            be_stop = if p[13] != 0.0 { r.below(2) } else { 0 };
            let off = if be_stop == 1 { r.below(level) } else { 0 };
            block.extend([fill_bar, trail, act, be_stop, off].map(|v| format!("{:?}", v as f64)));
        }
        if flags & 1024 != 0 {
            let mut b = vec![*r.pick(&[1.0, 2.0, 0.0]), *r.pick(&[0.0, 0.0, 1.0, 3.0])];
            if !kinds.contains(&1) {
                b[1] = 0.0; // max_age needs a series
            }
            for (j, k) in kinds.iter().enumerate() {
                let k = if *k == 1 && j < 2 && ticked && r.below(2) == 0 { 2 } else { *k }; // tick counts now and then
                b.extend([k as f64, if k == 3 { 0.0 } else { -1.0 }]);
            }
            block.extend(b.iter().map(|v| format!("{v:?}")));
        }
        if flags & 2048 != 0 {
            // design 0037's 18 params (`engine_py.ACCOUNT_PARAMS`), valid, at the edges of their ranges; the
            // capital is 10,000
            let dd: f64 = *r.pick(&[f64::NAN, 20.0, 300.0, 2_000.0, 1e9]);
            let lock = if dd.is_nan() { *r.pick(&[f64::INFINITY, -5.0, 10_000.0]) }
                       else { *r.pick(&[f64::INFINITY, 10_000.0 - dd, 10_000.0, 10_300.0]) };
            // none, before_close, or `flat_by="HH:MM"` when a flatby table was drawn
            let (flat_kind, flat_value) = match flat_tod {
                Some(tod) => (1, tod),
                None if r.below(2) == 0 => (2, *r.pick(&[0.0, 60_000_000.0, 3_600_000_000.0, 1e12])),
                None => (0, 0.0),
            };
            let b: [f64; 18] = [
                *r.pick(&[f64::NEG_INFINITY, f64::NEG_INFINITY, 1.7e15, -1e15]),
                0.0,
                flat_kind as f64,
                flat_value,
                *r.pick(&[f64::NAN, 5.0, 150.0, 1_000.0]),
                r.below(2) as f64,
                r.below(2) as f64,
                dd,
                r.below(3) as f64,
                lock,
                r.below(2) as f64,
                *r.pick(&[f64::NAN, 50.0, 1_000.0, 1e12]),
                *r.pick(&[0.0, 1.0, 3.0]),
                *r.pick(&[f64::NAN, 0.5, 1.0, 1e-9]),
                *r.pick(&[0.0, 1.0, 3.0]),
                *r.pick(&[f64::INFINITY, 1.0, 0.5, 100.0]),
                r.below(2) as f64,
                *r.pick(&[TF_BAR, 1.0, 3_600_000_000.0]),
            ];
            block.extend(b.iter().map(|v| format!("{v:?}")));
        }
        if flags & 16384 != 0 {
            // whether the size is a series, and whether the quantity is fixed at the decision
            block.extend([r.below(2), r.below(3).min(1)].map(|v| format!("{:?}", v as f64)));
        }
        let mut legs = 1;
        if flags & 65536 != 0 {
            // legs need a target and no breakeven that moves it
            let pins = p[13] != 0.0 && !(flags & 512 != 0 && be_stop == 1);
            legs = if p[10] != 0.0 && !pins { 1 + r.below(3) } else { 1 };
            let part = r.below(2);
            let mut entries = *r.pick(&[1.0, 2.0, 3.0, 16.0]);
            if legs == 1 && part == 0 && entries == 1.0 {
                entries = 2.0;
            }
            let mut mode = |on: bool| if on { (1 + r.below(level - 1)) as f64 } else { 0.0 };
            let modes = [mode(legs > 1), mode(legs > 2)];
            block.extend([entries, part as f64, legs as f64, modes[0], modes[1]].map(|v| format!("{v:?}")));
        }
        let two_exits = flags & 65536 != 0 || (policy == 1 && moc == 1) || flags & 1 != 0 || (policy == 1 && flags & 4 != 0)
            || (policy == 1 && fill_bar == 1) || (policy == 1 && flags & 2048 != 0);
        let costbits = flags & (256 | 1024) != 0;
        let n_out = if two_exits { 18 } else { 15 } + [(1, 4), (4, 5), (8, 4), (128, 3)].iter()
            .filter(|(bit, _)| flags & bit != 0).map(|(_, n)| n).sum::<usize>()
            + if costbits { if two_exits { 3 } else { 2 } } else { 0 }
            + if costbits && flags & 1 != 0 { 3 } else { 0 }
            + if flags & 512 != 0 { 2 } else { 0 }
            + if flags & 1024 != 0 { kinds.iter().filter(|k| **k != 0).count() + 3 } else { 0 }
            + if flags & 2048 != 0 { 16 } else { 0 }
            + if flags & 16384 != 0 { 4 } else { 0 }
            // the first two slots' units, a slot more for each leg after the first, four, then each leg's units, the
            // later ones' levels and each slot's leg
            + if flags & 65536 != 0 { 2 + (legs - 1) * if costbits { 5 } else { 4 } + 4 + if legs > 1 { 3 * legs }
                                      else { 0 } } else { 0 };
        let args_s: Vec<String> = args.iter().chain(&extra).map(usize::to_string).collect();
        let p_s: Vec<String> = p.iter().map(|v| format!("{v:?}")).collect();
        let tick = if ticked { "1 100" } else { "0 0" };
        let np = 15 + 3 + block.len();
        let first = self.push(format!("broker {} {} {np} {} {tick} {flags} {}", args_s.len(), args_s.join(" "),
                                      p_s.join(" "), block.join(" ")));
        for j in 1..n_out {
            self.push(format!("slot 1 {first} 1 {j}.0"));
        }
        (first, n_out)
    }

    /// A `trade` node on the bar's prices and a market-on-close flag from what came before, with its broker's flag word
    /// (never cost series, account rules or a futures roll: the Python tests cover those), then its 16 slots.
    fn trade_node(&mut self, on_close: usize) -> TradeNode {
        let flags = if self.scaling {
            98304 | [0, 0, 8, 128, 512, 640, 16384, 17024][self.rng.below(8)]
        } else {
            32768 | [0, 0, 1, 4, 8, 128, 512, 512, 640, 16384, 137, 17024][self.rng.below(12)]
        };
        let capacity = [self.any(), self.any(), self.any()];
        let financing = [self.time_node, self.any(), self.any()];
        let mut args = vec![0, 1, 2, 3, on_close];
        if flags & 1 != 0 {
            args.extend(capacity);
        }
        if flags & 8 != 0 {
            args.extend(financing);
        }
        let args: Vec<String> = args.iter().map(usize::to_string).collect();
        let node = self.push(format!("trade {} {} 0", args.len(), args.join(" ")));
        for j in 1..17 {
            self.push(format!("slot 1 {node} 1 {j}.0"));
        }
        TradeNode { node, flags, capacity, financing }
    }

    /// A portfolio on `open` (node 0) and `close` (node 3) with random
    /// weights, rebalance and delisting flags from what came before, random
    /// valid parameters, lots (none, a constant or any node), a minimum
    /// notional, a tick grid a quarter of the time (IR 11), and the clock now
    /// and then; then its 24 slots.
    fn portfolio(&mut self) -> usize {
        let (w, reb, delist) = (self.any(), self.any(), self.any());
        let nan = self.nan_const();
        let lot = match self.rng.below(4) {
            0 => nan,
            1 => {
                let v = *self.rng.pick(&[0.01, 1.0, 5.0, 0.3]);
                self.push(format!("const 0 1 {v:?}"))
            }
            _ => self.any(),
        };
        let t = if self.rng.below(2) == 0 { self.time_node } else { nan };
        let ticked = self.rng.below(4) == 0;
        self.ticked |= ticked;
        let r = &mut *self.rng;
        let p: [f64; 13] = [
            *r.pick(&[1_000.0, 100_000.0]),
            r.below(2) as f64,
            *r.pick(&[0.0, 0.05]),
            *r.pick(&[0.0, 0.001, 0.5]),
            *r.pick(&[0.0, 0.01]),
            *r.pick(&[0.0, 1.0]),
            r.below(2) as f64,
            *r.pick(&[1.0, 2.0, 1e-300]),
            *r.pick(&[0.0, 0.01, 0.5]),
            *r.pick(&[0.0, 0.03, 1e300]),
            *r.pick(&[0.0, 10.0, 1e300]),
            r.below(2) as f64,
            r.below(2) as f64,
        ];
        let mut p_s: Vec<String> = p.iter().map(|v| format!("{v:?}")).collect();
        if ticked {
            p_s[2] = format!("{:?}", (p[2] * 100.0).round()); // the adverse move in whole ticks
            p_s.push("1 100".into());
        }
        let np = if ticked { 15 } else { 13 };
        let first = self.push(format!("portfolio 7 0 3 {w} {reb} {delist} {lot} {t} {np} {}", p_s.join(" ")));
        for j in 1..25 {
            self.push(format!("slot 1 {first} 1 {j}.0"));
        }
        first
    }

    /// A clock's params after `kind` and `mode`: `period origin bar table`.
    fn clock(&mut self) -> String {
        let bar = TF_BAR;
        match self.rng.below(5) {
            0 => format!("3600000000.0 0.0 {bar:?} -1.0"),
            1 => format!("86400000000.0 0.0 {bar:?} -1.0"),
            2 => format!("604800000000.0 345600000000.0 {bar:?} -1.0"),
            _ => {
                // a calendar table: a new one now and then, at most two
                let id = if self.n_tables == 0 || (self.n_tables < 2 && self.rng.below(3) == 0) {
                    let text = self.table(self.n_tables);
                    self.tables.push(text);
                    self.n_tables += 1;
                    self.n_tables - 1
                } else {
                    self.rng.below(self.n_tables)
                };
                format!("0.0 0.0 {bar:?} {id}.0")
            }
        }
    }

    /// A random calendar table covering 1970-01-05 to about 2065: weekday
    /// sessions of 7 hours from 8:00 to 11:30 UTC with a lunch break (one bucket
    /// a day), or the same sessions cut into hours (the last a half hour); a
    /// week with a Wednesday holiday, and after it every session an hour
    /// earlier (a change of offset).
    fn table(&mut self, id: usize) -> String {
        let monday = -3 * DAY; // 1969-12-29, a Monday
        let open = (8 + self.rng.below(4) as i64) * H + self.rng.below(2) as i64 * H / 2;
        let hourly = self.rng.below(2) == 0;
        let shapes = if hourly {
            vec![format!("shape 1 0 {H}"), format!("shape 1 0 {}", H / 2)]
        } else {
            vec![format!("shape 2 0 {} {} {}", 3 * H, 4 * H, 3 * H)]
        };
        let (wa, wb) = (3 + self.rng.below(2000) as i64, 4000 + self.rng.below(1000) as i64);
        // the runs of the sessions on days `days` of week `w`, opening `shift` after `open`
        let week = |w: i64, days: &[i64], shift: i64| -> Vec<String> {
            let mut out = Vec::new();
            let mut i = 0;
            while i < days.len() {
                let mut j = i + 1;
                while j < days.len() && days[j] == days[j - 1] + 1 {
                    j += 1;
                }
                for d in &days[i..j] {
                    if !hourly {
                        break;
                    }
                    let s = monday + w * 7 * DAY + d * DAY + open + shift;
                    let date = -3 + 7 * w + d;
                    out.push(format!("run 6 {s} {H} {date} 0 0"));
                    out.push(format!("run 1 {} 0 {date} 0 1", s + 6 * H));
                }
                if !hourly {
                    let s = monday + w * 7 * DAY + days[i] * DAY + open + shift;
                    let date = -3 + 7 * w + days[i];
                    let n = (j - i) as i64;
                    out.push(if n == 1 { format!("run 1 {s} 0 {date} 0 0") } else { format!("run {n} {s} {DAY} {date} 1 0") });
                }
                i = j;
            }
            out
        };
        let full = [0, 1, 2, 3, 4];
        // in the form the encoder writes (the parser checks it): no run continues another, every group
        // repeats at least three times, and nothing after a group repeats its block once more
        let mut top = 0; // top-level entries: standalone runs and groups
        let mut entries = Vec::new();
        let block = week(1, &full, 0);
        entries.push(format!("group {} {} 7 {}", wa, 7 * DAY, block.len()));
        entries.extend(block);
        let holiday = week(1 + wa, &[0, 1, 3, 4], 0);
        top += 1 + holiday.len();
        entries.extend(holiday);
        let block = week(2 + wa, &full, -H);
        entries.push(format!("group {} {} 7 {}", wb - wa, 7 * DAY, block.len()));
        entries.extend(block);
        top += 1;
        let n_entries = top;
        let mut out = vec![format!("calendar {id} {} {n_entries}", shapes.len())];
        out.extend(shapes);
        out.extend(entries);
        out.join("\n")
    }

    /// A `tf` node: an accessor, completed or so far, or a stateful node
    /// gated on a completed `closed` node of the same clock.
    fn timeframe(&mut self) -> usize {
        let t = self.time_node;
        let clock = self.clock();
        if self.rng.below(2) == 0 {
            let kind = *self.rng.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
            let mode = if kind <= 5 && self.rng.below(3) == 0 { 1 } else { 0 };
            self.fresh |= kind == 7;
            let x = self.any();
            return self.push(format!("tf 2 {x} {t} 6 {kind}.0 {mode}.0 {clock}"));
        }
        let gate = self.push(format!("tf 2 {t} {t} 6 6.0 0.0 {clock}"));
        let a = self.any();
        let node = match self.rng.below(5) {
            0 => {
                let (op, w) = (*self.rng.pick(&WINDOWED), self.window());
                self.push(format!("{op} 1 {a} 1 {}.0", w + 1))
            }
            1 => {
                let op = *self.rng.pick(&CUMULATIVE);
                self.push(format!("{op} 1 {a} 0"))
            }
            2 => {
                // a time window on the timeframe reads its bars' starts
                let start = self.push(format!("tf 2 {t} {t} 6 8.0 0.0 {clock}"));
                let (op, d) = (*self.rng.pick(&TIMED), *self.rng.pick(&[3.6e9, 8.64e10, 6.048e11]));
                self.push(format!("{op} 2 {a} {start} 1 {d:.1}"))
            }
            3 => self.push(format!("icumsum 1 {a} 0")),
            _ => self.scan(),
        };
        let line = self.node_line[node];
        self.lines[line].push_str(&format!(" on {gate}"));
        node
    }

    fn nan_const(&mut self) -> usize {
        self.push("const 0 1 nan".into())
    }

    fn cs(&mut self) -> usize {
        let x = self.any();
        let by = if self.rng.below(3) == 0 { self.any() } else { self.nan_const() };
        let among = match self.rng.below(3) {
            0 => self.any(),
            // `among=day.fresh` (design 0018, D8)
            1 if self.tf => {
                let (t, clock) = (self.time_node, self.clock());
                self.fresh = true;
                self.push(format!("tf 2 {t} {t} 6 7.0 0.0 {clock}"))
            }
            _ => self.nan_const(),
        };
        if self.research && self.rng.below(4) > 0 {
            return self.cs_research(x, by, among);
        }
        let (op, params) = match self.rng.below(8) {
            0 => ("cs_rank", format!("1 {}.0", self.rng.below(2))),
            1 => ("cs_mean", "0".into()),
            2 => ("cs_demean", "0".into()),
            3 => ("cs_zscore", format!("1 {}.0", self.rng.below(2))),
            4 => ("cs_count", "0".into()),
            5 => ("cs_sum", "0".into()),
            6 => ("cs_top", format!("1 {}.0", 1 + self.rng.below(3))),
            _ => ("cs_bottom", format!("1 {}.0", 1 + self.rng.below(3))),
        };
        self.push(format!("{op} 3 {x} {by} {among} {params}"))
    }

    /// An op of design 0024 (IR 32).
    fn cs_research(&mut self, x: usize, by: usize, among: usize) -> usize {
        const TAILS: [&str; 5] = ["0.0", "0.01", "0.1", "0.29", "0.49"];
        let (op, params) = match self.rng.below(6) {
            0 => ("cs_quantile", format!("2 {} {}.0", self.rng.pick(&["0.0", "0.07", "0.3", "0.5", "1.0"]),
                                         self.rng.below(6))),
            1 => ("cs_std", "1 1.0".into()),
            2 => ("cs_winsorize", format!("2 {} {}", self.rng.pick(&TAILS), self.rng.pick(&TAILS))),
            3 => ("cs_bucket", format!("1 {}.0", 2 + self.rng.below(4))),
            _ => {
                // up to 4 exposures, now and then the 16 the stack arrays hold
                let p = if self.rng.below(8) == 0 { 16 } else { 1 + self.rng.below(4) };
                let absorb = if self.rng.below(2) == 0 { self.any() } else { self.nan_const() };
                let xs: Vec<String> = (0..p).map(|_| self.any().to_string()).collect();
                let (kind, i, min) = (self.rng.below(6), self.rng.below(p), p + 1 + self.rng.below(2));
                return self.push(format!("cs_reg {} {x} {by} {among} {absorb} {} 4 {kind}.0 {i}.0 {p}.0 {min}.0",
                                         4 + p, xs.join(" ")));
            }
        };
        self.push(format!("{op} 3 {x} {by} {among} {params}"))
    }
}

/// A random valid program of `kind` (IR 7, IR 8 for a panel strategy, IR 9
/// for a portfolio, IR 10 with a broker that has two exit slots, IR 11 with a portfolio on a tick grid, IR 12 or 13 with timeframes, IR 14 with design 0019's rolling ops, IR 15 with capacity brokers, IR 16 with margin and financing brokers, IR 19 with entry-orders brokers, IR 20 with design 0040's operators, IR 21 with percent-costs brokers, IR 22 with trade-management brokers, IR 29 with sizing brokers, IR 30 with a `trade` node, IR 31 with scaling brokers, IR 32 with design 0024's cross-sectional ops, IR 33 with stressed brokers). Its inputs are numbered values, then a timestamp `t`; a
/// strategy's and a portfolio's are `open`, `high`, `low`, `close`, then `t`.
pub fn random_program(rng: &mut Rng, kind: Kind) -> String {
    let capacity = matches!(kind, Kind::Capacity | Kind::PanelCapacity);
    let margin = matches!(kind, Kind::Margin | Kind::PanelMargin);
    let entry_orders = matches!(kind, Kind::EntryOrders | Kind::PanelEntryOrders);
    let percent = matches!(kind, Kind::PercentCosts | Kind::PanelPercentCosts);
    let management = matches!(kind, Kind::Management | Kind::PanelManagement);
    let series = matches!(kind, Kind::CostSeries | Kind::PanelCostSeries);
    let account = kind == Kind::Account;
    let sizing = matches!(kind, Kind::Sizing | Kind::PanelSizing);
    let scaling = matches!(kind, Kind::Scaling | Kind::PanelScaling);
    let trade = matches!(kind, Kind::TradeState | Kind::PanelTradeState) || (scaling && rng.below(3) == 0);
    let stressed = matches!(kind, Kind::Stressed | Kind::PanelStressed);
    let strategy = matches!(kind, Kind::Strategy | Kind::PanelStrategy | Kind::Portfolio) || capacity || margin
        || entry_orders || percent || management || series || account || sizing || trade || scaling || stressed;
    let panel = matches!(kind, Kind::Panel | Kind::PanelStrategy | Kind::Portfolio | Kind::PanelTimeframe
                               | Kind::PanelRolling | Kind::PanelCapacity | Kind::PanelMargin | Kind::PanelEntryOrders
                               | Kind::PanelOperators | Kind::PanelPercentCosts | Kind::PanelManagement
                               | Kind::PanelCostSeries | Kind::PanelSizing | Kind::PanelTradeState
                               | Kind::PanelScaling | Kind::PanelResearch | Kind::PanelStressed);
    let rolling = matches!(kind, Kind::Rolling | Kind::PanelRolling);
    // percent costs with design 0040's operators now and then: both in one IR 21 program
    let operators = matches!(kind, Kind::Operators | Kind::PanelOperators) || percent;
    let tf = matches!(kind, Kind::Timeframe | Kind::PanelTimeframe);
    let clock = tf || account; // account rules read the generated calendar tables at the timeframe clock
    let n_values = if strategy { 4 } else { 1 + rng.below(3) };
    let mut g = Gen { rng, lines: Vec::new(), n: 0, time_node: n_values, panel, two_exits: false, ticked: false, tf,
                      fresh: false, tables: Vec::new(), n_tables: 0, node_line: Vec::new(), rolling, operators,
                      research: kind == Kind::PanelResearch,
                      capacity, margin, entry_orders, percent, management, series, account, sizing, scaling, stressed, trade: None };
    for c in 0..=n_values {
        g.push(format!("input 0 1 {c}.0"));
    }
    let len = 3 + g.rng.below(14);
    for _ in 0..len {
        g.node();
    }
    let outputs: Vec<usize> = if kind == Kind::Portfolio {
        let p = g.portfolio();
        (p..p + 25).collect()
    } else if strategy {
        // rules that read the trade: more nodes after it, none of them across instruments (the region holds none)
        let read = trade.then(|| {
            let on_close = g.any();
            let t = g.trade_node(on_close);
            g.panel = false;
            for _ in 0..3 + g.rng.below(10) {
                g.node();
            }
            g.panel = panel;
            (on_close, t)
        });
        // entries and exits from what came before, then the broker on OHLC
        let entry = g.any();
        let exit = g.any();
        let mut args = vec![0, 1, 2, 3, entry, exit];
        args.extend((0..5).map(|_| g.any()));
        if let Some((on_close, t)) = read {
            args[9] = on_close;
            g.trade = Some(t);
        }
        let (b, n_out) = g.broker(&args);
        let mut outs: Vec<usize> = (b..b + n_out).collect();
        if matches!(kind, Kind::PanelStrategy | Kind::PanelCapacity | Kind::PanelMargin | Kind::PanelEntryOrders
                          | Kind::PanelPercentCosts | Kind::PanelManagement | Kind::PanelCostSeries
                          | Kind::PanelSizing | Kind::PanelTradeState | Kind::PanelScaling
                          | Kind::PanelStressed) {
            let (e1, e2) = (g.nan_const(), g.nan_const());
            let sleeves = 1 + g.rng.below(6);
            outs.push(g.push(format!("cs_account 3 {} {e1} {e2} 2 {sleeves}.0 10000.0", b + 3)));
            outs.push(g.push(format!("cs_account 3 {} {e1} {e2} 2 {sleeves}.0 10000.0", b + 2)));
        }
        outs
    } else {
        let mut outs = vec![g.n - 1];
        for _ in 0..g.rng.below(3) {
            let o = g.any();
            outs.push(o);
        }
        outs
    };
    let version = match kind {
        Kind::Stressed | Kind::PanelStressed => 33,
        Kind::Account if g.stressed => 33,
        Kind::PanelResearch => 32,
        Kind::Scaling | Kind::PanelScaling => 31,
        Kind::TradeState | Kind::PanelTradeState => 30,
        Kind::Sizing | Kind::PanelSizing => 29,
        Kind::Account => 25,
        Kind::Management | Kind::PanelManagement => 22,
        Kind::CostSeries | Kind::PanelCostSeries => 23,
        Kind::PercentCosts | Kind::PanelPercentCosts => 21,
        Kind::Operators | Kind::PanelOperators => 20,
        Kind::EntryOrders | Kind::PanelEntryOrders => 19,
        Kind::Margin | Kind::PanelMargin => 16,
        Kind::Capacity | Kind::PanelCapacity => 15,
        Kind::Rolling | Kind::PanelRolling => 14,
        Kind::Timeframe | Kind::PanelTimeframe if g.fresh => 13,
        Kind::Timeframe | Kind::PanelTimeframe => 12,
        _ if g.ticked => 11,
        _ if g.two_exits => 10,
        Kind::PanelStrategy => 8,
        Kind::Portfolio => 9,
        _ => 7,
    };
    let mut text = format!("weir-ir {version}\nwriter weir-tests 0\nsignal random\n");
    for c in 0..n_values {
        let name = if strategy { ["open", "high", "low", "close"][c].to_string() } else { format!("x{c}") };
        text.push_str(&format!("input {c} {name} Price\n"));
    }
    text.push_str(&format!("input {n_values} {} Time time\n", if clock { TF_CLOCK } else { "t" }));
    for j in 0..outputs.len() {
        text.push_str(&format!("output {j} y{j} Ratio\n"));
    }
    text.push_str(&format!("inputs {}\n", n_values + 1));
    if panel {
        text.push_str("lanes 1\n");
    }
    for t in &g.tables {
        text.push_str(t);
        text.push('\n');
    }
    text.push_str(&format!("nodes {}\n", g.n));
    for l in &g.lines {
        text.push_str(l);
        text.push('\n');
    }
    let outs: Vec<String> = outputs.iter().map(usize::to_string).collect();
    text.push_str(&format!("outputs {} {}\n", outputs.len(), outs.join(" ")));
    text
}

/// `ticks` rows of inputs for a program, flattened row after row: timestamps
/// (input `is_time`) rise by 0 to 3 seconds, the rest are awkward values
/// (prices for OHLC-like programs). A timeframe's clock (`TF_CLOCK`) rises by
/// one to three bars, and now and then by hours or days.
pub fn random_rows(rng: &mut Rng, program: &weir_signals::Program, ticks: usize, t0: f64) -> Vec<f64> {
    let specs = program.inputs();
    let steps = Steps::of(program);
    let mut t = steps.first(t0);
    let mut v = Vec::with_capacity(ticks * specs.len());
    for _ in 0..ticks {
        t += steps.step(rng);
        for s in specs {
            v.push(if s.is_time() {
                t
            } else if s.unit() == "Price" && rng.below(2) == 0 {
                rng.price()
            } else {
                rng.value()
            });
        }
    }
    v
}

/// How a program's timestamps move on (`random_rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Steps {
    /// 0 to 3 seconds.
    Seconds,
    /// A generated program's timeframe clock (`TF_CLOCK`): one to three bars,
    /// and now and then up to 59 hours more.
    Clock,
    /// An IR 12 golden: whole hours (its bars are at most an hour long), now
    /// and then up to a day more, inside its calendars (2024 and 2025).
    Hours,
}

impl Steps {
    pub fn of(program: &weir_signals::Program) -> Steps {
        if has_clock(program) {
            Steps::Clock
        } else if program.ir_version() >= 12 {
            Steps::Hours
        } else {
            Steps::Seconds
        }
    }

    /// The first timestamp for a run asked to start at `t0` (1.7e15 or later):
    /// an IR 12 golden starts on 15 January 2024, and a later `t0` a little later.
    pub fn first(self, t0: f64) -> f64 {
        match self {
            Steps::Hours => GOLDEN_TF_T0 + (t0 - 1.7e15).max(0.0) / 4.0,
            Steps::Clock => t0.max((7 * DAY) as f64), // the generated tables start on 5 January 1970
            Steps::Seconds => t0,
        }
    }

    /// How far the next timestamp is from the last.
    pub fn step(self, rng: &mut Rng) -> f64 {
        match self {
            Steps::Seconds => (rng.below(4) * 1_000_000) as f64,
            Steps::Clock => {
                TF_BAR * (1 + rng.below(3)) as f64
                    + if rng.below(10) == 0 { (rng.below(60) as i64 * H) as f64 } else { 0.0 }
            }
            Steps::Hours => (H + if rng.below(50) == 0 { rng.below(24) as i64 * H } else { 0 }) as f64,
        }
    }
}

/// Whether a program's inputs include a timeframe's clock (`TF_CLOCK`).
pub fn has_clock(program: &weir_signals::Program) -> bool {
    program.inputs().iter().any(|s| s.name() == TF_CLOCK)
}

/// Every count-window kernel over a window of `n` ticks (LUC-107): `lag`,
/// `rsum`, `rmean`, `rvar`, `rstd`, `rmin`, `rmax`, `rcount`, `irsum`,
/// `rord` (median, quantile, rank), `rco`, `rmdev`, `rmom`, `rargext`,
/// `valuewhen` (`n - 1` occurrences back, at most its 65,535, on a condition
/// always true), and `ema` (no window
/// kept). A file may declare up to 999,999,999; loading one must not reserve
/// the window up front. Two inputs, `x` and `y`; one output per kernel.
pub fn long_windows(n: usize) -> String {
    let kernels = [
        "const 0 1 1.0".to_string(), // node 2: `valuewhen`'s condition, true on every tick, so its ring fills in n ticks
        format!("lag 1 0 1 {n}.0"),
        format!("rsum 1 0 1 {n}.0"),
        format!("rmean 1 0 1 {n}.0"),
        format!("rvar 1 0 1 {n}.0"),
        format!("rstd 1 0 1 {n}.0"),
        format!("rmin 1 0 1 {n}.0"),
        format!("rmax 1 0 1 {n}.0"),
        format!("rcount 1 0 1 {n}.0"),
        format!("ema 1 0 1 {n}.0"),
        format!("irsum 1 0 1 {n}.0"),
        format!("rord 1 0 7 0.0 {n}.0 0.0 0.0 0.0 1.0 0.0"),
        format!("rord 1 0 7 1.0 {n}.0 0.3 0.0 0.0 1.0 0.0"),
        format!("rord 1 0 7 2.0 {n}.0 0.0 0.0 0.0 1.0 1.0"),
        format!("rco 2 1 0 3 1.0 {n}.0 1.0"),
        format!("rco 2 1 0 3 2.0 {n}.0 0.0"),
        format!("rmdev 1 0 1 {n}.0"),
        format!("rmom 1 0 2 {n}.0 1.0"),
        format!("rargext 1 0 2 {n}.0 1.0"),
        format!("valuewhen 2 2 0 1 {}.0", (n - 1).min(65_535)),
    ];
    let mut text = "weir-ir 20\nwriter weir-tests 0\nsignal long_windows\ninput 0 x Ratio\ninput 1 y Ratio\n".to_string();
    for j in 0..kernels.len() {
        text.push_str(&format!("output {j} y{j} Ratio\n"));
    }
    text.push_str(&format!("inputs 2\nnodes {}\ninput 0 1 0.0\ninput 0 1 1.0\n", kernels.len() + 2));
    for k in &kernels {
        text.push_str(k);
        text.push('\n');
    }
    let outs: Vec<String> = (2..kernels.len() + 2).map(|i| i.to_string()).collect();
    text.push_str(&format!("outputs {} {}\n", kernels.len(), outs.join(" ")));
    text
}
