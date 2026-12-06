//! Shared by the integration tests: a dependency-free random number
//! generator, random input values (NaN, ±inf, ±0, subnormals, extremes), the
//! golden programs, and a generator of random valid programs covering every
//! op family: element-wise ops, windows, scans, time windows, fixed point,
//! the broker (plain and on a tick grid, with one exit slot or two), strategies,
//! `cs_*` ops and panel strategies (`cs_account`).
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
}

pub const KINDS: [Kind; 5] = [Kind::Signal, Kind::Strategy, Kind::Panel, Kind::PanelStrategy, Kind::Portfolio];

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
}

impl Gen<'_> {
    fn push(&mut self, line: String) -> usize {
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
        let r = self.rng.below(if self.panel { 100 } else { 90 });
        match r {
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
    /// exit slots ("reverse" with a market-on-close argument, design 0016).
    /// Returns its first node and its output count.
    fn broker(&mut self, args: &[usize]) -> (usize, usize) {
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

    fn nan_const(&mut self) -> usize {
        self.push("const 0 1 nan".into())
    }

    fn cs(&mut self) -> usize {
        let x = self.any();
        let by = if self.rng.below(3) == 0 { self.any() } else { self.nan_const() };
        let among = if self.rng.below(3) == 0 { self.any() } else { self.nan_const() };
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
}

/// A random valid program of `kind` (IR 7, IR 8 for a panel strategy, IR 9
/// for a portfolio, IR 10 with a broker that has two exit slots, IR 11 with a portfolio on a tick grid). Its inputs are numbered values, then a timestamp `t`; a
/// strategy's and a portfolio's are `open`, `high`, `low`, `close`, then `t`.
pub fn random_program(rng: &mut Rng, kind: Kind) -> String {
    let strategy = matches!(kind, Kind::Strategy | Kind::PanelStrategy | Kind::Portfolio);
    let panel = matches!(kind, Kind::Panel | Kind::PanelStrategy | Kind::Portfolio);
    let n_values = if strategy { 4 } else { 1 + rng.below(3) };
    let mut g = Gen { rng, lines: Vec::new(), n: 0, time_node: n_values, panel, two_exits: false, ticked: false };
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
        // entries and exits from what came before, then the broker on OHLC
        let entry = g.any();
        let exit = g.any();
        let mut args = vec![0, 1, 2, 3, entry, exit];
        args.extend((0..5).map(|_| g.any()));
        let (b, n_out) = g.broker(&args);
        let mut outs: Vec<usize> = (b..b + n_out).collect();
        if kind == Kind::PanelStrategy {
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
    text.push_str(&format!("input {n_values} t Time time\n"));
    for j in 0..outputs.len() {
        text.push_str(&format!("output {j} y{j} Ratio\n"));
    }
    text.push_str(&format!("inputs {}\n", n_values + 1));
    if panel {
        text.push_str("lanes 1\n");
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
/// (prices for OHLC-like programs).
pub fn random_rows(rng: &mut Rng, program: &weir_signals::Program, ticks: usize, t0: f64) -> Vec<f64> {
    let specs = program.inputs();
    let mut t = t0;
    let mut v = Vec::with_capacity(ticks * specs.len());
    for _ in 0..ticks {
        t += (rng.below(4) * 1_000_000) as f64;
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
