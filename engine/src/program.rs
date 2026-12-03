//! IR parsing and the two schedules: `batch` (column at a time, for
//! backtests) and `Stream` (row at a time, for live trading).

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;

use crate::broker::{self, Broker};
use crate::kernels::{binary, select, unary, BarsSince, BinOp, CumExt, CumSum, Ema, ExpStats, FFill, Fixed, IntRollSum,
                     Lag, Overflow, RollCount, RollExt, RollSum, RollVar, Stateful, TickScale, TimeEma, TimeExt,
                     TimeSum, TimeVar, Timed, UnOp, NAN};

/// Deepest allowed nesting of `scan` bodies (guards the recursive parser).
const MAX_DEPTH: usize = 32;

#[derive(Clone, Debug)]
pub enum Op {
    Input(usize),
    Const(f64),
    Un(UnOp, usize),
    Bin(BinOp, usize, usize),
    Where(usize, usize, usize),
    St(Stateful, usize),
    Fixed(Box<Fixed>, usize, Option<usize>),
    /// A time window (#3): the value, then the timestamp it was observed at.
    Tw(Timed, usize, usize),
    /// Recursive state; writes its k outputs to its own slot and the k-1 `Slot`s after it.
    Scan(Box<Scan>),
    /// Output j of the multi-output node at index `i - j`; written by that node.
    Slot(usize),
    /// The order layer's broker (#14): 12 outputs, like a scan.
    Broker(Box<Broker>),
}

impl Op {
    /// Values produced per tick. A node with k > 1 is followed by k-1 `Slot`s.
    fn n_outputs(&self) -> usize {
        match self {
            Op::Scan(s) => s.k,
            Op::Broker(_) => broker::N_OUT,
            _ => 1,
        }
    }
}

/// Recursive state: a nested program (the body) run once per tick on
/// `[previous state..., captures...]`, whose outputs become the new state.
/// If any capture is NaN the outputs are NaN and the state is kept (like `Ema`).
/// Mirrors `Scan` in `python/weir/engine_py.py`.
#[derive(Clone, Debug)]
pub struct Scan {
    caps: Vec<usize>,
    k: usize,
    state: Vec<f64>,
    out: Vec<f64>,
    buf: Vec<f64>,
    ops: Vec<Op>,
    vals: Vec<f64>,
    yields: Vec<usize>,
}

impl Scan {
    /// One tick. The caller has written the captures into `buf[k..]`.
    #[inline]
    fn tick(&mut self, overflow: &mut Overflow, row: usize) {
        let k = self.k;
        if self.buf[k..].iter().any(|v| v.is_nan()) {
            self.out.fill(NAN);
            return;
        }
        self.buf[..k].copy_from_slice(&self.state);
        run_row(&mut self.ops, &mut self.vals, &self.buf, overflow, row);
        for (s, &y) in self.state.iter_mut().zip(&self.yields) {
            *s = self.vals[y];
        }
        self.out.copy_from_slice(&self.state);
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    pub n_inputs: usize,
    pub ops: Vec<Op>,
    /// One node index per signal output.
    pub outputs: Vec<usize>,
    last_use: Vec<usize>,
}

fn window(params: &[f64], line: usize) -> Result<usize, String> {
    let p = *params.first().ok_or(format!("line {line}: missing window parameter"))?;
    if !(p >= 1.0 && p.fract() == 0.0 && p < 1e9) {
        return Err(format!("line {line}: invalid window {p}"));
    }
    Ok(p as usize)
}

/// A time window or half-life in microseconds: a whole number, at least 1 us,
/// small enough that `t - w` is exact.
fn duration(params: &[f64], line: usize) -> Result<f64, String> {
    let p = *params.first().ok_or(format!("line {line}: missing duration parameter"))?;
    if !(p >= 1.0 && p.fract() == 0.0 && p < 9_007_199_254_740_992.0) {
        return Err(format!("line {line}: invalid duration {p} (whole microseconds, at least 1)"));
    }
    Ok(p)
}

type Lines<'a> = dyn Iterator<Item = (usize, &'a str)> + 'a;

fn parse_usize(tok: Option<&str>, what: &str, ln: usize) -> Result<usize, String> {
    tok.ok_or(format!("line {ln}: missing {what}"))?.parse().map_err(|_| format!("line {ln}: bad {what}"))
}

/// Parse node lines until `end` ("output"/"outputs" at top level, "yield" in
/// a scan body). Returns the ops and the indices listed on the end line.
fn parse_ops(lines: &mut Lines, n_inputs: usize, end: &str, depth: usize) -> Result<(Vec<Op>, Vec<usize>), String> {
    if depth > MAX_DEPTH {
        return Err(format!("scan bodies nested more than {MAX_DEPTH} deep"));
    }
    let mut ops: Vec<Op> = Vec::new();
    loop {
        let (ln, line) = lines.next().ok_or(format!("IR ended before `{end}`"))?;
        let ln = ln + 1;
        let mut tok = line.split_whitespace();
        let head = tok.next().unwrap();
        if head == end || (end == "output" && head == "outputs") {
            let count = if head == "output" { 1 } else { parse_usize(tok.next(), "output count", ln)? };
            if count == 0 {
                return Err(format!("line {ln}: `{head}` needs at least one index"));
            }
            let mut idx = Vec::with_capacity(count);
            for _ in 0..count {
                let i = parse_usize(tok.next(), "index", ln)?;
                if i >= ops.len() {
                    return Err(format!("line {ln}: `{end}` index %{i} out of range"));
                }
                idx.push(i);
            }
            check_slots(&ops)?;
            return Ok((ops, idx));
        }
        let nargs = parse_usize(tok.next(), "arg count", ln)?;
        let mut args = Vec::with_capacity(nargs);
        for _ in 0..nargs {
            let a = parse_usize(tok.next(), "arg", ln)?;
            if a >= ops.len() {
                return Err(format!("line {ln}: argument %{a} is not defined before use"));
            }
            args.push(a);
        }
        let np = parse_usize(tok.next(), "param count", ln)?;
        let tokens = (0..np).map(|_| tok.next().ok_or_else(|| format!("line {ln}: missing param")));
        if matches!(head, "iadd" | "isub" | "imul" | "icumsum" | "irsum" | "t2p" | "p2t") {
            let tokens = tokens.collect::<Result<Vec<_>, _>>()?;
            ops.push(make_fixed(head, &args, &tokens, ln)?);
            continue;
        }
        if head == "broker" && np == broker::N_PARAMS + 2 {
            let tokens = tokens.collect::<Result<Vec<_>, _>>()?;
            let (params, tick) = tokens.split_at(broker::N_PARAMS);
            let params = params.iter().map(|p| p.parse().map_err(|_| format!("line {ln}: bad param")))
                .collect::<Result<Vec<f64>, _>>()?;
            let scale = if tick == ["0", "0"] { None } else {
                Some(TickScale::new(tick_ratio("broker", tick[0], tick[1], ln)?))
            };
            let b = Broker::with_ticks(&args, &params, scale).map_err(|e| format!("line {ln}: {e}"))?;
            ops.push(Op::Broker(Box::new(b)));
            continue;
        }
        let params: Vec<f64> = tokens.map(|p| p?.parse().map_err(|_| format!("line {ln}: bad param")))
            .collect::<Result<_, _>>()?;
        let op = match head {
            "scan" => {
                let k = params.len();
                if k == 0 {
                    return Err(format!("line {ln}: `scan` needs at least one initial value"));
                }
                match lines.next() {
                    Some((_, l)) if l.trim() == "{" => {}
                    _ => return Err(format!("line {ln}: `scan` must be followed by `{{`")),
                }
                let n_body = k + args.len();
                let (body, yields) = parse_ops(lines, n_body, "yield", depth + 1)?;
                if yields.len() != k {
                    return Err(format!("line {ln}: scan has {k} state variables but its body yields {}", yields.len()));
                }
                match lines.next() {
                    Some((_, l)) if l.trim() == "}" => {}
                    _ => return Err(format!("line {ln}: scan body must end with `}}`")),
                }
                Op::Scan(Box::new(Scan {
                    caps: args,
                    k,
                    state: params.clone(),
                    out: vec![NAN; k],
                    buf: vec![NAN; n_body],
                    vals: vec![NAN; body.len()],
                    ops: body,
                    yields,
                }))
            }
            "slot" => {
                if args.len() != 1 || params.len() != 1 {
                    return Err(format!("line {ln}: `slot` takes 1 arg and 1 param"));
                }
                Op::Slot(args[0])
            }
            other => make(other, &args, &params, ln)?,
        };
        if let Op::Input(c) = op {
            if c >= n_inputs {
                return Err(format!("line {ln}: input column {c} out of range"));
            }
        }
        ops.push(op);
    }
}

fn tick_int(op: &str, s: &str, ln: usize) -> Result<BigInt, String> {
    s.parse().map_err(|_| format!("line {ln}: `{op}` needs integer parameters"))
}

fn tick_ratio(op: &str, p: &str, q: &str, ln: usize) -> Result<BigRational, String> {
    let (p, q) = (tick_int(op, p, ln)?, tick_int(op, q, ln)?);
    if !p.is_positive() || !q.is_positive() {
        return Err(format!("line {ln}: `{op}` needs positive tick components"));
    }
    Ok(BigRational::new_raw(p, q))
}

fn make_fixed(op: &str, args: &[usize], params: &[&str], ln: usize) -> Result<Op, String> {
    let ratio = |p, q| tick_ratio(op, p, q, ln);
    let kernel = match (op, args.len(), params) {
        ("iadd", 2, []) => Fixed::Add,
        ("isub", 2, []) => Fixed::Sub,
        ("imul", 1, [factor]) => Fixed::multiplier(tick_int(op, factor, ln)?),
        ("icumsum", 1, []) => Fixed::CumSum(0),
        ("irsum", 1, [n]) => {
            let n = n.parse().map_err(|_| format!("line {ln}: invalid window {n}"))?;
            Fixed::RollSum(IntRollSum::new(window(&[n], ln)?))
        }
        ("t2p", 1, [p, q]) => Fixed::TickToPrice(TickScale::new(ratio(p, q)?)),
        ("p2t", 1, [p, q, "0"]) => Fixed::PriceToTick(TickScale::new(ratio(p, q)?)),
        ("p2t", 1, [p, q, "0", sp, sq]) => Fixed::Retick(TickScale::new(ratio(sp, sq)? / ratio(p, q)?)),
        _ => return Err(format!("line {ln}: invalid arguments or parameters for `{op}`")),
    };
    Ok(Op::Fixed(Box::new(kernel), args[0], args.get(1).copied()))
}

/// Every node with k outputs must be followed by exactly k-1 slots that
/// point back at it (the engine writes all k as one block).
fn check_slots(ops: &[Op]) -> Result<(), String> {
    for (i, op) in ops.iter().enumerate() {
        if let Op::Slot(src) = op {
            let ok = matches!(ops.get(*src), Some(m) if i > *src && i - *src < m.n_outputs());
            if !ok {
                return Err(format!("slot %{i} does not follow its multi-output node %{src}"));
            }
        }
        for j in 1..op.n_outputs() {
            match ops.get(i + j) {
                Some(Op::Slot(src)) if *src == i => {}
                _ => return Err(format!("node %{i} has {} outputs, so it must be followed by {} slot nodes",
                                        op.n_outputs(), op.n_outputs() - 1)),
            }
        }
    }
    Ok(())
}

fn make(op: &str, a: &[usize], p: &[f64], ln: usize) -> Result<Op, String> {
    let need = |k: usize| -> Result<(), String> {
        if a.len() != k {
            Err(format!("line {ln}: `{op}` takes {k} args, got {}", a.len()))
        } else {
            Ok(())
        }
    };
    let un = |u: UnOp| -> Result<Op, String> {
        need(1)?;
        Ok(Op::Un(u, a[0]))
    };
    let bin = |b: BinOp| -> Result<Op, String> {
        need(2)?;
        Ok(Op::Bin(b, a[0], a[1]))
    };
    let tw = |k: Timed| -> Result<Op, String> {
        need(2)?;
        Ok(Op::Tw(k, a[0], a[1]))
    };
    let st = |s: Stateful| -> Result<Op, String> {
        need(1)?;
        Ok(Op::St(s, a[0]))
    };
    Ok(match op {
        "input" => Op::Input(window(&[p.first().copied().unwrap_or(-1.0) + 1.0], ln)? - 1),
        "const" => Op::Const(*p.first().ok_or(format!("line {ln}: const needs a value"))?),
        "neg" => un(UnOp::Neg)?,
        "abs" => un(UnOp::Abs)?,
        "sign" => un(UnOp::Sign)?,
        "log" => un(UnOp::Log)?,
        "exp" => un(UnOp::Exp)?,
        "sqrt" => un(UnOp::Sqrt)?,
        "not" => un(UnOp::Not)?,
        "isnan" => un(UnOp::IsNan)?,
        "pow" => un(UnOp::Pow(*p.first().ok_or(format!("line {ln}: pow needs an exponent"))?))?,
        "add" => bin(BinOp::Add)?,
        "sub" => bin(BinOp::Sub)?,
        "mul" => bin(BinOp::Mul)?,
        "div" => bin(BinOp::Div)?,
        "min2" => bin(BinOp::Min2)?,
        "max2" => bin(BinOp::Max2)?,
        "gt" => bin(BinOp::Gt)?,
        "ge" => bin(BinOp::Ge)?,
        "lt" => bin(BinOp::Lt)?,
        "le" => bin(BinOp::Le)?,
        "eq" => bin(BinOp::Eq)?,
        "ne" => bin(BinOp::Ne)?,
        "and" => bin(BinOp::And)?,
        "or" => bin(BinOp::Or)?,
        "where" => {
            need(3)?;
            Op::Where(a[0], a[1], a[2])
        }
        "lag" => st(Stateful::Lag(Lag::new(window(p, ln)?)))?,
        "rsum" => st(Stateful::RollSum(RollSum::new(window(p, ln)?, false)))?,
        "rmean" => st(Stateful::RollSum(RollSum::new(window(p, ln)?, true)))?,
        "rvar" | "rstd" => {
            let n = window(p, ln)?;
            if n < 2 {
                return Err(format!("line {ln}: `{op}` needs a window of at least 2"));
            }
            st(Stateful::RollVar(RollVar::new(n, op == "rstd")))?
        }
        "rmin" => st(Stateful::RollExt(RollExt::new(window(p, ln)?, false)))?,
        "rmax" => st(Stateful::RollExt(RollExt::new(window(p, ln)?, true)))?,
        "ema" => st(Stateful::Ema(Ema::new(window(p, ln)? as f64)))?,
        "cumsum" => st(Stateful::CumSum(CumSum::default()))?,
        "cummax" => st(Stateful::CumExt(CumExt::new(true)))?,
        "cummin" => st(Stateful::CumExt(CumExt::new(false)))?,
        "expmean" => st(Stateful::ExpStats(ExpStats::new(false)))?,
        "expstd" => st(Stateful::ExpStats(ExpStats::new(true)))?,
        "ffill" => st(Stateful::FFill(FFill::new()))?,
        "barssince" => st(Stateful::BarsSince(BarsSince::new()))?,
        "rcount" => st(Stateful::RollCount(RollCount::new(window(p, ln)?)))?,
        "trsum" => tw(Timed::Sum(TimeSum::new(duration(p, ln)?, false)))?,
        "trmean" => tw(Timed::Sum(TimeSum::new(duration(p, ln)?, true)))?,
        "trvar" => tw(Timed::Var(TimeVar::new(duration(p, ln)?, false)))?,
        "trstd" => tw(Timed::Var(TimeVar::new(duration(p, ln)?, true)))?,
        "trmin" => tw(Timed::Ext(TimeExt::new(duration(p, ln)?, false)))?,
        "trmax" => tw(Timed::Ext(TimeExt::new(duration(p, ln)?, true)))?,
        "tema" => tw(Timed::Ema(TimeEma::new(duration(p, ln)?)))?,
        "broker" => Op::Broker(Box::new(Broker::new(a, p).map_err(|e| format!("line {ln}: {e}"))?)),
        other => return Err(format!("line {ln}: unknown op `{other}`")),
    })
}

impl Program {
    /// Parse the text IR produced by `weir.compiler.IR.to_text`.
    pub fn parse(text: &str) -> Result<Program, String> {
        let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
        let header = lines.next().ok_or("empty IR")?.1;
        // Each version only adds ops (2: scans, 3: time windows, 4: conditions, 5: fixed point),
        // so all parse the same way
        if !matches!(header.trim(), "weir-ir 1" | "weir-ir 2" | "weir-ir 3" | "weir-ir 4" | "weir-ir 5") {
            return Err(format!("unsupported IR header {header:?}"));
        }
        let (_, inputs_line) = lines.next().ok_or("IR has no `inputs` line")?;
        let mut tok = inputs_line.split_whitespace();
        if tok.next() != Some("inputs") {
            return Err("IR has no `inputs` line".into());
        }
        let n_inputs = parse_usize(tok.next(), "input count", 2)?;
        match lines.next() {
            Some((_, l)) if l.split_whitespace().next() == Some("nodes") => {}
            _ => return Err("IR has no `nodes` line".into()),
        }
        let (ops, outputs) = parse_ops(&mut lines, n_inputs, "output", 0)?;
        let mut last_use = vec![0usize; ops.len()];
        for (i, op) in ops.iter().enumerate() {
            for a in args_of(op) {
                last_use[a] = i;
            }
        }
        for &o in &outputs {
            last_use[o] = usize::MAX;
        }
        Ok(Program { n_inputs, ops, outputs, last_use })
    }

    /// Column schedule. Each node runs over its whole input column in a tight
    /// loop; columns are freed as soon as their last consumer has run.
    /// `out` holds the outputs one after another: `out[j * t + i]` is output j at tick i.
    pub fn batch(&self, inputs: &[&[f64]], t: usize, out: &mut [f64]) -> Result<(), String> {
        self.batch_with_overflow(inputs, t, out).map(|_| ())
    }

    /// Column schedule with per-run fixed-point overflow metadata.
    pub fn batch_with_overflow(&self, inputs: &[&[f64]], t: usize, out: &mut [f64]) -> Result<Overflow, String> {
        if inputs.len() != self.n_inputs {
            return Err(format!("expected {} input columns, got {}", self.n_inputs, inputs.len()));
        }
        if out.len() != t * self.outputs.len() {
            return Err(format!("output buffer must hold {} x {t} values", self.outputs.len()));
        }
        if inputs.iter().any(|c| c.len() != t) {
            return Err("input columns must all have the same length".into());
        }
        let mut ops = self.ops.clone(); // fresh kernel state for this run
        let mut overflow = Overflow::default();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); ops.len()];
        // `i` indexes three parallel vectors and splits `cols` at itself, so a range loop is clearest
        #[allow(clippy::needless_range_loop)]
        for i in 0..ops.len() {
            let (done, rest) = cols.split_at_mut(i);
            let col = |j: usize| -> &[f64] {
                match &self.ops[j] {
                    Op::Input(c) => inputs[*c],
                    _ => &done[j],
                }
            };
            match &mut ops[i] {
                Op::Input(_) => {
                    rest[0] = Vec::new();
                    continue;
                }
                Op::Slot(_) => continue, // filled in by its multi-output node
                Op::Broker(b) => {
                    // stateful across bars: stepped row by row through the same `step` live uses
                    let args: Vec<&[f64]> = b.args.iter().map(|&c| col(c)).collect();
                    let mut outs: Vec<Vec<f64>> = (0..broker::N_OUT).map(|_| vec![0.0f64; t]).collect();
                    let mut row = [0.0f64; broker::N_ARGS];
                    for ti in 0..t {
                        for (r, c) in row.iter_mut().zip(&args) {
                            *r = c[ti];
                        }
                        b.step_with_overflow(&row, &mut overflow, ti);
                        for (o, &y) in outs.iter_mut().zip(&b.out) {
                            o[ti] = y;
                        }
                    }
                    for (j, o) in outs.into_iter().enumerate() {
                        rest[j] = o;
                    }
                }
                Op::Scan(sc) => {
                    // A recurrence cannot run column-wise: step it row by row,
                    // through the very same `tick` that live trading uses.
                    let k = sc.k;
                    let caps: Vec<&[f64]> = sc.caps.iter().map(|&c| col(c)).collect();
                    let mut outs: Vec<Vec<f64>> = (0..k).map(|_| vec![0.0f64; t]).collect();
                    for ti in 0..t {
                        for (m, c) in caps.iter().enumerate() {
                            sc.buf[k + m] = c[ti];
                        }
                        sc.tick(&mut overflow, ti);
                        for (o, &y) in outs.iter_mut().zip(&sc.out) {
                            o[ti] = y;
                        }
                    }
                    for (j, o) in outs.into_iter().enumerate() {
                        rest[j] = o;
                    }
                }
                op => {
                    let mut v = vec![0.0f64; t];
                    match op {
                        Op::Input(_) | Op::Slot(_) | Op::Scan(_) | Op::Broker(_) => unreachable!(),
                        Op::Const(c) => v.fill(*c),
                        Op::Un(u, a) => {
                            let (u, xs) = (*u, col(*a));
                            macro_rules! map1 {
                                ($($var:ident),*) => {
                                    match u {
                                        $(UnOp::$var => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::$var, x) },)*
                                        UnOp::Pow(k) => for (o, &x) in v.iter_mut().zip(xs) { *o = unary(UnOp::Pow(k), x) },
                                    }
                                };
                            }
                            map1!(Neg, Abs, Sign, Log, Exp, Sqrt, Not, IsNan);
                        }
                        Op::Bin(bo, a, b2) => {
                            let (bo, xs, ys) = (*bo, col(*a), col(*b2));
                            macro_rules! map2 {
                                ($($var:ident),*) => {
                                    match bo {
                                        $(BinOp::$var => for ((o, &x), &y) in v.iter_mut().zip(xs).zip(ys) { *o = binary(BinOp::$var, x, y) },)*
                                    }
                                };
                            }
                            map2!(Add, Sub, Mul, Div, Min2, Max2, Gt, Ge, Lt, Le, Eq, Ne, And, Or);
                        }
                        Op::Where(c, a, b2) => {
                            let (cs, xs, ys) = (col(*c), col(*a), col(*b2));
                            for (((o, &c), &x), &y) in v.iter_mut().zip(cs).zip(xs).zip(ys) {
                                *o = select(c, x, y);
                            }
                        }
                        Op::St(k, a) => {
                            let xs = col(*a);
                            k.run(xs, &mut v);
                        }
                        Op::Fixed(k, a, b) => {
                            let xs = col(*a);
                            let ys = b.map(col);
                            for (row, (o, &x)) in v.iter_mut().zip(xs).enumerate() {
                                *o = k.step(x, ys.map_or(NAN, |c| c[row]), &mut overflow, row);
                            }
                        }
                        Op::Tw(k, a, ts) => {
                            let (xs, ts) = (col(*a), col(*ts));
                            k.run(xs, ts, &mut v);
                        }
                    }
                    rest[0] = v;
                }
            }
            // free columns whose last consumer was this node
            for a in args_of(&self.ops[i]) {
                if self.last_use[a] == i {
                    cols[a] = Vec::new();
                }
            }
        }
        for (dst, &o) in out.chunks_mut(t.max(1)).zip(&self.outputs) {
            match &self.ops[o] {
                Op::Input(c) => dst.copy_from_slice(inputs[*c]),
                _ => dst.copy_from_slice(&cols[o]),
            }
        }
        Ok(overflow)
    }

    pub fn stream(&self) -> Stream {
        Stream {
            ops: self.ops.clone(),
            vals: vec![NAN; self.ops.len()],
            first: self.outputs[0],
            outputs: self.outputs.clone(),
            n_inputs: self.n_inputs,
            overflow: Overflow::default(),
        }
    }
}

fn args_of(op: &Op) -> Vec<usize> {
    match op {
        Op::Input(_) | Op::Const(_) => vec![],
        Op::Un(_, a) | Op::St(_, a) | Op::Slot(a) => vec![*a],
        Op::Fixed(_, a, b) => std::iter::once(*a).chain(*b).collect(),
        Op::Bin(_, a, b) | Op::Tw(_, a, b) => vec![*a, *b],
        Op::Where(c, a, b) => vec![*c, *a, *b],
        Op::Scan(s) => s.caps.clone(),
        Op::Broker(b) => b.args.to_vec(),
    }
}

/// One tick of the row schedule over `ops`, shared by `Stream` and scan bodies.
#[inline]
fn run_row(ops: &mut [Op], vals: &mut [f64], inputs: &[f64], overflow: &mut Overflow, row: usize) {
    for i in 0..ops.len() {
        let y = match &mut ops[i] {
            Op::Input(c) => inputs[*c],
            Op::Const(c) => *c,
            Op::Un(u, a) => unary(*u, vals[*a]),
            Op::Bin(b, x, y) => binary(*b, vals[*x], vals[*y]),
            Op::Where(c, x, y) => select(vals[*c], vals[*x], vals[*y]),
            Op::St(k, a) => k.step(vals[*a]),
            Op::Fixed(k, a, b) => k.step(vals[*a], b.map_or(NAN, |i| vals[i]), overflow, row),
            Op::Tw(k, a, t) => k.step(vals[*a], vals[*t]),
            Op::Scan(sc) => {
                let sc: &mut Scan = sc;
                for (m, &c) in sc.caps.iter().enumerate() {
                    sc.buf[sc.k + m] = vals[c];
                }
                sc.tick(overflow, row);
                vals[i + 1..i + sc.k].copy_from_slice(&sc.out[1..]);
                sc.out[0]
            }
            Op::Broker(b) => {
                let b: &mut Broker = b;
                let mut args = [0.0f64; broker::N_ARGS];
                for (r, &c) in args.iter_mut().zip(&b.args) {
                    *r = vals[c];
                }
                b.step_with_overflow(&args, overflow, row);
                vals[i + 1..i + broker::N_OUT].copy_from_slice(&b.out[1..]);
                b.out[0]
            }
            Op::Slot(_) => vals[i],
        };
        vals[i] = y;
    }
}

/// Row schedule: one call per tick, O(1) work in the length of the history.
#[derive(Clone, Debug)]
pub struct Stream {
    ops: Vec<Op>,
    vals: Vec<f64>,
    first: usize, // outputs[0], read on every tick of a single-output signal
    pub outputs: Vec<usize>,
    pub n_inputs: usize,
    overflow: Overflow,
}

impl Stream {
    /// One tick; returns the first output (the only one for most signals).
    #[inline]
    pub fn update(&mut self, inputs: &[f64]) -> f64 {
        run_row(&mut self.ops, &mut self.vals, inputs, &mut self.overflow, 0);
        self.vals[self.first]
    }

    /// One tick; writes every output into `out` (which holds one value per output).
    #[inline]
    pub fn update_into(&mut self, inputs: &[f64], out: &mut [f64]) {
        run_row(&mut self.ops, &mut self.vals, inputs, &mut self.overflow, 0);
        for (o, &i) in out.iter_mut().zip(&self.outputs) {
            *o = self.vals[i];
        }
    }

    /// Number of fixed-point overflows since the stream was created.
    pub fn overflowed(&self) -> u64 {
        self.overflow.count
    }
}

#[cfg(test)]
mod tests {
    use super::Program;

    #[test]
    fn fixed_point_ir_checks_arity_and_parameters() {
        let ir = |op: &str| format!("weir-ir 5\ninputs 1\nnodes 2\ninput 0 1 0.0\n{op}\noutput 1\n");
        for op in ["iadd 1 0 0", "imul 1 0 1 1.5", "irsum 1 0 1 0", "t2p 1 0 2 1 0",
                   "p2t 1 0 3 -1 100 0", "p2t 1 0 3 1 100 1", "p2t 1 0 4 1 100 0 1"] {
            assert!(Program::parse(&ir(op)).is_err(), "{op}");
        }
    }
}
