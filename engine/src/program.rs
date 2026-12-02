//! IR parsing and the two schedules: `batch` (column at a time, for
//! backtests) and `Stream` (row at a time, for live trading).

use crate::kernels::{binary, select, unary, BinOp, CumExt, CumSum, Ema, ExpStats, FFill, Lag, RollExt, RollSum,
                     RollVar, Stateful, UnOp, NAN};

#[derive(Clone, Debug)]
pub enum Op {
    Input(usize),
    Const(f64),
    Un(UnOp, usize),
    Bin(BinOp, usize, usize),
    Where(usize, usize, usize),
    St(Stateful, usize),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub n_inputs: usize,
    pub ops: Vec<Op>,
    pub output: usize,
    last_use: Vec<usize>,
}

fn window(params: &[f64], line: usize) -> Result<usize, String> {
    let p = *params.first().ok_or(format!("line {line}: missing window parameter"))?;
    if !(p >= 1.0 && p.fract() == 0.0 && p < 1e9) {
        return Err(format!("line {line}: invalid window {p}"));
    }
    Ok(p as usize)
}

impl Program {
    /// Parse the text IR produced by `weir.compiler.IR.to_text`.
    pub fn parse(text: &str) -> Result<Program, String> {
        let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
        let header = lines.next().ok_or("empty IR")?.1;
        if header.trim() != "weir-ir 1" {
            return Err(format!("unsupported IR header {header:?}"));
        }
        let mut n_inputs = None;
        let mut ops: Vec<Op> = Vec::new();
        let mut output = None;
        for (ln, line) in lines {
            let ln = ln + 1;
            let mut tok = line.split_whitespace();
            let head = tok.next().unwrap();
            match head {
                "inputs" => {
                    n_inputs = Some(tok.next().ok_or("inputs: missing count")?.parse::<usize>().map_err(|e| e.to_string())?)
                }
                "nodes" => {}
                "output" => output = Some(tok.next().ok_or("output: missing index")?.parse::<usize>().map_err(|e| e.to_string())?),
                op => {
                    let nargs: usize = tok.next().ok_or(format!("line {ln}: missing arg count"))?.parse().map_err(|_| format!("line {ln}: bad arg count"))?;
                    let mut args = Vec::with_capacity(nargs);
                    for _ in 0..nargs {
                        let a: usize = tok.next().ok_or(format!("line {ln}: missing arg"))?.parse().map_err(|_| format!("line {ln}: bad arg"))?;
                        if a >= ops.len() {
                            return Err(format!("line {ln}: argument %{a} is not defined before use"));
                        }
                        args.push(a);
                    }
                    let np: usize = tok.next().ok_or(format!("line {ln}: missing param count"))?.parse().map_err(|_| format!("line {ln}: bad param count"))?;
                    let mut params = Vec::with_capacity(np);
                    for _ in 0..np {
                        let p: f64 = tok.next().ok_or(format!("line {ln}: missing param"))?.parse().map_err(|_| format!("line {ln}: bad param"))?;
                        params.push(p);
                    }
                    ops.push(Self::make(op, &args, &params, ln)?);
                }
            }
        }
        let n_inputs = n_inputs.ok_or("IR has no `inputs` line")?;
        let output = output.ok_or("IR has no `output` line")?;
        if output >= ops.len() {
            return Err("output index out of range".into());
        }
        for op in &ops {
            if let Op::Input(c) = op {
                if *c >= n_inputs {
                    return Err(format!("input column {c} out of range"));
                }
            }
        }
        let mut last_use = vec![0usize; ops.len()];
        for (i, op) in ops.iter().enumerate() {
            for a in args_of(op) {
                last_use[a] = i;
            }
        }
        last_use[output] = usize::MAX;
        Ok(Program { n_inputs, ops, output, last_use })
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
            other => return Err(format!("line {ln}: unknown op `{other}`")),
        })
    }

    /// Column schedule. Each node runs over its whole input column in a tight
    /// loop; columns are freed as soon as their last consumer has run.
    pub fn batch(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<(), String> {
        if inputs.len() != self.n_inputs {
            return Err(format!("expected {} input columns, got {}", self.n_inputs, inputs.len()));
        }
        let t = out.len();
        if inputs.iter().any(|c| c.len() != t) {
            return Err("input columns must all have the output's length".into());
        }
        let mut ops = self.ops.clone(); // fresh kernel state for this run
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); ops.len()];
        for i in 0..ops.len() {
            let (done, rest) = cols.split_at_mut(i);
            let col = |j: usize| -> &[f64] {
                match &self.ops[j] {
                    Op::Input(c) => inputs[*c],
                    _ => &done[j],
                }
            };
            let mut v = match &ops[i] {
                Op::Input(_) => {
                    rest[0] = Vec::new();
                    continue;
                }
                _ => vec![0.0f64; t],
            };
            match &mut ops[i] {
                Op::Input(_) => unreachable!(),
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
            }
            rest[0] = v;
            // free columns whose last consumer was this node
            for a in args_of(&self.ops[i]) {
                if self.last_use[a] == i {
                    cols[a] = Vec::new();
                }
            }
        }
        match &self.ops[self.output] {
            Op::Input(c) => out.copy_from_slice(inputs[*c]),
            _ => out.copy_from_slice(&cols[self.output]),
        }
        Ok(())
    }

    pub fn stream(&self) -> Stream {
        Stream { ops: self.ops.clone(), vals: vec![NAN; self.ops.len()], output: self.output, n_inputs: self.n_inputs }
    }
}

fn args_of(op: &Op) -> Vec<usize> {
    match op {
        Op::Input(_) | Op::Const(_) => vec![],
        Op::Un(_, a) | Op::St(_, a) => vec![*a],
        Op::Bin(_, a, b) => vec![*a, *b],
        Op::Where(c, a, b) => vec![*c, *a, *b],
    }
}

/// Row schedule: one call per tick, O(1) work and no allocation.
#[derive(Clone, Debug)]
pub struct Stream {
    ops: Vec<Op>,
    vals: Vec<f64>,
    output: usize,
    pub n_inputs: usize,
}

impl Stream {
    #[inline]
    pub fn update(&mut self, inputs: &[f64]) -> f64 {
        let vals = &mut self.vals;
        for (i, op) in self.ops.iter_mut().enumerate() {
            let y = match op {
                Op::Input(c) => inputs[*c],
                Op::Const(c) => *c,
                Op::Un(u, a) => unary(*u, vals[*a]),
                Op::Bin(b, x, y) => binary(*b, vals[*x], vals[*y]),
                Op::Where(c, x, y) => select(vals[*c], vals[*x], vals[*y]),
                Op::St(k, a) => k.step(vals[*a]),
            };
            vals[i] = y;
        }
        vals[self.output]
    }
}
