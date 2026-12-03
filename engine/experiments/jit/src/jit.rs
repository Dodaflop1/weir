//! Lowering Weir IR to Cranelift.
//!
//! One body emitter, two wrappers:
//! - `tick(fstate, kern, inputs, out)`: one row (the live path);
//! - `batch(fstate, kern, cols, t, outs)`: a loop over rows whose body is the
//!   same emitted code (the backtest path).
//!
//! Every intermediate is an SSA value (a register). Scalar kernel state (EMA,
//! lag 1, scan state) lives in frontend `Variable`s: loaded from `fstate` on
//! entry, carried in registers across the loop, stored back on exit. The
//! rolling-window kernels keep their ring buffers in the existing Rust structs
//! and are called through `extern "C"` shims (`kern[j]` is the struct pointer).
//!
//! Floating-point operations are emitted one for one, in the interpreter's
//! order; Cranelift neither reassociates nor contracts to FMA unless asked.

use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlagsData, Signature, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use weir_engine::kernels::{RollExt, RollSum, RollVar};

use crate::ir::{Ir, Node};

// ------------------------------------------------------------------ shims

extern "C" fn rollsum_step(k: *mut RollSum, x: f64) -> f64 {
    unsafe { (*k).step(x) }
}
extern "C" fn rollvar_step(k: *mut RollVar, x: f64) -> f64 {
    unsafe { (*k).step(x) }
}
extern "C" fn rollext_step(k: *mut RollExt, x: f64) -> f64 {
    unsafe { (*k).step(x) }
}
extern "C" fn libm_ln(x: f64) -> f64 {
    x.ln()
}
extern "C" fn libm_exp(x: f64) -> f64 {
    x.exp()
}

// ------------------------------------------------------------------ state

/// Kernel state owned by one compiled signal instance.
pub enum Kern {
    Sum(Box<RollSum>),
    Var(Box<RollVar>),
    Ext(Box<RollExt>),
}

impl Kern {
    fn ptr(&mut self) -> *mut u8 {
        match self {
            Kern::Sum(k) => &mut **k as *mut RollSum as *mut u8,
            Kern::Var(k) => &mut **k as *mut RollVar as *mut u8,
            Kern::Ext(k) => &mut **k as *mut RollExt as *mut u8,
        }
    }
}

/// Where a node's state lives, decided once from the IR (so `tick` and
/// `batch` agree on the layout).
struct Layout {
    finit: Vec<f64>,   // initial values of the scalar state slots
    kerns: Vec<Kern>,  // rolling kernels, in node order
}

fn plan(nodes: &[Node], lay: &mut Layout) {
    for n in nodes {
        match n {
            Node::Op(op, _, p) => match op.as_str() {
                "ema" => lay.finit.extend([f64::NAN, 0.0]), // m, has
                "lag" => {
                    assert_eq!(p[0], 1.0, "prototype: only lag 1");
                    lay.finit.push(f64::NAN)
                }
                "rsum" | "rmean" => lay.kerns.push(Kern::Sum(Box::new(RollSum::new(p[0] as usize, op == "rmean")))),
                "rvar" | "rstd" => lay.kerns.push(Kern::Var(Box::new(RollVar::new(p[0] as usize, op == "rstd")))),
                "rmin" | "rmax" => lay.kerns.push(Kern::Ext(Box::new(RollExt::new(p[0] as usize, op == "rmax")))),
                _ => {}
            },
            Node::Scan(_, init, body, _) => {
                lay.finit.extend(init);
                plan(body, lay);
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------ module

pub type TickFn = unsafe extern "C" fn(*mut f64, *const *mut u8, *const f64, *mut f64);
pub type BatchFn = unsafe extern "C" fn(*mut f64, *const *mut u8, *const *const f64, i64, *const *mut f64);

pub struct Compiled {
    _module: JITModule, // owns the code
    pub tick: TickFn,
    pub batch: BatchFn,
    pub code_bytes: usize,
    #[allow(dead_code)]
    pub n_inputs: usize,
    pub n_outputs: usize,
    finit: Vec<f64>,
    kinit: Vec<Kern>,
}

/// A running instance: its own state, like `Program::stream()`.
pub struct Instance {
    pub fstate: Vec<f64>,
    _kerns: Vec<Kern>,
    kptrs: Vec<*mut u8>,
}

impl Compiled {
    pub fn instance(&self) -> Instance {
        let mut kerns: Vec<Kern> = self
            .kinit
            .iter()
            .map(|k| match k {
                Kern::Sum(k) => Kern::Sum(k.clone()),
                Kern::Var(k) => Kern::Var(k.clone()),
                Kern::Ext(k) => Kern::Ext(k.clone()),
            })
            .collect();
        let kptrs = kerns.iter_mut().map(Kern::ptr).collect();
        Instance { fstate: self.finit.clone(), _kerns: kerns, kptrs }
    }
}

impl Instance {
    #[inline]
    pub fn tick(&mut self, c: &Compiled, inputs: &[f64], out: &mut [f64]) {
        unsafe { (c.tick)(self.fstate.as_mut_ptr(), self.kptrs.as_ptr(), inputs.as_ptr(), out.as_mut_ptr()) }
    }
    pub fn batch(&mut self, c: &Compiled, cols: &[&[f64]], t: usize, out: &mut [f64]) {
        assert!(cols.iter().all(|c| c.len() == t) && out.len() == t * c.n_outputs);
        let cp: Vec<*const f64> = cols.iter().map(|c| c.as_ptr()).collect();
        let op: Vec<*mut f64> = out.chunks_mut(t.max(1)).map(|c| c.as_mut_ptr()).collect();
        unsafe { (c.batch)(self.fstate.as_mut_ptr(), self.kptrs.as_ptr(), cp.as_ptr(), t as i64, op.as_ptr()) }
    }
}

struct Ext {
    rollsum: FuncId,
    rollvar: FuncId,
    rollext: FuncId,
    ln: FuncId,
    exp: FuncId,
}

/// How conditions and selects are lowered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lowering {
    /// Scalar `fcmp` + `select`: the obvious lowering. On x64, Cranelift turns
    /// each f64 `select` into a compare-and-branch.
    Select,
    /// Vector `fcmp` on lane 0 + `bitselect`: branch-free (and/or/blend on xmm).
    Mask,
}

pub fn compile(ir: &Ir, lowering: Lowering) -> Result<Compiled, String> {
    let mut fb = settings::builder();
    fb.set("opt_level", "speed").unwrap();
    fb.set("use_colocated_libcalls", "false").unwrap();
    fb.set("is_pic", "false").unwrap();
    let isa = cranelift_native::builder()
        .map_err(|e| e.to_string())?
        .finish(settings::Flags::new(fb))
        .map_err(|e| e.to_string())?;
    let mut jb = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jb.symbol("weir_rollsum_step", rollsum_step as *const u8);
    jb.symbol("weir_rollvar_step", rollvar_step as *const u8);
    jb.symbol("weir_rollext_step", rollext_step as *const u8);
    jb.symbol("weir_ln", libm_ln as *const u8);
    jb.symbol("weir_exp", libm_exp as *const u8);
    let mut module = JITModule::new(jb);
    let ptr = module.target_config().pointer_type();

    let mut sig_k = module.make_signature();
    sig_k.params.extend([AbiParam::new(ptr), AbiParam::new(types::F64)]);
    sig_k.returns.push(AbiParam::new(types::F64));
    let mut sig_m = module.make_signature();
    sig_m.params.push(AbiParam::new(types::F64));
    sig_m.returns.push(AbiParam::new(types::F64));
    let decl = |m: &mut JITModule, name: &str, s: &Signature| m.declare_function(name, Linkage::Import, s).unwrap();
    let ext = Ext {
        rollsum: decl(&mut module, "weir_rollsum_step", &sig_k),
        rollvar: decl(&mut module, "weir_rollvar_step", &sig_k),
        rollext: decl(&mut module, "weir_rollext_step", &sig_k),
        ln: decl(&mut module, "weir_ln", &sig_m),
        exp: decl(&mut module, "weir_exp", &sig_m),
    };

    let mut lay = Layout { finit: Vec::new(), kerns: Vec::new() };
    plan(&ir.nodes, &mut lay);

    let mut ctx = module.make_context();
    let mut fbc = FunctionBuilderContext::new();
    let mut code_bytes = 0;

    // tick(fstate, kern, inputs, out)
    ctx.func.signature.params.extend([AbiParam::new(ptr); 4]);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fbc);
        let tf = trusted(&mut b);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let p = b.block_params(entry).to_vec();
        let (fstate, kern, inputs, out) = (p[0], p[1], p[2], p[3]);
        let vars = load_vars(&mut b, fstate, lay.finit.len());
        let ins: Vec<Value> = (0..ir.n_inputs)
            .map(|c| b.ins().load(types::F64, tf, inputs, (8 * c) as i32))
            .collect();
        let mut e = Emitter { lowering, module: &mut module, ext: &ext, kern, vars: &vars, next_var: 0, next_kern: 0 };
        let vals = e.body(&mut b, &ir.nodes, &ins);
        for (j, &o) in ir.outputs.iter().enumerate() {
            b.ins().store(tf, vals[o], out, (8 * j) as i32);
        }
        store_vars(&mut b, fstate, &vars);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(module.target_config());
    }
    let tick_id = module.declare_function("tick", Linkage::Export, &ctx.func.signature).map_err(|e| e.to_string())?;
    module.define_function(tick_id, &mut ctx).map_err(|e| format!("{e:?}"))?;
    code_bytes += ctx.compiled_code().unwrap().code_info().total_size as usize;
    module.clear_context(&mut ctx);

    // batch(fstate, kern, cols, t, outs)
    ctx.func.signature.params.extend([AbiParam::new(ptr), AbiParam::new(ptr), AbiParam::new(ptr), AbiParam::new(types::I64), AbiParam::new(ptr)]);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fbc);
        let tf = trusted(&mut b);
        let entry = b.create_block();
        let head = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let p = b.block_params(entry).to_vec();
        let (fstate, kern, cols, t, outs) = (p[0], p[1], p[2], p[3], p[4]);
        let vars = load_vars(&mut b, fstate, lay.finit.len());
        let colp: Vec<Value> = (0..ir.n_inputs).map(|c| b.ins().load(ptr, tf, cols, (8 * c) as i32)).collect();
        let outp: Vec<Value> = (0..ir.outputs.len()).map(|j| b.ins().load(ptr, tf, outs, (8 * j) as i32)).collect();
        let i = b.declare_var(types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(i, zero);
        b.ins().jump(head, &[]);

        b.switch_to_block(head);
        let iv = b.use_var(i);
        let more = b.ins().icmp(cranelift_codegen::ir::condcodes::IntCC::SignedLessThan, iv, t);
        b.ins().brif(more, body, &[], exit, &[]);

        b.switch_to_block(body);
        let iv = b.use_var(i);
        let off = b.ins().ishl_imm_u(iv, 3);
        let ins: Vec<Value> = colp
            .iter()
            .map(|&c| {
                let a = b.ins().iadd(c, off);
                b.ins().load(types::F64, tf, a, 0)
            })
            .collect();
        let mut e = Emitter { lowering, module: &mut module, ext: &ext, kern, vars: &vars, next_var: 0, next_kern: 0 };
        let vals = e.body(&mut b, &ir.nodes, &ins);
        for (&o, &base) in ir.outputs.iter().zip(&outp) {
            let a = b.ins().iadd(base, off);
            b.ins().store(tf, vals[o], a, 0);
        }
        let next = b.ins().iadd_imm_u(iv, 1);
        b.def_var(i, next);
        b.ins().jump(head, &[]);

        b.switch_to_block(exit);
        store_vars(&mut b, fstate, &vars);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(module.target_config());
    }
    let batch_id = module.declare_function("batch", Linkage::Export, &ctx.func.signature).map_err(|e| e.to_string())?;
    ctx.set_disasm(std::env::var_os("WEIR_JIT_DISASM").is_some());
    module.define_function(batch_id, &mut ctx).map_err(|e| format!("{e:?}"))?;
    if let Some(d) = &ctx.compiled_code().unwrap().vcode {
        eprintln!("{d}");
    }
    code_bytes += ctx.compiled_code().unwrap().code_info().total_size as usize;
    module.clear_context(&mut ctx);

    module.finalize_definitions().map_err(|e| e.to_string())?;
    let tick = unsafe { std::mem::transmute::<*const u8, TickFn>(module.get_finalized_function(tick_id)) };
    let batch = unsafe { std::mem::transmute::<*const u8, BatchFn>(module.get_finalized_function(batch_id)) };
    Ok(Compiled {
        _module: module,
        tick,
        batch,
        code_bytes,
        n_inputs: ir.n_inputs,
        n_outputs: ir.outputs.len(),
        finit: lay.finit,
        kinit: lay.kerns,
    })
}

/// Aligned, non-trapping: every pointer the prototype dereferences comes from Rust.
fn trusted(_: &mut FunctionBuilder) -> MemFlagsData {
    MemFlagsData::trusted()
}

fn load_vars(b: &mut FunctionBuilder, fstate: Value, n: usize) -> Vec<Variable> {
    let tf = trusted(b);
    (0..n)
        .map(|k| {
            let v = b.declare_var(types::F64);
            let x = b.ins().load(types::F64, tf, fstate, (8 * k) as i32);
            b.def_var(v, x);
            v
        })
        .collect()
}

fn store_vars(b: &mut FunctionBuilder, fstate: Value, vars: &[Variable]) {
    let tf = trusted(b);
    for (k, &v) in vars.iter().enumerate() {
        let x = b.use_var(v);
        b.ins().store(tf, x, fstate, (8 * k) as i32);
    }
}

// ------------------------------------------------------------------ body

struct Emitter<'a> {
    lowering: Lowering,
    module: &'a mut JITModule,
    ext: &'a Ext,
    kern: Value,
    vars: &'a [Variable],
    next_var: usize,
    next_kern: usize,
}

fn f(b: &mut FunctionBuilder, x: f64) -> Value {
    b.ins().f64const(x)
}

/// A condition: an `i8` from a scalar `fcmp` (`Lowering::Select`), or an
/// all-ones / all-zeros `i64x2` mask from a vector `fcmp` on lane 0 (`Lowering::Mask`).
type Cond = Value;

impl Emitter<'_> {
    fn cmp(&self, b: &mut FunctionBuilder, cc: FloatCC, x: Value, y: Value) -> Cond {
        match self.lowering {
            Lowering::Select => b.ins().fcmp(cc, x, y),
            Lowering::Mask => {
                let xv = b.ins().scalar_to_vector(types::F64X2, x);
                let yv = b.ins().scalar_to_vector(types::F64X2, y);
                b.ins().fcmp(cc, xv, yv)
            }
        }
    }
    fn and(&self, b: &mut FunctionBuilder, c: Cond, d: Cond) -> Cond {
        b.ins().band(c, d)
    }
    fn or(&self, b: &mut FunctionBuilder, c: Cond, d: Cond) -> Cond {
        b.ins().bor(c, d)
    }
    /// `if c { t } else { e }`
    fn sel(&self, b: &mut FunctionBuilder, c: Cond, t: Value, e: Value) -> Value {
        match self.lowering {
            Lowering::Select => b.ins().select(c, t, e),
            Lowering::Mask => {
                let le = MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
                let m = b.ins().bitcast(types::F64X2, le, c);
                let tv = b.ins().scalar_to_vector(types::F64X2, t);
                let ev = b.ins().scalar_to_vector(types::F64X2, e);
                let r = b.ins().bitselect(m, tv, ev);
                b.ins().extractlane(r, 0)
            }
        }
    }
    /// `if c { 1.0 } else { 0.0 }`
    fn as_f64(&self, b: &mut FunctionBuilder, c: Cond) -> Value {
        let (one, zero) = (f(b, 1.0), f(b, 0.0));
        self.sel(b, c, one, zero)
    }
    fn isnan(&self, b: &mut FunctionBuilder, x: Value) -> Cond {
        self.cmp(b, FloatCC::Unordered, x, x)
    }
    /// `NAN` (the interpreter's constant, not whatever NaN the hardware makes) where `c`, else `x`.
    fn nan_if(&self, b: &mut FunctionBuilder, c: Cond, x: Value) -> Value {
        let nan = f(b, f64::NAN);
        self.sel(b, c, nan, x)
    }
}

impl Emitter<'_> {
    fn var(&mut self) -> Variable {
        let v = self.vars[self.next_var];
        self.next_var += 1;
        v
    }

    fn call(&mut self, b: &mut FunctionBuilder, id: FuncId, args: &[Value]) -> Value {
        let fref = self.module.declare_func_in_func(id, b.func);
        let call = b.ins().call(fref, args);
        b.inst_results(call)[0]
    }

    fn kernel(&mut self, b: &mut FunctionBuilder, id: FuncId, x: Value) -> Value {
        let ptr = self.module.target_config().pointer_type();
        let tf = trusted(b);
        let k = b.ins().load(ptr, tf, self.kern, (8 * self.next_kern) as i32);
        self.next_kern += 1;
        self.call(b, id, &[k, x])
    }

    fn body(&mut self, b: &mut FunctionBuilder, nodes: &[Node], inputs: &[Value]) -> Vec<Value> {
        let mut v: Vec<Value> = Vec::with_capacity(nodes.len());
        for (i, n) in nodes.iter().enumerate() {
            if v.len() > i {
                continue; // a slot, already filled by its scan
            }
            let y = match n {
                Node::Input(c) => inputs[*c],
                Node::Const(c) => f(b, *c),
                Node::Slot(_) => unreachable!("slot without its scan"),
                Node::Scan(caps, init, body, yields) => {
                    // stateless bodies only in the prototype: evaluate, then keep the old
                    // state and output NaN if any capture is NaN (as `Scan::tick` does)
                    let k = init.len();
                    let st: Vec<Variable> = (0..k).map(|_| self.var()).collect();
                    let mut ins: Vec<Value> = st.iter().map(|&s| b.use_var(s)).collect();
                    let old = ins.clone();
                    let mut any = None;
                    for &c in caps {
                        ins.push(v[c]);
                        let n = self.isnan(b, v[c]);
                        any = Some(match any {
                            None => n,
                            Some(a) => self.or(b, a, n),
                        });
                    }
                    let bv = self.body(b, body, &ins);
                    let mut outs = Vec::with_capacity(k);
                    for j in 0..k {
                        let (new, o) = match any {
                            Some(a) => {
                                let new = self.sel(b, a, old[j], bv[yields[j]]);
                                (new, self.nan_if(b, a, new))
                            }
                            None => (bv[yields[j]], bv[yields[j]]),
                        };
                        b.def_var(st[j], new);
                        outs.push(o);
                    }
                    v.extend(outs); // this node, then its k-1 slots
                    continue;
                }
                Node::Op(op, a, p) => self.op(b, op, a.iter().map(|&j| v[j]).collect(), p),
            };
            v.push(y);
        }
        v
    }

    fn op(&mut self, b: &mut FunctionBuilder, op: &str, a: Vec<Value>, p: &[f64]) -> Value {
        let x = a[0];
        // comparisons give NaN if either side is NaN, so the ordered/unordered
        // flavour of `cc` never matters (vector fcmp on x64 has only some of them)
        let bin = |e: &Self, b: &mut FunctionBuilder, cc: FloatCC| {
            let y = a[1];
            let any = e.cmp(b, FloatCC::Unordered, x, y);
            let c = e.cmp(b, cc, x, y);
            let r = e.as_f64(b, c);
            e.nan_if(b, any, r)
        };
        match op {
            "neg" => b.ins().fneg(x),
            "abs" => b.ins().fabs(x),
            "sqrt" => {
                let zero = f(b, 0.0);
                let (n, neg) = (self.isnan(b, x), self.cmp(b, FloatCC::LessThan, x, zero));
                let bad = self.or(b, n, neg);
                let s = b.ins().sqrt(x);
                self.nan_if(b, bad, s) // the interpreter returns its own NAN for NaN and negative inputs
            }
            "isnan" => {
                let n = self.isnan(b, x);
                self.as_f64(b, n)
            }
            "not" => {
                let zero = f(b, 0.0);
                let z = self.cmp(b, FloatCC::Equal, x, zero);
                let r = self.as_f64(b, z);
                let n = self.isnan(b, x);
                self.nan_if(b, n, r)
            }
            "log" | "exp" => {
                assert_eq!(op, "exp", "prototype: log's edge cases are not lowered");
                let id = self.ext.exp;
                let _ = self.ext.ln;
                self.call(b, id, &[x])
            }
            "add" => b.ins().fadd(x, a[1]),
            "sub" => b.ins().fsub(x, a[1]),
            "mul" => b.ins().fmul(x, a[1]),
            "div" => {
                // IEEE division already gives +-inf for x/+-0 and NaN for 0/0 and NaN/0;
                // only the NaN bit pattern differs, so pin it to the interpreter's
                let y = a[1];
                let q = b.ins().fdiv(x, y);
                let zero = f(b, 0.0);
                let yz = self.cmp(b, FloatCC::Equal, y, zero);
                let (xn, xz) = (self.isnan(b, x), self.cmp(b, FloatCC::Equal, x, zero));
                let xbad = self.or(b, xn, xz);
                let c = self.and(b, yz, xbad);
                self.nan_if(b, c, q)
            }
            "min2" | "max2" => {
                let y = a[1];
                let any = self.cmp(b, FloatCC::Unordered, x, y);
                let cc = if op == "min2" { FloatCC::LessThanOrEqual } else { FloatCC::GreaterThanOrEqual };
                let c = self.cmp(b, cc, x, y);
                let r = self.sel(b, c, x, y);
                self.nan_if(b, any, r)
            }
            "gt" => bin(self, b, FloatCC::GreaterThan),
            "ge" => bin(self, b, FloatCC::GreaterThanOrEqual),
            "lt" => bin(self, b, FloatCC::LessThan),
            "le" => bin(self, b, FloatCC::LessThanOrEqual),
            "eq" => bin(self, b, FloatCC::Equal),
            "ne" => bin(self, b, FloatCC::NotEqual),
            "and" | "or" => {
                let y = a[1];
                let any = self.cmp(b, FloatCC::Unordered, x, y);
                let zero = f(b, 0.0);
                let xn = self.cmp(b, FloatCC::NotEqual, x, zero);
                let yn = self.cmp(b, FloatCC::NotEqual, y, zero);
                let c = if op == "and" { self.and(b, xn, yn) } else { self.or(b, xn, yn) };
                let r = self.as_f64(b, c);
                self.nan_if(b, any, r)
            }
            "where" => {
                let zero = f(b, 0.0);
                let nz = self.cmp(b, FloatCC::NotEqual, x, zero); // NaN overridden below
                let r = self.sel(b, nz, a[1], a[2]);
                let n = self.isnan(b, x);
                self.nan_if(b, n, r)
            }
            "ema" => {
                // Ema::step: NaN in -> NaN out, state kept; first value seeds m
                let alpha = 2.0 / (p[0] + 1.0);
                let (mv, hv) = (self.var(), self.var());
                let (m, has) = (b.use_var(mv), b.use_var(hv));
                let (ka, kb) = (f(b, 1.0 - alpha), f(b, alpha));
                let t1 = b.ins().fmul(ka, m);
                let t2 = b.ins().fmul(kb, x);
                let upd = b.ins().fadd(t1, t2); // (1 - a) * m + a * x, no FMA
                let zero = f(b, 0.0);
                let started = self.cmp(b, FloatCC::NotEqual, has, zero);
                let newm = self.sel(b, started, upd, x);
                let xn = self.isnan(b, x);
                let m2 = self.sel(b, xn, m, newm);
                let one = f(b, 1.0);
                let h2 = self.sel(b, xn, has, one);
                b.def_var(mv, m2);
                b.def_var(hv, h2);
                self.nan_if(b, xn, m2)
            }
            "lag" => {
                let s = self.var();
                let y = b.use_var(s);
                b.def_var(s, x);
                y
            }
            "rsum" | "rmean" => {
                let id = self.ext.rollsum;
                self.kernel(b, id, x)
            }
            "rvar" | "rstd" => {
                let id = self.ext.rollvar;
                self.kernel(b, id, x)
            }
            "rmin" | "rmax" => {
                let id = self.ext.rollext;
                self.kernel(b, id, x)
            }
            other => panic!("prototype: op `{other}` not lowered"),
        }
    }
}
