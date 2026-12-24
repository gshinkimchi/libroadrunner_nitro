//! Forward parameter sensitivities, exact rate derivatives and variable-step Gillespie on top of a
//! compiled `Model`. The rates tape is lifted back into a DAG in which parameters are variables
//! (Var(nx + k)), so `Dag::diff` yields exact d v / d parameter as well as d v / d state.
//!
//! Sensitivities: for each parameter (in parallel) an augmented model with states [x | s] and
//! ds/dt = J(x) s + df/dp_k is compiled and integrated by Model::simulate (BDF or Rodas4; its Jacobian, including
//! the d(J s)/dx block, is again exact).
use crate::expr::{Dag, Op, Tape, N};
use crate::model::{Key, Model, Rules};
use rayon::prelude::*;
use std::fmt::Write;

pub(crate) fn remap(op: Op, f: impl Fn(N) -> N) -> Op {
    use Op::*;
    match op {
        Const(_) | Var(_) | Par(_) | Time => op,
        Neg(a) => Neg(f(a)), Add(a, c) => Add(f(a), f(c)), Sub(a, c) => Sub(f(a), f(c)),
        Mul(a, c) => Mul(f(a), f(c)), Div(a, c) => Div(f(a), f(c)), Pow(a, c) => Pow(f(a), f(c)),
        PowI(a, k) => PowI(f(a), k), Exp(a) => Exp(f(a)), Ln(a) => Ln(f(a)), Log10(a) => Log10(f(a)),
        Sqrt(a) => Sqrt(f(a)), Abs(a) => Abs(f(a)), Sign(a) => Sign(f(a)), Floor(a) => Floor(f(a)),
        Ceil(a) => Ceil(f(a)), Sin(a) => Sin(f(a)), Cos(a) => Cos(f(a)), Tan(a) => Tan(f(a)),
        Asin(a) => Asin(f(a)), Acos(a) => Acos(f(a)), Atan(a) => Atan(f(a)), Sinh(a) => Sinh(f(a)), Cosh(a) => Cosh(f(a)), Tanh(a) => Tanh(f(a)), Fact(a) => Fact(f(a)), DFact(a) => DFact(f(a)),
        Rand(k, u, a, b, c, d) => Rand(k, u, f(a), f(b), f(c), f(d)),
        Lt(a, c) => Lt(f(a), f(c)), Le(a, c) => Le(f(a), f(c)), Eq(a, c) => Eq(f(a), f(c)),
        Ne(a, c) => Ne(f(a), f(c)), And(a, c) => And(f(a), f(c)), Or(a, c) => Or(f(a), f(c)),
        Xor(a, c) => Xor(f(a), f(c)), Not(a) => Not(f(a)), Sel(a, c, d) => Sel(f(a), f(c), f(d)),
        Min(a, c) => Min(f(a), f(c)), Max(a, c) => Max(f(a), f(c)),
    }
}

/// Rates tape -> (DAG, rate nodes). Registers [x (nx) | params (np)] become Var(0..nx+np).
fn lift(m: &Model) -> (Dag, Vec<N>) {
    let t = m.rates_tape();
    let nl = t.ns + t.np;
    let mut dag = Dag::default();
    let mut node = vec![0 as N; t.nregs];
    for (r, n) in node.iter_mut().enumerate().take(nl) { *n = dag.mk(Op::Var(r as u32)); }
    node[nl] = dag.mk(Op::Time);
    for &(r, x) in &t.consts { node[r as usize] = dag.cst(x); }
    for &(dst, op) in t.pre.iter().chain(&t.ins) { node[dst as usize] = dag.mk(remap(op, |r| node[r as usize])); }
    (dag, t.outs.iter().map(|&r| node[r as usize]).collect())
}

/// Base values with key overrides -> (x, params).
fn state(m: &Model, keys: &[Key], vals: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut p) = (m.init.clone(), m.pvals.clone());
    for (k, &v) in keys.iter().zip(vals) {
        match *k { Key::Par(i) => p[i] = v, Key::Spec(i) => x[i] = v }
    }
    (x, p)
}

/// Exact rate derivatives, compiled once per model: one tape for v and every nonzero d v / d [x | params].
pub struct RateDerivs { tape: Tape, at: Vec<usize> }

impl RateDerivs {
    pub fn new(m: &Model) -> RateDerivs {
        let nz = m.nx + m.pnames.len();
        let (mut dag, v) = lift(m);
        let mut roots = v.clone();
        let mut at = vec![];
        for (j, &r) in v.iter().enumerate() {
            let mut has_t = false;
            for k in dag.deps(r, &mut has_t) {
                let d = dag.diff(r, Op::Var(k));
                if dag.val(d) != Some(0.0) { at.push(j * nz + k as usize); roots.push(d); }
            }
        }
        RateDerivs { tape: Tape::new(&dag, &roots, nz, 0), at }
    }

    /// (v [nv], d v / d [x | params] row-major nv x (nx + np)) at the keyed state, time t.
    pub fn eval(&self, m: &Model, keys: &[Key], vals: &[f64], t: f64) -> (Vec<f64>, Vec<f64>) {
        let (nx, nv, nz) = (m.nx, m.nv, m.nx + m.pnames.len());
        let (x, p) = state(m, keys, vals);
        let tape = &self.tape;
        let mut regs = tape.regs();
        regs[..nx].copy_from_slice(&x);
        regs[nx..nz].copy_from_slice(&p);
        regs[nz] = t;
        tape.run_all(&mut regs);
        let mut d = vec![0.0; nv * nz];
        for (q, &i) in self.at.iter().enumerate() { d[i] = regs[tape.outs[nv + q] as usize]; }
        (tape.outs[..nv].iter().map(|&r| regs[r as usize]).collect(), d)
    }
}

const MAX_FORMULA: usize = 1 << 24;

/// Infix text of node n (parsable by expr::parse). Stops early once `o` exceeds MAX_FORMULA.
fn show(d: &Dag, n: N, nm: &dyn Fn(u32) -> String, o: &mut String) {
    use Op::*;
    if o.len() > MAX_FORMULA { return; }
    let f = |o: &mut String, name: &str, args: &[N]| {
        o.push_str(name);
        o.push('(');
        for (i, &a) in args.iter().enumerate() {
            if i > 0 { o.push(','); }
            show(d, a, nm, o);
        }
        o.push(')');
    };
    let bin = |o: &mut String, a: N, s: &str, c: N| { o.push('('); show(d, a, nm, o); o.push_str(s); show(d, c, nm, o); o.push(')'); };
    match d.nodes[n as usize] {
        Const(b) => { let _ = write!(o, "({:?})", f64::from_bits(b)); }
        Var(r) => o.push_str(&nm(r)),
        Par(_) => unreachable!("lifted DAGs have no Par leaves"),
        Time => o.push_str("__time__"),
        Neg(a) => { o.push_str("(-"); show(d, a, nm, o); o.push(')'); }
        Add(..) | Sub(..) => { // (a+b-c): left operands unparenthesised (the parser folds left the same way), so a
            // long sum prints flat and neither this nor the parser recurses down it
            let (mut a, mut spine) = (n, vec![]);
            while let Add(l, r) | Sub(l, r) = d.nodes[a as usize] { spine.push((a, r)); a = l; }
            o.push('(');
            show(d, a, nm, o);
            for &(s, r) in spine.iter().rev() {
                o.push(if matches!(d.nodes[s as usize], Add(..)) { '+' } else { '-' });
                show(d, r, nm, o);
            }
            o.push(')');
        }
        Mul(a, c) => bin(o, a, "*", c), Div(a, c) => bin(o, a, "/", c),
        Pow(a, c) => f(o, "pow", &[a, c]),
        PowI(a, k) => { o.push_str("pow("); show(d, a, nm, o); let _ = write!(o, ",{k})"); }
        Exp(a) => f(o, "exp", &[a]), Ln(a) => f(o, "ln", &[a]), Log10(a) => f(o, "log10", &[a]),
        Sqrt(a) => f(o, "sqrt", &[a]), Abs(a) => f(o, "abs", &[a]), Floor(a) => f(o, "floor", &[a]),
        Ceil(a) => f(o, "ceil", &[a]), Sin(a) => f(o, "sin", &[a]), Cos(a) => f(o, "cos", &[a]),
        Tan(a) => f(o, "tan", &[a]), Asin(a) => f(o, "asin", &[a]), Acos(a) => f(o, "acos", &[a]),
        Atan(a) => f(o, "atan", &[a]), Sinh(a) => f(o, "sinh", &[a]), Cosh(a) => f(o, "cosh", &[a]), Tanh(a) => f(o, "tanh", &[a]), Fact(a) => f(o, "factorial", &[a]), DFact(a) => f(o, "__dfactorial", &[a]),
        Rand(k, _, a, b, c, dd) => { // generic arity: (a, b) for two-parameter kinds, (a) otherwise, then the bounds
            let two = crate::rand::NAMES[k as usize].1 == 2;
            if two { f(o, crate::rand::NAMES[k as usize].0, &[a, b, c, dd]) } else { f(o, crate::rand::NAMES[k as usize].0, &[a, c, dd]) }
        }
        Sign(a) => { o.push_str("piecewise(1,"); show(d, a, nm, o); o.push_str(">0,-1,"); show(d, a, nm, o); o.push_str("<0,0)"); }
        Lt(a, c) => f(o, "lt", &[a, c]), Le(a, c) => f(o, "leq", &[a, c]), Eq(a, c) => f(o, "eq", &[a, c]),
        Ne(a, c) => f(o, "neq", &[a, c]), And(a, c) => f(o, "and", &[a, c]), Or(a, c) => f(o, "or", &[a, c]),
        Xor(a, c) => f(o, "xor", &[a, c]), Not(a) => f(o, "not", &[a]),
        Sel(c, x, y) => f(o, "piecewise", &[x, c, y]),
        Min(a, c) => f(o, "min", &[a, c]), Max(a, c) => f(o, "max", &[a, c]),
    }
}

/// Augmented model for parameter k (None: no parameter term, for initial-value sensitivities):
/// states [x | s], s = d x / d p_k, all driven by rate rules on parameters named as the original
/// states (then `__s{i}`), so the original events and `Key`s apply unchanged. Events act on x only
/// (no sensitivity jumps at events).
pub fn sens_model(m: &Model, k: Option<usize>) -> Result<Model, String> {
    let (nx, nv, np) = (m.nx, m.nv, m.pnames.len());
    let nl = nx + np;
    let (mut dag, v) = lift(m);
    let mut g = Vec::with_capacity(nv); // directional derivative of v_j along (s, e_k)
    for &r in &v {
        let mut has_t = false;
        let mut acc = match k { Some(k) => dag.diff(r, Op::Var((nx + k) as u32)), None => dag.cst(0.0) };
        for l in dag.deps(r, &mut has_t) {
            if l as usize >= nx { continue; }
            let dl = dag.diff(r, Op::Var(l));
            let sl = dag.mk(Op::Var((nl + l as usize) as u32));
            let t = dag.mk(Op::Mul(dl, sl));
            acc = dag.mk(Op::Add(acc, t));
        }
        g.push(acc);
    }
    let sname = |i: usize| format!("__s{i}");
    let nm = |r: u32| { let r = r as usize; if r < nx { m.state_ids[r].clone() } else if r < nl { m.pnames[r - nx].clone() } else { sname(r - nl) } };
    let mut rate = Vec::with_capacity(2 * nx);
    for (sens, terms) in [(false, &v), (true, &g)] {
        for i in 0..nx {
            let mut acc = dag.cst(0.0);
            for (j, &t) in terms.iter().enumerate() {
                let c = m.stoich[i * nv + j];
                if c == 0.0 { continue; }
                let c = dag.cst(if j < m.nr { c / m.vol[i] } else { c });
                let ct = dag.mk(Op::Mul(c, t));
                acc = dag.mk(Op::Add(acc, ct));
            }
            let mut s = String::new();
            show(&dag, acc, &nm, &mut s);
            if s.len() > MAX_FORMULA { return Err("sensitivity equations too large".into()); }
            rate.push((if sens { sname(i) } else { m.state_ids[i].clone() }, s));
        }
    }
    let (mut pn, mut pv) = (m.pnames.clone(), m.pvals.clone());
    for (i, x) in m.state_ids.iter().enumerate() {
        if !m.pnames.contains(x) { pn.push(x.clone()); pv.push(m.init[i]); }
    }
    pn.extend((0..nx).map(sname));
    pv.resize(pn.len(), 0.0);
    Model::new(vec![], vec![], vec![], vec![], vec![], vec![], pn, pv,
               Rules { rate, events: m.event_src.clone(), ..Default::default() })
}

/// The parameter derivatives forward sensitivities need (Model::simulate_sens): every nonzero d v_j / d p_k for
/// k in `ks`, as one tape over [x | params | time]. Small even for large models (each rate depends on few
/// parameters), unlike the augmented models below.
pub fn sens_setup(m: &Model, ks: &[usize]) -> crate::model::SensSetup {
    let nx = m.nx;
    let (mut dag, v) = lift(m);
    let (mut roots, mut at) = (vec![], vec![]);
    for (j, &r) in v.iter().enumerate() {
        let mut has_t = false;
        let deps = dag.deps(r, &mut has_t);
        for (q, &k) in ks.iter().enumerate() {
            if !deps.contains(&((nx + k) as u32)) { continue; }
            let d = dag.diff(r, Op::Var((nx + k) as u32));
            if dag.val(d) != Some(0.0) { at.push((j as u32, q as u32)); roots.push(d); }
        }
    }
    let tape = Tape::new(&dag, &roots, nx + m.pnames.len(), 0);
    // switches: g = a - b for each watched comparison a < b (or <=, ==, !=), a for floor(a) and ceil(a), with its
    // derivatives
    let aux = m.aux_tape();
    let mut d2 = Dag::default();
    let nl = nx + m.pnames.len();
    // node of every aux register, over Var leaves [x | params] and Time
    let mut node = vec![0 as N; aux.nregs];
    for (r, n) in node.iter_mut().enumerate().take(nl) { *n = d2.mk(Op::Var(r as u32)); }
    node[nl] = d2.mk(Op::Time);
    for &(r, x) in &aux.consts { node[r as usize] = d2.cst(x); }
    for &(dst, op) in aux.pre.iter().chain(&aux.ins) { node[dst as usize] = d2.mk(remap(op, |r| node[r as usize])); }
    let (mut groots, mut gders, mut sw_at) = (vec![], vec![], vec![]);
    for (q, &r) in m.watched_comparisons().iter().enumerate() {
        let g = match d2.nodes[node[r as usize] as usize] {
            Op::Lt(a, c) | Op::Le(a, c) | Op::Eq(a, c) | Op::Ne(a, c) => d2.mk(Op::Sub(a, c)),
            Op::Floor(a) | Op::Ceil(a) => a, // it steps where a passes a whole number: only a's derivatives matter
            _ => d2.cst(0.0),
        };
        groots.push(g);
        let mut has_t = false;
        for v in d2.deps(g, &mut has_t) {
            let v = v as usize;
            let what = if v < nx { Some(v as u32) } else { ks.iter().position(|&k| nx + k == v).map(|q| (nx + q) as u32) };
            let Some(what) = what else { continue };
            let d = d2.diff(g, Op::Var(v as u32));
            if d2.val(d) != Some(0.0) { sw_at.push((q as u32, what)); gders.push(d); }
        }
        if has_t {
            let d = d2.diff(g, Op::Time);
            if d2.val(d) != Some(0.0) { sw_at.push((q as u32, u32::MAX)); gders.push(d); }
        }
    }
    // events: derivatives of each assigned value, to a state (divided by its compartment for an amount) or to a
    // parameter
    let (mut eders, mut ev_at) = (vec![], vec![]);
    for (e, asg) in m.event_assignments().iter().enumerate() {
        for (a, &(_, r, dv)) in asg.iter().enumerate() {
            let mut h = node[r as usize];
            if let Some(dv) = dv { h = d2.mk(Op::Div(h, node[dv as usize])); }
            let mut has_t = false;
            for v in d2.deps(h, &mut has_t) {
                let v = v as usize;
                let what = if v < nx { Some(v as u32) } else { ks.iter().position(|&k| nx + k == v).map(|q| (nx + q) as u32) };
                let Some(what) = what else { continue };
                let d = d2.diff(h, Op::Var(v as u32));
                if d2.val(d) != Some(0.0) { ev_at.push((e as u32, a as u32, what)); eders.push(d); }
            }
            if has_t {
                let d = d2.diff(h, Op::Time);
                if d2.val(d) != Some(0.0) { ev_at.push((e as u32, a as u32, u32::MAX)); eders.push(d); }
            }
        }
    }
    // events resizing a compartment: derivatives of each rescaled state's volume formula (before the event it is
    // the old volume, after it the new one: the tape is evaluated at both)
    let (mut rders, mut rs_at) = (vec![], vec![]);
    for (e, rs) in m.event_rescales().iter().enumerate() {
        for (a, &(_, r)) in rs.iter().enumerate() {
            let h = node[r as usize];
            let mut has_t = false;
            for v in d2.deps(h, &mut has_t) {
                let v = v as usize;
                let what = if v < nx { Some(v as u32) } else { ks.iter().position(|&k| nx + k == v).map(|q| (nx + q) as u32) };
                let Some(what) = what else { continue };
                let d = d2.diff(h, Op::Var(v as u32));
                if d2.val(d) != Some(0.0) { rs_at.push((e as u32, a as u32, what)); rders.push(d); }
            }
            if has_t {
                let d = d2.diff(h, Op::Time);
                if d2.val(d) != Some(0.0) { rs_at.push((e as u32, a as u32, u32::MAX)); rders.push(d); }
            }
        }
    }
    let all: Vec<N> = groots.into_iter().chain(gders).chain(eders).chain(rders).collect();
    let sw = Tape::new(&d2, &all, nl, 0);
    // c moves during a run when an event assigns a direction parameter: it is then recorded at output times
    let c_moves = m.event_param_targets().iter().any(|k| ks.contains(k));
    crate::model::SensSetup { ks: ks.to_vec(), tape, at, sw, sw_at, ev_at, c_moves, rs_at }
}

/// Augmented model for directional sensitivities, compiled once for many directions: states [x | s] with
/// ds/dt = J(x) s + sum_q c_q df/dp_{ks[q]}, where the coefficients c_q are parameters `__c{q}` (default 0).
/// A direction is chosen at load time by the c values and the initial s (`__s{i}` states), so one model
/// serves every (condition, estimated parameter) pair of a fitting problem. Events act on x only.
pub fn sens_model_dirs(m: &Model, ks: &[usize]) -> Result<Model, String> {
    let (nx, nv, np) = (m.nx, m.nv, m.pnames.len());
    let nl = nx + np;
    let (mut dag, v) = lift(m);
    let cvar: Vec<N> = (0..ks.len()).map(|q| dag.mk(Op::Var((nl + nx + q) as u32))).collect();
    let mut g = Vec::with_capacity(nv);
    for &r in &v {
        let mut has_t = false;
        let mut acc = dag.cst(0.0);
        for (q, &k) in ks.iter().enumerate() {
            let d = dag.diff(r, Op::Var((nx + k) as u32));
            if dag.val(d) == Some(0.0) { continue; }
            let t = dag.mk(Op::Mul(cvar[q], d));
            acc = dag.mk(Op::Add(acc, t));
        }
        for l in dag.deps(r, &mut has_t) {
            if l as usize >= nx { continue; }
            let dl = dag.diff(r, Op::Var(l));
            let sl = dag.mk(Op::Var((nl + l as usize) as u32));
            let t = dag.mk(Op::Mul(dl, sl));
            acc = dag.mk(Op::Add(acc, t));
        }
        g.push(acc);
    }
    let sname = |i: usize| format!("__s{i}");
    let nm = |r: u32| {
        let r = r as usize;
        if r < nx { m.state_ids[r].clone() } else if r < nl { m.pnames[r - nx].clone() } else if r < nl + nx { sname(r - nl) } else { format!("__c{}", r - nl - nx) }
    };
    let mut rate = Vec::with_capacity(2 * nx);
    for (sens, terms) in [(false, &v), (true, &g)] {
        for i in 0..nx {
            let mut acc = dag.cst(0.0);
            for (j, &t) in terms.iter().enumerate() {
                let c = m.stoich[i * nv + j];
                if c == 0.0 { continue; }
                let c = dag.cst(if j < m.nr { c / m.vol[i] } else { c });
                let ct = dag.mk(Op::Mul(c, t));
                acc = dag.mk(Op::Add(acc, ct));
            }
            let mut s = String::new();
            show(&dag, acc, &nm, &mut s);
            if s.len() > MAX_FORMULA { return Err("sensitivity equations too large".into()); }
            rate.push((if sens { sname(i) } else { m.state_ids[i].clone() }, s));
        }
    }
    let (mut pn, mut pv) = (m.pnames.clone(), m.pvals.clone());
    for (i, x) in m.state_ids.iter().enumerate() {
        if !m.pnames.contains(x) { pn.push(x.clone()); pv.push(m.init[i]); }
    }
    pn.extend((0..nx).map(sname));
    pn.extend((0..ks.len()).map(|q| format!("__c{q}")));
    pv.resize(pn.len(), 0.0);
    Model::new(vec![], vec![], vec![], vec![], vec![], vec![], pn, pv,
               Rules { rate, events: m.event_src.clone(), ..Default::default() })
}

/// Forward sensitivities d x(t) / d p for p in `params`: a parameter (x(0) independent of it) or a
/// state's initial value. Returns (x [nt x nx], s [nt x len(params) x nx]); concentrations.
/// order 1 gives d s / dt instead of s.
///
/// One integration carries every parameter along (Model::simulate_sens), the sensitivities jumping at events and at
/// switches and steps in rate laws. What that cannot do (delays, algebraic rules, delayed events) runs one augmented
/// model per parameter instead, without the jumps.
#[allow(clippy::too_many_arguments)]
pub fn time_sens(m: &Model, keys: &[Key], vals: &[f64], times: &[f64], params: &[Key], rtol: f64, atol: f64,
                 order: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if order > 1 { return Err("sensitivities: only k = 0, 1".into()); }
    let (nx, nt, npar) = (m.nx, times.len(), params.len());
    let mut x = vec![0.0; nt * nx];
    let mut w = m.work();
    m.load(&mut w, keys, vals);
    let states: Vec<u32> = (0..nx as u32).collect();
    if npar > 0 {
        // each parameter once, with those the events assign (their derivatives jump there)
        let mut ks = m.event_param_targets();
        ks.extend(params.iter().filter_map(|k| match k { Key::Par(i) => Some(*i), Key::Spec(_) => None }));
        ks.sort_unstable();
        ks.dedup();
        let mut st = m.sens_state(std::sync::Arc::new(sens_setup(m, &ks)), npar);
        for (f, k) in params.iter().enumerate() {
            match k { Key::Par(i) => st.c[f * ks.len() + ks.binary_search(i).unwrap()] = 1.0, Key::Spec(i) => st.s[f * nx + i] = 1.0 }
        }
        st.errcon = true;
        w.sens = Some(Box::new(st));
        if m.simulate_sens(&mut w, times, rtol, atol, &states, &mut x) {
            let st = w.sens.take().unwrap();
            if order == 0 { return Ok((x, st.out)); }
            if let Some(d) = m.sens_rates(&mut w, st, times, &x) { return Ok((x, d)); }
        }
        w = m.work();
        m.load(&mut w, keys, vals);
    }
    if !m.simulate(&mut w, times, rtol, atol, &states, &mut x) { return Err("sensitivities: integration failed".into()); }
    let s = time_sens_augmented(m, keys, vals, times, params, rtol, atol, order)?;
    Ok((x, s))
}

/// `time_sens`'s sensitivities from one augmented model per parameter (`sens_model`), in parallel.
#[allow(clippy::too_many_arguments)]
pub fn time_sens_augmented(m: &Model, keys: &[Key], vals: &[f64], times: &[f64], params: &[Key], rtol: f64, atol: f64,
                           order: usize) -> Result<Vec<f64>, String> {
    let (nx, nt, npar) = (m.nx, times.len(), params.len());
    let fail = || "sensitivities: integration failed".to_string();
    let runs: Vec<Vec<f64>> = params.par_iter().map(|&k| {
        let a = sens_model(m, match k { Key::Par(i) => Some(i), Key::Spec(_) => None })?;
        let mut w = a.work();
        a.load(&mut w, keys, vals);
        if let Key::Spec(i) = k { w.s[nx + i] = 1.0; }
        // order 1: every register up to time (states, parameters incl. event-changed ones, time)
        let outs: Vec<u32> = if order == 0 { (nx as u32..2 * nx as u32).collect() } else { (0..=(a.nx + a.pnames.len()) as u32).collect() };
        let no = outs.len();
        let mut out = vec![0.0; nt * no];
        if !a.simulate(&mut w, times, rtol, atol, &outs, &mut out) { return Err(fail()); }
        if order == 0 { return Ok(out); }
        let tape = a.rates_tape();
        let mut regs = tape.regs();
        Ok((0..nt).flat_map(|t| {
            regs[..no].copy_from_slice(&out[t * no..(t + 1) * no]);
            tape.run_all(&mut regs);
            tape.outs[nx..2 * nx].iter().map(|&r| regs[r as usize]).collect::<Vec<_>>()
        }).collect())
    }).collect::<Result<_, String>>()?;
    let mut s = vec![0.0; nt * npar * nx];
    for (q, r) in runs.iter().enumerate() {
        for t in 0..nt { s[(t * npar + q) * nx..(t * npar + q + 1) * nx].copy_from_slice(&r[t * nx..(t + 1) * nx]); }
    }
    Ok(s)
}

#[cfg(feature = "python")]
mod py {
    use super::*;
    use crate::py::PyModel;
    use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
    }

    fn resolve(m: &Model, keys: &[String], values: &[f64]) -> PyResult<Vec<Key>> {
        let k = m.resolve(keys).map_err(PyValueError::new_err)?;
        if k.len() != values.len() { return Err(PyValueError::new_err("values and keys differ in length")); }
        Ok(k)
    }

    /// time_sensitivities(model, keys, values, times, params, rtol=1e-6, atol=1e-12, order=0)
    ///   -> (x[len(times), nState], sens[len(times), len(params), nState])
    /// Forward sensitivities d state / d parameter (concentrations, exact symbolic derivatives),
    /// state at keys/values. A state id in params gives d state / d its initial value; order=1 gives
    /// their time derivative. Events act on the state only. One stiff integration per parameter, in parallel.
    #[pyfunction]
    #[pyo3(signature = (model, keys, values, times, params, rtol=1e-6, atol=1e-12, order=0))]
    #[allow(clippy::too_many_arguments)]
    fn time_sensitivities<'py>(py: Python<'py>, model: &Bound<'py, PyModel>, keys: Vec<String>, values: Vec<f64>,
                               times: PyReadonlyArray1<f64>, params: Vec<String>, rtol: f64, atol: f64, order: usize)
                               -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let m = &model.get().m;
        let k = resolve(m, &keys, &values)?;
        let times: Vec<f64> = times.as_array().iter().copied().collect();
        if times.is_empty() || times.windows(2).any(|t| !(t[1] >= t[0])) {
            return Err(PyValueError::new_err("times must be non-empty and non-decreasing"));
        }
        let ps = m.resolve(&params).map_err(PyValueError::new_err)?;
        let (x, s) = py.detach(|| time_sens(m, &k, &values, &times, &ps, rtol, atol, order)).map_err(PyValueError::new_err)?;
        let (nt, nx) = (times.len(), m.nx);
        Ok((arr(py, x, &[nt, nx])?, arr(py, s, &[nt, ps.len(), nx])?))
    }

    /// RateDerivatives(model): exact rate derivatives compiled once.
    /// rd(keys, values, time=0.0) -> (v[nRates], dv_dx[nRates, nState], dv_dp[nRates, nParams], param_names)
    #[pyclass(frozen, name = "RateDerivatives")]
    struct PyRateDerivs { model: Py<PyModel>, rd: RateDerivs }

    #[pymethods]
    impl PyRateDerivs {
        #[new]
        fn new(model: Bound<'_, PyModel>) -> Self {
            let rd = RateDerivs::new(&model.get().m);
            PyRateDerivs { model: model.unbind(), rd }
        }

        #[pyo3(signature = (keys, values, time=0.0))]
        #[allow(clippy::type_complexity)]
        fn __call__<'py>(&self, py: Python<'py>, keys: Vec<String>, values: Vec<f64>, time: f64)
                         -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, Vec<String>)> {
            let m = &self.model.get().m;
            let k = resolve(m, &keys, &values)?;
            let (v, d) = self.rd.eval(m, &k, &values, time);
            let (nv, nx, nz) = (m.nv, m.nx, m.nx + m.pnames.len());
            let (dx, dp): (Vec<f64>, Vec<f64>) = (
                (0..nv).flat_map(|j| d[j * nz..j * nz + nx].to_vec()).collect(),
                (0..nv).flat_map(|j| d[j * nz + nx..(j + 1) * nz].to_vec()).collect());
            Ok((arr(py, v, &[nv])?, arr(py, dx, &[nv, nx])?, arr(py, dp, &[nv, nz - nx])?, m.pnames.clone()))
        }
    }

    /// gillespie_steps(model, keys, values, start, end, seed, outputs=None, max_rows=100000)
    ///   -> rows[n, 1 + len(outputs)] (time, outputs)
    /// Variable-step SSA: a row at start, after each reaction firing or event, and at end. Outputs
    /// as Model.output_ids (default: floating species, concentrations). Rate rules integrate
    /// deterministically between firings (hybrid SSA); no algebraic rules.
    #[pyfunction]
    #[pyo3(signature = (model, keys, values, start, end, seed, outputs=None, max_rows=100000))]
    #[allow(clippy::too_many_arguments)]
    fn gillespie_steps<'py>(py: Python<'py>, model: &Bound<'py, PyModel>, keys: Vec<String>, values: Vec<f64>,
                            start: f64, end: f64, seed: u64, outputs: Option<Vec<String>>, max_rows: usize)
                            -> PyResult<Bound<'py, PyAny>> {
        let m = &model.get().m;
        if m.has_algebraic() { return Err(PyValueError::new_err("gillespie: algebraic rules are not supported")); }
        let k = resolve(m, &keys, &values)?;
        let outs = match outputs {
            None => (0..m.ns as u32).collect(),
            Some(ids) => m.output_regs(&ids).map_err(PyValueError::new_err)?,
        };
        let rows = py.detach(|| {
            let mut w = m.work();
            m.load(&mut w, &k, &values);
            m.gillespie_steps(&mut w, start, end, seed, &outs, max_rows)
        }).ok_or_else(|| PyValueError::new_err("gillespie: failed"))?;
        let no = outs.len() + 1;
        arr(py, rows.clone(), &[rows.len() / no, no])
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(time_sensitivities, m)?)?;
        m.add_class::<PyRateDerivs>()?;
        m.add_function(wrap_pyfunction!(gillespie_steps, m)?)
    }
}
#[cfg(feature = "python")]
pub use py::register;

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> { v.iter().map(|x| x.to_string()).collect() }

    // S1 -> S2 (k1*S1/(Km+S1)), S2 -> (k2*S2), volume 2
    fn mm() -> Model {
        Model::new(s(&["S1", "S2"]), vec![5.0, 0.0], vec![2.0, 2.0], s(&["J1", "J2"]),
                   s(&["k1*S1/(Km+S1)", "k2*S2*(1+0*time) + k1*Km"]), vec![-1.0, 0.0, 1.0, -1.0],
                   s(&["k1", "Km", "k2"]), vec![2.0, 0.5, 0.3], Rules::default()).unwrap()
    }

    /// The adjoint gradient of G = sum_t c_t . x(t) agrees with the forward sensitivities' (three parameters and an
    /// initial value), and the transposed solve inverts A^T.
    #[test]
    fn adjoint_matches_forward_sensitivities() {
        let m = mm();
        let nx = m.nx;
        let times: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let c: Vec<f64> = (0..times.len() * nx).map(|i| 0.3 + ((i * 7) % 5) as f64 * 0.4 - 0.8 * (i % 2) as f64).collect();
        let (_, sv) = time_sens(&m, &[], &[], &times, &[Key::Par(0), Key::Par(1), Key::Par(2), Key::Spec(0)], 1e-11, 1e-15, 0).unwrap();
        let fwd: Vec<f64> = (0..4).map(|q| (0..times.len()).map(|t| (0..nx).map(|i| c[t * nx + i] * sv[(t * 4 + q) * nx + i]).sum::<f64>()).sum()).collect();
        let setup = sens_setup(&m, &[0, 1, 2]);
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        w.traj = Some(Box::default());
        let mut x = vec![0.0; times.len() * nx];
        assert!(m.simulate(&mut w, &times, 1e-11, 1e-15, &(0..nx as u32).collect::<Vec<_>>(), &mut x));
        let (mut lam0, mut quad) = (vec![0.0; nx], vec![0.0; 3]);
        assert!(m.adjoint_backward(&mut w, &setup, &times, &c, 1e-11, &[], &mut lam0, &mut quad));
        let adj = [quad[0], quad[1], quad[2], lam0[0]];
        for q in 0..4 {
            assert!((adj[q] - fwd[q]).abs() < 1e-7 * (1.0 + fwd[q].abs()), "q{q}: adjoint {} forward {}", adj[q], fwd[q]);
        }
    }

    /// With events at fixed times (one between output times assigning S1 = S1 + k2 S2, one at an output time
    /// halving S2; each alone, then both), the adjoint gradient of G = sum_t c_t . x(t) agrees with the forward
    /// sensitivities' (which agreed with a finite difference in k2 to 2e-9).
    #[test]
    fn adjoint_matches_forward_sensitivities_with_events() {
        let ev = |trig: &str, tg: &str, f: &str| crate::model::EventDef { trigger: trig.into(), delay: None, priority: None,
            assign: vec![(tg.into(), f.into())], initial_value: true, persistent: true, use_trigger_values: false, div: vec![], rescale: vec![] };
        for evs in [vec![ev("time >= 2.5", "S1", "S1 + k2*S2")], vec![ev("time >= 4", "S2", "0.5*S2")],
                    vec![ev("time >= 2.5", "S1", "S1 + k2*S2"), ev("time >= 4", "S2", "0.5*S2")]] {
        let m = Model::new(s(&["S1", "S2"]), vec![5.0, 0.0], vec![2.0, 2.0], s(&["J1", "J2"]),
                           s(&["k1*S1/(Km+S1)", "k2*S2*(1+0*time) + k1*Km"]), vec![-1.0, 0.0, 1.0, -1.0],
                           s(&["k1", "Km", "k2"]), vec![2.0, 0.5, 0.3],
                           Rules { events: evs, ..Default::default() }).unwrap();
        assert!(m.adjoint_supported());
        let nx = m.nx;
        let times: Vec<f64> = (0..7).map(|i| i as f64).collect();
        let c: Vec<f64> = (0..times.len() * nx).map(|i| 0.3 + ((i * 7) % 5) as f64 * 0.4 - 0.8 * (i % 2) as f64).collect();
        let outs: Vec<u32> = (0..nx as u32).collect();
        let (rtol, atol) = (1e-11, 1e-15);
        // forward: directions k1, Km, k2 and S1's initial value
        let setup = std::sync::Arc::new(sens_setup(&m, &[0, 1, 2]));
        let nd = 4;
        let mut st = m.sens_state(setup.clone(), nd);
        for f in 0..3 { st.c[f * 3 + f] = 1.0; }
        st.s[3 * nx] = 1.0;
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        w.sens = Some(Box::new(st));
        let mut x = vec![0.0; times.len() * nx];
        assert!(m.simulate_sens(&mut w, &times, rtol, atol, &outs, &mut x));
        let so = &w.sens.as_deref().unwrap().out;
        let fwd: Vec<f64> = (0..nd).map(|f| (0..times.len()).map(|t| (0..nx).map(|i| c[t * nx + i] * so[(t * nd + f) * nx + i]).sum::<f64>()).sum()).collect();
        // adjoint
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        w.traj = Some(Box::default());
        let mut x2 = vec![0.0; times.len() * nx];
        assert!(m.simulate(&mut w, &times, rtol, atol, &outs, &mut x2));
        let (mut lam0, mut quad) = (vec![0.0; nx], vec![0.0; 3]);
        assert!(m.adjoint_backward(&mut w, &setup, &times, &c, rtol, &vec![false; m.n_comparisons()], &mut lam0, &mut quad));
        let adj = [quad[0], quad[1], quad[2], lam0[0]];
        // measured 1e-11 to 1e-9 relative (a cut step's polynomial read about the wrong time gave 1e-6 to 1e-4)
        for q in 0..4 {
            assert!((adj[q] - fwd[q]).abs() < 1e-8 * (1.0 + fwd[q].abs()), "q{q}: adjoint {} forward {} (all: {adj:?} vs {fwd:?})", adj[q], fwd[q]);
        }
        }
    }

    #[test]
    fn rate_derivs_match_finite_difference() {
        let m = mm();
        let rd = RateDerivs::new(&m);
        let (v, d) = rd.eval(&m, &[], &[], 0.0);
        assert!((v[0] - 2.0 * 5.0 / 5.5).abs() < 1e-14);
        let nz = m.nx + m.pnames.len();
        for k in 0..nz {
            let key = if k < m.nx { Key::Spec(k) } else { Key::Par(k - m.nx) };
            let base = if k < m.nx { m.init[k] } else { m.pvals[k - m.nx] };
            let h = 1e-6 * base.abs().max(1e-3);
            let (vp, _) = rd.eval(&m, &[key], &[base + h], 0.0);
            let (vm, _) = rd.eval(&m, &[key], &[base - h], 0.0);
            for j in 0..m.nv {
                let fd = (vp[j] - vm[j]) / (2.0 * h);
                assert!((d[j * nz + k] - fd).abs() < 1e-6 * (1.0 + fd.abs()), "j {j} k {k}: {} vs {fd}", d[j * nz + k]);
            }
        }
    }

    #[test]
    fn sensitivities_match_finite_difference() {
        let m = mm();
        let times: Vec<f64> = (0..6).map(|i| i as f64).collect();
        let (x, sv) = time_sens(&m, &[], &[], &times, &[Key::Par(0), Key::Par(1), Key::Par(2), Key::Spec(0)], 1e-10, 1e-14, 0).unwrap();
        for q in 0..4 {
            let (key, p0) = if q < 3 { (Key::Par(q), m.pvals[q]) } else { (Key::Spec(0), m.init[0]) };
            let h = 1e-5 * p0;
            let run = |p: f64| time_sens(&m, &[key], &[p], &times, &[], 1e-12, 1e-16, 0).unwrap().0;
            let (xp, xm) = (run(p0 + h), run(p0 - h));
            for i in 0..times.len() * m.nx {
                let fd = (xp[i] - xm[i]) / (2.0 * h);
                let (t, st) = (i / m.nx, i % m.nx);
                let a = sv[(t * 4 + q) * m.nx + st];
                assert!((a - fd).abs() < 1e-5 * (1.0 + fd.abs()), "p{q} t{t} x{st}: {a} vs {fd} (x {})", x[i]);
            }
        }
    }

    /// A model at its steady state: the state never moves, so its error alone would allow any step, but the
    /// sensitivities relax over time. S' = a - b S from S = a / b: dS/da = (1 - e^{-b t}) / b.
    #[test]
    fn sensitivities_from_a_steady_state() {
        let m = Model::new(s(&["S"]), vec![2.0], vec![1.0], s(&["R1", "R2"]), s(&["a", "b*S"]), vec![1.0, -1.0],
                           s(&["a", "b"]), vec![1.0, 0.5], Rules::default()).unwrap();
        let times = [0.0, 1.0, 5.0, 100.0];
        let (_, sv) = time_sens(&m, &[], &[], &times, &[Key::Par(0)], 1e-6, 1e-12, 0).unwrap();
        for (t, a) in times.iter().zip(&sv) {
            let want = (1.0 - (-0.5 * t).exp()) / 0.5;
            assert!((a - want).abs() < 1e-5 * (1.0 + want), "t {t}: {a} vs {want}");
        }
    }

    /// A rate stepping with ceil(p S) and floor(q time): the exact derivative of each step is 0, but the parameters
    /// move the times the steps happen. Against central differences, away from the step times.
    #[test]
    fn sensitivities_through_ceil_and_floor() {
        let m = Model::new(s(&["S", "P"]), vec![1.0, 0.0], vec![1.0, 1.0], s(&["R", "F"]),
                           s(&["factorial(ceil(p*S))/k", "floor(q*time)"]), vec![-1.0, 0.0, 1.0, 1.0],
                           s(&["p", "k", "q"]), vec![3.7, 25.0, 1.3], Rules::default()).unwrap();
        let times: Vec<f64> = (0..8).map(|i| 0.45 * i as f64).collect();
        let keys: Vec<Key> = (0..3).map(Key::Par).collect();
        let (_, sv) = time_sens(&m, &[], &[], &times, &keys, 1e-10, 1e-13, 0).unwrap();
        for (q, p0) in [3.7, 25.0, 1.3].into_iter().enumerate() {
            let h = 1e-5 * p0;
            let run = |p: f64| time_sens(&m, &[Key::Par(q)], &[p], &times, &[], 1e-12, 1e-14, 0).unwrap().0;
            let (xp, xm) = (run(p0 + h), run(p0 - h));
            for i in 0..times.len() * m.nx {
                let fd = (xp[i] - xm[i]) / (2.0 * h);
                let a = sv[(i / m.nx * 3 + q) * m.nx + i % m.nx];
                assert!((a - fd).abs() < 1e-5 * (1.0 + fd.abs()), "p{q} t{} x{}: {a} vs {fd}", times[i / m.nx], i % m.nx);
            }
        }
    }

    #[test]
    fn sensitivity_time_derivative() {
        let m = mm();
        let times: Vec<f64> = (0..41).map(|i| i as f64 * 0.1).collect();
        let (_, s0) = time_sens(&m, &[], &[], &times, &[Key::Par(0)], 1e-12, 1e-16, 0).unwrap();
        let (_, s1) = time_sens(&m, &[], &[], &times, &[Key::Par(0)], 1e-12, 1e-16, 1).unwrap();
        for t in 1..40 {
            for i in 0..m.nx {
                let fd = (s0[(t + 1) * m.nx + i] - s0[(t - 1) * m.nx + i]) / 0.2;
                assert!((s1[t * m.nx + i] - fd).abs() < 1e-3 * (1.0 + fd.abs()), "t{t} x{i}: {} vs {fd}", s1[t * m.nx + i]);
            }
        }
    }

    /// Runs the deep case `name` in a child test process, so a stack overflow (which aborts) fails this test
    /// instead of killing the run.
    fn in_child(name: &str) -> Option<String> {
        let st = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "sens::tests::deep_sensitivities_do_not_overflow", "--test-threads=1"])
            .env("RRN_DEEP_CASE", name)
            .output().unwrap();
        (!st.status.success()).then(|| format!("{name}: {:?}\n{}", st.status, String::from_utf8_lossy(&st.stderr)))
    }

    /// f on a thread with a 2 MB stack, the default for test threads and rayon workers.
    fn small_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new().stack_size(2 << 20).spawn(f).unwrap().join().unwrap();
    }

    /// One species in n reactions (a cofactor of a genome-scale network): d X / d k0.
    fn cofactor(n: usize) {
        let ks: Vec<String> = (0..n).map(|j| format!("k{j}")).collect();
        let m = Model::new(s(&["X"]), vec![1.0], vec![1.0], (0..n).map(|j| format!("R{j}")).collect(),
                           ks.iter().map(|k| format!("{k}*X")).collect(), vec![-1.0; n], ks, vec![1e-4; n],
                           Rules::default()).unwrap();
        let (_, sv) = time_sens(&m, &[], &[], &[0.0, 1.0], &[Key::Par(0)], 1e-8, 1e-12, 0).unwrap();
        assert!(sv[1] < 0.0 && sv[1].is_finite(), "{}", sv[1]);
    }

    /// One rate law that is a flat sum of n terms: d X / d k0.
    fn flat_sum(n: usize) {
        let ks: Vec<String> = (0..n).map(|j| format!("k{j}")).collect();
        let v = ks.iter().map(|k| format!("{k}*X")).collect::<Vec<_>>().join(" + ");
        let m = Model::new(s(&["X"]), vec![1.0], vec![1.0], s(&["R"]), vec![v], vec![-1.0], ks, vec![1e-4; n],
                           Rules::default()).unwrap();
        let (_, sv) = time_sens(&m, &[], &[], &[0.0, 1.0], &[Key::Par(0)], 1e-8, 1e-12, 0).unwrap();
        assert!(sv[1] < 0.0 && sv[1].is_finite(), "{}", sv[1]);
    }

    #[test]
    fn deep_sensitivities_do_not_overflow() {
        match std::env::var("RRN_DEEP_CASE").as_deref() { // in the child process
            Ok("cofactor") => return small_stack(|| cofactor(3_000)),
            Ok("flat_sum_sens") => return small_stack(|| flat_sum(6_000)),
            Ok("flat_sum_build") => return small_stack(|| flat_sum(15_000)),
            Ok(x) => panic!("RRN_DEEP_CASE: {x}?"),
            Err(_) => {}
        }
        let fails: Vec<String> = ["cofactor", "flat_sum_sens", "flat_sum_build"].into_iter().filter_map(in_child).collect();
        assert!(fails.is_empty(), "{}", fails.join("\n"));
    }

    #[test]
    fn ssa_steps_mean() {
        // S1 -> S2 -> : E[S1(t)] = S1_0 exp(-k t) for linear decay
        let m = Model::new(s(&["S"]), vec![10.0], vec![1.0], s(&["R"]), s(&["k*S"]), vec![-1.0],
                           s(&["k"]), vec![1.0], Rules::default()).unwrap();
        let (n, mut acc) = (4000, 0.0);
        for i in 0..n {
            let mut w = m.work();
            m.load(&mut w, &[], &[]);
            let r = m.gillespie_steps(&mut w, 0.0, 1.0, i, &[0], 100_000).unwrap();
            let (t, x): (Vec<f64>, Vec<f64>) = (r.iter().step_by(2).copied().collect(), r.iter().skip(1).step_by(2).copied().collect());
            assert!(x.windows(2).take(x.len() - 2).all(|w| w[1] == w[0] - 1.0)); // one firing per row
            assert_eq!(t[0], 0.0);
            assert_eq!(*t.last().unwrap(), 1.0);
            assert!(t.windows(2).all(|w| w[1] >= w[0]));
            acc += x[x.len() - 1];
        }
        let (mean, ex) = (acc / n as f64, 10.0 * (-1.0f64).exp());
        let se = (ex * (1.0 - (-1.0f64).exp()) / n as f64).sqrt();
        assert!((mean - ex).abs() < 4.0 * se, "{mean} vs {ex}");
    }
}
