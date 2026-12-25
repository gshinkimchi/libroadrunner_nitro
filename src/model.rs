//! Reaction-network model: conservation analysis, damped Newton steady state, BDF and Rodas4 integrators
//! with root-located events, Gillespie SSA and per-sample MCA. All per-sample work happens in a
//! preallocated `Work`; nothing allocates in the inner loops.
//!
//! State x = [floating species (concentrations) | parameters promoted to state by rate rules].
//! Rate rules are pseudo-reactions: v = [reaction rates | rate-rule rhs], and the generalized
//! stoichiometry (nx x nv) carries a unit entry per rate rule, so steady state, conservation and
//! the Jacobian treat them uniformly. Every tape uses the register layout [x | params | time | ...].
use crate::expr::{children, parse, Dag, Op, Tape};
use std::sync::Mutex;
use std::collections::HashMap;

mod adjoint;
mod dae;
mod events;
mod integrate;
mod linalg;
mod mca;
mod sens;
mod simulate;
mod ssa;
mod steady;
use integrate::*;
use linalg::*;
pub use adjoint::Traj;
pub(crate) use integrate::BDF_BELOW_RTOL;
pub use simulate::Rows;
pub use steady::NewtonOpts;
pub use mca::ReducedLu;

/// Rules and events on top of the reaction network. Formulas use species/parameter ids and `time`.
#[derive(Default)]
pub struct Rules {
    /// (target, d/dt formula). Target is a reaction-less species (formula in concentration/time)
    /// or a parameter, which then becomes ODE state.
    pub rate: Vec<(String, String)>,
    /// (id, formula): output-only variables.
    pub assign: Vec<(String, String)>,
    pub events: Vec<EventDef>,
    /// delay(expr, tau) calls: (parameter holding the delayed value, expr, tau, expr before the run).
    /// The parameter is refilled with expr at time t - tau before every evaluation, from the run's
    /// history; before the run starts, with the last formula at the initial state and time t - tau.
    /// Inner delays come first (an expr or tau may use an earlier delay's parameter).
    pub delays: Vec<(String, String, String, String)>,
    /// rate-rule targets that are algebraic: their formula is a residual held at 0 (mass 0), so the
    /// model is a DAE and time courses go through diffsol's BDF
    pub algebraic: Vec<String>,
}

/// State history of the current run for delay(): (t, state, d state/dt) at accepted steps, and
/// scratch registers of the delay tape.
#[derive(Default)]
pub struct Hist { t: Vec<f64>, y: Vec<f64>, f: Vec<f64>, rd: Mutex<Vec<f64>>, yt: Mutex<Vec<f64>>, rs: Mutex<Vec<f64>> }

impl Hist {
    pub fn clear(&mut self) { self.t.clear(); self.y.clear(); self.f.clear(); }

    /// The recorded series (t, y, f), taken out (a reload clears them; a continued run puts them back).
    pub fn save(&mut self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (std::mem::take(&mut self.t), std::mem::take(&mut self.y), std::mem::take(&mut self.f))
    }
    pub fn restore(&mut self, s: (Vec<f64>, Vec<f64>, Vec<f64>)) { (self.t, self.y, self.f) = s; }
    /// The recorded series (t, y, f), borrowed.
    pub fn series(&self) -> [&[f64]; 3] { [&self.t, &self.y, &self.f] }

    pub(crate) fn snapshot(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (self.t.clone(), self.y.clone(), self.f.clone())
    }

    /// State at tp into out (Hermite between recorded points; before the first: the first; after the
    /// last: linear to (t_now, s_now)).
    fn state_at(&self, tp: f64, s_now: &[f64], t_now: f64, out: &mut [f64]) {
        let (n, nx) = (self.t.len(), s_now.len());
        if n == 0 || tp >= t_now { out.copy_from_slice(s_now); return; }
        if tp <= self.t[0] { out.copy_from_slice(&self.y[..nx]); return; }
        let last = n - 1;
        if tp >= self.t[last] {
            let (ta, ya) = (self.t[last], &self.y[last * nx..]);
            let th = if t_now > ta { (tp - ta) / (t_now - ta) } else { 1.0 };
            for i in 0..nx { out[i] = ya[i] + th * (s_now[i] - ya[i]); }
            return;
        }
        let i = self.t.partition_point(|&x| x <= tp) - 1; // t[i] <= tp < t[i+1]
        let (ta, tb) = (self.t[i], self.t[i + 1]);
        let (ya, yb) = (&self.y[i * nx..(i + 1) * nx], &self.y[(i + 1) * nx..(i + 2) * nx]);
        let (fa, fb) = (&self.f[i * nx..(i + 1) * nx], &self.f[(i + 1) * nx..(i + 2) * nx]);
        let h = tb - ta;
        let u = (tp - ta) / h;
        let (h00, h10, h01, h11) = ((1.0 + 2.0 * u) * (1.0 - u).powi(2), u * (1.0 - u).powi(2), u * u * (3.0 - 2.0 * u), u * u * (u - 1.0));
        for k in 0..nx { out[k] = h00 * ya[k] + h10 * h * fa[k] + h01 * yb[k] + h11 * h * fb[k]; }
    }

    /// Time derivative of `state_at`'s interpolant at tp (from the right at a recorded point); 0 before the
    /// first recorded point, where the state is constant, and from the last one on.
    fn slope_at(&self, tp: f64, out: &mut [f64]) {
        let (n, nx) = (self.t.len(), out.len());
        if n == 0 || tp < self.t[0] || tp >= self.t[n - 1] { out.fill(0.0); return; }
        let i = self.t.partition_point(|&x| x <= tp) - 1;
        let h = self.t[i + 1] - self.t[i];
        let u = (tp - self.t[i]) / h;
        let (d0, d10, d11) = (6.0 * u * (u - 1.0) / h, (1.0 - u) * (1.0 - 3.0 * u), u * (3.0 * u - 2.0));
        let (a, b) = (i * nx, (i + 1) * nx);
        for k in 0..nx { out[k] = d0 * (self.y[a + k] - self.y[b + k]) + d10 * self.f[a + k] + d11 * self.f[b + k]; }
    }
}

#[derive(Clone)]
pub struct EventDef {
    pub trigger: String,
    pub assign: Vec<(String, String)>, // (species/parameter id, formula); species in concentration
    pub delay: Option<String>,
    pub priority: Option<String>,
    pub initial_value: bool,
    pub persistent: bool,
    pub use_trigger_values: bool,
    /// per assignment (or empty): a formula the value is divided by at execution time (an amount set
    /// with trigger-time values becomes a concentration with the volume when the event executes)
    pub div: Vec<Option<String>>,
    /// (state, its compartment's volume formula): concentrations scaled by V_before / V_after when the
    /// event executes, so amounts survive a compartment the event resizes
    pub rescale: Vec<(String, String)>,
}

/// Event compiled to registers of the aux tape; assignment targets are registers (< nx: state).
struct Event { trig: u32, delay: Option<u32>, prio: Option<u32>, asg: Vec<(u32, u32)>, div: Vec<Option<u32>>, rescale: Vec<(u32, u32)>, init: bool, persistent: bool, uvftt: bool }

pub struct Model {
    pub event_src: Vec<EventDef>, // events as given (sensitivity models re-use them)
    pub species: Vec<String>,
    pub reactions: Vec<String>,
    pub pnames: Vec<String>,
    pub state_ids: Vec<String>,
    pub outputs: Vec<(String, u32)>, // output id -> aux register
    keymap: HashMap<String, Key>,
    outmap: HashMap<String, u32>,
    pub init: Vec<f64>,   // nx
    pub vol: Vec<f64>,    // nx (1 for promoted parameters)
    pub pvals: Vec<f64>,
    pub stoich: Vec<f64>, // generalized, nx x nv row-major
    pub ns: usize,
    pub nr: usize,
    pub nx: usize,
    pub nv: usize,
    rates: Tape,          // outs: v
    full: Tape,           // outs: v, jacobian entries, dv/dt entries, dv/d(delayed value) entries
    aux: Tape,            // outs: assignment rules, rates, event expressions
    dtape: Tape,          // outs: per delay, tau then expr
    alg: Vec<bool>,       // per state: algebraic (mass 0)
    dly: Vec<(u32, u32, u32, u32)>, // per delay: (parameter index, tau, expr, expr-before-start registers) in dtape
    dslope: Tape,         // outs: partial derivatives of the dtape formulas, as dparts lists them
    dparts: Vec<[Vec<(Wrt, u32)>; 3]>, // per delay: the nonzero partials (register in dslope) of tau, expr, expr-before-start
    events: Vec<Event>,
    comps: Vec<u32>, // aux registers of the comparisons, floors and ceilings inside triggers and rate laws: a step is cut where any changes
    tbreak: Vec<u32>, // aux registers of time breakpoints in rate laws (`piecewise(x, time > t1, 0)`): steps stop there
    draws: bool,     // some formula has a distrib draw (normal(...), ...)
    eq_trig: bool,   // a trigger tests equality (`time == 20`): steps also stop at output times, as libroadrunner's
    col: Vec<Vec<(u32, f64)>>, // per reaction: (species, N_ij), for SSA
    jac: Vec<(u32, u32)>, // (rate j, state k) for each jacobian entry
    dt: Vec<u32>,         // reactions with explicit time dependence
    ddly: Vec<(u32, u32)>, // (rate j, delay q) for each dv/d(delayed value) entry
    nz: Vec<(u32, u32, f64)>, // (state i, rate j, N_ij / V_i)
    jfull: Vec<(u32, u32, f64)>, // J = diag(1/V) N E as (dst, jac entry, coef)
    sp: SparseLu,
    // conservation: S_dep = sum_b lc[d] * x_b + tc_d (concentrations)
    pub indep: Vec<usize>,
    pub dep: Vec<usize>,
    pub l0: Vec<f64>, // ndep x ni amount link coefficients
    lc: Vec<Vec<(u32, f64)>>,
    nzr: Vec<(u32, u32, f64)>,   // reduced residual f_a = sum N_ij v_j / V_i, i = indep[a]
    jred: Vec<(u32, u32, f64)>,  // reduced jacobian (dst, jac entry, coef)
    jcells: Vec<u32>,     // the cells jred fills, each once, in order
    mca_c: Option<Cons>, // species-only conservation for MCA when there are rate rules
}

/// What a delay formula is differentiated by: a state, time, or the value of an earlier delay.
#[derive(Clone, Copy)]
enum Wrt { State(u32), Time, Delay(u32) }

struct Cons { indep: Vec<usize>, dep: Vec<usize>, l0: Vec<f64>, lc: Vec<Vec<(u32, f64)>>,
              nzr: Vec<(u32, u32, f64)>, jred: Vec<(u32, u32, f64)> }

#[derive(Clone, Copy)]
pub enum Key { Par(usize), Spec(usize) }

pub struct Work {
    rr: Vec<f64>, // registers of the rates-only tape
    rf: Vec<f64>, // registers of the full tape
    pub v: Vec<f64>,
    ev: Vec<f64>,
    pub s: Vec<f64>,
    jr: Vec<f64>, piv: Vec<usize>,
    // shared scratch states
    yn: Vec<f64>, dy: Vec<f64>, f0: Vec<f64>,
    // events / outputs / ssa
    ra: Vec<f64>, // registers of the aux tape
    y0: Vec<f64>, // last step start
    prev: Vec<bool>, // trigger value at the current time
    prevc: Vec<f64>, // value of each watched comparison or step function (`comps`) at the current time
    pend: Vec<(f64, usize, Vec<f64>)>, // (execution time, event, values if fixed at trigger time)
    tmp: Vec<f64>,
    bdf: Bdf,
    pub hist: Hist,
    rng: Rng, // ties between simultaneous events of equal priority are broken at random (SBML L3)
    /// per-state multiplier of the absolute tolerance (roadrunner scales atol by initial values)
    pub atol_scale: Vec<f64>,
    /// solver counters since the last reset: [BDF steps, Rodas4 steps, rejected steps, BDF->Rodas4 switches]
    pub stats: [usize; 4],
    pub ctl: Ctl,
    /// variable-step output (ctl.var): (times, rows of outs)
    pub rows: (Vec<f64>, Vec<f64>),
    /// forward sensitivities integrated with the state (`simulate_sens`)
    pub sens: Option<Box<SensState>>,
    /// set: `simulate` records every BDF step's interpolant here, for `adjoint_backward`
    pub traj: Option<Box<adjoint::Traj>>,
    /// `locate`: the last time before the located change (the other end of the bracket)
    loc_lo: f64,
    // used only by steady.rs
    tc: Vec<f64>,
    x: Vec<f64>, xt: Vec<f64>, dx: Vec<f64>, f: Vec<f64>,
    sbak: Vec<f64>, // steady_state: the integrated state, restored when Newton fails from it
    // used only by integrate.rs (Rodas4 stages and dense output; LU of the Newton matrix, also BDF's)
    fx: Vec<f64>, dslopes: Vec<f64>, k: [Vec<f64>; 6], jf: Vec<f64>, pivf: Vec<usize>,
    lo: Vec<(u32, u32, f64)>, up: Vec<(u32, u32, f64)>,
    d1: Vec<f64>, d2: Vec<f64>, // dense output coefficients
    // used only by mca.rs
    xm: Vec<f64>,
    // used only by ssa.rs
    amt: Vec<f64>, // SSA amounts
}

/// Parameter derivatives of the rates, for forward sensitivities (crate::sens::sens_setup): one tape giving every
/// nonzero d v_j / d p_{ks[q]} from registers [x | params | time]; `at[m]` = (j, q) of output m.
/// `sw`: per watched comparison a < b (Model::watched_comparisons, in order), g = a - b and its nonzero derivatives,
/// one tape over the same registers; `sw_at[m]` = (comparison, what) of each derivative output after the g values,
/// what = state i, nx + q for parameter ks[q], or u32::MAX for time.
pub struct SensSetup {
    pub ks: Vec<usize>, pub(crate) tape: Tape, pub(crate) at: Vec<(u32, u32)>,
    pub(crate) sw: Tape, pub(crate) sw_at: Vec<(u32, u32)>,
    /// events: (event, assignment index (in the event's assignments), what) of each derivative of an assigned value
    /// on the switch tape after the comparisons' (what: a state index, nx + a direction parameter index, or
    /// u32::MAX for time)
    pub(crate) ev_at: Vec<(u32, u32, u32)>,
    /// some event assigns a direction parameter: the coefficients c jump there, and are recorded at output times
    pub(crate) c_moves: bool,
    /// events resizing compartments: (event, rescale index, what) of each derivative of a rescaled state's volume
    /// formula on the switch tape after the assignments' (what as in ev_at)
    pub(crate) rs_at: Vec<(u32, u32, u32)>,
}

/// Forward sensitivities along `nd` directions, integrated with the state by its BDF steps (the staggered direct
/// method, as CVODES): direction f solves ds/dt = J(x) s + sum_q c[f][q] df/dp_{ks[q]}, after each accepted state
/// step with the same step size and order: one linear solve per direction with one factorization of
/// (1/c) I - J(x_n) per step. How far the sensitivities shorten the state's steps: `errcon`.
pub struct SensState {
    setup: std::sync::Arc<SensSetup>,
    pub nd: usize,
    /// nd x nx: s(t0) on entry, the current sensitivities during a run
    pub s: Vec<f64>,
    /// nd x len(ks): the direction coefficients d p_{ks[q]} / d theta_f, set before a run; an event that assigns
    /// parameter ks[q] changes its column during the run (piecewise constant)
    pub c: Vec<f64>,
    /// after a run: s at every output time, len(times) x nd x nx
    pub out: Vec<f64>,
    /// after a run in which c can move (an event assigns a direction parameter): c at every output time,
    /// len(times) x nd x len(ks); empty otherwise
    pub out_c: Vec<f64>,
    nk: usize,
    ds: Vec<f64>, // nd x (BDF_MAX + 3) x nx: BDF differences per direction
    pt: Vec<f64>, // parameter-tape registers
    jf: Vec<f64>, piv: Vec<usize>, lo: Vec<(u32, u32, f64)>, up: Vec<(u32, u32, f64)>,
    // per direction: predictor, psi, right-hand side / correction (nd x nx each), rate derivatives (nd x nv)
    yp: Vec<f64>, psi: Vec<f64>, r: Vec<f64>, b: Vec<f64>, wv: Vec<f64>, tmp: Vec<f64>,
    /// The sensitivities take the error test at the state's own tolerances (CVODES' errconS). Without it (the
    /// default) the state's steps stay as they are without sensitivities, so an objective is the same with and
    /// without its gradient, unless a sensitivity's error passes 1000 times the tolerances (relative to the size
    /// x / p of a sensitivity): a state at its steady state has no error of its own, and steps grown on it alone jump
    /// over the sensitivities' transients
    pub errcon: bool,
    // inverse error weights of the last step (nd x nx), and per direction the scale of its absolute tolerance
    wt: Vec<f64>, unit: Vec<f64>,
    // switches: switch-tape registers, g's derivatives (x, ks, t) of the flipped comparison
    swr: Vec<f64>, gx: Vec<f64>, gp: Vec<f64>,
    // the shift of the crossing time per direction (dtau/dp . c) at the last switch crossing, and that time: events
    // that execute at it jump by it as well
    dtau: Vec<f64>, dtau_t: f64,
    failed: bool,
}

/// libroadrunner integrator settings the solvers honour (0 / false: unset, as upstream). CVODE:
/// initial / minimum / maximum step size, maximum steps between outputs (mxstep), maximum BDF
/// order, a row per step (variable_step_size, at most max_rows rows), multi (multiple_steps: an
/// output time between steps reports the state at the end of the step past it). Gillespie: max_steps
/// (firings between outputs), nonneg (skip firings that would make an amount negative).
#[derive(Default, Clone, Copy, Debug)]
pub struct Ctl {
    pub h0: f64,
    pub hmin: f64,
    pub hmax: f64,
    pub max_steps: usize,
    pub max_order: usize,
    pub nonstiff: bool,
    pub var: bool,
    pub max_rows: usize,
    pub multi: bool,
    pub nonneg: bool,
}

impl Ctl {
    /// Step size h within [hmin, hmax].
    fn lim(&self, h: f64) -> f64 { let h = h.max(self.hmin); if self.hmax > 0.0 { h.min(self.hmax) } else { h } }
    // CV_ONE_STEP calls have their own step budget: each call takes at most one step.
    fn step_limit(&self) -> usize {
        if self.var || self.multi || self.max_steps == 0 { usize::MAX } else { self.max_steps }
    }
    /// Factor of a step size reduction from h, stopping at hmin; None (failure) if h is already there.
    fn shrink(&self, h: f64, fac: f64) -> Option<f64> { if h <= self.hmin { None } else { Some(fac.max(self.hmin / h)) } }
}

/// Variable-order (1-5) BDF state: scaled backward differences D (rows of nx), as scipy's BDF /
/// ode15s. order 0 = restart at the next step.
#[derive(Default)]
struct Bdf { d: Vec<f64>, order: usize, h: f64, t: f64, neq: usize, lu: bool, lufac: f64, crate_: f64, jev: Vec<f64>, sc: [Vec<f64>; 7],
             nlu: usize, jage: usize, defer: bool } // steps since LU / Jacobian; error failure in this step

/// x rounded to 12 significant digits (event times located by bisection snap to round times).
fn round12(x: f64) -> f64 { let sc = 10f64.powi(12 - x.abs().max(1e-300).log10().ceil() as i32); (x * sc).round() / sc }

/// xoshiro256++ seeded through splitmix64.
#[derive(Clone)]
pub struct Rng([u64; 4]);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        Rng(std::array::from_fn(|_| {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let x = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            let x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        }))
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = s[3].rotate_left(45);
        r
    }
    /// Uniform in (0, 1].
    pub fn unif(&mut self) -> f64 { ((self.next() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64) }
    pub fn next_u64(&mut self) -> u64 { self.next() }
}

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(species: Vec<String>, mut init: Vec<f64>, mut vol: Vec<f64>, reactions: Vec<String>,
               rates: Vec<String>, stoich: Vec<f64>, pnames: Vec<String>, pvals: Vec<f64>, x: Rules) -> Result<Model, String> {
        let (ns, nr, np) = (species.len(), reactions.len(), pnames.len());
        if init.len() != ns || vol.len() != ns { return Err("init/volumes length must equal number of species".into()); }
        if rates.len() != nr { return Err("rates length must equal number of reactions".into()); }
        if stoich.len() != ns * nr { return Err(format!("stoich must be {ns} x {nr}")); }
        if pvals.len() != np { return Err("param_names/param_values length mismatch".into()); }
        // rate-rule targets: reaction-less species rows, or parameters promoted to extra state
        let mut state_ids = species.clone();
        let mut rr_row = vec![];
        for (name, _) in &x.rate {
            let i = if let Some(i) = species.iter().position(|s| s == name) {
                if (0..nr).any(|j| stoich[i * nr + j] != 0.0) { return Err(format!("species '{name}' has a rate rule and reactions")); }
                i
            } else {
                let k = pnames.iter().position(|p| p == name).ok_or_else(|| format!("rate rule target '{name}' is not a species or parameter"))?;
                state_ids.push(name.clone()); init.push(pvals[k]); vol.push(1.0);
                state_ids.len() - 1
            };
            rr_row.push(i);
        }
        let (nx, nv) = (state_ids.len(), nr + x.rate.len());
        for a in &x.algebraic {
            if !x.rate.iter().any(|(n, _)| n == a) { return Err(format!("algebraic state '{a}' has no residual")); }
        }
        let alg: Vec<bool> = state_ids.iter().map(|s| x.algebraic.contains(s)).collect();
        let mut st = vec![0.0; nx * nv];
        for i in 0..ns { st[i * nv..i * nv + nr].copy_from_slice(&stoich[i * nr..(i + 1) * nr]); }
        for (q, &i) in rr_row.iter().enumerate() { st[i * nv + nr + q] = 1.0; }
        let stoich = st;

        let mut sym: HashMap<&str, Op> = HashMap::new();
        for (i, p) in pnames.iter().enumerate() { sym.insert(p, Op::Par(i as u32)); }
        for (i, s) in state_ids.iter().enumerate() {
            if sym.insert(s, Op::Var(i as u32)).is_some() && i < ns { return Err(format!("'{s}' is both a species and a parameter")); }
        }
        sym.entry("time").or_insert(Op::Time); // a model id named 'time' wins; the clock stays as __time__
        sym.insert("__time__", Op::Time);
        let mut dag = Dag::default();
        let p = |src: &str, what: &dyn std::fmt::Display, dag: &mut Dag| parse(src, dag, |n| sym.get(n).copied())
            .map_err(|e| format!("{what}: {e}"));
        let mut roots = Vec::with_capacity(nv);
        for (j, r) in rates.iter().enumerate() { roots.push(p(r, &format!("reaction {}", reactions[j]), &mut dag)?); }
        for (n, f) in &x.rate { roots.push(p(f, &format!("rate rule {n}"), &mut dag)?); }
        let (mut jac, mut dt, mut jroots, mut troots) = (vec![], vec![], vec![], vec![]);
        for (j, &r) in roots.iter().enumerate() {
            let mut has_t = false;
            for k in dag.deps(r, &mut has_t) {
                let d = dag.diff(r, Op::Var(k));
                if dag.val(d) != Some(0.0) { jac.push((j as u32, k)); jroots.push(d); }
            }
            if has_t {
                let d = dag.diff(r, Op::Time);
                if dag.val(d) != Some(0.0) { dt.push(j as u32); troots.push(d); }
            }
        }
        // delayed values: parameters refilled before every evaluation (never hoisted)
        let mut dly = vec![];
        let mut droots = vec![];
        for (pn, e, tau, pre) in &x.delays {
            let k = pnames.iter().position(|p| p == pn).ok_or_else(|| format!("delay parameter '{pn}' missing"))? as u32;
            droots.push(p(tau, &format!("delay time of {pn}"), &mut dag)?);
            droots.push(p(e, &format!("delayed expression of {pn}"), &mut dag)?);
            droots.push(p(pre, &format!("delayed expression of {pn}"), &mut dag)?);
            dly.push(k);
        }
        let dynp = dly.clone();
        let dtape = Tape::new_dyn(&dag, &droots, nx, np, &dynp);
        let o3 = |q: usize, i: usize| dtape.outs[3 * q + i];
        let dly: Vec<(u32, u32, u32, u32)> = dly.iter().enumerate().map(|(q, &k)| (k, o3(q, 0), o3(q, 1), o3(q, 2))).collect();
        let rates_tape = Tape::new_dyn(&dag, &roots, nx, np, &dynp);
        // a delayed value changes with time, so the rates that use it do too (Rodas4 needs their time derivative)
        let (mut ddly, mut qroots) = (vec![], vec![]);
        for (j, &r) in roots.iter().enumerate() {
            for (q, &k) in dynp.iter().enumerate() {
                let d = dag.diff(r, Op::Par(k));
                if dag.val(d) != Some(0.0) { ddly.push((j as u32, q as u32)); qroots.push(d); }
            }
        }
        let (mut dparts, mut sroots) = (vec![], vec![]);
        for q in 0..dynp.len() {
            dparts.push([0, 1, 2].map(|i| {
                let r = droots[3 * q + i];
                let states = dag.deps(r, &mut false).into_iter().map(|k| (Wrt::State(k), Op::Var(k)));
                let earlier = dynp[..q].iter().enumerate().map(|(e, &k)| (Wrt::Delay(e as u32), Op::Par(k)));
                let mut parts = vec![];
                for (w, op) in states.chain(earlier).chain([(Wrt::Time, Op::Time)]) {
                    let d = dag.diff(r, op);
                    if dag.val(d) != Some(0.0) { parts.push((w, sroots.len() as u32)); sroots.push(d); }
                }
                parts
            }));
        }
        let dslope = Tape::new_dyn(&dag, &sroots, nx, np, &dynp);
        for (_, o) in dparts.iter_mut().flatten().flatten() { *o = dslope.outs[*o as usize]; }
        let all: Vec<_> = roots.iter().chain(&jroots).chain(&troots).chain(&qroots).copied().collect();
        let full = Tape::new_dyn(&dag, &all, nx, np, &dynp);

        // aux tape: [assignment rules | reaction rates | per event: trigger, delay?, priority?, values]
        let mut aroots = vec![];
        for (n, f) in &x.assign { aroots.push(p(f, &format!("assignment rule {n}"), &mut dag)?); }
        aroots.extend_from_slice(&roots[..nr]);
        let mut evs = vec![];
        for (e, d) in x.events.iter().enumerate() {
            let what = format!("event {e}");
            let at = |f: &str, dag: &mut Dag, aroots: &mut Vec<u32>| -> Result<u32, String> {
                aroots.push(p(f, &what, dag)?); Ok(aroots.len() as u32 - 1)
            };
            let trig = at(&d.trigger, &mut dag, &mut aroots)?;
            let delay = d.delay.as_deref().map(|f| at(f, &mut dag, &mut aroots)).transpose()?;
            let prio = d.priority.as_deref().map(|f| at(f, &mut dag, &mut aroots)).transpose()?;
            let mut asg = vec![];
            for (tg, f) in &d.assign {
                let r = match sym.get(tg.as_str()) {
                    Some(Op::Var(i)) => *i,
                    Some(Op::Par(k)) => (nx + *k as usize) as u32,
                    _ => return Err(format!("event {e}: unknown assignment target '{tg}'")),
                };
                asg.push((r, at(f, &mut dag, &mut aroots)?));
            }
            let div = (0..asg.len()).map(|q| d.div.get(q).cloned().flatten().map(|f| at(&f, &mut dag, &mut aroots)).transpose())
                .collect::<Result<Vec<_>, _>>()?;
            let mut rescale = vec![];
            for (sn, vf) in &d.rescale {
                let Some(Op::Var(i)) = sym.get(sn.as_str()) else { return Err(format!("event {e}: '{sn}' is not a state")) };
                rescale.push((*i, at(vf, &mut dag, &mut aroots)?));
            }
            evs.push(Event { trig, delay, prio, asg, div, rescale, init: d.initial_value, persistent: d.persistent, uvftt: d.use_trigger_values });
        }
        // every comparison inside a trigger is watched on its own (as CVODE root functions): a step
        // can cross a whole window (t >= a && t <= b) with the trigger false at both ends
        let mut cmp = vec![];
        // So is every comparison inside a rate law (`piecewise(x, LECs + Capillaries < L, y)`), as libroadrunner's
        // piecewise triggers: the step stops at the switch and the integrator restarts there. A step across the
        // switch carries a jump h * df that the error test cannot pass when the state it feeds is near 0. floor and
        // ceil step the same way wherever their argument passes a whole number
        let mut stack: Vec<u32> = evs.iter().map(|e: &Event| aroots[e.trig as usize]).chain(roots.iter().copied()).collect();
        let mut seen = std::collections::HashSet::new();
        while let Some(nd) = stack.pop() {
            if !seen.insert(nd) { continue; }
            let op = dag.nodes[nd as usize];
            if matches!(op, Op::Lt(..) | Op::Le(..) | Op::Eq(..) | Op::Ne(..) | Op::Floor(_) | Op::Ceil(_)) { cmp.push(aroots.len() as u32); aroots.push(nd); }
            stack.extend(children(&op).iter().flatten());
        }
        // time breakpoints: a comparison of time with an expression of parameters only, inside a rate law
        // (or a rule it uses). A step can cross a short pulse (0.1 < time < 0.105) with the condition false
        // at both ends; steps stop at each such time instead (the expression is re-evaluated, events may
        // change parameters; never one with a random draw, which would consume the run's random stream)
        let draws = |n: u32| {
            let mut st = vec![n];
            while let Some(i) = st.pop() {
                let op = dag.nodes[i as usize];
                if matches!(op, Op::Rand(..)) { return true; }
                st.extend(children(&op).iter().flatten());
            }
            false
        };
        let mut tbk = vec![];
        let mut stack: Vec<u32> = roots.clone();
        let mut seen = std::collections::HashSet::new();
        while let Some(nd) = stack.pop() {
            if !seen.insert(nd) { continue; }
            let op = dag.nodes[nd as usize];
            if let Op::Lt(a, b) | Op::Le(a, b) | Op::Eq(a, b) | Op::Ne(a, b) = op {
                for (x, y) in [(a, b), (b, a)] {
                    let mut ht = false;
                    if matches!(dag.nodes[x as usize], Op::Time) && dag.deps(y, &mut ht).is_empty() && !ht && !draws(y) {
                        tbk.push(aroots.len() as u32);
                        aroots.push(y);
                    }
                }
            }
            stack.extend(children(&op).iter().flatten());
        }
        let aux = Tape::new_dyn(&dag, &aroots, nx, np, &dynp);
        let comps: Vec<u32> = cmp.iter().map(|&i| aux.outs[i as usize]).collect();
        let tbreak: Vec<u32> = tbk.iter().map(|&i| aux.outs[i as usize]).collect();
        let o = |i: u32| aux.outs[i as usize];
        for ev in &mut evs {
            ev.trig = o(ev.trig);
            ev.delay = ev.delay.map(o);
            ev.prio = ev.prio.map(o);
            for a in &mut ev.asg { a.1 = o(a.1); }
            for r in ev.div.iter_mut().flatten() { *r = o(*r); }
            for r in &mut ev.rescale { r.1 = o(r.1); }
        }
        let na = x.assign.len();
        let states: std::collections::HashSet<&str> = state_ids.iter().map(String::as_str).collect();
        let mut outputs: Vec<(String, u32)> = state_ids.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        outputs.extend(x.assign.iter().enumerate().map(|(q, (n, _))| (n.clone(), o(q as u32))));
        outputs.extend(reactions.iter().enumerate().map(|(j, n)| (n.clone(), o((na + j) as u32))));
        outputs.extend(pnames.iter().enumerate().filter(|(_, n)| !states.contains(n.as_str()))
            .map(|(k, n)| (n.clone(), (nx + k) as u32)));
        if !outputs.iter().any(|o| o.0 == "time") { outputs.push(("time".into(), (nx + np) as u32)); }
        outputs.push(("__time__".into(), (nx + np) as u32));
        let mut col = vec![vec![]; nr];
        for i in 0..ns { for j in 0..nr {
            let x = stoich[i * nv + j];
            if x != 0.0 { col[j].push((i as u32, x)); }
        }}

        let mut nz = vec![];
        for i in 0..nx { for j in 0..nv {
            let c = stoich[i * nv + j];
            if c != 0.0 { nz.push((i as u32, j as u32, if j < nr { c / vol[i] } else { c })); } // rate rules: already d(conc)/dt
        }}
        let at_rate = by_rate(&jac, nv);
        let mut jfull = vec![];
        for &(i, j, c) in &nz {
            for e in at_rate[j as usize]..at_rate[j as usize + 1] { jfull.push((i * nx as u32 + jac[e].1, e as u32, c)); }
        }

        let Cons { indep, dep, l0, lc, nzr, jred } = conservation(&stoich, nx, nv, nx, &vol, &nz, &jac);
        // MCA as roadrunner: species x reactions only, rate-rule states held at their steady value
        let mca_c = (nv != nr).then(|| conservation(&stoich, nx, nv, ns, &vol,
            &nz.iter().filter(|e| (e.0 as usize) < ns && (e.1 as usize) < nr).copied().collect::<Vec<_>>(), &jac));
        let mut keymap: HashMap<String, Key> = pnames.iter().enumerate().map(|(i, p)| (p.clone(), Key::Par(i))).collect();
        keymap.extend(state_ids.iter().enumerate().map(|(i, p)| (p.clone(), Key::Spec(i))));
        let outmap = outputs.iter().cloned().collect();
        // `time == 20` is true at one instant, which a step only meets by stopping there; libroadrunner integrates
        // from output time to output time, so its equality triggers fire at output times (COPASI agrees)
        let eq_trig = x.events.iter().any(|e| {
            let t = e.trigger.as_bytes();
            e.trigger.contains("==") || e.trigger.match_indices("eq(").any(|(i, _)| i == 0 || !(t[i - 1].is_ascii_alphanumeric() || t[i - 1] == b'_'))
        });
        let draws = [&full, &aux, &dtape].iter().any(|t| t.ins.iter().any(|(_, op)| matches!(op, Op::Rand(..))));
        let mut jcells: Vec<u32> = jred.iter().map(|e| e.0).collect();
        jcells.sort_unstable();
        jcells.dedup();
        Ok(Model { event_src: x.events, species, reactions, pnames, state_ids, outputs, keymap, outmap, init, vol, pvals, stoich, ns, nr, nx, nv,
                   sp: SparseLu::new(nx, jfull.iter().map(|e| e.0 as usize)),
                   rates: rates_tape, full, aux, dtape, dly, dslope, dparts, alg, events: evs, comps, tbreak, draws, eq_trig, col, jac, dt, ddly, nz, jfull, indep, dep, l0, lc, nzr, jred, jcells, mca_c })
    }

    pub fn ni(&self) -> usize { self.indep.len() }

    /// Keys are state ids (initial value) or parameters.
    pub fn resolve(&self, keys: &[String]) -> Result<Vec<Key>, String> {
        keys.iter().map(|k| self.keymap.get(k).copied().ok_or_else(|| format!("unknown parameter or species '{k}'"))).collect()
    }

    /// Output ids -> aux registers.
    pub fn output_regs(&self, ids: &[String]) -> Result<Vec<u32>, String> {
        ids.iter().map(|k| self.outmap.get(k).copied().ok_or_else(|| format!("unknown output '{k}'"))).collect()
    }

    pub fn has_events(&self) -> bool { !self.events.is_empty() }

    /// Start this thread's distrib draws from the Work's stream, as `simulate` does, so a run's draws follow
    /// the Work's seed. Models without draws leave w.rng (event tie-breaking) untouched.
    pub(crate) fn seed_draws(&self, w: &mut Work) { if self.draws { crate::rand::seed(w.rng.next_u64()) } }
    /// Does an event trigger test equality (`time == 20`)?
    pub fn has_equality_trigger(&self) -> bool { self.eq_trig }

    /// Any algebraic state (DAE): the SSA does not support these.
    pub fn has_algebraic(&self) -> bool { self.alg.contains(&true) }

    pub fn work(&self) -> Work {
        let (nx, nv, nr, ni) = (self.nx, self.nv, self.nr, self.ni());
        let z = |n| vec![0.0; n];
        let nev = self.jac.len() + self.dt.len() + self.ddly.len();
        Work {
            rr: self.rates.regs(), rf: self.full.regs(),
            v: z(nv), ev: z(nev), s: z(nx), tc: z(self.dep.len()),
            x: z(ni), xt: z(ni), dx: z(ni), f: z(ni), jr: z(ni * ni), piv: vec![0; ni.max(nx)],
            yn: z(nx), dy: z(nx), fx: z(nx), dslopes: vec![], f0: z(nx), k: std::array::from_fn(|_| z(nx)), jf: z(nx * nx), pivf: vec![0; nx],
            lo: vec![], up: vec![], xm: z(ni * nr),
            ra: self.aux.regs(), y0: z(nx), d1: z(nx), d2: z(nx), prev: vec![false; self.events.len()], prevc: vec![0.0; self.comps.len()],
            pend: vec![], tmp: vec![], sbak: z(nx), amt: z(nx), atol_scale: vec![1.0; nx], stats: [0; 4], ctl: Ctl::default(), rows: (vec![], vec![]), sens: None, traj: None, loc_lo: 0.0,
            bdf: Bdf { d: z((BDF_MAX + 3) * nx), jev: z(nev), sc: std::array::from_fn(|_| z(nx)), ..Default::default() },
            hist: Hist { rd: Mutex::new(self.dtape.regs()), yt: Mutex::new(z(nx)), rs: Mutex::new(self.dslope.regs()), ..Default::default() },
            rng: Rng::new(0x5eed_e7e7),
        }
    }

    /// Load base values + one sample row into the work registers and initial state.
    pub fn load(&self, w: &mut Work, keys: &[Key], row: &[f64]) {
        let (nx, np) = (self.nx, self.pnames.len());
        w.rr[nx..nx + np].copy_from_slice(&self.pvals);
        w.s.copy_from_slice(&self.init);
        for (k, &x) in keys.iter().zip(row) {
            match *k { Key::Par(i) => w.rr[nx + i] = x, Key::Spec(i) => w.s[i] = x }
        }
        w.hist.clear();
        let a = &w.rr[nx..nx + np];
        w.rf[nx..nx + np].copy_from_slice(a);
        w.ra[nx..nx + np].copy_from_slice(a);
        self.prep(w);
    }

    /// Re-evaluate the parameter-only parts of the tapes (after parameters change).
    fn prep(&self, w: &mut Work) {
        self.rates.prep(&mut w.rr);
        self.full.prep(&mut w.rf);
        self.aux.prep(&mut w.ra);
    }

    /// Seed the run's random stream (event ties, distrib draws): batches give each sample its own.
    pub fn reseed(&self, w: &mut Work, seed: u64) { w.rng = Rng::new(seed); }

    /// Current value of parameter k (events may have changed it).
    pub fn par_value(&self, w: &Work, k: usize) -> f64 { w.rr[self.nx + k] }

    // ------------------------------------------------------------ evaluation

    /// Rates only at (s, t) into v.
    #[inline]
    fn rates_at(&self, hs: &Hist, regs: &mut [f64], v: &mut [f64], s: &[f64], t: f64) {
        let (nx, np) = (self.nx, self.pnames.len());
        self.fill_delays(hs, regs, s, t);
        regs[..nx].copy_from_slice(s);
        regs[nx + np] = t;
        self.rates.run(regs);
        for (o, &r) in v.iter_mut().zip(&self.rates.outs) { *o = regs[r as usize]; }
    }

    /// Rates, jacobian entries, dv/dt and dv/d(delayed value) at (s, t).
    #[inline]
    fn full_at(&self, hs: &Hist, regs: &mut [f64], v: &mut [f64], ev: &mut [f64], s: &[f64], t: f64) {
        let (nx, np, nv) = (self.nx, self.pnames.len(), self.nv);
        self.fill_delays(hs, regs, s, t);
        regs[..nx].copy_from_slice(s);
        regs[nx + np] = t;
        self.full.run(regs);
        for (o, &r) in v.iter_mut().zip(&self.full.outs[..nv]) { *o = regs[r as usize]; }
        for (o, &r) in ev.iter_mut().zip(&self.full.outs[nv..]) { *o = regs[r as usize]; }
    }

    /// full_at for the solvers' Newton matrices: exact derivatives, except that a derivative which is not finite
    /// while its rate is finite is set to 0. A fractional power such as x^0.2 has an infinite (or 0 * inf = NaN)
    /// derivative only at x = 0, which the state leaves at once, and a single inf or NaN makes every step fail.
    /// When the rate itself is NaN the state is invalid (x^1.4 at a slightly negative x in a trial step): the NaN
    /// is kept, the factorization fails and the step shrinks. A large finite stand-in is worse than 0:
    /// BDF keeps a Jacobian for many steps, and a huge entry shrinks every Newton correction for that state, so
    /// the iteration passes its convergence test without converging (BIOMD0000000246, VIP^0.2 from VIP = 0).
    /// The public `jacobian` stays exact.
    fn full_at_solver(&self, hs: &Hist, regs: &mut [f64], v: &mut [f64], ev: &mut [f64], s: &[f64], t: f64) {
        self.full_at(hs, regs, v, ev, s, t);
        let (nj, nt) = (self.jac.len(), self.jac.len() + self.dt.len());
        for (q, x) in ev.iter_mut().enumerate() {
            if !x.is_finite() {
                let j = if q < nj { self.jac[q].0 } else if q < nt { self.dt[q - nj] } else { self.ddly[q - nt].0 } as usize;
                if v[j].is_finite() { *x = 0.0; }
            }
        }
    }

    /// Aux tape (rules, rates, event expressions) at (s, t).
    #[inline]
    fn aux_at(&self, hs: &Hist, regs: &mut [f64], s: &[f64], t: f64) {
        let (nx, np) = (self.nx, self.pnames.len());
        self.fill_delays(hs, regs, s, t);
        regs[..nx].copy_from_slice(s);
        regs[nx + np] = t;
        self.aux.run(regs);
    }

    /// delay(): write each delayed value (expr at t - tau, from the run's history) into its parameter.
    fn fill_delays(&self, hs: &Hist, regs: &mut [f64], s: &[f64], t: f64) {
        if self.dly.is_empty() { return; }
        let (nx, np) = (self.nx, self.pnames.len());
        let (mut rd, mut yt) = (hs.rd.lock().unwrap(), hs.yt.lock().unwrap());
        rd[nx..nx + np].copy_from_slice(&regs[nx..nx + np]);
        self.dtape.prep(&mut rd);
        for &(k, tr, er, pr) in &self.dly { // in order: later delays see the earlier ones' new values
            rd[..nx].copy_from_slice(s);
            rd[nx + np] = t;
            self.dtape.run(&mut rd);
            let tp = t - rd[tr as usize];
            let before = tp < hs.t.first().copied().unwrap_or(0.0);
            hs.state_at(tp, s, t, &mut yt);
            rd[..nx].copy_from_slice(&yt);
            rd[nx + np] = tp.min(t);
            self.dtape.run(&mut rd);
            let x = rd[if before { pr } else { er } as usize];
            regs[nx + k as usize] = x;
            rd[nx + k as usize] = x;
        }
    }

    /// Time derivative of every delayed value at (s, t) with the state s held, into out: the chain rule through
    /// expr(state(t - tau), t - tau), with d state/dt from the history's interpolant.
    /// regs: a register file whose parameters `fill_delays` has filled at (s, t).
    fn delay_slopes(&self, hs: &Hist, regs: &[f64], s: &[f64], t: f64, out: &mut Vec<f64>) {
        let (nx, np) = (self.nx, self.pnames.len());
        let (mut rd, mut yt, mut rs) = (hs.rd.lock().unwrap(), hs.yt.lock().unwrap(), hs.rs.lock().unwrap());
        rd[nx..nx + np].copy_from_slice(&regs[nx..nx + np]);
        rs[nx..nx + np].copy_from_slice(&regs[nx..nx + np]);
        self.dslope.prep(&mut rs);
        self.dtape.prep(&mut rd);
        let mut slope = vec![0.0; nx];
        out.clear();
        for (&(_, tr, _, _), [tau, expr, pre]) in self.dly.iter().zip(&self.dparts) {
            // d/dt of a formula: its partials (in rs) times the rates of change of what it reads
            let total = |rs: &[f64], parts: &[(Wrt, u32)], dy: &[f64], clock: f64, done: &[f64]| -> f64 {
                parts.iter().map(|&(w, r)| {
                    let x = match w { Wrt::State(k) => dy[k as usize], Wrt::Time => clock, Wrt::Delay(q) => done[q as usize] };
                    if x == 0.0 { 0.0 } else { x * rs[r as usize] }
                }).sum()
            };
            rd[..nx].copy_from_slice(s);
            rd[nx + np] = t;
            self.dtape.run(&mut rd);
            let tp = t - rd[tr as usize];
            slope.fill(0.0); // the current state is held
            let clock = if tau.is_empty() { 1.0 } else {
                rs[..nx].copy_from_slice(s);
                rs[nx + np] = t;
                self.dslope.run(&mut rs);
                1.0 - total(&rs, tau, &slope, 1.0, out)
            };
            hs.state_at(tp, s, t, &mut yt);
            hs.slope_at(tp, &mut slope);
            for x in &mut slope { *x *= clock; }
            rs[..nx].copy_from_slice(&yt);
            rs[nx + np] = tp.min(t);
            self.dslope.run(&mut rs);
            let before = tp < hs.t.first().copied().unwrap_or(0.0);
            let x = total(&rs, if before { pre } else { expr }, &slope, clock, out);
            out.push(if x.is_finite() { x } else { 0.0 });
        }
    }

    /// Record (t, w.s, d w.s/dt) in the delay history (delay models only).
    fn hist_push(&self, w: &mut Work, t: f64) {
        if self.dly.is_empty() { return; }
        let Work { rr, v, s, f0, hist, .. } = w;
        self.rates_at(hist, rr, v, s, t);
        self.rhs(v, f0);
        // same time twice (an event): both kept, the value just before the jump and the one after;
        // state_at brackets strictly-before times with the first and later times with the second
        hist.t.push(t);
        hist.y.extend_from_slice(s);
        hist.f.extend_from_slice(f0);
    }

    /// Smallest positive delay time at the current state (step-size cap for delay models).
    fn delay_cap(&self, w: &mut Work, t: f64) -> f64 {
        if self.dly.is_empty() { return f64::INFINITY; }
        let (nx, np) = (self.nx, self.pnames.len());
        let Work { rr, s, hist, .. } = w;
        let mut rd = hist.rd.lock().unwrap();
        rd[nx..nx + np].copy_from_slice(&rr[nx..nx + np]);
        rd[..nx].copy_from_slice(s);
        rd[nx + np] = t;
        self.dtape.run_all(&mut rd);
        self.dly.iter().map(|&(_, tr, _, _)| rd[tr as usize]).filter(|&x| x > 0.0).fold(f64::INFINITY, f64::min)
    }

    /// Full Jacobian d(dx/dt)/dx (nx x nx, row-major) at (w.s, t).
    pub fn jacobian(&self, w: &mut Work, t: f64, out: &mut [f64]) {
        let Work { rf, v, ev, s, hist, .. } = w;
        self.full_at(hist, rf, v, ev, s, t);
        out.fill(0.0);
        for &(d, e, c) in &self.jfull { out[d as usize] += c * ev[e as usize]; }
    }

    /// d state/dt (concentrations, state_ids order) at (w.s, t) from the loaded parameters.
    pub fn state_rates(&self, w: &mut Work, t: f64, out: &mut [f64]) {
        let Work { rr, v, s, hist, .. } = w;
        self.rates_at(hist, rr, v, s, t);
        self.rhs(v, out);
    }

    #[inline]
    fn rhs(&self, v: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let (mut r, mut acc) = (u32::MAX, 0.0); // nz is row-major: accumulate each row in a register
        for &(i, j, c) in &self.nz {
            if i != r { if r != u32::MAX { out[r as usize] = acc; } r = i; acc = 0.0; }
            acc += c * v[j as usize];
        }
        if r != u32::MAX { out[r as usize] = acc; }
    }

    /// dy/dt at (t, y) into out (full state, same units as `simulate`), via the rates-only tape.
    pub fn deriv(&self, w: &mut Work, t: f64, y: &[f64], out: &mut [f64]) {
        let Work { rr, v, hist, .. } = w;
        self.rates_at(hist, rr, v, y, t);
        self.rhs(v, out);
    }

    /// Any delay() in the model.
    pub fn has_delays(&self) -> bool { !self.dly.is_empty() }

}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn s(v: &[&str]) -> Vec<String> { v.iter().map(|x| x.to_string()).collect() }

    // S1 -> S2 (k1*S1), S2 -> S1 (k2*S2): one moiety S1+S2.  Plus E+S <-> ES -> E+P style moiety.
    pub(super) fn moiety() -> Model {
        // species: S1 S2 E ES P ; reactions: R1 S1->S2, R2 S2->S1, R3 E+S1->ES, R4 ES->E+S2, R5 $X->S1, R6 S2->
        let st = vec![
            -1., 1., -1., 0., 1., 0.,  // S1
             1., -1., 0., 1., 0., -1., // S2
             0., 0., -1., 1., 0., 0.,  // E
             0., 0., 1., -1., 0., 0.,  // ES
             0., 0., 0., 0., 0., 0.,   // P (no reactions)
        ];
        Model::new(s(&["S1", "S2", "E", "ES", "P"]), vec![1., 2., 1., 0.5, 3.], vec![1.; 5],
                   s(&["R1", "R2", "R3", "R4", "R5", "R6"]),
                   s(&["k1*S1", "k2*S2", "k3*E*S1", "k4*ES", "k5", "k6*S2/(1+S2)"]), st,
                   s(&["k1", "k2", "k3", "k4", "k5", "k6"]), vec![1., 0.5, 2., 1.5, 1., 2.], Rules::default()).unwrap()
    }

    pub(super) fn decay(x: Rules) -> Model {
        Model::new(s(&["S"]), vec![10.0], vec![1.0], s(&["R"]), s(&["k*S"]), vec![-1.0], s(&["k", "p"]), vec![1.0, 0.0], x).unwrap()
    }
}

