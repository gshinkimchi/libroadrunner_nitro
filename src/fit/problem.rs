//! Fitting problems (spec: "Problem definition", "Objective and gradients").
//!
//! A `ProblemDef` (SBML model, parameter table, conditions, observables, measurements: what PEtab import and the
//! native API both produce) is compiled once into a `Problem`:
//! - the engine model;
//! - a pre-tape giving the effective parameter values and initial state of a condition from its inputs
//!   (initial assignments re-evaluated, with exact derivatives);
//! - an observable tape giving every observable and its noise from (state, parameters, extra parameters, time),
//!   with exact derivatives;
//! - one augmented sensitivity model serving every (condition, free parameter) direction.
//!
//! `Problem::evaluate` gives the negative log-likelihood and its gradient, and for least-squares problems (normal
//! noise, noise fixed) the residuals and their Jacobian, all with respect to the free parameters on their scales.
use crate::expr::{parse, parse_sym, Dag, Op, Sym, Tape, N};
use crate::model::{Key, Model, SensSetup, SensState, Traj, Work};
use crate::sens::{remap, sens_setup};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::{LN_10, PI};
use std::sync::{Arc, Mutex, OnceLock};

/// Largest working memory (bytes) a problem may need; larger problems are refused when compiled.
const SCRATCH_LIMIT: f64 = 8.0 * (1u64 << 30) as f64;

/// Parameter scale, also used for observable transformations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale { Lin, Log, Log10 }

impl Scale {
    pub fn parse(s: &str) -> Result<Scale, String> {
        match s.trim() {
            "" | "lin" => Ok(Scale::Lin),
            "log" => Ok(Scale::Log),
            "log10" => Ok(Scale::Log10),
            _ => Err(format!("unknown scale '{s}' (lin, log, log10)")),
        }
    }
    pub fn name(self) -> &'static str { match self { Scale::Lin => "lin", Scale::Log => "log", Scale::Log10 => "log10" } }
    /// Linear value of x given on this scale.
    pub fn unscale(self, x: f64) -> f64 { match self { Scale::Lin => x, Scale::Log => x.exp(), Scale::Log10 => 10f64.powf(x) } }
    /// Linear value v on this scale.
    pub fn scale(self, v: f64) -> f64 { match self { Scale::Lin => v, Scale::Log => v.ln(), Scale::Log10 => v.log10() } }
    /// d unscale(x) / dx.
    pub fn dunscale(self, x: f64) -> f64 {
        match self { Scale::Lin => 1.0, Scale::Log => x.exp(), Scale::Log10 => 10f64.powf(x) * LN_10 }
    }
    /// Observable transformation h(y) and h'(y).
    fn h(self, y: f64) -> (f64, f64) {
        match self { Scale::Lin => (y, 1.0), Scale::Log => (y.ln(), 1.0 / y), Scale::Log10 => (y.log10(), 1.0 / (y * LN_10)) }
    }
    /// log |d h / d y| at a measurement m: the change of variables term of the likelihood of m.
    fn log_jac(self, m: f64) -> f64 { match self { Scale::Lin => 0.0, Scale::Log => m.ln(), Scale::Log10 => (m * LN_10).ln() } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise { Normal, Laplace }

impl Noise {
    pub fn parse(s: &str) -> Result<Noise, String> {
        match s.trim() {
            "" | "normal" => Ok(Noise::Normal),
            "laplace" => Ok(Noise::Laplace),
            _ => Err(format!("unknown noise distribution '{s}' (normal, laplace)")),
        }
    }
}

/// A row of the parameter table. Bounds and nominal value are linear values (as PEtab); `scale` is the scale the
/// optimizer works on.
#[derive(Clone, Debug)]
pub struct ParamDef { pub id: String, pub scale: Scale, pub lb: f64, pub ub: f64, pub nominal: f64, pub estimate: bool, pub prior: Option<Prior> }

/// PEtab's prior distributions. v1 (objectivePriorType): the plain kinds are densities of the parameter's linear
/// value x, the parameterScale kinds of its value on its scale; logNormal and logLaplace are of ln x. v2
/// (priorDistribution) adds cauchy, chisquare, exponential, gamma, log-uniform and rayleigh, all of x.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorKind { Uniform, Normal, Laplace, LogNormal, LogLaplace, ParameterScaleUniform, ParameterScaleNormal, ParameterScaleLaplace,
                     Cauchy, ChiSquare, Exponential, Gamma, LogUniform, Rayleigh }

/// A prior on an estimated parameter: kind and its parameters (uniform and log-uniform: lower, upper; normal and
/// logNormal: mean, standard deviation; laplace and logLaplace: location, scale; cauchy: location, scale;
/// chisquare: degrees of freedom; exponential: scale; gamma: shape, scale; rayleigh: scale). Its negative log density
/// is added to the objective (which becomes the negative log posterior). `ln_z`: the log of the probability the
/// untruncated prior gives the parameter's bounds (PEtab v2 truncates priors to the bounds; 0: untruncated).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior { pub kind: PriorKind, pub a: f64, pub b: f64, pub ln_z: f64 }

impl Prior {
    /// From PEtab's objectivePriorType and objectivePriorParameters ("a;b"). An empty type: no prior.
    pub fn parse(kind: &str, params: &str) -> Result<Option<Prior>, String> {
        let kind = match kind.trim() {
            "" => return Ok(None),
            "uniform" => PriorKind::Uniform, "normal" => PriorKind::Normal, "laplace" => PriorKind::Laplace,
            "logNormal" => PriorKind::LogNormal, "logLaplace" => PriorKind::LogLaplace,
            "parameterScaleUniform" => PriorKind::ParameterScaleUniform, "parameterScaleNormal" => PriorKind::ParameterScaleNormal,
            "parameterScaleLaplace" => PriorKind::ParameterScaleLaplace,
            k => return Err(format!("unknown prior type '{k}' (uniform, normal, laplace, logNormal, logLaplace, parameterScaleUniform, \
                                     parameterScaleNormal, parameterScaleLaplace)")),
        };
        let v: Vec<f64> = params.split(';').map(|s| s.trim().parse::<f64>()).collect::<Result<_, _>>()
            .map_err(|_| format!("prior parameters '{params}': two numbers separated by ';'"))?;
        let &[a, b] = &v[..] else { return Err(format!("prior parameters '{params}': two numbers separated by ';'")) };
        Prior::new(kind, a, b).map(Some)
    }

    /// From PEtab v2's priorDistribution and priorParameters (numbers separated by ';'), truncated to [lb, ub]. An
    /// empty distribution: no prior.
    pub fn parse_v2(kind: &str, params: &str, lb: f64, ub: f64) -> Result<Option<Prior>, String> {
        use PriorKind::*;
        let (kind, n) = match kind.trim() {
            "" => return Ok(None),
            "uniform" => (Uniform, 2), "normal" => (Normal, 2), "laplace" => (Laplace, 2), "log-normal" => (LogNormal, 2),
            "log-laplace" => (LogLaplace, 2), "cauchy" => (Cauchy, 2), "chisquare" => (ChiSquare, 1), "exponential" => (Exponential, 1),
            "gamma" => (Gamma, 2), "log-uniform" => (LogUniform, 2), "rayleigh" => (Rayleigh, 1),
            k => return Err(format!("unknown prior distribution '{k}' (cauchy, chisquare, exponential, gamma, laplace, log-laplace, log-normal, log-uniform, normal, rayleigh, uniform)")),
        };
        let v: Vec<f64> = params.split(';').map(|s| s.trim().parse::<f64>()).collect::<Result<_, _>>()
            .map_err(|_| format!("prior parameters '{params}': {n} number(s) separated by ';'"))?;
        if v.len() != n { return Err(format!("prior parameters '{params}': this distribution takes {n} number(s)")); }
        let p = Prior::new(kind, v[0], if n == 2 { v[1] } else { 1.0 })?;
        Ok(Some(p.truncated(lb, ub)?))
    }

    /// The prior truncated to [lb, ub]: its density divided by the probability of that interval.
    pub fn truncated(mut self, lb: f64, ub: f64) -> Result<Prior, String> {
        let z = self.cdf(ub) - self.cdf(lb);
        if !(z > 0.0) { return Err(format!("prior {:?}({}, {}) gives the bounds [{lb}, {ub}] no probability", self.kind, self.a, self.b)); }
        self.ln_z = z.ln();
        Ok(self)
    }

    /// Cumulative distribution at a linear value x.
    fn cdf(&self, x: f64) -> f64 {
        use PriorKind::*;
        let (a, b) = (self.a, self.b);
        if x == f64::INFINITY { return 1.0; }
        if x == f64::NEG_INFINITY { return 0.0; }
        let norm = |z: f64| 0.5 * super::optimize::erfc(-z / std::f64::consts::SQRT_2);
        let lap = |z: f64| if z < 0.0 { 0.5 * z.exp() } else { 1.0 - 0.5 * (-z).exp() };
        match self.kind {
            Uniform | ParameterScaleUniform => ((x - a) / (b - a)).clamp(0.0, 1.0),
            Normal | ParameterScaleNormal => norm((x - a) / b),
            Laplace | ParameterScaleLaplace => lap((x - a) / b),
            LogNormal => if x > 0.0 { norm((x.ln() - a) / b) } else { 0.0 },
            LogLaplace => if x > 0.0 { lap((x.ln() - a) / b) } else { 0.0 },
            Cauchy => 0.5 + ((x - a) / b).atan() / PI,
            ChiSquare => if x > 0.0 { gamma_p(0.5 * a, 0.5 * x) } else { 0.0 },
            Exponential => if x > 0.0 { 1.0 - (-x / a).exp() } else { 0.0 },
            Gamma => if x > 0.0 { gamma_p(a, x / b) } else { 0.0 },
            LogUniform => if x <= a { 0.0 } else if x >= b { 1.0 } else { (x.ln() - a.ln()) / (b.ln() - a.ln()) },
            Rayleigh => if x > 0.0 { 1.0 - (-x * x / (2.0 * a * a)).exp() } else { 0.0 },
        }
    }

    pub fn new(kind: PriorKind, a: f64, b: f64) -> Result<Prior, String> {
        if !(a.is_finite() && b.is_finite()) { return Err("prior parameters must be finite".into()); }
        match kind {
            PriorKind::Uniform | PriorKind::ParameterScaleUniform if !(a < b) => Err("uniform prior: lower < upper needed".into()),
            PriorKind::Uniform | PriorKind::ParameterScaleUniform => Ok(Prior { kind, a, b, ln_z: 0.0 }),
            PriorKind::LogUniform if !(a > 0.0 && a < b) => Err("log-uniform prior: 0 < lower < upper needed".into()),
            PriorKind::LogUniform => Ok(Prior { kind, a, b, ln_z: 0.0 }),
            PriorKind::ChiSquare | PriorKind::Exponential | PriorKind::Rayleigh if !(a > 0.0) => Err("prior: its parameter must be > 0".into()),
            PriorKind::Gamma if !(a > 0.0) => Err("gamma prior: the shape must be > 0".into()),
            _ if !(b > 0.0) => Err("prior: the standard deviation or scale must be > 0".into()),
            _ => Ok(Prior { kind, a, b, ln_z: 0.0 }),
        }
    }

    /// Normal in the value it is a density of: it can be written as a residual (v - a) / b.
    pub fn is_normal(&self) -> bool { matches!(self.kind, PriorKind::Normal | PriorKind::ParameterScaleNormal) }
    pub fn is_uniform(&self) -> bool { matches!(self.kind, PriorKind::Uniform | PriorKind::ParameterScaleUniform) }

    /// The value the density is of and its derivative with respect to theta (the parameter on its scale).
    fn arg(&self, scale: Scale, theta: f64) -> (f64, f64) {
        match self.kind {
            PriorKind::ParameterScaleUniform | PriorKind::ParameterScaleNormal | PriorKind::ParameterScaleLaplace => (theta, 1.0),
            _ => (scale.unscale(theta), scale.dunscale(theta)),
        }
    }

    /// Negative log density at theta and its derivative with respect to theta (infinity outside the support),
    /// truncated to the bounds when ln_z is set.
    pub fn nlp(&self, scale: Scale, theta: f64) -> (f64, f64) {
        let (f, d) = self.nlp_untruncated(scale, theta);
        (f + self.ln_z, d)
    }

    fn nlp_untruncated(&self, scale: Scale, theta: f64) -> (f64, f64) {
        let (v, dv) = self.arg(scale, theta);
        let (a, b) = (self.a, self.b);
        let ln2pi = (2.0 * PI).ln();
        match self.kind {
            PriorKind::Uniform | PriorKind::ParameterScaleUniform => {
                if v >= a && v <= b { ((b - a).ln(), 0.0) } else { (f64::INFINITY, 0.0) }
            }
            PriorKind::Normal | PriorKind::ParameterScaleNormal => {
                let z = (v - a) / b;
                (0.5 * ln2pi + b.ln() + 0.5 * z * z, z / b * dv)
            }
            PriorKind::Laplace | PriorKind::ParameterScaleLaplace => ((2.0 * b).ln() + (v - a).abs() / b, (v - a).signum() / b * dv),
            PriorKind::LogNormal => {
                if !(v > 0.0) { return (f64::INFINITY, 0.0); }
                let (l, z) = (v.ln(), (v.ln() - a) / b);
                (l + 0.5 * ln2pi + b.ln() + 0.5 * z * z, (1.0 / v + z / (b * v)) * dv)
            }
            PriorKind::LogLaplace => {
                if !(v > 0.0) { return (f64::INFINITY, 0.0); }
                let l = v.ln();
                ((2.0 * b).ln() + l + (l - a).abs() / b, (1.0 / v + (l - a).signum() / (b * v)) * dv)
            }
            PriorKind::Cauchy => {
                let z = (v - a) / b;
                ((PI * b).ln() + (1.0 + z * z).ln(), 2.0 * z / (b * (1.0 + z * z)) * dv)
            }
            PriorKind::ChiSquare => {
                if !(v > 0.0) { return (f64::INFINITY, 0.0); }
                let h = 0.5 * a;
                (-(h - 1.0) * v.ln() + 0.5 * v + h * 2f64.ln() + ln_gamma(h), (-(h - 1.0) / v + 0.5) * dv)
            }
            PriorKind::Exponential => {
                if !(v >= 0.0) { return (f64::INFINITY, 0.0); }
                (a.ln() + v / a, dv / a)
            }
            PriorKind::Gamma => {
                if !(v > 0.0) { return (f64::INFINITY, 0.0); }
                (-(a - 1.0) * v.ln() + v / b + ln_gamma(a) + a * b.ln(), (-(a - 1.0) / v + 1.0 / b) * dv)
            }
            PriorKind::LogUniform => {
                if v >= a && v <= b { (v.ln() + (b.ln() - a.ln()).ln(), dv / v) } else { (f64::INFINITY, 0.0) }
            }
            PriorKind::Rayleigh => {
                if !(v > 0.0) { return (f64::INFINITY, 0.0); }
                (-v.ln() + 2.0 * a.ln() + v * v / (2.0 * a * a), (-1.0 / v + v / (a * a)) * dv)
            }
        }
    }
}

/// ln Gamma(x) for x > 0 (Lanczos, g = 7, n = 9; ~1e-15 relative).
pub(crate) fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1,
                         -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6,
                         1.505_632_735_149_311_6e-7];
    if x < 0.5 { return (PI / (PI * x).sin()).ln() - ln_gamma(1.0 - x); }
    let x = x - 1.0;
    let mut s = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) { s += c / (x + i as f64); }
    let t = x + 7.5;
    0.5 * (2.0 * PI).ln() + (x + 0.5) * t.ln() - t + s.ln()
}

/// Regularized lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a): the series below a + 1, a continued
/// fraction (Lentz) above.
fn gamma_p(a: f64, x: f64) -> f64 {
    if !(x > 0.0) { return 0.0; }
    let lpre = -x + a * x.ln() - ln_gamma(a);
    if x < a + 1.0 {
        let (mut sum, mut term, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..10_000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 { break; }
        }
        (sum.ln() + lpre).exp()
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny { d = tiny; }
            c = b + an / c;
            if c.abs() < tiny { c = tiny; }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 { break; }
        }
        1.0 - lpre.exp() * h
    }
}

/// A condition-table entry: a number, a parameter-table id, or (PEtab v2) a formula over parameter-table ids.
#[derive(Clone, Debug)]
pub enum Value { Num(f64), Par(String), Expr(String) }

/// A condition value given by a formula: its tape over the parameter-table rows it uses (leaf l = row leaves[l]),
/// with the formula's value as output 0 and its derivative with respect to leaf l as output 1 + m for at[m] = l.
struct CExpr { tape: Tape, leaves: Vec<usize>, at: Vec<u32> }

#[derive(Clone, Debug)]
pub struct ObservableDef { pub id: String, pub formula: String, pub noise_formula: String, pub noise: Noise, pub transform: Scale }

#[derive(Clone, Debug, Default)]
pub struct Measurement {
    /// simulation condition
    pub condition: String,
    /// pre-equilibration condition ("" = none): the simulation starts from its steady state, except the states the
    /// simulation condition sets
    pub preeq_condition: String,
    pub observable: String,
    /// output time; inf = at the steady state reached from the last finite output time
    pub time: f64,
    pub value: f64,
    /// values of the observable's `observableParameter{n}_{observableId}` placeholders, n = 1, 2, ... (numbers or parameter ids)
    pub observable_parameters: Vec<Value>,
    /// values of its `noiseParameter{n}_{observableId}` placeholders
    pub noise_parameters: Vec<Value>,
}

/// A fitting problem before compilation.
#[derive(Clone, Debug, Default)]
pub struct ProblemDef {
    pub sbml: String,
    pub params: Vec<ParamDef>,
    /// (condition id, [(model parameter, species or compartment id, value)])
    pub conditions: Vec<(String, Vec<(String, Value)>)>,
    pub observables: Vec<ObservableDef>,
    pub measurements: Vec<Measurement>,
    /// (condition id, the time its simulation starts at) for conditions not starting at 0 (PEtab v2 experiments).
    /// Measurements of such a condition are at or after it. Initial assignments are still evaluated at time 0.
    pub start_times: Vec<(String, f64)>,
}

/// Where an input of a condition comes from: a constant, or a parameter-table row (its value times `f`).
#[derive(Clone, Copy, Debug)]
enum Slot { Const(f64), Par(usize, f64), Expr(usize, f64) }

/// How `Problem::evaluate` computes the gradient of the objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gradient {
    /// forward sensitivities: one direction per free parameter that reaches the model
    Forward,
    /// adjoint sensitivities where a condition allows them (events and switches at fixed times only; no delays,
    /// algebraic rules, pre-equilibration or steady-state measurements), forward sensitivities elsewhere
    Adjoint,
}

/// condition_with's error when an adjoint run failed (the condition is then redone with forward sensitivities)
const ADJ_FAILED: &str = "adjoint run failed";

/// A row of the condition table, compiled.
struct TCond {
    id: String,
    /// pre-tape leaves: [model parameters (np) | initial states (nx)]
    leaf: Vec<Slot>,
    /// per state: its initial value is given (overrides an initial assignment, and a pre-equilibrated value)
    fixed_init: Vec<bool>,
    /// model parameters whose value is given here (a compartment size): kept even if an initial assignment sets them
    fixed_par: Vec<usize>,
    /// per model parameter: this condition sets it (after pre-equilibration it keeps this value, not the one an
    /// event gave it there)
    set_par: Vec<bool>,
    /// the compiled model: 0 the problem's, i > 0 compartment_models[i - 1] (compartment sizes set)
    model: usize,
}

/// One simulation: a simulation condition, optionally after pre-equilibration in another condition.
struct Cond {
    /// for messages: the simulation condition, with its pre-equilibration condition if any
    id: String,
    /// table conditions (indices into `Problem::tconds`)
    sim: usize,
    pre: Option<usize>,
    model: usize,
    /// the start time (0 unless ProblemDef.start_times sets it), then the distinct finite measurement times, then
    /// inf if a measurement is at steady state
    times: Vec<f64>,
    /// number of finite times
    nfin: usize,
    /// (time index, observable, measurement index)
    meas: Vec<(usize, usize, usize)>,
}


/// Replacement data for an evaluation (bootstrap): a value and a weight per measurement, in measurement order.
/// A weight counts the measurement that many times (nonparametric resampling: how often it was drawn).
#[derive(Clone, Debug)]
pub struct Data { pub values: Vec<f64>, pub weights: Vec<f64> }

/// What `evaluate` returns. `grad`, `res`, `jac` are empty unless asked for; `jac` is row-major
/// (measurements x free parameters).
#[derive(Clone, Debug, Default)]
pub struct Eval {
    /// the objective: negative log likelihood plus the priors' negative log densities
    pub nllh: f64,
    pub grad: Vec<f64>,
    /// residuals: one per measurement, then one per normal prior
    pub res: Vec<f64>,
    pub jac: Vec<f64>,
    /// the priors' part of nllh (0 without priors)
    pub prior: f64,
}


/// Scratch of one condition, reused across evaluations so the inner loop does not allocate.
struct CondScratch {
    w: Work,
    regs: Vec<f64>,   // pre-tape registers
    vals: Vec<f64>,   // [p_eff | x0]
    dpre: Vec<f64>,   // d [p_eff | x0] / d theta, (np + nx) x nf
    pvals: Vec<f64>,  // vals and dpre of the pre-equilibration condition (empty without one)
    pdpre: Vec<f64>,
    x: Vec<f64>,      // at the output times: states, then the event-assigned parameters, nt x (nx + na)
    oregs: Vec<f64>,  // observable-tape registers
    dleaf: Vec<(usize, usize, f64)>,
    dextra: Vec<(usize, usize, f64)>,
    /// forward sensitivities of every free parameter (made on the first gradient)
    st: Option<Box<SensState>>,
    /// per measurement of the condition: [y, sigma, dy/dtheta (nf), dsigma/dtheta (nf)]
    pred: Vec<f64>,
    err: Option<String>,
    /// steady states: the state and sensitivities they start from (nx + nf x nx), and the states (and, through
    /// st, the sensitivities) at the times of the integration fallback (empty until it runs)
    ss0: Vec<f64>,
    xss: Vec<f64>,
    /// adjoint gradients: the forward run's steps (kept between evaluations), the seeds dg/dx at the output times
    /// (nt x nx), lambda at the first time, the quadrature per direction parameter, the condition's gradient (nf)
    /// and whether this evaluation's gradient came from it; sdx: (measurement, is sigma, state, d obs / d state)
    traj: Option<Box<Traj>>,
    seeds: Vec<f64>, lam0: Vec<f64>, quad: Vec<f64>, adj_g: Vec<f64>, adj_used: bool,
    sdx: Vec<(usize, bool, usize, f64)>,
}

/// A problem definition and its compiled Problem, compiled on first use and again after a change, with the
/// integrator tolerances it is compiled with (the problem handle of the Python and C faces).
pub struct LazyProblem { pub def: ProblemDef, p: Option<Problem>, tol: (f64, f64), gradient: Gradient }

impl LazyProblem {
    pub fn new(def: ProblemDef) -> LazyProblem { LazyProblem { def, p: None, tol: (1e-8, 1e-12), gradient: Gradient::Forward } }
    pub fn get(&mut self) -> Result<&Problem, String> {
        if self.p.is_none() {
            let mut p = Problem::new(self.def.clone())?;
            (p.rtol, p.atol) = self.tol;
            p.gradient = self.gradient;
            self.p = Some(p);
        }
        Ok(self.p.as_ref().unwrap())
    }
    /// The definition, to change: the compiled problem is dropped.
    pub fn changed(&mut self) -> &mut ProblemDef { self.p = None; &mut self.def }
    /// (rtol, atol)
    pub fn tol(&self) -> (f64, f64) { self.tol }
    pub fn set_tol(&mut self, rtol: f64, atol: f64) -> Result<(), String> {
        if !(rtol > 0.0 && atol > 0.0) { return Err("tolerances must be > 0".into()); }
        self.tol = (rtol, atol);
        if let Some(p) = self.p.as_mut() { (p.rtol, p.atol) = self.tol; }
        Ok(())
    }
    pub fn gradient(&self) -> Gradient { self.gradient }
    /// 'forward' or 'adjoint'
    pub fn set_gradient(&mut self, name: &str) -> Result<(), String> {
        self.gradient = match name {
            "forward" => Gradient::Forward,
            "adjoint" => Gradient::Adjoint,
            _ => return Err(format!("gradient: 'forward' or 'adjoint', not '{name}'")),
        };
        if let Some(p) = self.p.as_mut() { p.gradient = self.gradient; }
        Ok(())
    }
}

/// Everything one evaluation writes; evaluations take one from the problem's pool and give it back.
struct Scratch { pv: Vec<f64>, dpv: Vec<f64>, conds: Vec<CondScratch> }

pub struct Problem {
    pub model: Model,
    /// the model compiled again with the compartment sizes some conditions set (volumes are compiled into a model)
    compartment_models: Vec<Model>,
    pub params: Vec<ParamDef>,
    /// parameter-table rows estimated, in the order of the optimizer's vector
    pub free: Vec<usize>,
    pub observables: Vec<ObservableDef>,
    pub measurements: Vec<Measurement>,
    /// normal noise everywhere and no noise depending on a free parameter or the state: the objective is
    /// 0.5 * sum(res^2) + constant, so least-squares methods apply
    pub least_squares: bool,
    /// priors of free parameters: (free index, prior)
    priors: Vec<(usize, Prior)>,
    /// integrator tolerances of every simulation
    pub rtol: f64,
    pub atol: f64,
    /// how gradients of the objective are computed (residual Jacobians always use forward sensitivities)
    pub gradient: Gradient,
    /// parameter-table row of each extra parameter (rows that are not model symbols)
    extras: Vec<usize>,
    pre: Tape,
    pre_d: Vec<(u32, u32)>, // (row in [p_eff | x0], leaf) of each derivative output after the np + nx values
    /// condition values given by formulas (Slot::Expr)
    cexprs: Vec<CExpr>,
    obs: Tape,
    obs_d: Vec<Vec<(bool, u32, u32)>>, // per observable: (is sigma, leaf in [x | p_eff | extras | placeholders], tape output)
    /// first placeholder leaf of the observable tape (nx + np + ne) and its time register (after the placeholders)
    ph_base: usize,
    obs_time: usize,
    /// per measurement: (placeholder leaf - ph_base, the number or parameter filling it)
    ph: Vec<Vec<(u32, Slot)>>,
    tconds: Vec<TCond>,
    conds: Vec<Cond>,
    base_keys: Vec<Key>,
    dir_ks: Vec<usize>,
    /// per compiled model (the problem's, then compartment_models)
    sens: Vec<OnceLock<Arc<SensSetup>>>,
    /// per parameter-table row: its index among the free parameters
    fpos: Vec<Option<usize>>,
    /// the free parameters that can reach the model (some condition's parameter or initial value depends on
    /// them), in order: one forward-sensitivity direction each. The others (observable scales and offsets, noise
    /// parameters) leave the states unchanged, so their state sensitivities are zero and are not integrated
    dyn_free: Vec<usize>,
    /// per measurement: (condition, place among the condition's measurements)
    loc: Vec<(usize, usize)>,
    state_outs: Vec<u32>,
    /// parameters some event assigns (piecewise constant in a run): (model parameter, its column in dir_ks)
    asg: Vec<(usize, usize)>,
    /// outputs of a condition's simulation: the states, then the event-assigned parameters (registers nx + k)
    sim_outs: Vec<u32>,
    pool: Mutex<Vec<Scratch>>,
}

/// Rebuilds a tape in `dag`: leaves are given for registers [states | params], `time` for the time register.
/// Returns the node of every register.
fn lift_tape(t: &Tape, dag: &mut Dag, leaves: &[N], time: N) -> Vec<N> {
    let mut node = vec![0 as N; t.nregs];
    node[..leaves.len()].copy_from_slice(leaves);
    node[t.ns + t.np] = time;
    for &(r, x) in &t.consts { node[r as usize] = dag.cst(x); }
    for &(dst, op) in t.pre.iter().chain(&t.ins) { node[dst as usize] = dag.mk(remap(op, |r| node[r as usize])); }
    node
}

/// Value nodes and the nonzero derivatives of every root with respect to Var(0..nleaves): a tape whose outputs
/// are [roots | derivatives], and (root, leaf) of each derivative.
fn with_derivs(mut dag: Dag, roots: &[N], nleaves: usize) -> (Tape, Vec<(u32, u32)>) {
    let mut all = roots.to_vec();
    let mut at = vec![];
    for (q, &r) in roots.iter().enumerate() {
        let mut has_t = false;
        for l in dag.deps(r, &mut has_t) {
            let d = dag.diff(r, Op::Var(l));
            if dag.val(d) != Some(0.0) { at.push((q as u32, l)); all.push(d); }
        }
    }
    (Tape::new(&dag, &all, nleaves, 0), at)
}

/// `observableParameter{n}_{id}` -> (false, n), `noiseParameter{n}_{id}` -> (true, n), for observable `id`.
fn placeholder(name: &str, id: &str) -> Option<(bool, usize)> {
    let (noise, rest) = if let Some(r) = name.strip_prefix("observableParameter") { (false, r) }
                        else if let Some(r) = name.strip_prefix("noiseParameter") { (true, r) } else { return None };
    let (n, tail) = rest.split_once('_')?;
    if tail != id { return None; }
    n.parse::<usize>().ok().filter(|&n| n >= 1).map(|n| (noise, n))
}

impl Problem {
    pub fn new(mut def: ProblemDef) -> Result<Problem, String> {
        let (model, info) = crate::sbml::from_sbml(&def.sbml).map_err(|e| format!("model: {e}"))?;
        let m = &model;
        m.events_sens_support().map_err(|e| format!("model: {e}"))?;
        // a parameter-table row without a nominal value that names a model symbol takes the model's value (its SBML
        // value: the amount of a species with only substance units)
        for p in def.params.iter_mut().filter(|p| p.nominal.is_nan()) {
            match m.resolve(std::slice::from_ref(&p.id)).ok().map(|k| k[0]) {
                Some(Key::Par(k)) => p.nominal = m.pvals[k],
                Some(Key::Spec(i)) => p.nominal = m.init[i] * if info.hosu.contains(&p.id) { m.vol[i] } else { 1.0 },
                None => {}
            }
        }
        if m.has_delays() { return Err("model: delay() is not supported".into()); }
        if m.has_algebraic() { return Err("model: algebraic rules are not supported".into()); }
        let (nx, np) = (m.nx, m.pnames.len());

        // parameter table
        let mut pidx: HashMap<&str, usize> = HashMap::new();
        for (j, p) in def.params.iter().enumerate() {
            if pidx.insert(p.id.as_str(), j).is_some() { return Err(format!("parameter table: '{}' appears twice", p.id)); }
            if p.estimate {
                if !(p.lb <= p.ub) { return Err(format!("parameter table: '{}' has lowerBound > upperBound", p.id)); }
                if p.scale != Scale::Lin && !(p.lb > 0.0) { return Err(format!("parameter table: '{}' on {} scale needs lowerBound > 0", p.id, p.scale.name())); }
            }
            if !p.estimate && !p.nominal.is_finite() {
                return Err(format!("parameter table: fixed parameter '{}' has no nominal value (it is not in the model, so it needs one)", p.id));
            }
        }
        let free: Vec<usize> = (0..def.params.len()).filter(|&j| def.params[j].estimate).collect();
        let is_model = |id: &str| m.outputs.iter().any(|o| o.0 == id);
        let extras: Vec<usize> = (0..def.params.len()).filter(|&j| !is_model(&def.params[j].id)).collect();
        let ne = extras.len();
        let key_of = |id: &str| m.resolve(&[id.to_string()]).ok().map(|k| k[0]);
        let state_comps: HashSet<&str> = m.state_ids.iter().filter_map(|s| info.comp_of.get(s).map(|c| c.as_str())).collect();
        // concentration per unit of a species' SBML value in model mc (1 / volume for amounts)
        let fac = |mc: &Model, i: usize| if info.hosu.contains(&m.state_ids[i]) { 1.0 / mc.vol[i] } else { 1.0 };

        // pre-tape: leaves [model parameters | initial states (concentrations)] -> [p_eff (np) | x0 (nx)]
        let ia: HashMap<&str, &str> = info.ia.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        // a parameter with an initial assignment that a condition sets takes the condition's value instead, also
        // where other initial assignments use it (PEtab: V = u_2 sees the condition's u_2). One switch leaf per
        // such parameter, after [p | x0], set per condition (1: it sets the parameter)
        let mut flags: HashMap<usize, u32> = HashMap::new();
        for (_, entries) in &def.conditions {
            for (target, v) in entries {
                if state_comps.contains(target.as_str()) || !ia.contains_key(target.as_str()) { continue; }
                if matches!(v, Value::Num(x) if x.is_nan()) { continue; }
                if let Some(Key::Par(k)) = key_of(target) {
                    let n = (np + nx + flags.len()) as u32;
                    flags.entry(k).or_insert(n);
                }
            }
        }
        let mut dag = Dag::default();
        let mut memo: HashMap<String, N> = HashMap::new();
        /// Volume of species i: its compartment's parameter (so a compartment size set by a condition applies), or the
        /// compiled volume if the compartment is no parameter.
        fn vol_node(id: &str, i: usize, m: &Model, info: &crate::sbml::Info, dag: &mut Dag) -> N {
            match info.comp_of.get(id).and_then(|c| m.resolve(std::slice::from_ref(c)).ok()).map(|k| k[0]) {
                Some(Key::Par(k)) => dag.mk(Op::Var(k as u32)),
                _ => dag.cst(m.vol[i]),
            }
        }
        fn ia_node(id: &str, m: &Model, ia: &HashMap<&str, &str>, info: &crate::sbml::Info, flags: &HashMap<usize, u32>,
                   dag: &mut Dag, memo: &mut HashMap<String, N>, depth: usize) -> Result<N, String> {
            if let Some(&n) = memo.get(id) { return Ok(n); }
            if depth > 100 { return Err(format!("initial assignments: cycle through '{id}'")); }
            let np = m.pnames.len();
            let key = m.resolve(&[id.to_string()]).ok().map(|k| k[0]);
            let n = if let Some(f) = ia.get(id) {
                // SBML value of id (amounts for species with hasOnlySubstanceUnits)
                let mut err = None;
                let mut names = vec![];
                parse(f, &mut Dag::default(), |n| { names.push(n.to_string()); Some(Op::Const(0)) })?;
                let mut sub: HashMap<String, N> = HashMap::new();
                for nm in names {
                    if nm == "time" || nm == "__time__" { continue; }
                    match ia_node(&nm, m, ia, info, flags, dag, memo, depth + 1) {
                        Ok(x) => {
                            // the formula sees SBML values: amounts for hasOnlySubstanceUnits species
                            let x = match m.resolve(&[nm.clone()]).ok().map(|k| k[0]) {
                                Some(Key::Spec(i)) if info.hosu.contains(&nm) => { let v = vol_node(&nm, i, m, info, dag); dag.mk(Op::Mul(x, v)) }
                                _ => x,
                            };
                            sub.insert(nm, x);
                        }
                        Err(e) => { err = Some(e); break; }
                    }
                }
                if let Some(e) = err { return Err(e); }
                let v = parse_sym(f, dag, |nm| if nm == "time" || nm == "__time__" { Some(Sym::Op(Op::Const(0f64.to_bits()))) } else { sub.get(nm).map(|&x| Sym::Node(x)) })
                    .map_err(|e| format!("initial assignment of '{id}': {e}"))?;
                match key {
                    Some(Key::Spec(i)) if info.hosu.contains(id) => { let c = vol_node(id, i, m, info, dag); dag.mk(Op::Div(v, c)) }
                    _ => v,
                }
            } else {
                match key {
                    Some(Key::Spec(i)) => dag.mk(Op::Var((np + i) as u32)),
                    Some(Key::Par(k)) => dag.mk(Op::Var(k as u32)),
                    // an assignment-rule variable: its rule at time 0, through the compiled rules
                    None => match m.outputs.iter().find(|o| o.0 == id) {
                        Some(&(_, r)) => aux_node(r, m, ia, info, flags, dag, memo, depth + 1)?,
                        None => return Err(format!("initial assignments: unknown symbol '{id}'")),
                    },
                }
            };
            // a parameter a condition may set: its leaf when the condition's switch is on, else its assignment
            let n = match key {
                Some(Key::Par(k)) if ia.contains_key(id) => match flags.get(&k) {
                    Some(&f) => { let (c, x) = (dag.mk(Op::Var(f)), dag.mk(Op::Var(k as u32))); dag.mk(Op::Sel(c, x, n)) }
                    None => n,
                },
                _ => n,
            };
            memo.insert(id.to_string(), n);
            Ok(n)
        }
        /// Register r of the aux tape at time 0, built backwards from r: states and parameters by their initial
        /// values (initial assignments included), only the registers r needs.
        fn aux_node(r: u32, m: &Model, ia: &HashMap<&str, &str>, info: &crate::sbml::Info, flags: &HashMap<usize, u32>,
                    dag: &mut Dag, memo: &mut HashMap<String, N>, depth: usize) -> Result<N, String> {
            let key = format!("#aux{r}");
            if let Some(&n) = memo.get(&key) { return Ok(n); }
            if depth > 400 { return Err("initial assignments: assignment rules nested too deeply".into()); }
            let (nx, np, t) = (m.nx, m.pnames.len(), m.aux_tape());
            let ru = r as usize;
            let n = if ru < nx {
                ia_node(&m.state_ids[ru], m, ia, info, flags, dag, memo, depth + 1)?
            } else if ru < nx + np {
                ia_node(&m.pnames[ru - nx], m, ia, info, flags, dag, memo, depth + 1)?
            } else if ru == nx + np {
                dag.cst(0.0) // time
            } else if let Some(&(_, x)) = t.consts.iter().find(|c| c.0 == r) {
                dag.cst(x)
            } else {
                let op = t.pre.iter().chain(&t.ins).find(|e| e.0 == r).map(|e| e.1)
                    .ok_or_else(|| format!("initial assignments: rule register {r} not found"))?;
                let mut kids: HashMap<N, N> = HashMap::new();
                for c in crate::expr::children(&op).iter().flatten() {
                    if !kids.contains_key(c) { let x = aux_node(*c, m, ia, info, flags, dag, memo, depth + 1)?; kids.insert(*c, x); }
                }
                dag.mk(remap(op, |c| kids[&c]))
            };
            memo.insert(key, n);
            Ok(n)
        }
        let mut roots = Vec::with_capacity(np + nx);
        for k in 0..np {
            let id = &m.pnames[k];
            let is_state = matches!(key_of(id), Some(Key::Spec(_)));
            roots.push(if ia.contains_key(id.as_str()) && !is_state { ia_node(id, m, &ia, &info, &flags, &mut dag, &mut memo, 0)? } else { dag.mk(Op::Var(k as u32)) });
        }
        for i in 0..nx {
            let id = &m.state_ids[i];
            roots.push(if ia.contains_key(id.as_str()) { ia_node(id, m, &ia, &info, &flags, &mut dag, &mut memo, 0)? } else { dag.mk(Op::Var((np + i) as u32)) });
        }
        let (pre, pre_d) = with_derivs(dag, &roots, np + nx + flags.len());

        // observable tape: leaves [x (nx) | p_eff (np) | extras (ne)], time
        let mut dag = Dag::default();
        let leaves: Vec<N> = (0..nx + np).map(|r| dag.mk(Op::Var(r as u32))).collect();
        let time = dag.mk(Op::Time);
        let mut aux: Option<Vec<N>> = None;
        let mut roots = vec![];
        // placeholders observableParameter{n}_{id} / noiseParameter{n}_{id}: one leaf each, after the extras;
        // per observable, its highest n of each kind and the leaf of each (kind, n)
        let ph_base = nx + np + ne;
        let mut ph_leaf: HashMap<(usize, bool, usize), u32> = HashMap::new();
        let mut ph_count: Vec<[usize; 2]> = vec![[0, 0]; def.observables.len()];
        let mut ph_nodes: Vec<(u32, N)> = vec![];
        for (oi, o) in def.observables.iter().enumerate() {
            for (what, src) in [("observableFormula", &o.formula), ("noiseFormula", &o.noise_formula)] {
                let mut names = vec![];
                parse(src, &mut Dag::default(), |n| { names.push(n.to_string()); Some(Op::Const(0)) })
                    .map_err(|e| format!("observable '{}': {what}: {e}", o.id))?;
                let mut sub: HashMap<String, N> = HashMap::new();
                for nm in names {
                    if sub.contains_key(&nm) { continue; }
                    let node = |id: &str, dag: &mut Dag, aux: &mut Option<Vec<N>>| -> Option<N> {
                        if let Some(&(_, r)) = m.outputs.iter().find(|o| o.0 == id) {
                            let r = r as usize;
                            Some(if r < nx + np { leaves[r] } else if r == nx + np { time } else {
                                aux.get_or_insert_with(|| lift_tape(m.aux_tape(), dag, &leaves, time))[r]
                            })
                        } else { None }
                    };
                    let n = if let Some(n) = node(&nm, &mut dag, &mut aux) {
                        // species: the SBML value (amount for hasOnlySubstanceUnits)
                        if let Some(c) = info.comp_of.get(&nm) {
                            let (is_amt, want_amt) = (info.amount_params.contains(&nm), info.hosu.contains(&nm));
                            if is_amt != want_amt {
                                let v = match node(c, &mut dag, &mut aux) { Some(v) => v, None => dag.cst(info.values.get(c).copied().unwrap_or(1.0)) };
                                dag.mk(if want_amt { Op::Mul(n, v) } else { Op::Div(n, v) })
                            } else { n }
                        } else { n }
                    } else if let Some(e) = extras.iter().position(|&j| def.params[j].id == nm) {
                        dag.mk(Op::Var((nx + np + e) as u32))
                    } else if nm == "time" || nm == "t" {
                        time
                    } else if let Some((noise, n)) = placeholder(&nm, &o.id) {
                        let next = ph_leaf.len() as u32;
                        let l = *ph_leaf.entry((oi, noise, n)).or_insert(next);
                        let c = &mut ph_count[oi][noise as usize];
                        *c = (*c).max(n);
                        match ph_nodes.iter().find(|e| e.0 == l) {
                            Some(e) => e.1,
                            None => { let x = dag.mk(Op::Var((ph_base + l as usize) as u32)); ph_nodes.push((l, x)); x }
                        }
                    } else {
                        return Err(format!("observable '{}': {what}: unknown symbol '{nm}'", o.id));
                    };
                    sub.insert(nm, n);
                }
                let r = parse_sym(src, &mut dag, |nm| sub.get(nm).map(|&x| Sym::Node(x)))
                    .map_err(|e| format!("observable '{}': {what}: {e}", o.id))?;
                roots.push(r);
            }
        }
        let nph = ph_leaf.len();
        for (oi, cnt) in ph_count.iter().enumerate() {
            for (noise, &m) in [false, true].iter().zip(cnt) {
                if let Some(n) = (1..=m).find(|&n| !ph_leaf.contains_key(&(oi, *noise, n))) {
                    return Err(format!("observable '{}': {}Parameter{n}_{} is missing (placeholders are numbered from 1)",
                                       def.observables[oi].id, if *noise { "noise" } else { "observable" }, def.observables[oi].id));
                }
            }
        }
        let (obs, at) = with_derivs(dag, &roots, ph_base + nph);
        let no = def.observables.len();
        let mut obs_d = vec![vec![]; no];
        for (q, &(row, leaf)) in at.iter().enumerate() {
            obs_d[row as usize / 2].push((row % 2 == 1, leaf, obs.outs[2 * no + q]));
        }

        // conditions
        let oidx: HashMap<&str, usize> = def.observables.iter().enumerate().map(|(i, o)| (o.id.as_str(), i)).collect();
        if oidx.len() != no { return Err("observable table: duplicate observableId".into()); }
        let cexprs: std::cell::RefCell<Vec<CExpr>> = std::cell::RefCell::new(vec![]);
        let slot_of = |v: &Value, f: f64, what: &str| -> Result<Option<Slot>, String> {
            Ok(match v {
                Value::Num(x) if x.is_nan() => None,
                Value::Num(x) => Some(Slot::Const(x * f)),
                Value::Par(id) => Some(Slot::Par(*pidx.get(id.as_str()).ok_or(format!("{what}: '{id}' is not in the parameter table"))?, f)),
                Value::Expr(src) => {
                    // a formula over parameter-table ids (and numbers), compiled with its derivatives
                    let mut dag = Dag::default();
                    let mut leaves: Vec<usize> = vec![];
                    let mut unknown = None;
                    let root = parse(src, &mut dag, |n| match pidx.get(n) {
                        Some(&j) => {
                            let l = leaves.iter().position(|&x| x == j).unwrap_or_else(|| { leaves.push(j); leaves.len() - 1 });
                            Some(Op::Var(l as u32))
                        }
                        None => { unknown.get_or_insert(n.to_string()); Some(Op::Const(0)) }
                    }).map_err(|e| format!("{what}: '{src}': {e}"))?;
                    if let Some(n) = unknown { return Err(format!("{what}: '{src}': '{n}' is not in the parameter table (a condition formula may use parameter-table ids and numbers)")); }
                    let (tape, at) = with_derivs(dag, &[root], leaves.len());
                    let mut ce = cexprs.borrow_mut();
                    ce.push(CExpr { tape, leaves, at: at.into_iter().map(|(_, l)| l).collect() });
                    Some(Slot::Expr(ce.len() - 1, f))
                }
            })
        };
        // compartment sizes: known values only (a size is compiled into the model); a fixed parameter-table row
        // sets it for every condition, a condition for itself
        let comp_value = |v: &Value, what: &str| -> Result<Option<f64>, String> {
            match v {
                Value::Num(x) if x.is_nan() => Ok(None),
                Value::Num(x) => Ok(Some(*x)),
                Value::Expr(src) => Err(format!("{what}: '{src}': a compartment size must be a number or a fixed parameter")),
                Value::Par(id) => {
                    let j = *pidx.get(id.as_str()).ok_or(format!("{what}: '{id}' is not in the parameter table"))?;
                    if def.params[j].estimate { return Err(format!("{what}: compartment sizes holding species cannot be estimated")); }
                    Ok(Some(def.params[j].nominal))
                }
            }
        };
        let mut base_comp: Vec<(String, f64)> = vec![];
        for p in &def.params {
            if state_comps.contains(p.id.as_str()) {
                if p.estimate { return Err(format!("parameter table: compartment '{}' holds species; compartment sizes cannot be estimated", p.id)); }
                base_comp.push((p.id.clone(), p.nominal));
            }
        }
        let mut compartment_models: Vec<Model> = vec![];
        let mut model_keys: Vec<Vec<(String, u64)>> = vec![vec![]];
        let mut tconds = vec![];
        let mut cidx: HashMap<&str, usize> = HashMap::new();
        for (cid, entries) in &def.conditions {
            if cidx.insert(cid.as_str(), tconds.len()).is_some() { return Err(format!("condition table: '{cid}' appears twice")); }
            // this condition's compartment sizes, and its compiled model
            let mut comp = base_comp.clone();
            for (target, v) in entries {
                if !state_comps.contains(target.as_str()) { continue; }
                let what = format!("condition '{cid}', column '{target}'");
                if let Some(x) = comp_value(v, &what)? {
                    if !(x > 0.0) { return Err(format!("{what}: a compartment size must be > 0")); }
                    comp.retain(|c| &c.0 != target);
                    comp.push((target.clone(), x));
                }
            }
            comp.sort_by(|a, b| a.0.cmp(&b.0));
            let key: Vec<(String, u64)> = comp.iter().map(|(c, x)| (c.clone(), x.to_bits())).collect();
            let mi = match model_keys.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    let mut sbml = def.sbml.clone();
                    for (c, x) in &comp { sbml = crate::sbml::edit::set_compartment_size(&sbml, c, *x).map_err(|e| format!("condition '{cid}': {e}"))?; }
                    let (mc, _) = crate::sbml::from_sbml(&sbml).map_err(|e| format!("condition '{cid}': model with its compartment sizes: {e}"))?;
                    if mc.pnames != m.pnames || mc.state_ids != m.state_ids {
                        return Err(format!("condition '{cid}': setting compartment sizes changes the model's structure"));
                    }
                    compartment_models.push(mc);
                    model_keys.push(key);
                    model_keys.len() - 1
                }
            };
            let mc = if mi == 0 { m } else { &compartment_models[mi - 1] };
            // defaults from that model, then the parameter table, then the condition
            let mut leaf: Vec<Slot> = (0..np).map(|k| Slot::Const(mc.pvals[k])).chain((0..nx).map(|i| Slot::Const(mc.init[i]))).collect();
            for (j, p) in def.params.iter().enumerate() {
                match key_of(&p.id) {
                    Some(Key::Par(k)) if state_comps.contains(p.id.as_str()) => leaf[k] = Slot::Const(mc.pvals[k]),
                    Some(Key::Par(k)) => leaf[k] = Slot::Par(j, 1.0),
                    Some(Key::Spec(i)) => leaf[np + i] = Slot::Par(j, fac(mc, i)),
                    None => {}
                }
            }
            let mut fixed_init = vec![false; nx];
            let mut set_par = vec![false; np];
            let mut fixed_par: Vec<usize> = comp.iter().filter_map(|(c, _)| match key_of(c) { Some(Key::Par(k)) => Some(k), _ => None }).collect();
            fixed_par.sort();
            for (target, v) in entries {
                let what = format!("condition '{cid}', column '{target}'");
                match key_of(target) {
                    Some(Key::Par(_)) if state_comps.contains(target.as_str()) => {} // in the compiled model
                    Some(Key::Par(k)) => if let Some(s) = slot_of(v, 1.0, &what)? { leaf[k] = s; set_par[k] = true; },
                    Some(Key::Spec(i)) => if let Some(s) = slot_of(v, fac(mc, i), &what)? { leaf[np + i] = s; fixed_init[i] = true; },
                    None => return Err(format!("{what}: not a parameter, species or compartment of the model")),
                }
            }
            // switch leaves: on for the parameters with an initial assignment this condition sets
            let mut sw = vec![Slot::Const(0.0); flags.len()];
            for (target, v) in entries {
                if matches!(v, Value::Num(x) if x.is_nan()) { continue; }
                if let Some(Key::Par(k)) = key_of(target) {
                    if let Some(&f) = flags.get(&k) { sw[f as usize - np - nx] = Slot::Const(1.0); }
                }
            }
            leaf.extend(sw);
            tconds.push(TCond { id: cid.clone(), leaf, fixed_init, fixed_par, set_par, model: mi });
        }
        // simulations: one per (pre-equilibration condition, simulation condition) pair measured
        let mut conds: Vec<Cond> = vec![];
        let mut sidx: HashMap<(Option<usize>, usize), usize> = HashMap::new();
        let mut ph: Vec<Vec<(u32, Slot)>> = Vec::with_capacity(def.measurements.len());
        for (q, ms) in def.measurements.iter().enumerate() {
            let what = format!("measurement {}", q + 1);
            let &sc = cidx.get(ms.condition.as_str()).ok_or(format!("{what}: unknown condition '{}'", ms.condition))?;
            let pc = match ms.preeq_condition.as_str() {
                "" => None,
                id => Some(*cidx.get(id).ok_or(format!("{what}: unknown pre-equilibration condition '{id}'"))?),
            };
            let &o = oidx.get(ms.observable.as_str()).ok_or(format!("{what}: unknown observable '{}'", ms.observable))?;
            if !(ms.time >= 0.0) { return Err(format!("{what}: time must be >= 0 (or inf: at steady state)")); }
            let mi = tconds[sc].model;
            if let Some(p) = pc {
                if tconds[p].model != mi {
                    return Err(format!("{what}: pre-equilibration condition '{}' and simulation condition '{}' set different compartment sizes",
                                       tconds[p].id, tconds[sc].id));
                }
            }
            // A steady state of a model whose rates change with time is not defined. Pre-equilibration takes it with
            // time fixed at 0, where the experiment starts; after a time course there is no such time.
            if ms.time.is_infinite() && (if mi == 0 { m } else { &compartment_models[mi - 1] }).time_dependent() {
                return Err(format!("{what}: a steady-state measurement (time inf) needs rates that do not depend on time"));
            }
            let c = *sidx.entry((pc, sc)).or_insert_with(|| {
                let id = match pc { Some(p) => format!("{}' after pre-equilibration in '{}", tconds[sc].id, tconds[p].id), None => tconds[sc].id.clone() };
                conds.push(Cond { id, sim: sc, pre: pc, model: mi, times: vec![], nfin: 0, meas: vec![] });
                conds.len() - 1
            });
            if !ms.value.is_finite() { return Err(format!("{what}: measurement must be a finite number")); }
            if def.observables[o].transform != Scale::Lin && !(ms.value > 0.0) {
                return Err(format!("{what}: a {}-transformed observable needs measurements > 0", def.observables[o].transform.name()));
            }
            let mut fill = vec![];
            for (noise, vals) in [(false, &ms.observable_parameters), (true, &ms.noise_parameters)] {
                let need = ph_count[o][noise as usize];
                let col = if noise { "noiseParameters" } else { "observableParameters" };
                if vals.len() != need {
                    return Err(format!("{what}: {col} has {} value(s), observable '{}' has {need} placeholder(s)", vals.len(), ms.observable));
                }
                for (n, v) in vals.iter().enumerate() {
                    let w = format!("{what}, {col} {}", n + 1);
                    let sl = slot_of(v, 1.0, &w)?.ok_or(format!("{w}: a placeholder needs a value"))?;
                    fill.push((ph_leaf[&(o, noise, n + 1)], sl));
                }
            }
            ph.push(fill);
            conds[c].meas.push((0, o, q));
        }
        for c in &mut conds {
            let sim_id = &tconds[c.sim].id;
            let t0 = def.start_times.iter().find(|(id, _)| id == sim_id).map_or(0.0, |e| e.1);
            if !t0.is_finite() { return Err(format!("condition '{sim_id}': start time {t0}")); }
            if let Some(&(_, _, q)) = c.meas.iter().find(|&&(_, _, q)| def.measurements[q].time < t0) {
                return Err(format!("measurement {}: time {} is before its condition's start time {t0}", q + 1, def.measurements[q].time));
            }
            let mut ts: Vec<f64> = c.meas.iter().map(|&(_, _, q)| def.measurements[q].time).collect();
            ts.push(t0);
            ts.sort_by(f64::total_cmp);
            ts.dedup();
            for e in &mut c.meas { e.0 = ts.partition_point(|&t| t < def.measurements[e.2].time); }
            c.nfin = ts.iter().filter(|t| t.is_finite()).count();
            c.times = ts;
        }

        // which p_eff depend on a free parameter somewhere: those get a coefficient in the sensitivity model
        let is_free_leaf = |s: &Slot| matches!(s, Slot::Par(j, _) if def.params[*j].estimate);
        let mut dep = vec![false; np];
        for c in &conds {
            for tc in std::iter::once(c.sim).chain(c.pre).map(|i| &tconds[i]) {
                for &(row, l) in &pre_d {
                    if (row as usize) < np && is_free_leaf(&tc.leaf[l as usize]) { dep[row as usize] = true; }
                }
            }
        }
        // and every parameter an event assigns: its derivative can become nonzero at the event (p := x)
        for k in m.event_param_targets() { dep[k] = true; }
        let dir_ks: Vec<usize> = (0..np).filter(|&k| dep[k]).collect();
        let asg: Vec<(usize, usize)> = m.event_param_targets().into_iter()
            .map(|k| (k, dir_ks.iter().position(|&d| d == k).unwrap())).collect();
        let sim_outs: Vec<u32> = (0..nx as u32).chain(asg.iter().map(|&(k, _)| (nx + k) as u32)).collect();
        // least squares: normal noise, noise depending on no state and no free parameter, and priors that are normal
        // (residuals) or uniform (constant)
        let priors: Vec<(usize, Prior)> = free.iter().enumerate().filter_map(|(f, &j)| def.params[j].prior.map(|p| (f, p))).collect();
        let mut least_squares = def.observables.iter().all(|o| o.noise == Noise::Normal) && priors.iter().all(|(_, p)| p.is_normal() || p.is_uniform());
        let is_free = |s: &Slot| matches!(s, Slot::Par(j, _) if def.params[*j].estimate);
        for d in &obs_d {
            for &(sig, l, _) in d {
                if !sig { continue; }
                let l = l as usize;
                let free_dep = if l < nx { true } else if l < nx + np { dep[l - nx] } else if l < ph_base { def.params[extras[l - nx - np]].estimate } else {
                    let lp = (l - ph_base) as u32;
                    ph.iter().flatten().any(|&(pl, sl)| pl == lp && is_free(&sl))
                };
                if free_dep { least_squares = false; }
            }
        }
        // Working memory: each simulation keeps its own scratch (dense Jacobian-sized matrices, derivatives of its
        // values, forward sensitivities of every free parameter). Refused above a limit rather than exhaust memory.
        {
            let (nf, ni, nl) = (free.len() as f64, m.ni() as f64, (np + nx) as f64);
            let x = nx as f64;
            let per = |pre: bool| 8.0 * (3.0 * x * x + ni * ni + ni * m.nr as f64 + (1.0 + pre as u8 as f64) * nl * nf + 20.0 * nf * x);
            let total: f64 = conds.iter().map(|c| per(c.pre.is_some())).sum();
            if total > SCRATCH_LIMIT {
                return Err(format!("too large for forward sensitivities: about {:.0} GB of working memory ({} simulations, {nx} states, \
                                    {} free parameters); problems this size need adjoint sensitivities, which are not available yet",
                                   total / 1e9, conds.len(), free.len()));
            }
        }
        let base_keys = (0..np).map(Key::Par).chain((0..nx).map(Key::Spec)).collect();
        let mut fpos = vec![None; def.params.len()];
        for (f, &j) in free.iter().enumerate() { fpos[j] = Some(f); }
        let mut loc = vec![(0, 0); def.measurements.len()];
        for (ci, c) in conds.iter().enumerate() {
            for (k, &(_, _, q)) in c.meas.iter().enumerate() { loc[q] = (ci, k); }
        }
        let mut p = Problem {
            params: def.params, free, observables: def.observables, measurements: def.measurements, least_squares, priors,
            rtol: 1e-8, atol: 1e-12, gradient: Gradient::Forward, extras, pre, pre_d, cexprs: cexprs.into_inner(), obs, obs_d, ph_base, obs_time: ph_base + nph, ph, tconds, conds, base_keys, dir_ks,
            sens: (0..=compartment_models.len()).map(|_| OnceLock::new()).collect(), compartment_models,
            fpos, dyn_free: vec![], loc, state_outs: (0..nx as u32).collect(), asg, sim_outs, pool: Mutex::new(vec![]), model,
        };
        let mut reach = vec![false; p.free.len()];
        for c in &p.tconds {
            for s in &c.leaf {
                let mut mark = |j: usize| if let Some(f) = p.fpos[j] { reach[f] = true; };
                match *s {
                    Slot::Par(j, _) => mark(j),
                    Slot::Expr(k, _) => for &j in &p.cexprs[k].leaves { mark(j) },
                    Slot::Const(_) => {}
                }
            }
        }
        p.dyn_free = (0..p.free.len()).filter(|&f| reach[f]).collect();
        Ok(p)
    }

    pub fn n_free(&self) -> usize { self.free.len() }
    /// Measurements in the objective.
    pub fn n_data(&self) -> usize { self.measurements.len() }
    /// Some estimated parameter has a prior.
    pub fn has_priors(&self) -> bool { !self.priors.is_empty() }
    pub fn free_ids(&self) -> Vec<String> { self.free.iter().map(|&j| self.params[j].id.clone()).collect() }
    /// Bounds of the free parameters on their scales.
    pub fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
        self.free.iter().map(|&j| { let p = &self.params[j]; (p.scale.scale(p.lb), p.scale.scale(p.ub)) }).unzip()
    }
    /// log |d theta / d x| summed over the free parameters whose prior is defined on their linear value (every kind
    /// but parameterScale*) while they are estimated on a log scale: the term that turns those priors into a density
    /// on the scales the parameters are sampled on (MCMC). Optimisation does not need it (PEtab and AMICI leave it
    /// out of the objective); a parameter without a prior is uniform on its scale and adds nothing.
    pub fn sampling_log_jacobian(&self, x: &[f64]) -> f64 {
        use PriorKind::*;
        self.priors.iter().filter(|(_, pr)| !matches!(pr.kind, ParameterScaleUniform | ParameterScaleNormal | ParameterScaleLaplace))
            .map(|&(f, _)| match self.params[self.free[f]].scale {
                Scale::Lin => 0.0,
                Scale::Log => x[f],
                Scale::Log10 => x[f] * std::f64::consts::LN_10 + std::f64::consts::LN_10.ln(),
            }).sum()
    }
    /// Derivative of sampling_log_jacobian with respect to each free parameter (constant: 1 on a log scale, ln 10
    /// on log10, for parameters whose prior is on their linear value).
    pub fn sampling_log_jacobian_grad(&self) -> Vec<f64> {
        use PriorKind::*;
        let mut g = vec![0.0; self.free.len()];
        for &(f, ref pr) in &self.priors {
            if matches!(pr.kind, ParameterScaleUniform | ParameterScaleNormal | ParameterScaleLaplace) { continue; }
            g[f] = match self.params[self.free[f]].scale { Scale::Lin => 0.0, Scale::Log => 1.0, Scale::Log10 => std::f64::consts::LN_10 };
        }
        g
    }
    /// Nominal values of the free parameters on their scales.
    pub fn nominal(&self) -> Vec<f64> { self.free.iter().map(|&j| { let p = &self.params[j]; p.scale.scale(p.nominal) }).collect() }

    fn model_of(&self, mi: usize) -> &Model { if mi == 0 { &self.model } else { &self.compartment_models[mi - 1] } }

    /// The parameter derivatives sensitivities need, for compiled model mi (built on first use).
    fn sens_setup(&self, mi: usize) -> Arc<SensSetup> {
        self.sens[mi].get_or_init(|| Arc::new(sens_setup(self.model_of(mi), &self.dir_ks))).clone()
    }

    fn new_scratch(&self) -> Scratch {
        let m = &self.model;
        let (nx, np, nf) = (m.nx, m.pnames.len(), self.free.len());
        let nl = np + nx;
        let nw = nx + self.asg.len();
        let conds = self.conds.iter().map(|c| {
            let nt = c.times.len();
            CondScratch {
                w: self.model_of(c.model).work(), regs: self.pre.regs(), vals: vec![0.0; nl], dpre: vec![0.0; nl * nf], x: vec![0.0; nt * nw],
                pvals: if c.pre.is_some() { vec![0.0; nl] } else { vec![] }, pdpre: if c.pre.is_some() { vec![0.0; nl * nf] } else { vec![] },
                oregs: self.obs.regs(), dleaf: Vec::with_capacity(nl), dextra: Vec::with_capacity(self.extras.len()),
                st: None,
                pred: vec![0.0; c.meas.len() * (2 + 2 * nf)], err: None,
                ss0: if c.pre.is_some() || c.nfin < nt { vec![0.0; nx * (1 + nf)] } else { vec![] }, xss: vec![],
                traj: None, seeds: vec![], lam0: vec![], quad: vec![], adj_g: vec![], adj_used: false, sdx: vec![],
            }
        }).collect();
        Scratch { pv: vec![0.0; self.params.len()], dpv: vec![0.0; self.params.len()], conds }
    }

    /// Run `f` with a scratch from the pool (a new one if none is free) and give it back afterwards. Parallel
    /// evaluations (multistart) each hold their own, so they never wait for each other.
    fn with_scratch<T>(&self, f: impl FnOnce(&mut Scratch) -> T) -> T {
        let free = self.pool.lock().unwrap().pop();
        let mut s = free.unwrap_or_else(|| self.new_scratch());
        let r = f(&mut s);
        self.pool.lock().unwrap().push(s);
        r
    }

    /// Effective parameters and initial state of table condition `c` into vals, with their derivatives into dpre if
    /// `grad`.
    #[allow(clippy::too_many_arguments)]
    fn pre_values(&self, c: &TCond, regs: &mut [f64], vals: &mut [f64], dpre: &mut [f64], dleaf: &mut Vec<(usize, usize, f64)>,
                  pv: &[f64], dpv: &[f64], grad: bool) {
        let (nx, np, nf) = (self.model.nx, self.model.pnames.len(), self.free.len());
        let nl = np + nx;
        dleaf.clear();
        for (l, s) in c.leaf.iter().enumerate() {
            regs[l] = match *s {
                Slot::Const(v) => v,
                Slot::Par(j, f) => {
                    if let Some(q) = self.fpos[j] { dleaf.push((l, q, f * dpv[j])); }
                    f * pv[j]
                }
                Slot::Expr(k, f) => {
                    let ce = &self.cexprs[k];
                    let mut r = ce.tape.regs(); // ponytail: allocates (formula conditions only, a few per evaluation)
                    for (i, &j) in ce.leaves.iter().enumerate() { r[i] = pv[j]; }
                    ce.tape.run_all(&mut r);
                    for (m, &i) in ce.at.iter().enumerate() {
                        let j = ce.leaves[i as usize];
                        if let Some(q) = self.fpos[j] { dleaf.push((l, q, f * r[ce.tape.outs[1 + m] as usize] * dpv[j])); }
                    }
                    f * r[ce.tape.outs[0] as usize]
                }
            };
        }
        self.pre.run_all(regs);
        for (v, &r) in vals.iter_mut().zip(&self.pre.outs[..nl]) { *v = regs[r as usize]; }
        for i in 0..nx { if c.fixed_init[i] { vals[np + i] = regs[np + i]; } }
        for &k in &c.fixed_par { vals[k] = regs[k]; }
        if grad {
            dpre.fill(0.0);
            for (q, &(row, l)) in self.pre_d.iter().enumerate() {
                let row = row as usize;
                if (row >= np && c.fixed_init[row - np]) || (row < np && c.fixed_par.binary_search(&row).is_ok()) { continue; }
                let d = regs[self.pre.outs[nl + q] as usize];
                for &(ll, f, dl) in dleaf.iter() { if ll == l as usize { dpre[row * nf + f] += d * dl; } }
            }
            for &(l, f, dl) in dleaf.iter() { if l >= np && c.fixed_init[l - np] { dpre[l * nf + f] += dl; } }
        }
    }

    /// Whether condition `c` can take an adjoint gradient: no pre-equilibration, no steady-state measurements, a
    /// model the adjoint supports, and BDF (the interpolant the backward pass reads).
    fn adjoint_condition(&self, c: &Cond) -> bool { self.adjoint_refusal(c).is_none() }

    /// Why condition `c` takes forward sensitivities under gradient_method 'adjoint', if it does.
    fn adjoint_refusal(&self, c: &Cond) -> Option<String> {
        if self.rtol >= crate::model::BDF_BELOW_RTOL { return Some("rtol at or above 2e-5 (Rodas4, not BDF)".into()); }
        if c.pre.is_some() { return Some("pre-equilibration".into()); }
        if c.nfin < c.times.len() { return Some("steady-state measurements".into()); }
        if let Some(why) = self.model_of(c.model).adjoint_unsupported() { return Some(why.into()); }
        // Event triggers and switches in rate laws: checked in the run (adjoint_backward's `moving`), where only a
        // crossing whose time moves with the parameters and that fires an event or makes the rates jump is refused
        let setup = self.sens_setup(c.model);
        // events that set parameters: only inputs (a value no state or estimated parameter moves, into a parameter
        // no estimated parameter moves)
        for (e, a, _) in self.model_of(c.model).event_param_assignments() {
            if setup.ev_at.iter().any(|&(ee, aa, _)| ee as usize == e && aa as usize == a) {
                return Some("events that assign parameters values depending on the states or estimated parameters".into());
            }
        }
        None
    }

    /// Per simulated condition (in order): None if its gradient can be adjoint, else why it uses forward
    /// sensitivities.
    pub fn adjoint_coverage(&self) -> Vec<(String, Option<String>)> {
        self.conds.iter().map(|c| (c.id.clone(), self.adjoint_refusal(c))).collect()
    }

    /// `condition_with`, falling back to forward sensitivities if an adjoint run fails.
    fn condition(&self, c: &Cond, cs: &mut CondScratch, pv: &[f64], dpv: &[f64], grad: bool, adj: Option<Option<&Data>>) -> Result<(), String> {
        cs.adj_used = false;
        match self.condition_with(c, cs, pv, dpv, grad, adj) {
            Err(e) if adj.is_some() && e == ADJ_FAILED => self.condition_with(c, cs, pv, dpv, grad, None),
            r => r,
        }
    }

    /// One simulation: fills cs.pred for its measurements, with the derivatives if `grad`. `adj`: Some (with the
    /// data the objective uses) for an adjoint gradient, which goes into cs.adj_g; cs.pred's derivatives then hold
    /// only the direct terms (observables' and noise's own dependence on the parameters).
    fn condition_with(&self, c: &Cond, cs: &mut CondScratch, pv: &[f64], dpv: &[f64], grad: bool, adj: Option<Option<&Data>>) -> Result<(), String> {
        let fwd = grad && adj.is_none();
        let m = self.model_of(c.model);
        let (nx, np, nf) = (m.nx, m.pnames.len(), self.free.len());
        let nk = self.dir_ks.len();
        // sensitivity directions: one per free parameter that reaches the model (dyn[d] is direction d's free index)
        let (dyn_, nd) = (&self.dyn_free, self.dyn_free.len());
        let CondScratch { w, regs, vals, dpre, pvals, pdpre, x, oregs, dleaf, dextra, st, pred, ss0, xss, traj, seeds, lam0, quad, adj_g, adj_used, sdx, .. } = cs;
        if adj.is_none() { if let Some(t) = w.traj.take() { *traj = Some(t); } } // no recording outside the adjoint
        sdx.clear();
        let tc = &self.tconds[c.sim];
        self.pre_values(tc, regs, vals, dpre, dleaf, pv, dpv, grad);
        if fwd { st.get_or_insert_with(|| Box::new(m.sens_state(self.sens_setup(c.model), nd))); }
        // sensitivities start from the derivatives of a condition's values
        let seed = |sv: &mut SensState, d: &[f64]| {
            for (di, &f) in dyn_.iter().enumerate() {
                for i in 0..nx { sv.s[di * nx + i] = d[(np + i) * nf + f]; }
                for (q, &k) in self.dir_ks.iter().enumerate() { sv.c[di * nk + q] = d[k * nf + f]; }
            }
        };
        // the steady state from w.s (parameters loaded), with its sensitivities from those in st if `grad`: Newton
        // (with integration towards it) and the implicit function theorem first. Where Newton cannot confirm it
        // (a singular Jacobian, e.g. species at zero with no flux through them), the state and its sensitivities
        // are integrated with the problem's own integrator until neither changes over a decade of time and the
        // rates are zero to the tolerances (AMICI's integrate-if-Newton-fails). Objective and gradient then take
        // the same path, the sensitivities staying those of the integrated state.
        // `cont`: the integration fallback continues the event state in w (trigger values) instead of starting
        // afresh; `integrated` tells whether the steady state came from it (else from Newton, no events run)
        // `t0`: the time the integration starts from (0 for pre-equilibration, the last measurement time after a
        // run, so time-triggered events that already fired do not fire again)
        let steady = |w: &mut Work, st: &mut Option<Box<SensState>>, s0: &mut [f64], xss: &mut Vec<f64>, cont: bool,
                      integrated: &mut bool, t0: f64| -> bool {
            *integrated = false;
            s0[..nx].copy_from_slice(&w.s);
            if grad { if let Some(sv) = st.as_deref() { s0[nx..nx + sv.s.len()].copy_from_slice(&sv.s); } }
            // with events, no Newton: it jumps to a steady state of the equations as they are, skipping any event
            // the trajectory would fire on the way (and the engine's own integration towards it runs no events).
            // The integration below follows the trajectory, events included
            let newton = !m.has_events() && m.steady_state(w);
            if newton {
                if !grad { return true; }
                w.sens = st.take();
                let ok = m.steady_state_sens(w);
                *st = w.sens.take();
                if ok { return true; }
            }
            const DT: [f64; 10] = [0.0, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
            let tss: [f64; 10] = DT.map(|d| t0 + d);
            let nt = tss.len();
            w.s.copy_from_slice(&s0[..nx]);
            xss.resize(nt * nx, 0.0);
            let ok = if grad {
                let sv = st.as_deref_mut().unwrap();
                let ns = sv.s.len();
                sv.s.copy_from_slice(&s0[nx..nx + ns]);
                w.sens = st.take();
                let ok = if cont { m.simulate_sens_cont(w, &tss, self.rtol, self.atol, &self.state_outs, xss) }
                         else { m.simulate_sens(w, &tss, self.rtol, self.atol, &self.state_outs, xss) };
                *st = w.sens.take();
                ok
            } else if cont {
                m.simulate_cont(w, &tss, self.rtol, self.atol, &self.state_outs, xss)
            } else {
                m.simulate(w, &tss, self.rtol, self.atol, &self.state_outs, xss)
            };
            if !ok { return false; }
            *integrated = true;
            let n = nd * nx;
            let (rtol, atol) = (self.rtol, self.atol);
            let same = |a: &[f64], b: &[f64], asc: &[f64]| {
                a.iter().zip(b).enumerate().all(|(i, (&p, &q))| (q - p).abs() <= atol * asc[i % nx] + rtol * q.abs())
            };
            for k in 1..nt {
                let (a, b) = (&xss[(k - 1) * nx..k * nx], &xss[k * nx..(k + 1) * nx]);
                if !same(a, b, &w.atol_scale) { continue; }
                // sensitivities: per direction in the max norm (componentwise, near-zero entries would be held to
                // the round-off of large Jacobian entries times the others)
                if grad {
                    let o = &st.as_deref().unwrap().out;
                    let (sa, sb) = (&o[(k - 1) * n..k * n], &o[k * n..(k + 1) * n]);
                    let settled = sa.chunks(nx).zip(sb.chunks(nx)).all(|(a, b)| {
                        let d = a.iter().zip(b).map(|(p, q)| (q - p).abs()).fold(0.0f64, f64::max);
                        d <= atol + rtol * b.iter().map(|q| q.abs()).fold(0.0f64, f64::max)
                    });
                    if !settled { continue; }
                }
                if !m.rates_converged(w, b, tss[k], rtol, atol) { continue; }
                w.s.copy_from_slice(b);
                if grad {
                    let sv = st.as_deref_mut().unwrap();
                    let SensState { s, out, .. } = sv;
                    s.copy_from_slice(&out[k * n..(k + 1) * n]);
                }
                return true;
            }
            false
        };
        // pre-equilibration: the steady state of the pre-equilibration condition, from which the simulation starts
        // (states the simulation condition sets excepted)
        let mut carried: Option<Vec<bool>> = None;
        if let Some(p) = c.pre {
            self.pre_values(&self.tconds[p], regs, pvals, pdpre, dleaf, pv, dpv, grad);
            m.load(w, &self.base_keys, pvals);
            if let Some(sv) = st.as_deref_mut() { if grad { seed(sv, pdpre); } }
            let mut integrated = false;
            if !steady(w, st, ss0, xss, false, &mut integrated, 0.0) { return Err(format!("no steady state in pre-equilibration for condition '{}'", c.id)); }
            // the main simulation continues the triggers' state (PEtab: events that fired during pre-equilibration
            // do not fire again because the run restarts): as integrated, or at the steady state if Newton found it
            if m.has_events() {
                carried = Some(if integrated { m.event_state(w).0 } else { m.trigger_values(w, c.times[0]) });
            }
            for i in 0..nx {
                if tc.fixed_init[i] { continue; }
                vals[np + i] = w.s[i];
                if let Some(sv) = st.as_deref() { if grad { for (di, &f) in dyn_.iter().enumerate() { dpre[(np + i) * nf + f] = sv.s[di * nx + i]; } } }
            }
            // a parameter an event changed during pre-equilibration keeps that value, and its derivative (c), in
            // the main simulation, unless the simulation condition sets it (as the states; AMICI likewise)
            for &(k, q) in &self.asg {
                if tc.set_par[k] { continue; }
                vals[k] = m.param_value(w, k);
                if let Some(sv) = st.as_deref() { if grad { for (di, &f) in dyn_.iter().enumerate() { dpre[k * nf + f] = sv.c[di * nk + q]; } } }
            }
        }
        // the model, with the sensitivities of every free parameter integrated alongside it if `grad`
        m.load(w, &self.base_keys, vals);
        let cont = carried.is_some();
        if let Some(prev) = carried { m.set_event_state(w, prev, vec![])?; }
        let fin = &c.times[..c.nfin];
        // rows of x: the states, then the event-assigned parameters (their values at each output time)
        let (na, nw) = (self.asg.len(), nx + self.asg.len());
        // adjoint: the run records its steps for the backward pass
        if adj.is_some() {
            let mut tr = traj.take().unwrap_or_default();
            tr.clear();
            w.traj = Some(tr);
        }
        let ok = if fwd {
            let sv = st.as_deref_mut().unwrap();
            seed(sv, dpre);
            w.sens = st.take();
            let ok = if cont { m.simulate_sens_cont(w, fin, self.rtol, self.atol, &self.sim_outs, &mut x[..c.nfin * nw]) }
                     else { m.simulate_sens(w, fin, self.rtol, self.atol, &self.sim_outs, &mut x[..c.nfin * nw]) };
            *st = w.sens.take();
            ok
        } else if cont {
            m.simulate_cont(w, fin, self.rtol, self.atol, &self.sim_outs, &mut x[..c.nfin * nw])
        } else {
            m.simulate(w, fin, self.rtol, self.atol, &self.sim_outs, &mut x[..c.nfin * nw])
        };
        if !ok { return Err(format!("simulation failed in condition '{}'", c.id)); }
        // steady-state measurements: the steady state reached from the last finite time
        if c.nfin < c.times.len() {
            let last = c.nfin - 1;
            w.s.copy_from_slice(&x[last * nw..last * nw + nx]);
            if let Some(sv) = st.as_deref_mut() {
                if grad { let n = nd * nx; sv.s.copy_from_slice(&sv.out[last * n..c.nfin * n]); }
            }
            // continuing the run's event state (an event that fired before does not fire again at a restart); only
            // with events, so a model with delays still starts the fallback's delay history afresh
            let mut integrated = false;
            // the run's sensitivities at the measurement times, set aside: an integration towards the steady state
            // records its own in the same buffers
            let kept = if grad { st.as_deref_mut().map(|sv| (std::mem::take(&mut sv.out), std::mem::take(&mut sv.out_c))) } else { None };
            if !steady(w, st, ss0, xss, m.has_events(), &mut integrated, c.times[last]) { return Err(format!("no steady state in condition '{}'", c.id)); }
            if let (Some(sv), Some((o, oc))) = (st.as_deref_mut(), kept) { sv.out = o; sv.out_c = oc; }
            for ti in c.nfin..c.times.len() {
                x[ti * nw..ti * nw + nx].copy_from_slice(&w.s);
                for (a, &(k, _)) in self.asg.iter().enumerate() { x[ti * nw + nx + a] = m.param_value(w, k); }
            }
            if let Some(sv) = st.as_deref_mut() {
                if grad {
                    let n = nd * nx;
                    sv.out.resize(c.times.len() * n, 0.0);
                    let (o, s) = (&mut sv.out, &sv.s);
                    for ti in c.nfin..c.times.len() { o[ti * n..(ti + 1) * n].copy_from_slice(s); }
                    if !sv.out_c.is_empty() {
                        let n = sv.c.len();
                        sv.out_c.resize(c.times.len() * n, 0.0);
                        let (o, cc) = (&mut sv.out_c, &sv.c);
                        for ti in c.nfin..c.times.len() { o[ti * n..(ti + 1) * n].copy_from_slice(cc); }
                    }
                }
            }
        }
        // observables, noise and their derivatives
        oregs[nx..nx + np].copy_from_slice(&vals[..np]);
        dextra.clear();
        for (e, &j) in self.extras.iter().enumerate() {
            oregs[nx + np + e] = pv[j];
            if let Some(f) = self.fpos[j] { dextra.push((e, f, dpv[j])); }
        }
        self.obs.prep(oregs);
        let stride = 2 + 2 * nf;
        for (k, &(ti, o, q)) in c.meas.iter().enumerate() {
            oregs[..nx].copy_from_slice(&x[ti * nw..ti * nw + nx]);
            if na > 0 {
                // event-assigned parameters at this output time (their values may differ from the start's)
                for (a, &(kk, _)) in self.asg.iter().enumerate() { oregs[nx + kk] = x[ti * nw + nx + a]; }
                self.obs.prep(oregs);
            }
            oregs[self.obs_time] = c.times[ti];
            for &(l, sl) in &self.ph[q] {
                oregs[self.ph_base + l as usize] = match sl { Slot::Const(v) => v, Slot::Par(j, f) => f * pv[j], Slot::Expr(..) => f64::NAN };
            }
            self.obs.run(oregs);
            let p = &mut pred[k * stride..(k + 1) * stride];
            p[0] = oregs[self.obs.outs[2 * o] as usize];
            p[1] = oregs[self.obs.outs[2 * o + 1] as usize];
            if !grad { continue; }
            let (dy, ds) = p[2..].split_at_mut(nf);
            dy.fill(0.0);
            ds.fill(0.0);
            for &(is_sig, l, r) in &self.obs_d[o] {
                let d = oregs[r as usize];
                let acc = if is_sig { &mut ds[..] } else { &mut dy[..] };
                let l = l as usize;
                if l < nx {
                    if !fwd { sdx.push((k, is_sig, l, d)); } // adjoint: the state part comes from lambda
                    else if let Some(sv) = st.as_deref() { for (di, &f) in dyn_.iter().enumerate() { acc[f] += d * sv.out[(ti * nd + di) * nx + l]; } }
                } else if l < nx + np {
                    let kk = l - nx;
                    match (self.asg.iter().find(|e| e.0 == kk), st.as_deref()) {
                        // an event-assigned parameter: its derivative at this output time (c recorded there)
                        (Some(&(_, qc)), Some(sv)) if !sv.out_c.is_empty() => {
                            for (di, &f) in dyn_.iter().enumerate() { acc[f] += d * sv.out_c[(ti * nd + di) * nk + qc]; }
                        }
                        _ => for f in 0..nf { acc[f] += d * dpre[kk * nf + f]; },
                    }
                } else if l < self.ph_base {
                    for &(e, f, de) in dextra.iter() { if e == l - nx - np { acc[f] += d * de; } }
                } else if let Some(&(_, Slot::Par(j, fac))) = self.ph[q].iter().find(|e| e.0 as usize == l - self.ph_base) {
                    if let Some(f) = self.fpos[j] { acc[f] += d * fac * dpv[j]; }
                }
            }
        }
        if let Some(data) = adj {
            // a parameter an event sets must not depend on the estimated ones before it either (its derivative would
            // change at the event, which the backward pass does not carry): else forward sensitivities
            if self.asg.iter().any(|&(k, _)| dpre[k * nf..(k + 1) * nf].iter().any(|&d| d != 0.0)) { return Err(ADJ_FAILED.into()); }
            // the comparisons whose crossing times move with the estimated parameters: those of a state, and those
            // of a parameter that depends on the estimated ones (Smith's `time >= t_ins` does not)
            let setup = self.sens_setup(c.model);
            let moved = |k: usize| dpre[k * nf..(k + 1) * nf].iter().any(|&d| d != 0.0);
            let mut moving = vec![false; m.n_comparisons()];
            for &(cq, what) in &setup.sw_at {
                if what != u32::MAX && ((what as usize) < nx || moved(self.dir_ks[what as usize - nx])) { moving[cq as usize] = true; }
            }
            // the seeds: d nllh / d x at each output time, through the observables and noise of its measurements
            seeds.clear();
            seeds.resize(c.nfin * nx, 0.0);
            for &(k, is_sig, l, d) in sdx.iter() {
                let (ti, o, q) = c.meas[k];
                let (gy, gs) = self.dnll(q, o, pred[k * stride], pred[k * stride + 1], data);
                seeds[ti * nx + l] += d * if is_sig { gs } else { gy };
            }
            lam0.resize(nx, 0.0);
            quad.clear();
            quad.resize(nk, 0.0);
            let ok = m.adjoint_backward(w, &setup, fin, seeds, self.rtol, &moving, lam0, quad);
            *traj = w.traj.take();
            if !ok { return Err(ADJ_FAILED.into()); }
            // dnllh/dtheta (state part) = sum_q quad_q dp_q/dtheta + lambda(t0) . dx0/dtheta
            adj_g.clear();
            adj_g.resize(nf, 0.0);
            for (qk, &k) in self.dir_ks.iter().enumerate() {
                if quad[qk] != 0.0 { for (g, &dp) in adj_g.iter_mut().zip(&dpre[k * nf..(k + 1) * nf]) { *g += quad[qk] * dp; } }
            }
            for i in 0..nx {
                if lam0[i] != 0.0 { for (g, &dp) in adj_g.iter_mut().zip(&dpre[(np + i) * nf..(np + i + 1) * nf]) { *g += lam0[i] * dp; } }
            }
            *adj_used = true;
        }
        Ok(())
    }

    /// d nllh / d y and d nllh / d sigma of measurement q (observable o) at (y, sigma), with the data the
    /// objective uses; 0 where its likelihood is undefined (the objective reports that).
    fn dnll(&self, q: usize, o: usize, y: f64, sig: f64, data: Option<&Data>) -> (f64, f64) {
        let (value, w) = data.map_or((self.measurements[q].value, 1.0), |d| (d.values[q], d.weights[q]));
        if w == 0.0 { return (0.0, 0.0); }
        let ob = &self.observables[o];
        let (hy, dh) = ob.transform.h(y);
        let r = hy - ob.transform.h(value).0;
        if !r.is_finite() || !(sig > 0.0) || !sig.is_finite() { return (0.0, 0.0); }
        match ob.noise {
            Noise::Normal => (w * r / (sig * sig) * dh, w * (1.0 / sig - r * r / (sig * sig * sig))),
            Noise::Laplace => (w * r.signum() / sig * dh, w * (1.0 / sig - r.abs() / (sig * sig))),
        }
    }

    /// Every condition at theta (in parallel), into s.
    /// `adj`: an adjoint gradient where a condition allows one (Some, with the objective's data).
    fn run(&self, theta: &[f64], grad: bool, adj: Option<Option<&Data>>, s: &mut Scratch) -> Result<(), String> {
        if theta.len() != self.free.len() { return Err(format!("expected {} parameter values, got {}", self.free.len(), theta.len())); }
        if let Some(f) = theta.iter().position(|v| !v.is_finite()) {
            let (id, scale) = (&self.params[self.free[f]].id, self.params[self.free[f]].scale);
            return Err(if theta[f].is_nan() {
                format!("parameter '{id}' has no value: an estimated parameter that is not in the model needs a nominal value")
            } else if theta[f] == f64::NEG_INFINITY && scale != Scale::Lin {
                format!("parameter '{id}' is 0 or negative, which has no logarithm: on its {} scale it needs a positive \
                         nominal value or start", scale.name())
            } else {
                format!("parameter '{id}' is {}", theta[f])
            });
        }
        let Scratch { pv, dpv, conds } = s;
        for (j, p) in self.params.iter().enumerate() { pv[j] = p.nominal; dpv[j] = 0.0; }
        for (f, &j) in self.free.iter().enumerate() {
            let sc = self.params[j].scale;
            pv[j] = sc.unscale(theta[f]);
            dpv[j] = sc.dunscale(theta[f]);
        }
        let (pv, dpv) = (&*pv, &*dpv);
        conds.par_iter_mut().zip(self.conds.par_iter()).for_each(|(cs, c)| {
            let a = adj.filter(|_| self.adjoint_condition(c));
            cs.err = self.condition(c, cs, pv, dpv, grad, a).err();
        });
        for cs in conds.iter_mut() { if let Some(e) = cs.err.take() { return Err(e); } }
        Ok(())
    }

    /// Negative log-likelihood at theta (free parameters on their scales), with its gradient if `grad`, and the
    /// residuals and their Jacobian if `res` (least-squares problems only). A failed simulation or an
    /// undefined value (log of a negative observable) is an error; optimizers treat it as a rejected point.
    /// Sums run over the measurements in table order, so the result does not depend on the number of threads.
    pub fn evaluate(&self, theta: &[f64], grad: bool, res: bool) -> Result<Eval, String> { self.evaluate_data(theta, grad, res, None) }

    /// `evaluate` with the measurements' values and weights replaced by `data` (None: the problem's own data,
    /// weight 1). The objective is the weighted sum of the measurements' terms; residuals and Jacobian rows are
    /// scaled by the square root of the weight, so 0.5 |res|^2 keeps matching the weighted objective.
    pub fn evaluate_data(&self, theta: &[f64], grad: bool, res: bool, data: Option<&Data>) -> Result<Eval, String> {
        self.eval_inner(theta, grad, res, res, data)
    }

    /// The objective and the residuals at theta without their Jacobian: one simulation, no sensitivities (an
    /// optimizer's trial point). `jac` is empty. Least-squares problems only.
    pub fn evaluate_residuals(&self, theta: &[f64], data: Option<&Data>) -> Result<Eval, String> {
        self.eval_inner(theta, false, true, false, data)
    }

    fn eval_inner(&self, theta: &[f64], grad: bool, res: bool, jac: bool, data: Option<&Data>) -> Result<Eval, String> {
        if res && !self.least_squares { return Err("residuals need normal noise that depends on no free parameter".into()); }
        if let Some(d) = data {
            let nm = self.measurements.len();
            if d.values.len() != nm || d.weights.len() != nm { return Err(format!("data: expected {nm} values and weights")); }
        }
        let nf = self.free.len();
        let stride = 2 + 2 * nf;
        self.with_scratch(|s| {
            // adjoint gradients for the objective alone; a residual Jacobian needs every dy/dtheta (forward)
            let adj = (grad && !jac && self.gradient == Gradient::Adjoint).then_some(data);
            self.run(theta, grad || jac, adj, s)?;
            let nm = self.measurements.len();
            let mut e = Eval { nllh: 0.0, ..Default::default() };
            if grad { e.grad = vec![0.0; nf]; }
            if res { e.res = Vec::with_capacity(nm); }
            if jac { e.jac = Vec::with_capacity(nm * nf); }
            for (q, ms) in self.measurements.iter().enumerate() {
                let (value, w) = data.map_or((ms.value, 1.0), |d| (d.values[q], d.weights[q]));
                if w == 0.0 {
                    if res { e.res.push(0.0); }
                    if jac { e.jac.extend(std::iter::repeat_n(0.0, nf)); }
                    continue;
                }
                let (ci, k) = self.loc[q];
                let o = &self.observables[self.conds[ci].meas[k].1];
                let p = &s.conds[ci].pred[k * stride..(k + 1) * stride];
                let (y, sig) = (p[0], p[1]);
                let (dy, ds) = (&p[2..2 + nf], &p[2 + nf..]);
                let (hy, dh) = o.transform.h(y);
                let (hm, _) = o.transform.h(value);
                let r = hy - hm;
                if !r.is_finite() || !(sig > 0.0) || !sig.is_finite() {
                    return Err(format!("measurement {}: undefined likelihood (observable {y}, sigma {sig})", q + 1));
                }
                let lj = o.transform.log_jac(value);
                match o.noise {
                    Noise::Normal => {
                        e.nllh += w * (0.5 * (2.0 * PI * sig * sig).ln() + lj + 0.5 * (r / sig).powi(2));
                        if grad {
                            for f in 0..nf {
                                e.grad[f] += w * (ds[f] / sig + r / (sig * sig) * dh * dy[f] - r * r / (sig * sig * sig) * ds[f]);
                            }
                        }
                    }
                    Noise::Laplace => {
                        e.nllh += w * ((2.0 * sig).ln() + lj + r.abs() / sig);
                        if grad {
                            for f in 0..nf {
                                e.grad[f] += w * (ds[f] / sig + r.signum() / sig * dh * dy[f] - r.abs() / (sig * sig) * ds[f]);
                            }
                        }
                    }
                }
                if res {
                    let sw = w.sqrt();
                    e.res.push(sw * r / sig);
                    if jac { e.jac.extend((0..nf).map(|f| sw * dh * dy[f] / sig)); }
                }
            }
            if grad {
                for cs in s.conds.iter().filter(|cs| cs.adj_used) { for (g, &a) in e.grad.iter_mut().zip(&cs.adj_g) { *g += a; } }
            }
            for &(f, pr) in &self.priors {
                let (v, d) = pr.nlp(self.params[self.free[f]].scale, theta[f]);
                if !v.is_finite() { return Err(format!("parameter '{}' is outside the support of its prior", self.params[self.free[f]].id)); }
                e.prior += v;
                if grad { e.grad[f] += d; }
                if res && pr.is_normal() {
                    let (x, dx) = pr.arg(self.params[self.free[f]].scale, theta[f]);
                    e.res.push((x - pr.a) / pr.b);
                    if jac { e.jac.extend((0..nf).map(|g| if g == f { dx / pr.b } else { 0.0 })); }
                }
            }
            e.nllh += e.prior;
            Ok(e)
        })
    }

    /// Simulated observable (y) and noise standard deviation (sigma) of every measurement at theta, in
    /// measurement order.
    pub fn predict(&self, theta: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        let stride = 2 + 2 * self.free.len();
        self.with_scratch(|s| {
            self.run(theta, false, None, s)?;
            Ok(self.loc.iter().map(|&(ci, k)| (s.conds[ci].pred[k * stride], s.conds[ci].pred[k * stride + 1])).unzip())
        })
    }

    /// Simulated observable (y) of every measurement at theta and its derivatives dy/dtheta (measurements x free
    /// parameters, row-major, on the parameters' scales), in measurement order.
    pub fn predict_sens(&self, theta: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        let nf = self.free.len();
        let stride = 2 + 2 * nf;
        self.with_scratch(|s| {
            self.run(theta, true, None, s)?;
            let mut y = Vec::with_capacity(self.loc.len());
            let mut dy = Vec::with_capacity(self.loc.len() * nf);
            for &(ci, k) in &self.loc {
                let p = &s.conds[ci].pred[k * stride..(k + 1) * stride];
                y.push(p[0]);
                dy.extend_from_slice(&p[2..2 + nf]);
            }
            Ok((y, dy))
        })
    }

    /// Residuals for diagnostics at theta, one row per measurement in measurement order:
    /// [measurement, simulation, sigma, residual, standardized residual], with residual = measurement - simulation
    /// and standardized residual = (h(measurement) - h(simulation)) / sigma, h the observable's transformation
    /// (lin, log, log10). Data minus model, the usual sign for residual plots (the residuals of `evaluate`, used by
    /// least squares, are model minus data). Defined for every noise model, not only least squares: when model and
    /// noise model fit the data, the standardized residuals scatter as N(0, 1) (normal noise) or as a Laplace
    /// distribution of scale 1 (laplace noise).
    pub fn residual_table(&self, theta: &[f64]) -> Result<Vec<[f64; 5]>, String> {
        let (y, sig) = self.predict(theta)?;
        Ok(self.measurements.iter().enumerate().map(|(q, ms)| {
            let (ci, k) = self.loc[q];
            let h = &self.observables[self.conds[ci].meas[k].1].transform;
            let (m, s) = (ms.value, sig[q]);
            [m, y[q], s, m - y[q], (h.h(m).0 - h.h(y[q]).0) / s]
        }).collect())
    }

    /// Simulated observables (y) of every measurement at theta, in measurement order.
    pub fn simulate_measurements(&self, theta: &[f64]) -> Result<Vec<f64>, String> {
        let stride = 2 + 2 * self.free.len();
        self.with_scratch(|s| {
            self.run(theta, false, None, s)?;
            Ok(self.loc.iter().map(|&(ci, k)| s.conds[ci].pred[k * stride]).collect())
        })
    }
}
