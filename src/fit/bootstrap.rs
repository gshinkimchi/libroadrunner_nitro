//! Bootstrap (spec: "Parameter uncertainty", stage 3): the distribution of the estimates over replicate data sets,
//! each fitted again, and percentile intervals from it.
//!
//! - Nonparametric: each replicate draws the measurements with replacement; a measurement drawn c times counts c
//!   times in the objective (weights; the model is never rebuilt).
//! - Parametric: each replicate is data simulated from the fit at theta with its noise model, the noise drawn on
//!   the observable's transformed scale (normal or Laplace with the measurement's sigma).
//! - Residual: each replicate is the fit at theta plus the fit's own residuals, drawn with replacement. The residuals
//!   are standardized first (divided by each measurement's sigma, on the observable's transformed scale), so that
//!   measurements with different errors share one pool, centred on 0 and scaled by sqrt(n / (n - k)), n measurements
//!   and k free parameters (fitted residuals are a little smaller than the errors they estimate); a drawn residual is
//!   multiplied back by the sigma of the measurement it goes to. The shape of the noise is the data's own, not
//!   assumed normal; the design (times, conditions) stays fixed.
//!
//! Each replicate is fitted, by default, with one local fit warm-started from theta (trust-region least squares or
//! L-BFGS-B, as `fit`). A local fit from theta can miss a replicate's best point when it lies elsewhere (another
//! optimum, or far along a flat valley) and can stall before converging, and the replicates lost or stuck that way are
//! the ones the data constrain least, so the intervals come out too narrow. Two options guard against it: `starts`
//! (a multistart: theta plus starts - 1 Latin hypercube points within the bounds, the lowest objective kept) and
//! `global` (a global search of the box, seeded with theta, then a local polish of its best point).
//! Replicates run in parallel, each with its own seeded random stream, so a given seed gives the same result, to
//! the last bit, whatever the number of threads. Intervals are the (1 - level) / 2 and (1 + level) / 2 quantiles
//! of the successful replicates' estimates (linear interpolation), on the parameters' scales.
use super::global::{minimize, normal, stream, Cost, Global, GlobalOptions};
use super::lbfgsb::{LbfgsbOptions, Objective};
use super::optimize::{in_pool, latin_hypercube, run_local, Local, LocalRun, Method, Progress};
use super::problem::{Data, Noise, Problem};
use super::trf::{Residuals, Status, TrfOptions};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Nonparametric, Parametric, Residual }

impl Kind {
    pub fn parse(s: &str) -> Result<Kind, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nonparametric" | "resample" => Ok(Kind::Nonparametric),
            "parametric" | "simulate" => Ok(Kind::Parametric),
            "residual" | "residuals" => Ok(Kind::Residual),
            _ => Err(format!("unknown bootstrap kind '{s}' (parametric, residual, nonparametric)")),
        }
    }
    pub fn name(self) -> &'static str {
        match self { Kind::Nonparametric => "nonparametric", Kind::Parametric => "parametric", Kind::Residual => "residual" }
    }
}

#[derive(Clone, Debug)]
pub struct BootstrapOptions {
    pub kind: Kind,
    /// replicates (default 1000: a 95% percentile interval rests on its 2.5% tails, and with 200 replicates
    /// those are about 5 values each, which makes intervals too short on average)
    pub n: usize,
    pub seed: u64,
    /// confidence level of the percentile intervals
    pub level: f64,
    pub method: Method,
    pub trf: TrfOptions,
    pub lbfgsb: LbfgsbOptions,
    /// worker threads (0: all cores)
    pub threads: usize,
    /// local fits per replicate: theta, then starts - 1 Latin hypercube points within the bounds; the lowest
    /// objective is kept (1: the single warm start)
    pub starts: usize,
    /// a global search of the box per replicate (seeded with theta), its best point then polished locally
    pub global: Option<Global>,
    pub global_opts: GlobalOptions,
}

impl Default for BootstrapOptions {
    fn default() -> Self {
        BootstrapOptions { kind: Kind::Parametric, n: 1000, seed: 0, level: 0.95, method: Method::Auto, trf: TrfOptions::default(),
                           lbfgsb: LbfgsbOptions::default(), threads: 0, starts: 1, global: None, global_opts: GlobalOptions::default() }
    }
}

#[derive(Clone, Debug)]
pub struct Replicate {
    /// the estimate (free parameters on their scales)
    pub x: Vec<f64>,
    /// the objective on the replicate's data
    pub nllh: f64,
    pub status: Status,
    /// the fit's own parameters (theta) on the replicate's data: a fit of the replicate must end at or below it,
    /// since it starts there; NaN if theta cannot be evaluated on that data
    pub nllh_theta: f64,
}

impl Replicate {
    /// The replicate's fit ended above theta's objective on the same data: in a worse valley than the point it
    /// started from (a run from theta that ran out of evaluations, beaten by a start that ended in a poor minimum).
    pub fn worse_than_theta(&self) -> bool {
        self.nllh_theta.is_finite() && self.nllh > self.nllh_theta + 1e-6 * self.nllh_theta.abs().max(1.0)
    }
    /// Used in the intervals: the replicate's fit ended at a minimum. L-BFGS-B's "no further decrease along the
    /// search direction" counts: started at the fit, it almost always means the minimum is reached to the precision
    /// of the integrated objective (Boehm: 108 of 1000 replicates). Left out: no evaluable point, budget used up,
    /// cancelled, or an end worse than theta on the same data (worse_than_theta).
    pub fn used(&self) -> bool {
        !matches!(self.status, Status::Failed | Status::MaxEval | Status::Cancelled) && self.nllh.is_finite()
            && !self.worse_than_theta()
    }
    /// Why the replicate is left out, or why its fit stopped.
    pub fn message(&self) -> &'static str {
        if self.nllh.is_finite() && self.worse_than_theta() && !matches!(self.status, Status::Failed | Status::MaxEval | Status::Cancelled) {
            "ended worse than the fit's own parameters on the same data (a poorer valley)"
        } else { self.status.message() }
    }
}

#[derive(Clone, Debug)]
pub struct Bootstrap {
    pub ids: Vec<String>,
    pub kind: Kind,
    pub level: f64,
    /// the starting fit
    pub x_opt: Vec<f64>,
    /// every replicate, in replicate order
    pub replicates: Vec<Replicate>,
    /// percentile intervals and medians per parameter (scale), over the replicates used (those that ended at a
    /// minimum)
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub median: Vec<f64>,
    /// replicates left out of the intervals: no evaluable point, evaluation budget used up, or cancelled
    pub n_failed: usize,
    /// per parameter: the fit is at a bound, so replicates started there tend to stay and the interval can look
    /// narrow while the data do not determine the parameter (its profile shows this)
    pub at_bound: Vec<bool>,
}

struct Wrap<'a> { p: &'a Problem, d: &'a Data, stop: &'a AtomicBool }

impl Residuals for Wrap<'_> {
    fn res(&self, x: &[f64]) -> Option<Vec<f64>> { self.p.evaluate_residuals(x, Some(self.d)).ok().map(|e| e.res) }
    fn res_jac(&self, x: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> { self.p.evaluate_data(x, false, true, Some(self.d)).ok().map(|e| (e.res, e.jac)) }
    fn cancel(&self, _nit: usize, _cost: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

impl Objective for Wrap<'_> {
    fn eval(&self, x: &[f64]) -> Option<(f64, Vec<f64>)> { self.p.evaluate_data(x, true, false, Some(self.d)).ok().map(|e| (e.nllh, e.grad)) }
    fn cancel(&self, _nit: usize, _f: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

impl Cost for Wrap<'_> {
    fn f(&self, x: &[f64]) -> Option<f64> { self.p.evaluate_data(x, false, false, Some(self.d)).ok().map(|e| e.nllh) }
    fn cancel(&self, _nfev: usize, _best: f64) -> bool { self.stop.load(Ordering::Relaxed) }
}

/// The objective of a local run on the replicate's data: a failed run has none (NaN), except L-BFGS-B's, reported as
/// it ends; least squares: from the objective itself on that data.
fn run_value(p: &Problem, d: &Data, local: Local, t: &LocalRun) -> f64 {
    match local {
        Local::Lbfgsb => t.f,
        _ if t.status == Status::Failed => f64::NAN,
        Local::NelderMead => t.f,
        Local::Trf | Local::Lm => p.evaluate_data(&t.x, false, false, Some(d)).map_or(f64::NAN, |e| e.nllh),
    }
}

/// Whether a local run ended at a minimum (as counted for the intervals).
fn ended_well(t: &LocalRun, f: f64) -> bool { !matches!(t.status, Status::Failed | Status::MaxEval | Status::Cancelled) && f.is_finite() }

/// One replicate's fit: the local run from x0, plus the extra starts or the global search the options ask for; the
/// run with the lowest objective (of two within 1e-9 of each other, the one that ended at a minimum), and its
/// objective. The lowest wins even when its run ran out of evaluations: preferring any run that ended at a minimum
/// kept poor minima found from far starts over a run from x0 that was near the right one (Oliveira: 208 of 1000).
/// A best run that ran out of evaluations is then continued from its end point (CONTINUATIONS).
#[allow(clippy::too_many_arguments)]
fn fit_replicate(p: &Problem, w: &Wrap, d: &Data, local: Local, x0: &[f64], lb: &[f64], ub: &[f64], o: &BootstrapOptions,
                 rseed: u64) -> (LocalRun, f64) {
    let mut starts: Vec<Vec<f64>> = vec![x0.to_vec()];
    if let Some(g) = o.global {
        // the global search, seeded with x0; its best point is polished locally (x0's own local run is kept too)
        if let Ok(gr) = minimize(w, g, lb, ub, &[x0.to_vec()], rseed, &o.global_opts) {
            if gr.f.is_finite() { starts.push(gr.x); }
        }
    }
    if o.starts > 1 { starts.extend(latin_hypercube(o.starts - 1, lb, ub, rseed ^ 0x5bd1_e995)); }
    let mut best: Option<(LocalRun, f64)> = None;
    for x in &starts {
        let t = run_local(w, local, x, lb, ub, &o.trf, &o.lbfgsb);
        let f = run_value(p, d, local, &t);
        let better = match &best {
            None => true,
            Some((bt, bf)) => {
                let tie = f.is_finite() && bf.is_finite() && (f - *bf).abs() <= 1e-9 * bf.abs().max(1.0);
                if tie { ended_well(&t, f) && !ended_well(bt, *bf) } else { f < *bf || (!bf.is_finite() && f.is_finite()) }
            }
        };
        if better { best = Some((t, f)); }
        if w.stop.load(Ordering::Relaxed) { break; }
    }
    // the best run ran out of evaluations: continue it from where it stopped with a fresh budget, up to
    // CONTINUATIONS times (Oliveira, 5 starts: 260 of 1000 replicates stopped so, most of them below theta's
    // objective and still descending)
    let (mut bt, mut bf) = best.expect("at least one start");
    for _ in 0..CONTINUATIONS {
        if bt.status != Status::MaxEval || w.stop.load(Ordering::Relaxed) { break; }
        let t = run_local(w, local, &bt.x, lb, ub, &o.trf, &o.lbfgsb);
        let f = run_value(p, d, local, &t);
        if !(f.is_finite() && (f <= bf || !bf.is_finite())) { break; }
        (bt, bf) = (t, f);
    }
    (bt, bf)
}

/// How many times a replicate's best run that ran out of evaluations is continued from where it stopped.
const CONTINUATIONS: usize = 3;

/// Refit p to other data (values and weights, as a bootstrap replicate has them) from theta with the local method:
/// the end point and its objective on that data (NaN if the refit failed). For callers that resample the data
/// themselves, such as a bootstrap of the choice between several models, where every model must see the same
/// resample.
pub fn refit(p: &Problem, theta: &[f64], d: &Data, method: Method) -> Result<(Vec<f64>, f64), String> {
    let n = p.n_free();
    if theta.len() != n { return Err(format!("expected {n} parameter values, got {}", theta.len())); }
    if d.values.len() != p.measurements.len() || d.weights.len() != p.measurements.len() { return Err("the data do not match the measurements".into()); }
    let local = method.resolve(p)?;
    let (lb, ub) = p.bounds();
    let x0: Vec<f64> = theta.iter().enumerate().map(|(i, &v)| v.clamp(lb[i], ub[i])).collect();
    let stop = AtomicBool::new(false);
    let w = Wrap { p, d, stop: &stop };
    let t = run_local(&w, local, &x0, &lb, &ub, &TrfOptions::default(), &LbfgsbOptions::default());
    let nllh = match local {
        Local::Lbfgsb => t.f,
        _ if t.status == Status::Failed => f64::NAN,
        Local::NelderMead => t.f,
        Local::Trf | Local::Lm => p.evaluate_data(&t.x, false, false, Some(d)).map_or(f64::NAN, |e| e.nllh),
    };
    Ok((t.x, nllh))
}

/// Quantile q of sorted values (linear interpolation between order statistics).
fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() { return f64::NAN; }
    let h = q * (v.len() - 1) as f64;
    let (i, t) = (h.floor() as usize, h - h.floor());
    if i + 1 < v.len() { v[i] + t * (v[i + 1] - v[i]) } else { v[i] }
}

/// Bootstrap replicates from theta (a fit of p). progress(finished replicates, total, lowest replicate objective)
/// is called after each replicate; true cancels the rest.
pub fn bootstrap(p: &Problem, theta: &[f64], o: &BootstrapOptions, progress: Option<Progress>) -> Result<Bootstrap, String> {
    let n = p.n_free();
    if theta.len() != n { return Err(format!("expected {n} parameter values, got {}", theta.len())); }
    if o.n == 0 { return Err("at least one replicate is needed".into()); }
    if !(o.level > 0.0 && o.level < 1.0) { return Err("level must be in (0, 1)".into()); }
    let local = o.method.resolve(p)?;
    let (lb, ub) = p.bounds();
    let x0: Vec<f64> = theta.iter().enumerate().map(|(i, &v)| v.clamp(lb[i], ub[i])).collect();
    let nm = p.measurements.len();
    // the fitted observables and noise, for parametric and residual replicates
    let (y, sig) = if o.kind != Kind::Nonparametric { p.predict(&x0)? } else { (vec![], vec![]) };
    let obs_of: Vec<usize> = p.measurements.iter().map(|m| p.observables.iter().position(|ob| ob.id == m.observable).unwrap()).collect();
    // residual replicates: the fit's standardized residuals, centred and scaled for the k fitted parameters
    let pool: Vec<f64> = if o.kind == Kind::Residual {
        let z: Vec<f64> = (0..nm).map(|q| {
            let t = p.observables[obs_of[q]].transform;
            (t.scale(p.measurements[q].value) - t.scale(y[q])) / sig[q]
        }).filter(|v| v.is_finite()).collect();
        if z.len() <= n { return Err(format!("a residual bootstrap needs more measurements ({}) than parameters ({n})", z.len())); }
        let mean = z.iter().sum::<f64>() / z.len() as f64;
        let c = (z.len() as f64 / (z.len() - n) as f64).sqrt();
        z.iter().map(|v| (v - mean) * c).collect()
    } else { vec![] };
    let stop = AtomicBool::new(false);
    let done = Mutex::new((0usize, f64::INFINITY));
    let run = || -> Vec<Replicate> {
        (0..o.n).into_par_iter().map(|b| {
            if stop.load(Ordering::Relaxed) { return Replicate { x: x0.clone(), nllh: f64::NAN, status: Status::Cancelled, nllh_theta: f64::NAN }; }
            let mut r = stream(o.seed, b);
            let d = match o.kind {
                Kind::Nonparametric => {
                    let mut w = vec![0.0; nm];
                    for _ in 0..nm { w[(r.next_u64() % nm as u64) as usize] += 1.0; }
                    Data { values: p.measurements.iter().map(|m| m.value).collect(), weights: w }
                }
                Kind::Residual => Data {
                    values: (0..nm).map(|q| {
                        let t = p.observables[obs_of[q]].transform;
                        let e = pool[(r.next_u64() % pool.len() as u64) as usize];
                        t.unscale(t.scale(y[q]) + sig[q] * e)
                    }).collect(),
                    weights: vec![1.0; nm],
                },
                Kind::Parametric => Data {
                    values: (0..nm).map(|q| {
                        let ob = &p.observables[obs_of[q]];
                        let e = match ob.noise {
                            Noise::Normal => normal(&mut r),
                            Noise::Laplace => { let u = r.unif() - 0.5; -u.signum() * (1.0 - 2.0 * u.abs()).max(f64::MIN_POSITIVE).ln() }
                        };
                        ob.transform.unscale(ob.transform.scale(y[q]) + sig[q] * e)
                    }).collect(),
                    weights: vec![1.0; nm],
                },
            };
            let w = Wrap { p, d: &d, stop: &stop };
            // the replicate's own seed for its extra starts (drawn after its data, so the default single start
            // leaves every replicate exactly as before)
            let rseed = if o.starts > 1 || o.global.is_some() { r.next_u64() } else { 0 };
            let (t, nllh) = fit_replicate(p, &w, &d, local, &x0, &lb, &ub, o, rseed);
            let nllh_theta = p.evaluate_data(&x0, false, false, Some(&d)).map_or(f64::NAN, |e| e.nllh);
            let rep = Replicate { x: t.x, nllh, status: t.status, nllh_theta };
            if let Some(cb) = progress {
                let mut g = done.lock().unwrap();
                g.0 += 1;
                if rep.nllh.is_finite() { g.1 = g.1.min(rep.nllh); }
                if cb(g.0, o.n, g.1) { stop.store(true, Ordering::Relaxed); }
            }
            rep
        }).collect()
    };
    let replicates = in_pool(o.threads, run)?;
    let ok: Vec<&Replicate> = replicates.iter().filter(|r| r.used()).collect();
    let (a, b) = ((1.0 - o.level) / 2.0, (1.0 + o.level) / 2.0);
    let (mut lower, mut upper, mut median) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
    for k in 0..n {
        let mut v: Vec<f64> = ok.iter().map(|r| r.x[k]).collect();
        v.sort_by(f64::total_cmp);
        (lower[k], upper[k], median[k]) = (quantile(&v, a), quantile(&v, b), quantile(&v, 0.5));
    }
    let at_bound = (0..n).map(|k| { let tol = 1e-6 * (ub[k] - lb[k]); x0[k] - lb[k] <= tol || ub[k] - x0[k] <= tol }).collect();
    Ok(Bootstrap { ids: p.free_ids(), kind: o.kind, level: o.level, x_opt: x0, n_failed: replicates.len() - ok.len(), replicates,
                   lower, upper, median, at_bound })
}
