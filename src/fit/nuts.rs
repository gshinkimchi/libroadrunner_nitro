//! The No-U-Turn sampler (spec: stage 5, step 8): Hamiltonian Monte Carlo on the exact gradients, for posteriors
//! that adaptive Metropolis explores too slowly (long curved ridges of sloppy models).
//!
//! Space. Each free parameter (on its estimation scale, within [lb, ub]) is sampled as y = logit((x - lb) / (ub -
//! lb)), unbounded; the target in y is the posterior (likelihood, priors, the sampling Jacobian of
//! Problem::sampling_log_jacobian) times |dx/dy|. Gradients: the objective's exact gradient (forward sensitivities)
//! through the transform.
//!
//! Sampler (Hoffman and Gelman 2014, in the multinomial form of Stan and Betancourt 2017): momentum p ~ N(0, M), M
//! the inverse of a dense metric (the posterior covariance in y), leapfrog steps, the trajectory doubled forwards or
//! backwards until it turns back on itself (the generalised no-U-turn criterion on the summed momentum) or reaches
//! 2^max_depth steps, the next state drawn from the trajectory with weights exp(-H) (biased progressive sampling
//! between subtrees); a step whose energy error exceeds 1000 is divergent and ends the trajectory.
//!
//! Warm-up (Stan's schedule): the step size by dual averaging toward an acceptance of target_accept; the metric,
//! started from the Laplace covariance when given (transformed to y), re-estimated from the draws of doubling windows
//! (regularised as Stan's), with the step size re-tuned after each. Warm-up draws are not recorded. Chains run in
//! parallel, each with its own random stream: the same samples whatever the number of threads.
use super::global::{normal, stream};
use super::optimize::in_pool;
use super::problem::Problem;
use crate::model::Rng;
use rayon::prelude::*;

/// The unconstrained space: x = lb + (ub - lb) sigmoid(y).
struct Space { lb: Vec<f64>, ub: Vec<f64>, jg: Vec<f64> }

fn softplus(v: f64) -> f64 { if v > 0.0 { v + (-v).exp().ln_1p() } else { v.exp().ln_1p() } }
fn sigmoid(v: f64) -> f64 { if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) } }

impl Space {
    fn to_x(&self, y: &[f64]) -> Vec<f64> {
        y.iter().enumerate().map(|(i, &v)| (self.lb[i] + (self.ub[i] - self.lb[i]) * sigmoid(v)).clamp(self.lb[i], self.ub[i])).collect()
    }
    fn to_y(&self, x: &[f64]) -> Vec<f64> {
        x.iter().enumerate().map(|(i, &v)| {
            let u = ((v - self.lb[i]) / (self.ub[i] - self.lb[i])).clamp(1e-12, 1.0 - 1e-12);
            (u / (1.0 - u)).ln()
        }).collect()
    }
    /// log target and its gradient at y; None where the objective cannot be evaluated.
    fn logp(&self, p: &Problem, y: &[f64]) -> Option<(f64, Vec<f64>)> {
        let x = self.to_x(y);
        let e = p.evaluate(&x, true, false).ok()?;
        let mut lp = -e.nllh + p.sampling_log_jacobian(&x);
        let mut g = vec![0.0; y.len()];
        for i in 0..y.len() {
            let s = sigmoid(y[i]);
            let w = self.ub[i] - self.lb[i];
            lp += w.ln() - softplus(-y[i]) - softplus(y[i]);
            g[i] = (-e.grad[i] + self.jg[i]) * w * s * (1.0 - s) + (1.0 - 2.0 * s);
        }
        (lp.is_finite() && g.iter().all(|v| v.is_finite())).then_some((lp, g))
    }
}

/// A point of a trajectory: position, momentum, gradient and log target.
#[derive(Clone)]
struct Pt { y: Vec<f64>, p: Vec<f64>, g: Vec<f64>, lp: f64 }

/// The metric: the inverse mass matrix (the posterior covariance in y) and its lower Cholesky factor.
#[derive(Clone)]
pub struct Metric { pub cov: Vec<f64>, l: Vec<f64> }

impl Metric {
    fn new(cov: Vec<f64>, d: usize) -> Metric { let l = super::sample::cholesky_pub(&cov, d); Metric { cov, l } }
    /// M^-1 p
    fn mul(&self, p: &[f64]) -> Vec<f64> {
        let d = p.len();
        (0..d).map(|i| (0..d).map(|j| self.cov[i * d + j] * p[j]).sum()).collect()
    }
    /// A momentum drawn from N(0, M): p = L^-T z (M^-1 = L L^T).
    fn draw(&self, rng: &mut Rng, d: usize) -> Vec<f64> {
        let z: Vec<f64> = (0..d).map(|_| normal(rng)).collect();
        let mut p = z;
        for i in (0..d).rev() {
            let s = p[i] - (i + 1..d).map(|k| self.l[k * d + i] * p[k]).sum::<f64>();
            p[i] = s / self.l[i * d + i];
        }
        p
    }
    fn kinetic(&self, p: &[f64]) -> f64 { 0.5 * p.iter().zip(self.mul(p)).map(|(a, b)| a * b).sum::<f64>() }
}

/// One chain's state, kept between calls.
#[derive(Clone)]
pub struct NutsChain {
    y: Vec<f64>,
    g: Vec<f64>,
    lp: f64,
    pub metric: Metric,
    pub step: f64,
    rng: Rng,
    pub divergences: usize,
    pub accept_sum: f64,
    pub iterations: usize,
    pub depth_sum: usize,
    pub leapfrogs: usize,
}

/// The NUTS part of a run's state.
#[derive(Clone)]
pub struct NutsState { pub chains: Vec<NutsChain>, pub warmed: bool }

fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn log_add(a: f64, b: f64) -> f64 { if a == f64::NEG_INFINITY { b } else if b == f64::NEG_INFINITY { a } else { a.max(b) + (-(a - b).abs()).exp().ln_1p() } }

struct Tree { begin: Pt, end: Pt, prop: Pt, log_w: f64, rho: Vec<f64>, invalid: bool, n: usize, accept: f64, divergent: bool }

struct Ctx<'a> { p: &'a Problem, sp: &'a Space, m: &'a Metric, eps: f64, h0: f64 }

fn leapfrog(c: &Ctx, a: &Pt, dir: f64) -> Option<Pt> {
    let e = dir * c.eps;
    let d = a.y.len();
    let mut p: Vec<f64> = (0..d).map(|i| a.p[i] + 0.5 * e * a.g[i]).collect();
    let v = c.m.mul(&p);
    let y: Vec<f64> = (0..d).map(|i| a.y[i] + e * v[i]).collect();
    let (lp, g) = c.sp.logp(c.p, &y)?;
    for i in 0..d { p[i] += 0.5 * e * g[i]; }
    Some(Pt { y, p, g, lp })
}

/// The no-U-turn check of a stretch with summed momentum rho between momenta pa and pb (its two ends).
fn turned(m: &Metric, rho: &[f64], pa: &[f64], pb: &[f64]) -> bool {
    !(dot(rho, &m.mul(pa)) > 0.0 && dot(rho, &m.mul(pb)) > 0.0)
}

fn build(c: &Ctx, from: &Pt, dir: f64, depth: usize, rng: &mut Rng) -> Tree {
    if depth == 0 {
        return match leapfrog(c, from, dir) {
            Some(q) => {
                let h = -q.lp + c.m.kinetic(&q.p);
                let delta = h - c.h0;
                let divergent = !(delta.is_finite()) || delta > 1000.0;
                let accept = if delta.is_finite() { (-delta).exp().min(1.0) } else { 0.0 };
                Tree { rho: q.p.clone(), begin: q.clone(), end: q.clone(), prop: q, log_w: if divergent { f64::NEG_INFINITY } else { -delta },
                       invalid: divergent, n: 1, accept, divergent }
            }
            None => Tree { rho: from.p.clone(), begin: from.clone(), end: from.clone(), prop: from.clone(), log_w: f64::NEG_INFINITY,
                           invalid: true, n: 1, accept: 0.0, divergent: true },
        };
    }
    let mut a = build(c, from, dir, depth - 1, rng);
    if a.invalid { return a; }
    let b = build(c, &a.end, dir, depth - 1, rng);
    let (n, acc) = (a.n + b.n, a.accept + b.accept);
    if b.invalid { a.invalid = true; a.n = n; a.accept = acc; a.divergent = b.divergent; return a; }
    let log_w = log_add(a.log_w, b.log_w);
    let prop = if rng.unif().ln() < b.log_w - log_w { b.prop } else { a.prop };
    let rho: Vec<f64> = a.rho.iter().zip(&b.rho).map(|(x, y)| x + y).collect();
    let invalid = turned(c.m, &rho, &a.begin.p, &b.end.p);
    Tree { begin: a.begin, end: b.end, prop, log_w, rho, invalid, n, accept: acc, divergent: false }
}

/// One NUTS transition from (y, g, lp): the new state, the mean acceptance of the trajectory's steps, its depth and
/// steps, whether it diverged.
fn transition(p: &Problem, sp: &Space, m: &Metric, eps: f64, max_depth: usize, y: &[f64], g: &[f64], lp: f64, rng: &mut Rng)
    -> (Pt, f64, usize, usize, bool) {
    let d = y.len();
    let p0 = m.draw(rng, d);
    let start = Pt { y: y.to_vec(), p: p0, g: g.to_vec(), lp };
    let h0 = -lp + m.kinetic(&start.p);
    let c = Ctx { p, sp, m, eps, h0 };
    let (mut minus, mut plus) = (start.clone(), start.clone());
    let mut sample = start.clone();
    let mut rho = start.p.clone();
    let (mut log_w, mut n, mut acc, mut depth, mut divergent) = (0.0f64, 0usize, 0.0f64, 0usize, false);
    while depth < max_depth {
        let dir = if rng.unif() < 0.5 { -1.0 } else { 1.0 };
        let t = build(&c, if dir > 0.0 { &plus } else { &minus }, dir, depth, rng);
        n += t.n;
        acc += t.accept;
        depth += 1;
        if t.invalid { divergent = t.divergent; break; }
        if rng.unif().ln() < t.log_w - log_w { sample = t.prop.clone(); }
        log_w = log_add(log_w, t.log_w);
        for i in 0..d { rho[i] += t.rho[i]; }
        if dir > 0.0 { plus = t.end; } else { minus = t.end; }
        if turned(m, &rho, &minus.p, &plus.p) { break; }
    }
    (sample, acc / n.max(1) as f64, depth, n, divergent)
}

/// A step size that brings one leapfrog's acceptance near 0.5 (Hoffman and Gelman's heuristic).
fn initial_step(p: &Problem, sp: &Space, m: &Metric, y: &[f64], g: &[f64], lp: f64, rng: &mut Rng) -> f64 {
    let d = y.len();
    let mut eps = 0.1;
    let a = Pt { y: y.to_vec(), p: m.draw(rng, d), g: g.to_vec(), lp };
    let h0 = -lp + m.kinetic(&a.p);
    let ratio = |eps: f64| -> f64 {
        let c = Ctx { p, sp, m, eps, h0 };
        leapfrog(&c, &a, 1.0).map_or(f64::NEG_INFINITY, |q| h0 - (-q.lp + m.kinetic(&q.p)))
    };
    let dir = if ratio(eps) > 0.5f64.ln() { 1.0 } else { -1.0 };
    for _ in 0..50 {
        let r = ratio(eps);
        if dir > 0.0 && !(r > 0.5f64.ln()) { break; }
        if dir < 0.0 && r > 0.5f64.ln() { break; }
        eps *= 2f64.powf(dir);
    }
    eps.clamp(1e-8, 10.0)
}

/// Regularised covariance of y draws (Stan's dense metric): (n / (n + 5)) C + 1e-3 (5 / (n + 5)) I.
fn window_cov(draws: &[Vec<f64>], d: usize) -> Vec<f64> {
    let n = draws.len() as f64;
    let mean: Vec<f64> = (0..d).map(|i| draws.iter().map(|y| y[i]).sum::<f64>() / n).collect();
    let mut c = vec![0.0; d * d];
    for y in draws { for i in 0..d { for j in 0..d { c[i * d + j] += (y[i] - mean[i]) * (y[j] - mean[j]); } } }
    for v in &mut c { *v /= (n - 1.0).max(1.0); }
    for v in &mut c { *v *= n / (n + 5.0); }
    for i in 0..d { c[i * d + i] += 1e-3 * 5.0 / (n + 5.0); }
    c
}

/// End iterations of Stan's slow-adaptation windows within warmup (initial buffer 75, terminal 50, base window 25;
/// for short warm-ups 15% / 75% / 10%).
fn windows(warmup: usize) -> (usize, Vec<usize>) {
    let (init, term, base) = if warmup < 150 { ((0.15 * warmup as f64) as usize, (0.1 * warmup as f64) as usize, 0) } else { (75, 50, 25) };
    let mut ends = vec![];
    let last = warmup.saturating_sub(term);
    if base == 0 { if last > init { ends.push(last); } return (init, ends); }
    let mut w = base;
    let mut start = init;
    while start + w < last {
        let next = if start + w + 2 * w > last { last } else { start + w };
        ends.push(next);
        start = next;
        w *= 2;
    }
    if ends.last() != Some(&last) && last > init { ends.push(last); }
    (init, ends)
}

/// Run NUTS: warm-up (when not done), then n recorded draws per chain. Returns the draws (x space, iteration-major
/// per chain), their log posterior, and the state.
#[allow(clippy::too_many_arguments)]
pub fn run(p: &Problem, n: usize, warmup: usize, chains: usize, seed: u64, threads: usize, starts: &[Vec<f64>], cov: Option<&[f64]>,
           max_depth: usize, target_accept: f64, resume: Option<NutsState>, cancel: &(dyn Fn(usize, f64) -> bool + Sync))
           -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, NutsState, bool), String> {
    let d = p.n_free();
    let (lb, ub) = p.bounds();
    let sp = Space { lb, ub, jg: p.sampling_log_jacobian_grad() };
    let mut st = match resume {
        Some(s) if s.warmed => s,
        Some(_) => return Err("this run was stopped during NUTS warm-up and cannot be continued".into()),
        None => {
            let mut v = vec![];
            for c in 0..chains {
                let x0 = &starts[c % starts.len()];
                let y = sp.to_y(x0);
                let (lp, g) = sp.logp(p, &y).ok_or_else(|| format!("NUTS: the starting point {x0:?} cannot be evaluated"))?;
                // the metric: the Laplace covariance transformed to y (dy/dx = 1 / (w s (1 - s))), else the identity
                let mcov = match cov {
                    Some(cx) => {
                        let jac: Vec<f64> = (0..d).map(|i| { let s = sigmoid(y[i]); 1.0 / ((sp.ub[i] - sp.lb[i]) * s * (1.0 - s)) }).collect();
                        (0..d * d).map(|k| cx[k] * jac[k / d] * jac[k % d]).collect()
                    }
                    None => { let mut m = vec![0.0; d * d]; for i in 0..d { m[i * d + i] = 1.0; } m }
                };
                v.push(NutsChain { y, g, lp, metric: Metric::new(mcov, d), step: 0.1, rng: stream(seed ^ 0x4E55_5453, c), divergences: 0,
                                   accept_sum: 0.0, iterations: 0, depth_sum: 0, leapfrogs: 0 });
            }
            NutsState { chains: v, warmed: false }
        }
    };
    let warm = !st.warmed;
    let (init, ends) = windows(warmup);
    // chain 0 asks the callback; a stop it returns halts every chain at its next iteration (each chain checks)
    let halt = std::sync::atomic::AtomicBool::new(false);
    let halted = || halt.load(std::sync::atomic::Ordering::Relaxed);
    let res: Vec<Result<(Vec<f64>, Vec<f64>, bool), String>> = in_pool(threads, || {
        st.chains.par_iter_mut().enumerate().map(|(ci, ch)| {
            let mut stopped = false;
            if warm {
                // dual averaging (Hoffman and Gelman, algorithm 5)
                let (gamma, t0, kappa) = (0.05, 10.0, 0.75);
                let restart = |ch: &mut NutsChain| -> (f64, f64, f64, usize) {
                    ch.step = initial_step(p, &sp, &ch.metric, &ch.y, &ch.g, ch.lp, &mut ch.rng);
                    ((10.0 * ch.step).ln(), 0.0, 0.0, 0)
                };
                let (mut mu, mut hbar, mut log_eps_bar, mut t) = restart(ch);
                let mut window: Vec<Vec<f64>> = vec![];
                let mut wi = 0;
                for it in 0..warmup {
                    if halted() { stopped = true; break; }
                    let (q, a, _, _, _) = transition(p, &sp, &ch.metric, ch.step, max_depth, &ch.y, &ch.g, ch.lp, &mut ch.rng);
                    (ch.y, ch.g, ch.lp) = (q.y, q.g, q.lp);
                    t += 1;
                    let tf = t as f64;
                    hbar = (1.0 - 1.0 / (tf + t0)) * hbar + (target_accept - a) / (tf + t0);
                    let log_eps = mu - tf.sqrt() / gamma * hbar;
                    let w = tf.powf(-kappa);
                    log_eps_bar = w * log_eps + (1.0 - w) * log_eps_bar;
                    ch.step = log_eps.exp();
                    if it >= init && wi < ends.len() {
                        window.push(ch.y.clone());
                        if it + 1 == ends[wi] {
                            ch.metric = Metric::new(window_cov(&window, d), d);
                            window.clear();
                            wi += 1;
                            (mu, hbar, log_eps_bar, t) = restart(ch);
                        }
                    }
                    if ci == 0 && cancel(it + 1, 0.0) { halt.store(true, std::sync::atomic::Ordering::Relaxed); stopped = true; break; }
                }
                ch.step = log_eps_bar.exp();
                if stopped { return Ok((vec![], vec![], true)); }
            }
            let (mut draws, mut lps) = (Vec::with_capacity(n * d), Vec::with_capacity(n));
            for it in 0..n {
                if halted() { stopped = true; break; }
                let (q, a, depth, nl, div) = transition(p, &sp, &ch.metric, ch.step, max_depth, &ch.y, &ch.g, ch.lp, &mut ch.rng);
                (ch.y, ch.g, ch.lp) = (q.y, q.g, q.lp);
                ch.iterations += 1;
                ch.accept_sum += a;
                ch.depth_sum += depth;
                ch.leapfrogs += nl;
                ch.divergences += div as usize;
                let x = sp.to_x(&ch.y);
                lps.push(ch.lp);
                draws.extend(x);
                if ci == 0 && cancel(warmup * warm as usize + it + 1, ch.accept_sum / ch.iterations as f64) {
                    halt.store(true, std::sync::atomic::Ordering::Relaxed);
                    stopped = true;
                    break;
                }
            }
            Ok((draws, lps, stopped))
        }).collect()
    })?;
    let mut out_d = vec![];
    let mut out_l = vec![];
    let mut stopped = false;
    for r in res {
        let (dr, lp, s) = r?;
        stopped |= s;
        out_d.push(dr);
        out_l.push(lp);
    }
    if warm && out_d.iter().all(|v| v.is_empty()) { return Err("stopped during NUTS warm-up: no draws".into()); }
    st.warmed = true;
    // chains stopped by the callback may have fewer draws: keep the common length
    let m = out_d.iter().map(|v| v.len() / d).min().unwrap_or(0);
    for (dr, lp) in out_d.iter_mut().zip(out_l.iter_mut()) { dr.truncate(m * d); lp.truncate(m); }
    Ok((out_d, out_l, st, stopped))
}
