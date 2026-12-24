//! Bayesian sampling (spec: "Stage 5: Bayesian sampling (MCMC)"): samples of a problem's posterior, the objective's
//! likelihood times the priors, on the free parameters' estimation scales.
//!
//! Target. log p(x) = log L(x) + log prior(x) + log J(x): the likelihood and priors of `Problem::evaluate` (the
//! objective is their negative log), J the Jacobian that turns a prior defined on a parameter's linear value into a
//! density on the scale it is sampled on (`Problem::sampling_log_jacobian`). A parameter without a prior is uniform
//! within its bounds on its scale; outside the bounds the density is 0.
//!
//! Sampler. Each of `chains` independent ensembles is a parallel-tempering ladder of `temperatures` chains: the chain
//! at inverse temperature b targets L(x)^b prior(x) J(x) (b = 1: the posterior; small b: close to the prior), and
//! after every iteration adjacent chains propose to swap states (alternately the even and the odd pairs). Each chain
//! moves by adaptive Metropolis (Haario et al. 2001, in the form of Andrieu and Thoms 2008, algorithm 4): Gaussian
//! proposals with the chain's running covariance and a global scale tuned toward an acceptance of 0.234, all
//! adaptation diminishing as (t + 1)^-0.6. The ladder's spacing in log temperature adapts toward equal swap rates
//! between neighbours (in the spirit of Vousden et al. 2016), with the coldest at 1 and the hottest at
//! `max_temperature` fixed; `temperatures = 1` is plain adaptive Metropolis.
//!
//! The chains of an iteration move in parallel; each has its own random stream (and each ensemble one for its
//! swaps), so a seed gives the same samples, to the last bit, whatever the number of threads.
//!
//! Output. The b = 1 chain of each ensemble is recorded. Burn-in is given, or found: the later of Geweke's test (as
//! pyPESTO) and the iteration by which every chain has reached the bulk of the posterior (`first_hit_burn_in`).
//! Diagnostics: rank-normalised split R-hat and bulk and tail effective sample sizes (Vehtari et al. 2021).
//! Intervals: equal-tailed, or highest-density, of the pooled draws after burn-in. The run's state is returned and
//! can be continued for more iterations.
use super::global::{normal, stream};
use super::optimize::{in_pool, normal_quantile};
use super::nuts::{self, NutsState};
use super::problem::Problem;
use crate::model::Rng;
use rayon::prelude::*;

/// Which sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    /// adaptive Metropolis inside parallel tempering
    Metropolis,
    /// the No-U-Turn sampler on the exact gradients (module nuts)
    Nuts,
}

impl Sampler {
    pub fn parse(s: &str) -> Result<Sampler, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "metropolis" | "am" | "adaptive-metropolis" | "pt" => Ok(Sampler::Metropolis),
            "nuts" | "hmc" => Ok(Sampler::Nuts),
            _ => Err(format!("unknown sampler '{s}' (metropolis, nuts)")),
        }
    }
}

/// Sampling settings.
#[derive(Clone, Debug)]
pub struct SampleOptions {
    /// the sampler (Metropolis: the options below; Nuts: n recorded draws after `warmup`, temperatures unused)
    pub sampler: Sampler,
    /// NUTS: warm-up iterations (step size and metric tuning; not recorded)
    pub warmup: usize,
    /// NUTS: trajectories of at most 2^max_depth leapfrog steps
    pub max_depth: usize,
    /// NUTS: the acceptance the step size is tuned toward
    pub target_accept: f64,
    /// iterations per chain in this call (all recorded; burn-in is removed from the summary)
    pub n: usize,
    /// independent ensembles (for R-hat)
    pub chains: usize,
    /// chains per ensemble in the temperature ladder (1: plain adaptive Metropolis)
    pub temperatures: usize,
    /// the hottest temperature
    pub max_temperature: f64,
    /// adapt the ladder's spacing toward equal swap rates
    pub adapt_ladder: bool,
    /// iterations dropped at the start; None: found (Geweke's test, and every chain in the bulk of the posterior)
    pub burn_in: Option<usize>,
    /// keep every thin-th iteration (1: all)
    pub thin: usize,
    /// at most this many recorded draws per chain (0: no limit): when a chain's store fills, every second recorded
    /// draw is dropped and thin doubles, so the store stays spread evenly over the whole run in bounded memory. Long
    /// runs of slowly mixing chains lose almost nothing by it (successive draws are nearly copies; R-hat and the
    /// effective sample size stay valid); without it a run of tens of millions of iterations outgrew the computer's
    /// memory (90 GB)
    pub max_draws: usize,
    pub seed: u64,
    /// threads (0: rayon's default)
    pub threads: usize,
    /// starting points on the estimation scales (cycled over the ensembles); empty: the nominal values
    pub start: Vec<Vec<f64>>,
    /// credible level
    pub level: f64,
    /// highest-density intervals instead of equal-tailed
    pub hpd: bool,
    /// the posterior's approximate covariance (row-major d x d, estimation scales), e.g. the Laplace approximation's
    /// at the optimum: the fixed proposal is (2.38^2 / d) times it and the adapted covariance starts from it (weighted
    /// as PRIOR_DRAWS draws); None: a diagonal proposal of 1% of each parameter's range, learned from there
    pub cov: Option<Vec<f64>>,
}

impl Default for SampleOptions {
    fn default() -> SampleOptions {
        SampleOptions { n: 10_000, chains: 4, temperatures: 1, max_temperature: 1e3, adapt_ladder: true, burn_in: None,
                        thin: 1, max_draws: 1_000_000, seed: 0, threads: 0, start: vec![], level: 0.95, hpd: false, cov: None,
                        sampler: Sampler::Metropolis,
                        warmup: 1000, max_depth: 10, target_accept: 0.8 }
    }
}

/// One chain of a ladder: its state and its adaptation.
#[derive(Clone)]
pub struct Chain {
    pub x: Vec<f64>,
    pub loglik: f64,
    /// log prior plus log Jacobian
    pub logprior: f64,
    /// running mean and sum of squared deviations (Welford) of the chain's states
    mean: Vec<f64>,
    m2: Vec<f64>,
    /// the fixed proposal's covariance (row-major d x d)
    cov0: Vec<f64>,
    /// a starting estimate of the posterior covariance that the adapted one is pooled with, and its weight in draws
    sigma0: Vec<f64>,
    n0: f64,
    log_scale: f64,
    /// steps so far
    t: usize,
    pub proposed: usize,
    pub accepted: usize,
    rng: Rng,
}

/// The run's state: enough to continue it (`sample` with `resume`).
#[derive(Clone)]
pub struct SampleState {
    /// [ensemble][temperature], coldest first
    pub chains: Vec<Vec<Chain>>,
    /// per ensemble: inverse temperatures, coldest (1) first
    pub betas: Vec<Vec<f64>>,
    /// the hottest temperature, kept as given (1 / the hottest beta is not it to the last bit)
    t_max: f64,
    /// per ensemble: the ladder's log-gap weights and running swap rates per adjacent pair
    ladder: Vec<Vec<f64>>,
    pub swap_rate: Vec<Vec<f64>>,
    swaps: Vec<Rng>,
    /// iterations done so far, and the adaptation clock of the ladder
    pub iterations: usize,
    /// the current thinning step: options' thin, doubled each time the store of draws filled (max_draws)
    pub thin: usize,
    /// recorded b = 1 draws per ensemble, iteration-major (iterations x d), and their log posterior
    pub draws: Vec<Vec<f64>>,
    pub logpost: Vec<Vec<f64>>,
    pub evaluations: usize,
    /// NUTS runs: the chains' state (positions, metric, step size)
    pub nuts: Option<NutsState>,
}

/// Per-parameter summary.
#[derive(Clone, Debug)]
pub struct ParamSummary {
    pub mean: f64,
    pub median: f64,
    pub sd: f64,
    /// credible interval on the estimation scale
    pub lower: f64,
    pub upper: f64,
    /// rank-normalised split R-hat (max of bulk and tail)
    pub rhat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
}

/// A sampling run.
#[derive(Clone)]
pub struct Samples {
    pub ids: Vec<String>,
    /// burn-in removed from each chain (recorded iterations)
    pub burn_in: usize,
    /// no burn-in point found (Geweke's test failed, or a chain reached the bulk only in the last quarter): burn_in
    /// was set to half the chain
    pub burn_in_failed: bool,
    pub summary: Vec<ParamSummary>,
    /// per ensemble: acceptance rate of the b = 1 chain
    pub acceptance: Vec<f64>,
    pub level: f64,
    pub hpd: bool,
    /// cancelled by the progress callback before all iterations ran
    pub cancelled: bool,
    /// NUTS: per chain, divergent transitions, the step size and the mean tree depth (empty for Metropolis)
    pub divergences: Vec<usize>,
    pub step_size: Vec<f64>,
    pub mean_tree_depth: Vec<f64>,
    pub state: SampleState,
}

impl Samples {
    /// Draws after burn-in of ensemble c (iterations x d, iteration-major).
    pub fn chain(&self, c: usize) -> &[f64] {
        let d = self.ids.len();
        &self.state.draws[c][self.burn_in * d..]
    }
    /// Parameters whose R-hat exceeds 1.01 or whose bulk or tail effective sample size is below 100 per ensemble.
    pub fn flagged(&self) -> Vec<usize> {
        let m = 100.0 * self.state.draws.len() as f64;
        (0..self.ids.len()).filter(|&i| { let s = &self.summary[i]; !(s.rhat <= 1.01) || !(s.ess_bulk >= m) || !(s.ess_tail >= m) }).collect()
    }
}

/// Progress: (iterations done, iterations in this call, mean acceptance of the b = 1 chains) -> true cancels.
pub type SampleProgress<'a> = &'a (dyn Fn(usize, usize, f64) -> bool + Sync);

/// The target's two parts at x: (log likelihood, log prior + log Jacobian); None outside the bounds or where the
/// objective cannot be evaluated.
fn target(p: &Problem, lb: &[f64], ub: &[f64], x: &[f64]) -> Option<(f64, f64)> {
    if x.iter().zip(lb.iter().zip(ub)).any(|(v, (l, u))| !(v >= l && v <= u)) { return None; }
    let e = p.evaluate(x, false, false).ok()?;
    let (ll, lp) = (-(e.nllh - e.prior), -e.prior + p.sampling_log_jacobian(x));
    (ll.is_finite() && lp.is_finite()).then_some((ll, lp))
}

/// Lower Cholesky factor of a (d x d), with a small ridge until it is positive definite.
pub(super) fn cholesky_pub(a: &[f64], d: usize) -> Vec<f64> { cholesky(a, d) }

fn cholesky(a: &[f64], d: usize) -> Vec<f64> {
    let tr = (0..d).map(|i| a[i * d + i].abs()).sum::<f64>() / d.max(1) as f64;
    let mut ridge = 1e-10 * tr.max(1e-300);
    loop {
        let mut l = vec![0.0; d * d];
        let mut ok = true;
        'rows: for i in 0..d {
            for j in 0..=i {
                let mut s = a[i * d + j] + if i == j { ridge } else { 0.0 };
                for k in 0..j { s -= l[i * d + k] * l[j * d + k]; }
                if i == j {
                    if !(s > 0.0) { ok = false; break 'rows; }
                    l[i * d + i] = s.sqrt();
                } else {
                    l[i * d + j] = s / l[j * d + j];
                }
            }
        }
        if ok { return l; }
        ridge *= 100.0;
    }
}

/// Steps with the fixed proposal before the adapted one is used.
const T_ADAPT: usize = 200;
/// Share of steps that use the fixed proposal after that (Roberts and Rosenthal 2009): the chain can always move.
const FIXED_SHARE: f64 = 0.05;
/// Weight, in draws, of a given starting covariance in the adapted one.
const PRIOR_DRAWS: f64 = 100.0;

impl Chain {
    fn new(p: &Problem, lb: &[f64], ub: &[f64], x: Vec<f64>, rng: Rng, cov: Option<&[f64]>) -> Result<Chain, String> {
        let d = x.len();
        let (loglik, logprior) = target(p, lb, ub, &x)
            .ok_or_else(|| format!("the starting point {x:?} cannot be evaluated or lies outside the bounds"))?;
        let (cov0, sigma0, n0) = match cov {
            Some(c) => (c.iter().map(|v| v * 2.38 * 2.38 / d as f64).collect(), c.to_vec(), PRIOR_DRAWS),
            None => {
                let mut c = vec![0.0; d * d];
                for i in 0..d { c[i * d + i] = (1e-2 * (ub[i] - lb[i]).min(1e6)).powi(2).max(1e-12); }
                (c, vec![0.0; d * d], 0.0)
            }
        };
        Ok(Chain { mean: x.clone(), m2: vec![0.0; d * d], cov0, sigma0, n0, x, loglik, logprior, log_scale: (2.38 / (d as f64).sqrt()).ln(),
                   t: 0, proposed: 0, accepted: 0, rng })
    }

    /// One Metropolis step at inverse temperature beta: the fixed proposal for the first T_ADAPT steps and a share
    /// FIXED_SHARE of the later ones, else the chain's sample covariance times a scale tuned toward acceptance
    /// 0.234 (gain diminishing as t^-0.6). Returns whether the objective was evaluated.
    fn step(&mut self, p: &Problem, lb: &[f64], ub: &[f64], beta: f64) -> bool {
        let d = self.x.len();
        let z: Vec<f64> = (0..d).map(|_| normal(&mut self.rng)).collect();
        let (u_mix, u) = (self.rng.unif(), self.rng.unif());
        let adapted = self.t >= T_ADAPT && u_mix > FIXED_SHARE;
        let y: Vec<f64> = if adapted {
            let n = self.t as f64;
            let cov: Vec<f64> = self.m2.iter().zip(&self.sigma0).map(|(v, s0)| (v + self.n0 * s0) / (n - 1.0 + self.n0)).collect();
            let l = cholesky(&cov, d);
            let s = self.log_scale.exp();
            (0..d).map(|i| self.x[i] + s * (0..=i).map(|k| l[i * d + k] * z[k]).sum::<f64>()).collect()
        } else {
            let l = cholesky(&self.cov0, d);
            (0..d).map(|i| self.x[i] + (0..=i).map(|k| l[i * d + k] * z[k]).sum::<f64>()).collect()
        };
        self.proposed += 1;
        let inside = y.iter().zip(lb.iter().zip(ub)).all(|(v, (lo, hi))| *v >= *lo && *v <= *hi);
        let new = if inside { target(p, lb, ub, &y) } else { None };
        let alpha = match new {
            Some((ll, lp)) => {
                let la = beta * (ll - self.loglik) + (lp - self.logprior);
                let a = if la >= 0.0 { 1.0 } else { la.exp() };
                if u <= a {
                    self.x = y;
                    (self.loglik, self.logprior) = (ll, lp);
                    self.accepted += 1;
                }
                a
            }
            None => 0.0,
        };
        if adapted { self.log_scale += ((self.t - T_ADAPT) as f64 + 1.0).powf(-0.6) * (alpha - 0.234); }
        // the sample mean and covariance of the chain's states (Welford)
        self.t += 1;
        let n = self.t as f64;
        let delta: Vec<f64> = (0..d).map(|i| self.x[i] - self.mean[i]).collect();
        for i in 0..d { self.mean[i] += delta[i] / n; }
        for i in 0..d {
            for j in 0..d { self.m2[i * d + j] += delta[i] * (self.x[j] - self.mean[j]); }
        }
        inside
    }
}

/// Inverse temperatures of a ladder from its log-gap weights: log T spaced in proportion to exp(w), from 0 to
/// log(t_max).
fn betas_of(w: &[f64], t_max: f64) -> Vec<f64> {
    let total: f64 = w.iter().map(|v| v.exp()).sum();
    let mut out = vec![1.0];
    let mut u = 0.0;
    for v in w {
        u += t_max.ln() * v.exp() / total;
        out.push((-u).exp());
    }
    out
}

/// Sample the posterior of `p`: a new run (`resume` None) or more iterations of an earlier one.
pub fn sample(p: &Problem, o: &SampleOptions, resume: Option<SampleState>, progress: Option<SampleProgress>) -> Result<Samples, String> {
    let d = p.n_free();
    if d == 0 { return Err("no free parameters to sample".into()); }
    if !(o.level > 0.0 && o.level < 1.0) { return Err("level must be in (0, 1)".into()); }
    if o.thin == 0 { return Err("thin must be at least 1".into()); }
    let (lb, ub) = p.bounds();
    if o.sampler == Sampler::Nuts || resume.as_ref().is_some_and(|s| s.nuts.is_some()) { return sample_nuts(p, o, resume, progress); }
    let mut st = match resume {
        Some(s) => {
            if s.chains.first().map_or(true, |c| c[0].x.len() != d) { return Err("the state to resume belongs to another problem".into()); }
            s
        }
        None => {
            if o.chains == 0 || o.temperatures == 0 { return Err("at least one chain and one temperature".into()); }
            if o.temperatures > 1 && !(o.max_temperature > 1.0 && o.max_temperature.is_finite()) {
                return Err("max_temperature must be finite and above 1".into());
            }
            let starts = if o.start.is_empty() { vec![p.nominal()] } else { o.start.clone() };
            if let Some(s) = starts.iter().find(|s| s.len() != d) { return Err(format!("a starting point has {} values, expected {d}", s.len())); }
            if o.cov.as_ref().is_some_and(|c| c.len() != d * d || c.iter().any(|v| !v.is_finite())) {
                return Err(format!("the proposal covariance must be {d} x {d} finite values"));
            }
            let w = vec![0.0; o.temperatures - 1];
            let mut chains = vec![];
            for c in 0..o.chains {
                let x0: Vec<f64> = starts[c % starts.len()].iter().enumerate().map(|(i, &v)| v.clamp(lb[i], ub[i])).collect();
                chains.push((0..o.temperatures).map(|k| Chain::new(p, &lb, &ub, x0.clone(), stream(o.seed, c * o.temperatures + k), o.cov.as_deref()))
                    .collect::<Result<Vec<_>, _>>()?);
            }
            SampleState {
                betas: vec![betas_of(&w, o.max_temperature); o.chains], ladder: vec![w; o.chains], t_max: o.max_temperature,
                swap_rate: vec![vec![0.0; o.temperatures - 1]; o.chains],
                swaps: (0..o.chains).map(|c| stream(o.seed ^ 0x5A5A_5A5A_5A5A_5A5A, c)).collect(),
                iterations: 0, thin: o.thin, draws: vec![vec![]; o.chains], logpost: vec![vec![]; o.chains],
                evaluations: o.chains * o.temperatures, nuts: None,
                chains,
            }
        }
    };
    let (nc, nt) = (st.chains.len(), st.chains[0].len());
    let t_max = st.t_max;
    let mut cancelled = false;
    in_pool(o.threads, || {
        let every = (o.n / 100).max(1);
        let mut last_call = std::time::Instant::now();
        for it in 0..o.n {
            let evals: usize = st.chains.par_iter_mut().zip(st.betas.par_iter()).map(|(ens, b)| {
                ens.par_iter_mut().zip(b.par_iter()).map(|(ch, &beta)| ch.step(p, &lb, &ub, beta) as usize).sum::<usize>()
            }).sum();
            st.evaluations += evals;
            st.iterations += 1;
            for c in 0..nc {
                // swaps between neighbours, even pairs on even iterations and odd ones on odd
                for k in (st.iterations % 2..nt.saturating_sub(1)).step_by(2) {
                    let (b0, b1) = (st.betas[c][k], st.betas[c][k + 1]);
                    let (l0, l1) = (st.chains[c][k].loglik, st.chains[c][k + 1].loglik);
                    let la = (b0 - b1) * (l1 - l0);
                    let a = if la >= 0.0 { 1.0 } else { la.exp() };
                    if st.swaps[c].unif() <= a {
                        let (lo, hi) = st.chains[c].split_at_mut(k + 1);
                        let (x, y) = (&mut lo[k], &mut hi[0]);
                        std::mem::swap(&mut x.x, &mut y.x);
                        std::mem::swap(&mut x.loglik, &mut y.loglik);
                        std::mem::swap(&mut x.logprior, &mut y.logprior);
                    }
                    let g = 1.0 / (1.0 + st.iterations as f64 / 100.0);
                    st.swap_rate[c][k] += g.max(1e-3) * (a - st.swap_rate[c][k]);
                }
                // the ladder: widen the gaps whose swaps succeed more often than the average, narrow the others
                if o.adapt_ladder && nt > 2 {
                    let mean = st.swap_rate[c].iter().sum::<f64>() / (nt - 1) as f64;
                    // Vousden et al.'s gain (1 / nu) t0 / (t + t0), nu = 100, t0 = 1000: a ladder that moves faster
                    // carries states between targets without a Metropolis check and biases the cold chain
                    let kappa = 0.01 * 1000.0 / (st.iterations as f64 + 1000.0);
                    for k in 0..nt - 1 { st.ladder[c][k] += kappa * (st.swap_rate[c][k] - mean); }
                    st.betas[c] = betas_of(&st.ladder[c], t_max);
                }
                if (st.iterations - 1) % st.thin == 0 {
                    let ch = &st.chains[c][0];
                    st.draws[c].extend_from_slice(&ch.x);
                    st.logpost[c].push(ch.loglik + ch.logprior);
                }
            }
            // the store full: keep every second recorded draw (those at iterations 1, 1 + 2 thin, ...) and record at
            // half the rate from now on, the same in every chain
            if o.max_draws > 0 && st.logpost[0].len() >= o.max_draws.max(2) {
                let d = st.chains[0][0].x.len();
                for c in 0..nc {
                    let lp: Vec<f64> = st.logpost[c].iter().step_by(2).copied().collect();
                    let dr: Vec<f64> = st.draws[c].chunks(d).step_by(2).flatten().copied().collect();
                    (st.logpost[c], st.draws[c]) = (lp, dr);
                }
                st.thin *= 2;
            }
            if let Some(f) = progress {
                // about 100 calls, and also whenever 2 s have passed (an iteration of a large problem can be slow)
                if (it + 1) % every == 0 || it + 1 == o.n || last_call.elapsed().as_secs_f64() >= 2.0 {
                    last_call = std::time::Instant::now();
                    let acc = st.chains.iter().map(|e| e[0].accepted as f64 / e[0].proposed.max(1) as f64).sum::<f64>() / nc as f64;
                    if f(it + 1, o.n, acc) { cancelled = it + 1 < o.n; break; }
                }
            }
        }
    })?;
    let acceptance = st.chains.iter().map(|e| e[0].accepted as f64 / e[0].proposed.max(1) as f64).collect();
    summarise(p, st, o, cancelled, acceptance)
}

/// The NUTS path of `sample`: warm-up (new runs), n recorded draws per chain, the shared summary.
fn sample_nuts(p: &Problem, o: &SampleOptions, resume: Option<SampleState>, progress: Option<SampleProgress>) -> Result<Samples, String> {
    let d = p.n_free();
    let (mut st, nst) = match resume {
        Some(mut s) => { let n = s.nuts.take().ok_or("this run is not a NUTS run")?; (s, Some(n)) }
        None => {
            if o.chains == 0 { return Err("at least one chain".into()); }
            (SampleState { chains: vec![], betas: vec![], ladder: vec![], swap_rate: vec![], swaps: vec![], t_max: 1.0, iterations: 0, thin: 1,
                           draws: vec![vec![]; o.chains], logpost: vec![vec![]; o.chains], evaluations: 0, nuts: None }, None)
        }
    };
    let starts = if o.start.is_empty() { vec![p.nominal()] } else { o.start.clone() };
    if let Some(s) = starts.iter().find(|s| s.len() != d) { return Err(format!("a starting point has {} values, expected {d}", s.len())); }
    if o.cov.as_ref().is_some_and(|c| c.len() != d * d) { return Err(format!("the covariance must be {d} x {d}")); }
    let warm = nst.is_none();
    let total = o.n + if warm { o.warmup } else { 0 };
    // about 100 calls, and also whenever 2 s have passed since the last one: a NUTS iteration of a large problem can
    // take minutes, and a caller's time limit must be able to stop it
    let last = std::sync::Mutex::new(std::time::Instant::now());
    let cancel = |done: usize, acc: f64| -> bool {
        let Some(f) = progress else { return false };
        let due = done % (total / 100).max(1) == 0 || done == total;
        let mut l = last.lock().unwrap();
        if due || l.elapsed().as_secs_f64() >= 2.0 { *l = std::time::Instant::now(); drop(l); f(done, total, acc) } else { false }
    };
    let chains = if warm { o.chains } else { st.draws.len() };
    let leap0: usize = nst.as_ref().map_or(0, |s| s.chains.iter().map(|c| c.leapfrogs).sum());
    let (draws, lps, ns, cancelled) = nuts::run(p, o.n, o.warmup, chains, o.seed, o.threads, &starts, o.cov.as_deref(), o.max_depth,
                                                o.target_accept, nst, &cancel)?;
    let kept = draws.first().map_or(0, |v| v.len() / d);
    for (c, (dr, lp)) in draws.into_iter().zip(lps).enumerate() { st.draws[c].extend(dr); st.logpost[c].extend(lp); }
    st.iterations += kept;
    st.evaluations += ns.chains.iter().map(|c| c.leapfrogs).sum::<usize>() - leap0;
    let acceptance = ns.chains.iter().map(|c| c.accept_sum / c.iterations.max(1) as f64).collect();
    let (divergences, step_size, depth) = (ns.chains.iter().map(|c| c.divergences).collect(), ns.chains.iter().map(|c| c.step).collect(),
                                           ns.chains.iter().map(|c| c.depth_sum as f64 / c.iterations.max(1) as f64).collect());
    st.nuts = Some(ns);
    let mut o2 = o.clone();
    if o2.burn_in.is_none() { o2.burn_in = Some(0); } // warm-up is not recorded
    let mut s = summarise(p, st, &o2, cancelled, acceptance)?;
    (s.divergences, s.step_size, s.mean_tree_depth) = (divergences, step_size, depth);
    Ok(s)
}

fn summarise(p: &Problem, st: SampleState, o: &SampleOptions, cancelled: bool, acceptance: Vec<f64>) -> Result<Samples, String> {
    let d = p.n_free();
    let nc = st.draws.len();
    let n = st.draws[0].len() / d;
    if n < 4 { return Err("too few recorded iterations to summarise (at least 4)".into()); }
    let (burn_in, burn_in_failed) = match o.burn_in {
        Some(b) if b / st.thin.max(1) + 4 <= n => (b / st.thin.max(1), false),
        Some(_) => return Err(format!("burn_in leaves fewer than 4 recorded iterations of {n}")),
        None => {
            // the later of Geweke's point and the point where every chain has reached the bulk of the posterior: a
            // chain started at a poorer optimum can spend thousands of iterations leaving it, and inside Geweke's
            // first window that transient inflates the window's variance as much as its mean, so the test misses it
            let b = (0..nc).map(|c| geweke_burn_in(&st.draws[c], d)).collect::<Vec<_>>();
            let hit = first_hit_burn_in(&st.logpost);
            match hit {
                Some(h) if b.iter().all(|v| v.is_some()) => {
                    let g = b.iter().map(|v| v.unwrap()).max().unwrap();
                    if g.max(h) > n - n / 4 { (n / 2, true) } else { (g.max(h), false) }
                }
                _ => (n / 2, true),
            }
        }
    };
    let ids = p.free_ids();
    let summary = (0..d).map(|i| {
        let chains: Vec<Vec<f64>> = (0..nc).map(|c| (burn_in..n).map(|t| st.draws[c][t * d + i]).collect()).collect();
        let mut all: Vec<f64> = chains.concat();
        all.sort_by(f64::total_cmp);
        let m = all.len() as f64;
        let mean = all.iter().sum::<f64>() / m;
        let sd = (all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0).max(1.0)).sqrt();
        let (lower, upper) = if o.hpd { hpd(&all, o.level) } else { (quantile(&all, (1.0 - o.level) / 2.0), quantile(&all, (1.0 + o.level) / 2.0)) };
        let (rhat, ess_bulk, ess_tail) = diagnostics(&chains);
        ParamSummary { mean, median: quantile(&all, 0.5), sd, lower, upper, rhat, ess_bulk, ess_tail }
    }).collect();
    Ok(Samples { ids, burn_in, burn_in_failed, summary, acceptance, level: o.level, hpd: o.hpd, cancelled, divergences: vec![],
                 step_size: vec![], mean_tree_depth: vec![], state: st })
}

/// Sample quantile of sorted values (linear interpolation, R's type 7).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let h = (sorted.len() - 1) as f64 * q;
    let (i, f) = (h.floor() as usize, h - h.floor());
    if i + 1 < sorted.len() { sorted[i] + f * (sorted[i + 1] - sorted[i]) } else { sorted[i] }
}

/// Shortest interval holding a fraction `level` of the sorted values.
fn hpd(sorted: &[f64], level: f64) -> (f64, f64) {
    let n = sorted.len();
    let k = ((level * n as f64).ceil() as usize).clamp(1, n);
    (0..=n - k).map(|i| (sorted[i], sorted[i + k - 1])).min_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0))).unwrap()
}

/// Geweke's test on the chain from successive starts (0, 5%, ..., 95% of it): the first start where the mean of
/// the first 10% of the remainder and of its last 50% agree for every parameter (|z| < 2, Bonferroni over the
/// parameters, as pyPESTO). None: no start passes.
fn geweke_burn_in(draws: &[f64], d: usize) -> Option<usize> {
    let n = draws.len() / d;
    let crit = normal_quantile(1.0 - 0.05 / (2.0 * d as f64));
    for s in 0..20 {
        let start = s * n / 20;
        let len = n - start;
        if len < 20 { break; }
        let a = start..start + len / 10;
        let b = start + len / 2..n;
        let ok = (0..d).all(|i| {
            let xa: Vec<f64> = a.clone().map(|t| draws[t * d + i]).collect();
            let xb: Vec<f64> = b.clone().map(|t| draws[t * d + i]).collect();
            let (ma, va) = mean_var_of_mean(&xa);
            let (mb, vb) = mean_var_of_mean(&xb);
            let den = (va + vb).sqrt();
            if !(den > 0.0) { return (ma - mb).abs() <= 1e-12 * ma.abs().max(1.0); }
            ((ma - mb) / den).abs() < crit
        });
        if ok { return Some(start); }
    }
    None
}

/// The first recorded iteration by which every chain has reached the bulk of the posterior: for each chain, the first
/// iteration whose log posterior is at least the median log posterior of the second halves of all chains; the
/// largest over the chains. A chain started at the best fit reaches it at once. None: a chain never reaches it.
fn first_hit_burn_in(logpost: &[Vec<f64>]) -> Option<usize> {
    let n = logpost.iter().map(|c| c.len()).min()?;
    if n < 4 { return Some(0); }
    let mut late: Vec<f64> = logpost.iter().flat_map(|c| c[n / 2..n].iter().copied()).filter(|v| v.is_finite()).collect();
    if late.is_empty() { return None; }
    late.sort_by(f64::total_cmp);
    let med = quantile(&late, 0.5);
    logpost.iter().map(|c| c[..n].iter().position(|&v| v >= med)).try_fold(0usize, |m, h| h.map(|h| m.max(h)))
}

/// Mean of x and the variance of that mean, from the integrated autocorrelation (Geyer's initial positive sequence).
fn mean_var_of_mean(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let ess = ess_of(&[x.to_vec()]);
    let m = x.iter().sum::<f64>() / n;
    let v = x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, v / ess.max(1.0))
}

/// (R-hat, bulk ESS, tail ESS) of one parameter over chains (Vehtari et al. 2021): split chains, rank-normalised;
/// R-hat the larger of the bulk and the folded (tail) one; tail ESS the smaller of the 5% and 95% quantile ESS.
fn diagnostics(chains: &[Vec<f64>]) -> (f64, f64, f64) {
    let split: Vec<Vec<f64>> = chains.iter().flat_map(|c| { let h = c.len() / 2; [c[..h].to_vec(), c[c.len() - h..].to_vec()] }).collect();
    let z = rank_normalise(&split);
    let all: Vec<f64> = { let mut a = split.concat(); a.sort_by(f64::total_cmp); a };
    let med = quantile(&all, 0.5);
    let folded: Vec<Vec<f64>> = split.iter().map(|c| c.iter().map(|v| (v - med).abs()).collect()).collect();
    let rhat = rhat_of(&z).max(rhat_of(&rank_normalise(&folded)));
    let ess_bulk = ess_of(&z);
    let tail = [0.05, 0.95].iter().map(|&q| {
        let t = quantile(&all, q);
        ess_of(&split.iter().map(|c| c.iter().map(|&v| (v <= t) as u8 as f64).collect()).collect::<Vec<_>>())
    }).fold(f64::INFINITY, f64::min);
    (rhat, ess_bulk, tail)
}

/// Ranks over all chains (ties averaged) mapped to normal scores (Blom).
fn rank_normalise(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut idx: Vec<(f64, usize, usize)> = chains.iter().enumerate().flat_map(|(c, v)| v.iter().enumerate().map(move |(t, &x)| (x, c, t))).collect();
    idx.sort_by(|a, b| a.0.total_cmp(&b.0));
    let s = idx.len() as f64;
    let mut out: Vec<Vec<f64>> = chains.iter().map(|c| vec![0.0; c.len()]).collect();
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && idx[j + 1].0 == idx[i].0 { j += 1; }
        let r = (i + j) as f64 / 2.0 + 1.0;
        let zv = normal_quantile((r - 0.375) / (s + 0.25));
        for &(_, c, t) in &idx[i..=j] { out[c][t] = zv; }
        i = j + 1;
    }
    out
}

/// Potential scale reduction of chains of equal length.
fn rhat_of(chains: &[Vec<f64>]) -> f64 {
    let (m, n) = (chains.len() as f64, chains[0].len() as f64);
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let w = chains.iter().zip(&means).map(|(c, mu)| c.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 1.0)).sum::<f64>() / m;
    let gm = means.iter().sum::<f64>() / m;
    let b = n * means.iter().map(|mu| (mu - gm).powi(2)).sum::<f64>() / (m - 1.0).max(1.0);
    if !(w > 0.0) { return if b > 0.0 { f64::INFINITY } else { 1.0 }; }
    (((n - 1.0) / n * w + b / n) / w).sqrt()
}

/// Effective sample size over chains of equal length (Stan's estimator: Geyer's initial monotone sequence on the
/// combined autocorrelation, capped at S log10 S).
fn ess_of(chains: &[Vec<f64>]) -> f64 {
    let (m, n) = (chains.len(), chains[0].len());
    if n < 4 { return (m * n) as f64; }
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n as f64).collect();
    // chains that did not move: no spread beyond rounding (relative 1e-12) in any chain. They carry no information;
    // counted as perfectly mixed (or, after the FFT's rounding, as a few draws) they were called converged, as on
    // Crauste's model, where the steps learned at a degenerate point were far below the values' precision
    let still = chains.iter().zip(&means).all(|(c, &mu)| {
        let (lo, hi) = c.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        hi - lo <= 1e-12 * mu.abs().max(1e-300)
    });
    if still { return 0.0; }
    // every lag's autocovariance at once by FFT, O(n log n): computed lag by lag (O(n) each) the sum below ran to
    // thousands of lags on a slowly mixing chain, O(n^2), and the summary after a run took hours (Alkan)
    let ac: Vec<Vec<f64>> = chains.iter().zip(&means).map(|(c, &mu)| autocov(c, mu)).collect();
    let acov = |c: usize, t: usize| ac[c][t];
    let var0: Vec<f64> = (0..m).map(|c| acov(c, 0)).collect();
    let w = var0.iter().sum::<f64>() / m as f64 * n as f64 / (n as f64 - 1.0);
    let gm = means.iter().sum::<f64>() / m as f64;
    let b_n = if m > 1 { means.iter().map(|mu| (mu - gm).powi(2)).sum::<f64>() / (m - 1) as f64 } else { 0.0 };
    let var_plus = (n as f64 - 1.0) / n as f64 * w + b_n;
    // no spread at all: chains that did not move (steps too small to change a value, as on Crauste's model started
    // away from its optimum) carry no information; counting them as perfectly mixed (m n) called them converged
    if !(var_plus > 0.0) { return 0.0; }
    let rho = |t: usize| 1.0 - (w - (0..m).map(|c| acov(c, t)).sum::<f64>() / m as f64) / var_plus;
    let s = (m * n) as f64;
    let (mut sum, mut prev, mut t) = (0.0, f64::INFINITY, 0);
    while t + 1 < n {
        let mut pair = rho(t) + rho(t + 1);
        if t == 0 { pair = 1.0 + rho(1); }
        if !(pair > 0.0) { break; }
        pair = pair.min(prev);
        sum += pair;
        prev = pair;
        t += 2;
    }
    let tau = (-1.0 + 2.0 * sum).max(1.0 / s.log10().max(1.0));
    (s / tau).min(s * s.log10().max(1.0))
}

/// Autocovariance of x about mu at every lag t = 0..n-1: sum_{i < n-t} (x_i - mu)(x_{i+t} - mu) / n, by FFT (zero-
/// padded to at least 2n, so the correlation is linear, not circular).
fn autocov(x: &[f64], mu: f64) -> Vec<f64> {
    let n = x.len();
    let size = (2 * n).next_power_of_two();
    let mut re: Vec<f64> = x.iter().map(|v| v - mu).chain(std::iter::repeat(0.0)).take(size).collect();
    let mut im = vec![0.0; size];
    fft(&mut re, &mut im, false);
    for k in 0..size { re[k] = re[k] * re[k] + im[k] * im[k]; im[k] = 0.0; }
    fft(&mut re, &mut im, true);
    re.truncate(n);
    for v in &mut re { *v /= n as f64; }
    re
}

/// In-place iterative radix-2 FFT (len a power of two); inverse: conjugate exponent and divide by len.
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j |= bit;
        if i < j { re.swap(i, j); im.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * std::f64::consts::PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
                (cr, ci) = (cr * wr - ci * wi, cr * wi + ci * wr);
            }
        }
        len <<= 1;
    }
    if inverse { for k in 0..n { re[k] /= n as f64; im[k] /= n as f64; } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::{Measurement, Noise, ObservableDef, ParamDef, Prior, PriorKind, ProblemDef, Scale};

    fn sbml(ant: &str) -> String { antimony::sbml::write_sbml(&antimony::parse(ant).document) }
    fn par(id: &str, lb: f64, ub: f64, nominal: f64, prior: Option<Prior>) -> ParamDef {
        ParamDef { id: id.into(), scale: Scale::Lin, lb, ub, nominal, estimate: true, prior }
    }
    fn problem(formula: &str, params: Vec<ParamDef>, data: &[(f64, f64)], sigma: f64) -> Problem {
        let model = format!("model m\n {}\nend", params.iter().map(|p| format!("{} = {}", p.id, p.nominal)).collect::<Vec<_>>().join("; "));
        Problem::new(ProblemDef {
            sbml: sbml(&model),
            params,
            conditions: vec![("c".into(), vec![])],
            observables: vec![ObservableDef { id: "y".into(), formula: formula.into(), noise_formula: format!("{sigma}"), noise: Noise::Normal, transform: Scale::Lin }],
            measurements: data.iter().map(|&(t, v)| Measurement { condition: "c".into(), observable: "y".into(), time: t, value: v, ..Default::default() }).collect(),
            ..Default::default()
        }).unwrap()
    }
    fn normal_prior(m: f64, s: f64) -> Option<Prior> { Some(Prior { kind: PriorKind::Normal, a: m, b: s, ln_z: 0.0 }) }

    /// The ESS by FFT autocovariance equals the lag-by-lag formula it replaced, and a slowly mixing chain (whose sum
    /// runs to thousands of lags) is summarised in well under a second.
    #[test]
    fn ess_by_fft_matches_direct_and_is_fast() {
        let direct = |chains: &[Vec<f64>]| -> f64 {
            let (m, n) = (chains.len(), chains[0].len());
            let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n as f64).collect();
            let acov = |c: usize, t: usize| (0..n - t).map(|i| (chains[c][i] - means[c]) * (chains[c][i + t] - means[c])).sum::<f64>() / n as f64;
            let w = (0..m).map(|c| acov(c, 0)).sum::<f64>() / m as f64 * n as f64 / (n as f64 - 1.0);
            let gm = means.iter().sum::<f64>() / m as f64;
            let b_n = means.iter().map(|mu| (mu - gm).powi(2)).sum::<f64>() / (m - 1) as f64;
            let var_plus = (n as f64 - 1.0) / n as f64 * w + b_n;
            let rho = |t: usize| 1.0 - (w - (0..m).map(|c| acov(c, t)).sum::<f64>() / m as f64) / var_plus;
            let s = (m * n) as f64;
            let (mut sum, mut prev, mut t) = (0.0, f64::INFINITY, 0);
            while t + 1 < n {
                let mut pair = rho(t) + rho(t + 1);
                if t == 0 { pair = 1.0 + rho(1); }
                if !(pair > 0.0) { break; }
                pair = pair.min(prev);
                sum += pair; prev = pair; t += 2;
            }
            let tau = (-1.0 + 2.0 * sum).max(1.0 / s.log10().max(1.0));
            (s / tau).min(s * s.log10().max(1.0))
        };
        let mut r = crate::model::Rng::new(9);
        let ar = |phi: f64, n: usize, r: &mut crate::model::Rng| -> Vec<f64> {
            let mut x = 0.0;
            (0..n).map(|_| { x = phi * x + (-2.0 * r.unif().ln()).sqrt() * (2.0 * std::f64::consts::PI * r.unif()).cos(); x }).collect()
        };
        for phi in [0.0, 0.5, 0.95] {
            let ch: Vec<Vec<f64>> = (0..3).map(|_| ar(phi, 3000, &mut r)).collect();
            let (a, b) = (ess_of(&ch), direct(&ch));
            assert!((a - b).abs() < 1e-8 * b, "phi {phi}: fft {a} direct {b}");
        }
        let slow: Vec<Vec<f64>> = (0..4).map(|_| ar(0.9999, 40_000, &mut r)).collect();
        let t = std::time::Instant::now();
        let e = ess_of(&slow);
        assert!(t.elapsed().as_secs_f64() < 1.0 && e > 0.0, "{:?} {e}", t.elapsed());
    }

    /// The first-hitting burn-in: a chain that starts at a poorer point (log posterior well below the bulk) is held
    /// back until it reaches the median of the chains' second halves; chains started in the bulk need none; a chain
    /// that never gets there gives None.
    #[test]
    fn first_hit_burn_in_waits_for_every_chain() {
        let mut r = crate::model::Rng::new(3);
        let mut chain = |transient: usize| -> Vec<f64> {
            (0..20_000).map(|t| if t < transient { -9.0 - r.unif() } else { -0.5 * (2.0 * r.unif() - 1.0).powi(2) * 9.0 }).collect()
        };
        let good = vec![chain(0), chain(0)];
        assert!(first_hit_burn_in(&good).unwrap() < 10);
        let mixed = vec![chain(0), chain(4000), chain(0), chain(3000)];
        let h = first_hit_burn_in(&mixed).unwrap();
        assert!((4000..4020).contains(&h), "{h}");
        let stuck = vec![chain(0), vec![-20.0; 20_000]];
        assert_eq!(first_hit_burn_in(&stuck), None);
    }

    /// y = a + b t, sigma 0.5, priors a ~ N(1, 2), b ~ N(0, 1): the posterior is Gaussian, known in closed form.
    #[test]
    fn linear_gaussian_posterior_is_exact() {
        let (sig, ts): (f64, [f64; 6]) = (0.5, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let data: Vec<(f64, f64)> = ts.iter().map(|&t| (t, 0.7 + 0.4 * t + 0.3 * (1.3 * t + 0.5).sin())).collect();
        let p = problem("a + b*time", vec![par("a", -50.0, 50.0, 1.0, normal_prior(1.0, 2.0)), par("b", -50.0, 50.0, 0.0, normal_prior(0.0, 1.0))], &data, sig);
        // posterior precision P = S0^-1 + X^T X / s^2, mean = P^-1 (S0^-1 m0 + X^T y / s^2)
        let (mut p11, mut p12, mut p22, mut r1, mut r2) = (1.0 / 4.0, 0.0, 1.0, 1.0 / 4.0, 0.0);
        for &(t, y) in &data { p11 += 1.0 / (sig * sig); p12 += t / (sig * sig); p22 += t * t / (sig * sig); r1 += y / (sig * sig); r2 += t * y / (sig * sig); }
        let det = p11 * p22 - p12 * p12;
        let (c11, c12, c22) = (p22 / det, -p12 / det, p11 / det);
        let (m1, m2) = (c11 * r1 + c12 * r2, c12 * r1 + c22 * r2);
        let o = SampleOptions { n: 20_000, chains: 4, temperatures: 1, seed: 7, start: vec![vec![0.0, 0.0], vec![2.0, 1.0]], ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        assert!(s.flagged().is_empty(), "flagged: {:?} summary {:?} acceptance {:?} burn-in {} failed {}", s.flagged(), s.summary, s.acceptance, s.burn_in, s.burn_in_failed);
        for (i, (m, v)) in [(m1, c11), (m2, c22)].into_iter().enumerate() {
            let su = &s.summary[i];
            let mcse = v.sqrt() / su.ess_bulk.sqrt();
            assert!((su.mean - m).abs() < 4.0 * mcse, "mean {i}: {} vs {m} (mcse {mcse})", su.mean);
            assert!((su.sd / v.sqrt() - 1.0).abs() < 0.05, "sd {i}: {} vs {}", su.sd, v.sqrt());
            let z = normal_quantile(0.975) * v.sqrt();
            assert!((su.lower - (m - z)).abs() < 0.08 * z && (su.upper - (m + z)).abs() < 0.08 * z, "interval {i}");
        }
        // the correlation of a and b
        let d = 2;
        let draws: Vec<f64> = (0..4).flat_map(|c| s.chain(c).to_vec()).collect();
        let n = draws.len() / d;
        let (ma, mb) = (s.summary[0].mean, s.summary[1].mean);
        let cab = (0..n).map(|t| (draws[t * d] - ma) * (draws[t * d + 1] - mb)).sum::<f64>() / (n - 1) as f64;
        assert!((cab / (s.summary[0].sd * s.summary[1].sd) - c12 / (c11 * c22).sqrt()).abs() < 0.03, "correlation {cab}");
    }

    /// Coverage of the 95% credible intervals over 1000 data sets drawn from the prior and the model (the spec's
    /// exact-posterior gate): a and b drawn from their priors, data simulated with the noise, intervals from the
    /// sampler.
    #[test]
    fn credible_interval_coverage() {
        let (sig, ts): (f64, [f64; 6]) = (0.5, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let sets = 1000;
        let mut r = crate::model::Rng::new(2026);
        let drawn: Vec<(f64, f64, Vec<(f64, f64)>)> = (0..sets).map(|_| {
            let (a, b) = (1.0 + 2.0 * normal(&mut r), normal(&mut r));
            (a, b, ts.iter().map(|&t| (t, a + b * t + sig * normal(&mut r))).collect())
        }).collect();
        let inside: Vec<[bool; 2]> = drawn.into_par_iter().enumerate().map(|(k, (a, b, data))| {
            let p = problem("a + b*time", vec![par("a", -50.0, 50.0, 1.0, normal_prior(1.0, 2.0)), par("b", -50.0, 50.0, 0.0, normal_prior(0.0, 1.0))], &data, sig);
            let o = SampleOptions { n: 6_000, chains: 2, temperatures: 1, seed: k as u64, start: vec![vec![a.clamp(-49.0, 49.0), b.clamp(-49.0, 49.0)]], ..Default::default() };
            let s = sample(&p, &o, None, None).unwrap();
            std::array::from_fn(|i| { let v = [a, b][i]; s.summary[i].lower <= v && v <= s.summary[i].upper })
        }).collect();
        let cov: Vec<f64> = (0..2).map(|i| inside.iter().filter(|h| h[i]).count() as f64 / sets as f64).collect();
        eprintln!("coverage of the 95% intervals over {sets} data sets: a {:.3}, b {:.3}", cov[0], cov[1]);
        for c in cov { assert!((0.93..=0.97).contains(&c), "coverage {c}"); }
    }

    /// The Laplace approximation of a linear-Gaussian problem is its exact posterior covariance; sampling with it as
    /// the starting proposal reproduces the posterior.
    #[test]
    fn laplace_is_exact_for_linear_gaussian_and_shapes_proposals() {
        let (sig, ts): (f64, [f64; 6]) = (0.5, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let data: Vec<(f64, f64)> = ts.iter().map(|&t| (t, 0.7 + 0.4 * t + 0.3 * (1.3 * t + 0.5).sin())).collect();
        let p = problem("a + b*time", vec![par("a", -50.0, 50.0, 1.0, normal_prior(1.0, 2.0)), par("b", -50.0, 50.0, 0.0, normal_prior(0.0, 1.0))], &data, sig);
        let (mut p11, mut p12, mut p22) = (1.0 / 4.0, 0.0, 1.0);
        for &(t, _) in &data { p11 += 1.0 / (sig * sig); p12 += t / (sig * sig); p22 += t * t / (sig * sig); }
        let det = p11 * p22 - p12 * p12;
        let exact = [p22 / det, -p12 / det, -p12 / det, p11 / det];
        let l = crate::fit::laplace(&p, &[0.7, 0.45]).unwrap();
        for k in 0..4 { assert!((l.cov[k] - exact[k]).abs() < 1e-6 * exact[0].abs(), "cov {k}: {} vs {}", l.cov[k], exact[k]); }
        assert!(l.positive_definite && l.poor_directions == 0 && l.determined == vec![true, true]);
        let o = SampleOptions { n: 6_000, chains: 4, temperatures: 1, seed: 4, start: vec![vec![0.7, 0.45]], cov: Some(l.cov.clone()), ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        assert!(s.flagged().is_empty());
        for i in 0..2 { assert!((s.summary[i].sd / l.sd[i] - 1.0).abs() < 0.06, "sd {i}: {} vs {}", s.summary[i].sd, l.sd[i]); }
    }

    /// y = a b t determines only the product: one poorly determined direction, both parameters marked; the
    /// covariance stays finite (capped at the bound ranges).
    #[test]
    fn laplace_marks_poorly_determined_parameters() {
        let data: Vec<(f64, f64)> = [1.0, 2.0, 3.0].iter().map(|&t| (t, 2.0 * t)).collect();
        let p = problem("a*b*time", vec![par("a", 0.1, 10.0, 1.0, None), par("b", 0.1, 10.0, 2.0, None)], &data, 0.1);
        let l = crate::fit::laplace(&p, &[1.0, 2.0]).unwrap();
        assert_eq!(l.poor_directions, 1);
        assert_eq!(l.determined, vec![false, false]);
        assert!(l.cov.iter().all(|v| v.is_finite()) && l.sd.iter().all(|&v| v <= 9.9 + 1e-9));
    }

    fn linear_gaussian() -> (Problem, [f64; 2], [f64; 2]) {
        let (sig, ts): (f64, [f64; 6]) = (0.5, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let data: Vec<(f64, f64)> = ts.iter().map(|&t| (t, 0.7 + 0.4 * t + 0.3 * (1.3 * t + 0.5).sin())).collect();
        let p = problem("a + b*time", vec![par("a", -50.0, 50.0, 1.0, normal_prior(1.0, 2.0)), par("b", -50.0, 50.0, 0.0, normal_prior(0.0, 1.0))], &data, sig);
        let (mut p11, mut p12, mut p22, mut r1, mut r2) = (1.0 / 4.0, 0.0, 1.0, 1.0 / 4.0, 0.0);
        for &(t, y) in &data { p11 += 1.0 / (sig * sig); p12 += t / (sig * sig); p22 += t * t / (sig * sig); r1 += y / (sig * sig); r2 += t * y / (sig * sig); }
        let det = p11 * p22 - p12 * p12;
        let (c11, c12, c22) = (p22 / det, -p12 / det, p11 / det);
        (p, [c11 * r1 + c12 * r2, c12 * r1 + c22 * r2], [c11.sqrt(), c22.sqrt()])
    }

    /// max_draws bounds the store: 50 000 iterations kept in at most 1000 draws per chain (thin doubled to 64, the draws
    /// exactly every 64th iteration), the posterior still right, a run in two halves the same to the last bit, and
    /// max_draws 0 keeping everything.
    #[test]
    fn max_draws_thins_the_store_and_keeps_the_posterior() {
        let (p, mean, sd) = linear_gaussian();
        let o = SampleOptions { n: 50_000, chains: 4, temperatures: 1, seed: 9, start: vec![mean.to_vec()], max_draws: 1000,
                                ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        assert_eq!(s.state.thin, 64);
        let kept = s.state.logpost[0].len();
        assert_eq!(kept, 50_000usize.div_ceil(64), "kept {kept}");
        assert!(s.state.logpost.iter().all(|l| l.len() == kept));
        // the kept draws are those of iterations 1, 65, 129, ... of the unthinned run
        let full = sample(&p, &SampleOptions { max_draws: 0, ..o.clone() }, None, None).unwrap();
        assert_eq!(full.state.thin, 1);
        assert_eq!(full.state.logpost[0].len(), 50_000);
        for c in 0..4 {
            let every: Vec<f64> = full.state.logpost[c].iter().step_by(64).copied().collect();
            assert_eq!(every, s.state.logpost[c]);
        }
        for k in 0..2 {
            assert!((s.summary[k].mean - mean[k]).abs() < 0.1 * sd[k], "mean {k}: {} vs {}", s.summary[k].mean, mean[k]);
            assert!((s.summary[k].sd / sd[k] - 1.0).abs() < 0.1, "sd {k}: {} vs {}", s.summary[k].sd, sd[k]);
        }
        // two halves, the second continuing the first, give the same store as one run
        let a = sample(&p, &SampleOptions { n: 25_000, ..o.clone() }, None, None).unwrap();
        let b = sample(&p, &SampleOptions { n: 25_000, ..o.clone() }, Some(a.state), None).unwrap();
        assert_eq!(b.state.thin, 64);
        assert_eq!(b.state.draws, s.state.draws);
    }

    /// NUTS reproduces the linear-Gaussian posterior from 1000 draws per chain (after 500 warm-up), with and without
    /// the Laplace metric; no divergences.
    #[test]
    fn nuts_linear_gaussian() {
        let (p, mean, sd) = linear_gaussian();
        let lap = crate::fit::laplace(&p, &[0.7, 0.45]).unwrap();
        for cov in [None, Some(lap.cov.clone())] {
            let o = SampleOptions { sampler: Sampler::Nuts, n: 1_000, warmup: 500, chains: 4, seed: 3, start: vec![vec![0.0, 0.0]], cov, ..Default::default() };
            let s = sample(&p, &o, None, None).unwrap();
            assert!(s.flagged().is_empty(), "flagged {:?} {:?}", s.flagged(), s.summary);
            assert_eq!(s.divergences.iter().sum::<usize>(), 0);
            for i in 0..2 {
                let su = &s.summary[i];
                assert!((su.mean - mean[i]).abs() < 4.0 * sd[i] / su.ess_bulk.sqrt(), "mean {i}: {} vs {}", su.mean, mean[i]);
                assert!((su.sd / sd[i] - 1.0).abs() < 0.08, "sd {i}: {} vs {}", su.sd, sd[i]);
            }
        }
    }

    /// NUTS: the same draws on 1 and 4 threads; a continued run equals one longer run.
    #[test]
    fn nuts_reproducible_and_resumable() {
        let (p, _, _) = linear_gaussian();
        let o = SampleOptions { sampler: Sampler::Nuts, n: 200, warmup: 200, chains: 3, seed: 8, start: vec![vec![0.0, 0.0]], ..Default::default() };
        let one = sample(&p, &SampleOptions { threads: 1, ..o.clone() }, None, None).unwrap();
        let four = sample(&p, &SampleOptions { threads: 4, ..o.clone() }, None, None).unwrap();
        assert_eq!(one.state.draws, four.state.draws);
        let a = sample(&p, &SampleOptions { n: 100, ..o.clone() }, None, None).unwrap();
        let b = sample(&p, &SampleOptions { n: 100, ..o.clone() }, Some(a.state), None).unwrap();
        assert_eq!(b.state.draws, one.state.draws);
    }

    /// A stop from the callback halts every NUTS chain, not only the one that asks it (each chain stops at its next
    /// iteration), in the draws and in the warm-up.
    #[test]
    fn nuts_cancel_stops_every_chain() {
        let (p, _, _) = linear_gaussian();
        let o = SampleOptions { sampler: Sampler::Nuts, n: 200_000, warmup: 100, chains: 4, seed: 8, threads: 4,
                                start: vec![vec![0.0, 0.0]], ..Default::default() };
        let stop_at = |k: usize| move |done: usize, _: usize, _: f64| done >= k;
        // on a busy machine another chain can still be in its warm-up at the stop (an error, as below): then stop later
        let s = (0..6).find_map(|i| sample(&p, &o, None, Some(&stop_at(1_000 << i))).ok()).expect("every chain past its warm-up");
        assert!(s.cancelled);
        let ns = s.state.nuts.as_ref().unwrap();
        // without the shared stop, chains 1-3 ran all 200 000 draws
        assert!(ns.chains.iter().all(|c| c.iterations < 150_000), "{:?}", ns.chains.iter().map(|c| c.iterations).collect::<Vec<_>>());
        let n = s.state.draws[0].len() / 2;
        assert!(n >= 1 && s.state.draws.iter().all(|d| d.len() == 2 * n));
        // stopped during the warm-up: an error (no draws), and quickly
        let f = stop_at(20);
        assert!(sample(&p, &SampleOptions { warmup: 1_000_000, ..o.clone() }, None, Some(&f)).is_err());
    }

    /// y = a^2 t: a and -a fit equally well. Parallel tempering, started at +a, visits both modes about equally;
    /// plain adaptive Metropolis stays in the first.
    #[test]
    fn tempering_finds_both_modes() {
        let data: Vec<(f64, f64)> = [1.0, 2.0, 3.0, 4.0].iter().map(|&t| (t, 2.25 * t)).collect();
        let p = problem("a*a*time", vec![par("a", -3.0, 3.0, 1.5, None)], &data, 0.3);
        let frac = |o: &SampleOptions| {
            let s = sample(&p, o, None, None).unwrap();
            let all: Vec<f64> = (0..o.chains).flat_map(|c| s.chain(c).to_vec()).collect();
            all.iter().filter(|&&v| v < 0.0).count() as f64 / all.len() as f64
        };
        let pt = SampleOptions { n: 8_000, chains: 2, temperatures: 6, seed: 3, start: vec![vec![1.5]], ..Default::default() };
        let f = frac(&pt);
        assert!((f - 0.5).abs() < 0.1, "tempered: fraction at -a {f}");
        let am = SampleOptions { temperatures: 1, ..pt };
        assert!(frac(&am) < 0.01, "plain adaptive Metropolis should stay at +a");
    }

    /// Two modes of unequal weight: y = a^2 t fits a = +-1.5 equally, a normal prior N(1, 1) on a weights them
    /// exp(-3) : 1, so the mode at -1.5 holds 1 / (1 + e^3) = 4.7% of the posterior. Tempering must give it that
    /// share, not more (a ladder adapted too fast carries states between temperatures unchecked).
    #[test]
    fn tempering_weights_unequal_modes() {
        let data: Vec<(f64, f64)> = [1.0, 2.0, 3.0, 4.0].iter().map(|&t| (t, 2.25 * t)).collect();
        let p = problem("a*a*time", vec![par("a", -3.0, 3.0, 1.5, normal_prior(1.0, 1.0))], &data, 0.3);
        let o = SampleOptions { n: 40_000, chains: 4, temperatures: 6, seed: 9, start: vec![vec![1.5]], ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        let all: Vec<f64> = (0..o.chains).flat_map(|c| s.chain(c).to_vec()).collect();
        let f = all.iter().filter(|&&v| v < 0.0).count() as f64 / all.len() as f64;
        let want = 1.0 / (1.0 + 3f64.exp());
        assert!((f - want).abs() < 0.012, "share of the mode at -a: {f}, want {want:.4}");
    }

    /// The front page's fit (S1 made at k1 X0, removed at k2 S1; ten data points) with the error sampled as a log10
    /// parameter, k1 and k2 over six decades: the region where k1 and k2 are both large (S1 at its steady state at
    /// once) fits about 21 log-likelihood units worse and holds ~1e-9 of the posterior. The hot chains roam it; with
    /// the ladder adapted 100 times too fast 4% of the cold chain's draws were there.
    #[test]
    fn tempering_keeps_the_cold_chain_on_the_posterior() {
        let t = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0];
        let y = [0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6];
        let lg = |id: &str, lb: f64, ub: f64, v: f64| ParamDef { id: id.into(), scale: Scale::Log10, lb, ub, nominal: v, estimate: true, prior: None };
        let p = Problem::new(ProblemDef {
            sbml: sbml("model m
 J1: $X0 -> S1; k1*X0
 J2: S1 -> ; k2*S1
 X0 = 10; S1 = 0; k1 = 1; k2 = 1; sigma = 1
end"),
            params: vec![lg("k1", 1e-3, 1e3, 1.0), lg("k2", 1e-3, 1e3, 1.0), lg("sigma", 1e-8 * 26.6, 10.0 * 26.6, 2.66)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![ObservableDef { id: "obs".into(), formula: "S1".into(), noise_formula: "sigma".into(), noise: Noise::Normal, transform: Scale::Lin }],
            measurements: t.iter().zip(y).map(|(&t, v)| Measurement { condition: "c".into(), observable: "obs".into(), time: t, value: v, ..Default::default() }).collect(),
            ..Default::default()
        }).unwrap();
        let o = SampleOptions { n: 5_000, chains: 4, temperatures: 6, seed: 1, start: vec![vec![-0.3279, -0.7308, -0.1072]], ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        let far = (0..4).map(|c| { let ch = s.chain(c); (0..ch.len() / 3).filter(|&i| ch[i * 3] > 2f64.log10()).count() }).sum::<usize>();
        assert_eq!(far, 0, "draws with k1 > 2 in the cold chains");
        assert!(s.summary[0].upper < 0.6f64.log10(), "k1's upper end {}", 10f64.powf(s.summary[0].upper));
    }

    /// Chains that never move have no spread: their effective sample size is 0, so every parameter is flagged (they
    /// were counted as perfectly mixed before, and called converged).
    #[test]
    fn frozen_chains_are_flagged() {
        let frozen: Vec<Vec<f64>> = (0..4).map(|_| vec![0.307; 2500]).collect();
        assert_eq!(ess_of(&frozen), 0.0);
        let (_, ess_bulk, ess_tail) = diagnostics(&frozen);
        assert!(ess_bulk < 400.0 && ess_tail < 400.0, "{ess_bulk} {ess_tail}");
    }

    /// Chains started in the two modes without tempering never meet: R-hat flags it.
    #[test]
    fn rhat_flags_chains_that_disagree() {
        let data: Vec<(f64, f64)> = [1.0, 2.0, 3.0, 4.0].iter().map(|&t| (t, 2.25 * t)).collect();
        let p = problem("a*a*time", vec![par("a", -3.0, 3.0, 1.5, None)], &data, 0.3);
        let o = SampleOptions { n: 2_000, chains: 2, temperatures: 1, seed: 1, start: vec![vec![1.5], vec![-1.5]], ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        assert!(s.summary[0].rhat > 1.5, "rhat {}", s.summary[0].rhat);
        assert_eq!(s.flagged(), vec![0]);
    }

    /// The same seed: the same draws on 1 and 4 threads, and a run resumed in two halves equals one run.
    #[test]
    fn reproducible_across_threads_and_resume() {
        let data: Vec<(f64, f64)> = [0.0, 1.0, 2.0, 3.0].iter().map(|&t| (t, 1.0 + 0.5 * t)).collect();
        let p = problem("a + b*time", vec![par("a", -10.0, 10.0, 0.0, None), par("b", -10.0, 10.0, 0.0, None)], &data, 0.2);
        let o = SampleOptions { n: 1200, chains: 3, temperatures: 4, seed: 11, burn_in: Some(100), ..Default::default() };
        let one = sample(&p, &SampleOptions { threads: 1, ..o.clone() }, None, None).unwrap();
        let four = sample(&p, &SampleOptions { threads: 4, ..o.clone() }, None, None).unwrap();
        assert_eq!(one.state.draws, four.state.draws);
        let half = SampleOptions { n: 600, ..o.clone() };
        let a = sample(&p, &half, None, None).unwrap();
        let b = sample(&p, &half, Some(a.state), None).unwrap();
        assert_eq!(b.state.draws, one.state.draws);
        assert_eq!(b.state.evaluations, one.state.evaluations);
    }

    /// A normal prior on k's linear value, k sampled on log10: the sampled log10 k has the density of that prior
    /// transformed (the Jacobian), checked through the median of a prior-only posterior.
    #[test]
    fn prior_on_linear_value_sampled_on_log_scale() {
        let data: Vec<(f64, f64)> = vec![(1.0, 0.0)];
        // the observable ignores k: the posterior is the prior; k ~ N(5, 1) on its linear value, sampled as log10 k
        let mut k = par("k", 0.5f64.log10(), 20f64.log10(), 5f64.log10(), normal_prior(5.0, 1.0));
        k.scale = Scale::Log10;
        k.lb = 0.5; k.ub = 20.0; k.nominal = 5.0;
        let p = problem("0*k", vec![k], &data, 1.0);
        let o = SampleOptions { n: 20_000, chains: 4, temperatures: 1, seed: 5, ..Default::default() };
        let s = sample(&p, &o, None, None).unwrap();
        // the median of k is 5 (the prior's): with the Jacobian the median of log10 k is log10 5; without it, the
        // density of log10 k would be the normal one read off log10 k and its median would differ
        assert!((10f64.powf(s.summary[0].median) - 5.0).abs() < 0.05, "median k {}", 10f64.powf(s.summary[0].median));
        // and the 95% interval of k is 5 -+ 1.96
        let (lo, hi) = (10f64.powf(s.summary[0].lower), 10f64.powf(s.summary[0].upper));
        assert!((lo - (5.0 - 1.96)).abs() < 0.08 && (hi - (5.0 + 1.96)).abs() < 0.08, "interval {lo} {hi} summary {:?} acceptance {:?} burn-in {}", s.summary, s.acceptance, s.burn_in);
    }
}
