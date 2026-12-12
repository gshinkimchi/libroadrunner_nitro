//! Predictions and prediction bands (spec: stage 4, item 1): chosen outputs at chosen times, with their
//! uncertainty from the parameters' uncertainty.
//!
//! A `Prediction` is a companion problem of a fitting problem: the same model, parameters and conditions, with the
//! requested points (condition, pre-equilibration, output, time) in place of the measurements. Each output is an
//! observable of the problem or a formula over model symbols. Its values and their derivatives come from the
//! problem's own machinery (pre-equilibration, steady states, exact forward sensitivities), so the free parameters
//! and their scales are those of the fitting problem.
//!
//! Two kinds of band at confidence `level`:
//! - linearized: sd_i = sqrt(g_i' C g_i), with g_i = d y_i / d theta and C a covariance of theta (usually the Fisher
//!   covariance of the fit); band y_i +/- z sd_i. Fast; exact for a model linear in its parameters.
//! - ensemble: y_i simulated at every parameter vector of an ensemble (bootstrap replicates, for example); the band
//!   is the percentile interval of those values, with their median. Valid for nonlinear models when the ensemble
//!   represents the parameters' uncertainty. With posterior draws as the ensemble (fit::sample), the band is a
//!   credible band of the model output.
//! Both are bands of the model output, not intervals for new measurements. `ensemble_noise` adds the measurement
//! noise: each member's output gets one draw of its observable's noise (normal or Laplace, on the observable's
//! transformed scale, with the sigma the noise model gives at that member), so the band covers new measurements. With
//! posterior draws this is the posterior predictive band, the check of a fit against its own data: about `level` of
//! the measurements should fall inside it.
use rayon::prelude::*;

use super::global::{normal, stream};
use super::optimize::interval_multiplier;
use super::problem::{Measurement, ObservableDef, Problem, ProblemDef, Scale, Noise, Value};

/// One requested point: an output (an observable id of the problem, or a formula over model symbols) in a condition
/// (optionally pre-equilibrated in another) at a time (`inf`: at steady state).
#[derive(Clone, Debug)]
pub struct PredPoint {
    pub condition: String,
    pub preeq: String,
    pub output: String,
    pub time: f64,
}

pub struct Prediction {
    pub problem: Problem,
    pub points: Vec<PredPoint>,
}

/// Linearized band of one point: value, standard deviation, lower, upper.
pub type LinearBand = [f64; 4];
/// Ensemble band of one point: median, lower, upper.
pub type EnsembleBand = [f64; 3];

impl Prediction {
    /// The companion problem of `def` for `points`. `conditions`: extra conditions the points may use (for example
    /// one per value of an independent variable), added to those of `def`. rtol, atol: integrator tolerances.
    pub fn new(def: &ProblemDef, conditions: &[(String, Vec<(String, Value)>)], points: &[PredPoint], rtol: f64, atol: f64)
               -> Result<Prediction, String> {
        if points.is_empty() { return Err("prediction: no points".into()); }
        let mut d = def.clone();
        for (id, ov) in conditions {
            if d.conditions.iter().any(|c| &c.0 == id) { return Err(format!("prediction: condition '{id}' already exists")); }
            d.conditions.push((id.clone(), ov.clone()));
        }
        let mut outs: Vec<(String, String)> = vec![]; // output -> observable id
        let mut meas = Vec::with_capacity(points.len());
        for pt in points {
            let obs_id = match outs.iter().find(|(o, _)| o == &pt.output) {
                Some((_, id)) => id.clone(),
                None => {
                    let id = if d.observables.iter().any(|o| o.id == pt.output) {
                        pt.output.clone()
                    } else {
                        let id = format!("__prediction_output_{}", outs.len());
                        d.observables.push(ObservableDef { id: id.clone(), formula: pt.output.clone(), noise_formula: "1".into(),
                                                           noise: Noise::Normal, transform: Scale::Lin });
                        id
                    };
                    outs.push((pt.output.clone(), id.clone()));
                    id
                }
            };
            // an observable with placeholders takes them from a measurement of it in the same condition (else any)
            let src = def.measurements.iter().filter(|m| m.observable == obs_id)
                .max_by_key(|m| (m.condition == pt.condition) as u8);
            let (op, np) = src.map_or((vec![], vec![]), |m| (m.observable_parameters.clone(), m.noise_parameters.clone()));
            meas.push(Measurement { condition: pt.condition.clone(), preeq_condition: pt.preeq.clone(), observable: obs_id,
                                    time: pt.time, value: 1.0, observable_parameters: op, noise_parameters: np });
        }
        d.measurements = meas;
        let mut problem = Problem::new(d).map_err(|e| format!("prediction: {e}"))?;
        (problem.rtol, problem.atol) = (rtol, atol);
        Ok(Prediction { problem, points: points.to_vec() })
    }

    pub fn n_free(&self) -> usize { self.problem.n_free() }

    /// The outputs at theta, one per point.
    pub fn values(&self, theta: &[f64]) -> Result<Vec<f64>, String> { self.problem.simulate_measurements(theta) }

    /// The outputs at theta and their derivatives (points x free parameters, row-major, on the parameter scales).
    pub fn values_sens(&self, theta: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> { self.problem.predict_sens(theta) }

    /// Linearized bands at theta from `cov`, a covariance of theta (n x n row-major, on the parameter scales).
    pub fn linear(&self, theta: &[f64], cov: &[f64], level: f64) -> Result<Vec<LinearBand>, String> {
        self.linear_dof(theta, cov, level, None)
    }

    /// As `linear`, with Student's t multiplier for `dof` degrees of freedom when the measurement error behind `cov`
    /// was estimated from the same data (see `fisher_dof`); None gives the normal multiplier.
    pub fn linear_dof(&self, theta: &[f64], cov: &[f64], level: f64, dof: Option<f64>) -> Result<Vec<LinearBand>, String> {
        let n = self.n_free();
        if cov.len() != n * n { return Err(format!("covariance: expected {n} x {n} values, got {}", cov.len())); }
        if !(level > 0.0 && level < 1.0) { return Err("level must be in (0, 1)".into()); }
        let z = interval_multiplier(level, dof);
        let (y, dy) = self.values_sens(theta)?;
        Ok(y.iter().enumerate().map(|(i, &v)| {
            let g = &dy[i * n..(i + 1) * n];
            let var: f64 = (0..n).map(|a| g[a] * (0..n).map(|b| cov[a * n + b] * g[b]).sum::<f64>()).sum();
            let sd = if var.is_nan() { var } else { var.max(0.0).sqrt() }; // NaN (no error estimate) stays NaN, not 0
            [v, sd, v - z * sd, v + z * sd]
        }).collect())
    }

    /// Ensemble bands from `thetas` (members x free parameters, row-major): per point the median and the percentile
    /// interval at `level` of the members' outputs. Members whose simulation fails are left out; their number is
    /// returned with the bands. Members run in parallel; the result does not depend on the number of threads.
    pub fn ensemble(&self, thetas: &[f64], level: f64) -> Result<(Vec<EnsembleBand>, usize), String> {
        self.ensemble_with(thetas, level, None)
    }

    /// As `ensemble`, with the measurement noise added: each member's output at each point gets one draw of the
    /// observable's noise (normal or Laplace with the point's sigma at that member, on the observable's transformed
    /// scale). The band then covers new measurements, not only the model output; with posterior draws it is the
    /// posterior predictive band. Every output must be an observable of the problem (a formula has no noise model).
    /// Member b draws from its own stream of `seed`, so the result does not depend on the number of threads.
    pub fn ensemble_noise(&self, thetas: &[f64], level: f64, seed: u64) -> Result<(Vec<EnsembleBand>, usize), String> {
        self.ensemble_with(thetas, level, Some(seed))
    }

    fn ensemble_with(&self, thetas: &[f64], level: f64, noise: Option<u64>) -> Result<(Vec<EnsembleBand>, usize), String> {
        let n = self.n_free();
        if n == 0 || thetas.is_empty() || thetas.len() % n != 0 {
            return Err(format!("ensemble: expected members x {n} parameter values, got {}", thetas.len()));
        }
        if !(level > 0.0 && level < 1.0) { return Err("level must be in (0, 1)".into()); }
        let p = &self.problem;
        // the observable of each point (in measurement order, the order of the points)
        let obs: Vec<&ObservableDef> = p.measurements.iter()
            .map(|m| p.observables.iter().find(|o| o.id == m.observable).expect("observable of a point")).collect();
        if noise.is_some() {
            if let Some(pt) = self.points.iter().zip(&obs).find(|(_, o)| o.id.starts_with("__prediction_output_")) {
                return Err(format!("noise: output '{}' is a formula, not an observable of the problem; only an \
                                    observable has a noise model", pt.0.output));
            }
        }
        let runs: Vec<Option<Vec<f64>>> = thetas.par_chunks(n).enumerate().map(|(b, t)| match noise {
            None => self.values(t).ok(),
            Some(seed) => {
                let (y, sig) = p.predict(t).ok()?;
                let mut r = stream(seed, b);
                Some(y.iter().zip(&sig).zip(&obs).map(|((&y, &s), o)| {
                    let e = match o.noise {
                        Noise::Normal => normal(&mut r),
                        Noise::Laplace => { let u = r.unif() - 0.5; -u.signum() * (1.0 - 2.0 * u.abs()).max(f64::MIN_POSITIVE).ln() }
                    };
                    o.transform.unscale(o.transform.scale(y) + s * e)
                }).collect())
            }
        }).collect();
        let ok: Vec<&Vec<f64>> = runs.iter().flatten().collect();
        let failed = runs.len() - ok.len();
        if ok.is_empty() { return Err("ensemble: every member failed to simulate".into()); }
        let a = 0.5 * (1.0 - level);
        let mut col = vec![0.0; ok.len()];
        let bands = (0..self.points.len()).map(|i| {
            for (c, r) in col.iter_mut().zip(&ok) { *c = r[i]; }
            col.sort_by(|x, y| x.total_cmp(y));
            [quantile(&col, 0.5), quantile(&col, a), quantile(&col, 1.0 - a)]
        }).collect();
        Ok((bands, failed))
    }
}

/// Quantile of sorted values by linear interpolation between order statistics (numpy's default).
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let h = p * (sorted.len() - 1) as f64;
    let (lo, f) = (h.floor() as usize, h - h.floor());
    if lo + 1 < sorted.len() { sorted[lo] + f * (sorted[lo + 1] - sorted[lo]) } else { sorted[lo] }
}
