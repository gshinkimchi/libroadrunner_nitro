//! Laplace approximation (spec: stage 5): the posterior near its mode as a Gaussian whose covariance is the inverse
//! Hessian of the objective (negative log-likelihood plus priors) there. Used three ways: as a fast approximate
//! posterior in its own right, to shape the sampler's first proposals (they start the size and orientation of the
//! posterior instead of learning them), and as an identifiability check before sampling (a direction the data
//! barely bend the objective along is one the sampler will wander along slowly).
//!
//! The Hessian is central differences of the exact gradient (forward sensitivities), symmetrised, on the free
//! parameters' estimation scales; it includes the priors and any estimated noise parameter, so it works for every
//! problem (Fisher's J^T J needs least squares). The Jacobian term that turns priors on linear values into
//! densities on log scales (Problem::sampling_log_jacobian) is included, so the Gaussian is the sampler's target's.
//!
//! Inverse: by symmetric eigendecomposition. An eigenvalue below rel_floor times the largest (or not positive) marks
//! a poorly determined direction: its curvature is floored there, and every variance is capped at the square of the
//! parameter's bound range, so the covariance stays finite and usable as a proposal.
use super::problem::Problem;
use nalgebra::{DMatrix, SymmetricEigen};

/// Eigenvalues below this share of the largest mark a poorly determined direction.
const REL_FLOOR: f64 = 1e-8;

/// A Laplace approximation at a point.
#[derive(Clone, Debug)]
pub struct Laplace {
    pub ids: Vec<String>,
    /// the point (estimation scales), usually the optimum
    pub x: Vec<f64>,
    /// the Hessian of the objective (with the sampling Jacobian), row-major d x d
    pub hessian: Vec<f64>,
    /// its regularised inverse: the approximate posterior covariance, row-major d x d
    pub cov: Vec<f64>,
    /// standard deviations (square roots of the covariance's diagonal)
    pub sd: Vec<f64>,
    /// per parameter: its variance needed no cap and it loads on no poorly determined direction
    pub determined: Vec<bool>,
    /// directions the data barely determine: eigenvalues below REL_FLOOR of the largest
    pub poor_directions: usize,
    /// the Hessian was positive definite (a local minimum with every direction curved)
    pub positive_definite: bool,
}

/// Hessian of the sampler's target (negative log posterior, Jacobian included) at x by central differences of the
/// exact gradient; steps of 1e-4 on each scale (one-sided at a bound).
pub fn hessian(p: &Problem, x: &[f64]) -> Result<Vec<f64>, String> {
    let d = x.len();
    let (lb, ub) = p.bounds();
    let grad = |y: &[f64]| -> Result<Vec<f64>, String> {
        let e = p.evaluate(y, true, false)?;
        // minus the Jacobian term's derivative: d/dx of -log J (log10 and log scales only, linear priors only)
        let h = 1e-6;
        let mut g = e.grad;
        for i in 0..d {
            let (mut a, mut b) = (y.to_vec(), y.to_vec());
            a[i] += h;
            b[i] -= h;
            g[i] -= (p.sampling_log_jacobian(&a) - p.sampling_log_jacobian(&b)) / (2.0 * h);
        }
        Ok(g)
    };
    let mut hm = vec![0.0; d * d];
    for j in 0..d {
        let h = 1e-4;
        let (up, dn) = (x[j] + h <= ub[j], x[j] - h >= lb[j]);
        let (mut a, mut b) = (x.to_vec(), x.to_vec());
        let span = match (up, dn) {
            (true, true) => { a[j] += h; b[j] -= h; 2.0 * h }
            (true, false) => { a[j] += h; h }
            (false, true) => { b[j] -= h; h }
            (false, false) => return Err(format!("parameter {j}: its bounds are closer than the difference step")),
        };
        let (ga, gb) = (grad(&a)?, grad(&b)?);
        for i in 0..d { hm[i * d + j] = (ga[i] - gb[i]) / span; }
    }
    for i in 0..d {
        for j in 0..i {
            let s = 0.5 * (hm[i * d + j] + hm[j * d + i]);
            hm[i * d + j] = s;
            hm[j * d + i] = s;
        }
    }
    if hm.iter().any(|v| !v.is_finite()) { return Err("the Hessian is not finite at this point".into()); }
    Ok(hm)
}

/// The Laplace approximation at x (usually the optimum of a fit).
pub fn laplace(p: &Problem, x: &[f64]) -> Result<Laplace, String> {
    let d = p.n_free();
    if x.len() != d { return Err(format!("expected {d} parameter values, got {}", x.len())); }
    let (lb, ub) = p.bounds();
    let hm = hessian(p, x)?;
    let e = SymmetricEigen::new(DMatrix::from_row_slice(d, d, &hm));
    let top = e.eigenvalues.iter().fold(0.0f64, |m, v| m.max(*v));
    if !(top > 0.0) { return Err("the objective is not curved upward in any direction here (not a minimum)".into()); }
    let floor = REL_FLOOR * top;
    let positive_definite = e.eigenvalues.iter().all(|&v| v > 0.0);
    let poor: Vec<bool> = e.eigenvalues.iter().map(|&v| !(v > floor)).collect();
    let inv = DMatrix::from_diagonal(&e.eigenvalues.map(|v| 1.0 / v.max(floor)));
    let mut cov = &e.eigenvectors * inv * e.eigenvectors.transpose();
    // cap each variance at the square of its bound range (keeping correlations): a flat direction then spans the
    // box instead of infinity
    let mut capped = vec![false; d];
    let scale: Vec<f64> = (0..d).map(|i| {
        let cap = (ub[i] - lb[i]).powi(2);
        if cov[(i, i)] > cap { capped[i] = true; (cap / cov[(i, i)]).sqrt() } else { 1.0 }
    }).collect();
    for i in 0..d { for j in 0..d { cov[(i, j)] *= scale[i] * scale[j]; } }
    // a parameter loads on a poor direction when that eigenvector has a weight above 0.1 on it
    let determined = (0..d).map(|i| !capped[i] && !(0..d).any(|k| poor[k] && e.eigenvectors[(i, k)].abs() > 0.1)).collect();
    let cov: Vec<f64> = (0..d).flat_map(|i| (0..d).map(move |j| (i, j))).map(|(i, j)| cov[(i, j)]).collect();
    let sd = (0..d).map(|i| cov[i * d + i].sqrt()).collect();
    Ok(Laplace { ids: p.free_ids(), x: x.to_vec(), hessian: hm, cov, sd, determined, poor_directions: poor.iter().filter(|&&b| b).count(), positive_definite })
}
