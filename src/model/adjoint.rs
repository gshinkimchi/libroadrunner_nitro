//! Adjoint sensitivities (docs/adjoint-design.md, step 1): the gradient of a sum of terms g_k(x(t_k)) over output
//! times by one backward integration of the linear adjoint system instead of one forward sensitivity per parameter.
//!
//! Forward: `simulate` with `w.traj` set stores the BDF interpolant of every accepted step (the same polynomial the
//! outputs come from), so x(t) is known everywhere. Backward: lambda solves d lambda / dt = -J^T lambda from the last
//! output time to the first, jumping by the seed (dg_k/dx)^T at each output time; with s = -t this is
//! d lambda / ds = J(x(-s))^T lambda, integrated forward in s by Rodas4 (a one-step method: the jumps restart it at no
//! cost). Its Newton matrix is the factorization of fac I - J the forward solvers use, solved transposed. The
//! parameter part, integral of lambda^T df/dp dt, is a quadrature over each backward step (3-point Gauss-Legendre on
//! Rodas4's dense output): lambda^T df/dp_q = (N^T lambda) . dv/dp_q, with dv/dp from the sensitivity tape.
//!
//! Only for models without events, switches in rate laws, time breakpoints, delays, algebraic rules or random
//! draws (`adjoint_supported`); problems with any of them use forward sensitivities.
use super::*;
use super::integrate::{A, C, CT, D, GAM, H};
use super::linalg::sparse_solve_t;

/// The forward run's BDF steps: for step i its end time t[i], size h[i], order k[i] and differences
/// d[off[i]..off[i] + (k[i] + 1) nx], as `bdf_interp` reads them.
#[derive(Default)]
pub struct Traj {
    t: Vec<f64>, h: Vec<f64>, k: Vec<usize>, off: Vec<usize>, d: Vec<f64>,
    /// a step not from BDF was taken (Rodas4 fallback): no interpolant for it
    pub broken: bool,
}

impl Traj {
    pub fn clear(&mut self) {
        self.t.clear(); self.h.clear(); self.k.clear(); self.off.clear(); self.d.clear();
        self.broken = false;
    }
    pub(super) fn push(&mut self, t: f64, h: f64, k: usize, d: &[f64]) {
        self.t.push(t); self.h.push(h); self.k.push(k); self.off.push(self.d.len());
        self.d.extend_from_slice(d);
    }
    /// x(te) into out, from the step whose interval holds te (the first or last step outside the run's span).
    fn interp(&self, nx: usize, te: f64, out: &mut [f64]) {
        let n = self.t.len();
        let i = self.t.partition_point(|&x| x < te).min(n - 1);
        let (tb, hb, kb) = (self.t[i], self.h[i], self.k[i]);
        let d = &self.d[self.off[i]..];
        out.copy_from_slice(&d[..nx]);
        let mut p = 1.0;
        for j in 0..kb {
            p *= (te - (tb - hb * j as f64)) / (hb * (j + 1) as f64);
            for (o, &x) in out.iter_mut().zip(&d[(j + 1) * nx..(j + 2) * nx]) { *o += x * p; }
        }
    }
}

/// Gauss-Legendre, 3 points on [0, 1]: (node, weight).
const GL3: [(f64, f64); 3] = [(0.11270166537925831, 5.0 / 18.0), (0.5, 8.0 / 18.0), (0.8872983346207417, 5.0 / 18.0)];

impl Model {
    /// Adjoint gradients can be computed for this model (see the module notes).
    pub fn adjoint_supported(&self) -> bool { self.adjoint_unsupported().is_none() }

    /// Why adjoint gradients cannot be computed for this model, if they cannot.
    pub fn adjoint_unsupported(&self) -> Option<&'static str> {
        if self.has_events() { Some("events") }
        else if !self.comps.is_empty() { Some("switches (piecewise or comparisons) in rate laws") }
        else if !self.tbreak.is_empty() { Some("time breakpoints in rate laws") }
        else if !self.dly.is_empty() { Some("delays") }
        else if self.alg.contains(&true) { Some("algebraic rules") }
        else if self.draws { Some("random draws") }
        else { None }
    }

    /// out = J^T lam at the Jacobian entries ev.
    fn jac_t_mul(&self, ev: &[f64], lam: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        out.fill(0.0);
        for &(d, e, c) in &self.jfull { out[d as usize % nx] += c * ev[e as usize] * lam[d as usize / nx]; }
    }

    /// u = N^T lam per rate (lam^T f = u . v).
    fn rhs_t(&self, lam: &[f64], u: &mut [f64]) {
        u.fill(0.0);
        for &(i, j, c) in &self.nz { u[j as usize] += c * lam[i as usize]; }
    }

    /// The backward pass after a forward `simulate` over `times` with `w.traj` set (taken from w here, and put
    /// back). `seeds`: (dg_k/dx) at each output time, len(times) x nx. On success lam0 holds lambda at times[0]
    /// (after its own seed) and quad[q] += integral over [times[0], times[last]] of lambda^T df/dp_{ks[q]} dt, so that
    /// dG/dtheta = sum_q quad[q] dp_q/dtheta + lam0 . dx0/dtheta + the direct terms. The parameters are those
    /// loaded in w.
    #[allow(clippy::too_many_arguments)]
    pub fn adjoint_backward(&self, w: &mut Work, setup: &SensSetup, times: &[f64], seeds: &[f64], rtol: f64,
                            lam0: &mut [f64], quad: &mut [f64]) -> bool {
        let Some(traj) = w.traj.take() else { return false };
        // the backward run at the forward run's rtol: tighter (x 0.1) halved Bachmann's largest error, at twice the
        // time, and left Lang's (3.8e-5, from the forward solution both methods share) unchanged; x 0.01 failed there
        let ok = !traj.broken && !traj.t.is_empty() && self.backward(w, &traj, setup, times, seeds, rtol, lam0, quad);
        w.traj = Some(traj);
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn backward(&self, w: &mut Work, traj: &Traj, setup: &SensSetup, times: &[f64], seeds: &[f64], rtol: f64,
                lam0: &mut [f64], quad: &mut [f64]) -> bool {
        let (nx, np, nv) = (self.nx, self.pnames.len(), self.nv);
        let nt = times.len();
        let z = |n: usize| vec![0.0; n];
        let (mut lam, mut x, mut f0, mut fx, mut dy, mut yn, mut sol, mut u) = (z(nx), z(nx), z(nx), z(nx), z(nx), z(nx), z(nx), z(nv));
        let mut k: [Vec<f64>; 6] = std::array::from_fn(|_| z(nx));
        let mut pt = setup.tape.regs();
        setup.tape.prep(&mut pt);
        pt[nx..nx + np].copy_from_slice(&w.rr[nx..nx + np]);
        // the absolute tolerance of lambda: rtol times the largest seed (lambda has the objective's scale, not the
        // states'). Measured on Bachmann_MSB2011 (one gradient, one core): 1e-3 rtol x seed rejected 39% of the
        // steps and took 2.7 s; 1x 3% and 0.6 s, gradient within 7.5e-8 of the forward one; 10x and 100x saved
        // little more (0.54, 0.53 s) at 3e-7 and 6e-6
        let smax = seeds.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let atl = rtol * smax.max(f64::MIN_POSITIVE);
        let Work { rf, v, ev, jf, pivf, lo, up, hist, .. } = w;
        // F(s, l) = J(x(-s), -s)^T l into out (ev: the Jacobian entries there)
        macro_rules! feval {
            ($s:expr, $l:expr, $out:expr) => {{
                let s_: f64 = $s;
                traj.interp(nx, -s_, &mut x);
                self.full_at_solver(hist, rf, v, ev, &x, -s_);
                self.jac_t_mul(ev, $l, $out);
            }};
        }
        let mut h = 0.0f64;
        for q in (0..nt).rev() {
            for (l, &sd) in lam.iter_mut().zip(&seeds[q * nx..(q + 1) * nx]) { *l += sd; }
            if q == 0 { break; }
            let (ta, tb) = (times[q - 1], times[q]);
            if !(tb > ta) { continue; }
            let (mut s, s1) = (-tb, -ta);
            if !(h > 0.0) || h > s1 - s { h = (1e-3 * (s1 - s)).max(1e-12 * s1.abs().max(1.0)); }
            let mut steps = 0usize;
            while s < s1 {
                steps += 1;
                if steps > MAX_STEPS { return false; }
                // never across a forward step's start: inside one step x(t) is one polynomial, smooth; across its
                // ends only continuous, and the error estimate would reject step after step at the kink
                let tcur = -s;
                let i = traj.t.partition_point(|&x| x < tcur);
                let fwd_start = if i > 0 { traj.t[i - 1] } else { f64::NEG_INFINITY };
                let send = if fwd_start < tcur && -fwd_start < s1 { -fwd_start } else { s1 };
                let clipped = s + h >= send;
                let hh = if clipped { send - s } else { h };
                // F and its time derivative at the step start; the Newton matrix fac I - J^T from J there
                feval!(s, &lam, &mut f0);
                let fac = 1.0 / (hh * GAM);
                if !self.factor(ev, fac, jf, pivf, lo, up) { h *= 0.25; continue; }
                // dF/ds by a difference whose step does not shrink with h (a rejected step would otherwise make it
                // rounding noise, and the noise more rejections). Rodas4 needs it: without it Bachmann's backward
                // runs took 20 times the steps
                let eps = 1e-6 * s.abs().max(1.0);
                feval!(s + eps, &lam, &mut fx);
                for (a, &b) in fx.iter_mut().zip(&f0) { *a = (*a - b) / eps; }
                for i in 0..nx { k[0][i] = f0[i] + hh * D[0] * fx[i]; }
                sparse_solve_t(pivf, lo, up, &mut k[0]);
                let mut ok = k[0].iter().all(|v| v.is_finite());
                for st in 1..6 {
                    if !ok { break; }
                    yn.copy_from_slice(&lam);
                    for j in 0..st { let a = A[st - 1][j]; for (o, &v) in yn.iter_mut().zip(&k[j]) { *o += a * v; } }
                    feval!(s + CT[st] * hh, &yn, &mut dy);
                    let (head, tail) = k.split_at_mut(st);
                    let ks = &mut tail[0];
                    let hd = hh * D[st];
                    for ((o, &a), &b) in ks.iter_mut().zip(&dy).zip(&fx) { *o = a + hd * b; }
                    for j in 0..st { let c = C[st - 1][j] / hh; for (o, &v) in ks.iter_mut().zip(&head[j]) { *o += c * v; } }
                    sparse_solve_t(pivf, lo, up, ks);
                    ok = ks.iter().all(|v| v.is_finite());
                }
                let mut err = f64::INFINITY;
                if ok {
                    let mut e2 = 0.0;
                    for i in 0..nx {
                        sol[i] = yn[i] + k[5][i];
                        let sc = atl + rtol * lam[i].abs().max(sol[i].abs());
                        e2 += (k[5][i] / sc).powi(2);
                    }
                    err = (e2 / nx.max(1) as f64).sqrt();
                }
                if !(err <= 1.0) {
                    h = hh * if ok { (0.9 * err.powf(-0.25)).clamp(0.2, 1.0) } else { 0.25 };
                    if h < 1e-14 * s.abs().max(1.0) { return false; }
                    continue;
                }
                // the step's quadrature, on the dense output lambda(th) = (1-th) l0 + th (l1 + (1-th) (d1 + th d2))
                for &(th, wq) in &GL3 {
                    for i in 0..nx {
                        let d1: f64 = (0..5).map(|j| H[0][j] * k[j][i]).sum();
                        let d2: f64 = (0..5).map(|j| H[1][j] * k[j][i]).sum();
                        yn[i] = (1.0 - th) * lam[i] + th * (sol[i] + (1.0 - th) * (d1 + th * d2));
                    }
                    let tq = -(s + th * hh);
                    traj.interp(nx, tq, &mut x);
                    self.rhs_t(&yn, &mut u);
                    pt[..nx].copy_from_slice(&x);
                    pt[nx + np] = tq;
                    setup.tape.run(&mut pt);
                    for (m, &(j, qq)) in setup.at.iter().enumerate() {
                        quad[qq as usize] += wq * hh * u[j as usize] * pt[setup.tape.outs[m] as usize];
                    }
                }
                lam.copy_from_slice(&sol);
                s = if clipped { send } else { s + hh };
                let hn = hh * (0.9 * err.max(1e-10).powf(-0.25)).clamp(0.2, 6.0);
                if !(clipped && hn > hh) { h = hn; }
            }
        }
        lam0.copy_from_slice(&lam);
        true
    }
}
