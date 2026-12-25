//! Integrators: Rodas4 (one-step Rosenbrock, dense output) and variable-order BDF (NDF, CVODE-style
//! Newton and step control).
use super::*;

pub(super) const BDF_MAX: usize = 5;
// NDF coefficients (kappa = [0, -0.185, -1/9, -0.0823, -0.0415, 0]): gamma_k = sum_{j<=k} 1/j,
// alpha_k = (1 - kappa_k) gamma_k, error constant kappa_k gamma_k + 1/(k+1)
pub(super) const BDF_GAMMA: [f64; 6] = [0.0, 1.0, 1.5, 1.8333333333333333, 2.0833333333333335, 2.283333333333333];
pub(super) const BDF_ALPHA: [f64; 6] = [0.0, 1.185, 1.6666666666666667, 1.9842166666666667, 2.1697916666666672, 2.283333333333333];
pub(super) const BDF_ERR: [f64; 6] = [1.0, 0.315, 0.16666666666666666, 0.09911666666666669, 0.11354166666666667, 0.16666666666666666];

/// R(order, factor) of scipy's BDF: re-interpolates differences to step size h * factor.
fn bdf_r(order: usize, factor: f64) -> [[f64; 6]; 6] {
    let mut r = [[0.0; 6]; 6];
    for j in 0..=order { r[0][j] = 1.0; }
    for i in 1..=order {
        for j in 0..=order {
            let m = if j == 0 { 0.0 } else { (i as f64 - 1.0 - factor * j as f64) / i as f64 };
            r[i][j] = r[i - 1][j] * m;
        }
    }
    r
}

/// D[:order+1] <- (R U)^T D[:order+1] for a step size change by `factor`.
pub(super) fn bdf_change(d: &mut [f64], tmp: &mut [f64], nx: usize, order: usize, factor: f64) {
    let (r, u) = (bdf_r(order, factor), bdf_r(order, 1.0));
    let n = order + 1;
    let mut ru = [[0.0; 6]; 6];
    for i in 0..n { for j in 0..n { ru[i][j] = (0..n).map(|k| r[i][k] * u[k][j]).sum(); } }
    for c in 0..nx {
        for j in 0..n { tmp[j] = (0..n).map(|i| ru[i][j] * d[i * nx + c]).sum(); }
        for j in 0..n { d[j * nx + c] = tmp[j]; }
    }
}

#[inline]
pub(super) fn rms(n: usize, f: impl Fn(usize) -> f64) -> f64 { ((0..n).map(|i| f(i).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt() }

/// simulate uses BDF below this relative tolerance, Rodas4 otherwise. BDF is 1.0-4.8x faster from
/// rtol 1e-5 down (roadrunner's default is 1e-6) with roadrunner-level error; Rodas4 wins on small
/// or event-heavy models at looser tolerances.
pub(crate) const BDF_BELOW_RTOL: f64 = 2e-5;
// Rodas4 (Hairer & Wanner), transformed coefficients.
pub(super) const GAM: f64 = 0.25;
pub(super) const A: [[f64; 5]; 5] = [
    [1.544, 0.0, 0.0, 0.0, 0.0],
    [0.9466785280815826, 0.2557011698983284, 0.0, 0.0, 0.0],
    [3.314825187068521, 2.896124015972201, 0.9986419139977817, 0.0, 0.0],
    [1.221224509226641, 6.019134481288629, 12.53708332932087, -0.6878860361058950, 0.0],
    [1.221224509226641, 6.019134481288629, 12.53708332932087, -0.6878860361058950, 1.0],
];
pub(super) const C: [[f64; 5]; 5] = [
    [-5.6688, 0.0, 0.0, 0.0, 0.0],
    [-2.430093356833875, -0.2063599157091915, 0.0, 0.0, 0.0],
    [-0.1073529058151375, -9.594562251023355, -20.47028614809616, 0.0, 0.0],
    [7.496443313967647, -10.24680431464352, -33.99990352819905, 11.70890893206160, 0.0],
    [8.083246795921522, -7.981132988064893, -31.52159432874371, 16.31930543123136, -6.058818238834054],
];
pub(super) const CT: [f64; 6] = [0.0, 0.386, 0.21, 0.63, 1.0, 1.0];
pub(super) const D: [f64; 6] = [0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0];
// Rodas4 dense output: y(t + th h) = (1-th) y0 + th (y1 + (1-th) (d1 + th d2)), d = H k[0..5].
pub(super) const H: [[f64; 5]; 2] = [
    [10.12623508344586, -7.487995877610167, -34.80091861555747, -7.992771707568823, 1.025137723295662],
    [-0.6762803392801253, 6.087714651680015, 16.43084320892478, 24.76722511418386, -6.594389125716872],
];
pub(super) const MAX_STEPS: usize = 200_000;

impl Model {
    // ------------------------------------------------------------ Rodas4 integrator

    /// Integrate w.s from t0 to t1 (full system). `h` carries the step size between calls (0 = pick).
    pub fn integrate(&self, w: &mut Work, t0: f64, t1: f64, h: &mut f64, rtol: f64, atol: f64) -> bool {
        let mut t = t0;
        for _ in 0..MAX_STEPS {
            if t >= t1 { return true; }
            match self.step(w, t, t1, h, rtol, atol) { Some(tn) => t = tn, None => return false }
        }
        false
    }

    /// One accepted step from (t, w.s) towards t1 (never past it). Keeps the start state in w.y0 and
    /// the stages in w.k for dense output. Returns the new time.
    pub(super) fn step(&self, w: &mut Work, t: f64, t1: f64, h: &mut f64, rtol: f64, atol: f64) -> Option<f64> {
        let nx = self.nx;
        let nj = self.jac.len();
        let Work { rr, rf, v, ev, s: y, yn, dy, fx, dslopes, f0, k, jf, pivf, y0, lo, up, atol_scale: asc, stats: w_stats, hist, ctl, traj, .. } = w;
        if !(*h > 0.0) { *h = if ctl.h0 > 0.0 { ctl.h0 } else { (1e-6 * (t1 - t).abs()).max(1e-12) }; }
        *h = ctl.lim(*h);
        self.full_at_solver(hist, rf, v, ev, y, t);
        self.rhs(v, f0);
        if !self.dt.is_empty() || !self.ddly.is_empty() { fx.fill(0.0); } // stays 0 otherwise
        if !self.dt.is_empty() {
            for &(i, j, c) in &self.nz {
                if let Some(p) = self.dt.iter().position(|&r| r == j) { fx[i as usize] += c * ev[nj + p]; }
            }
        }
        if !self.ddly.is_empty() { // delayed values move with time too
            self.delay_slopes(hist, rf, y, t, dslopes);
            let nt = nj + self.dt.len();
            for &(i, j, c) in &self.nz {
                for (p, &(r, q)) in self.ddly.iter().enumerate() {
                    if r == j { fx[i as usize] += c * ev[nt + p] * dslopes[q as usize]; }
                }
            }
        }
        let mut rejected = false;
        for _ in 0..50 {
            let clipped = t + *h >= t1;
            let hh = if clipped { t1 - t } else { *h };
            if hh <= 1e-14 * t.abs().max(1.0) && !clipped { return None; }
            let fac = 1.0 / (hh * GAM);
            // sparse LU on the precomputed fill pattern; dense partial pivoting within blocks if a pivot is weak
            self.sp.load(jf, &self.jfull, ev, fac);
            if self.sp.factor(jf, lo, up) {
                for (i, p) in pivf.iter_mut().enumerate() { *p = i; }
            } else {
                jf.fill(0.0);
                for &(d, e, c) in &self.jfull { jf[d as usize] -= c * ev[e as usize]; }
                for i in 0..nx { jf[i * nx + i] += fac; }
                if !lu_btf(jf, nx, pivf, lo, up) { *h = hh * ctl.shrink(hh, 0.25)?; rejected = true; w_stats[2] += 1; continue; }
            }
            // stage 1
            for i in 0..nx { k[0][i] = f0[i] + hh * D[0] * fx[i]; }
            sparse_solve(pivf, lo, up, &mut k[0]);
            // stages 2..6
            let mut ok = true;
            for st in 1..6 {
                yn.copy_from_slice(y);
                for j in 0..st {
                    let a = A[st - 1][j];
                    for (o, &x) in yn.iter_mut().zip(&k[j]) { *o += a * x; }
                }
                self.rates_at(hist, rr, v, yn, t + CT[st] * hh);
                self.rhs(v, dy);
                let (head, tail) = k.split_at_mut(st);
                let ks = &mut tail[0];
                let hd = hh * D[st];
                for ((o, &a), &b) in ks.iter_mut().zip(dy.iter()).zip(fx.iter()) { *o = a + hd * b; }
                for j in 0..st {
                    let c = C[st - 1][j] / hh;
                    for (o, &x) in ks.iter_mut().zip(&head[j]) { *o += c * x; }
                }
                sparse_solve(pivf, lo, up, ks);
                if !ks.iter().all(|x| x.is_finite()) { ok = false; break; }
            }
            let mut err = 0.0;
            if ok {
                for i in 0..nx {
                    let sol = yn[i] + k[5][i]; // yn is the stage-6 point (embedded solution)
                    let sc = atol * asc[i] + rtol * y[i].abs().max(sol.abs());
                    err += (k[5][i] / sc).powi(2);
                    dy[i] = sol;
                }
                err = (err / nx.max(1) as f64).sqrt();
            }
            if ok && err <= 1.0 {
                if let Some(tr) = traj.as_deref_mut() { tr.broken = true; } // no BDF interpolant for the adjoint
                y0.copy_from_slice(y);
                y.copy_from_slice(dy);
                w_stats[1] += 1;
                let mut hn = hh * (0.9 * err.powf(-0.25)).clamp(0.2, 6.0);
                if rejected { hn = hn.min(hh); }
                if !(clipped && hn > hh) { *h = ctl.lim(hn); }
                return Some(if clipped { t1 } else { t + hh });
            }
            *h = hh * ctl.shrink(hh, if ok { (0.9 * err.powf(-0.25)).clamp(0.2, 1.0) } else { 0.25 })?;
            rejected = true;
            w_stats[2] += 1;
        }
        None
    }

    // ------------------------------------------------------------ BDF integrator

    /// LU of fac*I - J (J given by its jacobian entries `jev`) into jf/pivf/lo/up.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn factor(&self, jev: &[f64], fac: f64, jf: &mut [f64], pivf: &mut [usize],
              lo: &mut Vec<(u32, u32, f64)>, up: &mut Vec<(u32, u32, f64)>) -> bool {
        let nx = self.nx;
        self.sp.load(jf, &self.jfull, jev, fac);
        if self.sp.factor(jf, lo, up) {
            for (i, p) in pivf.iter_mut().enumerate() { *p = i; }
            return true;
        }
        jf.fill(0.0);
        for &(d, e, c) in &self.jfull { jf[d as usize] -= c * jev[e as usize]; }
        for i in 0..nx { jf[i * nx + i] += fac; }
        lu_btf(jf, nx, pivf, lo, up)
    }

    /// One accepted BDF step from (t, w.s) towards t1 (never past it): variable-order (1-5) NDF in
    /// scipy's difference form (after Shampine & Reichelt's ode15s) with CVODE's Newton and step
    /// control: convergence-rate test at 0.1 of the error test (max 3 iterations), Jacobian and LU
    /// reused (refactor when h/alpha moved > 30% or after 20 steps, fresh Jacobian after 50 steps
    /// or a convergence failure), step size changed only for a gain >= 1.5 with CVODE's error bias.
    /// Returns the new time.
    pub(super) fn bdf_step(&self, w: &mut Work, t: f64, t1: f64, rtol: f64, atol: f64) -> Option<f64> {
        let nx = self.nx;
        let np = self.pnames.len();
        let Work { rr, rf, v, ev, s: y, jf, pivf, lo, up, tmp, bdf: b, atol_scale: asc, stats: w_stats, hist, ctl, sens, traj, .. } = w;
        let max_order = if ctl.max_order > 0 { ctl.max_order.min(BDF_MAX) } else { BDF_MAX };
        let Bdf { d, order, h, t: bt, neq, lu: has_lu, lufac, crate_, jev, sc, nlu, jage, defer } = b;
        let [yp, psi, dd, yn, f, dy, wt] = sc; // wt: inverse error weights 1 / (atol * scale + rtol |y|)
        tmp.resize(BDF_MAX + 3, 0.0);
        let newton_tol = 10.0 * f64::EPSILON / rtol;
        if *order == 0 { // (re)start: order 1, Hairer's initial step, fresh Jacobian
            self.rates_at(hist, rr, v, y, t);
            self.rhs(v, f);
            for i in 0..nx { wt[i] = 1.0 / (atol * asc[i] + rtol * y[i].abs()); }
            let (d0, d1) = (rms(nx, |i| y[i] * wt[i]), rms(nx, |i| f[i] * wt[i]));
            let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 }.min(t1 - t);
            for i in 0..nx { yn[i] = y[i] + h0 * f[i]; }
            self.rates_at(hist, rr, v, yn, t + h0);
            self.rhs(v, dy);
            let d2 = rms(nx, |i| (dy[i] - f[i]) * wt[i]) / h0;
            let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { (h0 * 1e-3).max(1e-6) } else { (0.01 / d1.max(d2)).sqrt() };
            *h = ctl.lim(if ctl.h0 > 0.0 { ctl.h0 } else { (100.0 * h0).min(h1) }).min(t1 - t);
            d.fill(0.0);
            d[..nx].copy_from_slice(y);
            for i in 0..nx { d[nx + i] = f[i] * *h; }
            *order = 1;
            *neq = 0;
            *has_lu = false;
            *crate_ = 1.0;
            *jage = 0;
            *defer = false;
            self.full_at_solver(hist, rf, v, ev, y, t);
            jev.copy_from_slice(ev);
            if let Some(st) = sens.as_deref_mut() { self.sens_restart(st, ev, &rr[nx..nx + np], y, t, *h); }
        }
        // step size change by `fac`: re-interpolate the differences; the last correction (used only
        // for the order k+1 error estimate) scales as h^(k+1)
        let rescale = |d: &mut [f64], tmp: &mut [f64], k: usize, fac: f64| {
            bdf_change(d, tmp, nx, k, fac);
            let s = fac.powi(k as i32 + 1);
            for x in &mut d[(k + 1) * nx..(k + 2) * nx] { *x *= s; }
        };
        let min_step = 10.0 * f64::EPSILON * t.abs().max(f64::MIN_POSITIVE);
        for ((w, &x), &a) in wt.iter_mut().zip(y.iter()).zip(asc.iter()) { *w = 1.0 / (atol * a + rtol * x.abs()); } // per step, as CVODE
        let (mut fresh_jac, mut nef) = (false, 0);
        let (ynew_t, err_norm) = loop {
            if *h < min_step { return None; }
            let mut tn = t + *h;
            if tn >= t1 {
                tn = t1;
                let fac = (t1 - t) / *h;
                rescale(d, tmp, *order, fac);
                if let Some(st) = sens.as_deref_mut() { st.rescale(nx, *order, fac); }
                *h = t1 - t;
            }
            let k = *order;
            yp.copy_from_slice(&d[..nx]);
            psi.fill(0.0);
            for j in 1..=k {
                let g = BDF_GAMMA[j] / BDF_ALPHA[k];
                for ((y, p), &x) in yp.iter_mut().zip(psi.iter_mut()).zip(&d[j * nx..(j + 1) * nx]) { *y += x; *p += x * g; }
            }
            let c = *h / BDF_ALPHA[k];
            let converged = loop {
                if !*has_lu || (c * *lufac - 1.0).abs() > 0.3 || *nlu >= 20 {
                    if *jage >= 50 && !fresh_jac {
                        self.full_at_solver(hist, rf, v, ev, yp, tn);
                        jev.copy_from_slice(ev);
                        *jage = 0;
                        fresh_jac = true;
                    }
                    *lufac = 1.0 / c;
                    *crate_ = 1.0;
                    *nlu = 0;
                    if !self.factor(jev, *lufac, jf, pivf, lo, up) { break false; }
                    *has_lu = true;
                }
                // Newton on (I - c J) dy = c f - psi - d with the LU of I - c' J: CVODE scales the
                // solution by 2 / (1 + c / c') and tests convergence with the rate estimate kept
                // across steps against 0.1 of the error test
                let gs = 2.0 / (1.0 + c * *lufac);
                yn.copy_from_slice(yp);
                dd.fill(0.0);
                let ntol = newton_tol.max(0.1 / BDF_ERR[k]);
                let (mut old, mut conv) = (0.0, false);
                for kk in 0..3 {
                    self.rates_at(hist, rr, v, yn, tn);
                    self.rhs(v, f);
                    if !f.iter().all(|x| x.is_finite()) { break; }
                    for (((o, &x), &p), &e) in dy.iter_mut().zip(f.iter()).zip(psi.iter()).zip(dd.iter()) { *o = (c * x - p - e) * *lufac; }
                    sparse_solve(pivf, lo, up, dy);
                    if gs != 1.0 { for x in dy.iter_mut() { *x *= gs; } }
                    let dn = rms(nx, |i| dy[i] * wt[i]);
                    if kk > 0 {
                        *crate_ = (0.3 * *crate_).max(dn / old);
                        if dn > 2.0 * old { break; }
                    }
                    for ((y, e), &x) in yn.iter_mut().zip(dd.iter_mut()).zip(dy.iter()) { *y += x; *e += x; }
                    if dn * crate_.min(1.0) <= ntol { conv = true; break; }
                    old = dn;
                }
                if conv || fresh_jac { break conv; }
                self.full_at_solver(hist, rf, v, ev, yp, tn); // stale Jacobian: refresh once, then retry
                jev.copy_from_slice(ev);
                *jage = 0;
                *has_lu = false;
                fresh_jac = true;
            };
            if !converged {
                w_stats[2] += 1;
                let fac = ctl.shrink(*h, 0.25)?;
                *h *= fac;
                rescale(d, tmp, *order, fac);
                if let Some(st) = sens.as_deref_mut() { st.rescale(nx, *order, fac); }
                *neq = 0;
                continue;
            }
            let mut en = rms(nx, |i| BDF_ERR[k] * dd[i] * wt[i]);
            let (ey, mut es) = (en, 0.0);
            // sensitivities: the same step for every direction, with the Jacobian at the new point; they take part in
            // the error test (SensState::errcon)
            if let Some(st) = sens.as_deref_mut().filter(|_| en <= 1.0) {
                self.full_at_solver(hist, rf, v, ev, yn, tn);
                match self.sens_solve(st, ev, &rr[nx..nx + np], yn, tn, c, k, rtol, atol, asc) {
                    Some(e) => { en = en.max(e); es = e }
                    None => st.failed = true,
                }
            }
            if en > 1.0 { // CVODE: h ratio from the error with bias 6, in [0.1, 0.2 after 2 failures]
                w_stats[2] += 1;
                nef += 1;
                *defer = true;
                let mut fac = if nef > 3 { 0.1 } else { (1.0 / ((6.0 * en).powf(1.0 / (k as f64 + 1.0)) + 1e-6)).max(0.1) };
                if nef >= 2 { fac = fac.min(0.2); }
                if nef > 3 && k > 1 { *order = k - 1; }
                let fac = ctl.shrink(*h, fac)?;
                *h *= fac;
                rescale(d, tmp, *order, fac);
                if let Some(st) = sens.as_deref_mut() { st.rescale(nx, *order, fac); }
                *neq = 0;
                continue;
            }
            // for the next step size, with its bias of 6: the guard on the sensitivities (no errcon) without a bias, so
            // that it shortens no step that would pass
            break (tn, ey.max(es * sens.as_deref().map_or(0.0, |st| st.bias())));
        };
        let k = *order;
        w_stats[0] += 1;
        y.copy_from_slice(yn);
        *bt = ynew_t;
        *neq += 1;
        *nlu += 1;
        *jage += 1;
        let (a, b) = d.split_at_mut((k + 2) * nx);
        for ((p2, p1), &c) in b[..nx].iter_mut().zip(&mut a[(k + 1) * nx..]).zip(dd.iter()) { *p2 = c - *p1; *p1 = c; }
        for j in (0..=k).rev() {
            let (a, b) = d.split_at_mut((j + 1) * nx);
            for (x, &y) in a[j * nx..].iter_mut().zip(&b[..nx]) { *x += y; }
        }
        // adjoint: the accepted step's interpolant (the polynomial outputs come from), for the backward pass
        if let Some(tr) = traj.as_deref_mut() { tr.push(ynew_t, *h, k, &d[..(k + 1) * nx]); }
        if let Some(st) = sens.as_deref_mut() { st.accept(nx, k); }
        if std::mem::replace(defer, false) { return Some(ynew_t); } // no growth right after an error failure
        // CVODE's step/order choice: h ratios at orders k-1, k, k+1 with error biases 6, 6, 10
        let eta = |e: f64, q: usize, bias: f64| 1.0 / ((bias * e).powf(1.0 / q as f64) + 1e-6);
        let (mut fac, mut nk) = (eta(err_norm, k + 1, 6.0), k);
        if *neq >= k + 1 {
            // the error of difference j, the sensitivities' included
            let err = |j: usize, e: f64| rms(nx, |i| e * d[j * nx + i] * wt[i]).max(sens.as_deref().map_or(0.0, |st| st.bias() * st.err(nx, j, e)));
            let em = if k > 1 { eta(err(k, BDF_ERR[k - 1]), k, 6.0) } else { 0.0 };
            let ep = if k < max_order { eta(err(k + 2, BDF_ERR[k + 1]), k + 2, 10.0) } else { 0.0 };
            if em > fac && em >= ep { (fac, nk) = (em, k - 1) } else if ep > fac { (fac, nk) = (ep, k + 1) }
        }
        if fac < 1.5 { return Some(ynew_t); } // small gain: keep h and order (and the LU)
        fac = ctl.lim(*h * fac.min(10.0)) / *h;
        if nk != k { *order = nk; *neq = 0; }
        *h *= fac;
        rescale(d, tmp, *order, fac);
        if let Some(st) = sens.as_deref_mut() { st.rescale(nx, *order, fac); }
        Some(ynew_t)
    }

    /// BDF interpolant of the last step at time te into w.yn.
    pub(super) fn bdf_interp(&self, w: &mut Work, te: f64) {
        let nx = self.nx;
        let Work { yn, bdf: b, .. } = w;
        yn.copy_from_slice(&b.d[..nx]);
        let mut p = 1.0;
        for j in 0..b.order {
            p *= (te - (b.t - b.h * j as f64)) / (b.h * (j + 1) as f64);
            for i in 0..nx { yn[i] += b.d[(j + 1) * nx + i] * p; }
        }
    }

    /// Dense-output coefficients of the last step.
    pub(super) fn dense_coef(&self, w: &mut Work) {
        let Work { k, d1, d2, .. } = w;
        for i in 0..self.nx {
            d1[i] = (0..5).map(|j| H[0][j] * k[j][i]).sum();
            d2[i] = (0..5).map(|j| H[1][j] * k[j][i]).sum();
        }
    }

    /// Last step's dense output at fraction th into w.yn (needs dense_coef).
    #[inline]
    pub(super) fn interp(&self, w: &mut Work, th: f64) {
        let Work { s: y1, y0, d1, d2, yn, .. } = w;
        for i in 0..self.nx { yn[i] = (1.0 - th) * y0[i] + th * (y1[i] + (1.0 - th) * (d1[i] + th * d2[i])); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn rodas_order() {
        // y' = -k y (1 + sin t)-free: decay with time-dependent rate law k*S*(1+time)
        let m = Model::new(s(&["S"]), vec![1.0], vec![1.0], s(&["R"]), s(&["k*S*(1+time)"]),
                           vec![-1.0], s(&["k"]), vec![1.0], Rules::default()).unwrap();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let mut h = 0.0;
        assert!(m.integrate(&mut w, 0.0, 2.0, &mut h, 1e-10, 1e-14));
        let exact = (-4.0f64).exp(); // y = exp(-(t + t^2/2))
        assert!((w.s[0] - exact).abs() < 1e-9 * exact.max(1e-3), "{} {}", w.s[0], exact);
    }

    /// x = sin(t), c = cos(t), z' = -k (z - input), the input a delayed value or the same function of time.
    fn driven(k: f64, input: &str, delays: &[(&str, &str, &str, &str)]) -> Model {
        let rate = [("x", "c".into()), ("c", "-x".into()), ("z", format!("-{k}*(z - ({input}))"))];
        let names: Vec<&str> = delays.iter().map(|d| d.0).collect();
        Model::new(s(&["x", "c", "z"]), vec![0.0, 1.0, 0.0], vec![1.0; 3], vec![], vec![], vec![], s(&names), vec![0.0; names.len()],
                   Rules { rate: rate.into_iter().map(|(n, f)| (n.to_string(), f)).collect(),
                           delays: delays.iter().map(|d| (d.0.into(), d.1.into(), d.2.into(), d.3.into())).collect(), ..Default::default() }).unwrap()
    }

    #[test]
    fn delays_keep_the_order() {
        // without the time derivative of the delayed values Rodas4 falls to order 2: hundreds of times the steps
        // (issue seen on examples/DelayModel.ant: 'integration failed' at tight tolerances, out of steps)
        let cases: [(&str, &str, Vec<(&str, &str, &str, &str)>); 3] = [
            ("d", "sin(time - 1)", vec![("d", "x", "1", "sin(time)")]),
            // the delayed expression and the delay time both depend on time
            ("d", "(time*0.9 - 1)*sin(time*0.9 - 1)", vec![("d", "x*time", "1 + 0.1*time", "sin(time)*time")]),
            // a delay time that uses another delayed value
            ("e", "sin(time - 1 - 0.1*sin(time - 1))", vec![("d", "x", "1", "sin(time)"), ("e", "x", "1 + 0.1*d", "sin(time)")]),
        ];
        for (input, explicit, delays) in &cases {
            for k in [1.0, 1000.0] {
                let run = |m: &Model| {
                    let (mut w, mut out) = (m.work(), [0.0; 2]);
                    m.load(&mut w, &[], &[]);
                    assert!(m.simulate(&mut w, &[0.0, 5.0], 1e-8, 1e-10, &[2], &mut out), "{explicit} k {k}");
                    (w.stats[1], out[1])
                };
                let (n, z) = run(&driven(k, input, delays));
                // the reference: the same input as a function of time, on the same method (nonstiff mode)
                let r = driven(k, explicit, &[]);
                let (mut w, mut h) = (r.work(), 0.0);
                r.load(&mut w, &[], &[]);
                assert!(r.integrate(&mut w, 0.0, 5.0, &mut h, 1e-8, 1e-10));
                let (n0, z0) = (w.stats[1], w.s[2]);
                println!("{explicit} k {k}: {n} steps, {n0} with explicit time; z {z} {z0}");
                assert!(n < 2 * n0, "{explicit} k {k}: {n} steps, {n0} with explicit time");
                assert!((z - z0).abs() < 1e-6, "{explicit} k {k}: {z} vs {z0}");
            }
        }
    }

    #[test]
    fn dense_output() {
        let m = decay(Rules::default());
        let mut w = m.work();
        for h0 in [0.2, 0.1] {
            m.load(&mut w, &[], &[]);
            let mut h = h0;
            assert_eq!(m.step(&mut w, 0.0, h0, &mut h, 1.0, 1.0), Some(h0));
            for i in 0..m.nx { w.d1[i] = (0..5).map(|j| H[0][j] * w.k[j][i]).sum(); w.d2[i] = (0..5).map(|j| H[1][j] * w.k[j][i]).sum(); }
            let th = 0.3;
            let y = (1.0 - th) * w.y0[0] + th * (w.s[0] + (1.0 - th) * (w.d1[0] + th * w.d2[0]));
            let ex = 10.0 * (-th * h0).exp();
            assert!((y - ex).abs() < 2e-5 * h0.powi(4) * 1e4, "h {h0}: {y} vs {ex}");
        }
    }
}
