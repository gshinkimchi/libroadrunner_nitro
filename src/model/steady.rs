//! Steady state: damped Newton on the conservation-reduced system, with integration towards the
//! steady state when Newton fails from the initial state.
use super::*;

/// Newton settings (crate::rr maps the steady-state solver registry onto these).
#[derive(Debug, Clone)]
pub struct NewtonOpts {
    pub max_iter: usize,
    /// converged when the full step is <= rtol * |x| (and the rates of change small; see `Model::newton`)
    pub rtol: f64,
    /// smallest line-search damping factor
    pub min_damping: f64,
    /// backtracking line search (false: full Newton steps)
    pub linesearch: bool,
    /// singular Jacobian: least-squares step instead of failing
    pub rank_deficient: bool,
    pub allow_negative: bool,
    /// > 0: also converged when |f|_inf <= fnorm_tol / when the step <= step_tol
    pub fnorm_tol: f64,
    pub step_tol: f64,
}
impl Default for NewtonOpts {
    fn default() -> Self {
        NewtonOpts { max_iter: 100, rtol: 1e-12, min_damping: 1e-10, linesearch: true, rank_deficient: false, allow_negative: false, fnorm_tol: 0.0, step_tol: 0.0 }
    }
}

/// The scale each rate of change can be computed to at state x: R_i = sum_j |df_i/dx_j| |x_j| (J row-major, n x n).
/// Rounding the state to double precision moves f_i by about 1e-16 R_i, so in a stiff network f_i cannot be made
/// smaller than that however exact the state; a rate of change that does not respond to the state has R_i = 0.
/// `cells`: the cells of J that can be nonzero, in order.
fn rate_scale(j: &[f64], cells: &[u32], x: &[f64], r: &mut [f64]) {
    let n = x.len();
    r.fill(0.0);
    for &d in cells { r[d as usize / n] += j[d as usize].abs() * x[d as usize % n].abs(); }
}

/// The largest rate of change relative to its scale (`rate_scale`), the scale floored at 1e-6 of the largest one: a
/// species at (or decaying towards) zero has a rate of change as small as itself, negligible for the system though
/// not for its own scale. Infinite where a nonzero rate has scale 0 (no rate of change responds to the state).
fn rate_size(f: &[f64], r: &[f64]) -> f64 {
    let floor = 1e-6 * inf_norm(r);
    f.iter().zip(r).fold(0.0f64, |m, (&fi, &ri)| {
        let d = ri.max(floor);
        m.max(if fi == 0.0 { 0.0 } else if d > 0.0 { fi.abs() / d } else { f64::INFINITY })
    })
}

/// Whether a Newton step is negligible for every state: |dx_i| <= rtol max(|x_i|, 1e-6 |x|) (per state, as COPASI's
/// distance, so a state far from converged cannot hide behind a large one).
fn step_small(dx: &[f64], x: &[f64], rtol: f64) -> bool {
    let floor = 1e-6 * inf_norm(x);
    dx.iter().zip(x).all(|(&d, &xi)| d.abs() <= rtol * xi.abs().max(floor))
}

/// Watches the integration towards a steady state for a limit cycle, on which it would go round for as many steps as
/// it is allowed. A reference state is taken after 256 steps and again after every doubling (Brent's cycle finding, so
/// that one lies on the cycle however long the transient), with the plane through it across the direction of motion.
/// On a cycle the trajectory returns to the reference each time round, to within the integration error. Where it still
/// spirals in or drifts, the distance from the reference grows with every return: it is taken for a cycle when that
/// pace could not change it by a fraction 1 / RETURNS within all the steps the search has.
struct Cycle {
    steps: usize,
    mark: usize,
    /// reference state, plane normal, smallest and largest value of each state since the reference was taken
    at: Vec<f64>,
    normal: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    /// the states the cycle is judged on: not those no rate of change depends on (a product that only accumulates),
    /// which cannot change it
    on: Vec<usize>,
    /// side of the plane the trajectory is on
    side: f64,
    /// returns to the reference, the largest distance from it at one, and the step of the last one
    returns: usize,
    dist: f64,
    last: usize,
}
impl Cycle {
    const RETURNS: usize = 8;

    fn new(m: &Model) -> Cycle {
        let nx = m.nx;
        let mut on: Vec<usize> = (0..nx).collect();
        loop {
            let read: Vec<usize> = on.iter().copied().filter(|&j| m.jfull.iter().any(|&(d, ..)| d as usize % nx == j && on.contains(&(d as usize / nx)))).collect();
            if read.len() == on.len() { break; }
            on = read;
        }
        Cycle { steps: 0, mark: 256, at: vec![], normal: vec![0.0; nx], lo: vec![f64::INFINITY; nx], hi: vec![f64::NEG_INFINITY; nx],
                on, side: 0.0, returns: 0, dist: 0.0, last: 0 }
    }

    /// After an accepted step (w.y0 to w.s): the steps the last time round took, once the trajectory is on a cycle.
    fn step(&mut self, m: &Model, w: &mut Work) -> Option<usize> {
        self.steps += 1;
        for ((lo, hi), &x) in self.lo.iter_mut().zip(&mut self.hi).zip(&w.s) { (*lo, *hi) = (lo.min(x), hi.max(x)); }
        // a state's range, not less than what the integration error can move it by
        let range = |c: &Cycle, i: usize| (c.hi[i] - c.lo[i]).max(1e-5 * c.hi[i].abs().max(c.lo[i].abs())).max(f64::MIN_POSITIVE);
        if self.steps == self.mark {
            for &i in &self.on { let r = range(self, i); self.normal[i] = (w.s[i] - w.y0[i]) / r / r; }
            self.at.clone_from(&w.s);
            self.lo.clone_from(&w.s);
            self.hi.clone_from(&w.s);
            (self.mark, self.side, self.last) = (2 * self.mark, 0.0, self.steps);
            (self.returns, self.dist) = (0, 0.0);
            return None;
        }
        if self.at.is_empty() { return None; }
        let side = |x: &[f64]| self.on.iter().map(|&i| self.normal[i] * (x[i] - self.at[i])).sum::<f64>();
        let (before, after) = (self.side, side(&w.s));
        self.side = after;
        if !(before < 0.0 && after >= 0.0) { return None; }
        // crossed the plane in the direction of the reference: where, by bisection on the step's dense output
        m.dense_coef(w);
        let (mut a, mut b) = (0.0, 1.0);
        for _ in 0..40 {
            let th = 0.5 * (a + b);
            m.interp(w, th);
            if side(&w.yn) < 0.0 { a = th } else { b = th }
        }
        let d = self.on.iter().map(|&i| (w.yn[i] - self.at[i]).abs() / range(self, i)).fold(0.0, f64::max);
        if !(d < 1e-3) { return None; } // another crossing of the plane, or not on a cycle yet
        let round = self.steps - self.last;
        (self.last, self.returns, self.dist) = (self.steps, self.returns + 1, self.dist.max(d));
        (self.returns >= Self::RETURNS && self.dist * (2 * super::integrate::MAX_STEPS) as f64 <= round as f64).then_some(round)
    }
}

impl Model {
    /// Reduced residual dS_indep/dt (the rates of change of the independent states) into f; returns its inf norm.
    #[inline]
    fn resid(&self, v: &[f64], f: &mut [f64]) -> f64 {
        f.fill(0.0);
        for &(a, j, c) in &self.nzr { f[a as usize] += c * v[j as usize]; }
        inf_norm(f)
    }

    #[inline]
    fn expand(&self, x: &[f64], tc: &[f64], s: &mut [f64]) {
        for (b, &i) in self.indep.iter().enumerate() { s[i] = x[b]; }
        for (d, &i) in self.dep.iter().enumerate() {
            s[i] = tc[d] + self.lc[d].iter().map(|&(b, l)| l * x[b as usize]).sum::<f64>();
        }
    }

    // ------------------------------------------------------------ steady state

    /// Newton on the reduced system from w.x (independent states) as `o` configures it.
    ///
    /// Convergence is judged on the rates of change f and their Jacobian alone (as libroadrunner's NLEQ2 and COPASI
    /// do; how the model splits f into reactions does not enter): converged when the Newton step is negligible for
    /// every state (`step_small`, NLEQ2's and COPASI's distance) and every rate of change is at most 1e-9 of the scale
    /// it can be computed to (`rate_scale`, `rate_size`); or when every rate of change is at most 1e-12 of it, before a
    /// step or after a full step of at most 1e-6 of each state (so a converged state with a
    /// singular Jacobian is accepted); or when f is exactly zero, or |f| <= fnorm_tol when that is set.
    fn newton(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        let ni = self.ni();
        let Work { rr, rf, v, ev, s, tc, x, xt, dx, f, jr, piv, hist, .. } = w;
        self.expand(x, tc, s);
        self.rates_at(hist, rr, v, s, 0.0);
        let mut fn0 = self.resid(v, f);
        let abs_done = |fnv: f64| fnv == 0.0 || (o.fnorm_tol > 0.0 && fnv <= o.fnorm_tol);
        let mut rs = vec![0.0; ni]; // ponytail: one allocation per solve, for the rate-of-change scale
        for _ in 0..o.max_iter {
            if !fn0.is_finite() { return false; }
            if abs_done(fn0) { return true; }
            self.full_at_solver(hist, rf, v, ev, s, 0.0);
            jr.fill(0.0);
            for &(d, e, c) in &self.jred { jr[d as usize] += c * ev[e as usize]; }
            rate_scale(jr, &self.jcells, x, &mut rs); // before the factorization overwrites jr
            if rate_size(f, &rs) <= 1e-12 { return true; }
            for (d, &y) in dx.iter_mut().zip(f.iter()) { *d = -y; }
            if lu(jr, ni, piv, 1e-15) {
                lu_solve(jr, ni, piv, dx, 1);
            } else if o.rank_deficient {
                // NLEQ2's rank strategy: the minimum-norm least-squares step
                jr.fill(0.0);
                for &(d, e, c) in &self.jred { jr[d as usize] += c * ev[e as usize]; }
                if !jr.iter().all(|x| x.is_finite()) { return false; }
                let j = nalgebra::DMatrix::from_row_slice(ni, ni, jr);
                let eps = 1e-12 * inf_norm(jr).max(f64::MIN_POSITIVE);
                // a bounded SVD: nalgebra's svd() iterates until it converges, which on some Jacobians is never
                let Some(svd) = j.try_svd(true, true, f64::EPSILON, 1000) else { return false };
                let Ok(st) = svd.solve(&nalgebra::DVector::from_column_slice(dx), eps) else { return false };
                dx.copy_from_slice(st.as_slice());
            } else {
                return false;
            }
            // already there: the Newton step is negligible and so are the rates of change (the state is kept)
            if step_small(dx, x, o.rtol) && rate_size(f, &rs) <= 1e-9 { return true; }
            let mut lam = 1.0;
            loop {
                for b in 0..ni { xt[b] = x[b] + lam * dx[b]; }
                self.expand(xt, tc, s);
                self.rates_at(hist, rr, v, s, 0.0);
                let fnt = self.resid(v, f);
                let decrease = fnt <= (1.0 - 1e-4 * lam) * fn0 || rate_size(f, &rs) <= 1e-12;
                if fnt.is_finite() && (decrease || !o.linesearch) {
                    x.copy_from_slice(xt);
                    let small = lam == 1.0 && step_small(dx, x, o.rtol) && rate_size(f, &rs) <= 1e-9;
                    let step = o.step_tol > 0.0 && lam * inf_norm(dx) <= o.step_tol;
                    fn0 = fnt;
                    // after a full step that was itself small (<= 1e-6 of each state: by quadratic convergence the
                    // error left is ~1e-12), rates of change already negligible also end it; a large step that happens
                    // to land where the rates look negligible (near zero) does not
                    let settled = lam == 1.0 && step_small(dx, x, 1e-6) && rate_size(f, &rs) <= 1e-12;
                    if small || step || abs_done(fnt) || settled { return true; }
                    break;
                }
                if !o.linesearch { return false; }
                lam *= 0.5;
                if lam < o.min_damping { return false; }
            }
        }
        false
    }

    fn valid(&self, w: &Work, allow_negative: bool) -> bool {
        w.s.iter().enumerate().all(|(i, &c)| c.is_finite() && (allow_negative || i >= self.ns || c >= -1e-10)) && w.v.iter().all(|r| r.is_finite())
    }

    /// Moiety totals of the dependent states from w.s (into w.tc).
    fn totals(&self, w: &mut Work) {
        for (d, &i) in self.dep.iter().enumerate() {
            w.tc[d] = w.s[i] - self.lc[d].iter().map(|&(b, l)| l * w.s[self.indep[b as usize]]).sum::<f64>();
        }
    }

    /// Newton from w.s (totals in w.tc). On success w.s, w.v, w.ev hold the solution; on failure
    /// w.s holds Newton's last iterate.
    fn newton_from_s(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        for (b, &i) in self.indep.iter().enumerate() { w.x[b] = w.s[i]; }
        if self.newton(w, o) && self.valid(w, o.allow_negative) {
            let Work { rf, v, ev, s, hist, .. } = w;
            self.full_at(hist, rf, v, ev, s, 0.0);
            return self.valid(w, o.allow_negative);
        }
        self.expand(&w.x.clone(), &w.tc.clone(), &mut w.s); // ponytail: alloc only on the failure path
        false
    }

    /// The reduced system as bifurcation analysis sees it (crate::rr::bif), at time 0 with the parameters loaded
    /// in w: the full state from the independent states x and the moiety totals tc (concentrations; `totals_of`).
    pub fn expand_state(&self, x: &[f64], tc: &[f64], s: &mut [f64]) { self.expand(x, tc, s) }

    /// Moiety totals (one per dependent state, concentrations) of the full state s.
    pub fn totals_of(&self, s: &[f64], tc: &mut [f64]) {
        for (d, &i) in self.dep.iter().enumerate() {
            tc[d] = s[i] - self.lc[d].iter().map(|&(b, l)| l * s[self.indep[b as usize]]).sum::<f64>();
        }
    }

    /// d x / dt of the independent states at (x, tc), time 0 (parameters loaded).
    pub fn reduced_residual(&self, w: &mut Work, x: &[f64], tc: &[f64], f: &mut [f64]) {
        let Work { rr, v, s, hist, .. } = w;
        self.expand(x, tc, s);
        self.rates_at(hist, rr, v, s, 0.0);
        self.resid(v, f);
    }

    /// The exact Jacobian of `reduced_residual` with respect to x (ni x ni, row-major).
    pub fn reduced_jacobian(&self, w: &mut Work, x: &[f64], tc: &[f64], j: &mut [f64]) {
        let Work { rf, v, ev, s, hist, .. } = w;
        self.expand(x, tc, s);
        self.full_at(hist, rf, v, ev, s, 0.0);
        j.fill(0.0);
        for &(d, e, c) in &self.jred { j[d as usize] += c * ev[e as usize]; }
    }

    /// Newton alone from w.s (params loaded), as `o` configures it.
    pub fn newton_solve(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        self.totals(w);
        self.newton_from_s(w, o)
    }

    /// Steady state from w.s (initial state, params loaded): Newton, else integrate towards it over
    /// growing horizons, with Newton from the integrated state after each. On success w.s, w.v, w.ev hold the
    /// solution. Integration always continues from the integrated state, never from a failed Newton iterate
    /// (which may be far off, or a negative steady state that was rejected).
    /// A trajectory that settles on a limit cycle (`Cycle`) reaches no steady state: Newton is then tried from
    /// states all round the cycle, and the search ends.
    pub fn steady_state(&self, w: &mut Work) -> bool {
        self.totals(w);
        let o = NewtonOpts::default();
        let (mut t, mut h) = (0.0, 0.0);
        let mut cycle = None;
        for horizon in [0.0, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6] {
            if horizon == 1.0 && self.dt.is_empty() && !self.has_delays() { cycle = Some(Cycle::new(self)); }
            let mut steps = 0;
            while t < horizon {
                steps += 1;
                if steps > super::integrate::MAX_STEPS { return false; }
                let Some(tn) = self.step(w, t, horizon, &mut h, 1e-6, 1e-12) else { return false };
                t = tn;
                if let Some(round) = cycle.as_mut().and_then(|c| c.step(self, w)) { return self.newton_round(w, t, h, round, &o); }
            }
            if self.newton_keeping_s(w, &o) { return true; }
        }
        false
    }

    /// `newton_from_s`, with w.s kept on failure.
    fn newton_keeping_s(&self, w: &mut Work, o: &NewtonOpts) -> bool {
        w.sbak.copy_from_slice(&w.s);
        if self.newton_from_s(w, o) { return true; }
        let Work { s, sbak, .. } = w;
        s.copy_from_slice(sbak);
        false
    }

    /// Newton from about 32 states spread over the next `round` steps, one time round a limit cycle.
    fn newton_round(&self, w: &mut Work, mut t: f64, mut h: f64, round: usize, o: &NewtonOpts) -> bool {
        for i in 0..round {
            if i % round.div_ceil(32) == 0 && self.newton_keeping_s(w, o) { return true; }
            let Some(tn) = self.step(w, t, f64::MAX, &mut h, 1e-6, 1e-12) else { return false };
            t = tn;
        }
        false
    }

    /// Whether x is a steady state at time t to the given tolerances (parameters loaded in w): every rate of the
    /// full system |dx_i/dt| <= atol * scale_i + rtol * |x_i|. Accepts an integrated state where Newton cannot
    /// confirm one (a singular Jacobian), as AMICI's steady-state check does.
    pub fn rates_converged(&self, w: &mut Work, x: &[f64], t: f64, rtol: f64, atol: f64) -> bool {
        let Work { rr, v, dy, atol_scale: asc, hist, .. } = w;
        self.rates_at(hist, rr, v, x, t);
        self.rhs(v, dy);
        dy.iter().zip(x).zip(asc.iter()).all(|((&f, &xi), &a)| f.is_finite() && f.abs() <= atol * a + rtol * xi.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn steady_state_after_rejected_newton() {
        // S' = 1 + S - S^2: Newton from S = 0 goes to the negative root (1 - sqrt 5) / 2, which is rejected; the
        // integration must continue from the integrated state, not from that iterate, to reach (1 + sqrt 5) / 2
        let m = Model::new(s(&["S"]), vec![0.], vec![1.], s(&["R1", "R2"]), s(&["a + b*S", "S*S"]), vec![1., -1.],
                           s(&["a", "b"]), vec![1., 1.], Rules::default()).unwrap();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(m.steady_state(&mut w));
        assert!((w.s[0] - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-10, "{}", w.s[0]);
    }

    #[test]
    fn net_rate_reactions_converge() {
        // MatCont's catalytic oscillator written as one net-rate reaction per state: each reaction's rate IS the
        // state's rate of change, so a convergence test scaled by the reaction terms could never be met; judged on
        // the rates of change (as libroadrunner and COPASI do) Newton converges to the steady state a long
        // simulation reaches
        let z = "(1 - x - y - s)";
        let rates = [format!("2*q1*{z}^2 - 2*q5*x^2 - q3*x*y"), format!("q2*{z} - q6*y - q3*x*y"), format!("q4*{z} - k*q4*s")];
        let m = Model::new(s(&["x", "y", "s"]), vec![0.001137, 0.891483, 0.062345], vec![1.; 3], s(&["J0", "J1", "J2"]),
                           rates.to_vec(), vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
                           s(&["q1", "q2", "q3", "q4", "q5", "q6", "k"]), vec![2.5, 2.204678, 10., 0.0675, 1., 0.1, 0.4],
                           Rules::default()).unwrap();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(m.steady_state(&mut w), "steady state not found");
        let ss = w.s.clone();
        let mut f = vec![0.0; m.ns];
        m.rhs(&w.v, &mut f);
        assert!(inf_norm(&f) < 1e-14, "{f:?}");
        m.load(&mut w, &[], &[]);
        let mut h = 0.0;
        assert!(m.integrate(&mut w, 0.0, 2000.0, &mut h, 1e-10, 1e-14));
        for i in 0..m.ns { assert!((w.s[i] - ss[i]).abs() < 1e-7 * ss[i].abs().max(1e-3), "{i} {} {}", w.s[i], ss[i]); }
    }

    #[test]
    fn steady_state_and_simulation() {
        let m = moiety();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(m.steady_state(&mut w));
        let mut f = vec![0.0; m.ns];
        m.rhs(&w.v, &mut f);
        assert!(inf_norm(&f) < 1e-12, "{f:?}");
        assert!((w.s[2] + w.s[3] - 1.5).abs() < 1e-12); // moiety preserved
        // long simulation reaches the same steady state
        let ss = w.s.clone();
        m.load(&mut w, &[], &[]);
        let mut h = 0.0;
        assert!(m.integrate(&mut w, 0.0, 200.0, &mut h, 1e-10, 1e-12));
        for i in 0..m.ns { assert!((w.s[i] - ss[i]).abs() < 1e-7, "{i} {} {}", w.s[i], ss[i]); }
    }

    /// Steps until `Cycle` sees a limit cycle (at most `max`), and the steps of one time round.
    fn cycle_after(m: &Model, max: usize) -> Option<(usize, usize)> {
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let (mut t, mut h, mut c) = (0.0, 0.0, Cycle::new(m));
        for k in 1..=max {
            if t >= 1e6 { break; }
            t = m.step(&mut w, t, 1e6, &mut h, 1e-6, 1e-12).unwrap();
            if let Some(round) = c.step(m, &mut w) { return Some((k, round)); }
        }
        None
    }

    #[test]
    fn limit_cycle_ends_the_search() {
        // the Brusselator beyond its Hopf bifurcation goes round a limit cycle ...
        let brusselator = |b: f64| Model::new(s(&["x", "y"]), vec![1.2, 3.0], vec![1.; 2], s(&["R1", "R2", "R3", "R4"]),
            s(&["a", "x*x*y", "b*x", "x"]), vec![1., 1., -1., -1., 0., -1., 1., 0.], s(&["a", "b"]), vec![1.0, b], Rules::default()).unwrap();
        let (steps, round) = cycle_after(&brusselator(3.0), 20_000).expect("limit cycle not seen");
        assert!((20..2000).contains(&round) && steps < 20 * round + 2048, "{steps} steps, {round} a round");
        // ... and just before it spirals slowly into the steady state, which is not a cycle
        assert_eq!(cycle_after(&brusselator(1.998), 20_000), None);
    }
}
