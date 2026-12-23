//! Forward sensitivities integrated with the state's BDF steps, steady-state sensitivities, and the
//! model accessors crate::sens builds its tapes from.
use super::integrate::{rms, BDF_ERR};
use super::*;
use rayon::prelude::*;

/// Directions are worked in parallel when there is enough work per step (directions x Jacobian entries); below,
/// one after another. Each direction's arithmetic is the same either way, so the results are identical.
const SENS_PAR_WORK: usize = 20_000;

/// Rescale BDF differences for a step size change by `fac` (the last correction scales as h^(k+1)).
fn rescale_d(d: &mut [f64], tmp: &mut [f64], nx: usize, k: usize, fac: f64) {
    bdf_change(d, tmp, nx, k, fac);
    let s = fac.powi(k as i32 + 1);
    for x in &mut d[(k + 1) * nx..(k + 2) * nx] { *x *= s; }
}

impl SensState {
    fn stride(&self, nx: usize) -> usize { let _ = self; (BDF_MAX + 3) * nx }
    pub(super) fn rescale(&mut self, nx: usize, k: usize, fac: f64) {
        let st = self.stride(nx);
        for f in 0..self.nd { rescale_d(&mut self.ds[f * st..(f + 1) * st], &mut self.tmp, nx, k, fac); }
    }
    /// The BDF interpolant of direction f at te into out.
    fn interp(&self, b: &Bdf, nx: usize, f: usize, te: f64, out: &mut [f64]) {
        let d = &self.ds[f * self.stride(nx)..];
        out.copy_from_slice(&d[..nx]);
        let mut p = 1.0;
        for j in 0..b.order {
            p *= (te - (b.t - b.h * j as f64)) / (b.h * (j + 1) as f64);
            for i in 0..nx { out[i] += d[(j + 1) * nx + i] * p; }
        }
    }
    /// Take the step `Model::sens_solve` computed (order k): the differences updated as the state's.
    pub(super) fn accept(&mut self, nx: usize, k: usize) {
        let stride = self.stride(nx);
        for ((d, sf), rf) in self.ds.chunks_mut(stride).zip(self.s.chunks_mut(nx)).zip(self.r.chunks(nx)) {
            let (a, bb) = d.split_at_mut((k + 2) * nx);
            for i in 0..nx { bb[i] = rf[i] - a[(k + 1) * nx + i]; a[(k + 1) * nx + i] = rf[i]; }
            for j in (0..=k).rev() {
                let (a, bb) = d.split_at_mut((j + 1) * nx);
                for i in 0..nx { a[j * nx + i] += bb[i]; }
            }
            sf.copy_from_slice(&d[..nx]);
        }
    }

    /// The share of a sensitivity's error that counts for the size of the next step.
    pub(super) fn bias(&self) -> f64 { if self.errcon { 1.0 } else { 1.0 / 6.0 } }
    /// The largest error norm over the directions of e times their difference j, in the last step's weights.
    pub(super) fn err(&self, nx: usize, j: usize, e: f64) -> f64 {
        self.ds.chunks(self.stride(nx)).zip(self.wt.chunks(nx)).map(|(d, w)| rms(nx, |i| e * d[j * nx + i] * w[i])).fold(0.0, f64::max)
    }
    pub(super) fn record_current(&mut self, q: usize) {
        let n = self.s.len();
        self.out[q * n..(q + 1) * n].copy_from_slice(&self.s);
        self.record_c(q);
    }
    pub(super) fn record_interp(&mut self, b: &Bdf, nx: usize, q: usize, te: f64) {
        let n = self.s.len();
        let mut o = std::mem::take(&mut self.out);
        for f in 0..self.nd { self.interp(b, nx, f, te, &mut o[q * n + f * nx..q * n + (f + 1) * nx]); }
        self.out = o;
        self.record_c(q);
    }
    /// c at output q (piecewise constant: its current value), when it can move
    fn record_c(&mut self, q: usize) {
        if !self.setup.c_moves { return; }
        let n = self.c.len();
        self.out_c[q * n..(q + 1) * n].copy_from_slice(&self.c);
    }
    pub(super) fn interp_into_s(&mut self, b: &Bdf, nx: usize, te: f64) {
        let mut s = std::mem::take(&mut self.s);
        for f in 0..self.nd { self.interp(b, nx, f, te, &mut s[f * nx..(f + 1) * nx]); }
        self.s = s;
    }
}

impl Model {
    /// Tape computing the rate vector v (outs, nv) from registers [state | params | time].
    pub fn rates_tape(&self) -> &Tape { &self.rates }

    /// A sensitivity state for `nd` directions over the parameters of `setup` (built for this model).
    pub fn sens_state(&self, setup: std::sync::Arc<SensSetup>, nd: usize) -> SensState {
        let (nx, nk) = (self.nx, setup.ks.len());
        let z = |n: usize| vec![0.0; n];
        let mut pt = setup.tape.regs();
        setup.tape.prep(&mut pt);
        let mut swr = setup.sw.regs();
        setup.sw.prep(&mut swr);
        SensState { setup, nd, s: z(nd * nx), c: z(nd * nk), out: vec![], out_c: vec![], nk, ds: z(nd * (BDF_MAX + 3) * nx), pt,
                    jf: z(nx * nx), piv: vec![0; nx], lo: vec![], up: vec![], yp: z(nd * nx), psi: z(nd * nx), r: z(nd * nx),
                    errcon: false, wt: z(nd * nx), unit: z(nd), b: z(nd * nx), wv: z(nd * self.nv), tmp: z(BDF_MAX + 3),
                    swr, gx: z(nx), gp: z(nk), dtau: z(nd), dtau_t: f64::NAN, failed: false }
    }

    /// `simulate` with forward sensitivities (w.sens set; its `s` holds s(t0)): on success w.sens.out holds s at
    /// every output time. Events jump the sensitivities (`events_at`); delayed events, events that assign to
    /// parameters, delays and algebraic rules are not supported (false).
    pub fn simulate_sens(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64]) -> bool {
        self.simulate_sens_run(w, times, rtol, atol, outs, out, false)
    }

    /// `simulate_sens` keeping the event state in `w` (trigger values: a run continuing an earlier one, e.g. after
    /// pre-equilibration), as `simulate_cont`.
    pub fn simulate_sens_cont(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64]) -> bool {
        self.simulate_sens_run(w, times, rtol, atol, outs, out, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_sens_run(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64], cont: bool) -> bool {
        let run = |w: &mut Work, out: &mut [f64]| if cont { self.simulate_cont(w, times, rtol, atol, outs, out) } else { self.simulate(w, times, rtol, atol, outs, out) };
        if self.events_sens_support().is_err() || self.has_delays() || self.has_algebraic() { return false; }
        let nx = self.nx;
        let Some(st) = w.sens.as_deref_mut() else { return false };
        st.failed = false;
        st.dtau_t = f64::NAN;
        let n = times.len() * st.nd * nx;
        if st.out.len() != n { st.out.resize(n, 0.0); }
        let nc = if st.setup.c_moves { times.len() * st.nd * st.nk } else { 0 };
        if st.out_c.len() != nc { st.out_c.resize(nc, 0.0); }
        if nx == 0 {
            // no state: nothing to integrate for the sensitivities (outputs depend on parameters and time only).
            // Events assigning direction parameters would need the jumps of c: not done without states
            if st.setup.c_moves { return false; }
            let sv = w.sens.take();
            let ok = run(w, out);
            w.sens = sv;
            return ok;
        }
        // the size of one unit of each direction, as CVODES' 1 / pbar: relative to the parameters it moves (a
        // parameter at 0 counts as 1), or else to the states it starts from
        {
            let Work { rr, s, sens, .. } = &mut *w;
            let st = sens.as_deref_mut().unwrap();
            let rel = |ds: &[f64], x: &mut dyn Iterator<Item = f64>| ds.iter().zip(x).map(|(d, x)| d.abs() / if x == 0.0 { 1.0 } else { x.abs() }).fold(0.0, f64::max);
            for f in 0..st.nd {
                let u = rel(&st.c[f * st.nk..(f + 1) * st.nk], &mut st.setup.ks.iter().map(|&k| rr[nx + k]));
                st.unit[f] = if u > 0.0 { u } else { rel(&st.s[f * nx..(f + 1) * nx], &mut s.iter().copied()).max(f64::MIN_POSITIVE) };
            }
        }
        let ok = run(w, out);
        ok && !w.sens.as_deref().is_some_and(|st| st.failed)
    }

    /// Sensitivities of the steady state in w.s (parameters loaded, Newton converged), by the implicit function
    /// theorem: on entry w.sens.s holds the sensitivities of the state the steady state was reached from, on exit
    /// those of the steady state (w.sens.c: the direction coefficients). The conserved totals keep the
    /// sensitivities they have at the start, so with u = (their sensitivities at the dependent states, 0 elsewhere)
    /// the independent states solve J_red s_ind = -(J u + df/dp c)_ind and s_dep = u_dep + L s_ind.
    /// False if the reduced Jacobian is singular or a value is not finite.
    pub fn steady_state_sens(&self, w: &mut Work) -> bool {
        let (nx, np, ni) = (self.nx, self.pnames.len(), self.ni());
        if nx == 0 { return w.sens.is_some(); } // no state: no state sensitivities
        let Some(mut st) = w.sens.take() else { return false };
        let ok = {
            let Work { rr, rf, v, ev, s, hist, jr, piv, .. } = &mut *w;
            self.full_at(hist, rf, v, ev, s, 0.0);
            jr.fill(0.0);
            for &(d, e, c) in &self.jred { jr[d as usize] += c * ev[e as usize]; }
            if !lu(jr, ni, piv, 1e-15) {
                false
            } else {
                self.sens_b(&mut st, s, &rr[nx..nx + np], 0.0);
                let nd = st.nd;
                let SensState { s: ss, b, r, yp, psi, .. } = &mut *st;
                for f in 0..nd {
                    let (sf, u) = (&ss[f * nx..(f + 1) * nx], &mut yp[f * nx..(f + 1) * nx]);
                    u.fill(0.0);
                    for (d, &i) in self.dep.iter().enumerate() {
                        u[i] = sf[i] - self.lc[d].iter().map(|&(c, l)| l * sf[self.indep[c as usize]]).sum::<f64>();
                    }
                    let ju = &mut psi[f * nx..(f + 1) * nx];
                    self.jac_mul(ev, u, ju);
                    for (a, &i) in self.indep.iter().enumerate() { r[a * nd + f] = -(ju[i] + b[f * nx + i]); }
                }
                lu_solve(jr, ni, piv, &mut r[..ni * nd], nd);
                for f in 0..nd {
                    let sf = &mut ss[f * nx..(f + 1) * nx];
                    for (a, &i) in self.indep.iter().enumerate() { sf[i] = r[a * nd + f]; }
                    for (d, &i) in self.dep.iter().enumerate() {
                        sf[i] = yp[f * nx + i] + self.lc[d].iter().map(|&(c, l)| l * r[c as usize * nd + f]).sum::<f64>();
                    }
                }
                ss.iter().all(|x| x.is_finite())
            }
        };
        w.sens = Some(st);
        ok
    }

    /// d s / dt = J s + (df/dp) c at every output time of a finished `simulate_sens` run (`st`: its state, `x`: the
    /// states at `times`). None if an event assigned parameters (`w` holds only their last values).
    pub fn sens_rates(&self, w: &mut Work, mut st: Box<SensState>, times: &[f64], x: &[f64]) -> Option<Vec<f64>> {
        if self.events.iter().any(|ev| ev.asg.iter().any(|&(tg, _)| tg as usize >= self.nx)) { return None; }
        let (nx, np) = (self.nx, self.pnames.len());
        let mut out = std::mem::take(&mut st.out);
        let mut js = vec![0.0; nx];
        for ((&t, xt), row) in times.iter().zip(x.chunks(nx.max(1))).zip(out.chunks_mut((st.nd * nx).max(1))) {
            self.full_at(&w.hist, &mut w.rf, &mut w.v, &mut w.ev, xt, t);
            self.sens_b(&mut st, xt, &w.rr[nx..nx + np], t);
            for (s, b) in row.chunks_mut(nx).zip(st.b.chunks(nx)) {
                self.jac_mul(&w.ev, s, &mut js);
                for ((s, j), b) in s.iter_mut().zip(&js).zip(b) { *s = j + b; }
            }
        }
        Some(out)
    }

    /// Some rate depends on time explicitly (a steady state is then defined only at a given time).
    pub fn time_dependent(&self) -> bool { !self.dt.is_empty() }

    /// out = J s, J from the Jacobian entries ev.
    fn jac_mul(&self, ev: &[f64], s: &[f64], out: &mut [f64]) {
        let nx = self.nx;
        out.fill(0.0);
        for &(d, e, c) in &self.jfull { out[d as usize / nx] += c * ev[e as usize] * s[d as usize % nx]; }
    }

    /// b[f] = (df/dp) . c[f] for every direction at (x, params, t).
    fn sens_b(&self, st: &mut SensState, x: &[f64], params: &[f64], t: f64) {
        let (nx, np, nv) = (self.nx, self.pnames.len(), self.nv);
        let SensState { setup, pt, c, b, wv, nd, nk, .. } = st;
        pt[..nx].copy_from_slice(x);
        pt[nx..nx + np].copy_from_slice(params);
        pt[nx + np] = t;
        setup.tape.run(pt);
        let (pt, setup, nk, c) = (&*pt, &**setup, *nk, &*c);
        let one = |(f, (bf, wf)): (usize, (&mut [f64], &mut [f64]))| {
            wf.fill(0.0);
            for (m, &(j, q)) in setup.at.iter().enumerate() { wf[j as usize] += pt[setup.tape.outs[m] as usize] * c[f * nk + q as usize]; }
            self.rhs(wf, bf);
        };
        if *nd * setup.at.len().max(nx) >= SENS_PAR_WORK {
            b.par_chunks_mut(nx).zip(wv.par_chunks_mut(nv)).enumerate().for_each(one);
        } else {
            b.chunks_mut(nx).zip(wv.chunks_mut(nv)).enumerate().for_each(one);
        }
    }

    /// A switch crossed between t_lo (just before) and t (the state w.s, continuous across it): each direction
    /// jumps by (f- - f+) dtau, dtau = -(g_x s + g_p c) / (g_x f- + g_t) for the comparison g = a - b that flipped
    /// (zero when the rates do not jump). The BDF differences shift with it, so the state's steps are unchanged.
    /// `fminus`: w.f0 already holds the rates before the crossing (else they come from the interpolant at t_lo).
    pub(super) fn sens_jump(&self, w: &mut Work, t_lo: f64, t: f64, fminus: bool) {
        let (nx, np) = (self.nx, self.pnames.len());
        // which watched comparison flipped (prevc: the values before the crossing)
        {
            let Work { ra, s, hist, .. } = &mut *w;
            self.aux_at(hist, ra, s, t);
        }
        let Some(q) = (0..self.comps.len()).find(|&q| super::events::flipped(w.ra[self.comps[q] as usize], w.prevc[q])) else { return };
        if !fminus {
            self.bdf_interp(w, t_lo);
            let Work { rr, v, yn, hist, f0, .. } = &mut *w;
            self.rates_at(hist, rr, v, yn, t_lo);
            self.rhs(v, f0);
        }
        let Work { rr, v, s, hist, f0, dy, sens, bdf, .. } = &mut *w;
        self.rates_at(hist, rr, v, s, t); // f+ (rr: parameters unchanged)
        self.rhs(v, dy);
        let Some(st) = sens.as_deref_mut() else { return };
        let setup = st.setup.clone();
        // g's derivatives for comparison q at (x, t)
        st.swr[..nx].copy_from_slice(s);
        st.swr[nx..nx + np].copy_from_slice(&rr[nx..nx + np]);
        st.swr[nx + np] = t;
        setup.sw.run(&mut st.swr);
        st.gx.fill(0.0);
        st.gp.fill(0.0);
        let mut gt = 0.0;
        let nc = self.comps.len();
        for (m, &(c, what)) in setup.sw_at.iter().enumerate() {
            if c as usize != q { continue; }
            let d = st.swr[setup.sw.outs[nc + m] as usize];
            match what { u32::MAX => gt = d, i if (i as usize) < nx => st.gx[i as usize] = d, i => st.gp[i as usize - nx] = d }
        }
        let den: f64 = (0..nx).map(|i| st.gx[i] * f0[i]).sum::<f64>() + gt;
        if !(den.abs() > 0.0) || !den.is_finite() { st.failed = true; return; } // a tangential crossing: no defined jump
        st.dtau_t = t;
        let stride = st.stride(nx);
        for f in 0..st.nd {
            let num: f64 = (0..nx).map(|i| st.gx[i] * st.s[f * nx + i]).sum::<f64>()
                + (0..st.nk).map(|k| st.gp[k] * st.c[f * st.nk + k]).sum::<f64>();
            let dtau = -num / den;
            st.dtau[f] = dtau;
            if dtau == 0.0 { continue; }
            for i in 0..nx {
                let j = (f0[i] - dy[i]) * dtau;
                st.s[f * nx + i] += j;
                st.ds[f * stride + i] += j; // the history shifts with the jump (differences unchanged)
            }
        }
        let _ = bdf;
    }

    /// BDF (re)start: differences [s, h s'] per direction.
    pub(super) fn sens_restart(&self, st: &mut SensState, ev: &[f64], params: &[f64], y: &[f64], t: f64, h: f64) {
        let nx = self.nx;
        let stride = st.stride(nx);
        self.sens_b(st, y, params, t);
        for f in 0..st.nd {
            let SensState { s, ds, b, r, .. } = &mut *st;
            let r = &mut r[f * nx..(f + 1) * nx];
            self.jac_mul(ev, &s[f * nx..(f + 1) * nx], r);
            let d = &mut ds[f * stride..(f + 1) * stride];
            d.fill(0.0);
            d[..nx].copy_from_slice(&s[f * nx..(f + 1) * nx]);
            for i in 0..nx { d[nx + i] = h * (r[i] + b[f * nx + i]); }
        }
    }

    /// The state's step (order k, c = h / alpha_k) for every direction: the BDF corrector of the linear sensitivity
    /// equation, ((1/c) I - J) delta = J yp + b - psi / c, into st.r. Returns the largest error norm of a direction (1: at
    /// the tolerances, see SensState::errcon; None: no solution); `SensState::accept` then takes the step.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sens_solve(&self, st: &mut SensState, ev: &[f64], params: &[f64], y: &[f64], t: f64, c: f64, k: usize,
                             rtol: f64, atol: f64, asc: &[f64]) -> Option<f64> {
        let nx = self.nx;
        let stride = st.stride(nx);
        if !self.factor(ev, 1.0 / c, &mut st.jf, &mut st.piv, &mut st.lo, &mut st.up) { return None; }
        self.sens_b(st, y, params, t);
        let nd = st.nd;
        let SensState { s, ds, b, r, yp, psi, piv, lo, up, wt, unit, errcon, .. } = &mut *st;
        let (piv, lo, up, b, s, unit) = (&*piv, &*lo, &*up, &*b, &*s, &*unit);
        // without errcon the size of a state counts too, at least 1e-3 of the largest: one that starts at 0 has none
        let (share, size, least) = if *errcon { (1.0, 0.0, 0.0) } else { (1e-3, 1.0, 1e-3 * inf_norm(y)) };
        let one = |(f, ((((d, wf), ypf), psif), rf)): (usize, ((((&mut [f64], &mut [f64]), &mut [f64]), &mut [f64]), &mut [f64]))| -> f64 {
            ypf.copy_from_slice(&d[..nx]);
            psif.fill(0.0);
            for j in 1..=k {
                let g = BDF_GAMMA[j] / BDF_ALPHA[k];
                for i in 0..nx { let x = d[j * nx + i]; ypf[i] += x; psif[i] += g * x; }
            }
            self.jac_mul(ev, ypf, rf);
            for i in 0..nx { rf[i] += b[f * nx + i] - psif[i] / c; }
            sparse_solve(piv, lo, up, rf);
            if !rf.iter().all(|x| x.is_finite()) { return f64::INFINITY; }
            for i in 0..nx { wf[i] = share / (atol * asc[i] * unit[f] + rtol * (s[f * nx + i].abs() + size * unit[f] * y[i].abs().max(least))); }
            rms(nx, |i| BDF_ERR[k] * rf[i] * wf[i])
        };
        let e = if nd * self.jfull.len().max(nx) >= SENS_PAR_WORK {
            ds.par_chunks_mut(stride).zip(wt.par_chunks_mut(nx)).zip(yp.par_chunks_mut(nx)).zip(psi.par_chunks_mut(nx))
                .zip(r.par_chunks_mut(nx)).enumerate().map(one).reduce(|| 0.0, f64::max)
        } else {
            ds.chunks_mut(stride).zip(wt.chunks_mut(nx)).zip(yp.chunks_mut(nx)).zip(psi.chunks_mut(nx))
                .zip(r.chunks_mut(nx)).enumerate().map(one).fold(0.0, f64::max)
        };
        e.is_finite().then_some(e)
    }

    /// The aux tape (assignment rules, reaction rates, event expressions; `outputs` index its registers).
    pub fn aux_tape(&self) -> &Tape { &self.aux }
    /// Aux registers of the time breakpoints: switch times in rate laws (`piecewise(x, time > t1, y)`), each an
    /// expression of parameters only.
    pub fn time_breakpoints(&self) -> &[u32] { &self.tbreak }
    /// Aux registers of every comparison watched as a switch (in triggers and rate laws, rules they use included).
    pub fn watched_comparisons(&self) -> &[u32] { &self.comps }

    /// Every event's assignments, in order: (target register: a state index, or nx + k for parameter k; aux
    /// register of the value; aux register it is divided by (an amount from a concentration) if any).
    pub(crate) fn event_assignments(&self) -> Vec<Vec<(u32, u32, Option<u32>)>> {
        self.events.iter().map(|ev| ev.asg.iter().zip(&ev.div).map(|(&(tg, r), &dv)| (tg, r, dv)).collect()).collect()
    }

    /// Every event's rescaled states (a compartment the event resizes keeps their amounts): (state index, aux
    /// register of its compartment's volume formula).
    pub(crate) fn event_rescales(&self) -> Vec<Vec<(u32, u32)>> { self.events.iter().map(|ev| ev.rescale.clone()).collect() }

    /// The parameters some event assigns (indices into pnames), ascending: their values and sensitivities are
    /// piecewise constant, jumping at those events.
    pub fn event_param_targets(&self) -> Vec<usize> {
        let mut k: Vec<usize> = self.events.iter().flat_map(|ev| ev.asg.iter())
            .filter(|&&(tg, _)| tg as usize >= self.nx).map(|&(tg, _)| tg as usize - self.nx).collect();
        k.sort_unstable();
        k.dedup();
        k
    }

    /// The current value of parameter k in w (after any event that assigned it).
    pub fn param_value(&self, w: &Work, k: usize) -> f64 { w.rr[self.nx + k] }

    /// Whether forward sensitivities can run through this model's events: events that execute at once (assigning
    /// states, parameters or compartments). Delayed events are not supported yet.
    pub fn events_sens_support(&self) -> Result<(), String> {
        if self.events.iter().any(|ev| ev.delay.is_some()) {
            return Err("events with a delay are not supported with sensitivities yet".into());
        }
        Ok(())
    }
    /// Tape computing the rates and every nonzero Jacobian entry (the solvers' main tape; for benchmarks).
    pub(crate) fn full_tape(&self) -> &Tape { &self.full }
}
