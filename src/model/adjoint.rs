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
//! Events at fixed times (triggers that depend on time only) are undone on the way back: lambda jumps by the
//! transpose of the assignments' Jacobian, and their parameter derivatives join the gradient. Switches in rate laws
//! that depend on time only need nothing (lambda is continuous across them). Not for delayed events, events that
//! assign parameters or resize compartments, triggers or switches that depend on the states or the estimated
//! parameters, time breakpoints, delays, algebraic rules or random draws (`adjoint_supported`,
//! `Problem::adjoint_coverage`): those use forward sensitivities.
use super::*;
use super::integrate::{A, C, CT, D, GAM, H};
use super::linalg::sparse_solve_t;

/// The forward run's BDF steps: for step i the end of the interval it covers t[i] (its own end, or an event's
/// time inside it, where the run restarted), the time its polynomial is written about a[i] (the step's end), size
/// h[i], order k[i] and differences d[off[i]..off[i] + (k[i] + 1) nx], as `bdf_interp` reads them.
#[derive(Default)]
pub struct Traj {
    t: Vec<f64>, a: Vec<f64>, h: Vec<f64>, k: Vec<usize>, off: Vec<usize>, d: Vec<f64>,
    /// the events executed, in order: (time, event, the state and the parameters just before its assignments)
    ev: Vec<(f64, usize, Vec<f64>, Vec<f64>)>,
    /// every located switch or trigger crossing: (time, the comparisons that flipped, whether the rates were
    /// continuous across it)
    cross: Vec<(f64, Vec<usize>, bool)>,
    /// the run did something the backward pass cannot follow (a Rodas4 step, an Euler step across a switch, a
    /// delayed event, an event assigning a parameter or resizing a compartment)
    pub broken: bool,
}

impl Traj {
    pub fn clear(&mut self) {
        self.t.clear(); self.a.clear(); self.h.clear(); self.k.clear(); self.off.clear(); self.d.clear(); self.ev.clear(); self.cross.clear();
        self.broken = false;
    }
    pub(super) fn push(&mut self, t: f64, h: f64, k: usize, d: &[f64]) {
        self.t.push(t); self.a.push(t); self.h.push(h); self.k.push(k); self.off.push(self.d.len());
        self.d.extend_from_slice(d);
    }
    /// The last step ended early, at te (an event or a switch located inside it; the run restarts there): its
    /// polynomial, still written about the step's own end, holds up to te only.
    pub(super) fn truncate_last(&mut self, te: f64) { if let Some(t) = self.t.last_mut() { *t = te; } }
    pub(super) fn push_event(&mut self, t: f64, e: usize, x: &[f64], p: &[f64]) { self.ev.push((t, e, x.to_vec(), p.to_vec())); }
    /// The step whose interval holds te, coming from above (at a step's end: that step, not the next; at an
    /// event's time: the step before it, holding the state before the event).
    fn step_below(&self, te: f64) -> usize { self.t.partition_point(|&x| x < te).min(self.t.len() - 1) }
    /// x(te) into out from step i's polynomial.
    fn interp_step(&self, i: usize, nx: usize, te: f64, out: &mut [f64]) {
        let (tb, hb, kb) = (self.a[i], self.h[i], self.k[i]);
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

    /// Why adjoint gradients cannot be computed for this model, if they cannot. Events and switches in rate laws
    /// are allowed here; the problem also requires that no trigger or switch depend on the states or on the
    /// estimated parameters (fixed times: `Problem::adjoint_coverage`).
    pub fn adjoint_unsupported(&self) -> Option<&'static str> {
        if self.events.iter().any(|e| e.delay.is_some()) { Some("delayed events") }
        else if self.events.iter().any(|e| !e.rescale.is_empty()) { Some("events that resize compartments") }
        else if !self.tbreak.is_empty() { Some("time breakpoints in rate laws") }
        else if !self.dly.is_empty() { Some("delays") }
        else if self.alg.contains(&true) { Some("algebraic rules") }
        else if self.draws { Some("random draws") }
        else { None }
    }

    /// The number of watched comparisons (in event triggers and rate laws), the index space of `adjoint_backward`'s
    /// `moving`.
    pub fn n_comparisons(&self) -> usize { self.comps.len() }

    /// A switch or trigger crossed between t_lo (just before) and t (w.s, the state there, the step's polynomial
    /// still in w.bdf): which comparisons flipped, and whether the rates jumped. The backward pass needs nothing
    /// at a crossing whose time cannot move with the parameters, or whose rates are continuous and fire no event.
    pub(super) fn record_crossing(&self, w: &mut Work, t_lo: f64, t: f64) {
        self.bdf_interp(w, t_lo);
        let Work { ra, s, hist, prevc, rr, v, f0, dy, yn, traj, .. } = w;
        let Some(tr) = traj.as_deref_mut() else { return };
        self.aux_at(hist, ra, s, t);
        let flipped: Vec<usize> = self.comps.iter().enumerate().filter(|&(q, &r)| super::events::flipped(ra[r as usize], prevc[q])).map(|(q, _)| q).collect();
        self.rates_at(hist, rr, v, yn, t_lo);
        self.rhs(v, f0);
        self.rates_at(hist, rr, v, s, t);
        self.rhs(v, dy);
        let fmax = f0.iter().chain(dy.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
        let cont = f0.iter().zip(dy.iter()).all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()) + 1e-9 * fmax);
        tr.cross.push((t, flipped, cont));
    }

    /// Every event assignment to a parameter: (event, assignment index, parameter index). The backward pass handles
    /// one only if its new value depends on no state or direction parameter, and its value before depends on no
    /// estimated parameter (an input switched at a fixed time): `Problem::adjoint_coverage` checks the first, the
    /// condition's run the second.
    pub fn event_param_assignments(&self) -> Vec<(usize, usize, usize)> {
        let nx = self.nx;
        self.events.iter().enumerate().flat_map(|(e, ev)| ev.asg.iter().enumerate()
            .filter(|(_, &(tg, _))| tg as usize >= nx).map(move |(a, &(tg, _))| (e, a, tg as usize - nx))).collect()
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
    /// `moving[q]`: comparison q (`n_comparisons`) depends on the states or on the estimated parameters, so its
    /// crossing time moves with them; false if this cannot follow such a crossing where an event fired or the
    /// rates jumped (the event-time sensitivity, not carried here).
    #[allow(clippy::too_many_arguments)]
    pub fn adjoint_backward(&self, w: &mut Work, setup: &SensSetup, times: &[f64], seeds: &[f64], rtol: f64,
                            moving: &[bool], lam0: &mut [f64], quad: &mut [f64]) -> bool {
        let Some(traj) = w.traj.take() else { return false };
        let moved = traj.cross.iter().any(|(tc, flipped, cont)| flipped.iter().any(|&q| moving.get(q).copied().unwrap_or(true))
            && (!cont || traj.ev.iter().any(|e| e.0 == *tc)));
        if moved { w.traj = Some(traj); return false; }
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
        pt[nx..nx + np].copy_from_slice(&w.rr[nx..nx + np]);
        setup.tape.prep(&mut pt);
        // the absolute tolerance of lambda: rtol times the largest seed (lambda has the objective's scale, not the
        // states'). Measured on Bachmann_MSB2011 (one gradient, one core): 1e-3 rtol x seed rejected 39% of the
        // steps and took 2.7 s; 1x 3% and 0.6 s, gradient within 7.5e-8 of the forward one; 10x and 100x saved
        // little more (0.54, 0.53 s) at 3e-7 and 6e-6
        let smax = seeds.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let atl = rtol * smax.max(f64::MIN_POSITIVE);
        let mut sw = setup.sw.regs();
        let mut lp = z(nx);
        let Work { rf, v, ev, jf, pivf, lo, up, hist, .. } = w;
        // F(s, l) = J(x(-s), -s)^T l into out, x from forward step i (ev: the Jacobian entries there)
        macro_rules! feval {
            ($i:expr, $s:expr, $l:expr, $out:expr) => {{
                let s_: f64 = $s;
                traj.interp_step($i, nx, -s_, &mut x);
                self.full_at_solver(hist, rf, v, ev, &x, -s_);
                self.jac_t_mul(ev, $l, $out);
            }};
        }
        // Top down through the output times and the events: at a time, first the seeds of its outputs (they report
        // the state after its events), then its events undone in reverse order, then the integration down to the
        // next such time
        let (mut qi, mut ne) = (nt, traj.ev.len());
        let mut tcur = times[nt - 1];
        let mut h = 0.0f64;
        loop {
            while qi > 0 && times[qi - 1] >= tcur {
                qi -= 1;
                for (l, &sd) in lam.iter_mut().zip(&seeds[qi * nx..(qi + 1) * nx]) { *l += sd; }
            }
            while ne > 0 && traj.ev[ne - 1].0 >= tcur {
                ne -= 1;
                // x+ = A(x-, p) on the assigned states, x+ = x- on the others: lambda- = (dx+/dx-)^T lambda+, and
                // lambda+ . dx+/dp joins the quadrature (an event at a fixed time: its time does not move with p)
                let (te, e, ref xm, ref pm) = traj.ev[ne];
                sw[..nx].copy_from_slice(xm);
                sw[nx..nx + np].copy_from_slice(pm); // the assignments see the values before the event
                sw[nx + np] = te;
                setup.sw.run_all(&mut sw);
                let off = self.comps.len() + setup.sw_at.len();
                let evd = &self.events[e];
                lp.copy_from_slice(&lam);
                // (assignments to parameters, inputs, carry nothing: their values depend on nothing here, checked by
                // the problem, and below the event the parameters are restored)
                for &(tg, _) in &evd.asg { if (tg as usize) < nx { lam[tg as usize] = 0.0; } }
                for (m, &(ee, a, what)) in setup.ev_at.iter().enumerate() {
                    if ee as usize != e { continue; }
                    let tg = evd.asg[a as usize].0 as usize;
                    if tg >= nx { continue; }
                    let d = sw[setup.sw.outs[off + m] as usize];
                    let l = lp[tg];
                    match what {
                        u32::MAX => {}
                        i if (i as usize) < nx => lam[i as usize] += d * l,
                        k => quad[k as usize - nx] += d * l,
                    }
                }
                // below the event: the parameters it changed (an input switched at a fixed time) as they were
                if pm[..] != rf[nx..nx + np] {
                    rf[nx..nx + np].copy_from_slice(pm);
                    self.full.prep(rf);
                    pt[nx..nx + np].copy_from_slice(pm);
                    setup.tape.prep(&mut pt);
                }
                h = 0.0;
            }
            if qi == 0 { break; }
            let ta = if ne > 0 { times[qi - 1].max(traj.ev[ne - 1].0) } else { times[qi - 1] };
            let tb = tcur;
            tcur = ta;
            if !(tb > ta) { continue; }
            let (mut s, s1) = (-tb, -ta);
            if !(h > 0.0) || h > s1 - s { h = (1e-3 * (s1 - s)).max(1e-12 * s1.abs().max(1.0)); }
            let mut steps = 0usize;
            while s < s1 {
                steps += 1;
                if steps > MAX_STEPS { return false; }
                // never across a forward step's start: inside one step x(t) is one polynomial, smooth; across its
                // ends only continuous (and across an event not even that), and the error estimate would reject
                // step after step at the kink. Every evaluation of this step uses that step's polynomial
                let tc = -s;
                let fi = traj.step_below(tc);
                let fwd_start = if fi > 0 { traj.t[fi - 1] } else { f64::NEG_INFINITY };
                let send = if fwd_start < tc && -fwd_start < s1 { -fwd_start } else { s1 };
                let clipped = s + h >= send;
                let hh = if clipped { send - s } else { h };
                // F and its time derivative at the step start; the Newton matrix fac I - J^T from J there
                feval!(fi, s, &lam, &mut f0);
                let fac = 1.0 / (hh * GAM);
                if !self.factor(ev, fac, jf, pivf, lo, up) { h *= 0.25; continue; }
                // dF/ds by a difference whose step does not shrink with h (a rejected step would otherwise make it
                // rounding noise, and the noise more rejections). Rodas4 needs it: without it Bachmann's backward
                // runs took 20 times the steps
                // (and within this forward step: across its start lies another polynomial, or an event)
                let eps = (1e-6 * s.abs().max(1.0)).min(0.25 * (send - s));
                feval!(fi, s + eps, &lam, &mut fx);
                for (a, &b) in fx.iter_mut().zip(&f0) { *a = (*a - b) / eps; }
                for i in 0..nx { k[0][i] = f0[i] + hh * D[0] * fx[i]; }
                sparse_solve_t(pivf, lo, up, &mut k[0]);
                let mut ok = k[0].iter().all(|v| v.is_finite());
                for st in 1..6 {
                    if !ok { break; }
                    yn.copy_from_slice(&lam);
                    for j in 0..st { let a = A[st - 1][j]; for (o, &v) in yn.iter_mut().zip(&k[j]) { *o += a * v; } }
                    feval!(fi, s + CT[st] * hh, &yn, &mut dy);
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
                    traj.interp_step(fi, nx, tq, &mut x);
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
