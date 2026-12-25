//! Events: trigger and switch detection, root location on the solvers' dense output, and event
//! execution (priorities, delays, persistence, sensitivity jumps).
use super::*;

/// A watched value (0 or 1 for a comparison, a whole number for floor and ceil) changed; NaN equals NaN.
pub(super) fn flipped(a: f64, b: f64) -> bool { a != b && !(a.is_nan() && b.is_nan()) }

impl Model {
    // ------------------------------------------------------------ events

    /// Any trigger value at (s, t) differs from w.prev.
    pub(super) fn changed(&self, hs: &Hist, ra: &mut [f64], prev: &[bool], prevc: &[f64], s: &[f64], t: f64) -> bool {
        self.aux_at(hs, ra, s, t);
        self.events.iter().zip(prev).any(|(e, &p)| (ra[e.trig as usize] != 0.0) != p)
            || self.comps.iter().zip(prevc).any(|(&r, &p)| flipped(ra[r as usize], p))
    }

    /// At a point where the integrator stalls: if a watched comparison or event trigger flips within a tiny Euler
    /// step along the current derivative (up to 1e-9 relative in time), take that step (the state crosses the
    /// switch) and return its end time.
    pub(super) fn cross_switch(&self, w: &mut Work, t: f64) -> Option<f64> {
        if self.comps.is_empty() && self.events.is_empty() { return None; }
        let Work { rr, v, s, f0, yn, ra, prev, prevc, hist, .. } = w;
        self.rates_at(hist, rr, v, s, t);
        self.rhs(v, f0);
        let scale = t.abs().max(1.0);
        let mut flips = |d: f64, yn: &mut [f64]| {
            for ((y, &x), &f) in yn.iter_mut().zip(s.iter()).zip(f0.iter()) { *y = x + d * f; }
            yn.iter().all(|x| x.is_finite()) && self.changed(hist, ra, prev, prevc, yn, t + d)
        };
        let (mut lo, mut hi) = (0.0, 16.0 * f64::EPSILON * scale);
        while !flips(hi, yn) { // double until the switch is bracketed
            lo = hi;
            hi *= 2.0;
            if hi > 1e-9 * scale { return None; }
        }
        // then just past it: beyond the switch the Euler step follows the old branch, so overshoot costs accuracy
        while hi - lo > 4.0 * f64::EPSILON * scale {
            let mid = 0.5 * (lo + hi);
            if flips(mid, yn) { hi = mid } else { lo = mid }
        }
        flips(hi, yn);
        s.copy_from_slice(yn);
        Some(t + hi)
    }

    /// Earliest trigger change inside the last step (ta, tb]: bisection on the active solver's dense output
    /// to ~1e-12 relative in time. Returns the first time at which a trigger has changed.
    pub(super) fn locate(&self, w: &mut Work, ta: f64, tb: f64, bdf: bool) -> f64 {
        if !bdf { self.dense_coef(w); }
        let tol = 1e-12 * tb.abs().max(tb - ta) / (tb - ta);
        let (mut lo, mut hi) = (0.0, 1.0);
        while hi - lo > tol {
            let th = 0.5 * (lo + hi);
            if bdf { self.bdf_interp(w, ta + th * (tb - ta)) } else { self.interp(w, th) }
            let Work { yn, ra, prev, prevc, hist, .. } = w;
            if self.changed(hist, ra, prev, prevc, yn, ta + th * (tb - ta)) { hi = th } else { lo = th }
        }
        w.loc_lo = ta + lo * (tb - ta);
        if hi == 1.0 { tb } else { ta + hi * (tb - ta) }
    }

    /// Event state: (trigger value per event, pending (time, event, values fixed at trigger time)).
    pub fn event_state(&self, w: &Work) -> (Vec<bool>, Vec<(f64, usize, Vec<f64>)>) { (w.prev.clone(), w.pend.clone()) }

    pub fn set_event_state(&self, w: &mut Work, prev: Vec<bool>, pend: Vec<(f64, usize, Vec<f64>)>) -> Result<(), String> {
        let ne = self.events.len();
        if prev.len() != ne || pend.iter().any(|p| p.1 >= ne || !(p.2.is_empty() || p.2.len() == self.events[p.1].asg.len())) {
            return Err("event state does not match this model".into());
        }
        w.prev = prev;
        w.pend = pend;
        Ok(())
    }

    /// Every event's trigger value at the state in w and time t (as the trigger state a later run continues from).
    pub fn trigger_values(&self, w: &mut Work, t: f64) -> Vec<bool> {
        let Work { ra, s, hist, .. } = w;
        self.aux_at(hist, ra, s, t);
        self.events.iter().map(|ev| ra[ev.trig as usize] != 0.0).collect()
    }

    /// Reset event bookkeeping for a run starting at t0 (trigger state before t0 = initialValue).
    pub fn events_reset(&self, w: &mut Work) {
        w.hist.clear(); // a fresh run: delay() sees the initial state before it
        w.pend.clear();
        for (p, e) in w.prev.iter_mut().zip(&self.events) { *p = e.init; }
    }

    /// Process trigger transitions and execute due events at time t, one at a time by priority
    /// (ties: document order), re-evaluating triggers after each (cascades, persistence).
    /// Returns None if a cascade does not terminate, else whether any event executed.
    pub(super) fn events_at(&self, w: &mut Work, t: f64) -> Option<bool> {
        let nx = self.nx;
        let Work { rr, rf, ra, s, prev, prevc, pend, tmp, hist, rng, v, f0, yn, dy, sens, traj, .. } = w;
        let mut fired = false;
        for _ in 0..10_000 {
            self.aux_at(hist, ra, s, t);
            for (p, &r) in prevc.iter_mut().zip(&self.comps) { *p = ra[r as usize]; }
            for (e, ev) in self.events.iter().enumerate() {
                let cur = ra[ev.trig as usize] != 0.0;
                if cur && !prev[e] {
                    let d = ev.delay.map_or(0.0, |r| ra[r as usize]);
                    let vals = if ev.uvftt { ev.asg.iter().map(|&(_, r)| ra[r as usize]).collect() } else { vec![] };
                    pend.push((t + d, e, vals));
                } else if !cur && prev[e] && !ev.persistent {
                    pend.retain(|p| p.1 != e);
                }
                prev[e] = cur;
            }
            let pr = |e: usize| self.events[e].prio.map_or(0.0, |r| ra[r as usize]);
            let due: Vec<usize> = (0..pend.len()).filter(|&i| pend[i].0 <= t).collect();
            if due.is_empty() {
                // CVODE deactivates a root function that is exactly 0 at a restart until it leaves 0. Likewise an
                // event whose assignments leave the state on a trigger's boundary (`at V < 0: V = 0` while V' < 0)
                // counts that trigger as still true: it must turn false, then true again, to fire. Otherwise it
                // fires again at every step from then on, ever shorter (BIOMD0000000711)
                if fired {
                    self.rates_at(hist, rr, v, s, t);
                    self.rhs(v, f0);
                    let dt = 1e-12 * t.abs().max(1.0);
                    for ((y, &x), &d) in yn.iter_mut().zip(s.iter()).zip(f0.iter()) { *y = x + dt * d; }
                    self.aux_at(hist, ra, yn, t + dt);
                    for (e, ev) in self.events.iter().enumerate() { if ra[ev.trig as usize] != 0.0 { prev[e] = true; } }
                    self.aux_at(hist, ra, s, t); // registers back at (s, t)
                }
                return Some(fired);
            }
            let top = due.iter().map(|&i| pr(pend[i].1)).fold(f64::NEG_INFINITY, f64::max);
            let tied: Vec<usize> = due.into_iter().filter(|&i| pr(pend[i].1) == top || top.is_nan()).collect();
            // equal explicit priorities: uniformly random (SBML L3); otherwise document order
            let i = if tied.len() > 1 && tied.iter().all(|&i| self.events[pend[i].1].prio.is_some()) {
                tied[((rng.unif() * tied.len() as f64) as usize).min(tied.len() - 1)]
            } else {
                *tied.iter().min_by(|&&a, &&b| pend[a].1.cmp(&pend[b].1).then(a.cmp(&b))).unwrap()
            };
            let (_, e, vals) = pend.remove(i);
            let ev = &self.events[e];
            // sensitivities: the derivatives of the assigned values and the rates f- before the assignments, at
            // the state before them (yn)
            // (assignment derivatives, volume-formula derivatives of rescaled states) of this event, before it
            let mut jump: Option<(Vec<(u32, u32, f64)>, Vec<(u32, u32, f64)>)> = None;
            if let Some(st) = sens.as_deref_mut() {
                let np = self.pnames.len();
                self.rates_at(hist, rr, v, s, t);
                self.rhs(v, f0);
                yn.copy_from_slice(s);
                let setup = st.setup.clone();
                st.swr[..nx].copy_from_slice(s);
                st.swr[nx..nx + np].copy_from_slice(&rr[nx..nx + np]);
                st.swr[nx + np] = t;
                setup.sw.run(&mut st.swr);
                let off = self.comps.len() + setup.sw_at.len();
                let roff = off + setup.ev_at.len();
                jump = Some((setup.ev_at.iter().enumerate().filter(|(_, &(ee, _, _))| ee as usize == e)
                    .map(|(m, &(_, a, what))| (a, what, st.swr[setup.sw.outs[off + m] as usize])).collect(),
                    setup.rs_at.iter().enumerate().filter(|(_, &(ee, _, _))| ee as usize == e)
                    .map(|(m, &(_, a, what))| (a, what, st.swr[setup.sw.outs[roff + m] as usize])).collect()));
            }
            // adjoint: the event and the state before it (the backward pass undoes it); what it cannot undo
            if let Some(tr) = traj.as_deref_mut() {
                if ev.delay.is_some() || !ev.rescale.is_empty() { tr.broken = true; }
                let np = self.pnames.len();
                tr.push_event(t, e, s, &rr[nx..nx + np]);
            }
            tmp.clear();
            if ev.uvftt { tmp.extend(vals) } else { tmp.extend(ev.asg.iter().map(|&(_, r)| ra[r as usize])) }
            let vold: Vec<f64> = ev.rescale.iter().map(|&(_, r)| ra[r as usize]).collect(); // ponytail: allocates per event
            let mut par = false;
            for ((&(tg, _), &x), dv) in ev.asg.iter().zip(tmp.iter()).zip(&ev.div) {
                let x = dv.map_or(x, |r| x / ra[r as usize]);
                let tg = tg as usize;
                if tg < nx { s[tg] = x } else { rr[tg] = x; rf[tg] = x; ra[tg] = x; par = true }
            }
            if par { self.rates.prep(rr); self.full.prep(rf); self.aux.prep(ra); }
            let mut vnew: Vec<f64> = vec![];
            if !ev.rescale.is_empty() {
                self.aux_at(hist, ra, s, t);
                vnew.extend(ev.rescale.iter().map(|&(_, r)| ra[r as usize]));
                for (&(i, _), (&v0, &v1)) in ev.rescale.iter().zip(vold.iter().zip(&vnew)) { s[i as usize] *= v0 / v1; }
            }
            // sensitivities jump. Every state's total derivative just after the assignments, u: an assigned state
            // h_x (s- + f- dtau) + h_p c- + h_t dtau, the others s- + f- dtau, with dtau the shift of the event time
            // when a crossing triggered it here (0 for an event at a fixed time). An assigned direction parameter
            // ks[q] (constant until the next event) takes c+[q] the same way. All from the values before the event
            // (SBML: assignments see the old values). A state the event rescales (a resized compartment keeps its
            // amount: x+ = x_a v0 / V+) takes u v0/V+ + x_a (dv0/V+ - v0 dV+/V+^2), dv0 from the volume formula
            // before the event, dV+ after it (with c+). Finally s+ = u - f+ dtau.
            if let (Some((d, rpre)), Some(st)) = (jump, sens.as_deref_mut()) {
                self.rates_at(hist, rr, v, s, t);
                self.rhs(v, dy);
                // each target: Ok(state index) or Err(its column q in c; None if not a direction parameter)
                let targets: Vec<Result<usize, Option<usize>>> = ev.asg.iter().map(|&(tg, _)| {
                    let tg = tg as usize;
                    if tg < nx { Ok(tg) } else { Err(st.setup.ks.iter().position(|&k| k == tg - nx)) }
                }).collect();
                // volume-formula derivatives after the event (new parameters, rescaled state)
                let rpost: Vec<(u32, u32, f64)> = if ev.rescale.is_empty() { vec![] } else {
                    let (np, setup) = (self.pnames.len(), st.setup.clone());
                    st.swr[..nx].copy_from_slice(s);
                    st.swr[nx..nx + np].copy_from_slice(&rr[nx..nx + np]);
                    st.swr[nx + np] = t;
                    setup.sw.run(&mut st.swr);
                    let roff = self.comps.len() + setup.sw_at.len() + setup.ev_at.len();
                    setup.rs_at.iter().enumerate().filter(|(_, &(ee, _, _))| ee as usize == e)
                        .map(|(m, &(_, a, what))| (a, what, st.swr[setup.sw.outs[roff + m] as usize])).collect()
                };
                let use_dt = st.dtau_t == t;
                let (mut nv, mut u, mut dv0) = (vec![0.0; targets.len()], vec![0.0; nx], vec![0.0; ev.rescale.len()]);
                for f in 0..st.nd {
                    let dtau = if use_dt { st.dtau[f] } else { 0.0 };
                    let base = f * nx;
                    // derivative of a formula before the event from its (what, value) entries
                    let pre = |what: u32, dv: f64, st: &SensState| match what {
                        u32::MAX => dv * dtau,
                        i if (i as usize) < nx => dv * (st.s[base + i as usize] + f0[i as usize] * dtau),
                        k => dv * st.c[f * st.nk + (k as usize - nx)],
                    };
                    nv.fill(0.0);
                    for &(a, what, dv) in &d { nv[a as usize] += pre(what, dv, st); }
                    dv0.fill(0.0);
                    for &(a, what, dv) in &rpre { dv0[a as usize] += pre(what, dv, st); }
                    for j in 0..nx { u[j] = st.s[base + j] + f0[j] * dtau; }
                    for (a, tg) in targets.iter().enumerate() {
                        match tg {
                            Ok(i) => u[*i] = nv[a],
                            Err(Some(q)) => st.c[f * st.nk + q] = nv[a],
                            // a parameter outside the directions whose new value depends on them: its derivative
                            // cannot be carried (the directions must include every assigned parameter)
                            Err(None) => if nv[a] != 0.0 { st.failed = true; },
                        }
                    }
                    for (a, &(i, _)) in ev.rescale.iter().enumerate() {
                        let (i, v0, v1) = (i as usize, vold[a], vnew[a]);
                        let mut dv1 = 0.0;
                        for &(_, what, dv) in rpost.iter().filter(|r| r.0 as usize == a) {
                            dv1 += match what {
                                u32::MAX => dv * dtau,
                                // a volume depending on a state would make the jump implicit: not carried
                                k if (k as usize) < nx => { if dv != 0.0 { st.failed = true; } 0.0 }
                                k => dv * st.c[f * st.nk + (k as usize - nx)],
                            };
                        }
                        let xa = s[i] * v1 / v0; // the value after the assignments, before the rescaling
                        u[i] = u[i] * v0 / v1 + xa * (dv0[a] / v1 - v0 * dv1 / (v1 * v1));
                    }
                    for j in 0..nx { st.s[base + j] = u[j] - dy[j] * dtau; }
                }
            }
            fired = true;
        }
        None
    }

    /// Does any event trigger or tracked comparison differ from its last accepted value?
    pub(crate) fn trigger_changed(&self, w: &mut Work, y: &[f64], t: f64) -> bool {
        self.changed(&w.hist, &mut w.ra, &w.prev, &w.prevc, y, t)
    }

    /// Limit a step to the next scheduled event execution.
    pub(crate) fn next_event_time(&self, w: &Work, end: f64) -> f64 {
        w.pend.iter().fold(end, |t, p| t.min(p.0))
    }

    pub(crate) fn event_roots(&self, w: &mut Work, t: f64) -> Vec<f64> {
        self.aux_at(&w.hist, &mut w.ra, &w.s, t);
        self.events.iter().map(|e| if w.ra[e.trig as usize] != 0.0 { 1.0 } else { -1.0 }).collect()
    }

    /// Is any event trigger true at (w.s, t)?
    pub fn any_trigger(&self, w: &mut Work, t: f64) -> bool {
        let Work { ra, s, hist, .. } = w;
        self.aux_at(hist, ra, s, t);
        self.events.iter().any(|e| ra[e.trig as usize] != 0.0)
    }

    /// Process trigger transitions and execute due events at t (as `simulate` does between steps).
    /// None if a cascade does not terminate, else whether any event executed.
    pub fn apply_events(&self, w: &mut Work, t: f64) -> Option<bool> { self.events_at(w, t) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::*;

    #[test]
    fn events_and_rate_rules() {
        let ev = |trig: &str, asg: &[(&str, &str)]| EventDef { trigger: trig.into(), delay: None, priority: None,
            assign: asg.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            initial_value: true, persistent: true, use_trigger_values: true, div: vec![], rescale: vec![] };
        // S < 5 -> S = 10, and p counts firings; p' rate rule-free parameter
        let m = decay(Rules { events: vec![ev("S < 5", &[("S", "10"), ("p", "p + 1")])], ..Default::default() });
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let t = [0.0, 2f64.ln() + 0.1, 3.0 * 2f64.ln() + 0.1];
        let outs = m.output_regs(&s(&["S", "p", "R"])).unwrap();
        let mut out = vec![0.0; 9];
        assert!(m.simulate(&mut w, &t, 1e-10, 1e-12, &outs, &mut out));
        let ex = 10.0 * (-0.1f64).exp();
        for (a, b) in [(out[3], ex), (out[4], 1.0), (out[6], ex), (out[7], 3.0), (out[8], ex)] {
            assert!((a - b).abs() < 1e-7, "{out:?}");
        }
        // rate rule on parameter p' = 2*time + k*0, steady state rejects (no steady state), simulate exact
        let m = decay(Rules { rate: vec![("p".into(), "2*time".into())], assign: vec![("q".into(), "p*S".into())], ..Default::default() });
        assert_eq!(m.state_ids, s(&["S", "p"]));
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        let outs = m.output_regs(&s(&["p", "q"])).unwrap();
        let mut out = vec![0.0; 4];
        assert!(m.simulate(&mut w, &[0.0, 1.5], 1e-10, 1e-12, &outs, &mut out));
        assert!((out[2] - 2.25).abs() < 1e-9 && (out[3] - 2.25 * 10.0 * (-1.5f64).exp()).abs() < 1e-7, "{out:?}");
        let mut j = vec![0.0; 4];
        m.jacobian(&mut w, 0.0, &mut j);
        assert_eq!(j, vec![-1.0, 0.0, 0.0, 0.0]);
    }
}
