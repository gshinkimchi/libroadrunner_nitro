//! Time courses: the batch driver and the native time-course driver (BDF / Rodas4, events, outputs).
use super::*;
use rayon::prelude::*;

/// Raw output buffer shared across threads; each sample writes its own disjoint row.
pub struct Rows { p: *mut f64, stride: usize }
unsafe impl Sync for Rows {}
unsafe impl Send for Rows {}
impl Rows {
    pub fn new(v: &mut [f64], stride: usize) -> Rows { Rows { p: v.as_mut_ptr(), stride } }
    /// SAFETY: callers use each row index from exactly one thread, within the buffer's bounds.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn row(&self, i: usize) -> &mut [f64] {
        std::slice::from_raw_parts_mut(self.p.add(i * self.stride), self.stride)
    }
}

impl Model {
    /// Write the requested output registers at (w.s, t) into row.
    pub fn record(&self, w: &mut Work, t: f64, outs: &[u32], row: &mut [f64]) {
        self.record_y(&w.hist, &mut w.ra, &w.s, t, outs, row);
    }

    pub(super) fn record_y(&self, hs: &Hist, ra: &mut [f64], y: &[f64], t: f64, outs: &[u32], row: &mut [f64]) {
        let (nx, tr) = (self.nx, self.nx + self.pnames.len()); // time register; params sit in between
        if self.dly.is_empty() && outs.iter().all(|&r| (r as usize) <= tr) { // states, parameters, time: no tape run
            for (o, &r) in row.iter_mut().zip(outs) {
                let r = r as usize;
                *o = if r < nx { y[r] } else if r == tr { t } else { ra[r] };
            }
        } else {
            self.aux_at(hs, ra, y, t);
            for (o, &r) in row.iter_mut().zip(outs) { *o = ra[r as usize]; }
        }
    }

    // ------------------------------------------------------------ batches

    /// Run `f(work, sample index)` over n samples in parallel with per-thread workspaces.
    pub fn par<F: Fn(&mut Work, usize) + Sync + Send>(&self, n: usize, f: F) {
        (0..n).into_par_iter().with_min_len(4).for_each_init(|| self.work(), |w, i| f(w, i));
    }

    /// Time course over `times` from the loaded state, writing outputs `outs` (registers) per time
    /// into out (len(times) x len(outs)). BDF below BDF_BELOW_RTOL, Rodas4 otherwise (w.stats counts
    /// steps). Adaptive steps are clipped only at the end time and at event times; output points in
    /// between come from the solver's dense output. Events fire with
    /// roadrunner semantics; output points at an event time report the post-event state.
    /// On success w.s / params hold the final state.
    pub fn simulate(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64]) -> bool {
        self.events_reset(w);
        self.simulate_cont(w, times, rtol, atol, outs, out)
    }

    /// `simulate` keeping the event state (trigger values, pending delayed events) in `w`, as a
    /// roadrunner simulate call that continues from the previous one.
    pub fn simulate_cont(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64]) -> bool {
        self.simulate_until(w, times, rtol, atol, outs, out, None)
    }

    /// One accepted native integration step, stopping early at an event.
    pub(crate) fn integrate_one(&self, w: &mut Work, t: f64, end: f64, rtol: f64, h: &mut f64) -> Option<f64> {
        let mut reached = t;
        self.simulate_until(w, &[t, end], rtol, 1.0, &[], &mut [], Some((&mut reached, h))).then_some(reached)
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_until(&self, w: &mut Work, times: &[f64], rtol: f64, atol: f64, outs: &[u32], out: &mut [f64],
                      step_out: Option<(&mut f64, &mut f64)>) -> bool {
        if times.is_empty() || out.len() < times.len() * outs.len() { return false; }
        crate::rand::seed(w.rng.next_u64()); // distrib draws
        w.rows.0.clear();
        w.rows.1.clear();
        if self.alg.contains(&true) { return self.simulate_dae(w, times, rtol, atol, outs, out, step_out.map(|(t, _)| t)); }
        let (no, nt) = (outs.len(), times.len());
        let ev = self.has_events() || !self.comps.is_empty(); // events, or switches in rate laws to stop at
        let tend = times[nt - 1];
        let mut t = times[0];
        // Prefer the one-step method in nonstiff mode. The stiff default uses BDF at tight
        // tolerances, or whenever a lower BDF order was explicitly requested.
        let sens = w.sens.is_some(); // forward sensitivities ride on the BDF steps: BDF only
        let mut bdf = sens || (!w.ctl.nonstiff && (rtol < BDF_BELOW_RTOL || (1..BDF_MAX).contains(&w.ctl.max_order)));
        let dl = !self.dly.is_empty(); // delay(): one-step Rodas4, steps no longer than the shortest delay
        if dl { bdf = false; }
        let bdf0 = bdf;
        let mut h = step_out.as_ref().map_or(0.0, |(_, h)| **h);
        if h == 0.0 { w.bdf.order = 0; }
        if ev {
            match self.events_at(w, t) {
                None => return false,
                Some(true) => w.bdf.order = 0,
                Some(false) => {}
            }
        }
        if dl && w.hist.t.last().is_none_or(|&x| x < t) { self.hist_push(w, t); }
        let (mut q, mut n) = (0, 0); // n: steps since the last output
        if !self.push_row(w, t, outs) { return true; }
        for _ in 0..MAX_STEPS * 10 {
            // times[q] < t only for an output at a breakpoint, two ulps behind the clock
            while q < nt && times[q] <= t {
                self.record(w, times[q], outs, &mut out[q * no..(q + 1) * no]);
                if let Some(st) = w.sens.as_deref_mut() { st.record_current(q); }
                q += 1;
                n = 0;
            }
            if q == nt { return true; }
            n += 1;
            if n > w.ctl.step_limit() { return false; }
            let mut t1 = self.next_event_time(w, tend);
            if self.eq_trig && q < nt && times[q] > t { t1 = t1.min(times[q]); }
            // a time breakpoint b: the step stops just short of it (at b itself `time >= 21` is already true, and a
            // step ending there sees the switched rates at its end and never passes its error test); the clock then
            // moves two ulps on, past the switch for > and >= alike, and the integrator restarts (see below)
            let mut brk = f64::NAN;
            if !self.tbreak.is_empty() {
                let Work { ra, s, hist, .. } = w;
                self.aux_at(hist, ra, s, t);
                let after = t + 1e-14 * t.abs().max(1.0);
                for &r in &self.tbreak {
                    let b = ra[r as usize];
                    if b > after && b.next_down() < t1 { t1 = b.next_down(); brk = t1; }
                }
            }
            // Clip at the delay boundary even when the solver's requested minimum is larger.
            if dl {
                let cap = self.delay_cap(w, t);
                if h > cap { h = cap; }
                if w.ctl.hmin > cap || (h == 0.0 && w.ctl.h0 > cap) { t1 = t1.min(t + cap); }
            }
            let mut step = if bdf { self.bdf_step(w, t, t1, rtol, atol) } else { self.step(w, t, t1, &mut h, rtol, atol) };
            if step.is_none() && bdf && !sens { // BDF gave up (e.g. loose atol on a near-singular system): Rodas4 from here
                bdf = false;
                w.stats[3] += 1;
                step = self.step(w, t, t1, &mut h, rtol, atol);
            }
            let Some(tn) = step else {
                // stalled just short of a switch: every trial step across it was rejected (its jump h * df fails the
                // error test when the state it feeds is near 0, and switches are only checked after accepted steps).
                // Cross with an Euler step of a few ulps to just past the switch, then restart there
                let Some(tx) = self.cross_switch(w, t) else { return false };
                if let Some(tr) = w.traj.as_deref_mut() { tr.broken = true; } // an Euler step: no interpolant
                if sens { self.sens_jump(w, t, tx, true); } // w.f0: the rates before the crossing
                t = tx;
                bdf = bdf0;
                w.bdf.order = 0;
                h = 0.0;
                n = 0;
                if ev && self.events_at(w, t).is_none() { return false; }
                self.hist_push(w, t);
                if !self.push_row(w, t, outs) { return true; }
                continue;
            };
            let mut te = tn;
            let mut cross = f64::NAN; // sensitivities: the time just before a switch crossed in this step
            let mut quiet = false; // no trigger or switch changed in this step
            if ev {
                let Work { ra, s, prev, prevc, hist, .. } = w;
                if self.changed(hist, ra, prev, prevc, s, tn) { te = self.locate(w, t, tn, bdf); cross = w.loc_lo; } else { quiet = true; }
                // An event located within root-finding precision after an output time, with its trigger already
                // true there (`time >= 15` with an output at 15), happens at that output time: the output reports
                // the post-event state, as libroadrunner and COPASI do, not the state just before it.
                let p = q + times[q.min(nt)..].partition_point(|&x| x < te); // the last output time before te: p - 1
                if p > q && times[p - 1] > t && te - times[p - 1] <= 4e-12 * tn.abs().max(tn - t) {
                    let tq = times[p - 1];
                    if bdf { self.bdf_interp(w, tq) } else { self.dense_coef(w); self.interp(w, (tq - t) / (tn - t)) }
                    let Work { yn, ra, prev, prevc, hist, .. } = w;
                    if self.changed(hist, ra, prev, prevc, yn, tq) { te = tq; }
                }
            }
            if q < nt && times[q] < te && !w.ctl.multi { // interior output points from the dense output
                if !bdf { self.dense_coef(w); }
                while q < nt && times[q] < te {
                    if bdf { self.bdf_interp(w, times[q]) } else { self.interp(w, (times[q] - t) / (tn - t)) }
                    let Work { ra, yn, hist, sens: so, bdf: bb, .. } = w;
                    self.record_y(hist, ra, yn, times[q], outs, &mut out[q * no..(q + 1) * no]);
                    if let Some(st) = so.as_deref_mut() { st.record_interp(bb, self.nx, q, times[q]); }
                    q += 1;
                    n = 0;
                }
            }
            if te < tn && bdf { // state at the event from the interpolant; restart after it
                self.bdf_interp(w, te);
                w.s.copy_from_slice(&w.yn);
                if let Some(tr) = w.traj.as_deref_mut() { tr.truncate_last(te); } // the step's polynomial ends at te
                let Work { sens: so, bdf: bb, .. } = w;
                if let Some(st) = so.as_deref_mut() { st.interp_into_s(bb, self.nx, te); }
            } else if te < tn { // redo the step exactly up to the event
                w.s.copy_from_slice(&w.y0);
                let mut h2 = te - t;
                if !self.integrate(w, t, te, &mut h2, rtol, atol) { return false; }
            }
            t = te;
            // past a breakpoint: from b - 1 ulp to b + 1 ulp (a step starting before the switch carries a jump its
            // error test can only pass with a step under one ulp), then restart as after an event (one BDF step
            // across a whole pulse window evaluates the rates only at its end, and its error estimate misses the pulse)
            if t == brk { cross = brk; t = t.next_up().next_up(); w.bdf.order = 0; h = 0.0; }
            if sens && !cross.is_nan() { self.sens_jump(w, cross, t, false); }
            if w.traj.is_some() && !cross.is_nan() { self.record_crossing(w, cross, t); }
            self.hist_push(w, t);
            if !self.push_row(w, t, outs) { return true; } // variable steps: the row before the events
            // (nothing changed up to t = tn and nothing pending: events_at would only evaluate the triggers again)
            if ev && !(quiet && t == tn && w.pend.is_empty()) {
                let fired = match self.events_at(w, t) { None => return false, Some(f) => f };
                if fired || te < tn { w.bdf.order = 0; n = 0; }
                if dl { self.hist_push(w, t); } // the state after the events, at the same time
                if fired && !self.push_row(w, t, outs) { return true; } // and after them
            }
            while w.ctl.multi && q < nt && times[q] < t { // CV_ONE_STEP: state from the step past the output
                self.record(w, times[q], outs, &mut out[q * no..(q + 1) * no]);
                q += 1;
            }
            if let Some((time, next_h)) = step_out {
                *time = t;
                // A positive value also tells the next call to keep BDF history.
                *next_h = if bdf { tn - times[0] } else { h };
                return true;
            }
        }
        false
    }

    /// With ctl.var, a row of `outs` at t into w.rows (as libroadrunner's variable-step simulate);
    /// false when it has ctl.max_rows rows (0: no limit).
    pub(super) fn push_row(&self, w: &mut Work, t: f64, outs: &[u32]) -> bool {
        let Work { hist, ra, s, rows: (ts, ys), ctl, .. } = w;
        if !ctl.var { return true; }
        // output times strictly increase (as libroadrunner's): the row after an event, located at the
        // same time as the row before it, is taken the smallest step later
        let t = match ts.last() { Some(&last) if t <= last => last.next_up(), _ => t };
        ts.push(t);
        let n = ys.len();
        ys.resize(n + outs.len(), 0.0);
        self.record_y(hist, ra, s, t, outs, &mut ys[n..]);
        ctl.max_rows == 0 || ts.len() < ctl.max_rows
    }
}

#[cfg(test)]
mod tests {
    use crate::model::tests::*;

    #[test]
    fn run_entry_points_reject_bad_buffers() {
        let m = moiety();
        let mut w = m.work();
        m.load(&mut w, &[], &[]);
        assert!(!m.simulate(&mut w, &[], 1e-6, 1e-9, &[0], &mut []));
        assert!(!m.simulate(&mut w, &[0.0, 1.0], 1e-6, 1e-9, &[0, 1], &mut [0.0; 3]));
        assert!(!m.gillespie(&mut w, &[], 1, &[0], &mut []));
        assert!(!m.gillespie(&mut w, &[0.0, 1.0], 1, &[0, 1], &mut [0.0; 3]));
    }
}
