//! Parameter estimation (spec: "Spec: parameter estimation in roadrunner_nitro", stage 1).
//!
//! - `problem`: problem definition (the native API; PEtab import produces the same `ProblemDef`), compiled once;
//!   negative log-likelihood, gradient, residuals and residual Jacobian with exact forward sensitivities.
//! - `trf`: trust-region reflective least squares with bounds.
//! - `optimize`: Latin hypercube multistart, global then local, and Fisher-information intervals.
//! - `global`: particle swarm (SPSO-2011), differential evolution (DE/rand/1/bin) and SHADE.
//! - `profile`: profile likelihood intervals and identifiability.
//! - `bootstrap`: nonparametric and parametric bootstrap, percentile intervals.
//! - `predict`: chosen outputs at chosen times, linearized and ensemble prediction bands.
pub mod bootstrap;
pub mod global;
pub mod laplace;
pub mod lbfgsb;
pub mod lm;
pub mod nm;
pub mod nuts;
pub mod optimize;
pub mod petab;
pub mod petab2;
pub mod predict;
pub mod problem;
pub mod profile;
pub mod sample;
#[cfg(feature = "python")]
pub mod py;
pub mod trf;

pub use bootstrap::{bootstrap, refit, Bootstrap, BootstrapOptions, Kind, Replicate};
pub use global::{Global, GlobalOptions, GlobalResult};
pub use predict::{PredPoint, Prediction};
pub use optimize::{fisher, fisher_dof, interval_multiplier, t_quantile, fit, fit_observed, EvalProgress, FitOptions, FitResult, Fisher, GlobalSummary, Method, StartResult};
pub use laplace::{hessian, laplace, Laplace};
pub use sample::{sample, ParamSummary, SampleOptions, SampleProgress, SampleState, Sampler, Samples};
pub use profile::{profile, End, ParamProfile, ProfileOptions, ProfilePoint, Profiles};
pub use problem::{Data, Eval, Gradient, LazyProblem, Measurement, Prior, PriorKind, Noise, ObservableDef, ParamDef, Problem, ProblemDef, Scale, Value};

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    fn sbml(ant: &str) -> String { antimony::sbml::write_sbml(&antimony::parse(ant).document) }

    fn par(id: &str, scale: Scale, lb: f64, ub: f64, nominal: f64, estimate: bool) -> ParamDef {
        ParamDef { id: id.into(), scale, lb, ub, nominal, estimate, prior: None }
    }
    fn obs(id: &str, f: &str, noise: &str, dist: Noise, tr: Scale) -> ObservableDef {
        ObservableDef { id: id.into(), formula: f.into(), noise_formula: noise.into(), noise: dist, transform: tr }
    }

    const DECAY: &str = "model decay
        compartment C = 1
        species S1 in C, S2 in C
        J1: S1 -> S2; k1*S1
        J2: S2 -> ; k2*S2
        S1 = 10; S2 = 0
        k1 = 0.5; k2 = 0.2
    end";

    /// Analytic S1, S2 of DECAY.
    fn decay(t: f64, s10: f64, k1: f64, k2: f64) -> (f64, f64) {
        let a = s10 * (-k1 * t).exp();
        (a, s10 * k1 / (k2 - k1) * ((-k1 * t).exp() - (-k2 * t).exp()))
    }

    const TIMES: [f64; 8] = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0];

    /// Three conditions: the model as is, S1(0) estimated, k2 fixed to 0.3. Observables: S1 (lin), scale * S2
    /// (log10). Data from k1 = 0.4, k2 = 0.25, scale = 3, S1_0 (condition 2) = 20, with a small deterministic
    /// perturbation.
    fn decay_problem(perturb: f64) -> ProblemDef {
        let (k1, k2, sc, s2) = (0.4, 0.25, 3.0, 20.0);
        let mut meas = vec![];
        for (c, s10, kk2) in [("c1", 10.0, k2), ("c2", s2, k2), ("c3", 10.0, 0.3)] {
            for (q, &t) in TIMES.iter().enumerate() {
                let (a, b) = decay(t, s10, k1, kk2);
                let e = perturb * ((q as f64 * 1.7 + c.len() as f64).sin());
                meas.push(Measurement { condition: c.into(), observable: "obsA".into(), time: t, value: a + e, ..Default::default() });
                if t > 0.0 { meas.push(Measurement { condition: c.into(), observable: "obsB".into(), time: t, value: sc * b * (1.0 + 0.1 * e), ..Default::default() }); }
            }
        }
        ProblemDef {
            sbml: sbml(DECAY),
            params: vec![
                par("k1", Scale::Log10, 1e-3, 1e2, 0.5, true),
                par("k2", Scale::Log10, 1e-3, 1e2, 0.2, true),
                par("scale", Scale::Log, 0.1, 10.0, 2.0, true),
                par("S1_init", Scale::Lin, 1.0, 50.0, 15.0, true),
                par("sigma", Scale::Lin, 0.0, 1.0, 0.1, false),
            ],
            conditions: vec![
                ("c1".into(), vec![]),
                ("c2".into(), vec![("S1".into(), Value::Par("S1_init".into()))]),
                ("c3".into(), vec![("k2".into(), Value::Num(0.3))]),
            ],
            observables: vec![obs("obsA", "S1", "sigma", Noise::Normal, Scale::Lin), obs("obsB", "scale*S2", "0.05", Noise::Normal, Scale::Log10)],
            measurements: meas,
            ..Default::default()
        }
    }

    #[test]
    fn residual_table_matches_analytic_solution() {
        // lin and log10 observables: data minus model, standardized on the transformed scale, the negative of the
        // least-squares residuals
        let mut p = Problem::new(decay_problem(0.02)).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        let theta = [0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0];
        let t = p.residual_table(&theta).unwrap();
        let e = p.evaluate(&theta, false, true).unwrap();
        assert_eq!(t.len(), p.measurements.len());
        for (q, ms) in p.measurements.iter().enumerate() {
            let (s10, k2) = match ms.condition.as_str() { "c2" => (12.0, 0.15), "c3" => (10.0, 0.3), _ => (10.0, 0.15) };
            let (a, b) = decay(ms.time, s10, 0.6, k2);
            let (y, sig) = if ms.observable == "obsA" { (a, 0.1) } else { (2.5 * b, 0.05) };
            let [m, ys, s, r, z] = t[q];
            assert_eq!(m, ms.value);
            assert!((ys - y).abs() < 1e-7 * y.abs().max(1.0), "simulation {q}: {ys} vs {y}");
            assert_eq!(s, sig);
            assert!((r - (ms.value - ys)).abs() < 1e-15 * ms.value.abs().max(1.0));
            assert!((z + e.res[q]).abs() < 1e-12 * z.abs().max(1.0), "standardized {q}: {z} vs {}", -e.res[q]);
        }
        // not least squares (sigma estimated): still defined, standardized by the estimated sigma
        let mut def = decay_problem(0.02);
        def.params[4].estimate = true;
        let p = Problem::new(def).unwrap();
        assert!(!p.least_squares);
        let t = p.residual_table(&[0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0, 0.2]).unwrap();
        for (q, ms) in p.measurements.iter().enumerate() {
            if ms.observable == "obsA" {
                assert_eq!(t[q][2], 0.2);
                assert!((t[q][4] - t[q][3] / 0.2).abs() < 1e-12);
            }
        }
    }

    fn fd_check(p: &Problem, theta: &[f64], tol: f64) {
        let e = p.evaluate(theta, true, p.least_squares).unwrap();
        let n = theta.len();
        for f in 0..n {
            let h = 1e-5 * theta[f].abs().max(1.0);
            let mut tp = theta.to_vec();
            tp[f] += h;
            let ep = p.evaluate(&tp, false, p.least_squares).unwrap();
            tp[f] -= 2.0 * h;
            let em = p.evaluate(&tp, false, p.least_squares).unwrap();
            let fd = (ep.nllh - em.nllh) / (2.0 * h);
            assert!((e.grad[f] - fd).abs() < tol * (1.0 + fd.abs()), "gradient {f}: {} vs {fd}", e.grad[f]);
            if p.least_squares {
                for i in 0..e.res.len() {
                    let fd = (ep.res[i] - em.res[i]) / (2.0 * h);
                    let a = e.jac[i * n + f];
                    assert!((a - fd).abs() < tol * (1.0 + fd.abs()), "jacobian ({i}, {f}): {a} vs {fd}");
                }
            }
        }
    }

    #[test]
    fn objective_matches_analytic_solution() {
        let mut p = Problem::new(decay_problem(0.02)).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        assert!(p.least_squares);
        let theta = [0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0];
        let e = p.evaluate(&theta, false, true).unwrap();
        let mut nllh = 0.0;
        for (q, ms) in p.measurements.iter().enumerate() {
            let (s10, k2) = match ms.condition.as_str() { "c2" => (12.0, 0.15), "c3" => (10.0, 0.3), _ => (10.0, 0.15) };
            let (a, b) = decay(ms.time, s10, 0.6, k2);
            let (r, sig, lj) = if ms.observable == "obsA" { (a - ms.value, 0.1, 0.0) } else {
                ((2.5 * b).log10() - ms.value.log10(), 0.05, (ms.value * std::f64::consts::LN_10).ln())
            };
            nllh += 0.5 * (2.0 * std::f64::consts::PI * sig * sig).ln() + lj + 0.5 * (r / sig).powi(2);
            assert!((e.res[q] - r / sig).abs() < 1e-6, "residual {q}: {} vs {}", e.res[q], r / sig);
        }
        assert!((e.nllh - nllh).abs() < 1e-6 * nllh.abs(), "{} vs {nllh}", e.nllh);
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut p = Problem::new(decay_problem(0.02)).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        fd_check(&p, &[0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0], 1e-5);
    }

    #[test]
    fn initial_assignment_and_volume() {
        // S1(0) = tot * frac by an initial assignment, compartment volume 2, a kinetic law in amount/time
        let ant = "model ia
            compartment C = 2
            species S1 in C, S2 in C
            J1: S1 -> S2; C*k1*S1/(Km + S1)
            J2: S2 -> ; k2*S2
            S1 = tot*frac; S2 = 0
            tot = 8; frac = 0.75; k1 = 1; Km = 2; k2 = 0.3
        end";
        let mut meas = vec![];
        for (q, &t) in TIMES.iter().enumerate() {
            meas.push(Measurement { condition: "a".into(), observable: "y".into(), time: t, value: 3.0 + 0.1 * q as f64, ..Default::default() });
            meas.push(Measurement { condition: "b".into(), observable: "y".into(), time: t, value: 2.0 + 0.2 * q as f64, ..Default::default() });
        }
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("tot", Scale::Log10, 1.0, 100.0, 8.0, true), par("k1", Scale::Log, 0.01, 10.0, 1.0, true),
                         par("Km", Scale::Lin, 0.1, 10.0, 2.0, true), par("frac_b", Scale::Lin, 0.1, 1.0, 0.5, true)],
            conditions: vec![("a".into(), vec![]), ("b".into(), vec![("frac".into(), Value::Par("frac_b".into()))])],
            observables: vec![obs("y", "S1 + 2*S2", "0.2", Noise::Normal, Scale::Lin)],
            measurements: meas,
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        let theta = [12f64.log10(), 0.8f64.ln(), 1.5, 0.4];
        fd_check(&p, &theta, 1e-5);
        // at t = 0 the observable is S1(0) = tot * frac: 12 * 0.75 in condition a, 12 * 0.4 in b
        let y = p.simulate_measurements(&theta).unwrap();
        assert!((y[0] - 9.0).abs() < 1e-12 && (y[1] - 4.8).abs() < 1e-12, "{y:?}");
    }

    #[test]
    fn laplace_and_estimated_noise() {
        let mut def = decay_problem(0.02);
        def.params[4].estimate = true; // sigma
        def.params[4].lb = 0.01;
        def.observables[1].noise = Noise::Laplace;
        let mut p = Problem::new(def).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        assert!(!p.least_squares);
        fd_check(&p, &[0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0, 0.2], 1e-5);
        assert!(fit(&p, &FitOptions { method: Method::LeastSquares, ..Default::default() }, None).is_err());
    }

    #[test]
    fn multistart_recovers_parameters() {
        let p = Problem::new(decay_problem(0.0)).unwrap();
        let o = FitOptions { n_starts: 12, seed: 7, ..Default::default() };
        let r = fit(&p, &o, None).unwrap();
        let b = r.best();
        let truth = [0.4f64.log10(), 0.25f64.log10(), 3f64.ln(), 20.0];
        for k in 0..4 { assert!((b.x[k] - truth[k]).abs() < 1e-4 * truth[k].abs().max(1.0), "{k}: {:?} vs {truth:?}", b.x); }
        // most starts find the optimum
        let hits = r.starts.iter().filter(|s| s.nllh - b.nllh < 1e-3).count();
        assert!(hits >= 6, "{hits} of 12 starts reached the optimum");
        // same seed, one thread: the same result to the last bit
        let r1 = fit(&p, &FitOptions { threads: 1, ..o.clone() }, None).unwrap();
        assert_eq!(r1.best().x, b.x);
        assert_eq!(r1.best().nllh.to_bits(), b.nllh.to_bits());
        let fi = fisher(&p, &b.x, 0.95).unwrap();
        assert!(fi.identifiable.iter().all(|&x| x));
        for k in 0..4 { assert!(fi.sd[k] > 0.0 && fi.sd[k] < 0.1 * truth[k].abs().max(1.0), "{:?}", fi.sd); }
    }

    #[test]
    fn global_then_local() {
        // each global method, then its 3 best distinct members polished: the multistart optimum, the same on 1 and
        // 4 threads; without polishing the members come back as the global method left them
        let p = Problem::new(decay_problem(0.0)).unwrap();
        let truth = [0.4f64.log10(), 0.25f64.log10(), 3f64.ln(), 20.0];
        for g in [Global::Pso, Global::De, Global::Shade] {
            let o = FitOptions { n_starts: 3, seed: 5, global: Some(g), global_opts: GlobalOptions { max_evals: 2000, ..Default::default() }, ..Default::default() };
            let r = fit(&p, &o, None).unwrap();
            let gs = r.global.as_ref().unwrap();
            assert!(gs.nfev >= 2000 || gs.status == trf::Status::Ftol, "{}: {gs:?}", g.name());
            assert!(r.starts.len() == 3 && r.best().nllh <= gs.best, "{}", g.name());
            for k in 0..4 { assert!((r.best().x[k] - truth[k]).abs() < 1e-4 * truth[k].abs().max(1.0), "{}: {:?}", g.name(), r.best().x); }
            let r4 = fit(&p, &FitOptions { threads: 4, ..o.clone() }, None).unwrap();
            let r1 = fit(&p, &FitOptions { threads: 1, ..o.clone() }, None).unwrap();
            assert_eq!(r1.best().x, r4.best().x);
            assert_eq!(r1.best().nllh.to_bits(), r4.best().nllh.to_bits());
            let raw = fit(&p, &FitOptions { polish: false, ..o.clone() }, None).unwrap();
            assert_eq!(raw.best().nllh, gs.best);
            assert!(raw.starts.iter().all(|s| s.nit == 0 && s.x == s.x0));
        }
    }

    /// A(t) = A0 exp(-k t), A0 and k estimated, sigma 0.1: data with a deterministic perturbation.
    fn exp_problem() -> ProblemDef {
        let ant = "model ex
            compartment C = 1
            species A in C
            J1: A -> ; k*A
            A = 5; k = 0.3
        end";
        ProblemDef {
            sbml: sbml(ant),
            params: vec![par("A_init", Scale::Lin, 0.5, 50.0, 5.0, true), par("k", Scale::Log10, 1e-3, 10.0, 0.3, true)],
            conditions: vec![("c".into(), vec![("A".into(), Value::Par("A_init".into()))])],
            observables: vec![obs("y", "A", "0.1", Noise::Normal, Scale::Lin)],
            measurements: TIMES[1..].iter().enumerate().map(|(q, &t)| Measurement {
                condition: "c".into(), observable: "y".into(), time: t,
                value: 5.0 * (-0.3 * t).exp() + 0.05 * ((q as f64) * 2.3).sin(), ..Default::default() }).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn prediction_matches_analytic_solution() {
        // A(t) = A0 exp(-k t), theta = [A0 (lin), log10 k]: values, sensitivities, both bands
        let def = exp_problem();
        let times = [0.0, 1.0, 2.5, 6.0, 12.0];
        let mut pts = vec![];
        for &t in &times {
            pts.push(PredPoint { condition: "c".into(), preeq: String::new(), output: "y".into(), time: t });
            pts.push(PredPoint { condition: "c".into(), preeq: String::new(), output: "2*A + k".into(), time: t });
        }
        let pr = Prediction::new(&def, &[], &pts, 1e-11, 1e-14).unwrap();
        let (a0, k) = (4.0f64, 0.25f64);
        let theta = [a0, k.log10()];
        let (y, dy) = pr.values_sens(&theta).unwrap();
        let ln10 = std::f64::consts::LN_10;
        for (q, &t) in times.iter().enumerate() {
            let a = a0 * (-k * t).exp();
            let (da0, dk) = ((-k * t).exp(), -t * a * k * ln10); // d/dA0, d/dlog10 k
            for (i, (v, d0, d1)) in [(a, da0, dk), (2.0 * a + k, 2.0 * da0, 2.0 * dk + k * ln10)].into_iter().enumerate() {
                let r = 2 * q + i;
                assert!((y[r] - v).abs() < 1e-8 * v.abs().max(1.0), "value {r}: {} vs {v}", y[r]);
                assert!((dy[2 * r] - d0).abs() < 1e-7 * d0.abs().max(1.0), "d/dA0 {r}: {} vs {d0}", dy[2 * r]);
                assert!((dy[2 * r + 1] - d1).abs() < 1e-7 * d1.abs().max(1.0), "d/dlogk {r}: {} vs {d1}", dy[2 * r + 1]);
            }
        }
        // linearized band: sd^2 = g' C g, band value +/- 1.96 sd at 95%
        let cov = [0.04, -0.001, -0.001, 0.0009];
        let lin = pr.linear(&theta, &cov, 0.95).unwrap();
        for (r, b) in lin.iter().enumerate() {
            let g = &dy[2 * r..2 * r + 2];
            let sd = (g[0] * g[0] * cov[0] + 2.0 * g[0] * g[1] * cov[1] + g[1] * g[1] * cov[3]).sqrt();
            assert!((b[1] - sd).abs() < 1e-12 * sd.max(1e-300) && (b[3] - b[0] - 1.959964 * sd).abs() < 1e-5 * sd.max(1e-12));
        }
        // ensemble of identical members: a band of zero width at the value
        let (same, failed) = pr.ensemble(&[theta, theta, theta].concat(), 0.95).unwrap();
        assert_eq!(failed, 0);
        for (b, v) in same.iter().zip(&y) { assert!(b.iter().all(|x| (x - v).abs() < 1e-12 * v.abs().max(1.0))); }
        // a Gaussian ensemble with a small covariance: close to the linearized band
        let small: Vec<f64> = cov.iter().map(|c| c * 1e-4).collect();
        let (l00, l10) = (small[0].sqrt(), small[1] / small[0].sqrt());
        let l11 = (small[3] - l10 * l10).sqrt();
        let mut rng = crate::model::Rng::new(5);
        let gauss = |r: &mut crate::model::Rng| (-2.0 * r.unif().ln()).sqrt() * (2.0 * std::f64::consts::PI * r.unif()).cos();
        let members: Vec<f64> = (0..4000).flat_map(|_| {
            let (e0, e1) = (gauss(&mut rng), gauss(&mut rng));
            [theta[0] + l00 * e0, theta[1] + l10 * e0 + l11 * e1]
        }).collect();
        let (ens, _) = pr.ensemble(&members, 0.95).unwrap();
        let lin_small = pr.linear(&theta, &small, 0.95).unwrap();
        for (r, (e, l)) in ens.iter().zip(&lin_small).enumerate() {
            let w = l[3] - l[2];
            if w == 0.0 { continue; } // a point that does not depend on the parameters has no band
            assert!(((e[2] - e[1]) - w).abs() < 0.08 * w, "width {r}: ensemble {} vs linear {w}", e[2] - e[1]);
            assert!((e[0] - l[0]).abs() < 0.05 * w, "median {r}");
        }
        // errors: unknown condition, wrong covariance size
        assert!(Prediction::new(&def, &[], &[PredPoint { condition: "nope".into(), preeq: String::new(), output: "A".into(), time: 1.0 }], 1e-8, 1e-12).is_err());
        assert!(pr.linear(&theta, &[1.0], 0.95).is_err());
    }

    #[test]
    fn ensemble_noise_adds_the_measurement_noise() {
        // identical members: the band is the noise alone, y +/- 1.96 sigma (sigma 0.1, normal), median at y
        let def = exp_problem();
        let times = [0.5, 2.0, 8.0];
        let pts: Vec<PredPoint> = times.iter()
            .map(|&t| PredPoint { condition: "c".into(), preeq: String::new(), output: "y".into(), time: t }).collect();
        let pr = Prediction::new(&def, &[], &pts, 1e-11, 1e-14).unwrap();
        let theta = [4.0, 0.25f64.log10()];
        let y = pr.values(&theta).unwrap();
        let members: Vec<f64> = (0..20000).flat_map(|_| theta).collect();
        let (b, failed) = pr.ensemble_noise(&members, 0.95, 7).unwrap();
        assert_eq!(failed, 0);
        for (r, (b, v)) in b.iter().zip(&y).enumerate() {
            assert!((b[0] - v).abs() < 0.01, "median {r}: {} vs {v}", b[0]);
            assert!(((b[2] - b[1]) - 2.0 * 1.959964 * 0.1).abs() < 0.02, "width {r}: {}", b[2] - b[1]);
        }
        // the same seed gives the same band, whatever the threads; another seed a different one
        assert_eq!(pr.ensemble_noise(&members, 0.95, 7).unwrap().0, b);
        assert_ne!(pr.ensemble_noise(&members, 0.95, 8).unwrap().0, b);
        // a formula output has no noise model
        let f = Prediction::new(&def, &[], &[PredPoint { condition: "c".into(), preeq: String::new(), output: "2*A".into(), time: 1.0 }],
                                1e-8, 1e-12).unwrap();
        assert!(f.ensemble_noise(&theta, 0.95, 1).is_err());
        assert!(f.ensemble(&theta, 0.95).is_ok());
    }

    /// A prediction of `outs` at `times` for a model with events, every parameter estimated on a linear scale.
    fn event_prediction(ant: &str, params: &[(&str, f64)], outs: &[&str], times: &[f64]) -> Prediction {
        let def = ProblemDef {
            sbml: sbml(ant),
            params: params.iter().map(|&(id, v)| par(id, Scale::Lin, v / 10.0, v * 10.0, v, true)).collect(),
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("o", "x", "1", Noise::Normal, Scale::Lin)],
            measurements: vec![Measurement { condition: "c".into(), observable: "o".into(), time: 1.0, value: 1.0, ..Default::default() }],
            ..Default::default()
        };
        let pts: Vec<PredPoint> = times.iter().flat_map(|&t| outs.iter().map(move |o| PredPoint {
            condition: "c".into(), preeq: String::new(), output: o.to_string(), time: t })).collect();
        Prediction::new(&def, &[], &pts, 1e-11, 1e-14).unwrap()
    }

    #[test]
    fn condition_replaces_initial_assignment() {
        // u has an initial assignment (u = 5) and V = u: a condition setting u = 0 gives V(0) = 0 (PEtab, as AMICI;
        // Liu_IFACPapersOnLine2025's control), a condition setting nothing keeps V(0) = 5, and a condition setting u
        // to an estimated parameter passes its derivative through to V
        // V = u is an initial assignment in Antimony; u's own (u = 5) is added to the SBML
        let ant = "model m
            compartment C = 1
            species V in C
            J1: V -> ; k*V
            u = 1; k = 0.1
            V = u
        end";
        let sb = sbml(ant).replace("</listOfInitialAssignments>", "<initialAssignment symbol=\"u\"><math xmlns=\"http://www.w3.org/1998/Math/MathML\"><cn> 5 </cn></math></initialAssignment></listOfInitialAssignments>");
        assert!(sb.contains("symbol=\"u\""), "the test model needs u's initial assignment");
        let def = ProblemDef {
            sbml: sb,
            params: vec![par("k", Scale::Lin, 0.01, 1.0, 0.1, false), par("u0", Scale::Lin, 0.1, 10.0, 2.0, true)],
            conditions: vec![("keep".into(), vec![]), ("zero".into(), vec![("u".into(), Value::Num(0.0))]),
                             ("est".into(), vec![("u".into(), Value::Par("u0".into()))])],
            observables: vec![obs("o", "V", "1", Noise::Normal, Scale::Lin)],
            measurements: ["keep", "zero", "est"].iter().map(|c| Measurement { condition: c.to_string(), observable: "o".into(),
                time: 0.0, value: 1.0, ..Default::default() }).collect(),
            ..Default::default()
        };
        let p = Problem::new(def).unwrap();
        let (y, dy) = p.predict_sens(&[2.0]).unwrap();
        assert_eq!(y, vec![5.0, 0.0, 2.0]);
        assert_eq!(dy, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn event_sensitivities_match_analytic_solution() {
        // A: x' = -k x; at time >= T: x = x + d. After T, x = x0 e^{-kt} + d e^{-k(t-T)}: the assignment's
        // derivative, a parameter in the assignment, and an event time that moves with T
        let a = "model a
            compartment C = 1
            species x in C
            J1: x -> ; k*x
            x = 10; k = 0.3; T = 2; d = 4
            E1: at (time >= T): x = x + d
        end";
        let (k, tt, d) = (0.3f64, 2.0f64, 4.0f64);
        let times = [1.0, 3.0, 6.0];
        let pr = event_prediction(a, &[("k", k), ("T", tt), ("d", d)], &["x"], &times);
        let (y, dy) = pr.values_sens(&[k, tt, d]).unwrap();
        for (q, &t) in times.iter().enumerate() {
            let (e1, e2) = ((-k * t).exp(), if t > tt { (-k * (t - tt)).exp() } else { 0.0 });
            let x = 10.0 * e1 + d * e2;
            let dk = -t * 10.0 * e1 - d * (t - tt) * e2;
            let (dt, dd) = (d * k * e2, e2);
            assert!((y[q] - x).abs() < 1e-8 * x, "x({t}) = {} vs {x}", y[q]);
            for (f, want) in [dk, dt, dd].into_iter().enumerate() {
                assert!((dy[3 * q + f] - want).abs() < 1e-6 * want.abs().max(1.0), "A: d x({t}) / d p{f}: {} vs {want}", dy[3 * q + f]);
            }
        }
        // B: x' = -k x; when x < c: q = 1, y = time; u' = q. The event time tau = ln(x0/c)/k moves with k and c:
        // after it y = tau (an assignment depending on time) and u = t - tau (an unassigned state whose rate jumps)
        let b = "model b
            compartment C = 1
            species x in C, q in C, u in C, y in C
            J1: x -> ; k*x
            J2: -> u; q
            x = 10; q = 0; u = 0; y = 0; k = 0.5; c = 2
            E1: at (x < c): q = 1, y = time
        end";
        let (k, c) = (0.5f64, 2.0f64);
        let times = [5.0, 8.0];
        let pr = event_prediction(b, &[("k", k), ("c", c)], &["y", "u"], &times);
        let (vals, dy) = pr.values_sens(&[k, c]).unwrap();
        let tau = (10.0f64 / c).ln() / k;
        let (dtau_k, dtau_c) = (-(10.0f64 / c).ln() / (k * k), -1.0 / (c * k));
        for (q, &t) in times.iter().enumerate() {
            let (iy, iu) = (2 * q, 2 * q + 1);
            assert!((vals[iy] - tau).abs() < 1e-7 && (vals[iu] - (t - tau)).abs() < 1e-7, "B values at {t}: {} {}", vals[iy], vals[iu]);
            for (row, want) in [(iy, [dtau_k, dtau_c]), (iu, [-dtau_k, -dtau_c])] {
                for f in 0..2 {
                    assert!((dy[2 * row + f] - want[f]).abs() < 1e-5 * want[f].abs().max(1.0), "B: row {row} p{f}: {} vs {}", dy[2 * row + f], want[f]);
                }
            }
        }
        // unsupported: a delayed event
        for (ev, why) in [("E1: at 1 after (time >= T): x = x + d", "delay")] {
            let m = a.replace("E1: at (time >= T): x = x + d", ev);
            let def = ProblemDef { sbml: sbml(&m), params: vec![par("k", Scale::Lin, 0.1, 1.0, 0.3, true)],
                conditions: vec![("c".into(), vec![])], observables: vec![obs("o", "x", "1", Noise::Normal, Scale::Lin)],
                measurements: vec![Measurement { condition: "c".into(), observable: "o".into(), time: 1.0, value: 1.0, ..Default::default() }], ..Default::default() };
            let e = Problem::new(def).err().unwrap();
            assert!(e.contains(why), "{e}");
        }
    }

    /// A problem for `ant` with observables (id, formula), measured at `times` (one condition), the parameters
    /// `est` estimated on a linear scale.
    fn event_param_problem(ant: &str, est: &[(&str, f64)], obs_f: &[(&str, &str)], times: &[f64]) -> Problem {
        let def = ProblemDef {
            sbml: sbml(ant),
            params: est.iter().map(|&(id, v)| par(id, Scale::Lin, v / 10.0, v * 10.0, v, true)).collect(),
            conditions: vec![("c".into(), vec![])],
            observables: obs_f.iter().map(|&(id, f)| obs(id, f, "1", Noise::Normal, Scale::Lin)).collect(),
            measurements: times.iter().flat_map(|&t| obs_f.iter().map(move |&(id, _)| Measurement { condition: "c".into(),
                observable: id.into(), time: t, value: 1.0, ..Default::default() })).collect(),
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        p
    }

    #[test]
    fn event_parameter_assignments() {
        // C: x' = -k x; at time >= T: k = k2. After T, x = 10 e^{-k T - k2 (t - T)}; the observable k*x reads the
        // assigned k (k before T, k2 after)
        let c = "model c
            compartment C = 1
            species x in C
            J1: x -> ; k*x
            x = 10; k = 0.3; k2 = 0.1; T = 2
            E1: at (time >= T): k = k2
        end";
        let (k, k2, tt) = (0.3f64, 0.1f64, 2.0f64);
        let times = [1.0, 3.0, 6.0];
        let p = event_param_problem(c, &[("k", k), ("k2", k2), ("T", tt)], &[("ox", "x"), ("okx", "k*x")], &times);
        let (y, dy) = p.predict_sens(&[k, k2, tt]).unwrap();
        for (i, &t) in times.iter().enumerate() {
            let after = t > tt;
            let x = if after { 10.0 * (-k * tt - k2 * (t - tt)).exp() } else { 10.0 * (-k * t).exp() };
            let dx = if after { [-tt * x, -(t - tt) * x, (k2 - k) * x] } else { [-t * x, 0.0, 0.0] };
            let kk = if after { k2 } else { k };
            let dkk = if after { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let (rx, rkx) = (2 * i, 2 * i + 1);
            assert!((y[rx] - x).abs() < 1e-8 * x, "C: x({t}) = {} vs {x}", y[rx]);
            assert!((y[rkx] - kk * x).abs() < 1e-8 * x, "C: k x({t}) = {} vs {}", y[rkx], kk * x);
            for f in 0..3 {
                let want_kx = dkk[f] * x + kk * dx[f];
                assert!((dy[3 * rx + f] - dx[f]).abs() < 1e-6 * dx[f].abs().max(1.0), "C: dx({t})/dp{f}: {} vs {}", dy[3 * rx + f], dx[f]);
                assert!((dy[3 * rkx + f] - want_kx).abs() < 1e-6 * want_kx.abs().max(1.0), "C: d(kx)({t})/dp{f}: {} vs {want_kx}", dy[3 * rkx + f]);
            }
        }
        fd_check(&p, &[k, k2, tt], 1e-5);

        // D: a state-triggered assignment depending on the state, to a parameter that is not estimated: x' = -k x;
        // when x < c: p = x + q; u' = p (p = 0 before). The event time tau = ln(10/c)/k, x(tau) = c, so p = c + q
        // after it and u = (c + q)(t - tau)
        let d = "model d
            compartment C = 1
            species x in C, u in C
            J1: x -> ; k*x
            J2: -> u; p
            x = 10; u = 0; k = 0.5; c = 2; q = 1; p = 0
            E1: at (x < c): p = x + q
        end";
        let (k, cc, q) = (0.5f64, 2.0f64, 1.0f64);
        let times = [2.0, 5.0, 8.0];
        let p = event_param_problem(d, &[("k", k), ("c", cc), ("q", q)], &[("ou", "u"), ("op", "p")], &times);
        let (y, dy) = p.predict_sens(&[k, cc, q]).unwrap();
        let tau = (10.0 / cc).ln() / k;
        let (dtau_k, dtau_c) = (-(10.0f64 / cc).ln() / (k * k), -1.0 / (cc * k));
        for (i, &t) in times.iter().enumerate() {
            let after = t > tau;
            let (u, du, pv, dp) = if after {
                ((cc + q) * (t - tau), [-(cc + q) * dtau_k, (t - tau) - (cc + q) * dtau_c, t - tau], cc + q, [0.0, 1.0, 1.0])
            } else { (0.0, [0.0; 3], 0.0, [0.0; 3]) };
            let (ru, rp) = (2 * i, 2 * i + 1);
            assert!((y[ru] - u).abs() < 1e-7 && (y[rp] - pv).abs() < 1e-7, "D values at {t}: {} {}", y[ru], y[rp]);
            for f in 0..3 {
                assert!((dy[3 * ru + f] - du[f]).abs() < 1e-5 * du[f].abs().max(1.0), "D: du({t})/dp{f}: {} vs {}", dy[3 * ru + f], du[f]);
                assert!((dy[3 * rp + f] - dp[f]).abs() < 1e-5, "D: dp({t})/dp{f}: {} vs {}", dy[3 * rp + f], dp[f]);
            }
        }
        fd_check(&p, &[k, cc, q], 1e-5);

        // E: two assignments in one event see the values before it (a swap), and a second event whose trigger
        // reads an assigned parameter: x' = a - b x; at time >= T: a = b, b = a; at time >= 2*a: x = x + 1
        let e = "model e
            compartment C = 1
            species x in C
            J1: -> x; a
            J2: x -> ; b*x
            x = 0; a = 3; b = 1.5; T = 1
            E1: at (time >= T): a = b, b = a
            E2: at (time >= 2*a + 0.5): x = x + 1
        end";
        let th = [3.0, 1.5, 1.0];
        let p = event_param_problem(e, &[("a", 3.0), ("b", 1.5), ("T", 1.0)], &[("ox", "x"), ("oa", "a"), ("ob", "b")], &[0.5, 2.0, 4.0, 6.0]);
        let (y, dy) = p.predict_sens(&th).unwrap();
        // at t = 2 (after the swap): a = 1.5, b = 3, and da/db = 1, db/da = 1
        assert!((y[4] - 1.5).abs() < 1e-12 && (y[5] - 3.0).abs() < 1e-12, "E swap values: {} {}", y[4], y[5]);
        assert_eq!((&dy[12..15], &dy[15..18]), (&[0.0, 1.0, 0.0][..], &[1.0, 0.0, 0.0][..]));
        fd_check(&p, &th, 1e-5);

        // F: measured at steady state (time = inf) after an assignment: x' = p - x; at time >= T: p = 2*p. Then
        // x_ss = 2 p and the observable p reads 2 p
        let f = "model f
            compartment C = 1
            species x in C
            J1: -> x; p
            J2: x -> ; x
            x = 0; p = 1; T = 1
            E1: at (time >= T): p = 2*p
        end";
        // (the steady state is reached from the last finite time, 2, after the event)
        let p = event_param_problem(f, &[("p", 1.0), ("T", 1.0)], &[("ox", "x"), ("op", "p")], &[0.5, 2.0, f64::INFINITY]);
        let (y, dy) = p.predict_sens(&[1.0, 1.0]).unwrap();
        assert!((y[4] - 2.0).abs() < 1e-6 && (y[5] - 2.0).abs() < 1e-12, "F steady state: {} {}", y[4], y[5]);
        assert!((dy[8] - 2.0).abs() < 1e-5 && dy[9].abs() < 1e-5 && (dy[10] - 2.0).abs() < 1e-12 && dy[11] == 0.0, "F: {:?}", &dy[8..12]);
        fd_check(&p, &[1.0, 1.0], 1e-5);
    }

    #[test]
    fn event_compartment_resize() {
        // G: [S]' = -k [S] / C (rate k*S in amounts per time); at time >= T: C = V2, amounts kept. After T,
        // [S] = S0 e^{-k T/2} (2/V2) e^{-k (t - T)/V2}: ln [S] = ln S0 - k T/2 + ln 2 - ln V2 - k (t - T)/V2
        let g = "model g
            compartment C = 2
            species S in C
            J1: S -> ; k*S
            S = 10; k = 0.4; T = 2; V2 = 5
            E1: at (time >= T): C = V2
        end";
        let (k, tt, v2) = (0.4f64, 2.0f64, 5.0f64);
        let times = [1.0, 3.0, 6.0];
        let p = event_param_problem(g, &[("k", k), ("T", tt), ("V2", v2)], &[("oS", "S"), ("oA", "C*S")], &times);
        let (y, dy) = p.predict_sens(&[k, tt, v2]).unwrap();
        for (i, &t) in times.iter().enumerate() {
            let after = t > tt;
            let (x, dln) = if after {
                (10.0 * (-k * tt / 2.0).exp() * (2.0 / v2) * (-k * (t - tt) / v2).exp(),
                 [-tt / 2.0 - (t - tt) / v2, -k / 2.0 + k / v2, -1.0 / v2 + k * (t - tt) / (v2 * v2)])
            } else { (10.0 * (-k * t / 2.0).exp(), [-t / 2.0, 0.0, 0.0]) };
            let (cv, dc) = if after { (v2, [0.0, 0.0, 1.0]) } else { (2.0, [0.0; 3]) };
            let (rs, ra) = (2 * i, 2 * i + 1);
            assert!((y[rs] - x).abs() < 1e-8 * x, "G: [S]({t}) = {} vs {x}", y[rs]);
            assert!((y[ra] - cv * x).abs() < 1e-8 * cv * x, "G: amount({t}) = {} vs {}", y[ra], cv * x);
            for f in 0..3 {
                let (ws, wa) = (x * dln[f], dc[f] * x + cv * x * dln[f]);
                assert!((dy[3 * rs + f] - ws).abs() < 1e-6 * ws.abs().max(1.0), "G: d[S]({t})/dp{f}: {} vs {ws}", dy[3 * rs + f]);
                assert!((dy[3 * ra + f] - wa).abs() < 1e-6 * wa.abs().max(1.0), "G: d amount({t})/dp{f}: {} vs {wa}", dy[3 * ra + f]);
            }
        }
        fd_check(&p, &[k, tt, v2], 1e-5);

        // H: a resize triggered by the state (its time moves with the parameters), the new size a formula of
        // parameters, an amount-only species in the same compartment, and a species assigned with the resize
        let h = "model h
            compartment C = 2
            species S in C, R in C
            substanceOnly species a in C
            J1: S -> R; k*S
            J2: -> a; q
            S = 10; R = 0; a = 1; k = 0.4; q = 0.3; c = 3; V2 = 5; r0 = 1
            E1: at (S < c): C = V2 + q, R = r0
        end";
        let th = [0.4, 0.3, 3.0, 5.0, 1.0];
        let p = event_param_problem(h, &[("k", 0.4), ("q", 0.3), ("c", 3.0), ("V2", 5.0), ("r0", 1.0)],
                                    &[("oS", "S"), ("oR", "R"), ("oa", "a"), ("oC", "C")], &[2.0, 6.0, 9.0]);
        fd_check(&p, &th, 1e-5);
    }

    #[test]
    fn preequilibration_keeps_event_parameters() {
        // x' = p - x from x = 0, p = 1; when x > 0.5: p = pnew. Pre-equilibration fires the event: steady state
        // x = p = pnew. A simulation condition that sets nothing keeps p = pnew (x stays at pnew; the event does
        // not fire again); one that sets p = 0.5 starts from x = pnew and relaxes: x = 0.5 + (pnew - 0.5) e^{-t}
        let ant = "model pe
            compartment C = 1
            species x in C
            J1: -> x; p
            J2: x -> ; x
            x = 0; p = 1; pnew = 3
            E1: at (x > 0.5): p = pnew
        end";
        let m = |c: &str, o: &str, t: f64| Measurement { condition: c.into(), preeq_condition: "pre".into(), observable: o.into(),
            time: t, value: 1.0, ..Default::default() };
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("pnew", Scale::Lin, 0.5, 10.0, 3.0, true)],
            conditions: vec![("pre".into(), vec![]), ("main".into(), vec![]), ("main2".into(), vec![("p".into(), Value::Num(0.5))])],
            observables: vec![obs("ox", "x", "1", Noise::Normal, Scale::Lin), obs("op", "p", "1", Noise::Normal, Scale::Lin)],
            measurements: vec![m("main", "ox", 2.0), m("main", "op", 2.0), m("main2", "ox", 2.0), m("main2", "op", 2.0)],
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        let (y, dy) = p.predict_sens(&[3.0]).unwrap();
        let e2 = (-2.0f64).exp();
        let want = [(3.0, 1.0), (3.0, 1.0), (0.5 + 2.5 * e2, e2), (0.5, 0.0)];
        for (q, &(v, d)) in want.iter().enumerate() {
            assert!((y[q] - v).abs() < 1e-6, "measurement {q}: {} vs {v}", y[q]);
            assert!((dy[q] - d).abs() < 1e-5, "measurement {q}: derivative {} vs {d}", dy[q]);
        }
        fd_check(&p, &[3.0], 1e-5);
    }

    #[test]
    fn profile_matches_exact() {
        // the profile of k is exact here: for each k the best A0 is linear least squares,
        // A0*(k) = sum y e^{-k t} / sum e^{-2 k t}, so PL(k) = nllh(A0*(k), k) in closed form
        let mut p = Problem::new(exp_problem()).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        let def = exp_problem();
        let r = fit(&p, &FitOptions { n_starts: 4, seed: 1, ..Default::default() }, None).unwrap();
        let pr = profile(&p, &r.best().x, &ProfileOptions::default(), None).unwrap();
        assert!(pr.better.is_none());
        assert!((pr.threshold - 1.920729).abs() < 1e-5);
        let exact = |k: f64| -> f64 {
            let (mut num, mut den) = (0.0, 0.0);
            for m in &def.measurements { let e = (-k * m.time).exp(); num += m.value * e; den += e * e; }
            let a = num / den;
            def.measurements.iter().map(|m| 0.5 * (2.0 * std::f64::consts::PI * 0.01f64).ln() + 0.5 * ((a * (-k * m.time).exp() - m.value) / 0.1).powi(2)).sum()
        };
        let pk = &pr.params[1];
        assert!(pk.identifiable() && pk.points.len() >= 10, "{:?} {:?} {}", pk.end_lower, pk.end_upper, pk.points.len());
        for q in &pk.points {
            let e = exact(10f64.powf(q.value));
            assert!((q.nllh - e).abs() < 1e-6 * (1.0 + e.abs()), "k = 10^{}: {} vs {e}", q.value, q.nllh);
        }
        // the interval ends are where the exact profile is f_opt + threshold
        for v in [pk.lower.unwrap(), pk.upper.unwrap()] {
            assert!((exact(10f64.powf(v)) - pr.f_opt - pr.threshold).abs() < 0.02, "end {v}");
        }
        // close to the Wald interval for this nearly linear problem
        let fi = fisher(&p, &r.best().x, 0.95).unwrap();
        assert!((pk.lower.unwrap() - fi.lower[1]).abs() < 0.2 * fi.sd[1] && (pk.upper.unwrap() - fi.upper[1]).abs() < 0.2 * fi.sd[1]);
        // the same on one thread, to the last bit
        let p1 = profile(&p, &r.best().x, &ProfileOptions { threads: 1, ..Default::default() }, None).unwrap();
        assert_eq!(p1.params[1].points.iter().map(|q| q.nllh.to_bits()).collect::<Vec<_>>(), pk.points.iter().map(|q| q.nllh.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn profile_flags_non_identifiable() {
        // observable scale * A with A0 also estimated: only the product is determined, so the profiles of scale and
        // A0 are flat and reach the bounds
        let mut def = exp_problem();
        def.params.push(par("scale", Scale::Log10, 0.1, 10.0, 1.0, true));
        def.observables[0].formula = "scale * A".into();
        let p = Problem::new(def).unwrap();
        let r = fit(&p, &FitOptions { n_starts: 4, seed: 1, ..Default::default() }, None).unwrap();
        let pr = profile(&p, &r.best().x, &ProfileOptions { params: vec![0, 2], ..Default::default() }, None).unwrap();
        for pp in &pr.params {
            assert!(!pp.identifiable(), "{}", pp.id);
            assert!(pp.end_lower == End::Bound || pp.end_upper == End::Bound, "{}: {:?} {:?}", pp.id, pp.end_lower, pp.end_upper);
        }
        // started away from the optimum, a profile finds lower points and says so
        let off = [r.best().x[0], r.best().x[1] + 0.05, r.best().x[2]];
        let pr = profile(&p, &off, &ProfileOptions { params: vec![1], ..Default::default() }, None).unwrap();
        assert!(pr.better.as_ref().is_some_and(|b| b.0 < pr.f_opt));
    }

    #[test]
    fn bootstrap_mechanics() {
        let p = Problem::new(exp_problem()).unwrap();
        let r = fit(&p, &FitOptions { n_starts: 4, seed: 1, ..Default::default() }, None).unwrap();
        let x = &r.best().x;
        // weights: every measurement counted twice doubles the objective, its gradient and 0.5 |res|^2
        let nm = p.measurements.len();
        let d = Data { values: p.measurements.iter().map(|m| m.value).collect(), weights: vec![2.0; nm] };
        let (e1, e2) = (p.evaluate(x, true, true).unwrap(), p.evaluate_data(x, true, true, Some(&d)).unwrap());
        assert!((e2.nllh - 2.0 * e1.nllh).abs() < 1e-12 * e1.nllh.abs().max(1.0));
        for k in 0..2 { assert!((e2.grad[k] - 2.0 * e1.grad[k]).abs() < 1e-9 * (1.0 + e1.grad[k].abs())); }
        let ss = |e: &Eval| 0.5 * e.res.iter().map(|v| v * v).sum::<f64>();
        assert!((ss(&e2) - 2.0 * ss(&e1)).abs() < 1e-9 * (1.0 + ss(&e1)));
        for kind in [Kind::Nonparametric, Kind::Parametric, Kind::Residual] {
            let o = BootstrapOptions { kind, n: 60, seed: 3, ..Default::default() };
            let b = bootstrap(&p, x, &o, None).unwrap();
            assert_eq!(b.replicates.len(), 60);
            assert!(b.n_failed < 3, "{kind:?}: {} failed", b.n_failed);
            for k in 0..2 { assert!(b.lower[k] < x[k] && x[k] < b.upper[k], "{kind:?} {k}: {} {} {}", b.lower[k], x[k], b.upper[k]); }
            // every replicate's fit starts at x, so a used one ends at or below x's objective on its data
            for r in b.replicates.iter().filter(|r| r.used()) {
                assert!(r.nllh_theta.is_finite() && r.nllh <= r.nllh_theta + 1e-6 * r.nllh_theta.abs().max(1.0), "{kind:?}: {} > {}", r.nllh, r.nllh_theta);
            }
            // the same on one thread, to the last bit
            let b1 = bootstrap(&p, x, &BootstrapOptions { threads: 1, ..o.clone() }, None).unwrap();
            assert_eq!(b1.replicates.iter().map(|r| r.nllh.to_bits()).collect::<Vec<_>>(), b.replicates.iter().map(|r| r.nllh.to_bits()).collect::<Vec<_>>());
        }
    }

    /// A replicate's best point away from where its fit starts: y = sin(k t) has several valleys in k. Started at a
    /// local minimum that is not the best, single local refits of resampled data stay in its valley; with a multistart, or a global
    /// search first, the replicates find the true k = 2. The extra starts are seeded per replicate, so the result
    /// does not depend on the number of threads; the default (one start) is unchanged.
    #[test]
    fn bootstrap_multistart_and_global_find_the_better_valley() {
        let times: Vec<f64> = (1..=20).map(|i| 0.5 * i as f64).collect();
        let def = ProblemDef {
            sbml: sbml("model m\n k = 1; y := sin(k*time)\nend"),
            params: vec![par("k", Scale::Lin, 0.2, 4.0, 1.0, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("yo", "y", "0.1", Noise::Normal, Scale::Lin)],
            measurements: times.iter().enumerate().map(|(q, &t)| Measurement {
                condition: "c".into(), observable: "yo".into(), time: t,
                value: (2.0 * t).sin() + 0.05 * ((q as f64) * 1.7).sin(), ..Default::default() }).collect(),
            ..Default::default()
        };
        let p = Problem::new(def).unwrap();
        // the local minima of the objective along k; the best is near 2, another one is the starting point
        let f = |k: f64| p.evaluate(&[k], false, false).unwrap().nllh;
        let ks: Vec<f64> = (0..=760).map(|i| 0.2 + 0.005 * i as f64).collect();
        let fs: Vec<f64> = ks.iter().map(|&k| f(k)).collect();
        let mut minima: Vec<(f64, f64)> = (1..ks.len() - 1).filter(|&i| fs[i] < fs[i - 1] && fs[i] < fs[i + 1]).map(|i| (fs[i], ks[i])).collect();
        minima.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(minima.len() >= 2 && (minima[0].1 - 2.0).abs() < 0.05, "{minima:?}");
        let other = refit(&p, &[minima[1].1], &Data { values: p.measurements.iter().map(|m| m.value).collect(), weights: vec![1.0; times.len()] }, Method::Auto).unwrap().0;
        // nonparametric: the replicates resample the real measurements, so their best point stays near k = 2 (a
        // parametric bootstrap would simulate them from the starting point, where they then fit best)
        let base = BootstrapOptions { kind: Kind::Nonparametric, n: 40, seed: 5, ..Default::default() };
        let med = |o: &BootstrapOptions| { let b = bootstrap(&p, &other, o, None).unwrap(); (b.median[0], b) };
        let (single, b1) = med(&base);
        assert!((single - other[0]).abs() < 0.1, "single start stays in its valley: {single} vs {}", other[0]);
        let (multi, bm) = med(&BootstrapOptions { starts: 8, ..base.clone() });
        assert!((multi - 2.0).abs() < 0.05, "multistart median {multi}");
        let (glob, _) = med(&BootstrapOptions { global: Some(Global::Pso), global_opts: GlobalOptions { max_evals: 400, ..Default::default() }, ..base.clone() });
        assert!((glob - 2.0).abs() < 0.05, "global median {glob}");
        // per-replicate seeds: the same on one thread
        let bm1 = bootstrap(&p, &other, &BootstrapOptions { starts: 8, threads: 1, ..base.clone() }, None).unwrap();
        assert_eq!(bm1.replicates.iter().map(|r| r.x[0].to_bits()).collect::<Vec<_>>(), bm.replicates.iter().map(|r| r.x[0].to_bits()).collect::<Vec<_>>());
        // the default is one start, unchanged
        let bd = bootstrap(&p, &other, &BootstrapOptions { starts: 1, ..base.clone() }, None).unwrap();
        assert_eq!(bd.replicates.iter().map(|r| r.x[0].to_bits()).collect::<Vec<_>>(), b1.replicates.iter().map(|r| r.x[0].to_bits()).collect::<Vec<_>>());
        // a replicate that ends above the starting point's objective on its own data is in a poorer valley: left
        // out, and said so
        let poor = Replicate { x: vec![1.0], nllh: 50.0, status: trf::Status::Ftol, nllh_theta: 10.0 };
        assert!(poor.worse_than_theta() && !poor.used() && poor.message().contains("poorer valley"));
        let good = Replicate { nllh: 9.5, ..poor.clone() };
        assert!(!good.worse_than_theta() && good.used());
    }

    /// Stage 3 gate: coverage of 95% bootstrap intervals over synthetic data sets drawn from known parameters
    /// (A(t) = A0 e^{-k t}, 20 times, normal noise 0.1). 1000 data sets and 1000 replicates each, as the manual's table:
    /// with 200 and 200 the estimate itself scatters by 0.02 and the percentile intervals are too narrow.
    #[test]
    fn bootstrap_coverage() {
        let times: Vec<f64> = (1..=20).map(|i| 0.5 * i as f64).collect();
        let (a0, k) = (5.0f64, 0.3f64);
        let truth = [a0, k.log10()];
        let gauss = |r: &mut crate::model::Rng| (-2.0 * r.unif().ln()).sqrt() * (2.0 * std::f64::consts::PI * r.unif()).cos();
        let datasets: usize = std::env::var("RRN_COVERAGE_DATASETS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        let replicates: usize = std::env::var("RRN_COVERAGE_B").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
        for kind in [Kind::Parametric, Kind::Residual, Kind::Nonparametric] {
            // the same synthetic data sets for every kind
            let mut rng = crate::model::Rng::new(11);
            let data: Vec<Vec<Measurement>> = (0..datasets).map(|_| times.iter().map(|&t| Measurement { condition: "c".into(), observable: "y".into(),
                time: t, value: a0 * (-k * t).exp() + 0.1 * gauss(&mut rng), ..Default::default() }).collect()).collect();
            let inside: Vec<[[bool; 2]; 2]> = data.into_par_iter().enumerate().map(|(ds, measurements)| {
                let mut def = exp_problem();
                def.measurements = measurements;
                let p = Problem::new(def).unwrap();
                let r = fit(&p, &FitOptions { n_starts: 1, x0: Some(truth.to_vec()), ..Default::default() }, None).unwrap();
                let b = bootstrap(&p, &r.best().x, &BootstrapOptions { kind, n: replicates, seed: ds as u64, ..Default::default() }, None).unwrap();
                let fi = fisher(&p, &r.best().x, 0.95).unwrap();
                std::array::from_fn(|j| [b.lower[j] <= truth[j] && truth[j] <= b.upper[j], fi.lower[j] <= truth[j] && truth[j] <= fi.upper[j]])
            }).collect();
            let count = |m: usize| -> [usize; 2] { std::array::from_fn(|j| inside.iter().filter(|h| h[j][m]).count()) };
            let (hits, wald) = (count(0), count(1));
            let cov = hits.map(|h| h as f64 / datasets as f64);
            println!("{kind:?}: bootstrap coverage A0 {:.3}, k {:.3}; Wald coverage A0 {:.3}, k {:.3} ({datasets} data sets)",
                     cov[0], cov[1], wald[0] as f64 / datasets as f64, wald[1] as f64 / datasets as f64);
            for c in cov { assert!((0.89..=0.99).contains(&c), "{kind:?}: coverage {c}"); }
        }
    }

    #[test]
    fn model_without_states() {
        // curve fitting: the model is only an assignment rule over time (no state variables)
        let ant = "model curve
            y := (1 - a + a*cos(k*time)) * exp(-b*time)
            a = 0.2; k = 3; b = 0.1
        end";
        let f = |t: f64| (1.0 - 0.5 + 0.5 * (4.0 * t).cos()) * (-0.3 * t).exp();
        let times: Vec<f64> = (0..=40).map(|i| 0.25 * i as f64).collect();
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("a", Scale::Lin, 0.0, 1.0, 0.2, true), par("k", Scale::Lin, 0.0, 20.0, 3.0, true), par("b", Scale::Lin, 0.0, 5.0, 0.1, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("yo", "y", "0.01", Noise::Normal, Scale::Lin)],
            measurements: times.iter().map(|&t| Measurement { condition: "c".into(), observable: "yo".into(), time: t, value: f(t), ..Default::default() }).collect(),
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        assert_eq!(p.model.nx, 0);
        (p.rtol, p.atol) = (1e-11, 1e-14);
        // the simulation is the function itself, and the gradient matches finite differences
        let y = p.simulate_measurements(&[0.5, 4.0, 0.3]).unwrap();
        for (q, &t) in times.iter().enumerate() { assert!((y[q] - f(t)).abs() < 1e-12, "t {t}"); }
        fd_check(&p, &[0.3, 3.5, 0.2], 1e-5);
        // fit, profile, bootstrap, Fisher
        let r = fit(&p, &FitOptions { n_starts: 20, seed: 1, ..Default::default() }, None).unwrap();
        for (k, want) in [0.5, 4.0, 0.3].iter().enumerate() { assert!((r.best().x[k] - want).abs() < 1e-6, "{:?}", r.best().x); }
        let pr = profile(&p, &r.best().x, &ProfileOptions::default(), None).unwrap();
        assert!(pr.params.iter().all(|q| q.identifiable()));
        let b = bootstrap(&p, &r.best().x, &BootstrapOptions { n: 50, ..Default::default() }, None).unwrap();
        assert!(b.n_failed < 3);
        let fi = fisher(&p, &r.best().x, 0.95).unwrap();
        assert!(fi.identifiable.iter().all(|&v| v));
    }

    #[test]
    fn nominal_defaults_to_the_model() {
        // estimated rows without a nominal value: model symbols take the model's value (a species with only
        // substance units its amount); an extra parameter has none, and evaluating there names it
        let ant = "model nd
            compartment C = 2
            species S in C, $T in C
            substanceOnly species Q in C
            J1: S -> Q; k*S
            S = 3; T = 1; Q = 0.5; k = 0.4
        end";
        let nan = f64::NAN;
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("k", Scale::Log10, 0.01, 10.0, nan, true), par("S", Scale::Lin, 0.1, 10.0, nan, true),
                         par("Q", Scale::Lin, 0.1, 10.0, nan, true), par("extra", Scale::Lin, 0.1, 10.0, nan, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("y", "extra * S", "0.1", Noise::Normal, Scale::Lin)],
            measurements: TIMES.iter().map(|&t| Measurement { condition: "c".into(), observable: "y".into(), time: t, value: 1.0, ..Default::default() }).collect(),
            ..Default::default()
        };
        let p = Problem::new(def).unwrap();
        let nominal: Vec<f64> = p.params.iter().map(|q| q.nominal).collect();
        assert_eq!(&nominal[..3], &[0.4, 3.0, 0.5]);
        assert!(nominal[3].is_nan());
        let err = p.evaluate(&p.nominal(), false, false).err().unwrap();
        assert!(err.contains("parameter 'extra'") && err.contains("nominal value"), "{err}");
    }

    #[test]
    fn prior_densities() {
        use std::f64::consts::PI;
        let ln2pi = (2.0 * PI).ln();
        // (prior, scale, theta, expected negative log density)
        let x = 2.0f64;
        let cases = [
            (Prior::new(PriorKind::Normal, 1.5, 0.4).unwrap(), Scale::Lin, x, 0.5 * ln2pi + 0.4f64.ln() + 0.5 * ((x - 1.5) / 0.4).powi(2)),
            (Prior::new(PriorKind::Normal, 1.5, 0.4).unwrap(), Scale::Log10, x.log10(), 0.5 * ln2pi + 0.4f64.ln() + 0.5 * ((x - 1.5) / 0.4).powi(2)),
            (Prior::new(PriorKind::Laplace, 1.0, 0.5).unwrap(), Scale::Log, x.ln(), (2.0 * 0.5f64).ln() + (x - 1.0f64).abs() / 0.5),
            (Prior::new(PriorKind::Uniform, 0.5, 4.0).unwrap(), Scale::Lin, x, 3.5f64.ln()),
            (Prior::new(PriorKind::LogNormal, 0.2, 0.3).unwrap(), Scale::Log10, x.log10(),
             x.ln() + 0.5 * ln2pi + 0.3f64.ln() + 0.5 * ((x.ln() - 0.2) / 0.3).powi(2)),
            (Prior::new(PriorKind::LogLaplace, 0.2, 0.3).unwrap(), Scale::Lin, x, (0.6f64).ln() + x.ln() + (x.ln() - 0.2f64).abs() / 0.3),
            (Prior::new(PriorKind::ParameterScaleNormal, 0.1, 0.2).unwrap(), Scale::Log10, x.log10(),
             0.5 * ln2pi + 0.2f64.ln() + 0.5 * ((x.log10() - 0.1) / 0.2).powi(2)),
            (Prior::new(PriorKind::ParameterScaleLaplace, 0.1, 0.2).unwrap(), Scale::Log10, x.log10(), (0.4f64).ln() + (x.log10() - 0.1f64).abs() / 0.2),
            (Prior::new(PriorKind::ParameterScaleUniform, -1.0, 1.0).unwrap(), Scale::Log10, x.log10(), 2.0f64.ln()),
        ];
        for (pr, sc, th, want) in cases {
            let (v, d) = pr.nlp(sc, th);
            assert!((v - want).abs() < 1e-12, "{pr:?} {sc:?}: {v} vs {want}");
            let h = 1e-6;
            let fd = (pr.nlp(sc, th + h).0 - pr.nlp(sc, th - h).0) / (2.0 * h);
            assert!((d - fd).abs() < 1e-6 * (1.0 + fd.abs()), "{pr:?} {sc:?}: derivative {d} vs {fd}");
        }
        assert!(Prior::new(PriorKind::Uniform, 0.5, 4.0).unwrap().nlp(Scale::Lin, 5.0).0.is_infinite());
        assert!(Prior::new(PriorKind::LogNormal, 0.0, 1.0).unwrap().nlp(Scale::Lin, -1.0).0.is_infinite());
        // PEtab text
        assert_eq!(Prior::parse("parameterScaleNormal", "0.5;2").unwrap(), Some(Prior::new(PriorKind::ParameterScaleNormal, 0.5, 2.0).unwrap()));
        assert_eq!(Prior::parse("", "").unwrap(), None);
        assert!(Prior::parse("normal", "1").is_err() && Prior::parse("normal", "1;0").is_err() && Prior::parse("gauss", "0;1").is_err());
    }

    #[test]
    fn priors_in_the_objective() {
        let mut base = Problem::new(exp_problem()).unwrap();
        (base.rtol, base.atol) = (1e-11, 1e-14);
        let theta = [4.6, 0.28f64.log10()];
        let e0 = base.evaluate(&theta, true, true).unwrap();
        // a normal prior on k (linear value): still least squares, one more residual, nllh + its negative log density
        let mut def = exp_problem();
        def.params[1].prior = Some(Prior::new(PriorKind::Normal, 0.25, 0.05).unwrap());
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        assert!(p.least_squares);
        let e = p.evaluate(&theta, true, true).unwrap();
        let want = Prior::new(PriorKind::Normal, 0.25, 0.05).unwrap().nlp(Scale::Log10, theta[1]).0;
        assert!((e.prior - want).abs() < 1e-12 && (e.nllh - e0.nllh - want).abs() < 1e-6, "{} {} {want}", e.nllh, e0.nllh);
        assert_eq!(e.res.len(), e0.res.len() + 1);
        fd_check(&p, &theta, 1e-5);
        // the fit moves k towards the prior's mean
        let r = fit(&p, &FitOptions { n_starts: 4, seed: 1, ..Default::default() }, None).unwrap();
        let r0 = fit(&base, &FitOptions { n_starts: 4, seed: 1, ..Default::default() }, None).unwrap();
        assert!((10f64.powf(r.best().x[1]) - 0.25).abs() < (10f64.powf(r0.best().x[1]) - 0.25).abs());
        // a Laplace prior: not least squares any more, L-BFGS-B, exact gradient
        let mut def = exp_problem();
        def.params[0].prior = Some(Prior::new(PriorKind::Laplace, 5.0, 1.0).unwrap());
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        assert!(!p.least_squares);
        fd_check(&p, &theta, 1e-5);
        // outside a uniform prior's support: the point cannot be evaluated
        let mut def = exp_problem();
        def.params[0].prior = Some(Prior::new(PriorKind::Uniform, 4.0, 6.0).unwrap());
        let p = Problem::new(def).unwrap();
        assert!(p.least_squares && p.evaluate(&[3.0, theta[1]], false, false).err().unwrap().contains("outside the support"));
    }

    #[test]
    fn lbfgsb_fits_estimated_noise() {
        // the noise of obsA estimated (not least squares): L-BFGS-B recovers the parameters, and on the least-squares
        // version of the same problem it reaches the trust-region method's optimum
        let mut def = decay_problem(0.0);
        def.params[4] = par("sigma", Scale::Log10, 1e-3, 1.0, 0.1, true);
        let p = Problem::new(def).unwrap();
        assert!(!p.least_squares);
        let r = fit(&p, &FitOptions { n_starts: 12, seed: 5, ..Default::default() }, None).unwrap();
        let b = r.best();
        let truth = [0.4f64.log10(), 0.25f64.log10(), 3f64.ln(), 20.0];
        for k in 0..4 { assert!((b.x[k] - truth[k]).abs() < 1e-3 * truth[k].abs().max(1.0), "{k}: {:?} ({:?})", b.x, b.status); }
        let q = Problem::new(decay_problem(0.02)).unwrap();
        let o = FitOptions { n_starts: 8, seed: 2, ..Default::default() };
        let (a, l) = (fit(&q, &o, None).unwrap(), fit(&q, &FitOptions { method: Method::Lbfgsb, ..o }, None).unwrap());
        assert!((a.best().nllh - l.best().nllh).abs() < 1e-6 * a.best().nllh.abs(), "{} vs {}", a.best().nllh, l.best().nllh);
        for k in 0..4 { assert!((a.best().x[k] - l.best().x[k]).abs() < 1e-4 * a.best().x[k].abs().max(1.0)); }
    }

    #[test]
    fn levenberg_marquardt_agrees_with_trf() {
        // a kinetic fit (two-state decay, two conditions, a scaled log observable): lm reaches trf's optimum, in a
        // multistart, in a profile point (refit with one parameter fixed) and in bootstrap replicates
        let q = Problem::new(decay_problem(0.02)).unwrap();
        let o = FitOptions { n_starts: 8, seed: 2, ..Default::default() };
        let (t, l) = (fit(&q, &o, None).unwrap(), fit(&q, &FitOptions { method: Method::Lm, ..o.clone() }, None).unwrap());
        assert!(l.best().status.converged(), "{:?}", l.best().status);
        assert!((t.best().nllh - l.best().nllh).abs() < 1e-8 * t.best().nllh.abs().max(1.0), "{} vs {}", t.best().nllh, l.best().nllh);
        for k in 0..4 { assert!((t.best().x[k] - l.best().x[k]).abs() < 1e-5 * t.best().x[k].abs().max(1.0), "{k}: {:?} vs {:?}", t.best().x, l.best().x); }
        let x = t.best().x.clone();
        let po = ProfileOptions { params: vec![0], max_points: 6, ..Default::default() };
        let (pt, pl) = (profile(&q, &x, &po, None).unwrap(), profile(&q, &x, &ProfileOptions { method: Method::Lm, ..po.clone() }, None).unwrap());
        let (a, b) = (&pt.params[0], &pl.params[0]);
        let close = |u: Option<f64>, v: Option<f64>| match (u, v) { (Some(u), Some(v)) => (u - v).abs() < 1e-4, (None, None) => true, _ => false };
        assert!(close(a.lower, b.lower) && close(a.upper, b.upper), "profile ends trf {:?} {:?} lm {:?} {:?}", a.lower, a.upper, b.lower, b.upper);
        let bo = BootstrapOptions { n: 20, seed: 3, ..Default::default() };
        let (bt, bl) = (bootstrap(&q, &x, &bo, None).unwrap(), bootstrap(&q, &x, &BootstrapOptions { method: Method::Lm, ..bo.clone() }, None).unwrap());
        for (u, v) in bt.replicates.iter().zip(&bl.replicates) {
            for k in 0..u.x.len() { assert!((u.x[k] - v.x[k]).abs() < 1e-4 * u.x[k].abs().max(1.0), "bootstrap {:?} vs {:?}", u.x, v.x); }
        }
        // the names, and the same refusal as trf for a problem that is not least squares
        for s in ["lm", "Levenberg-Marquardt", "levenberg_marquardt"] { assert_eq!(Method::parse(s).unwrap(), Method::Lm); }
        assert!(Method::parse("nope").err().unwrap().contains("lm or levenberg-marquardt"));
        let mut def = decay_problem(0.0);
        def.params[4] = par("sigma", Scale::Log10, 1e-3, 1.0, 0.1, true);
        let p = Problem::new(def).unwrap();
        let (et, el) = (fit(&p, &FitOptions { method: Method::LeastSquares, ..o.clone() }, None).err().unwrap(),
                        fit(&p, &FitOptions { method: Method::Lm, ..o }, None).err().unwrap());
        assert_eq!(et, el);
    }

    #[test]
    fn nelder_mead_reaches_the_gradient_methods_optimum() {
        // multistart Nelder-Mead on the decay fit reaches trf's optimum (least squares), and L-BFGS-B's on the same
        // problem with its noise estimated (not least squares); a profile point and the names work too
        let q = Problem::new(decay_problem(0.02)).unwrap();
        let mut nm = FitOptions { n_starts: 8, seed: 2, method: Method::NelderMead, ..Default::default() };
        nm.trf.max_nfev = 4000;
        let (t, n) = (fit(&q, &FitOptions { n_starts: 8, seed: 2, ..Default::default() }, None).unwrap(), fit(&q, &nm, None).unwrap());
        assert!(n.best().status.converged() && n.best().njev == 0, "{:?}", n.best().status);
        assert!((t.best().nllh - n.best().nllh).abs() < 1e-6 * t.best().nllh.abs().max(1.0), "{} vs {}", t.best().nllh, n.best().nllh);
        for k in 0..4 { assert!((t.best().x[k] - n.best().x[k]).abs() < 1e-3 * t.best().x[k].abs().max(1.0), "{k}: {:?} vs {:?}", t.best().x, n.best().x); }
        let mut def = decay_problem(0.0);
        def.params[4] = par("sigma", Scale::Log10, 1e-3, 1.0, 0.1, true);
        let p = Problem::new(def).unwrap();
        assert!(!p.least_squares);
        let (l, n) = (fit(&p, &FitOptions { n_starts: 8, seed: 2, ..Default::default() }, None).unwrap(), fit(&p, &nm, None).unwrap());
        assert!((l.best().nllh - n.best().nllh).abs() < 1e-6 * l.best().nllh.abs().max(1.0), "{} vs {}", l.best().nllh, n.best().nllh);
        let x = t.best().x.clone();
        let po = ProfileOptions { params: vec![0], max_points: 4, method: Method::NelderMead, ..Default::default() };
        assert!(profile(&q, &x, &po, None).is_ok());
        for s in ["nelder-mead", "Nelder_Mead", "nm"] { assert_eq!(Method::parse(s).unwrap(), Method::NelderMead); }
    }

    #[test]
    fn unidentifiable_parameter_is_flagged() {
        // y = a * b * S1: only the product a * b is determined
        let mut def = decay_problem(0.0);
        def.params.push(par("a", Scale::Log10, 0.1, 10.0, 1.0, true));
        def.params.push(par("b", Scale::Log10, 0.1, 10.0, 1.0, true));
        def.observables[0].formula = "a*b*S1".into();
        let p = Problem::new(def).unwrap();
        let x = [0.4f64.log10(), 0.25f64.log10(), 3f64.ln(), 20.0, 0.2, -0.2];
        let fi = fisher(&p, &x, 0.95).unwrap();
        assert!(!fi.identifiable[4] && !fi.identifiable[5] && fi.identifiable[3], "{:?}", fi.identifiable);
    }

    #[test]
    fn compartment_sizes() {
        // inflow v0 in amount/time: d[S1]/dt = v0 / C - k [S1]; S1(t) = v0/(k C) + (S1_0 - v0/(k C)) exp(-k t)
        let ant = "model comp
            compartment C = 1
            species S1 in C
            J0: -> S1; v0
            J1: S1 -> ; k*S1*C
            S1 = 2; v0 = 3; k = 0.5
        end";
        let s1 = |t: f64, c: f64, v0: f64, k: f64| v0 / (k * c) + (2.0 - v0 / (k * c)) * (-k * t).exp();
        let def = |table_c: Option<f64>| {
            let mut params = vec![par("v0", Scale::Log10, 0.01, 100.0, 3.0, true), par("k", Scale::Log10, 0.01, 10.0, 0.5, true),
                                  par("C_big", Scale::Lin, 0.1, 10.0, 4.0, false)];
            if let Some(c) = table_c { params.push(par("C", Scale::Lin, 0.1, 10.0, c, false)); }
            let mut meas = vec![];
            for c in ["one", "two", "four"] {
                for &t in &TIMES[1..] { meas.push(Measurement { condition: c.into(), observable: "y".into(), time: t, value: 1.0, ..Default::default() }); }
            }
            ProblemDef {
                sbml: sbml(ant), params,
                conditions: vec![("one".into(), vec![]), ("two".into(), vec![("C".into(), Value::Num(2.0))]),
                                 ("four".into(), vec![("C".into(), Value::Par("C_big".into()))])],
                observables: vec![obs("y", "S1", "0.1", Noise::Normal, Scale::Lin)],
                measurements: meas,
                ..Default::default()
            }
        };
        let mut p = Problem::new(def(None)).unwrap();
        p.rtol = 1e-11;
        p.atol = 1e-14;
        let (v0, k) = (2.5f64, 0.4f64);
        let theta = [v0.log10(), k.log10()];
        let y = p.simulate_measurements(&theta).unwrap();
        for (q, ms) in p.measurements.iter().enumerate() {
            let c = match ms.condition.as_str() { "one" => 1.0, "two" => 2.0, _ => 4.0 };
            assert!((y[q] - s1(ms.time, c, v0, k)).abs() < 1e-8, "{} t {}: {} vs {}", ms.condition, ms.time, y[q], s1(ms.time, c, v0, k));
        }
        fd_check(&p, &theta, 1e-5);
        // a fixed parameter-table row sets the size for every condition without its own
        let p = Problem::new(def(Some(3.0))).unwrap();
        let y = p.simulate_measurements(&theta).unwrap();
        assert!((y[0] - s1(TIMES[1], 3.0, v0, k)).abs() < 1e-6, "{} vs {}", y[0], s1(TIMES[1], 3.0, v0, k));
        // estimating a size is refused
        let mut d = def(Some(3.0));
        d.params.last_mut().unwrap().estimate = true;
        assert!(Problem::new(d).err().unwrap().contains("cannot be estimated"));
    }

    #[test]
    fn placeholders() {
        // obsA = observableParameter1 * S1 + observableParameter2 with noise noiseParameter1, filled per condition:
        // the scale is a free parameter in c1 and c2 and the number 1 in c3; the offset 0.5 or the free 'offset'.
        // The same problem written with the parameter names directly must give the same objective and gradient.
        let mut ph = decay_problem(0.02);
        ph.params.push(par("sA", Scale::Log10, 0.1, 10.0, 1.0, true));
        ph.params.push(par("offset", Scale::Lin, -1.0, 1.0, 0.0, true));
        ph.params.push(par("sdA", Scale::Lin, 0.01, 1.0, 0.1, false));
        ph.observables[0].formula = "observableParameter1_obsA * S1 + observableParameter2_obsA".into();
        ph.observables[0].noise_formula = "noiseParameter1_obsA".into();
        let mut direct = ph.clone();
        direct.observables = vec![
            obs("obsA_c12", "sA * S1 + 0.5", "sdA", Noise::Normal, Scale::Lin),
            obs("obsA_c3", "1 * S1 + offset", "0.2", Noise::Normal, Scale::Lin),
            ph.observables[1].clone(),
        ];
        for (mp, md) in ph.measurements.iter_mut().zip(direct.measurements.iter_mut()) {
            if mp.observable != "obsA" { continue; }
            if mp.condition == "c3" {
                mp.observable_parameters = vec![Value::Num(1.0), Value::Par("offset".into())];
                mp.noise_parameters = vec![Value::Num(0.2)];
                md.observable = "obsA_c3".into();
            } else {
                mp.observable_parameters = vec![Value::Par("sA".into()), Value::Num(0.5)];
                mp.noise_parameters = vec![Value::Par("sdA".into())];
                md.observable = "obsA_c12".into();
            }
        }
        let mut p = Problem::new(ph).unwrap();
        let mut q = Problem::new(direct).unwrap();
        (p.rtol, p.atol, q.rtol, q.atol) = (1e-11, 1e-14, 1e-11, 1e-14);
        assert!(p.least_squares); // sdA is fixed
        let theta = [0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0, 0.2, 0.3];
        let (a, b) = (p.evaluate(&theta, true, true).unwrap(), q.evaluate(&theta, true, true).unwrap());
        assert!((a.nllh - b.nllh).abs() < 1e-12 * a.nllh.abs(), "{} vs {}", a.nllh, b.nllh);
        for f in 0..6 { assert!((a.grad[f] - b.grad[f]).abs() < 1e-9 * (1.0 + a.grad[f].abs()), "{f}: {} vs {}", a.grad[f], b.grad[f]); }
        fd_check(&p, &theta, 1e-5);
        // a noise placeholder filled by a free parameter: no longer least squares
        let mut d = decay_problem(0.02);
        d.params.push(par("sdA", Scale::Log10, 0.01, 1.0, 0.1, true));
        d.observables[0].noise_formula = "noiseParameter1_obsA".into();
        for m in d.measurements.iter_mut().filter(|m| m.observable == "obsA") { m.noise_parameters = vec![Value::Par("sdA".into())]; }
        let mut p = Problem::new(d).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        assert!(!p.least_squares);
        fd_check(&p, &[0.6f64.log10(), 0.15f64.log10(), 2.5f64.ln(), 12.0, -1.0], 1e-5);
    }

    #[test]
    fn gradient_from_a_steady_state() {
        // the state starts at its steady state a / b and never moves, but the sensitivities relax: steps chosen on
        // the state's error alone would jump over that
        let ant = "model st
            compartment C = 1
            species S in C
            J1: -> S; a
            J2: S -> ; b*S
            S = 2; a = 1; b = 0.5
        end";
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("a", Scale::Lin, 0.1, 10.0, 1.0, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("y", "S", "1", Noise::Normal, Scale::Lin)],
            measurements: [1.0, 5.0, 100.0].iter().map(|&t| Measurement { condition: "c".into(), observable: "y".into(), time: t, value: 0.0, ..Default::default() }).collect(),
            ..Default::default()
        };
        let e = Problem::new(def).unwrap().evaluate(&[1.0], true, true).unwrap();
        for (j, t) in e.jac.iter().zip([1.0f64, 5.0, 100.0]) {
            let want = (1.0 - (-0.5 * t).exp()) / 0.5;
            assert!((j - want).abs() < 1e-4, "t {t}: {j} vs {want}");
        }
    }

    #[test]
    fn initial_assignment_through_assignment_rule() {
        // S1(0) = tot, where tot := a1 + 2 * a2 is an assignment rule (as in Zhao_QuantBiol2020)
        let ant = "model ar
            compartment C = 1
            species S1 in C
            J1: S1 -> ; k*S1
            tot := a1 + 2*a2
            S1 = tot
            a1 = 3; a2 = 1; k = 0.2
        end";
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("a1", Scale::Log10, 0.1, 100.0, 3.0, true), par("k", Scale::Log10, 0.01, 10.0, 0.2, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("y", "S1", "0.1", Noise::Normal, Scale::Lin)],
            measurements: TIMES.iter().map(|&t| Measurement { condition: "c".into(), observable: "y".into(), time: t, value: 1.0, ..Default::default() }).collect(),
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        let theta = [7f64.log10(), 0.3f64.log10()];
        let y = p.simulate_measurements(&theta).unwrap();
        for (q, &t) in TIMES.iter().enumerate() { assert!((y[q] - 9.0 * (-0.3 * t).exp()).abs() < 1e-8, "t {t}: {}", y[q]); }
        fd_check(&p, &theta, 1e-5);
    }

    #[test]
    fn switch_times() {
        // the inflow switches from k1 to k2 at time tsw: with tsw estimated the sensitivities jump at the switch
        // (s+ = s- + (f- - f+) dtau / dp); without the jump the gradient for tsw would be 0
        let ant = "model sw
            compartment C = 1
            species S1 in C
            J0: -> S1; piecewise(k1, time < tsw, k2)
            J1: S1 -> ; kd*S1
            S1 = 0; k1 = 2; k2 = 0.5; kd = 0.3; tsw = 4.5
        end";
        let def = |law: &str| ProblemDef {
            sbml: sbml(&ant.replace("piecewise(k1, time < tsw, k2)", law)),
            params: vec![par("k1", Scale::Log10, 0.01, 100.0, 2.0, true), par("kd", Scale::Log10, 0.01, 10.0, 0.3, true),
                         par("tsw", Scale::Lin, 1.0, 9.0, 4.5, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("y", "S1", "0.1", Noise::Normal, Scale::Lin)],
            measurements: TIMES[1..].iter().map(|&t| Measurement { condition: "c".into(), observable: "y".into(), time: t, value: 1.0, ..Default::default() }).collect(),
            ..Default::default()
        };
        // the engine's time breakpoint (time < tsw), and the form Beer_MolBioSystems2014 uses (located as a root)
        for law in ["piecewise(k1, time < tsw, k2)", "piecewise(k1, time - tsw < 0, k2)"] {
            let mut p = Problem::new(def(law)).unwrap();
            (p.rtol, p.atol) = (1e-11, 1e-14);
            let theta = [0.4f64.log10(), 0.2f64.log10(), 4.3];
            let e = p.evaluate(&theta, true, true).unwrap();
            assert!(e.grad[2].abs() > 1.0, "{law}: d nllh / d tsw = {}", e.grad[2]);
            fd_check(&p, &theta, 1e-5);
        }
    }

    #[test]
    fn state_switch() {
        // the inflow switches when S1 crosses an estimated threshold: the switch time moves with every parameter
        // through the state, dtau = -(g_x s + g_p) / (g_x f-)
        let ant = "model ss
            compartment C = 1
            species S1 in C, S2 in C
            J0: -> S1; piecewise(k1, S1 < thr, 0.2*k1)
            J1: S1 -> S2; kd*S1
            J2: S2 -> ; 0.5*S2
            S1 = 0; S2 = 0; k1 = 2; kd = 0.1; thr = 5
        end";
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("k1", Scale::Log10, 0.01, 100.0, 2.0, true), par("kd", Scale::Log10, 0.001, 10.0, 0.1, true),
                         par("thr", Scale::Lin, 1.0, 9.0, 5.0, true)],
            conditions: vec![("c".into(), vec![])],
            observables: vec![obs("y1", "S1", "0.1", Noise::Normal, Scale::Lin), obs("y2", "S2", "0.1", Noise::Normal, Scale::Lin)],
            measurements: TIMES[1..].iter().flat_map(|&t| ["y1", "y2"].map(|o| Measurement { condition: "c".into(), observable: o.into(), time: t, value: 1.0, ..Default::default() })).collect(),
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        fd_check(&p, &[2.5f64.log10(), 0.12f64.log10(), 4.0], 1e-5);
    }

    #[test]
    fn preequilibration() {
        // inflow k0*u, outflow k1*S1: pre-equilibrated with u = 1 (S1 = k0/k1), then u = 3; condition "set" also
        // sets S1(0) = 2, which overrides the pre-equilibrated value; "none" starts from the model's S1 = 0
        let ant = "model pe
            compartment C = 1
            species S1 in C
            J0: -> S1; k0*u
            J1: S1 -> ; k1*S1
            S1 = 0; k0 = 1; k1 = 0.5; u = 1
        end";
        let ms = |c: &str, pre: &str, t: f64| Measurement { condition: c.into(), preeq_condition: pre.into(), observable: "y".into(), time: t, value: 1.0, ..Default::default() };
        let mut meas = vec![];
        for &t in &TIMES { meas.extend([ms("up", "base", t), ms("set", "base", t), ms("up", "", t)]); }
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("k0", Scale::Log10, 0.01, 100.0, 1.0, true), par("k1", Scale::Log10, 0.01, 10.0, 0.5, true)],
            conditions: vec![("base".into(), vec![("u".into(), Value::Num(1.0))]), ("up".into(), vec![("u".into(), Value::Num(3.0))]),
                             ("set".into(), vec![("u".into(), Value::Num(3.0)), ("S1".into(), Value::Num(2.0))])],
            observables: vec![obs("y", "S1", "0.1", Noise::Normal, Scale::Lin)],
            measurements: meas,
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        let (k0, k1) = (1.3f64, 0.4f64);
        let theta = [k0.log10(), k1.log10()];
        let y = p.simulate_measurements(&theta).unwrap();
        let s1 = |x0: f64, t: f64| 3.0 * k0 / k1 + (x0 - 3.0 * k0 / k1) * (-k1 * t).exp();
        for (q, &t) in TIMES.iter().enumerate() {
            for (k, x0) in [k0 / k1, 2.0, 0.0].into_iter().enumerate() {
                assert!((y[3 * q + k] - s1(x0, t)).abs() < 1e-8, "t {t}, case {k}: {} vs {}", y[3 * q + k], s1(x0, t));
            }
        }
        fd_check(&p, &theta, 1e-5);
    }

    #[test]
    fn steady_state_measurements() {
        // A <-> B conserves A + B: the steady state depends on the initial state, B* = (A0 + B0) kf / (kf + kb),
        // with A0 estimated. Measured at t = 2 and at steady state, also after pre-equilibration with kf = 0.6
        // (pre-equilibration keeps the total).
        let ant = "model ab
            compartment C = 1
            species A in C, B in C
            J1: A -> B; kf*A
            J2: B -> A; kb*B
            A = 1; B = 0.5; kf = 1; kb = 0.5
        end";
        let ms = |c: &str, pre: &str, o: &str, t: f64| Measurement { condition: c.into(), preeq_condition: pre.into(), observable: o.into(), time: t, value: 1.0, ..Default::default() };
        let mut meas = vec![];
        for t in [2.0, f64::INFINITY] { for o in ["yA", "yB"] { meas.extend([ms("c", "", o, t), ms("c", "half", o, t)]); } }
        let def = ProblemDef {
            sbml: sbml(ant),
            params: vec![par("kf", Scale::Log10, 0.01, 100.0, 1.0, true), par("kb", Scale::Log10, 0.01, 10.0, 0.5, true),
                         par("A0", Scale::Lin, 0.1, 10.0, 1.0, true)],
            conditions: vec![("c".into(), vec![("A".into(), Value::Par("A0".into()))]),
                             ("half".into(), vec![("A".into(), Value::Par("A0".into())), ("kf".into(), Value::Num(0.6))])],
            observables: vec![obs("yA", "A", "0.1", Noise::Normal, Scale::Lin), obs("yB", "B", "0.1", Noise::Normal, Scale::Lin)],
            measurements: meas,
            ..Default::default()
        };
        let mut p = Problem::new(def).unwrap();
        (p.rtol, p.atol) = (1e-11, 1e-14);
        let (kf, kb, a0) = (1.2f64, 0.7f64, 2.0f64);
        let theta = [kf.log10(), kb.log10(), a0];
        let y = p.simulate_measurements(&theta).unwrap();
        let tot = a0 + 0.5;
        let k = kf + kb;
        // no pre-equilibration: B(t) = B* + (0.5 - B*) e^{-k t}
        let bs = tot * kf / k;
        let b2 = bs + (0.5 - bs) * (-k * 2.0).exp();
        // pre-equilibrated with kf = 0.6: B(0) = tot 0.6 / (0.6 + kb), A(0) = A0 (set by the condition)
        let bp = tot * 0.6 / (0.6 + kb);
        let tot2 = a0 + bp;
        let bs2 = tot2 * kf / k;
        let b2p = bs2 + (bp - bs2) * (-k * 2.0).exp();
        let want = [tot - b2, tot2 - b2p, b2, b2p, tot - bs, tot2 - bs2, bs, bs2];
        for (q, (&a, &b)) in y.iter().zip(&want).enumerate() { assert!((a - b).abs() < 1e-8, "measurement {q}: {a} vs {b}"); }
        fd_check(&p, &theta, 1e-5);
        // a steady state of a model whose rates depend on time is not defined
        let mut def = decay_problem(0.0);
        def.sbml = sbml(&DECAY.replace("k2*S2", "k2*S2*(1 + time)"));
        def.measurements[0].time = f64::INFINITY;
        assert!(Problem::new(def).err().unwrap().contains("do not depend on time"));
    }

    #[test]
    fn refuses_unsupported() {
        let mut def = decay_problem(0.0);
        def.observables[0].formula = "observableParameter1_obsA * S1".into(); // a placeholder no measurement fills
        assert!(Problem::new(def).err().unwrap().contains("has 1 placeholder"));
        let mut def = decay_problem(0.0);
        def.observables[0].formula = "observableParameter2_obsA * S1".into(); // numbered from 1
        assert!(Problem::new(def).err().unwrap().contains("observableParameter1_obsA is missing"));
        let mut def = decay_problem(0.0);
        def.observables[0].formula = "nope * S1".into();
        assert!(Problem::new(def).err().unwrap().contains("unknown symbol 'nope'"));
        let mut def = decay_problem(0.0);
        def.conditions[0].1.push(("nope".into(), Value::Num(1.0)));
        assert!(Problem::new(def).err().unwrap().contains("not a parameter"));
    }
}
