//! Python binding of the fitting core: `roadrunner_nitro.core.FitProblem`. The public, documented layer is
//! python/roadrunner_nitro/fit.py; this class takes and returns plain values and numpy arrays.
use super::global::{Global, GlobalOptions};
use super::optimize::{fisher_dof, fit_observed, FitOptions, Method};
use super::bootstrap::{bootstrap, BootstrapOptions, Kind};
use super::predict::{PredPoint, Prediction};
use super::profile::{profile, ProfileOptions};
use super::laplace::laplace;
use super::sample::{sample, ParamSummary, SampleOptions, SampleProgress, SampleState, Sampler};
use super::problem::{LazyProblem, Measurement, Noise, ObservableDef, ParamDef, Prior, Problem, ProblemDef, Scale, Value};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Mutex;

/// Bad input, and any failure of fit, profile and bootstrap: roadrunner_nitro.RoadRunnerError, the engine's class, a
/// ValueError and a RuntimeError (so code catching either keeps working).
fn verr(e: String) -> PyErr {
    static T: pyo3::sync::PyOnceLock<Py<pyo3::types::PyType>> = pyo3::sync::PyOnceLock::new();
    Python::attach(|py| match T.import(py, "roadrunner_nitro.roadrunner", "RoadRunnerError") {
        Ok(t) => PyErr::from_type(t.clone(), e),
        Err(_) => PyValueError::new_err(e), // the package is not importable: the raw core alone
    })
}
fn rerr(e: String) -> PyErr { PyRuntimeError::new_err(e) }

fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
}

/// FitProblem(sbml): a fitting problem on an SBML model (text). FitProblem.from_petab(yaml_path) loads PEtab v1.
/// Compiled on first use and again after a change. Parameter vectors (theta) hold the free parameters in
/// `free_ids` order, each on its scale. Evaluation errors (a failed simulation) raise RuntimeError; bad input
/// raises ValueError.
#[pyclass(name = "FitProblem", module = "roadrunner_nitro.core")]
pub struct PyFitProblem { h: LazyProblem }

impl PyFitProblem {
    fn get(&mut self) -> PyResult<&Problem> { self.h.get().map_err(verr) }
    fn changed(&mut self) -> &mut ProblemDef { self.h.changed() }
}

fn theta(p: &Problem, t: PyReadonlyArray1<f64>) -> PyResult<Vec<f64>> {
    let t: Vec<f64> = t.as_array().iter().copied().collect();
    if t.len() != p.n_free() { return Err(verr(format!("expected {} parameter values, got {}", p.n_free(), t.len()))); }
    Ok(t)
}

#[pymethods]
impl PyFitProblem {
    #[new]
    fn new(sbml: String) -> PyResult<Self> {
        crate::sbml::from_sbml(&sbml).map_err(|e| verr(e.to_string()))?;
        Ok(PyFitProblem { h: LazyProblem::new(ProblemDef { sbml, ..Default::default() }) })
    }

    #[staticmethod]
    fn from_petab(py: Python<'_>, path: String) -> PyResult<Self> {
        let def = py.detach(|| super::petab::load(std::path::Path::new(&path))).map_err(verr)?;
        let mut p = PyFitProblem { h: LazyProblem::new(def) };
        p.get()?;
        Ok(p)
    }

    /// prior: None, or (type, a, b) with PEtab's prior types (normal: mean, sd; uniform: lower, upper; ...).
    #[pyo3(signature = (id, scale="lin", lower=f64::NAN, upper=f64::NAN, nominal=f64::NAN, estimate=true, prior=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_parameter(&mut self, id: String, scale: &str, lower: f64, upper: f64, nominal: f64, estimate: bool,
                     prior: Option<(String, f64, f64)>) -> PyResult<()> {
        if self.h.def.params.iter().any(|q| q.id == id) { return Err(verr(format!("parameter '{id}' already added"))); }
        let scale = Scale::parse(scale).map_err(verr)?;
        let prior = match prior { None => None, Some((k, a, b)) => Prior::parse(&k, &format!("{a};{b}")).map_err(verr)? };
        self.changed().params.push(ParamDef { id, scale, lb: lower, ub: upper, nominal, estimate, prior });
        Ok(())
    }

    /// overrides: [(target, value)], value a number, a parameter id, or None / NaN (keep the model's value).
    #[pyo3(signature = (id, overrides=vec![]))]
    fn add_condition(&mut self, id: String, overrides: Vec<(String, Option<Bound<'_, PyAny>>)>) -> PyResult<()> {
        if self.h.def.conditions.iter().any(|c| c.0 == id) { return Err(verr(format!("condition '{id}' already added"))); }
        let mut e = vec![];
        for (t, v) in overrides {
            let v = match v {
                None => Value::Num(f64::NAN),
                Some(v) => match v.extract::<f64>() { Ok(x) => Value::Num(x), Err(_) => Value::Par(v.extract::<String>()?) },
            };
            e.push((t, v));
        }
        self.changed().conditions.push((id, e));
        Ok(())
    }

    #[pyo3(signature = (id, formula, noise_formula, transformation="lin", noise="normal"))]
    fn add_observable(&mut self, id: String, formula: String, noise_formula: String, transformation: &str, noise: &str) -> PyResult<()> {
        if self.h.def.observables.iter().any(|o| o.id == id) { return Err(verr(format!("observable '{id}' already added"))); }
        let o = ObservableDef { id, formula, noise_formula, transform: Scale::parse(transformation).map_err(verr)?, noise: Noise::parse(noise).map_err(verr)? };
        self.changed().observables.push(o);
        Ok(())
    }

    #[pyo3(signature = (condition, observable, times, values, preequilibration=None))]
    fn add_measurements(&mut self, condition: String, observable: String, times: Vec<f64>, values: Vec<f64>,
                        preequilibration: Option<String>) -> PyResult<()> {
        if times.len() != values.len() { return Err(verr("times and values differ in length".into())); }
        let pre = preequilibration.unwrap_or_default();
        self.changed().measurements.extend(times.into_iter().zip(values).map(|(time, value)|
            Measurement { condition: condition.clone(), preeq_condition: pre.clone(), observable: observable.clone(), time, value, ..Default::default() }));
        Ok(())
    }

    #[getter] fn rtol(&self) -> f64 { self.h.tol().0 }
    #[getter] fn atol(&self) -> f64 { self.h.tol().1 }
    #[setter] fn set_rtol(&mut self, v: f64) -> PyResult<()> { self.set_tol(v, self.h.tol().1) }
    #[setter] fn set_atol(&mut self, v: f64) -> PyResult<()> { self.set_tol(self.h.tol().0, v) }

    fn set_tol(&mut self, rtol: f64, atol: f64) -> PyResult<()> { self.h.set_tol(rtol, atol).map_err(verr) }

    /// How gradients of the objective are computed: 'forward' (forward sensitivities, the default) or 'adjoint'
    /// (one backward run per condition, where the condition allows it; forward elsewhere).
    #[getter] fn gradient_method(&self) -> &'static str {
        match self.h.gradient() { crate::fit::problem::Gradient::Forward => "forward", crate::fit::problem::Gradient::Adjoint => "adjoint" }
    }
    #[setter] fn set_gradient_method(&mut self, v: &str) -> PyResult<()> { self.h.set_gradient(v).map_err(verr) }
    /// Per simulated condition: (id, None if its gradient can be adjoint, else why it uses forward sensitivities).
    fn adjoint_coverage(&mut self) -> PyResult<Vec<(String, Option<String>)>> { Ok(self.get()?.adjoint_coverage()) }

    /// The model (SBML text).
    #[getter] fn sbml(&self) -> String { self.h.def.sbml.clone() }
    #[getter] fn free_ids(&mut self) -> PyResult<Vec<String>> { Ok(self.get()?.free_ids()) }
    #[getter] fn free_scales(&mut self) -> PyResult<Vec<String>> {
        let p = self.get()?;
        Ok(p.free.iter().map(|&j| p.params[j].scale.name().to_string()).collect())
    }
    #[getter] fn lower_bounds<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> { let b = self.get()?.bounds().0; arr(py, b.clone(), &[b.len()]) }
    #[getter] fn upper_bounds<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> { let b = self.get()?.bounds().1; arr(py, b.clone(), &[b.len()]) }
    #[getter] fn nominal_values<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> { let b = self.get()?.nominal(); arr(py, b.clone(), &[b.len()]) }
    #[getter] fn least_squares(&mut self) -> PyResult<bool> { Ok(self.get()?.least_squares) }
    /// The parameter table: [(id, scale, lower, upper, nominal, estimate)], bounds and nominal linear.
    /// (Nominal values as the compiled problem has them: model symbols without one take the model's value.)
    #[getter] fn parameters(&mut self) -> Vec<(String, String, f64, f64, f64, bool)> {
        let row = |p: &ParamDef| (p.id.clone(), p.scale.name().into(), p.lb, p.ub, p.nominal, p.estimate);
        match self.get() {
            Ok(p) => p.params.iter().map(row).collect(),
            Err(_) => self.h.def.params.iter().map(row).collect(),
        }
    }
    /// The measurements: [(condition, observable, time, value)].
    #[getter] fn measurements(&self) -> Vec<(String, String, f64, f64)> {
        self.h.def.measurements.iter().map(|m| (m.condition.clone(), m.observable.clone(), m.time, m.value)).collect()
    }
    /// The pre-equilibration condition of every measurement ("" = none).
    #[getter] fn preequilibration_conditions(&self) -> Vec<String> {
        self.h.def.measurements.iter().map(|m| m.preeq_condition.clone()).collect()
    }
    /// The observables: [(id, formula, noise formula, transformation, noise distribution)].
    #[getter] fn observables(&self) -> Vec<(String, String, String, String, String)> {
        self.h.def.observables.iter().map(|o| (o.id.clone(), o.formula.clone(), o.noise_formula.clone(), o.transform.name().into(),
            match o.noise { Noise::Normal => "normal".into(), Noise::Laplace => "laplace".into() })).collect()
    }
    #[getter] fn condition_ids(&self) -> Vec<String> { self.h.def.conditions.iter().map(|c| c.0.clone()).collect() }

    /// Negative log-likelihood at theta.
    fn objective(&mut self, py: Python<'_>, theta_: PyReadonlyArray1<f64>) -> PyResult<f64> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        py.detach(|| p.evaluate(&t, false, false)).map(|e| e.nllh).map_err(rerr)
    }

    /// (negative log-likelihood, its gradient) at theta.
    fn gradient<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<(f64, Bound<'py, PyAny>)> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let e = py.detach(|| p.evaluate(&t, true, false)).map_err(rerr)?;
        let n = e.grad.len();
        Ok((e.nllh, arr(py, e.grad, &[n])?))
    }

    fn residuals<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let e = py.detach(|| p.evaluate(&t, false, true)).map_err(rerr)?;
        let m = e.res.len();
        arr(py, e.res, &[m])
    }

    /// (residuals, Jacobian [measurements, free parameters]).
    fn residual_jacobian<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let p = self.get()?;
        let (t, n) = (theta(p, theta_)?, p.n_free());
        let e = py.detach(|| p.evaluate(&t, false, true)).map_err(rerr)?;
        let m = e.res.len();
        Ok((arr(py, e.res, &[m])?, arr(py, e.jac, &[m, n])?))
    }

    fn simulate_measurements<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let y = py.detach(|| p.simulate_measurements(&t)).map_err(rerr)?;
        let m = y.len();
        arr(py, y, &[m])
    }

    /// Residual table [measurements, 5]: measurement, simulation, sigma, residual (measurement - simulation),
    /// standardized residual ((h(measurement) - h(simulation)) / sigma), in measurement order.
    fn residual_table<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyAny>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let r = py.detach(|| p.residual_table(&t)).map_err(rerr)?;
        let m = r.len();
        arr(py, r.into_iter().flatten().collect(), &[m, 5])
    }

    /// Multistart least squares, or a global method then local polishing. callback(finished, total, best) is
    /// called after each start, and during a global stage after each generation (evaluations, budget, best), from
    /// a worker thread holding the GIL; a true return value cancels. on_eval(start, nfev, value) is called after every
    /// evaluation of a local start (progress inside long starts), likewise. Returns a dict of per-start results, best first.
    #[pyo3(signature = (n_starts=10, seed=0, threads=0, x0=None, ftol=None, xtol=1e-8, gtol=None, max_nfev=0, callback=None,
                        global_method=None, population=0, max_evals=0, polish=true, on_eval=None, method="auto"))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(&mut self, py: Python<'py>, n_starts: usize, seed: u64, threads: usize, x0: Option<Vec<f64>>, ftol: Option<f64>, xtol: f64,
                gtol: Option<f64>, max_nfev: usize, callback: Option<Py<PyAny>>, global_method: Option<String>, population: usize,
                max_evals: usize, polish: bool, on_eval: Option<Py<PyAny>>, method: &str) -> PyResult<Bound<'py, PyDict>> {
        if n_starts == 0 { return Err(verr("n_starts must be >= 1".into())); }
        let global = global_method.as_deref().map(Global::parse).transpose().map_err(verr)?;
        let p = self.get()?;
        let method = Method::parse(method).map_err(verr)?;
        let mut o = FitOptions { n_starts, seed, threads, x0, global, polish, method,
                                 global_opts: GlobalOptions { population, max_evals, ..Default::default() }, ..Default::default() };
        o.trf.xtol = xtol;
        o.set_max_nfev(max_nfev);
        // ftol and gtol given (None: trf's 1e-8 and L-BFGS-B's own 1e-12 and 1e-8) apply to every local method
        if let Some(v) = ftol { o.set_ftol(v); }
        if let Some(v) = gtol { o.set_gtol(v); }
        let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let Some(cb) = &callback else { return false };
            Python::attach(|py| match cb.call1(py, (done, total, best)).and_then(|r| r.is_truthy(py)) {
                Ok(stop) => stop,
                Err(e) => { cb_err.lock().unwrap().get_or_insert(e); true }
            })
        };
        let eval_cb = |start: usize, nfev: usize, value: f64| -> bool {
            let Some(cb) = &on_eval else { return false };
            Python::attach(|py| match cb.call1(py, (start, nfev, value)).and_then(|r| r.is_truthy(py)) {
                Ok(stop) => stop,
                Err(e) => { cb_err.lock().unwrap().get_or_insert(e); true }
            })
        };
        let r = py.detach(|| fit_observed(p, &o, callback.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync)),
                                          on_eval.is_some().then_some(&eval_cb as &(dyn Fn(usize, usize, f64) -> bool + Sync))))
            .map_err(verr)?;
        if let Some(e) = cb_err.into_inner().unwrap() { return Err(e); }
        let (ns, n) = (r.starts.len(), r.ids.len());
        let d = PyDict::new(py);
        d.set_item("ids", r.ids.clone())?;
        d.set_item("start", r.starts.iter().map(|s| s.start).collect::<Vec<_>>())?;
        d.set_item("x", arr(py, r.starts.iter().flat_map(|s| s.x.clone()).collect(), &[ns, n])?)?;
        d.set_item("x0", arr(py, r.starts.iter().flat_map(|s| s.x0.clone()).collect(), &[ns, n])?)?;
        d.set_item("value", arr(py, r.starts.iter().map(|s| s.nllh).collect(), &[ns])?)?;
        d.set_item("status", r.starts.iter().map(|s| s.status.code()).collect::<Vec<_>>())?;
        d.set_item("message", r.starts.iter().map(|s| s.status.message()).collect::<Vec<_>>())?;
        d.set_item("converged", r.starts.iter().map(|s| s.status.converged()).collect::<Vec<_>>())?;
        d.set_item("nfev", r.starts.iter().map(|s| s.nfev).collect::<Vec<_>>())?;
        d.set_item("njev", r.starts.iter().map(|s| s.njev).collect::<Vec<_>>())?;
        d.set_item("nit", r.starts.iter().map(|s| s.nit).collect::<Vec<_>>())?;
        let (aic, aicc, bic) = r.information_criteria();
        d.set_item("n_data", r.n_data)?;
        d.set_item("k", r.k)?;
        d.set_item("log_likelihood", r.log_likelihood)?;
        d.set_item("aic", aic)?;
        d.set_item("aicc", aicc)?;
        d.set_item("bic", bic)?;
        if let Some(g) = &r.global {
            let gd = PyDict::new(py);
            gd.set_item("method", g.method.name())?;
            gd.set_item("best", g.best)?;
            gd.set_item("nfev", g.nfev)?;
            gd.set_item("generations", g.ngen)?;
            gd.set_item("message", g.status.message())?;
            d.set_item("global_stage", gd)?;
        }
        Ok(d)
    }

    /// Profile likelihood from theta (an optimum): a dict of ids, level, threshold, f_opt, x_opt, better (None or
    /// (f, x)) and profiles: one dict per profiled parameter (id, index, value, nllh, x, lower, upper, end_lower,
    /// end_upper, identifiable). params: free-parameter ids to profile (None: all). callback(finished walks,
    /// total, lowest objective seen) as for fit.
    #[pyo3(signature = (theta_, level=0.95, params=None, max_points=100, threads=0, callback=None, method="auto"))]
    #[allow(clippy::too_many_arguments)]
    fn profile<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>, level: f64, params: Option<Vec<String>>,
                    max_points: usize, threads: usize, callback: Option<Py<PyAny>>, method: &str) -> PyResult<Bound<'py, PyDict>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let ids = p.free_ids();
        let ks = match params {
            None => vec![],
            Some(v) => v.iter().map(|id| ids.iter().position(|x| x == id).ok_or_else(|| verr(format!("'{id}' is not a free parameter"))))
                .collect::<PyResult<Vec<usize>>>()?,
        };
        if max_points == 0 { return Err(verr("max_points must be >= 1".into())); }
        let o = ProfileOptions { level, params: ks, max_points, threads, method: Method::parse(method).map_err(verr)?, ..Default::default() };
        let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let Some(cb) = &callback else { return false };
            Python::attach(|py| match cb.call1(py, (done, total, best)).and_then(|r| r.is_truthy(py)) {
                Ok(stop) => stop,
                Err(e) => { cb_err.lock().unwrap().get_or_insert(e); true }
            })
        };
        let r = py.detach(|| profile(p, &t, &o, callback.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync))))
            .map_err(verr)?;
        if let Some(e) = cb_err.into_inner().unwrap() { return Err(e); }
        let n = r.ids.len();
        let d = PyDict::new(py);
        d.set_item("ids", r.ids.clone())?;
        d.set_item("level", r.level)?;
        d.set_item("threshold", r.threshold)?;
        d.set_item("f_opt", r.f_opt)?;
        d.set_item("x_opt", arr(py, r.x_opt.clone(), &[n])?)?;
        match &r.better {
            Some((f, x)) => d.set_item("better", (*f, arr(py, x.clone(), &[n])?))?,
            None => d.set_item("better", py.None())?,
        }
        let mut profs = vec![];
        for pp in &r.params {
            let m = pp.points.len();
            let q = PyDict::new(py);
            q.set_item("id", pp.id.clone())?;
            q.set_item("index", pp.index)?;
            q.set_item("value", arr(py, pp.points.iter().map(|x| x.value).collect(), &[m])?)?;
            q.set_item("nllh", arr(py, pp.points.iter().map(|x| x.nllh).collect(), &[m])?)?;
            q.set_item("x", arr(py, pp.points.iter().flat_map(|x| x.x.clone()).collect(), &[m, n])?)?;
            q.set_item("lower", pp.lower)?;
            q.set_item("upper", pp.upper)?;
            q.set_item("end_lower", pp.end_lower.message())?;
            q.set_item("end_upper", pp.end_upper.message())?;
            q.set_item("identifiable", pp.identifiable())?;
            profs.push(q);
        }
        d.set_item("profiles", profs)?;
        Ok(d)
    }

    /// Bootstrap from theta (a fit): a dict of ids, kind, level, x_opt, x (replicates x free parameters), value,
    /// converged (used in the intervals: the replicate's fit ended at a minimum), lower, upper, median (percentile
    /// intervals over those replicates), n_failed (the ones left out). Each replicate
    /// is fitted from theta (n_starts > 1: also from n_starts - 1 Latin hypercube points; global_method: after a
    /// global search of the box, with population and max_evals as for fit), the lowest objective kept.
    #[pyo3(signature = (theta_, kind="parametric", n=1000, seed=0, level=0.95, threads=0, callback=None, method="auto",
                        n_starts=1, global_method=None, population=0, max_evals=0))]
    #[allow(clippy::too_many_arguments)]
    fn bootstrap<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>, kind: &str, n: usize, seed: u64, level: f64,
                      threads: usize, callback: Option<Py<PyAny>>, method: &str, n_starts: usize, global_method: Option<String>,
                      population: usize, max_evals: usize) -> PyResult<Bound<'py, PyDict>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let global = global_method.as_deref().map(Global::parse).transpose().map_err(verr)?;
        let o = BootstrapOptions { kind: Kind::parse(kind).map_err(verr)?, n, seed, level, threads, method: Method::parse(method).map_err(verr)?,
                                   starts: n_starts.max(1), global,
                                   global_opts: GlobalOptions { population, max_evals, ..Default::default() }, ..Default::default() };
        let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
        let progress = |done: usize, total: usize, best: f64| -> bool {
            let Some(cb) = &callback else { return false };
            Python::attach(|py| match cb.call1(py, (done, total, best)).and_then(|r| r.is_truthy(py)) {
                Ok(stop) => stop,
                Err(e) => { cb_err.lock().unwrap().get_or_insert(e); true }
            })
        };
        let r = py.detach(|| bootstrap(p, &t, &o, callback.is_some().then_some(&progress as &(dyn Fn(usize, usize, f64) -> bool + Sync))))
            .map_err(verr)?;
        if let Some(e) = cb_err.into_inner().unwrap() { return Err(e); }
        let (nr, nf) = (r.replicates.len(), r.ids.len());
        let d = PyDict::new(py);
        d.set_item("ids", r.ids.clone())?;
        d.set_item("kind", r.kind.name())?;
        d.set_item("level", r.level)?;
        d.set_item("x_opt", arr(py, r.x_opt.clone(), &[nf])?)?;
        d.set_item("x", arr(py, r.replicates.iter().flat_map(|q| q.x.clone()).collect(), &[nr, nf])?)?;
        d.set_item("value", arr(py, r.replicates.iter().map(|q| q.nllh).collect(), &[nr])?)?;
        d.set_item("converged", r.replicates.iter().map(|q| q.used()).collect::<Vec<_>>())?;
        d.set_item("message", r.replicates.iter().map(|q| q.message()).collect::<Vec<_>>())?;
        d.set_item("value_theta", arr(py, r.replicates.iter().map(|q| q.nllh_theta).collect(), &[nr])?)?;
        d.set_item("at_bound", r.at_bound.clone())?;
        d.set_item("lower", arr(py, r.lower.clone(), &[nf])?)?;
        d.set_item("upper", arr(py, r.upper.clone(), &[nf])?)?;
        d.set_item("median", arr(py, r.median.clone(), &[nf])?)?;
        d.set_item("n_failed", r.n_failed)?;
        Ok(d)
    }

    /// Posterior samples (fit::sample): a dict of the draws, their summary and diagnostics, and a SampleState that
    /// continues the run (pass it back as `state` for more iterations). starts: points on the parameter scales,
    /// cycled over the chains (empty: the nominal values); burn_in -1: found (Geweke's test, and every chain in the bulk).
    #[pyo3(signature = (n, chains=4, temperatures=1, max_temperature=1e3, adapt_ladder=true, burn_in=-1, thin=1, seed=0,
                        threads=0, starts=vec![], level=0.95, hpd=false, callback=None, state=None, cov=None, sampler="metropolis",
                        warmup=1000, max_depth=10, target_accept=0.8, max_draws=1_000_000))]
    #[allow(clippy::too_many_arguments)]
    fn sample<'py>(&mut self, py: Python<'py>, n: usize, chains: usize, temperatures: usize, max_temperature: f64, adapt_ladder: bool,
                   burn_in: i64, thin: usize, seed: u64, threads: usize, starts: Vec<Vec<f64>>, level: f64, hpd: bool,
                   callback: Option<Py<PyAny>>, state: Option<PyRef<'py, PySampleState>>, cov: Option<Vec<f64>>, sampler: &str,
                   warmup: usize, max_depth: usize, target_accept: f64, max_draws: usize) -> PyResult<(Bound<'py, PyDict>, PySampleState)> {
        let p = self.get()?;
        let o = SampleOptions { n, chains, temperatures, max_temperature, adapt_ladder, burn_in: (burn_in >= 0).then_some(burn_in as usize),
                                thin, max_draws, seed, threads, start: starts, level, hpd, cov, sampler: Sampler::parse(sampler).map_err(verr)?,
                                warmup, max_depth, target_accept };
        let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
        let progress = |done: usize, total: usize, acc: f64| -> bool {
            let Some(cb) = &callback else { return false };
            Python::attach(|py| match cb.call1(py, (done, total, acc)).and_then(|r| r.is_truthy(py)) {
                Ok(stop) => stop,
                Err(e) => { cb_err.lock().unwrap().get_or_insert(e); true }
            })
        };
        let resume = state.map(|s| s.s.clone());
        let r = py.detach(|| sample(p, &o, resume, callback.is_some().then_some(&progress as SampleProgress))).map_err(verr)?;
        if let Some(e) = cb_err.into_inner().unwrap() { return Err(e); }
        let (nc, d) = (r.state.draws.len(), r.ids.len());
        let kept = r.state.draws[0].len() / d;
        let col = |f: &dyn Fn(&ParamSummary) -> f64| r.summary.iter().map(f).collect::<Vec<f64>>();
        let out = PyDict::new(py);
        out.set_item("ids", r.ids.clone())?;
        out.set_item("draws", arr(py, r.state.draws.concat(), &[nc, kept, d])?)?;
        out.set_item("logpost", arr(py, r.state.logpost.concat(), &[nc, kept])?)?;
        out.set_item("burn_in", r.burn_in)?;
        out.set_item("burn_in_failed", r.burn_in_failed)?;
        for (k, f) in [("mean", &(|s: &ParamSummary| s.mean) as &dyn Fn(&ParamSummary) -> f64), ("median", &|s| s.median), ("sd", &|s| s.sd),
                       ("lower", &|s| s.lower), ("upper", &|s| s.upper), ("rhat", &|s| s.rhat), ("ess_bulk", &|s| s.ess_bulk),
                       ("ess_tail", &|s| s.ess_tail)] {
            out.set_item(k, arr(py, col(f), &[d])?)?;
        }
        out.set_item("flagged", r.flagged().iter().map(|&i| r.ids[i].clone()).collect::<Vec<_>>())?;
        out.set_item("acceptance", r.acceptance.clone())?;
        out.set_item("swap_rate", r.state.swap_rate.clone())?;
        out.set_item("betas", r.state.betas.clone())?;
        out.set_item("iterations", r.state.iterations)?;
        out.set_item("evaluations", r.state.evaluations)?;
        out.set_item("thin", r.state.thin)?;  // the current step (max_draws may have doubled it)
        out.set_item("level", r.level)?;
        out.set_item("hpd", r.hpd)?;
        out.set_item("cancelled", r.cancelled)?;
        out.set_item("divergences", r.divergences.clone())?;
        out.set_item("step_size", r.step_size.clone())?;
        out.set_item("mean_tree_depth", r.mean_tree_depth.clone())?;
        out.set_item("sampler", if r.state.nuts.is_some() { "nuts" } else { "metropolis" })?;
        Ok((out, PySampleState { s: r.state }))
    }

    /// Laplace approximation at theta (fit::laplace): a dict of x, hessian, cov, sd, determined, poor_directions,
    /// positive_definite.
    fn laplace<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyDict>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let l = py.detach(|| laplace(p, &t)).map_err(verr)?;
        let d = l.x.len();
        let out = PyDict::new(py);
        out.set_item("ids", l.ids)?;
        out.set_item("x", arr(py, l.x, &[d])?)?;
        out.set_item("hessian", arr(py, l.hessian, &[d, d])?)?;
        out.set_item("cov", arr(py, l.cov, &[d, d])?)?;
        out.set_item("sd", arr(py, l.sd, &[d])?)?;
        out.set_item("determined", l.determined)?;
        out.set_item("poor_directions", l.poor_directions)?;
        out.set_item("positive_definite", l.positive_definite)?;
        Ok(out)
    }

    /// (likelihood part, prior part) of the objective at theta: the negative log-likelihood of the data and the
    /// priors' negative log densities; their sum is the objective.
    fn objective_parts(&mut self, theta_: PyReadonlyArray1<f64>) -> PyResult<(f64, f64)> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let e = p.evaluate(&t, false, false).map_err(rerr)?;
        Ok((e.nllh - e.prior, e.prior))
    }

    /// Fisher-information (Wald) intervals at theta: a dict of x, sd, lower, upper, identifiable, cov, corr. With dof,
    /// the interval multiplier is Student's t with that many degrees of freedom (an estimated error), else normal.
    #[pyo3(signature = (theta_, level=0.95, dof=None))]
    fn fisher<'py>(&mut self, py: Python<'py>, theta_: PyReadonlyArray1<f64>, level: f64, dof: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let p = self.get()?;
        let t = theta(p, theta_)?;
        let f = py.detach(|| fisher_dof(p, &t, level, dof)).map_err(rerr)?;
        let n = f.x.len();
        let d = PyDict::new(py);
        d.set_item("ids", f.ids)?;
        d.set_item("x", arr(py, f.x, &[n])?)?;
        d.set_item("sd", arr(py, f.sd, &[n])?)?;
        d.set_item("lower", arr(py, f.lower, &[n])?)?;
        d.set_item("upper", arr(py, f.upper, &[n])?)?;
        d.set_item("identifiable", f.identifiable)?;
        d.set_item("cov", arr(py, f.cov, &[n, n])?)?;
        d.set_item("corr", arr(py, f.corr, &[n, n])?)?;
        d.set_item("level", level)?;
        Ok(d)
    }

    /// A prediction of this problem: points [(condition, preequilibration or "", output, time)], output an
    /// observable id or a formula over model symbols; conditions: extra conditions [(id, [(target, value)])] the
    /// points may use, values as add_condition's.
    #[pyo3(signature = (points, conditions=vec![]))]
    fn prediction(&mut self, py: Python<'_>, points: Vec<(String, String, String, f64)>,
                  conditions: Vec<(String, Vec<(String, Option<Bound<'_, PyAny>>)>)>) -> PyResult<PyFitPrediction> {
        let mut conds = vec![];
        for (id, ov) in conditions {
            let mut e = vec![];
            for (t, v) in ov {
                let v = match v {
                    None => Value::Num(f64::NAN),
                    Some(v) => match v.extract::<f64>() { Ok(x) => Value::Num(x), Err(_) => Value::Par(v.extract::<String>()?) },
                };
                e.push((t, v));
            }
            conds.push((id, e));
        }
        let pts: Vec<PredPoint> = points.into_iter().map(|(condition, preeq, output, time)| PredPoint { condition, preeq, output, time }).collect();
        let (def, tol) = (self.h.def.clone(), self.h.tol());
        let pr = py.detach(|| Prediction::new(&def, &conds, &pts, tol.0, tol.1)).map_err(verr)?;
        Ok(PyFitPrediction { p: pr })
    }
}

/// A prediction made by FitProblem.prediction: its outputs at the requested points, and bands. Parameter vectors
/// as the problem's.
/// The state of a sampling run (FitProblem.sample): opaque, passed back to continue the run.
#[pyclass(name = "SampleState", module = "roadrunner_nitro.core")]
pub struct PySampleState { s: SampleState }

#[pymethods]
impl PySampleState {
    /// Iterations run so far.
    #[getter]
    fn iterations(&self) -> usize { self.s.iterations }
}

#[pyclass(name = "FitPrediction", module = "roadrunner_nitro.core")]
pub struct PyFitPrediction { p: Prediction }

#[pymethods]
impl PyFitPrediction {
    #[getter] fn n_points(&self) -> usize { self.p.points.len() }

    fn values<'py>(&self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyAny>> {
        let t = theta(&self.p.problem, theta_)?;
        let y = py.detach(|| self.p.values(&t)).map_err(rerr)?;
        let m = y.len();
        arr(py, y, &[m])
    }

    /// (values, derivatives [points, free parameters]).
    fn values_sens<'py>(&self, py: Python<'py>, theta_: PyReadonlyArray1<f64>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let t = theta(&self.p.problem, theta_)?;
        let n = t.len();
        let (y, dy) = py.detach(|| self.p.values_sens(&t)).map_err(rerr)?;
        let m = y.len();
        Ok((arr(py, y, &[m])?, arr(py, dy, &[m, n])?))
    }

    /// Linearized bands: [points, 4] of value, sd, lower, upper, from cov [n, n] (a covariance of theta). With dof,
    /// Student's t multiplier (an estimated error), else normal.
    #[pyo3(signature = (theta_, cov, level, dof=None))]
    fn linear<'py>(&self, py: Python<'py>, theta_: PyReadonlyArray1<f64>, cov: PyReadonlyArray1<f64>, level: f64, dof: Option<f64>) -> PyResult<Bound<'py, PyAny>> {
        let t = theta(&self.p.problem, theta_)?;
        let c: Vec<f64> = cov.as_array().iter().copied().collect();
        let b = py.detach(|| self.p.linear_dof(&t, &c, level, dof)).map_err(verr)?;
        let m = b.len();
        arr(py, b.into_iter().flatten().collect(), &[m, 4])
    }

    /// Ensemble bands: ([points, 3] of median, lower, upper, members that failed), thetas flattened members x n.
    /// noise_seed: add one draw of the measurement noise per member and point, from this seed (None: no noise).
    #[pyo3(signature = (thetas, level, noise_seed=None))]
    fn ensemble<'py>(&self, py: Python<'py>, thetas: PyReadonlyArray1<f64>, level: f64, noise_seed: Option<u64>) -> PyResult<(Bound<'py, PyAny>, usize)> {
        let t: Vec<f64> = thetas.as_array().iter().copied().collect();
        let (b, failed) = py.detach(|| match noise_seed {
            None => self.p.ensemble(&t, level),
            Some(s) => self.p.ensemble_noise(&t, level, s),
        }).map_err(verr)?;
        let m = b.len();
        Ok((arr(py, b.into_iter().flatten().collect(), &[m, 3])?, failed))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFitProblem>()?;
    m.add_class::<PySampleState>()?;
    m.add_class::<PyFitPrediction>()
}
