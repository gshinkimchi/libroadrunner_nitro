"""Parameter estimation: fit SBML models to data, with exact gradients, local and global optimizers, and
confidence intervals (profile likelihood, bootstrap, Fisher information) and prediction bands. The work happens in
Rust (roadrunner_nitro.core.FitProblem), the same core the C API (rrc_fit.h) exposes; this module adds a
Python-friendly surface, at three levels:

- `ModelFitter`: step by step, for teaching and first fits (add parameters, load data, fit, plot).
- `fit_model`: one call for the everyday case, a model and a data table; returns a `ModelFit`.
- `Problem`: everything else, for PEtab problems and full control (conditions, observables, noise models,
  priors, pre-equilibration, local and global methods, profiles, bootstrap); `Problem.fit` returns a `FitResult`.

The everyday case:

    from roadrunner_nitro import fit

    r = fit.fit_model(model, {'time': t, 'S1': s1}, ['k1', 'k2'])
    print(r)                                            # values, intervals, fit statistics
    r.plot()

A PEtab problem (versions 1 and 2):

    p = fit.Problem.from_petab('problem.yaml')
    r = p.fit(n_starts=20, seed=1)
    print(r)                                            # best objective, parameters, convergence
    r.to_dataframe()                                    # one row per start (pandas)
    p.fisher(r.best).to_dataframe()                     # 95% Wald intervals (least-squares problems)
    p.profile(r.best)                                   # profile-likelihood intervals (any problem)

or built by hand:

    p = fit.Problem.from_antimony(model_text)           # also Problem(sbml), Problem.from_roadrunner(rr)
    p.add_parameter('k1', scale='log10', lower=1e-3, upper=1e3, nominal=1)
    p.add_condition('high', {'X0': 20})                 # numbers, parameter ids, or None (model value)
    p.add_observable('obs', 'S1', noise_formula='0.1')
    p.add_measurements('high', 'obs', times, values)

Parameter vectors ("theta") hold the free parameters in `Problem.free_ids` order, each on its own scale (lin, log
or log10). Objective values are negative log-likelihoods (PEtab's convention, constants included), plus the
priors' negative log densities. A failed simulation raises RuntimeError; bad input raises ValueError. fit, profile
and bootstrap raise roadrunner_nitro.roadrunner.RoadRunnerError for both, which is a ValueError and a RuntimeError.

Covered: normal and Laplace noise, lin/log/log10 observable transformations and parameter scales, condition
overrides of parameters, initial values and compartment sizes (fixed values; sizes are not estimated),
placeholders, pre-equilibration, steady-state measurements, priors, and models with events (gradients through
events that change species, parameters or compartment sizes). Local methods: trust-region least squares,
Levenberg-Marquardt, L-BFGS-B and Nelder-Mead (`method=`); global methods: particle swarm, differential evolution
and SHADE (`global_method=`). Refused with an error: delayed events, delays and algebraic rules.
"""
from dataclasses import dataclass, field, replace
import os
from statistics import NormalDist
import warnings

import numpy as np

from . import core

__all__ = ['fit_model', 'ModelFit', 'ModelFitter', 'Problem', 'FitResult', 'FisherResult', 'ProfileResult',
           'BootstrapResult', 'PredictionBands', 'SampleResult', 'LaplaceResult']


def _unscale(scale, x):
    x = np.asarray(x, dtype=float)
    return {'lin': x, 'log': np.exp(x), 'log10': 10.0 ** x}[scale]


def _scale(scale, v):
    v = np.asarray(v, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'lin': v, 'log': np.log(v), 'log10': np.log10(v)}[scale]


def _auto_scale(lower, upper):
    """log10 for a positive range spanning a factor of 100 or more, lin otherwise."""
    lo, hi = float(lower), float(upper)
    return 'log10' if lo > 0 and np.isfinite(hi) and hi / lo >= 100 else 'lin'


def _plus_minus(v, lo, hi):
    """'+/- d' for an interval symmetric about v (to 0.1%, or the same to the 2 significant digits shown), else
    '+up/-down'."""
    up, down = hi - v, v - lo
    if abs(up - down) <= 1e-3 * max(abs(up), abs(down)) or f'{up:.2g}' == f'{down:.2g}':
        return f'+/- {0.5 * (up + down):.2g}'
    return f'+{up:.2g}/-{down:.2g}'


def _information(log_likelihood, k, n):
    """(AIC, AICc, BIC) for a log-likelihood with k estimated parameters and n data points; NaN where undefined."""
    if not np.isfinite(log_likelihood):
        return np.nan, np.nan, np.nan
    aic = 2 * k - 2 * log_likelihood
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.nan
    return float(aic), float(aicc), float(k * np.log(n) - 2 * log_likelihood)


def _pandas():
    try:
        import pandas
    except ImportError as e:
        raise ImportError('to_dataframe() needs pandas (pip install pandas)') from e
    return pandas


class Problem:
    """A fitting problem: an SBML model, a parameter table, conditions, observables and measurements.

    Problem(sbml) takes SBML text or a file path; see also from_petab, from_antimony, from_roadrunner.
    """

    def __init__(self, sbml):
        if isinstance(sbml, core.FitProblem):
            self._p = sbml
            return
        if not sbml.lstrip().startswith('<') and os.path.exists(sbml):
            with open(sbml, encoding='utf-8') as f:
                sbml = f.read()
        self._p = core.FitProblem(sbml)

    @classmethod
    def from_petab(cls, yaml_path):
        """Load a PEtab v1 problem from its YAML file."""
        return cls(core.FitProblem.from_petab(os.fspath(yaml_path)))

    @classmethod
    def from_antimony(cls, text):
        """An empty problem on a model given as Antimony text."""
        return cls(core.antimony_to_sbml(text))

    @classmethod
    def from_roadrunner(cls, rr):
        """A problem on the model loaded in a RoadRunner instance (its SBML; later changes to rr do not carry over)."""
        return cls(rr.getSBML())

    # ------------------------------------------------------------ building

    def add_parameter(self, id, scale=None, lower=np.nan, upper=np.nan, nominal=np.nan, estimate=True, prior=None):
        """A parameter-table row. Bounds and nominal value are linear values. An id that is a model parameter,
        species or compartment overrides the model's value; other ids can appear in observable and noise
        formulas and in conditions.

        nominal: the parameter's value when it is fixed, and the problem's nominal point (p.nominal) when it is
        estimated. Left out, a model parameter, species or compartment takes its value in the model; an id that is
        not in the model then has none, which a fixed parameter must have.

        scale: 'lin', 'log' or 'log10', the scale the optimizer searches on. None picks log10 for a positive range
        spanning a factor of 100 or more (rate constants, usually), so the search covers every order of magnitude
        evenly; lin otherwise.

        prior: None, or (type, a, b), PEtab's prior types: 'normal' (mean, sd), 'laplace' (location, scale),
        'uniform' (lower, upper), 'logNormal' and 'logLaplace' (of the natural log of the value), and
        'parameterScaleNormal', 'parameterScaleLaplace', 'parameterScaleUniform' (of the value on its scale). Its
        negative log density is added to the objective."""
        if scale is None:
            scale = _auto_scale(lower, upper)
        if prior is not None:
            prior = (str(prior[0]), float(prior[1]), float(prior[2]))
        self._p.add_parameter(id, scale, float(lower), float(upper), float(nominal), bool(estimate), prior)
        return self

    def add_condition(self, id, overrides=None):
        """An experimental condition: {target: value} with targets model parameters, species (initial values,
        in the species' units) or compartments (sizes) and values numbers, parameter-table ids, or None (the model's value)."""
        items = list((overrides or {}).items())
        self._p.add_condition(id, [(str(k), None if v is None else (v if isinstance(v, str) else float(v))) for k, v in items])
        return self

    def add_observable(self, id, formula, noise_formula, transformation='lin', noise='normal'):
        """An observable: formula and noise formula over model symbols, parameter-table ids and time.
        transformation: 'lin', 'log', 'log10'; noise: 'normal', 'laplace'."""
        self._p.add_observable(id, formula, str(noise_formula), transformation, noise)
        return self

    def add_measurements(self, condition, observable, times, values, preequilibration=None):
        """Measurements of an observable in a condition. A time of inf is a measurement at steady state (reached from
        the last finite time). preequilibration: a condition whose steady state the simulation starts from (states
        the simulation condition sets excepted)."""
        t = np.asarray(times, dtype=float).ravel()
        v = np.asarray(values, dtype=float).ravel()
        self._p.add_measurements(condition, observable, t.tolist(), v.tolist(), preequilibration)
        return self

    # ------------------------------------------------------------ description

    @property
    def free_ids(self):
        """Ids of the estimated (free) parameters, in the order of every parameter vector (theta)."""
        return list(self._p.free_ids)

    @property
    def scales(self):
        """Scale of each free parameter ('lin', 'log', 'log10')."""
        return list(self._p.free_scales)

    @property
    def bounds(self):
        """(lower, upper) of the free parameters, on their scales."""
        return np.asarray(self._p.lower_bounds), np.asarray(self._p.upper_bounds)

    @property
    def nominal(self):
        """Nominal values of the free parameters, on their scales."""
        return np.asarray(self._p.nominal_values)

    @property
    def least_squares(self):
        """True when the objective is a sum of squares plus a constant (normal noise, noise independent of the
        state and of the free parameters, and only normal or uniform priors). fit() then uses trust-region least
        squares on the residuals; residuals(), residual_jacobian() and fisher() need it. Other problems are fitted
        by L-BFGS-B and get intervals from profile() or bootstrap()."""
        return self._p.least_squares

    @property
    def sbml(self):
        """The problem's model as SBML text."""
        return self._p.sbml

    @property
    def rtol(self):
        """Relative tolerance of every simulation (default 1e-8); settable."""
        return self._p.rtol

    @rtol.setter
    def rtol(self, v):
        self._p.rtol = v

    @property
    def atol(self):
        """Absolute tolerance of every simulation (default 1e-12); settable."""
        return self._p.atol

    @atol.setter
    def atol(self, v):
        self._p.atol = v

    def parameter_table(self):
        """The parameter table (pandas DataFrame; bounds and nominal values linear)."""
        return _pandas().DataFrame(self._p.parameters, columns=['parameterId', 'parameterScale', 'lowerBound',
                                                                'upperBound', 'nominalValue', 'estimate'])

    def measurement_table(self, theta=None):
        """The measurements (pandas DataFrame), with the simulation at theta in a 'simulation' column if given."""
        df = _pandas().DataFrame(self._p.measurements, columns=['simulationConditionId', 'observableId', 'time', 'measurement'])
        pre = self._p.preequilibration_conditions
        if any(pre):
            df.insert(0, 'preequilibrationConditionId', pre)
        if theta is not None:
            df['simulation'] = self.simulate(theta)
        return df

    def to_linear(self, theta):
        """{id: linear value} for theta on the parameter scales."""
        return {i: float(_unscale(s, x)) for i, s, x in zip(self.free_ids, self.scales, np.asarray(theta, dtype=float))}

    def to_scale(self, values):
        """theta (on the parameter scales) from {id: linear value} or linear values in free_ids order."""
        if isinstance(values, dict):
            values = [values[i] for i in self.free_ids]
        return np.array([float(_scale(s, v)) for s, v in zip(self.scales, values)])

    def __repr__(self):
        try:
            return (f'<fit.Problem: {len(self.free_ids)} free parameters, {len(self._p.measurements)} measurements, '
                    f'{len(self._p.condition_ids)} conditions, {len(self._p.observables)} observables>')
        except Exception as e:  # does not compile yet
            return f'<fit.Problem (not compiled: {e})>'

    # ------------------------------------------------------------ objective

    def _theta(self, theta):
        return np.ascontiguousarray(theta, dtype=float).ravel()

    def objective(self, theta):
        """Negative log-likelihood at theta."""
        return self._p.objective(self._theta(theta))

    def objective_parts(self, theta):
        """(likelihood part, prior part) of the objective at theta: the negative log-likelihood of the data, and
        the priors' negative log densities (0 without priors). Their sum is objective(theta)."""
        return self._p.objective_parts(self._theta(theta))

    def gradient(self, theta):
        """(negative log-likelihood, exact gradient) at theta."""
        return self._p.gradient(self._theta(theta))

    def residuals(self, theta):
        """(h(y) - h(measurement)) / sigma per measurement (least-squares problems)."""
        return self._p.residuals(self._theta(theta))

    def residual_jacobian(self, theta):
        """(residuals, Jacobian [measurements x free parameters])."""
        return self._p.residual_jacobian(self._theta(theta))

    def simulate(self, theta):
        """The simulated observable of every measurement, in measurement order."""
        return self._p.simulate_measurements(self._theta(theta))

    def residual_table(self, theta):
        """Residuals at theta (pandas DataFrame): the measurement table with columns simulation, sigma, residual
        (measurement - simulation) and standardized_residual ((h(measurement) - h(simulation)) / sigma, h the
        observable's transformation). Data minus model, the usual sign for residual plots (residuals() is model
        minus data, for least squares). Defined for every problem; when model and noise model fit the data, the
        standardized residuals scatter as N(0, 1) (normal noise). Computed by the library (C: fitGetResidualTable)."""
        df = self.measurement_table()
        t = np.asarray(self._p.residual_table(self._theta(theta)))
        for k, name in enumerate(['simulation', 'sigma', 'residual', 'standardized_residual']):
            df[name] = t[:, k + 1]
        return df

    def prediction_bands(self, theta, outputs, times, condition, preequilibration=None, method='linear', level=0.95,
                         cov=None, ensemble=None, dof=None, noise=False, draws=1000, seed=0):
        """Confidence bands of model outputs at theta: each output (an observable id, or a formula over model
        symbols such as 'S1' or 'S1 + S2') at each time (inf: the steady state) in a condition, optionally started from
        the steady state of a pre-equilibration condition. method 'linear': from a covariance of theta (cov; default
        the Fisher covariance at theta, least-squares problems), the output +/- z sd with sd from the output's exact
        derivatives; fast, exact for a model linear in its parameters. method 'ensemble': the outputs simulated at
        each parameter vector of `ensemble` (a BootstrapResult, whose converged replicates are used, a SampleResult,
        or an array members x parameters on the parameter scales), with their median and percentile interval; valid
        for nonlinear models. method 'posterior': the same with posterior draws (ensemble a SampleResult of this
        problem, or an array of its draws): a credible band, the range the model output takes over the posterior;
        theta is then not used. Of a SampleResult, `draws` draws are used (default 1000), evenly spaced over its
        pooled samples (all of them when it has fewer). dof: for method 'linear' when the measurement error was
        estimated from the same data, its degrees of freedom (measurements less estimated parameters): z is then
        Student's t quantile rather than the normal one (see fisher).

        Bands of the model output, without measurement noise, unless noise=True (ensemble methods only): each
        member's output then gets one draw of its observable's noise (normal or Laplace, on the observable's scale,
        with the sigma the noise model gives at that member), from `seed`. The band then covers new measurements:
        with posterior draws it is the posterior predictive band, and about `level` of the data should lie inside it
        when the model and its noise model fit. Every output must then be an observable (a formula has no noise
        model). Computed by the library (C: fitCreatePrediction). Returns PredictionBands."""
        outputs = [outputs] if isinstance(outputs, str) else list(outputs)
        times = np.atleast_1d(np.asarray(times, dtype=float))
        points = [(condition, preequilibration or '', o, float(t)) for t in times for o in outputs]
        return _bands(self, self._p.prediction(points), self._theta(theta), times, outputs, method, level, cov, ensemble,
                      'time', dof, noise=noise, draws=draws, seed=seed)

    def plot_residuals(self, theta, standardized=True, kind='time', ax=None):
        """Plot the residuals at theta, one colour per observable: kind 'time' (against time; steady-state
        measurements are left out), 'fitted' (against the simulated value) or 'qq' (normal quantile plot of all
        of them). Standardized by default, since observables may differ in scale. Needs matplotlib and pandas."""
        df = self.residual_table(theta)
        col = 'standardized_residual' if standardized else 'residual'
        groups = [(o, g['time'].to_numpy(), g['simulation'].to_numpy(), g[col].to_numpy())
                  for o, g in df.groupby('observableId', sort=False)]
        return _plot_residuals(groups, kind, standardized, 'time', ax)

    # ------------------------------------------------------------ fitting and uncertainty

    def fit(self, n_starts=10, seed=0, threads=0, x0=None, ftol=None, xtol=1e-8, gtol=None, max_nfev=0, callback=None,
            global_method=None, population=0, max_evals=0, polish=True, on_eval=None, method='auto'):
        """Multistart local fitting from Latin hypercube starts within the bounds (trust-region least squares, or
        L-BFGS-B for problems that are not least squares, unless `method` chooses another local optimizer).

        method: the local optimizer of each start. 'auto' (default): trust-region reflective least squares ('trf'
        or 'least_squares') for least-squares problems, L-BFGS-B ('lbfgsb') otherwise. 'lm' or
        'levenberg-marquardt': Levenberg-Marquardt, least-squares problems only; parameters stay within their
        bounds, each step projected back onto them. 'nelder-mead' ('nm'): the Nelder-Mead simplex, derivative-free,
        any problem (Gao-Han adaptive coefficients, restarted after convergence until a restart no longer improves;
        vertices kept within the bounds; default max_nfev 2000 per parameter).

        global_method: 'pso' (particle swarm, SPSO-2011), 'de' (differential evolution, DE/rand/1/bin) or 'shade'
        (adaptive differential evolution) searches the whole box first, then its n_starts best distinct points
        are polished by the local method (polish=False: returned as the search left them). population: members
        (0: the method's default); max_evals: objective evaluations of the search (0: 1000 per parameter, at
        least 10 000).

        ftol, xtol, gtol: stopping tolerances of the local method (None: 1e-8 for least squares and Nelder-Mead;
        L-BFGS-B's own ftol 1e-12 and gtol 1e-8). x0: a first start (theta); threads: 0 for all cores; max_nfev:
        evaluations per local start (0: 100 x free parameters for least squares (trf, lm), 50 000 for L-BFGS-B,
        2000 x free parameters for Nelder-Mead).
        callback(finished, total, best) runs after each start, and during a search after each generation
        (evaluations, budget, best); returning True cancels (running starts stop after their current iteration and
        keep their best point). on_eval(start, nfev, value) runs after every evaluation of a local start (value:
        that evaluation's objective, trial points included; inf if it failed), for progress inside long starts;
        returning True cancels likewise. The same seed gives the same result, to the last bit, whatever the number
        of threads.
        """
        x0 = None if x0 is None else [float(v) for v in np.asarray(x0, dtype=float).ravel()]
        d = self._p.fit(int(n_starts), int(seed), int(threads), x0, ftol, xtol, gtol, int(max_nfev), callback,
                        global_method, int(population), int(max_evals), bool(polish), on_eval, str(method))
        return FitResult(problem=self, **d)

    def profile(self, theta, level=0.95, params=None, max_points=100, threads=0, callback=None, method='auto'):
        """Profile likelihood from theta, an optimum (usually fit(...).best): for each parameter (or those in
        params, a list of ids), the objective with that parameter held at values stepped away from the optimum
        and the others re-fitted, until it has risen by the chi-square threshold for `level` (1.92 for 95%).
        Gives intervals valid for nonlinear models and shows which parameters the data determine: a profile that
        stays flat to a bound is not identifiable on that side. Parameters and directions run in parallel; the
        result does not depend on the number of threads. callback(finished, total, best) and method (the re-fits'
        local optimizer) as for fit."""
        d = self._p.profile(self._theta(theta), float(level), None if params is None else [str(i) for i in params],
                            int(max_points), int(threads), callback, str(method))
        return ProfileResult(scales=self.scales, **d)

    def bootstrap(self, theta, kind='parametric', n=1000, seed=0, level=0.95, threads=0, callback=None, method='auto',
                  n_starts=1, global_method=None, population=0, max_evals=0):
        """Bootstrap from theta (usually fit(...).best): n replicate data sets, each fitted again from theta, and
        percentile intervals from the spread of the estimates. kind 'parametric' (default) simulates each data set
        from the fit with its noise model (new noise of the fitted size, normal or Laplace); 'residual' adds the
        fit's own residuals to the fit, drawn with replacement (standardized by each measurement's sigma, centred,
        and scaled by sqrt(n / (n - k))), keeping the real shape of the noise; 'nonparametric' resamples the
        measurements themselves with replacement (with few data points it tends to give intervals that are too
        short). The manual's section on the bootstrap explains each step by step. Replicates run in parallel; the same seed gives the
        same result whatever the number of threads. callback(finished, total, best) and method (the replicates'
        local optimizer) as for fit.

        How each replicate is fitted. By default (n_starts=1) one local fit from theta: quick, but a replicate whose
        best point lies elsewhere (another optimum, or far along a flat valley) is then missed, and a fit that stalls
        in a flat valley runs out of evaluations and is left out; both make the intervals too narrow, most for the
        parameters the data determine least. n_starts > 1 fits each replicate also from n_starts - 1 Latin hypercube
        points within the bounds; global_method ('pso', 'de' or 'shade') runs a global search of the box first, seeded
        with theta, and polishes its best point locally (population, max_evals as for fit). The lowest objective of a
        fit that ended at a minimum is kept. Each costs about that many fits per replicate. Why each replicate's fit
        stopped is in message; stop_reasons counts them."""
        d = self._p.bootstrap(self._theta(theta), str(kind), int(n), int(seed), float(level), int(threads), callback,
                              str(method), int(n_starts), global_method, int(population), int(max_evals))
        return BootstrapResult(scales=self.scales, **d)

    def fisher(self, theta, level=0.95, dof=None):
        """Fisher-information (Wald) intervals at theta, from the Gauss-Newton Hessian J^T J of the residuals: the
        estimate +/- a multiplier times its standard error. With the measurement errors known (dof None), the
        multiplier is the normal quantile (1.96 at 95%). When an error was estimated from the same data, give dof,
        its degrees of freedom (measurements less estimated parameters): the multiplier is then Student's t quantile
        (2.26 at 95% for 9), which keeps the intervals at their confidence level although the error is uncertain
        too. fit_model does this itself (ModelFit.dof)."""
        d = self._p.fisher(self._theta(theta), float(level), None if dof is None else float(dof))
        return FisherResult(scales=self.scales, **d)

    def laplace(self, theta=None, level=0.95, seed=0, threads=0):
        """Laplace approximation: the posterior as a Gaussian centred at theta (an optimum; None fits first with this
        seed), with covariance the inverse of the objective's Hessian there (likelihood and priors, so it works with
        estimated noise and priors too). Seconds instead of minutes, and good when the posterior is close to Gaussian;
        poorly determined parameters (flat directions of the objective) are listed, and for them it says little.
        Returns a LaplaceResult."""
        if theta is None:
            theta = self.fit(seed=seed, threads=threads).best
        elif isinstance(theta, FitResult):
            theta = theta.best
        d = self._p.laplace(self._theta(theta))
        return LaplaceResult(scales=self.scales, bounds=self.bounds, level=float(level), **d)

    def sample(self, n=None, chains=4, start=None, temperatures=1, burn_in='auto', seed=0, threads=0, level=0.95,
               hpd=False, thin=1, max_temperature=1e3, callback=None, proposal='laplace', method='metropolis', warmup=1000,
               max_depth=10, target_accept=0.8, max_draws=1_000_000):
        """Samples of the posterior: the likelihood times the priors, on the parameters' scales (a parameter without a
        prior is uniform within its bounds on its scale). Gives credible intervals, the joint shape of the
        uncertainty (correlations, curved or several-moded regions) and diagnostics that say whether to trust it.

        n: iterations per chain. chains: independent chains (at least 2 for R-hat; 4 by default). start: where the
        chains begin: None (default) fits first (a multistart fit with this seed) and starts every chain at its best
        point; a FitResult does the same with that fit; one point or a list of points (on the parameters' scales),
        cycled over the chains. temperatures: 1 (default) is plain adaptive Metropolis, which explores the region
        around the best fit; more (6, say) turns on parallel tempering, a ladder of that many chains per ensemble that
        lets the sampler cross between separate regions of good fits, at that many times the cost per iteration. It
        is rarely needed: separate regions that fit equally well usually point to a problem with the model (a
        symmetry, or parameters the data cannot tell apart), better fixed in the model. burn_in: 'auto' (the later of Geweke's test and the
        iteration by which every chain's log posterior has reached the median of the chains' second halves, so that a
        chain started at a poorer optimum is held back until it has joined the others) or a number of iterations to
        drop. level, hpd: the credible level, and highest-density intervals instead of equal-tailed
        ones. callback(done, total, acceptance) is called about 100 times; returning True stops the run early (the
        samples so far are kept). Chains run in parallel; the same seed gives the same samples whatever the number of
        threads. Continue a run with SampleResult.continue_(n).

        method: 'metropolis' (default): adaptive Metropolis (with parallel tempering when temperatures > 1); n defaults to
        10 000. 'nuts': the No-U-Turn sampler (Hamiltonian Monte Carlo on the exact gradients): warmup iterations
        tune its step size and metric (not recorded), then n draws per chain (default 1000); each draw costs up to
        2^max_depth gradient evaluations but moves far along curved or correlated posteriors, where Metropolis
        crawls; temperatures is not used. Its result reports
        divergences (transitions whose energy error blew up: the posterior has regions too curved for the step size;
        raise target_accept, e.g. 0.95), the step sizes and mean tree depths.

        proposal: 'laplace' (default) shapes the first proposals with the Laplace approximation at the first starting
        point (the size and orientation of the posterior near the optimum, from the objective's Hessian), so the
        chains move well from the start; it also lists poorly determined parameters, with a warning: along those the
        posterior follows the parameters' bounds and sampling can take very long. 'adaptive': small proposals
        learned from scratch.

        thin: keep every thin-th iteration. max_draws: at most this many draws kept per chain (default 1 000 000; 0:
        no limit). When a chain's store fills, every second kept draw is dropped and thin doubles, so the draws stay
        spread over the whole run and memory stays bounded however long it runs (r.thin is the step reached). Long
        runs of slowly mixing chains lose almost nothing by it: successive draws are nearly copies, and R-hat and the
        effective sample sizes stay valid.

        Each iteration costs one objective evaluation per chain and temperature: n * chains * temperatures
        simulations of the whole problem."""
        starts = self._sample_starts(start, seed, threads)
        lap = None
        if proposal == 'laplace':
            try:
                lap = self.laplace(starts[0], level=level)
            except (ValueError, RuntimeError) as e:
                warnings.warn(f'sample: no Laplace approximation at the starting point ({e}); proposals are learned from scratch',
                              stacklevel=2)
        elif proposal != 'adaptive':
            raise ValueError("proposal: 'laplace' or 'adaptive'")
        if lap is not None and lap.poorly_determined:
            warnings.warn(f'sample: {", ".join(lap.poorly_determined)} {"is" if len(lap.poorly_determined) == 1 else "are"} '
                          'poorly determined by the data (flat directions of the objective at the optimum): their posterior '
                          'follows the parameter bounds and the priors, and the chains may need very long to converge. Check '
                          'the profiles; informative priors or fewer parameters help.', stacklevel=2)
        b = -1 if burn_in == 'auto' else int(burn_in)
        cov = None if lap is None else [float(v) for v in np.asarray(lap.cov).ravel()]
        if method not in ('metropolis', 'nuts'):
            raise ValueError("method: 'metropolis' or 'nuts'")
        if n is None:
            n = 1000 if method == 'nuts' else 10000
        d, state = self._p.sample(int(n), int(chains), int(temperatures), float(max_temperature), True, b, int(thin),
                                  int(seed), int(threads), starts, float(level), bool(hpd), callback, None, cov, method,
                                  int(warmup), int(max_depth), float(target_accept), max_draws=int(max_draws))
        opts = dict(chains=chains, temperatures=temperatures, max_temperature=max_temperature, burn_in=b, thin=thin,
                    seed=seed, threads=threads, level=level, hpd=hpd, method=method, warmup=warmup, max_depth=max_depth,
                    target_accept=target_accept, max_draws=max_draws)
        r = SampleResult(d, self, state, opts)
        r.laplace = lap
        r.poorly_determined = [] if lap is None else list(lap.poorly_determined)
        return r

    def _sample_starts(self, start, seed, threads):
        """Starting points for sample: the best point of a fit (made here when start is None), for every chain, as
        pyPESTO samples from the best optimizer result. (Starting chains at a fit's other, worse optima as well split
        them between regions that plain adaptive Metropolis cannot cross, so they never agreed.)"""
        if start is None:
            start = self.fit(seed=seed, threads=threads)
        if isinstance(start, FitResult):
            ok = [k for k in range(len(start.value)) if np.isfinite(start.value[k])]
            if not ok:
                raise ValueError('sample: the fit found no point to start from')
            return [list(map(float, np.asarray(start.x[ok[0]], dtype=float)))]
        a = np.asarray(start, dtype=float)
        if a.ndim == 1:
            return [list(map(float, a))]
        return [list(map(float, row)) for row in a]


@dataclass(repr=False)
class FitResult:
    """Every start of a multistart fit, best (lowest objective) first.

    x, x0: [starts, free parameters] final and starting points on the parameter scales; value: objective per
    start (inf: the start failed); status / message / converged per start; nfev, njev, nit: residual and
    Jacobian evaluations and iterations; start: each row's index in the original sample. global_stage: with a
    global method, a dict of method, best (its best objective), nfev, generations and message.

    Information criteria of the best start (NaN if it failed): aic = 2k - 2 ln L, aicc = aic + 2k(k+1)/(n-k-1)
    (NaN when n <= k + 1), bic = k ln n - 2 ln L, with log_likelihood = ln L the log-likelihood of the data (the
    objective without the priors, constants included), k the estimated parameters (estimated noise parameters
    included) and n_data the measurements. Lower is better; only differences between models fitted to the same
    data mean anything.
    """
    problem: Problem
    ids: list
    start: list
    x: np.ndarray
    x0: np.ndarray
    value: np.ndarray
    status: list
    message: list
    converged: list
    nfev: list
    njev: list
    nit: list
    global_stage: dict = None
    n_data: int = 0
    k: int = 0
    log_likelihood: float = np.nan
    aic: float = np.nan
    aicc: float = np.nan
    bic: float = np.nan

    @property
    def best(self):
        """theta of the best start."""
        return self.x[0]

    @property
    def best_value(self):
        """Objective (negative log-likelihood) of the best start."""
        return float(self.value[0])

    @property
    def best_linear(self):
        """{id: linear value} of the best start."""
        return self.problem.to_linear(self.best)

    def n_at_best(self, tol=1e-3):
        """Starts that ended within tol of the best objective (how often the optimum was found)."""
        return int(np.sum(self.value - self.value[0] <= tol))

    def waterfall(self):
        """Objective per start, sorted (for a waterfall plot)."""
        return np.asarray(self.value)

    def to_dataframe(self):
        """One row per start: start, value, converged, message, nfev, njev, nit, then theta per parameter."""
        pd = _pandas()
        df = pd.DataFrame({'start': self.start, 'value': self.value, 'converged': self.converged, 'message': self.message,
                           'nfev': self.nfev, 'njev': self.njev, 'nit': self.nit})
        for k, i in enumerate(self.ids):
            df[i] = self.x[:, k]
        return df

    def __repr__(self):
        lines = [f'<fit.FitResult: best objective {self.best_value:.10g}, {self.n_at_best()} of {len(self.value)} starts '
                 f'within 1e-3 of it, {sum(self.converged)} converged>']
        for i, v in self.best_linear.items():
            lines.append(f'  {i} = {v:.8g}')
        lines.append(f'  AIC {self.aic:.6g}, AICc {self.aicc:.6g}, BIC {self.bic:.6g} '
                     f'({self.k} parameters, {self.n_data} data points)')
        return '\n'.join(lines)


@dataclass(repr=False)
class FisherResult:
    """Fisher-information (Wald) intervals: x, sd, lower, upper on the parameter scales; identifiable per
    parameter (False: along a direction of zero curvature, sd and bounds infinite); cov and corr matrices."""
    ids: list
    x: np.ndarray
    sd: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    identifiable: list
    cov: np.ndarray
    corr: np.ndarray
    level: float
    scales: list = field(default_factory=list)

    @property
    def lower_linear(self):
        """Lower interval ends as linear values (lower is on the parameters' scales)."""
        return np.array([float(_unscale(s, v)) for s, v in zip(self.scales, self.lower)])

    @property
    def upper_linear(self):
        """Upper interval ends as linear values (upper is on the parameters' scales)."""
        return np.array([float(_unscale(s, v)) for s, v in zip(self.scales, self.upper)])

    def to_dataframe(self):
        """One row per parameter: estimate, sd, lower, upper (scale) and estimate, lower, upper (linear)."""
        pd = _pandas()
        return pd.DataFrame({
            'scale': self.scales, 'estimate': self.x, 'sd': self.sd, 'lower': self.lower, 'upper': self.upper,
            'identifiable': self.identifiable,
            'estimate_linear': [float(_unscale(s, v)) for s, v in zip(self.scales, self.x)],
            'lower_linear': self.lower_linear, 'upper_linear': self.upper_linear,
        }, index=pd.Index(self.ids, name='parameterId'))

    def __repr__(self):
        lines = [f'<fit.FisherResult: {self.level:.0%} intervals>']
        for k, i in enumerate(self.ids):
            lo, hi = self.lower_linear[k], self.upper_linear[k]
            tag = '' if self.identifiable[k] else '  (not identifiable)'
            lines.append(f'  {i}: [{lo:.6g}, {hi:.6g}]{tag}')
        return '\n'.join(lines)


@dataclass(repr=False)
class BootstrapResult:
    """Bootstrap replicates: x (replicates x parameters, on the parameter scales), value (objective of each
    replicate on its own data), converged (the replicate is used: its fit ended at a minimum, including L-BFGS-B's
    "no further decrease along the search direction", which there means the minimum is reached to the precision of
    the integrated objective); percentile intervals lower / upper and median over the used replicates; n_failed
    replicates left out (no evaluable point, evaluation budget used up, cancelled, or an end worse than value_theta);
    message: why each replicate's fit stopped or was left out. value_theta: the fit's own parameters' objective on
    each replicate's data. A replicate's fit starts there, so it must end at or below it; one that ends above it is
    in a poorer valley and is left out. at_bound: the fit sits at
    a bound for that parameter, where replicates started from the fit tend to stay, so its interval can look
    narrow although the data do not determine it: check its profile."""
    ids: list
    kind: str
    level: float
    x_opt: np.ndarray
    x: np.ndarray
    value: np.ndarray
    converged: list
    message: list
    lower: np.ndarray
    upper: np.ndarray
    median: np.ndarray
    n_failed: int
    at_bound: list
    scales: list = field(default_factory=list)
    value_theta: np.ndarray = None

    def _lin(self, v):
        return np.array([float(_unscale(s, x)) for s, x in zip(self.scales, v)])

    @property
    def lower_linear(self):
        """Lower percentile interval ends as linear values (lower is on the parameters' scales)."""
        return self._lin(self.lower)

    @property
    def upper_linear(self):
        """Upper percentile interval ends as linear values (upper is on the parameters' scales)."""
        return self._lin(self.upper)

    @property
    def x_linear(self):
        """The replicates' estimates on the linear scale."""
        return np.column_stack([[float(_unscale(s, v)) for v in self.x[:, k]] for k, s in enumerate(self.scales)])

    def to_dataframe(self):
        """One row per parameter: estimate, median, interval (scale and linear)."""
        pd = _pandas()
        return pd.DataFrame({'scale': self.scales, 'estimate': self.x_opt, 'median': self.median, 'lower': self.lower,
                             'upper': self.upper, 'estimate_linear': self._lin(self.x_opt),
                             'lower_linear': self.lower_linear, 'upper_linear': self.upper_linear,
                             'at_bound': self.at_bound},
                            index=pd.Index(self.ids, name='parameterId'))

    def plot(self, ids=None, axes=None, bins=30):
        """Histogram of each parameter's replicate estimates (on its scale), with the fit and the interval.
        Needs matplotlib."""
        import matplotlib.pyplot as plt
        ids = list(self.ids) if ids is None else list(ids)
        if axes is None:
            cols = min(3, len(ids))
            rows = (len(ids) + cols - 1) // cols
            _, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
            axes = axes.ravel()
        ok = np.asarray(self.converged, dtype=bool)
        for ax, i in zip(axes, ids):
            k = self.ids.index(i)
            ax.hist(self.x[ok, k], bins=bins, color='C0', alpha=0.7)
            ax.axvline(self.x_opt[k], color='k', lw=1.5)
            for v in (self.lower[k], self.upper[k]):
                ax.axvline(v, color='gray', ls='--', lw=1)
            ax.set_xlabel(f'{i} ({self.scales[k]})')
        return axes

    def __repr__(self):
        lines = [f'<fit.BootstrapResult: {self.kind}, {len(self.value)} replicates ({self.n_failed} failed), '
                 f'{self.level:.0%} percentile intervals>']
        for k, i in enumerate(self.ids):
            note = '  (the fit is at a bound: see the profile)' if self.at_bound[k] else ''
            lines.append(f'  {i}: [{self.lower_linear[k]:.6g}, {self.upper_linear[k]:.6g}]{note}')
        if self.n_failed:
            lines.append('  why the replicates\' fits stopped: '
                         + '; '.join(f'{m} {c}' for m, c in self.stop_reasons.items()))
            lines.append('  many left out: try n_starts or global_method (bootstrap), which also widen too-narrow intervals')
        return '\n'.join(lines)

    @property
    def stop_reasons(self):
        """{why a replicate's fit stopped: how many}, most common first (message per replicate)."""
        from collections import Counter
        return dict(Counter(self.message).most_common())


def _intervals_of(other):
    """{id: (lower, upper)} as linear values from a ProfileResult, FisherResult or BootstrapResult."""
    if other is None:
        return {}
    if hasattr(other, 'intervals_linear'):
        return {k: v for k, v in other.intervals_linear.items() if v is not None}
    return {i: (float(lo), float(hi)) for i, lo, hi in zip(other.ids, other.lower_linear, other.upper_linear)}


class LaplaceResult:
    """Laplace approximation (Problem.laplace, ModelFit.laplace): the posterior as a Gaussian with mean x (the
    optimum, on the parameters' scales) and covariance cov, the inverse Hessian of the objective there; sd, corr;
    intervals lower / upper = x -+ z sd at `level` on the parameters' scales (clipped to the bounds), *_linear as
    linear values. poorly_determined: parameters on a flat direction of the objective (eigenvalues of the Hessian
    below 1e-8 of the largest) or whose variance had to be capped at the square of the bound range: for them the
    Gaussian means nothing (check their profiles). positive_definite: every direction curved upward (a proper
    minimum). samples(n, seed): draws from the Gaussian, kept within the bounds."""

    def __init__(self, ids, x, hessian, cov, sd, determined, poor_directions, positive_definite, scales, bounds, level):
        self.ids, self.scales, self.level = list(ids), list(scales), float(level)
        self.x, self.hessian, self.cov, self.sd = (np.asarray(v, dtype=float) for v in (x, hessian, cov, sd))
        self.determined = list(determined)
        self.poor_directions = int(poor_directions)
        self.positive_definite = bool(positive_definite)
        self._lb, self._ub = (np.asarray(b, dtype=float) for b in bounds)
        self.poorly_determined = [i for i, ok in zip(self.ids, self.determined) if not ok]
        z = NormalDist().inv_cdf((1 + self.level) / 2)
        self.lower = np.maximum(self.x - z * self.sd, self._lb)
        self.upper = np.minimum(self.x + z * self.sd, self._ub)

    @property
    def corr(self):
        return self.cov / np.outer(self.sd, self.sd)

    def _lin(self, v):
        return np.array([float(_unscale(s, x)) for s, x in zip(self.scales, v)])

    @property
    def x_linear(self):
        return self._lin(self.x)

    @property
    def lower_linear(self):
        return self._lin(self.lower)

    @property
    def upper_linear(self):
        return self._lin(self.upper)

    @property
    def intervals_linear(self):
        return {i: (float(lo), float(hi)) for i, lo, hi in zip(self.ids, self.lower_linear, self.upper_linear)}

    def samples(self, n=10000, seed=0):
        """n draws from the Gaussian (parameters' scales), redrawn until within the bounds."""
        rng = np.random.default_rng(seed)
        out = np.empty((0, len(self.ids)))
        while len(out) < n:
            x = rng.multivariate_normal(self.x, self.cov, size=2 * (n - len(out)) + 16, method='eigh')
            out = np.vstack([out, x[np.all((x >= self._lb) & (x <= self._ub), axis=1)]])
        return out[:n]

    def to_dataframe(self):
        pd = _pandas()
        return pd.DataFrame({'scale': self.scales, 'x': self.x, 'sd': self.sd, 'lower': self.lower, 'upper': self.upper,
                             'x_linear': self.x_linear, 'lower_linear': self.lower_linear, 'upper_linear': self.upper_linear,
                             'determined': self.determined}, index=pd.Index(self.ids, name='parameterId'))

    def __repr__(self):
        lines = [f'<fit.LaplaceResult: Gaussian at the optimum, {self.level:.0%} intervals>']
        w = max(len(i) for i in self.ids)
        for k, i in enumerate(self.ids):
            note = '  (poorly determined: see the profile)' if i in self.poorly_determined else ''
            lines.append(f'  {i:<{w}}  {self.x_linear[k]:.6g}  [{self.lower_linear[k]:.6g}, {self.upper_linear[k]:.6g}]{note}')
        if not self.positive_definite:
            lines.append('  the Hessian is not positive definite here: not a proper minimum in every direction')
        return '\n'.join(lines)


class SampleResult:
    """Posterior samples (Problem.sample, ModelFit.sample).

    samples: the draws of every chain after burn-in, pooled (draws x parameters, on the parameters' scales);
    samples_linear: the same as linear values; chains: per chain (chains x draws x parameters). Per parameter (in ids
    order): mean, median, sd, and the credible interval lower / upper at `level` (equal-tailed, or highest-density
    when hpd), on the parameters' scales (the *_linear properties give linear values).

    Diagnostics: rhat (rank-normalised split R-hat; near 1 when the chains agree), ess_bulk and ess_tail (effective
    sample sizes of the centre and of the tails); flagged lists the parameters whose R-hat exceeds 1.01 or whose
    effective sample sizes are below 100 per chain: their summaries should not be trusted yet (run longer with
    continue_, or check identifiability with a profile). acceptance: per chain; burn_in: iterations dropped from the
    start of each chain (burn_in_failed: Geweke's test found no point where the chains had settled, or a chain
    reached the bulk of the posterior only in the last quarter of the run, and half of each chain was dropped); evaluations: objective evaluations of the whole run.
    """

    def __init__(self, d, problem, state, opts):
        self._problem, self._state, self._opts = problem, state, dict(opts)
        self.ids = list(d['ids'])
        self.scales = list(problem.scales) if problem is not None else list(d.get('scales', ['lin'] * len(self.ids)))
        self.draws = np.asarray(d['draws'], dtype=float)
        self.logpost = np.asarray(d['logpost'], dtype=float)
        self.burn_in = int(d['burn_in'])
        self.burn_in_failed = bool(d['burn_in_failed'])
        for k in ('mean', 'median', 'sd', 'lower', 'upper', 'rhat', 'ess_bulk', 'ess_tail'):
            setattr(self, k, np.asarray(d[k], dtype=float))
        self.flagged = list(d['flagged'])
        self.acceptance = list(map(float, d['acceptance']))
        self.swap_rate = [list(map(float, r)) for r in d['swap_rate']]
        self.betas = [list(map(float, r)) for r in d['betas']]
        self.iterations = int(d['iterations'])
        self.thin = int(d.get('thin', 1))  # the thinning step reached (max_draws doubles it as the store fills)
        self.evaluations = int(d['evaluations'])
        self.level = float(d['level'])
        self.hpd = bool(d['hpd'])
        self.cancelled = bool(d['cancelled'])
        self.laplace = None  # the LaplaceResult that shaped the first proposals (Problem.sample sets it)
        self.method = d.get('sampler', 'metropolis')
        self.divergences = list(d.get('divergences', []))
        self.step_size = list(map(float, d.get('step_size', [])))
        self.mean_tree_depth = list(map(float, d.get('mean_tree_depth', [])))
        self.poorly_determined = list(d.get('poorly_determined', []))

    @property
    def chains(self):
        """Draws after burn-in per chain: chains x draws x parameters, on the parameters' scales."""
        return self.draws[:, self.burn_in:, :]

    @property
    def samples(self):
        """Draws after burn-in of all chains, pooled: draws x parameters, on the parameters' scales."""
        c = self.chains
        return c.reshape(-1, c.shape[2])

    @property
    def samples_linear(self):
        """samples as linear values."""
        s = self.samples
        return np.column_stack([_unscale(sc, s[:, k]) for k, sc in enumerate(self.scales)])

    def _lin(self, v):
        return np.array([float(_unscale(s, x)) for s, x in zip(self.scales, v)])

    @property
    def median_linear(self):
        return self._lin(self.median)

    @property
    def lower_linear(self):
        """Lower ends of the credible intervals as linear values (the scales are monotonic, so these are the
        intervals of the linear values)."""
        return self._lin(self.lower)

    @property
    def upper_linear(self):
        return self._lin(self.upper)

    @property
    def mean_linear(self):
        """Posterior means of the linear values (not the unscaled means of the scaled ones)."""
        return self.samples_linear.mean(axis=0)

    @property
    def intervals_linear(self):
        """{id: (lower, upper)}: the credible intervals as linear values."""
        return {i: (float(lo), float(hi)) for i, lo, hi in zip(self.ids, self.lower_linear, self.upper_linear)}

    def prediction_bands(self, outputs, times, condition, preequilibration=None, level=None, draws=1000, noise=False,
                         seed=0):
        """Credible bands of model outputs from the posterior: each output (an observable id, or a formula over model
        symbols) at each time (inf: the steady state) in a condition of the sampled problem, simulated at `draws`
        draws evenly spaced over the samples (default 1000; all of them when there are fewer), with the median and
        the equal-tailed interval at `level` (default the sample's) of the simulated values. noise=True adds the
        measurement noise to each draw's outputs (observables only): the posterior predictive band, where new
        measurements are expected; about `level` of the data should lie inside it when the model fits. Only for a run
        made in this session (a result read from a file has no problem). Returns PredictionBands
        (Problem.prediction_bands with method 'posterior')."""
        if self._problem is None:
            raise ValueError('prediction_bands: this result was loaded from a file; give its samples to '
                             "Problem.prediction_bands(..., method='posterior', ensemble=result.samples)")
        return self._problem.prediction_bands(self.median, outputs, times, condition, preequilibration,
                                              method='posterior', level=self.level if level is None else level,
                                              ensemble=self, noise=noise, draws=draws, seed=seed)

    def continue_(self, n, callback=None):
        """n more iterations of every chain, from where this run stopped (same seed stream): a new SampleResult over
        all iterations so far."""
        if self._problem is None or self._state is None:
            raise ValueError('continue_: this result was loaded from a file; only a run made in this session continues')
        o = self._opts
        d, state = self._problem._p.sample(int(n), int(o['chains']), int(o['temperatures']), float(o['max_temperature']), True,
                                           int(o['burn_in']), int(o['thin']), int(o['seed']), int(o['threads']), [],
                                           float(o['level']), bool(o['hpd']), callback, self._state, None,
                                           o.get('method', 'metropolis'), int(o.get('warmup', 1000)), int(o.get('max_depth', 10)),
                                           float(o.get('target_accept', 0.8)), max_draws=int(o.get('max_draws', 1_000_000)))
        return SampleResult(d, self._problem, state, o)

    def to_dataframe(self):
        """One row per parameter: summary on the parameters' scales and linear, and the diagnostics."""
        pd = _pandas()
        return pd.DataFrame({'scale': self.scales, 'mean': self.mean, 'median': self.median, 'sd': self.sd,
                             'lower': self.lower, 'upper': self.upper, 'median_linear': self.median_linear,
                             'lower_linear': self.lower_linear, 'upper_linear': self.upper_linear, 'rhat': self.rhat,
                             'ess_bulk': self.ess_bulk, 'ess_tail': self.ess_tail,
                             'flagged': [i in self.flagged for i in self.ids]},
                            index=pd.Index(self.ids, name='parameterId'))

    def to_json(self, path=None):
        """The result as JSON text (and written to path when given); SampleResult.from_json reads it back (without
        the state that continues a run)."""
        import json
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()
             if not k.startswith('_') and k != 'laplace'}
        text = json.dumps(d)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    @classmethod
    def from_json(cls, text_or_path):
        import json
        text = text_or_path
        if not text_or_path.lstrip().startswith('{'):
            with open(text_or_path, encoding='utf-8') as f:
                text = f.read()
        d = json.loads(text)
        return cls(d, None, None, {})

    def _which(self, ids):
        ids = list(self.ids) if ids is None else ([ids] if isinstance(ids, str) else list(ids))
        return ids, [self.ids.index(i) for i in ids]

    def plot_trace(self, ids=None, axes=None):
        """The chains' draws against iteration, one panel per parameter, burn-in shaded. Needs matplotlib."""
        import matplotlib.pyplot as plt
        ids, ks = self._which(ids)
        if axes is None:
            _, axes = plt.subplots(len(ks), 1, figsize=(7, 1.8 * len(ks) + 0.6), sharex=True, squeeze=False)
            axes = axes.ravel()
        for ax, i, k in zip(axes, ids, ks):
            for c in range(self.draws.shape[0]):
                ax.plot(self.draws[c, :, k], lw=0.5, alpha=0.8)
            if self.burn_in:
                ax.axvspan(0, self.burn_in, color='0.9', zorder=0)
            ax.set_ylabel(f'{i} ({self.scales[k]})')
        axes[-1].set_xlabel('iteration (recorded)')
        return axes

    def plot_marginals(self, ids=None, axes=None, bins=40, compare=None):
        """Histogram of each parameter's posterior (on its scale) with the median and the credible interval;
        compare: a ProfileResult, FisherResult or BootstrapResult whose intervals are drawn alongside. Needs
        matplotlib."""
        import matplotlib.pyplot as plt
        ids, ks = self._which(ids)
        other = _intervals_of(compare)
        if axes is None:
            cols = min(3, len(ks))
            rows = (len(ks) + cols - 1) // cols
            _, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
            axes = axes.ravel()
        s = self.samples
        for ax, i, k in zip(axes, ids, ks):
            ax.hist(s[:, k], bins=bins, color='C0', alpha=0.7, density=True)
            ax.axvline(self.median[k], color='k', lw=1.5)
            for v in (self.lower[k], self.upper[k]):
                ax.axvline(v, color='C0', ls='--', lw=1)
            if i in other:
                lo, hi = (float(_scale(self.scales[k], v)) for v in other[i])
                for v in (lo, hi):
                    ax.axvline(v, color='C3', ls=':', lw=1.5)
            ax.set_xlabel(f'{i} ({self.scales[k]})')
        return axes

    def plot_corner(self, ids=None, bins=30):
        """Pairwise scatter of the draws below the diagonal and each marginal on it (on the parameters' scales):
        shows correlations and curved or several-moded regions. Needs matplotlib."""
        import matplotlib.pyplot as plt
        ids, ks = self._which(ids)
        m = len(ks)
        fig, axes = plt.subplots(m, m, figsize=(2.2 * m + 0.5, 2.2 * m + 0.5), squeeze=False)
        s = self.samples
        step = max(1, len(s) // 4000)
        for a, ka in enumerate(ks):
            for b, kb in enumerate(ks):
                ax = axes[a, b]
                if b > a:
                    ax.set_visible(False)
                elif a == b:
                    ax.hist(s[:, ka], bins=bins, color='C0', alpha=0.7)
                else:
                    ax.plot(s[::step, kb], s[::step, ka], '.', ms=1.5, alpha=0.3, color='C0')
                if a == m - 1:
                    ax.set_xlabel(ids[b])
                if b == 0 and a > 0:
                    ax.set_ylabel(ids[a])
        fig.tight_layout()
        return axes

    def __repr__(self):
        kind = 'highest-density' if self.hpd else 'equal-tailed'
        nch, nd = self.chains.shape[0], self.chains.shape[1]
        lines = [f'<fit.SampleResult: {nch} chains x {nd} draws after burn-in {self.burn_in}, {self.level:.0%} {kind} '
                 f'credible intervals, {self.evaluations} evaluations>']
        w = max(len(i) for i in self.ids)
        for k, i in enumerate(self.ids):
            flag = '  (not converged: run longer)' if i in self.flagged else ''
            lines.append(f'  {i:<{w}}  median {self.median_linear[k]:.6g}  [{self.lower_linear[k]:.6g}, {self.upper_linear[k]:.6g}]'
                         f'  R-hat {self.rhat[k]:.3f}  ESS {self.ess_bulk[k]:.0f}{flag}')
        lines.append(f'  sampler {self.method}; acceptance {", ".join(f"{a:.2f}" for a in self.acceptance)}')
        if self.method == 'nuts':
            lines.append(f'  divergences {sum(self.divergences)}; mean tree depth '
                         f'{", ".join(f"{v:.1f}" for v in self.mean_tree_depth)}')
            if sum(self.divergences):
                lines.append('  divergent transitions: regions too curved for the step size (raise target_accept, e.g. 0.95)')
        if self.poorly_determined:
            lines.append(f'  poorly determined by the data: {", ".join(self.poorly_determined)} (their posterior follows the bounds)')
        if self.burn_in_failed:
            lines.append('  burn-in: the chains had not settled by the end (half of each chain dropped): run longer')
        if self.cancelled:
            lines.append('  stopped early by the callback')
        return '\n'.join(lines)


@dataclass(repr=False)
class ProfileResult:
    """Profile likelihood: per parameter (profiles[id]) its points (value on the parameter's scale, nllh, and
    every parameter at each point), the interval ends (None: open on that side, the profile stays below the
    threshold up to a bound) and why each side stopped. threshold is the rise of the objective that ends an
    interval; better is None, or (objective, theta) of a point lower than the starting optimum."""
    ids: list
    level: float
    threshold: float
    f_opt: float
    x_opt: np.ndarray
    better: object
    profiles: list
    scales: list = field(default_factory=list)

    def __post_init__(self):
        self.profiles = {q['id']: q for q in self.profiles}

    def _scale_of(self, pid):
        return self.scales[self.ids.index(pid)]

    @property
    def intervals(self):
        """{id: (lower, upper)} on the parameter scales (None: open)."""
        return {i: (q['lower'], q['upper']) for i, q in self.profiles.items()}

    @property
    def intervals_linear(self):
        """{id: (lower, upper)} on the linear scale (None: open)."""
        u = lambda i, v: None if v is None else float(_unscale(self._scale_of(i), v))
        return {i: (u(i, q['lower']), u(i, q['upper'])) for i, q in self.profiles.items()}

    @property
    def identifiable(self):
        """{id: True if both sides of the parameter's profile crossed the threshold} (identifiable from the data)."""
        return {i: q['identifiable'] for i, q in self.profiles.items()}

    def to_dataframe(self):
        """One row per profiled parameter: estimate, interval (scale and linear), identifiable, why each side stopped."""
        pd = _pandas()
        rows = []
        for i, q in self.profiles.items():
            s = self._scale_of(i)
            lo, hi = self.intervals_linear[i]
            rows.append({'parameterId': i, 'scale': s, 'estimate': self.x_opt[q['index']], 'lower': q['lower'],
                         'upper': q['upper'], 'estimate_linear': float(_unscale(s, self.x_opt[q['index']])),
                         'lower_linear': lo, 'upper_linear': hi, 'identifiable': q['identifiable'],
                         'lower_end': q['end_lower'], 'upper_end': q['end_upper'], 'points': len(q['value'])})
        return pd.DataFrame(rows).set_index('parameterId')

    def plot(self, ids=None, axes=None):
        """Each profile: objective minus its optimum against the parameter (on its scale), with the threshold.
        Needs matplotlib."""
        import matplotlib.pyplot as plt
        ids = list(self.profiles) if ids is None else list(ids)
        if axes is None:
            cols = min(3, len(ids))
            rows = (len(ids) + cols - 1) // cols
            _, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
            axes = axes.ravel()
        for ax, i in zip(axes, ids):
            q = self.profiles[i]
            ax.plot(q['value'], q['nllh'] - self.f_opt, '.-')
            ax.axhline(self.threshold, color='gray', ls='--', lw=1)
            ax.set_xlabel(f'{i} ({self._scale_of(i)})')
            ax.set_ylabel('objective - optimum')
        return axes

    def __repr__(self):
        lines = [f'<fit.ProfileResult: {self.level:.0%} profile intervals>']
        for i, (lo, hi) in self.intervals_linear.items():
            f = lambda v, side: f'{v:.6g}' if v is not None else f'open ({self.profiles[i][side]})'
            lines.append(f'  {i}: [{f(lo, "end_lower")}, {f(hi, "end_upper")}]')
        if self.better is not None:
            lines.append(f'  note: a lower objective ({self.better[0]:.10g}) was found; theta was not the optimum')
        return '\n'.join(lines)


# ---------------------------------------------------------------- the short form: one time course, a few parameters

def _model_sbml(model):
    """SBML text from a RoadRunner instance, SBML text, a file path, or Antimony text."""
    if hasattr(model, 'getSBML'):
        return model.getSBML()
    s = os.fspath(model)
    if not s.lstrip().startswith('<') and len(s) < 4096 and os.path.exists(s):
        with open(s, encoding='utf-8') as f:
            s = f.read()
    return s if s.lstrip().startswith('<') else core.antimony_to_sbml(s)


def _data_columns(data, x='time'):
    """(x values, {column name: values}) from a dict, a pandas DataFrame, a roadrunner simulation result
    (NamedArray) or a numpy structured array. x: the independent variable's column, 'time' (also 'Time', 't',
    '[time]') or the name of a model symbol ('S' or '[S]')."""
    if hasattr(data, 'colnames') and np.ndim(data) == 2 and len(data.colnames) == np.shape(data)[1]:
        a = np.asarray(data, dtype=float)
        cols = {n: a[:, i] for i, n in enumerate(data.colnames)}
    elif hasattr(data, 'columns') and hasattr(data, 'to_numpy'):      # pandas
        cols = {str(c): data[c].to_numpy(dtype=float) for c in data.columns}
    elif isinstance(data, dict):
        cols = {str(k): np.asarray(v, dtype=float).ravel() for k, v in data.items()}
    elif getattr(getattr(data, 'dtype', None), 'names', None):
        cols = {n: np.asarray(data[n], dtype=float) for n in data.dtype.names}
    else:
        raise TypeError('data: a dict {"time": [...], "S1": [...]}, a pandas DataFrame, or a simulation result')
    if x == 'time':
        key = next((k for k in cols if k.lower() in ('time', '[time]', 't')), None)
    else:
        key = next((k for k in cols if _symbol(k) == _symbol(x)), None)
    if key is None:
        what = 'time' if x == 'time' else repr(x)
        raise ValueError(f'data: no {what} column (columns: {", ".join(cols)})')
    xs = cols.pop(key)
    if not cols:
        raise ValueError(f'data: no measured columns besides {x!r}')
    for k, v in cols.items():
        if len(v) != len(xs):
            raise ValueError(f'data: column {k!r} has {len(v)} values, {x!r} has {len(xs)}')
    if np.any(np.isnan(xs)):
        raise ValueError(f'data: the {x!r} column has missing values')
    return xs, cols


def _symbol(column):
    """Model symbol of a data column: '[S1]' (roadrunner's concentration selection) is S1."""
    c = column.strip()
    return c[1:-1] if c.startswith('[') and c.endswith(']') else c


def fit_model(model, data, params, sigma=None, n_starts=10, seed=0, level=0.95, global_method=None, priors=None,
              x='time', method='auto', threads=0):
    """Fit a model's parameters to data: the short form of Problem for the common case.

        r = fit.fit_model(model, {'time': t, 'S1': s1}, ['k1', 'k2'])
        print(r)            # values with confidence intervals
        r.plot()            # data and fitted curves

        r = fit.fit_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1', {'S': s, 'v': v}, ['Vmax', 'Km'], x='S')

    - `model`: Antimony text, SBML text, a model file, or a RoadRunner instance.
    - `data`: a dict, pandas DataFrame or roadrunner simulation result with a column for the independent variable
      (x) and one column per measured quantity, named by its model symbol (a species, '[S1]' for its
      concentration, a parameter, an assignment-rule variable). Missing values (NaN) are skipped.
    - `x`: the independent variable. 'time' (the default): the data are a time course, simulated from time 0 and
      the model's initial state. Otherwise a model parameter, species or compartment that is not estimated:
      each value in the data is an experiment with that symbol set to it, and the measured quantities are
      read at the steady state for a model with state variables (reactions or rate rules; a dose-response
      curve) or directly from the formulas for a model without (y := f(x)).
    - `params`: the parameters to estimate: a list of ids, searched from 1/1000 to 1000 times their value in the
      model (a log scale), or a dict {id: (lower, upper)} or {id: (lower, upper, initial)}. The model's
      values are also used as the first starting point.
    - `sigma`: the measurement error (standard deviation): one number, a dict per column, or None (the default) to
      estimate one common error from the scatter of the data around the fit, as lmfit and scipy's
      curve_fit do: sqrt(SSR / (n - k)) for n data points and k parameters. The confidence intervals use
      it, and so does the returned problem (result.problem): its objective, fisher, profile and bootstrap
      all use the estimated error. Since the error is estimated from the same data, the Fisher intervals and
      the linear prediction bands use Student's t multiplier with n - k degrees of freedom (result.dof)
      rather than the normal one (unlike lmfit and curve_fit, whose intervals treat the estimated error as
      known and come out somewhat too narrow with few data points); with sigma given they use the normal
      multiplier. With no more data points than parameters (n <= k) there is no estimate: sigma is NaN, and
      so is everything scaled by it (intervals, fisher's sd, bounds and covariance, stderr, standardized
      residuals, prediction bands).
    - `n_starts`, `seed`: starting points of the multistart fit and the random seed choosing them; with a global method,
      the number of its best points refined by the local fit.
    - `level`: confidence level of the intervals.
    - `global_method`: None (multistart), or 'pso' (particle swarm), 'de' (differential evolution) or 'shade'
      (adaptive differential evolution) to search the whole range first, then refine its best points.
    - `priors`: {id: (type, a, b)} for some of the parameters, with Problem.add_parameter's prior types, e.g.
      {'k1': ('normal', 0.5, 0.1)}. With priors and sigma=None, the error is estimated together with the
      parameters (a noise parameter, its maximum-likelihood value) rather than from SSR / (n - k)
      afterwards, since the balance between data and priors depends on it; such a fit uses L-BFGS-B.
    - `method`: the local optimizer, as for Problem.fit: 'auto' (default), 'trf', 'lm' (Levenberg-Marquardt) or
      'nelder-mead'. 'lm' and 'trf' need a least-squares fit, so not priors with sigma=None.
    - `threads`: the cores the fit (and a profile for the intervals) may use; 0, the default, uses all.

    The intervals are Fisher intervals for least-squares fits, and profile likelihood intervals otherwise (the
    error estimated with priors, or priors other than normal or uniform); result.fisher or result.profile holds
    the one used.
    """
    from .roadrunner import RoadRunner
    sbml = _model_sbml(model)
    times, cols = _data_columns(data, x)
    if isinstance(params, str):
        params = [params]
    if not isinstance(params, dict):
        params = {k: None for k in params}
    rr = RoadRunner(sbml)
    rows = []  # (id, lower, upper, initial)
    for pid, spec in params.items():
        try:
            v = float(rr[pid])
        except Exception:
            raise ValueError(f'parameter {pid!r} is not in the model') from None
        if spec is None:
            if not (v > 0 and np.isfinite(v)):
                raise ValueError(f'{pid!r} is {v} in the model, so no default range can be taken from it: give one, '
                                 f'params={{{pid!r}: (lower, upper)}}')
            lo, hi, init = v / 1000, v * 1000, v
        else:
            lo, hi = float(spec[0]), float(spec[1])
            init = float(spec[2]) if len(spec) > 2 else (v if lo <= v <= hi else np.sqrt(lo * hi) if lo > 0 else 0.5 * (lo + hi))
        rows.append((pid, lo, hi, init))
    estimate = sigma is None or (isinstance(sigma, dict) and any(sigma.get(n, sigma.get(_symbol(n))) is None for n in cols))
    if estimate and isinstance(sigma, dict):
        raise ValueError('sigma: give every column an error, or none (to estimate one common error)')
    x_sym = None if x == 'time' else _symbol(x)
    if x_sym is not None:
        known = set(rr.model.getGlobalParameterIds()) | set(rr.model.getFloatingSpeciesIds()) | \
            set(rr.model.getBoundarySpeciesIds()) | set(rr.model.getCompartmentIds())
        if x_sym not in known:
            raise ValueError(f'x: {x!r} is not a parameter, species or compartment of the model')
        if x_sym in params:
            raise ValueError(f'x: {x!r} is the independent variable, so it cannot also be estimated')
    # a model with state variables is read at steady state when x is not time, else at time 0
    stateful = bool(rr.model.getFloatingSpeciesIds()) or bool(rr.getRateRuleIds())
    x_conds = {}  # x value -> condition id
    if x_sym is not None:
        for v in times:
            x_conds.setdefault(float(v), f'x{len(x_conds)}')
    priors = dict(priors or {})
    if any(i not in params for i in priors):
        raise ValueError(f'priors: {[i for i in priors if i not in params]} are not among the estimated parameters')
    # with priors and an unknown error, the error is a parameter estimated with the others
    joint = estimate and bool(priors)
    sig_id = 'sigma'
    while sig_id in params or sig_id in rr.model.getGlobalParameterIds() or sig_id in rr.model.getFloatingSpeciesIds():
        sig_id += '_'
    span = max((float(np.nanmax(np.abs(v))) for v in cols.values() if np.any(~np.isnan(v))), default=1.0) or 1.0

    def build(s_est, joint=joint):
        """The problem, with the given errors; when the error is estimated, s_est for every column, or (joint) one
        estimated noise parameter."""
        q = Problem(sbml)
        for pid, lo, hi, init in rows:
            q.add_parameter(pid, None, lo, hi, init, prior=priors.get(pid))
        if joint:
            q.add_parameter(sig_id, 'log10', 1e-8 * span, 10 * span, 0.1 * span)
        if x_sym is None:
            q.add_condition('data')
        else:
            for v, cid in x_conds.items():
                q.add_condition(cid, {x_sym: v})
        t_read = np.inf if stateful else 0.0
        for name, values in cols.items():
            sym = _symbol(name)
            s = s_est if estimate else (sigma.get(name, sigma.get(sym)) if isinstance(sigma, dict) else sigma)
            q.add_observable(name, sym, sig_id if joint else repr(float(s)))
            ok = ~np.isnan(values)
            if x_sym is None:
                q.add_measurements('data', name, times[ok], values[ok])
            else:
                for v, m in zip(times[ok], values[ok]):
                    q.add_measurements(x_conds[float(v)], name, [t_read], [m])
        return q

    ids = [r[0] for r in rows]

    def intervals_of(q, theta, dof=None):
        """Fisher intervals when q is a least-squares problem (with Student's t for dof degrees of freedom when the
        error was estimated from the data), else profile intervals of the model parameters."""
        if q.least_squares:
            f = q.fisher(theta, level, dof)
            return f, None, {i: (float(lo), float(hi)) for i, lo, hi in zip(f.ids, f.lower_linear, f.upper_linear)}, \
                dict(zip(f.ids, f.identifiable))
        pr = q.profile(theta, level=level, params=ids, threads=threads)
        return None, pr, pr.intervals_linear, pr.identifiable

    if joint:
        p = build(None)
        start = np.clip(p.to_scale([r[3] for r in rows] + [0.1 * span]), *p.bounds)
        result = p.fit(n_starts=n_starts, seed=seed, x0=start, global_method=global_method, method=method,
                       threads=threads)
        best = result.best
        values = p.to_linear(best)
        sig = values.pop(sig_id)
        fi, prof, intervals, ident = intervals_of(p, best)
        intervals.pop(sig_id, None)
        ident.pop(sig_id, None)
        return ModelFit(values=values, intervals=intervals, identifiable=ident, sigma=sig, sigma_estimated=True,
                             n_data=result.n_data, level=level, problem=p, result=result, fisher=fi, sbml=sbml, x_values=times, x=x,
                             data=cols, k=result.k, aic=result.aic, aicc=result.aicc, bic=result.bic, profile=prof,
                             sigma_joint=True, _sampler=lambda: (p, result))

    # With the error estimated (and no priors), fit with sigma = 1 (the same estimates for any common sigma), then
    # estimate it from the residuals.
    p = build(1.0)
    start = np.clip(p.to_scale([r[3] for r in rows]), *p.bounds)
    result = p.fit(n_starts=n_starts, seed=seed, x0=start, global_method=global_method, method=method,
                   threads=threads)
    best = result.best
    n, k = result.n_data, len(best)
    if estimate:  # (no priors here: a least-squares problem with sigma = 1)
        ssr = float(np.sum(p.residuals(best) ** 2))
        s_hat = np.sqrt(ssr / (n - k)) if n > k else np.nan
        if np.isfinite(s_hat) and s_hat > 0:
            # the returned problem carries the estimated error, so its objective, Fisher intervals, profiles and
            # bootstrap agree with the intervals printed here; the objective values of the fit are converted to it
            # (every term has sigma = 1 at fit time: nllh(s) = nllh(1) + n ln s + (1/s^2 - 1) SSR / 2)
            p = build(s_hat)
            result.value = np.asarray(result.value) + n * np.log(s_hat) + (1 / s_hat ** 2 - 1) * 0.5 * (
                2 * (np.asarray(result.value) - 0.5 * n * np.log(2 * np.pi)))
            result.problem = p
            # the fit's criteria are now those of the problem with sigma = s_hat taken as known
            result.log_likelihood = -float(result.value[0])
            result.aic, result.aicc, result.bic = _information(result.log_likelihood, k, n)
        sig, ssr_out = float(s_hat), ssr * s_hat ** 2
        # information criteria: sigma counts as an estimated parameter, at its maximum-likelihood value
        # sqrt(SSR / n): -2 ln L = n ln(SSR / n) + n (1 + ln 2 pi)
        k_ic = k + 1
        log_l = -0.5 * (n * np.log(ssr / n) + n * (1 + np.log(2 * np.pi))) if ssr > 0 else np.nan
    else:
        sig, ssr_out = sigma, None
        k_ic, log_l = k, result.log_likelihood
    aic, aicc, bic = _information(log_l, k_ic, n)
    dof = float(n - k) if estimate and n > k else None
    fi, prof, intervals, ident = intervals_of(p, best, dof)
    if estimate and not np.isfinite(sig):
        # no error estimate (n <= k): intervals computed at sigma = 1 would have an arbitrary scale, and so would the
        # Fisher sd, bounds and covariance (hence stderr and the linear bands); x, corr and identifiable do not
        # depend on sigma
        intervals = {i: (np.nan, np.nan) for i in intervals}
        fi = replace(fi, **{a: np.full_like(getattr(fi, a), np.nan) for a in ('sd', 'lower', 'upper', 'cov')})
    values = p.to_linear(best)

    def sampler():
        """The problem to sample and where to start: with the error estimated from the residuals, the problem with
        the error as one more parameter (log10 scale), sampled with the others, from the fit and that estimate."""
        if not estimate:
            return p, result
        if not (np.isfinite(sig) and sig > 0):
            raise ValueError('sample: the measurement error could not be estimated (no more data points than parameters)')
        q = build(None, True)
        lo, hi = q.bounds
        return q, [np.clip(q.to_scale([values[i] for i in ids] + [sig]), lo, hi)]

    return ModelFit(values=values, intervals=intervals, identifiable=ident,
                         sigma=sig, sigma_estimated=estimate, n_data=n, level=level, problem=p, result=result, fisher=fi,
                         sbml=sbml, x_values=times, x=x, data=cols, k=k_ic, aic=aic, aicc=aicc, bic=bic, profile=prof,
                         dof=dof, _sampler=sampler)


def _thin(samples, draws):
    """At most `draws` rows of samples, evenly spaced over them (pooled chains: every chain is represented)."""
    samples = np.asarray(samples, dtype=float)
    draws = int(draws)
    if draws < 1:
        raise ValueError('draws: at least 1')
    if len(samples) <= draws:
        return samples
    return samples[np.unique(np.linspace(0, len(samples) - 1, draws).round().astype(int))]


def _bands(problem, pred, theta, xs, outputs, method, level, cov, ensemble, xlabel, dof=None, noise=False, draws=1000,
           seed=0):
    """PredictionBands from a core prediction whose points are every output at every x (x-major); dof: Student's t
    multiplier for a linear band when the error was estimated (None: normal); noise: add the measurement noise to an
    ensemble band (from seed); draws: the draws of a SampleResult used."""
    nx, no = len(xs), len(outputs)
    if noise and method == 'linear':
        raise ValueError("noise: only for the ensemble methods ('bootstrap', 'ensemble', 'posterior')")
    if method == 'linear':
        if cov is None:
            if not problem.least_squares:
                raise ValueError("method='linear' needs a covariance: give cov=, or use an ensemble (method='ensemble' "
                                 "with a bootstrap)")
            cov = problem.fisher(theta, level).cov
        cov = np.ascontiguousarray(cov, dtype=float)
        b = np.asarray(pred.linear(theta, cov.ravel(), float(level), None if dof is None else float(dof))).reshape(nx, no, 4)
        return PredictionBands(x=np.asarray(xs), outputs=outputs, value=b[:, :, 0], lower=b[:, :, 2], upper=b[:, :, 3],
                               sd=b[:, :, 1], method='linear', level=level, xlabel=xlabel)
    if method in ('ensemble', 'bootstrap', 'posterior'):
        if ensemble is None:
            raise ValueError(f"method={method!r} needs ensemble= (a BootstrapResult, a SampleResult or an array of "
                             "parameter vectors)")
        kind = 'posterior' if method == 'posterior' or isinstance(ensemble, SampleResult) else 'ensemble'
        if isinstance(ensemble, BootstrapResult):
            if method == 'posterior':
                raise ValueError("method='posterior' needs posterior draws (a SampleResult), not a bootstrap")
            members = np.asarray(ensemble.x)[np.asarray(ensemble.converged, dtype=bool)]
        elif isinstance(ensemble, SampleResult):
            members = _thin(ensemble.samples, draws)
        else:
            members = np.atleast_2d(np.asarray(ensemble, dtype=float))
        n = len(problem.scales)
        if members.shape[1] != n:
            hint = (' (a sample of another problem: fit_model samples the measurement error with the parameters; use '
                    'SampleResult.prediction_bands or ModelFit.prediction_bands)' if isinstance(ensemble, SampleResult) else '')
            raise ValueError(f'ensemble: {members.shape[1]} parameter values per member, this problem has {n}{hint}')
        flat = np.ascontiguousarray(members).ravel()
        b, failed = pred.ensemble(flat, float(level), int(seed)) if noise else pred.ensemble(flat, float(level))
        b = np.asarray(b).reshape(nx, no, 3)
        return PredictionBands(x=np.asarray(xs), outputs=outputs, value=b[:, :, 0], lower=b[:, :, 1], upper=b[:, :, 2],
                               method=kind, level=level, n_failed=int(failed), n_members=len(members), xlabel=xlabel,
                               noise=bool(noise))
    raise ValueError(f"method: {method!r} (use 'linear', 'ensemble' or 'posterior')")


@dataclass(repr=False)
class PredictionBands:
    """Bands of model outputs: x (the times, or the values of the independent variable), outputs (their names), and
    value, lower, upper as arrays [len(x), outputs]. method: 'linear', 'ensemble' (bootstrap replicates or another
    ensemble) or 'posterior' (posterior draws: credible bands). value is the output at the fit (method 'linear') or
    the ensemble's median; sd the linearized standard deviation (None for an ensemble); n_members and n_failed the
    ensemble's size and the members that failed to simulate. noise False: bands of the model output, not intervals
    for new measurements; True: the measurement noise is included, so the band is where new measurements are
    expected (with posterior draws, the posterior predictive band)."""
    x: np.ndarray
    outputs: list
    value: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    method: str
    level: float
    sd: object = None
    n_members: int = 0
    n_failed: int = 0
    xlabel: str = 'time'
    noise: bool = False

    def __getitem__(self, output):
        """(value, lower, upper) of one output."""
        k = self.outputs.index(output)
        return self.value[:, k], self.lower[:, k], self.upper[:, k]

    def plot(self, ax=None):
        """Each output as a line with its band shaded. Needs matplotlib."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        for k, name in enumerate(self.outputs):
            c = f'C{k % 10}'
            ax.fill_between(self.x, self.lower[:, k], self.upper[:, k], color=c, alpha=0.2, lw=0)
            ax.plot(self.x, self.value[:, k], '-', color=c, label=name)
        ax.set_xlabel(self.xlabel)
        ax.legend()
        return ax

    def __repr__(self):
        if self.method == 'linear':
            how = 'linearized'
        else:
            what = 'posterior draws' if self.method == 'posterior' else 'ensemble'
            how = f'{what}: {self.n_members} ({self.n_failed} failed)'
        if self.noise:
            how += ', measurement noise included'
        return (f'<PredictionBands: {len(self.outputs)} output(s) at {len(self.x)} points, {self.level:.0%}, {how}>')


def _plot_residuals(groups, kind, standardized, xlabel, ax):
    """Residual plot of groups [(label, x, fitted, residual)]: kind 'time' (against x), 'fitted' or 'qq'."""
    import matplotlib.pyplot as plt
    if kind not in ('time', 'fitted', 'qq'):
        raise ValueError(f"kind: {kind!r} (use 'x' or 'time', 'fitted' or 'qq')")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ylabel = 'standardized residual' if standardized else 'residual (data - fit)'
    if kind == 'qq':
        from statistics import NormalDist
        allr = np.concatenate([r for *_, r in groups])
        allr = np.sort(allr[np.isfinite(allr)])
        n = len(allr)
        q = np.array([NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)])
        ax.plot(q, allr, 'o', ms=4)
        s = 1.0 if standardized else (float(np.std(allr, ddof=1)) if n > 1 else 1.0)
        ax.plot(q[[0, -1]], s * q[[0, -1]], '-', color='0.4', lw=1)
        ax.set_xlabel('normal quantile')
        ax.set_ylabel(ylabel)
        return ax
    for k, (label, x, fitted, r) in enumerate(groups):
        ax.plot(x if kind == 'time' else fitted, r, 'o', ms=4, color=f'C{k % 10}', label=label)
    ax.axhline(0.0, color='0.4', lw=1)
    if standardized:
        for y in (-2.0, 2.0):
            ax.axhline(y, color='0.6', lw=0.8, ls='--')
    ax.set_xlabel(xlabel if kind == 'time' else 'fitted value')
    ax.set_ylabel(ylabel)
    if len(groups) > 1:
        ax.legend()
    return ax


@dataclass(repr=False)
class ModelFit:
    """The result of fit_model.

    aic, aicc, bic: information criteria with the full likelihood (constants included). When the measurement
    error was estimated, it counts as one more parameter (k = parameters + 1) at its maximum-likelihood value
    sqrt(SSR / n), so -2 ln L = n ln(SSR / n) + n (1 + ln 2 pi). lmfit reports n ln(SSR / n) + 2k instead,
    without the constant and without counting the error: differences in AIC and BIC between models are the same
    as lmfit's, and our values are comparable with Problem.fit results where the error is fixed or estimated as
    a noise parameter. k is the count used.

    values: {id: fitted value}; intervals: {id: (lower, upper)} at `level` (None where a profile interval is
    open); identifiable: {id: bool}; sigma: the measurement error used (estimated when sigma_estimated); problem,
    result: the full Problem and FitResult behind it; fisher or profile: the FisherResult (least-squares fits) or
    ProfileResult (fits with the error estimated alongside priors, or with non-normal priors) the intervals come
    from, the other None; dof: when the error was estimated from the data after the fit, its degrees of freedom
    n - k, behind the Student's t multiplier of the Fisher intervals and linear bands (None when sigma was given:
    the normal multiplier). To compute such intervals again from result.problem, pass dof=r.dof to fisher.
    """
    values: dict
    intervals: dict
    identifiable: dict
    sigma: object
    sigma_estimated: bool
    n_data: int
    level: float
    problem: Problem
    result: FitResult
    fisher: FisherResult
    sbml: str
    x_values: np.ndarray
    data: dict
    k: int = 0
    aic: float = np.nan
    aicc: float = np.nan
    bic: float = np.nan
    profile: object = None
    sigma_joint: bool = False
    x: str = 'time'
    bootstrap_result: object = None  # the bootstrap behind prediction_bands(method='bootstrap'), once made
    sample_result: object = None  # the posterior sample behind prediction_bands(method='posterior'), once made
    dof: object = None  # degrees of freedom of an error estimated from the data (n - k), behind the t multiplier
    _sampler: object = None  # () -> (problem to sample, start): see sample

    def laplace(self, level=None):
        """Laplace approximation of this fit's posterior (Problem.laplace) at the fit, with the measurement error as a
        parameter when it was estimated (as for sample)."""
        q, start = self._sampler() if self._sampler is not None else (self.problem, self.result)
        return q.laplace(start if isinstance(start, FitResult) else start[0], level=self.level if level is None else level)

    def sample(self, n=None, chains=4, seed=0, threads=0, level=None, hpd=False, temperatures=1, burn_in='auto',
               callback=None, method='metropolis', warmup=1000):
        """Posterior samples of this fit's parameters (Problem.sample), every chain started at the fit (plain
        adaptive Metropolis unless temperatures > 1). The
        measurement error is sampled with the others when it was estimated (as the parameter 'sigma', on a log10
        scale); a given error stays fixed. level defaults to the fit's. method: 'metropolis' (default) or 'nuts', with
        warmup (Problem.sample). Returns a SampleResult: print it for the
        credible intervals, or compare them with the fit's own: r.sample().plot_marginals(compare=r.fisher or
        r.profile)."""
        q, start = self._sampler() if self._sampler is not None else (self.problem, self.result)
        return q.sample(n=n, chains=chains, start=start, temperatures=temperatures, burn_in=burn_in, seed=seed,
                        threads=threads, level=self.level if level is None else level, hpd=hpd, callback=callback,
                        method=method, warmup=warmup)

    @property
    def times(self):
        """The data's times (x = 'time')."""
        return self.x_values

    @property
    def stderr(self):
        """{id: one standard error} on the linear scale (lmfit's +/-), from the Fisher information (for a
        parameter searched on a log scale, by the chain rule at the fit); NaN where the intervals come from
        profiles. The printout's +/- is instead the half-width of the confidence interval at `level`."""
        if self.fisher is None:
            return {i: np.nan for i in self.values}
        out = {}
        for i, s, x, sd in zip(self.fisher.ids, self.fisher.scales, self.fisher.x, self.fisher.sd):
            d = {'lin': 1.0, 'log': np.exp(x), 'log10': 10 ** x * np.log(10)}[s]
            if i in self.values:
                out[i] = float(sd * d)
        return out  # the error was estimated with the parameters (priors), not from the residuals after

    def roadrunner(self):
        """A RoadRunner instance of the model with the fitted values set."""
        from .roadrunner import RoadRunner
        rr = RoadRunner(self.sbml)
        floating = set(rr.model.getFloatingSpeciesIds())
        for k, v in self.values.items():
            if k in floating:
                rr.setValue(f'init([{k}])', v)
            else:
                rr[k] = v
        rr.reset()
        return rr

    def simulate(self, end=None, points=201):
        """The fitted model: with x = 'time', simulated from 0 to `end` (default: the last data time); otherwise
        evaluated at `points` values of x from the smallest to the largest in the data (or to `end`). Columns: x
        and every measured quantity."""
        rr = self.roadrunner()
        floating = set(rr.model.getFloatingSpeciesIds())
        sels = [f'[{s}]' if s in floating else s for s in (_symbol(c) for c in self.data)]
        if self.x == 'time':
            end = float(np.max(self.x_values)) if end is None else end
            return rr.simulate(0, end, points, ['time'] + sels)
        from .named_array import NamedArray
        xs = np.linspace(float(np.min(self.x_values)), float(np.max(self.x_values)) if end is None else end, points)
        sym = _symbol(self.x)
        stateful = bool(floating) or bool(rr.getRateRuleIds())
        rows = []
        for v in xs:
            rr.reset()
            if sym in floating:
                rr.setValue(f'init([{sym}])', v)
                rr.reset()
            else:
                rr[sym] = v
            if stateful:
                rr.steadyState()
            rows.append([v] + [rr.getValue(c) for c in sels])
        return NamedArray(np.array(rows), colnames=[self.x] + sels)

    def plot(self, ax=None, bands=None, noise=False):
        """Data (points) and the fitted model (lines), one colour per measured quantity. bands: None, 'linear',
        'bootstrap' or 'posterior' (prediction_bands with that method and its defaults, with noise), or a
        PredictionBands to draw: the band is shaded around each curve. Needs matplotlib."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        if isinstance(bands, str):
            bands = self.prediction_bands(method=bands, noise=noise)
        sim = np.asarray(self.simulate())
        for q, (name, vals) in enumerate(self.data.items()):
            c = f'C{q % 10}'
            if bands is not None and name in bands.outputs:
                _, lo, hi = bands[name]
                ax.fill_between(bands.x, lo, hi, color=c, alpha=0.2, lw=0)
            ax.plot(self.x_values, vals, 'o', color=c, label=f'{name} data')
            ax.plot(sim[:, 0], sim[:, q + 1], '-', color=c, label=f'{name} fit')
        ax.set_xlabel(self.x)
        ax.legend()
        return ax

    def prediction_bands(self, method='linear', level=None, points=201, end=None, n_bootstrap=1000, seed=0,
                         threads=0, noise=False, sample=None, draws=1000):
        """Bands of the fitted curves (every measured quantity) at `points` values of x from 0 (time) or the smallest
        x in the data to `end` (default: the largest). method 'linear' (default): a confidence band from the Fisher
        covariance of the fit, fast; 'bootstrap': from a parametric bootstrap of n_bootstrap replicates (kept in
        result.bootstrap_result and reused), the percentile band of the replicates' curves; slower, valid for
        nonlinear models; 'posterior': a credible band from posterior draws, the curves at `draws` draws (default
        1000) of `sample` (a SampleResult of this fit; None: result.sample_result, or else this fit's sample() with
        its defaults and this seed and threads, kept in result.sample_result). level: default the fit's. threads:
        the cores the bootstrap or the sampler may use (0, the default: all).

        noise=True (bootstrap and posterior): the measurement noise is added to each curve, so the band is where new
        measurements are expected, not only the model curve; with posterior draws, the posterior predictive band
        (with the error estimated, each draw's own error). About `level` of the data points should lie inside it
        when the model fits: plot(bands='posterior', noise=True) shows that check. Computed by the library. Returns
        PredictionBands."""
        level = self.level if level is None else level
        best = self.result.best
        if method == 'posterior':
            s = sample if sample is not None else self.sample_result
            if s is None:
                s = self.sample(seed=seed, threads=threads)
            if sample is None:
                self.sample_result = s
            # the problem that was sampled: with an estimated error, it has the error as a parameter too
            problem = s._problem if s._problem is not None else (self._sampler()[0] if self._sampler is not None
                                                                  else self.problem)
        else:
            problem = self.problem
        pred, xs, names = self._prediction(problem, points, end)
        if method == 'linear':
            if self.fisher is None:
                raise ValueError("this fit's intervals are profile intervals (no Fisher covariance): use "
                                 "method='bootstrap' or 'posterior'")
            return _bands(problem, pred, best, xs, names, 'linear', level, self.fisher.cov, None, self.x, self.dof,
                          noise=noise)
        if method == 'bootstrap':
            b = self.bootstrap_result
            # reused for the same n_bootstrap and seed (a result set by hand carries no seed: reused by size)
            if b is None or len(b.x) != n_bootstrap or getattr(b, '_seed', seed) != seed:
                b = self.problem.bootstrap(best, n=n_bootstrap, seed=seed, level=level, threads=threads)
                b._seed = seed
                self.bootstrap_result = b
            bands = _bands(problem, pred, best, xs, names, 'ensemble', level, None, b, self.x, noise=noise, seed=seed)
            if self.sigma_estimated and not np.isfinite(self.sigma):
                # no error estimate (n <= k): the replicates' noise was sigma = 1, an arbitrary scale
                bands.value, bands.lower, bands.upper = (np.full_like(bands.value, np.nan) for _ in range(3))
            return bands
        if method == 'posterior':
            return _bands(problem, pred, None, xs, names, 'posterior', level, None, s, self.x, noise=noise,
                          draws=draws, seed=seed)
        raise ValueError(f"method: {method!r} (use 'linear', 'bootstrap' or 'posterior')")

    def _prediction(self, problem, points, end):
        """(core prediction of every measured quantity at `points` values of x, the x values, the quantities) from
        `problem` (this fit's problem, or the one that was sampled)."""
        names = list(self.data)
        hi = float(np.max(self.x_values)) if end is None else float(end)
        if self.x == 'time':
            xs = np.linspace(0.0, hi, points)
            return problem._p.prediction([('data', '', n, float(t)) for t in xs for n in names]), xs, names
        xs = np.linspace(float(np.min(self.x_values)), hi, points)
        from .roadrunner import RoadRunner
        rr = RoadRunner(self.sbml)
        stateful = bool(rr.model.getFloatingSpeciesIds()) or bool(rr.getRateRuleIds())
        t_read = float('inf') if stateful else 0.0
        sym = _symbol(self.x)
        conds = [(f'__band{i}', [(sym, float(v))]) for i, v in enumerate(xs)]
        pred = problem._p.prediction([(f'__band{i}', '', n, t_read) for i in range(len(xs)) for n in names], conds)
        return pred, xs, names

    def residuals(self, standardized=False):
        """{measured quantity: residuals}, data minus fit, laid out as `data` (NaN where a value is missing), so
        r.residuals()['S1'] goes with r.x_values. standardized: divided by the measurement error (sigma), which
        makes quantities of different scales comparable; when the model fits, these scatter about 0 with
        standard deviation about 1. Computed by the library (Problem.residual_table)."""
        if standardized and self.sigma_estimated and not np.isfinite(self.sigma):
            return {k: np.full(len(v), np.nan) for k, v in self.data.items()}  # no error estimate (n <= k)
        return self._by_column(4 if standardized else 3)

    def _by_column(self, k):
        """Column k of the library's residual table (1 simulation, 3 residual, 4 standardized), laid out as data:
        the problem's measurements are, per data column, its non-missing values in order."""
        t = np.asarray(self.problem._p.residual_table(self.problem._theta(self.result.best)))
        out, q = {}, 0
        for name, v in self.data.items():
            ok = ~np.isnan(v)
            r = np.full(len(v), np.nan)
            r[ok] = t[q:q + int(ok.sum()), k]
            q += int(ok.sum())
            out[name] = r
        return out

    def plot_residuals(self, standardized=False, kind='x', ax=None):
        """Plot the residuals (data minus fit), one colour per measured quantity: kind 'x' (against x, the time by
        default), 'fitted' (against the fitted value) or 'qq' (normal quantile plot: points near the line when
        the errors are normal). A good fit scatters evenly about zero with no trend. Needs matplotlib."""
        res, sim = self.residuals(standardized), self._by_column(1)
        groups = []
        for name, v in self.data.items():
            ok = ~np.isnan(v)
            groups.append((name, self.x_values[ok], sim[name][ok], res[name][ok]))
        return _plot_residuals(groups, 'time' if kind == 'x' else kind, standardized, self.x, ax)

    def __repr__(self):
        agree = self.result.n_at_best()
        lines = [f'Fit of {len(self.values)} parameter{"s" * (len(self.values) != 1)} to {self.n_data} data points '
                 f'({agree} of {len(self.result.value)} starts reached the best fit)']
        w = max(len(k) for k in self.values)
        for k, v in self.values.items():
            lo, hi = self.intervals[k]
            if self.identifiable[k]:
                ci = f'{self.level:.0%} interval {lo:.4g} to {hi:.4g}'
                lines.append(f'  {k:{w}s} = {v:<10.5g} {_plus_minus(v, lo, hi):<16s} ({ci})')
            else:
                lines.append(f'  {k:{w}s} = {v:<10.5g} (not identifiable from these data)')
        if self.sigma_estimated:
            if self.sigma_joint:
                lines.append(f'  measurement error estimated with the parameters: {self.sigma:.4g}')
            else:
                lines.append(f'  measurement error estimated from the scatter of the data: {self.sigma:.4g}')
        lines.append(f'  AIC {self.aic:.6g}, AICc {self.aicc:.6g}, BIC {self.bic:.6g}')
        return '\n'.join(lines)


# ---------------------------------------------------------------- the same fit, one step at a time

_PRIOR_TYPES = ('uniform', 'normal', 'laplace', 'logNormal', 'logLaplace', 'parameterScaleUniform',
                'parameterScaleNormal', 'parameterScaleLaplace')


class ModelFitter:
    """fit_model one step at a time, for teaching and for anyone who prefers one call per piece:

        f = fit.ModelFitter()
        f.add_model(model)                          # Antimony text, SBML, a model file or a RoadRunner
        f.add_parameter('k1', 0.001, 1000)          # name, lower, upper (and optionally a starting value)
        f.add_parameter('k2', 0.001, 1000)
        f.add_measurements('S1', times, values)     # what was measured: x values and measured values
        result = f.fit()                            # the same ModelFit as fit_model returns
        print(result)

    Or the measurements of a whole table at once: f.load_data('experiment.csv'), the first column x and each
    other column a measured quantity named in its header. Optional steps: set_error (the measurement error,
    else estimated), add_prior, and set_variable (measurements against a model symbol instead of time). Each
    step checks its input at once, so a mistake is reported where it is made.

    After the fit, the posterior (Bayesian sampling, chains started at the fit):

        s = f.sample()                              # credible intervals and diagnostics
        print(s)
        f.plot_posterior()                          # histograms, with the fit's intervals for comparison
        f.plot_posterior_bands(noise=True)          # the data inside the posterior predictive band?
    """

    def __init__(self):
        self._sbml = None
        self._ids = None
        self._rr = None
        self._params = {}       # id -> None or (lower, upper) or (lower, upper, start)
        self._meas = []         # (quantity, x values, y values)
        self._sigma = None      # None, a number, or {quantity: number}
        self._priors = {}
        self._x = 'time'
        self._fitted = None     # (inputs snapshot, ModelFit) of the last fit
        self._posterior = None  # the last sample

    # -------- the pieces

    def add_model(self, model):
        """The model: Antimony text, SBML text, the name of a model file, or a RoadRunner instance."""
        from .roadrunner import RoadRunner
        sbml = _model_sbml(model)
        rr = RoadRunner(sbml)
        m = rr.model
        self._ids = set(m.getGlobalParameterIds()) | set(m.getFloatingSpeciesIds()) | \
            set(m.getBoundarySpeciesIds()) | set(m.getCompartmentIds())
        self._sbml, self._rr = sbml, rr
        return self

    def _need_model(self, what):
        if self._sbml is None:
            raise ValueError(f'{what}: add the model first (add_model)')

    def add_parameter(self, name, lower=None, upper=None, start=None):
        """A parameter to estimate, between lower and upper. Without a range, it is searched from 1/1000 to 1000
        times its value in the model (on a log scale). start: where the search begins (default: the model's
        value, if it lies in the range)."""
        self._need_model('add_parameter')
        name = str(name)
        if name not in self._ids:
            raise ValueError(f'add_parameter: {name!r} is not a parameter, species or compartment of the model')
        if (lower is None) != (upper is None):
            raise ValueError(f'add_parameter: give both lower and upper for {name!r}, or neither')
        if lower is None:
            if start is not None:
                raise ValueError(f'add_parameter: a starting value for {name!r} needs a range too')
            self._params[name] = None
        else:
            lower, upper = float(lower), float(upper)
            if not lower < upper:
                raise ValueError(f'add_parameter: {name!r} needs lower < upper (got {lower} and {upper})')
            self._params[name] = (lower, upper) if start is None else (lower, upper, float(start))
        return self

    def add_measurements(self, name, x, y):
        """Measurements of one quantity: x (the times, or the values of the set_variable symbol) and y (the
        measured values), two lists of the same length. name: what was measured, a model symbol: a species
        (S1, or [S1] for its concentration), a parameter or an assignment-rule variable. A missing value can be
        left out or given as NaN in y."""
        self._need_model('add_measurements')
        name = str(name)
        try:
            self._rr[_symbol(name)]
        except Exception:
            raise ValueError(f'add_measurements: {name!r} is not a species, parameter or rule variable of the model') from None
        xs = np.asarray(x, dtype=float).ravel()
        ys = np.asarray(y, dtype=float).ravel()
        if len(xs) != len(ys):
            raise ValueError(f'add_measurements: {name!r} has {len(xs)} x values and {len(ys)} y values')
        if len(xs) == 0:
            raise ValueError(f'add_measurements: no values for {name!r}')
        if np.any(np.isnan(xs)):
            raise ValueError(f'add_measurements: an x value of {name!r} is missing (NaN)')
        self._meas.append((name, xs, ys))
        return self

    def load_data(self, data, names=None):
        """Measurements from a table: the first column is x (time, or the set_variable symbol), each other column
        a measured quantity named in its header (as for add_measurements). data: the name of a CSV file, a
        pandas table, a simulate() result, or a numpy array (then give the column names, names=[...]). Empty
        cells are missing values."""
        self._need_model('load_data')
        if isinstance(data, (str, os.PathLike)):
            import csv
            with open(data, newline='', encoding='utf-8-sig') as fh:
                rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
            if len(rows) < 2:
                raise ValueError(f'load_data: {os.fspath(data)!r} needs a header line and at least one row')
            head = [c.strip() for c in rows[0]]

            def num(c):
                c = c.strip()
                return float(c) if c and c.lower() != 'nan' else np.nan
            cols = [[num(r[k]) if k < len(r) else np.nan for r in rows[1:]] for k in range(len(head))]
        elif names is not None:
            a = np.asarray(data, dtype=float)
            if a.ndim != 2 or a.shape[1] != len(names):
                raise ValueError(f'load_data: names has {len(names)} entries for a table of shape {a.shape}')
            head, cols = [str(n) for n in names], [a[:, k] for k in range(a.shape[1])]
        elif hasattr(data, 'colnames') and np.ndim(data) == 2:              # simulate() result
            a = np.asarray(data, dtype=float)
            head, cols = list(data.colnames), [a[:, k] for k in range(a.shape[1])]
        elif hasattr(data, 'columns') and hasattr(data, 'to_numpy'):          # pandas
            head, cols = [str(c) for c in data.columns], [data[c].to_numpy(dtype=float) for c in data.columns]
        elif getattr(getattr(data, 'dtype', None), 'names', None):            # numpy structured array
            head, cols = list(data.dtype.names), [np.asarray(data[n], dtype=float) for n in data.dtype.names]
        else:
            raise TypeError('load_data: a CSV file name, a pandas table, a simulate() result, or an array with names=[...]')
        if len(head) < 2:
            raise ValueError('load_data: the table needs an x column and at least one measured column')
        xs = np.asarray(cols[0], dtype=float)
        for name, ys in zip(head[1:], cols[1:]):
            ys = np.asarray(ys, dtype=float)
            keep = ~np.isnan(ys)
            self.add_measurements(name, xs[keep], ys[keep])
        return self

    def set_error(self, sd, name=None):
        """The measurement error (standard deviation): for every measured quantity, or for one (name). Without it,
        one error is estimated from the data. Errors per quantity must be given for every quantity."""
        sd = float(sd)
        if not sd > 0:
            raise ValueError('set_error: the error must be > 0')
        if name is None:
            self._sigma = sd
        else:
            if not isinstance(self._sigma, dict):
                self._sigma = {}
            self._sigma[str(name)] = sd
        return self

    def add_prior(self, name, kind, a, b):
        """A prior on a parameter added with add_parameter: its type and two numbers, e.g. ('k1', 'normal', 0.5,
        0.05) for a mean of 0.5 and a standard deviation of 0.05. The types are those of
        Problem.add_parameter's prior."""
        name = str(name)
        if name not in self._params:
            raise ValueError(f'add_prior: add {name!r} with add_parameter first')
        if kind not in _PRIOR_TYPES:
            raise ValueError(f'add_prior: unknown type {kind!r} ({", ".join(_PRIOR_TYPES)})')
        self._priors[name] = (str(kind), float(a), float(b))
        return self

    def set_variable(self, name):
        """Measurements against a model symbol (a parameter, species or compartment that is not estimated) rather
        than time: each x value is an experiment with that symbol set to it (fit_model's x=)."""
        self._need_model('set_variable')
        name = str(name)
        if name != 'time' and _symbol(name) not in self._ids:
            raise ValueError(f'set_variable: {name!r} is not a parameter, species or compartment of the model')
        self._x = name
        return self

    # -------- the fit

    def fit(self, n_starts=10, seed=0, global_method=None, level=0.95, method='auto', threads=0):
        """Fit the parameters to the measurements: the same as fit_model (method: its local optimizer; threads: the
        cores it may use, 0 for all), returning the same ModelFit."""
        self._need_model('fit')
        if not self._params:
            raise ValueError('fit: no parameter to estimate (add_parameter)')
        if not self._meas:
            raise ValueError('fit: no measurements (add_measurements or load_data)')
        names = []
        for q, _, _ in self._meas:
            if q not in names:
                names.append(q)
        if isinstance(self._sigma, dict):
            missing = [q for q in names if q not in self._sigma]
            if missing:
                raise ValueError(f'fit: set_error was given per quantity but not for {missing}')
        xname = self._x
        if xname in names:
            raise ValueError(f'fit: {xname!r} is the variable, so it cannot also be a measured quantity')
        # one row per measurement: its x, its value in its column, NaN in the others
        xs, table = [], {q: [] for q in names}
        for q, x, y in self._meas:
            for xv, yv in zip(x, y):
                xs.append(xv)
                for c in names:
                    table[c].append(yv if c == q else np.nan)
        data = {xname: np.array(xs)}
        data.update({c: np.array(v) for c, v in table.items()})
        result = fit_model(self._sbml, data, dict(self._params), sigma=self._sigma, n_starts=n_starts, seed=seed,
                           level=level, global_method=global_method, priors=dict(self._priors) or None, x=self._x,
                           method=method, threads=threads)
        self._fitted = (self._snapshot(), result)
        self._posterior = None
        return result

    def _snapshot(self):
        """The inputs as they stand, to tell whether the last fit is still theirs."""
        sigma = dict(self._sigma) if isinstance(self._sigma, dict) else self._sigma
        return (self._sbml, dict(self._params), [(q, x.tobytes(), y.tobytes()) for q, x, y in self._meas], sigma,
                dict(self._priors), self._x)

    # -------- the posterior

    def sample(self, n=None, method='metropolis', chains=4, seed=0, threads=0, callback=None):
        """Samples of the posterior of the fitted parameters, the chains started at the last fit (call fit first):
        the same as ModelFit.sample. Credible intervals, correlations and diagnostics; print the result, or draw
        it with plot_posterior. The measurement error is sampled too when it was estimated. method: 'metropolis'
        (default; n defaults to 10 000 iterations per chain) or 'nuts' (n defaults to 1000 draws). Returns a
        SampleResult."""
        fitted = getattr(self, '_fitted', None)
        if fitted is None:
            raise ValueError('sample: fit first (fit): the chains start at the best fit')
        if fitted[0] != self._snapshot():
            raise ValueError('sample: the model, parameters, measurements, error or priors changed since the last fit: '
                             'fit again first (fit)')
        self._posterior = fitted[1].sample(n=n, chains=chains, seed=seed, threads=threads, callback=callback,
                                           method=method)
        return self._posterior

    def plot_posterior(self, ids=None, corner=False):
        """Draw the last sample (call sample first): a histogram of each parameter's posterior with its median and
        credible interval, and the fit's own interval for comparison (profile or Fisher, dotted red). corner=True:
        each pair of parameters as well, which shows their correlations. Needs matplotlib; returns the axes."""
        s = getattr(self, '_posterior', None)
        if s is None:
            raise ValueError('plot_posterior: sample first (sample)')
        if corner:
            return s.plot_corner(ids)
        r = self._fitted[1]
        return s.plot_marginals(ids, compare=r.profile if r.profile is not None else r.fisher)

    def plot_posterior_bands(self, noise=False, draws=1000, seed=0, ax=None):
        """Draw the data and the fitted curves with the band the last sample gives them (call sample first): the
        curves simulated at `draws` posterior draws, shaded between the equal-tailed limits at the fit's level.
        noise=False: the credible band of the model curve, how sure the curve is. noise=True: the measurement noise
        added, the posterior predictive band, where new measurements are expected; about that fraction of the data
        points should lie inside it when the model fits, and points well outside it show where it does not. Needs
        matplotlib; returns the axes."""
        s = getattr(self, '_posterior', None)
        if s is None:
            raise ValueError('plot_posterior_bands: sample first (sample)')
        r = self._fitted[1]
        bands = r.prediction_bands('posterior', sample=s, noise=noise, draws=draws, seed=seed)
        return r.plot(ax=ax, bands=bands)

    def __repr__(self):
        n = sum(len(x) for _, x, _ in self._meas)
        return (f'<fit.ModelFitter: {"a model" if self._sbml else "no model"}, {len(self._params)} parameters, '
                f'{n} measurements, variable {self._x!r}>')
