# Fitting recipes

Short, complete examples of `roadrunner_nitro.fit` for common tasks. Each recipe runs as it stands after the
setup below; they are tested automatically (`tests/test_recipes.py`), so the code here works with the current
release. Plots need matplotlib; tables need pandas.

- [Setup: a model and data](#setup-a-model-and-data)
- Fitting: [a time course](#1-fit-a-time-course) | [known measurement errors](#2-known-measurement-errors) |
  [ranges and starting values](#3-parameter-ranges-and-starting-values) | [missing values](#4-missing-measurements) |
  [dose-response at steady state](#5-a-dose-response-curve-at-steady-state) |
  [a function](#6-fit-a-function-to-data) | [a rate law](#7-fit-a-rate-law-michaelis-menten) |
  [step by step](#8-step-by-step-with-modelfitter) | [several experiments](#9-several-experiments) |
  [PEtab](#10-a-petab-problem)
- Optimizers: [a global search](#11-a-global-search-first) | [the local method](#12-choosing-the-local-method) |
  [did the starts agree?](#13-did-the-starts-agree)
- Uncertainty: [Fisher intervals](#14-fisher-intervals-and-correlations) |
  [profile likelihood](#15-profile-likelihood) | [bootstrap](#16-bootstrap) | [prediction bands](#17-prediction-bands)
- More: [priors](#18-priors) | [residuals](#19-residual-diagnostics) | [comparing models](#20-comparing-models) |
  [long fits](#21-long-fits) | [pre-equilibration](#22-starting-from-a-steady-state)
- Bayesian: [posterior sampling](#23-posterior-sampling-mcmc) | [the Laplace approximation](#24-the-laplace-approximation) |
  [NUTS, continuing, saving](#25-nuts-continuing-and-saving-a-run)

## Setup: a model and data

A three-step pathway, X0 -> S1 -> S2 -> (X0 held constant), and noisy measurements of S1 and S2 made from known
parameter values, so you can see the fits recover them.

```python
import numpy as np
import roadrunner_nitro as rn
from roadrunner_nitro import fit

model = """
J1: $X0 -> S1; k1*X0
J2: S1 -> S2; k2*S1
J3: S2 -> ; k3*S2
X0 = 10; S1 = 0; S2 = 0
k1 = 0.5; k2 = 0.5; k3 = 0.5
"""

# data: simulated with k1 = 0.8, k2 = 0.4, k3 = 0.15,
# plus noise (standard deviation 0.5)
rr = rn.RoadRunner(rn.antimony_to_sbml(model))
rr.k1, rr.k2, rr.k3 = 0.8, 0.4, 0.15
sim = rr.simulate(0, 30, 16, ['time', 'S1', 'S2'])
rng = np.random.default_rng(1)
t = sim[:, 0]
data = {'time': t,
        'S1': sim[:, 1] + rng.normal(0, 0.5, len(t)),
        'S2': sim[:, 2] + rng.normal(0, 0.5, len(t))}
```

## 1. Fit a time course

Name the parameters to estimate; the columns of `data` say what was measured (here S1 and S2 over time). With no
measurement error given, it is estimated from the scatter of the data, as `scipy.optimize.curve_fit` and lmfit do.

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
print(r)                  # values, 95% intervals, estimated error, statistics
print(r.values['k1'])             # a value
print(r.intervals['k1'])          # its interval (lower, upper)
r.plot()                          # data and fitted curves
```

## 2. Known measurement errors

When you know the measurement error (standard deviation), give it: one number for every column, or one per column.

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'], sigma={'S1': 0.5, 'S2': 0.5})
print(r.values, r.intervals)
```

## 3. Parameter ranges and starting values

A list of names searches each parameter from 1/1000 to 1000 times its value in the model. Give
`(lower, upper)` or `(lower, upper, start)` to set the range and the first starting point yourself.

```python
ranges = {'k1': (0.01, 10),
          'k2': (0.01, 10, 0.3),     # start k2 at 0.3
          'k3': (0.01, 10)}
r = fit.fit_model(model, data, ranges)
print(r.values)
```

## 4. Missing measurements

Use NaN where a quantity was not measured; those entries are skipped.

```python
partial = dict(data)
partial['S2'] = data['S2'].copy()
partial['S2'][::2] = np.nan          # S2 measured at every other time only
r = fit.fit_model(model, partial, ['k1', 'k2', 'k3'])
print(r.n_data, 'measurements used')
```

## 5. A dose-response curve at steady state

With `x=` naming a model quantity instead of time, each row of the data is an experiment with that quantity set,
and the measurements are read at the steady state.

```python
dr_model = """
J1: $L -> P; Vm*L/(K + L)
J2: P -> ; 0.5*P
L = 1; P = 0; Vm = 1; K = 1
"""
dose = np.array([0.1, 0.3, 1, 3, 10, 30])
# responses made from Vm = 2, K = 2.5, plus noise
p_ss = 2.0 * dose / (2.5 + dose) / 0.5 + rng.normal(0, 0.05, len(dose))
r = fit.fit_model(dr_model, {'L': dose, 'P': p_ss},
                  {'Vm': (0.01, 100), 'K': (0.01, 100)}, x='L')
print(r.values)
```

When the response is a formula rather than a reaction network, write the formula as the model (`:=` defines it
from x) and fit it directly; nothing is simulated. Here a Hill equation, with its Hill coefficient `n`:

```python
hill = "v := Vmax*S^n/(K^n + S^n); Vmax = 1; K = 1; n = 1; S = 1"
s = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12])
# responses made from Vmax = 10, K = 2, n = 2.5, plus noise
v = 10 * s**2.5 / (2**2.5 + s**2.5) + rng.normal(0, 0.2, len(s))
ranges = {'Vmax': (0.1, 100), 'K': (0.01, 100), 'n': (0.1, 10)}
r = fit.fit_model(hill, {'S': s, 'v': v}, ranges, x='S')
print(r.values)                    # Vmax, K and n
print(r.intervals['n'])            # the Hill coefficient's interval
r.plot()                           # data and the fitted curve against S
```

## 6. Fit a function to data

No reactions: write the function as a formula (`y := ...`) and fit it to x and y data, as scipy's `curve_fit` does.
`x=` names the independent variable; nothing is simulated.

```python
decay = "y := A*exp(-k*x) + C; A = 1; k = 1; C = 0; x = 0"
xs = np.linspace(0, 10, 21)
# data made from A = 5, k = 0.7, C = 1, plus noise
ys = 5 * np.exp(-0.7 * xs) + 1 + rng.normal(0, 0.05, len(xs))
ranges = {'A': (0.1, 100), 'k': (0.01, 10), 'C': (-10, 10)}
r = fit.fit_model(decay, {'x': xs, 'y': ys}, ranges, x='x')
print(r.values)                    # A, k and C
r.plot()                           # the data and the fitted function
```

## 7. Fit a rate law (Michaelis-Menten)

From **initial rates** (the rate v measured at several substrate concentrations S), fit the rate law itself:

```python
mm = "v := Vm*S/(Km + S); Vm = 1; Km = 1; S = 1"
S = np.array([0.5, 1, 2, 4, 8, 16, 32.])
v0 = 10 * S / (3 + S) + rng.normal(0, 0.1, len(S))   # made from Vm = 10, Km = 3
r = fit.fit_model(mm, {'S': S, 'v': v0}, ['Vm', 'Km'], x='S')
print(r.values, r.intervals)
```

From a **progress curve** (the substrate measured over time as it is used up), put the rate law in a reaction and
fit the time course:

```python
progress = """
J1: S -> P; Vm*S/(Km + S)
S = 20; P = 0; Vm = 1; Km = 1
"""
# substrate over time, made from Vm = 10, Km = 3, plus noise
rr_mm = rn.RoadRunner(rn.antimony_to_sbml(progress))
rr_mm.Vm, rr_mm.Km = 10, 3
sim_mm = rr_mm.simulate(0, 4, 9, ['time', 'S'])
s_obs = sim_mm[:, 1] + rng.normal(0, 0.2, len(sim_mm))
r = fit.fit_model(progress, {'time': sim_mm[:, 0], 'S': s_obs}, ['Vm', 'Km'])
print(r.values)
```

## 8. Step by step with ModelFitter

The same fit as recipe 1, one step at a time; convenient for teaching and for building a fit up gradually.

```python
f = fit.ModelFitter()
f.add_model(model)
f.add_parameter('k1', 0.01, 10)
f.add_parameter('k2', 0.01, 10)
f.add_parameter('k3', 0.01, 10)
f.add_measurements('S1', data['time'], data['S1'])
f.add_measurements('S2', data['time'], data['S2'])
f.set_error(0.5)          # optional: a known error (else it is estimated)
r = f.fit()
print(r.values)
```

Then, as a further step, the posterior: Bayesian sampling with the chains started at the fit (recipe 23 explains
it). `sample` needs a fit first, and a fit of the problem as it stands now.

```python
s = f.sample()            # 4 chains of 10 000 iterations
print(s)                  # credible intervals and diagnostics
f.plot_posterior()        # each parameter's posterior, with the fit's interval
f.plot_posterior_bands(noise=True)   # the data inside the posterior predictive band?
```

## 9. Several experiments

`Problem` handles several experiments (conditions) at once: here the same pathway started with X0 = 10 and with
X0 = 5, fitted together. Parameters are estimated on a log10 scale; observables say what was measured and with
what error. Recipes 11 to 21 continue from this problem `p` and its best point `theta`.

```python
# back to the initial state (simulate continues from the current one)
rr.reset()
rr.X0 = 5
sim5 = rr.simulate(0, 30, 16, ['time', 'S1', 'S2'])
rr.X0 = 10

p = fit.Problem.from_antimony(model)
for k in ['k1', 'k2', 'k3']:
    p.add_parameter(k, scale='log10', lower=0.01, upper=10)
p.add_condition('high')                      # the model as it is (X0 = 10)
p.add_condition('low', {'X0': 5})            # X0 set to 5
p.add_observable('S1_obs', 'S1', noise_formula='0.5')
p.add_observable('S2_obs', 'S2', noise_formula='0.5')
p.add_measurements('high', 'S1_obs', t, data['S1'])
p.add_measurements('high', 'S2_obs', t, data['S2'])
p.add_measurements('low', 'S1_obs', t, sim5[:, 1] + rng.normal(0, 0.5, len(t)))
p.add_measurements('low', 'S2_obs', t, sim5[:, 2] + rng.normal(0, 0.5, len(t)))

res = p.fit(n_starts=10, seed=1)
print(res)
print(res.best_linear)                       # {id: value} on the linear scale
# the best point, on the parameters' scales (used below)
theta = res.best
```

## 10. A PEtab problem

PEtab problems (versions 1 and 2) load in one line; everything else is as in recipe 9.

```python
# needs a PEtab problem on disk
p_petab = fit.Problem.from_petab('path/to/problem.yaml')
res_petab = p_petab.fit(n_starts=20, seed=1)
print(res_petab)
```

## 11. A global search first

On a hard problem, search the whole parameter range first, then refine its best points with the local method:
`'shade'` (adaptive differential evolution), `'de'` (differential evolution) or `'pso'` (particle swarm).

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'], global_method='shade')
# the same with a Problem
res_g = p.fit(n_starts=5, seed=1, global_method='shade')
print(r.values, res_g.global_stage)
```

## 12. Choosing the local method

The default suits most problems (trust-region least squares, or L-BFGS-B when the problem is not least squares).
`'lm'` is Levenberg-Marquardt (least squares only), `'nelder-mead'` the derivative-free simplex (any problem;
slower).

```python
for m in ['trf', 'lm', 'nelder-mead']:
    res_m = p.fit(n_starts=5, seed=1, method=m)
    print(m, res_m.best_value)
```

## 13. Did the starts agree?

A multistart fit runs local fits from many starting points. When most of them end at the same best value, it is
probably the global optimum; when few do, try more starts or a global search.

```python
print(res.n_at_best(), 'of', len(res.value), 'starts reached the best value')
print(res.waterfall())                       # every start's objective, sorted
df = res.to_dataframe()                      # one row per start (pandas)
```

## 14. Fisher intervals and correlations

Quick, linearized (Wald) intervals for least-squares problems, and the parameters' correlations.

```python
fi = p.fisher(theta)
# per parameter: value, sd, interval, identifiable
print(fi.to_dataframe())
print(fi.lower_linear, fi.upper_linear)      # the interval ends as linear values
print(fi.corr)                               # correlation matrix
```

## 15. Profile likelihood

Intervals valid for nonlinear models, and a check of what the data determine: each parameter is stepped away
from the optimum with the others re-fitted. A profile that stays flat to a bound means the parameter is not
identifiable on that side.

```python
pr = p.profile(theta)
print(pr.intervals_linear)                   # {id: (lower, upper)}
print(pr.identifiable)                       # {id: True / False}
pr.plot()                 # one panel per parameter, with the threshold

r = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
pr_r = r.problem.profile(r.result.best, params=['k1'])   # from a fit_model result
```

## 16. Bootstrap

Refit many simulated data sets (`kind='parametric'`, the default) or resampled ones (`'nonparametric'`), and take
percentile intervals from the spread of the estimates.

```python
b = p.bootstrap(theta, n=200, seed=1)
print(b.lower_linear, b.upper_linear)        # percentile intervals, linear values
print(b.n_failed, 'replicates did not converge')
b.plot()                                     # histogram per parameter
```

## 17. Prediction bands

How uncertain the fitted curves are: linearized bands from the Fisher information (fast), or bands from a
bootstrap ensemble (slower, better for strongly nonlinear models).

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
r.plot(bands='linear')                       # data, fit and 95% bands
bands = r.prediction_bands(method='bootstrap', n_bootstrap=100, seed=1)
bands.plot()
```

## 18. Priors

Prior knowledge about a parameter: `(type, a, b)`, for example a normal prior with mean 0.8 and standard deviation
0.1. Its negative log density is added to the objective.

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'],
                  priors={'k1': ('normal', 0.8, 0.1)})
print(r.values)

# with a Problem:
# p.add_parameter('k1', scale='log10', lower=0.01, upper=10,
#                 prior=('normal', 0.8, 0.1))
```

## 19. Residual diagnostics

Data minus model. With a good model and noise model, standardized residuals scatter around 0 with no trend.

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
print(r.residuals(standardized=True))
r.plot_residuals(standardized=True)
# every measurement: data, simulation, sigma, residuals
tab = p.residual_table(theta)
```

## 20. Comparing models

Fit two models to the same data and compare AIC, AICc or BIC: lower is better, and only differences matter.

```python
simpler = """
J1: $X0 -> S1; k1*X0
J2: S1 -> S2; k2*S1
J3: S2 -> ; k2*S2
X0 = 10; S1 = 0; S2 = 0
k1 = 0.5; k2 = 0.5
"""
full = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
reduced = fit.fit_model(simpler, data, ['k1', 'k2'])
print('AICc', full.aicc, 'vs', reduced.aicc)
```

## 21. Long fits

For fits that take minutes or hours: see progress, choose the threads, make runs reproducible, cap the work of
each start, and continue from a saved point.

```python
def progress(start, nfev, value):
    if nfev % 50 == 0:
        print(f'start {start}: {nfev} evaluations, objective {value:.4g}')
    return False                             # True would cancel

# the same seed gives the same result, to the last bit
res = p.fit(n_starts=4, seed=7, threads=4, on_eval=progress)
# at most 20 evaluations per start
capped = p.fit(n_starts=2, seed=1, max_nfev=20)
np.save('best.npy', capped.best)                  # save the point
more = p.fit(n_starts=1, x0=np.load('best.npy'))  # and continue from it
print(capped.best_value, '->', more.best_value)
```

## 22. Starting from a steady state

Pre-equilibration: run an experiment from the steady state reached under another condition, for example a
stimulus added to a cell at rest.

```python
pe_model = """
J1: $X0 -> S1; k1*X0
J2: S1 -> ; k2*S1
X0 = 1; S1 = 0; k1 = 1; k2 = 0.5
"""
q = fit.Problem.from_antimony(pe_model)
q.add_parameter('k1', scale='log10', lower=0.01, upper=100)
q.add_parameter('k2', scale='log10', lower=0.01, upper=100)
q.add_condition('rest')                     # X0 = 1: the steady state S1 = k1 / k2
q.add_condition('stimulus', {'X0': 5})      # then X0 = 5 from that state
q.add_observable('S1_obs', 'S1', noise_formula='0.05')
tq = np.array([0.5, 1, 2, 4, 8.0])
s1 = 2.0 * (5 - 4 * np.exp(-0.5 * tq))      # S1 for k1 = 1, k2 = 0.5, from S1(0) = 2
q.add_measurements('stimulus', 'S1_obs', tq, s1, preequilibration='rest')
print(q.fit(n_starts=5, seed=1).best_linear)
```

## 23. Posterior sampling (MCMC)

Samples of the posterior, the parameter values in proportion to how well they fit the data (and the priors), give
credible intervals, the correlations between parameters, and any quantity computed from them. A multistart fit
runs first and every chain starts at its best point, so the sampler does not have to search for the region of good fits
(a sampler started at random can spend days on that). `ModelFit.sample` starts from that fit; the measurement error
is sampled too when it was estimated.

```python
r = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
s = r.sample(n=4000, seed=1)       # 4 chains; the default n is 10 000
print(s)                           # median, credible interval, R-hat and ESS per parameter
print(s.flagged)                   # parameters not yet to be trusted: empty when converged
print(s.intervals_linear['k1'])    # (lower, upper)
s.plot_trace()                     # the chains over the run
s.plot_marginals(compare=r.fisher) # the posteriors, with the Fisher intervals
s.plot_corner()                    # each pair of parameters

# any quantity from the draws, here the steady state of S1, X0 k1 / k2
k = s.samples_linear
print(np.percentile(10 * k[:, 0] / k[:, 1], [2.5, 50, 97.5]))
```

R-hat near 1 (at most 1.01) and an effective sample size (ESS) of at least 100 per chain mean the summary can be
trusted; a flagged parameter needs a longer run (`s.continue_(n)`) or a look at its profile.

## 24. The Laplace approximation

The posterior as a Gaussian at the optimum, from the curvature of the objective there: instant, and good when the
posterior is close to Gaussian. It also lists parameters the data barely determine; `sample` uses it to shape its
first steps and warns about those parameters.

```python
lap = r.laplace()
print(lap)                         # value and interval per parameter
print(lap.poorly_determined)       # [] when every parameter is determined
print(lap.corr)                    # correlations
```

## 25. NUTS, continuing and saving a run

On a problem built with `Problem` (here `p` and `theta` of recipe 9), `sample` fits first unless it is given a
start. `method='nuts'` uses the No-U-Turn sampler on the exact gradients: fewer, far less correlated draws, best for
long, curved or strongly correlated posteriors.

```python
u = p.sample(method='nuts', start=theta, seed=1)   # 1000 warm-up, then 1000 draws per chain
print(u)                           # also divergences and tree depth
u2 = u.continue_(500)              # 500 more draws per chain, as one longer run
u2.to_json('posterior.json')
back = fit.SampleResult.from_json('posterior.json')
print(back.intervals_linear)
```

## 26. Bands from the posterior

The fitted curves simulated at posterior draws (1000 by default, evenly spaced over the sample): the middle 95% of
them is a credible band, without the linear approximation of recipe 17. With `noise=True` each draw's curve also
gets a random measurement error, which gives the posterior predictive band, where new measurements are expected:
about 95% of the data should lie inside it when the model and its error fit.

```python
b = r.prediction_bands('posterior', sample=s)                  # s of recipe 23
print(b)
pp = r.prediction_bands('posterior', sample=s, noise=True)
r.plot(bands=pp)                             # data, fit and posterior predictive band

# any output of a Problem, in any condition (u: the NUTS run of recipe 25)
times = np.linspace(0, 30, 61)
bu = u.prediction_bands(['S1_obs', 'S1 + S2'], times, 'low')   # credible bands
ppu = u.prediction_bands('S1_obs', times, 'low', noise=True)   # observables only
print(ppu['S1_obs'][2][-1])                  # upper end at time 30
```

Without `sample=`, `r.prediction_bands('posterior')` and `r.plot(bands='posterior')` use the last sample kept in
`r.sample_result`, or sample first and keep it there. Step by step, `ModelFitter.plot_posterior_bands(noise=True)`
draws the same check after `sample()`.
