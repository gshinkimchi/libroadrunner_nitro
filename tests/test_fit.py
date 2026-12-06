"""roadrunner_nitro.fit (parameter estimation, stage 1) through Python: problem building, PEtab import, exact
gradients against finite differences, multistart recovery of known parameters, determinism across thread counts,
cancelling, Fisher intervals, and agreement with scipy's least_squares driven by our residuals and Jacobian.

The model X0 -> S1 (k1 X0), S1 -> (k2 S1) has S1(t) = k1 X0 / k2 (1 - exp(-k2 t)) from S1(0) = 0.
"""
import numpy as np
import pytest

import roadrunner_nitro as rn
from roadrunner_nitro import fit
from roadrunner_nitro.roadrunner import RoadRunnerError

MODEL = """
model m
    compartment c = 1
    species $X0 in c, S1 in c
    J1: X0 -> S1; k1*X0
    J2: S1 -> ; k2*S1
    X0 = 10; S1 = 0
    k1 = 0.5; k2 = 0.2
end
"""
K1, K2 = 0.8, 0.3
TIMES = np.arange(1.0, 17.0, 2.0)


def s1(t, x0, k1=K1, k2=K2):
    return k1 * x0 / k2 * (1 - np.exp(-k2 * t))


def problem(noise=0.0):
    p = fit.Problem.from_antimony(MODEL)
    p.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0)
    p.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0)
    p.add_parameter('scale', 'log', 0.1, 10, 1.0)
    p.add_condition('full')
    p.add_condition('half', {'X0': 5})
    p.add_observable('S1_obs', 'S1', '0.1')
    p.add_observable('S1_scaled', 'scale*S1', '0.05', transformation='log10')
    rng = np.random.default_rng(1)
    for cond, x0 in [('full', 10.0), ('half', 5.0)]:
        p.add_measurements(cond, 'S1_obs', TIMES, s1(TIMES, x0) + noise * rng.standard_normal(TIMES.size))
        p.add_measurements(cond, 'S1_scaled', TIMES, 2.0 * s1(TIMES, x0))
    return p


TRUTH = np.array([np.log10(K1), np.log10(K2), np.log(2.0)])


def test_describe():
    p = problem()
    assert p.free_ids == ['k1', 'k2', 'scale']
    assert p.scales == ['log10', 'log10', 'log']
    lo, hi = p.bounds
    np.testing.assert_allclose(lo, [-3, -3, np.log(0.1)])
    assert p.least_squares
    assert p.to_linear(TRUTH) == pytest.approx({'k1': K1, 'k2': K2, 'scale': 2.0})
    np.testing.assert_allclose(p.to_scale({'k1': K1, 'k2': K2, 'scale': 2.0}), TRUTH)
    assert 'free parameters' in repr(p)


def test_objective_is_exact_at_the_truth():
    p = problem()
    p.rtol, p.atol = 1e-11, 1e-14
    np.testing.assert_allclose(p.simulate(TRUTH)[:8], s1(TIMES, 10.0), rtol=1e-8)
    r = p.residuals(TRUTH)
    assert np.max(np.abs(r)) < 1e-6
    # nllh = sum of the normalization terms when every residual is 0
    m = np.array([v for (_, o, _, v) in p._p.measurements])
    obs = np.array([o for (_, o, _, _) in p._p.measurements])
    const = np.where(obs == 'S1_obs', 0.5 * np.log(2 * np.pi * 0.01),
                     0.5 * np.log(2 * np.pi * 0.0025) + np.log(m * np.log(10)))
    assert p.objective(TRUTH) == pytest.approx(const.sum(), abs=1e-9)


def test_gradient_and_jacobian_match_finite_differences():
    p = problem(noise=0.05)
    p.rtol, p.atol = 1e-11, 1e-14
    th = np.array([0.0, -0.5, 0.3])
    f, g = p.gradient(th)
    assert f == p.objective(th)
    r, J = p.residual_jacobian(th)
    assert J.shape == (32, 3)
    for k in range(3):
        h = 1e-6
        e = np.eye(3)[k] * h
        fd = (p.objective(th + e) - p.objective(th - e)) / (2 * h)
        assert g[k] == pytest.approx(fd, rel=1e-5)
        fdr = (p.residuals(th + e) - p.residuals(th - e)) / (2 * h)
        np.testing.assert_allclose(J[:, k], fdr, rtol=1e-5, atol=1e-7)


def test_preequilibration_and_steady_state():
    # pre-equilibrated with X0 = 5 (S1 = 5 k1 / k2), then X0 = 10; time inf: the steady state 10 k1 / k2
    p = fit.Problem.from_antimony(MODEL)
    p.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0)
    p.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0)
    p.add_condition('full')
    p.add_condition('half', {'X0': 5})
    p.add_observable('y', 'S1', '0.1')
    times = np.array([0.0, 1.0, 4.0, np.inf])
    p.add_measurements('full', 'y', times, np.ones(4), preequilibration='half')
    p.rtol, p.atol = 1e-11, 1e-14
    th = np.array([np.log10(K1), np.log10(K2)])
    lo, hi = 5 * K1 / K2, 10 * K1 / K2
    want = hi + (lo - hi) * np.exp(-K2 * times[:3])
    np.testing.assert_allclose(p.simulate(th), list(want) + [hi], rtol=1e-8)
    f, g = p.gradient(th)
    for k in range(2):
        e = np.eye(2)[k] * 1e-6
        assert g[k] == pytest.approx((p.objective(th + e) - p.objective(th - e)) / 2e-6, rel=1e-5)
    pytest.importorskip('pandas')
    assert list(p.measurement_table()['preequilibrationConditionId']) == ['half'] * 4


def test_profile():
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=0)
    pr = p.profile(r.best)
    assert pr.better is None and pr.threshold == pytest.approx(1.920729, abs=1e-5)
    fi = p.fisher(r.best)
    for k, i in enumerate(p.free_ids):
        lo, hi = pr.intervals[i]
        assert pr.identifiable[i] and lo < r.best[k] < hi
        # nearly linear here: close to the Wald interval
        assert abs(lo - fi.lower[k]) < 0.3 * fi.sd[k] and abs(hi - fi.upper[k]) < 0.3 * fi.sd[k]
        q = pr.profiles[i]
        assert np.all(np.diff(q['value']) > 0) and q['nllh'].min() >= pr.f_opt - 1e-6
    sub = p.profile(r.best, params=['k2'], threads=1)
    assert list(sub.profiles) == ['k2']
    np.testing.assert_array_equal(sub.profiles['k2']['nllh'], pr.profiles['k2']['nllh'])
    assert 'profile intervals' in repr(pr)
    pytest.importorskip('pandas')
    df = pr.to_dataframe()
    assert list(df.index) == ['k1', 'k2', 'scale'] and df['identifiable'].all()


@pytest.mark.parametrize('kind', ['parametric', 'nonparametric'])
def test_bootstrap(kind):
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=0)
    b = p.bootstrap(r.best, kind=kind, n=100, seed=2)
    assert b.kind == kind and b.x.shape == (100, 3) and b.n_failed < 5
    assert np.all(b.lower < r.best) and np.all(r.best < b.upper)
    b1 = p.bootstrap(r.best, kind=kind, n=100, seed=2, threads=1)
    np.testing.assert_array_equal(b1.x, b.x)
    assert not np.array_equal(p.bootstrap(r.best, kind=kind, n=100, seed=3).x, b.x)
    assert 'percentile intervals' in repr(b)
    with pytest.raises(ValueError):
        p.bootstrap(r.best, kind='nope')
    pytest.importorskip('pandas')
    assert list(b.to_dataframe().index) == ['k1', 'k2', 'scale']


@pytest.mark.parametrize('method', ['pso', 'de', 'shade'])
def test_global_then_local(method):
    p = problem()
    r = p.fit(n_starts=2, seed=1, global_method=method, max_evals=1500)
    np.testing.assert_allclose(r.best, TRUTH, atol=1e-5)
    g = r.global_stage
    assert g['method'] == method and g['nfev'] >= 1 and r.best_value <= g['best']
    r1 = p.fit(n_starts=2, seed=1, global_method=method, max_evals=1500, threads=1)
    assert r1.best_value == r.best_value and (r1.best == r.best).all()
    raw = p.fit(n_starts=2, seed=1, global_method=method, max_evals=1500, polish=False)
    assert raw.best_value == g['best'] and all(n == 0 for n in raw.nit)
    with pytest.raises(ValueError):
        p.fit(global_method='nope')


def test_multistart_recovers_and_is_deterministic():
    p = problem()
    calls = []
    r = p.fit(n_starts=8, seed=3, callback=lambda done, total, best: calls.append((done, total)) and False)
    assert len(calls) == 8 and calls[-1] == (8, 8)
    np.testing.assert_allclose(r.best, TRUTH, atol=1e-6)
    assert r.best_linear == pytest.approx({'k1': K1, 'k2': K2, 'scale': 2.0}, rel=1e-5)
    assert r.n_at_best() >= 6 and all(r.converged[:r.n_at_best()])
    assert list(r.waterfall()) == sorted(r.waterfall())
    r1 = p.fit(n_starts=8, seed=3, threads=1)
    assert r1.best.tobytes() == r.best.tobytes() and r1.best_value == r.best_value
    assert 'best objective' in repr(r)


def test_log_scale_zero_message():
    # a log-scale parameter at 0 (log 0 = -inf): the message names the cause, not a missing nominal value
    q = fit.Problem.from_antimony(MODEL)
    q.add_parameter('k1', 'log10', 1e-3, 1e3, 0.0)
    q.add_condition('c')
    q.add_observable('o', 'S1', '0.1')
    q.add_measurements('c', 'o', TIMES, s1(TIMES, 10.0))
    with pytest.raises(RuntimeError, match="'k1' is 0 or negative.*log10 scale"):
        q.objective(q.nominal)


def test_on_eval_progress():
    p = problem()
    seen = {}
    r = p.fit(n_starts=3, seed=1, threads=1, on_eval=lambda st, n, v: seen.setdefault(st, []).append((n, v)) and False)
    assert sorted(seen) == [0, 1, 2]
    for st, calls in seen.items():
        assert [n for n, _ in calls] == list(range(1, len(calls) + 1))  # counted per start, one by one
        assert all(np.isfinite(v) for _, v in calls)
    by_start = dict(zip(r.start, zip(r.nfev, r.njev)))
    for st, calls in seen.items():
        # every residual and Jacobian evaluation (least squares counts the first one in both nfev and njev)
        assert len(calls) == by_start[st][0] + by_start[st][1] - 1
    assert min(v for c in seen.values() for _, v in c) == pytest.approx(r.best_value, rel=1e-9)
    # returning True cancels: the start ends after its current iteration
    stopped = p.fit(n_starts=1, seed=1, on_eval=lambda st, n, v: n >= 2)
    assert stopped.nit[0] == 1 < max(r.nit)


def test_dataframes():
    pd = pytest.importorskip('pandas')
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=0)
    df = r.to_dataframe()
    assert list(df.columns[-3:]) == ['k1', 'k2', 'scale'] and len(df) == 4
    fi = p.fisher(r.best).to_dataframe()
    assert list(fi.index) == ['k1', 'k2', 'scale'] and fi['identifiable'].all()
    assert (fi['lower_linear'] < fi['estimate_linear']).all() and (fi['estimate_linear'] < fi['upper_linear']).all()
    mt = p.measurement_table(r.best)
    assert isinstance(mt, pd.DataFrame) and 'simulation' in mt and len(mt) == 32
    assert list(p.parameter_table()['parameterId']) == ['k1', 'k2', 'scale']


def test_fisher_intervals_and_identifiability():
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=0)
    f = p.fisher(r.best, level=0.95)
    assert all(f.identifiable)
    np.testing.assert_allclose(f.upper - f.x, 1.959963984540054 * f.sd)
    assert np.allclose(np.diag(f.corr), 1.0)
    # y = a * b * S1 with S1 proportional to k1: only the product a * b * k1 is determined (and k2, from the shape)
    q = fit.Problem.from_antimony(MODEL)
    for i in ['k1', 'k2', 'a', 'b']:
        q.add_parameter(i, 'log10', 1e-3, 1e3, 1)
    q.add_condition('full')
    q.add_observable('y', 'a*b*S1', '0.1')
    q.add_measurements('full', 'y', TIMES, s1(TIMES, 10.0))
    f = q.fisher(np.r_[TRUTH[:2], 0.2, -0.2])
    assert f.identifiable == [False, True, False, False]
    assert 'not identifiable' in repr(f)


def test_scipy_least_squares_agrees():
    """Hosts with their own optimizer: scipy driven by our residuals and exact Jacobian reaches the same optimum."""
    so = pytest.importorskip('scipy.optimize')
    p = problem(noise=0.05)
    ours = p.fit(n_starts=6, seed=2)
    lo, hi = p.bounds
    s = so.least_squares(p.residuals, p.nominal, jac=lambda x: p.residual_jacobian(x)[1], bounds=(lo, hi),
                         method='trf', x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12)
    np.testing.assert_allclose(s.x, ours.best, atol=1e-5)
    assert p.objective(s.x) == pytest.approx(ours.best_value, abs=1e-8)


def test_cancel_and_callback_errors():
    p = problem()
    r = p.fit(n_starts=6, seed=0, threads=1, callback=lambda d, t, b: True)
    assert r.message.count('cancelled') == 5

    def boom(d, t, b):
        raise KeyError('from the callback')
    with pytest.raises(KeyError, match='from the callback'):
        p.fit(n_starts=3, threads=1, callback=boom)


def test_from_roadrunner_and_errors():
    rr = rn.RoadRunner(rn.core.antimony_to_sbml(MODEL))
    p = fit.Problem.from_roadrunner(rr)
    p.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0)
    p.add_condition('full')
    p.add_observable('o', 'S1', '0.1')
    p.add_measurements('full', 'o', TIMES, s1(TIMES, 10.0, k2=0.2))
    assert p.free_ids == ['k1']
    with pytest.raises(ValueError, match='expected 1 parameter values'):
        p.objective([0.0, 1.0])
    with pytest.raises(ValueError, match='already added'):
        p.add_parameter('k1')
    p.add_observable('bad', 'nope*S1', '1')
    with pytest.raises(ValueError, match="unknown symbol 'nope'"):
        p.free_ids
    with pytest.raises(ValueError):
        fit.Problem('<not sbml')


def test_petab(tmp_path):
    (tmp_path / 'model.xml').write_text(rn.core.antimony_to_sbml(MODEL))
    (tmp_path / 'problem.yaml').write_text(
        'format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n'
        '  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n')
    (tmp_path / 'parameters.tsv').write_text(
        'parameterId\tparameterScale\tlowerBound\tupperBound\tnominalValue\testimate\n'
        'k1\tlog10\t0.001\t1000\t1\t1\nk2\tlog10\t0.001\t1000\t1\t1\nsigma\tlin\t\t\t0.1\t0\n')
    (tmp_path / 'conditions.tsv').write_text('conditionId\tX0\nfull\t\nhalf\t5\n')
    (tmp_path / 'observables.tsv').write_text('observableId\tobservableFormula\tnoiseFormula\nS1_obs\tS1\tsigma\n')
    rows = ['observableId\tsimulationConditionId\ttime\tmeasurement']
    for cond, x0 in [('full', 10.0), ('half', 5.0)]:
        rows += [f'S1_obs\t{cond}\t{t}\t{float(v)!r}' for t, v in zip(TIMES, s1(TIMES, x0))]
    (tmp_path / 'measurements.tsv').write_text('\n'.join(rows) + '\n')
    p = fit.Problem.from_petab(tmp_path / 'problem.yaml')
    assert p.free_ids == ['k1', 'k2']
    r = p.fit(n_starts=5, seed=1)
    np.testing.assert_allclose(r.best, TRUTH[:2], atol=1e-6)
    (tmp_path / 'conditions.tsv').write_text('conditionId\tX0\nfull\t\nhalf\tnot_a_parameter\n')
    with pytest.raises(ValueError, match="'not_a_parameter' is not in the parameter table"):
        fit.Problem.from_petab(tmp_path / 'problem.yaml')


# ---------------------------------------------------------------- the short form: fit_model

SIMPLE = 'J1: $X0 -> S1; k1*X0; J2: S1 -> ; k2*S1; X0 = 10; S1 = 0; k1 = 1; k2 = 1'
T10 = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30.])
Y10 = np.array([0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6])


def test_information_criteria():
    # least squares with known sigma: -2 ln L = 2 * objective (no priors)
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=0)
    k, n = 3, 32
    assert (r.k, r.n_data) == (k, n)
    assert r.aic == pytest.approx(2 * k + 2 * r.best_value, rel=1e-12)
    assert r.bic == pytest.approx(k * np.log(n) + 2 * r.best_value, rel=1e-12)
    assert r.aicc == pytest.approx(r.aic + 2 * k * (k + 1) / (n - k - 1), rel=1e-12)
    assert 'AIC' in repr(r)
    # with a normal prior: the criteria use the likelihood alone (the prior part left out, its residual not in n)
    q = problem(noise=0.05)
    q2 = fit.Problem.from_antimony(MODEL)
    q2.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('normal', 0.8, 0.1))
    q2.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0)
    q2.add_parameter('scale', 'log', 0.1, 10, 1.0)
    q2.add_condition('full').add_condition('half', {'X0': 5})
    q2.add_observable('S1_obs', 'S1', '0.1').add_observable('S1_scaled', 'scale*S1', '0.05', transformation='log10')
    for (c, o, t, v) in q._p.measurements:
        q2.add_measurements(c, o, [t], [v])
    rq = q2.fit(n_starts=4, seed=0)
    like, prior = q2.objective_parts(rq.best)
    assert prior != 0 and like + prior == pytest.approx(rq.best_value, rel=1e-12)
    assert rq.n_data == n and rq.aic == pytest.approx(2 * k + 2 * like, rel=1e-12)
    assert rq.aic == pytest.approx(2 * k + 2 * q.objective(rq.best), rel=1e-12)   # the same problem without the prior


def test_information_criteria_timecourse():
    # sigma estimated: one more parameter, at its maximum-likelihood value
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    ssr = float(np.sum((r.problem.simulate(r.result.best) - Y10) ** 2))
    n, k = 10, 2
    want = n * np.log(ssr / n) + n * (1 + np.log(2 * np.pi)) + 2 * (k + 1)
    assert r.k == k + 1 and r.aic == pytest.approx(want, rel=1e-10)
    assert r.bic == pytest.approx(want - 2 * (k + 1) + (k + 1) * np.log(n), rel=1e-10)
    assert 'AIC' in repr(r)
    # sigma given: the problem's own likelihood, k parameters
    g = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], sigma=0.8)
    assert g.k == k and g.aic == pytest.approx(2 * k + 2 * g.result.best_value, rel=1e-12)


def test_aic_prefers_the_true_model():
    # data from the 2-parameter model; a 3-parameter model with saturable decay (k3 -> 0 gives the true model)
    # fits at least as well but should lose on AIC in most data sets
    three = 'J1: $X0 -> S1; k1*X0; J2: S1 -> ; k2*S1/(1 + k3*S1); X0 = 10; S1 = 0; k1 = 1; k2 = 1; k3 = 0.01'
    wins = 0
    for seed in range(10):
        y = s1(T10, 10.0, 0.5, 0.2) + 0.5 * np.random.default_rng(seed).standard_normal(T10.size)
        y[0] = abs(y[0])
        a2 = fit.fit_model(SIMPLE, {'time': T10, 'S1': y}, ['k1', 'k2'], sigma=0.5).aic
        a3 = fit.fit_model(three, {'time': T10, 'S1': y}, {'k1': (1e-3, 1e3), 'k2': (1e-3, 1e3), 'k3': (1e-6, 1.0)},
                                sigma=0.5).aic
        wins += a2 < a3
    assert wins >= 7, wins


def test_fit_model_priors():
    data = {'time': T10, 'S1': Y10}
    plain = fit.fit_model(SIMPLE, data, ['k1', 'k2'])
    # sigma estimated: a strong prior on k1 pulls it; sigma is estimated with the parameters (its ML value)
    r = fit.fit_model(SIMPLE, data, ['k1', 'k2'], priors={'k1': ('normal', 0.6, 0.01)})
    assert abs(r.values['k1'] - 0.6) < abs(plain.values['k1'] - 0.6) and abs(r.values['k1'] - 0.6) < 0.03
    assert r.sigma_estimated and set(r.values) == {'k1', 'k2'} and 'sigma' not in r.intervals
    sim = r.problem.simulate(r.result.best)
    assert r.sigma == pytest.approx(np.sqrt(np.mean((sim - Y10) ** 2)), rel=1e-3)   # maximum likelihood
    assert r.fisher is None and r.profile is not None and r.k == 3
    assert r.sigma_joint and 'measurement error estimated with the parameters: ' in repr(r)
    assert 'scatter of the data' not in repr(r)
    assert not plain.sigma_joint and 'measurement error estimated from the scatter of the data: ' in repr(plain)
    like, prior = r.problem.objective_parts(r.result.best)
    assert prior != 0 and r.aic == pytest.approx(2 * 3 + 2 * like, rel=1e-9)
    # sigma given: a normal prior keeps the fit least squares, with Fisher intervals including the prior
    g = fit.fit_model(SIMPLE, data, ['k1', 'k2'], sigma=0.8, priors={'k1': ('normal', 0.6, 0.01)})
    assert g.fisher is not None and g.profile is None and abs(g.values['k1'] - 0.6) < 0.03
    lo, hi = g.intervals['k1']
    assert hi - lo < 0.05    # the prior narrows it (sd 0.01)
    # a Laplace prior: not least squares, profile intervals
    h = fit.fit_model(SIMPLE, data, ['k1', 'k2'], sigma=0.8, priors={'k2': ('laplace', 0.2, 0.05)})
    assert h.fisher is None and h.profile is not None
    with pytest.raises(ValueError):
        fit.fit_model(SIMPLE, data, ['k1', 'k2'], priors={'k3': ('normal', 1, 1)})


def test_fit_model_plus_minus():
    # log10-scale parameters (the default): asymmetric intervals print as +up/-down
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    line = next(l for l in repr(r).splitlines() if l.strip().startswith('k1 ='))
    lo, hi = r.intervals['k1']
    v = r.values['k1']
    assert f'+{hi - v:.2g}/-{v - lo:.2g}' in line and '+/-' not in line
    # standard errors on the linear scale: the chain rule of the Fisher sd on log10
    assert r.stderr['k1'] == pytest.approx(v * np.log(10) * r.fisher.sd[0], rel=1e-12)
    # linear-scale parameters: symmetric intervals print as +/- the half-width
    g = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, {'k1': (0, 5, 1), 'k2': (0, 5, 1)})
    line = next(l for l in repr(g).splitlines() if l.strip().startswith('k1 ='))
    lo, hi = g.intervals['k1']
    assert f'+/- {0.5 * (hi - lo):.2g}' in line
    assert g.stderr['k1'] == pytest.approx(g.fisher.sd[0], rel=1e-12)
    # the error was estimated from the 10 points: Student's t with 10 - 2 degrees of freedom, not 1.96
    from scipy import stats
    assert g.dof == 8
    assert g.stderr['k1'] == pytest.approx(0.5 * (hi - lo) / stats.t.ppf(0.975, 8), rel=1e-5)


def test_t_multiplier_when_the_error_is_estimated():
    """An error estimated from the data: intervals and linear bands use Student's t (n - k degrees of freedom); an
    error given: the normal 1.96. The covariance is the same either way."""
    from scipy import stats
    data = {'time': T10, 'S1': Y10}
    est = fit.fit_model(SIMPLE, data, {'k1': (0, 5, 1), 'k2': (0, 5, 1)})
    giv = fit.fit_model(SIMPLE, data, {'k1': (0, 5, 1), 'k2': (0, 5, 1)}, sigma=est.sigma)
    assert est.dof == 8 and giv.dof is None
    np.testing.assert_allclose(est.fisher.cov, giv.fisher.cov, rtol=1e-6)
    t, z = stats.t.ppf(0.975, 8), stats.norm.ppf(0.975)
    for r, q in ((est, t), (giv, z)):
        lo, hi = r.intervals['k1']
        assert 0.5 * (hi - lo) == pytest.approx(q * r.fisher.sd[0], rel=1e-6)
        b = r.prediction_bands(points=11)
        np.testing.assert_allclose(b.upper - b.value, q * b.sd, rtol=1e-6, atol=1e-12)
    # the problem's own fisher: normal unless told the degrees of freedom
    th = est.result.best
    assert est.problem.fisher(th).upper[0] - th[0] == pytest.approx(z * est.fisher.sd[0], rel=1e-6)
    assert est.problem.fisher(th, dof=est.dof).upper[0] - th[0] == pytest.approx(t * est.fisher.sd[0], rel=1e-6)


def test_fit_model_x_formula():
    # y = f(x) with no state variables: Michaelis-Menten rate against substrate, read from the formula
    s = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10])
    v = 2.0 * s / (0.5 + s)
    r = fit.fit_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1', {'S': s, 'v': v}, ['Vmax', 'Km'], x='S')
    assert r.values == pytest.approx({'Vmax': 2.0, 'Km': 0.5}, rel=1e-6)
    assert r.x == 'S' and list(r.x_values) == list(s) and r.n_data == 7
    sim = np.asarray(r.simulate(points=11))
    assert sim.shape == (11, 2)
    np.testing.assert_allclose(sim[:, 1], 2.0 * sim[:, 0] / (0.5 + sim[:, 0]), rtol=1e-6)


def test_fit_model_x_steady_state():
    # dose-response: a model with state variables is read at steady state for each value of x
    model = 'J1: -> P; Vm*L/(K + L); J2: P -> ; kd*P; Vm = 1; K = 1; kd = 1; L = 1; P = 0'
    dose = np.array([0.05, 0.1, 0.3, 1, 3, 10, 30])
    p_ss = 4.0 * dose / (2.0 + dose)
    r = fit.fit_model(model, {'L': dose, 'P': p_ss}, {'Vm': (0.01, 100), 'K': (0.01, 100)}, x='L')
    assert r.values == pytest.approx({'Vm': 4.0, 'K': 2.0}, rel=1e-5)
    sim = np.asarray(r.simulate(points=5))
    np.testing.assert_allclose(sim[:, 1], 4.0 * sim[:, 0] / (2.0 + sim[:, 0]), rtol=1e-6)
    with pytest.raises(ValueError, match='not a parameter'):
        fit.fit_model(model, {'Q': dose, 'P': p_ss}, ['Vm'], x='Q')
    with pytest.raises(ValueError, match='cannot also be estimated'):
        fit.fit_model(model, {'L': dose, 'P': p_ss}, ['Vm', 'L'], x='L')


def test_fit_model_without_states():
    # lmfit-style curve fitting: a model with no state variables, only an assignment rule over time
    model = 'y := (1 - a + a*cos(k*time)) * exp(-b*time); a = 0.2; k = 3; b = 0.1'
    t = np.linspace(0, 10, 41)
    y = (1 - 0.5 + 0.5 * np.cos(4 * t)) * np.exp(-0.3 * t)
    r = fit.fit_model(model, {'time': t, 'y': y}, {'a': (0, 1, 0.2), 'k': (0, 20, 3), 'b': (0, 5, 0.1)},
                           n_starts=20)
    assert r.values == pytest.approx({'a': 0.5, 'k': 4.0, 'b': 0.3}, abs=1e-5)
    p, best = r.problem, r.result.best
    f, g = p.gradient(best)
    assert np.all(np.isfinite(g))
    assert all(p.profile(best).identifiable.values())
    assert p.bootstrap(best, n=50).n_failed < 3


def test_nominal_defaults_to_the_model():
    p = fit.Problem.from_antimony(MODEL)
    p.add_parameter('k1', 'log10', 1e-3, 1e3)
    p.add_parameter('k2', 'log10', 1e-3, 1e3)
    p.add_condition('full')
    p.add_observable('S1_obs', 'S1', '0.1')
    p.add_measurements('full', 'S1_obs', TIMES, s1(TIMES, 10.0))
    np.testing.assert_allclose(p.nominal, np.log10([0.5, 0.2]))
    assert np.isfinite(p.objective(p.nominal))
    pytest.importorskip('pandas')
    assert list(p.parameter_table()['nominalValue']) == [0.5, 0.2]


def test_priors():
    th = TRUTH.copy()
    p0 = problem(noise=0.05)
    p = fit.Problem.from_antimony(MODEL)
    p.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('normal', 0.8, 0.1))
    p.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0, prior=('parameterScaleLaplace', -0.5, 0.2))
    p.add_parameter('scale', 'log', 0.1, 10, 1.0)
    for pid in ['full', 'half']:
        p.add_condition(pid, None if pid == 'full' else {'X0': 5})
    p.add_observable('S1_obs', 'S1', '0.1')
    p.add_observable('S1_scaled', 'scale*S1', '0.05', transformation='log10')
    rng = np.random.default_rng(1)
    for cond, x0 in [('full', 10.0), ('half', 5.0)]:
        p.add_measurements(cond, 'S1_obs', TIMES, s1(TIMES, x0) + 0.05 * rng.standard_normal(TIMES.size))
        p.add_measurements(cond, 'S1_scaled', TIMES, 2.0 * s1(TIMES, x0))
    # the priors' negative log densities are added: the difference to the same problem without them
    normal = 0.5 * np.log(2 * np.pi) + np.log(0.1) + 0.5 * ((10 ** th[0] - 0.8) / 0.1) ** 2
    laplace = np.log(0.4) + abs(th[1] + 0.5) / 0.2
    assert p.objective(th) - p0.objective(th) == pytest.approx(normal + laplace, rel=1e-9)
    assert not p.least_squares  # the Laplace prior
    f, g = p.gradient(th)
    for k in range(3):
        e = np.eye(3)[k] * 1e-6
        assert g[k] == pytest.approx((p.objective(th + e) - p.objective(th - e)) / 2e-6, rel=1e-5, abs=1e-6)
    with pytest.raises(ValueError):
        fit.Problem.from_antimony(MODEL).add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('gauss', 0, 1))
    # max_nfev caps every local start, L-BFGS-B (this problem) as well as least squares
    capped = p.fit(n_starts=3, seed=0, max_nfev=4)
    assert all(1 <= n <= 4 for n in capped.nfev) and max(p.fit(n_starts=3, seed=0).nfev) > 4
    capped = problem().fit(n_starts=3, seed=0, max_nfev=4)
    assert all(1 <= n <= 4 for n in capped.nfev)


def test_fit_model_problem_carries_the_estimated_error():
    # sigma estimated: the returned problem uses s_hat, so its Fisher intervals, with the fit's degrees of freedom,
    # are the printed ones, and its objective is that of a problem built with sigma = s_hat
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    best = r.result.best
    fi = r.problem.fisher(best, r.level, dof=r.dof)
    for k, i in enumerate(fi.ids):
        assert (fi.lower_linear[k], fi.upper_linear[k]) == pytest.approx(r.intervals[i], rel=1e-12)
    np.testing.assert_allclose(r.fisher.sd, fi.sd, rtol=1e-12)
    q = fit.Problem.from_antimony(SIMPLE)
    for pid, (lo, hi) in [('k1', (1e-3, 1e3)), ('k2', (1e-3, 1e3))]:
        q.add_parameter(pid, None, lo, hi, 1.0)
    q.add_condition('data')
    q.add_observable('S1', 'S1', repr(r.sigma))
    q.add_measurements('data', 'S1', T10, Y10)
    assert r.problem.objective(best) == pytest.approx(q.objective(best), rel=1e-12)
    # the fit's objective values are on the same footing
    assert r.result.best_value == pytest.approx(r.problem.objective(best), rel=1e-9)
    assert r.result.problem is r.problem and r.sigma_estimated
    # a profile of the returned problem (which holds sigma at s_hat, as if known) gives intervals close to the
    # Fisher ones with the normal multiplier (k1, k2 nearly linear here)
    fi = r.problem.fisher(best, r.level)
    pr = r.problem.profile(best)
    for k, i in enumerate(fi.ids):
        lo, hi = pr.intervals[i]
        assert abs(lo - fi.lower[k]) < 0.3 * fi.sd[k] and abs(hi - fi.upper[k]) < 0.3 * fi.sd[k], i
    # sigma given: the problem keeps it, and nothing is rescaled
    g = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], sigma=0.5)
    assert g.sigma == 0.5 and not g.sigma_estimated
    fg = g.problem.fisher(g.result.best, g.level)
    np.testing.assert_allclose(fg.sd, g.fisher.sd, rtol=1e-12)
    assert g.result.best_value == pytest.approx(g.problem.objective(g.result.best), rel=1e-12)


def test_fit_model_error_not_estimable():
    # sigma estimated from as many points as parameters: no error estimate, so no intervals (not those of sigma = 1)
    r = fit.fit_model(SIMPLE, {'time': T10[[2, 5]], 'S1': Y10[[2, 5]]}, ['k1', 'k2'])
    assert np.isnan(r.sigma)
    assert all(np.isnan(lo) and np.isnan(hi) for lo, hi in r.intervals.values()), r.intervals
    # nor any other precision taken from sigma = 1: Fisher sd, bounds and covariance, the standard errors, the
    # standardized residuals and the bands are NaN, with their usual shapes (the fit, x and corr do not need sigma)
    f = r.fisher
    for a in (f.sd, f.lower, f.upper, f.cov):
        assert a.shape in ((2,), (2, 2)) and np.isnan(a).all(), f
    assert np.isfinite(f.x).all() and np.isnan(f.lower_linear).all() and np.isnan(f.upper_linear).all()
    assert set(r.stderr) == {'k1', 'k2'} and all(np.isnan(v) for v in r.stderr.values()), r.stderr
    assert np.isnan(r.residuals(standardized=True)['S1']).all()
    assert np.isfinite(r.residuals()['S1']).all()
    lb = r.prediction_bands(points=5)
    assert lb.value.shape == lb.sd.shape == lb.lower.shape == lb.upper.shape == (5, 1)
    assert np.isfinite(lb.value).all() and np.isnan(lb.sd).all() and np.isnan(lb.lower).all() and np.isnan(lb.upper).all()
    bb = r.prediction_bands(method='bootstrap', points=5, n_bootstrap=8)
    assert bb.lower.shape == bb.upper.shape == (5, 1) and np.isnan(bb.lower).all() and np.isnan(bb.upper).all()


def test_fit_model_error_estimable_unchanged():
    # n > k, or sigma given: the sigma-dependent quantities are finite (the n <= k case above does not touch them)
    for sigma in (None, 0.5):
        r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], sigma=sigma)
        assert np.isfinite(r.fisher.sd).all() and np.isfinite(r.fisher.cov).all()
        assert all(np.isfinite(v) for v in r.stderr.values())
        assert np.isfinite(r.residuals(standardized=True)['S1']).all()
        lb = r.prediction_bands(points=5)
        assert np.isfinite(lb.lower).all() and (lb.upper[1:] > lb.lower[1:]).all()


def test_bad_input_one_exception_class():
    # bad input raises roadrunner_nitro.RoadRunnerError from fit, profile and bootstrap alike: a ValueError (as fit
    # and bootstrap raised) and a RuntimeError (as profile raised)
    p = problem(noise=0.05)
    best = p.fit(n_starts=2, seed=1).best
    calls = [lambda: p.profile(best, level=1.5), lambda: p.bootstrap(best, n=2, level=1.5),
             lambda: p.fit(n_starts=2, x0=[1.0] * (len(best) + 1))]
    q = fit.Problem.from_antimony(MODEL)
    q.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('parameterScaleLaplace', -0.5, 0.2))
    q.add_condition('c')
    q.add_observable('o', 'S1', '0.1')
    q.add_measurements('c', 'o', TIMES, s1(TIMES, 10.0))
    calls += [lambda: q.fit(n_starts=2, method='lm'), lambda: q.profile([0.0], method='lm'),
              lambda: q.bootstrap([0.0], n=2, method='lm')]
    for c in calls:
        with pytest.raises(RoadRunnerError) as e:
            c()
        assert isinstance(e.value, ValueError) and isinstance(e.value, RuntimeError)


def test_fit_model_matches_curve_fit():
    so = pytest.importorskip('scipy.optimize')
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    f = lambda t, k1, k2: 10 * k1 / k2 * (1 - np.exp(-k2 * t))
    popt, pcov = so.curve_fit(f, T10, Y10, p0=[1, 1])
    k = np.array([r.values['k1'], r.values['k2']])
    np.testing.assert_allclose(k, popt, rtol=1e-5)
    # intervals from the error estimated from the residuals, as curve_fit's (absolute_sigma=False)
    np.testing.assert_allclose(r.fisher.sd * k * np.log(10), np.sqrt(np.diag(pcov)), rtol=1e-4)
    assert r.sigma_estimated and r.sigma == pytest.approx(np.sqrt(np.sum((f(T10, *popt) - Y10) ** 2) / 8), rel=1e-6)
    assert r.problem.scales == ['log10', 'log10']
    lo, hi = r.intervals['k1']
    assert lo < 0.5 < hi and 'interval' in repr(r)
    sim = np.asarray(r.simulate(end=30, points=31))
    np.testing.assert_allclose(sim[:, 1], f(sim[:, 0], *k), rtol=1e-5, atol=1e-6)
    # a global method first, then its 3 best points refined: the same fit
    for m in ['pso', 'de', 'shade']:
        rg = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], n_starts=3, global_method=m)
        np.testing.assert_allclose([rg.values['k1'], rg.values['k2']], popt, rtol=1e-5)
        assert rg.result.global_stage['method'] == m and len(rg.result.value) <= 3


def test_local_methods():
    # lm and nelder-mead reach the default (trf) optimum; the names; lm refuses a problem that is not least squares
    p = problem(noise=0.05)
    ref = p.fit(n_starts=6, seed=1)
    for m, tol in [('lm', 1e-6), ('levenberg-marquardt', 1e-6), ('trf', 1e-9), ('nelder-mead', 1e-4), ('nm', 1e-4)]:
        r = p.fit(n_starts=6, seed=1, method=m, max_nfev=3000)
        assert r.best_value == pytest.approx(ref.best_value, rel=tol), m
        np.testing.assert_allclose(r.best, ref.best, rtol=100 * tol, atol=100 * tol, err_msg=m)
    nm = p.fit(n_starts=2, seed=1, method='nelder-mead', max_nfev=3000)
    assert all(j == 0 for j in nm.njev)  # derivative-free
    with pytest.raises(ValueError, match='unknown method'):
        p.fit(method='simplex')
    # profiles and bootstraps take the method too
    i0 = p.free_ids[0]
    pr, pt = (p.profile(ref.best, params=[i0], method=m) for m in ('lm', 'trf'))
    assert pr.identifiable[i0] and pt.identifiable[i0]
    np.testing.assert_allclose(pr.intervals[i0], pt.intervals[i0], rtol=1e-5)
    b = p.bootstrap(ref.best, n=4, seed=1, method='nelder-mead')
    assert len(b.value) == 4
    # not least squares (a Laplace prior): lm gives trf's message, nelder-mead works
    q = fit.Problem.from_antimony(MODEL)
    q.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('parameterScaleLaplace', -0.5, 0.2))
    q.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0)
    q.add_condition('c')
    q.add_observable('o', 'S1', '0.1')
    q.add_measurements('c', 'o', TIMES, s1(TIMES, 10.0))
    assert not q.least_squares
    with pytest.raises(ValueError, match='not a least-squares problem') as e_lm:
        q.fit(n_starts=2, method='lm')
    with pytest.raises(ValueError, match='not a least-squares problem') as e_trf:
        q.fit(n_starts=2, method='trf')
    assert str(e_lm.value) == str(e_trf.value)
    l = q.fit(n_starts=4, seed=2)
    n = q.fit(n_starts=4, seed=2, method='nelder-mead', max_nfev=3000)
    assert n.best_value == pytest.approx(l.best_value, rel=1e-5)
    # fit_model and ModelFitter
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], method='lm')
    r0 = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    assert r.values['k1'] == pytest.approx(r0.values['k1'], rel=1e-5) and r.values['k2'] == pytest.approx(r0.values['k2'], rel=1e-5)


def test_ftol_gtol_reach_lbfgsb():
    # a problem that is not least squares fits with L-BFGS-B: ftol and gtol set by the caller stop it earlier,
    # unset it keeps its own defaults (the same fit, to the last bit, as before they reached it)
    q = fit.Problem.from_antimony(MODEL)
    q.add_parameter('k1', 'log10', 1e-3, 1e3, 1.0, prior=('parameterScaleLaplace', -0.5, 0.2))
    q.add_parameter('k2', 'log10', 1e-3, 1e3, 1.0)
    q.add_condition('c')
    q.add_observable('o', 'S1', '0.1')
    q.add_measurements('c', 'o', TIMES, s1(TIMES, 10.0))
    tight = q.fit(n_starts=3, seed=2)
    loose = q.fit(n_starts=3, seed=2, ftol=1e-1, gtol=1e-1)
    assert sum(loose.nfev) < sum(tight.nfev)
    again = q.fit(n_starts=3, seed=2)
    assert np.array_equal(again.value, tight.value) and np.array_equal(again.best, tight.best)
    # least squares still takes them too
    p = problem(noise=0.05)
    assert sum(p.fit(n_starts=3, seed=1, ftol=1e-1, gtol=1e-1).nfev) < sum(p.fit(n_starts=3, seed=1).nfev)


def test_threads_in_fit_model_and_model_fitter():
    # threads reaches the library: the same result, to the last bit, with one thread as with all
    a = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    b = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], threads=1)
    assert a.values == b.values and a.intervals == b.intervals
    # with priors and the error estimated, the intervals come from a profile, which takes threads too
    pa = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], priors={'k1': ('normal', 0.5, 0.2)})
    pb = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], priors={'k1': ('normal', 0.5, 0.2)}, threads=1)
    assert pa.profile is not None and pa.values == pb.values and pa.intervals == pb.intervals
    f = fit.ModelFitter()
    f.add_model(SIMPLE)
    f.add_parameter('k1', 0.001, 1000)
    f.add_parameter('k2', 0.001, 1000)
    f.add_measurements('S1', T10, Y10)
    assert f.fit(threads=2).values == f.fit().values
    with pytest.raises((ValueError, TypeError, OverflowError)):
        fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'], threads=-1)


def test_fit_model_from_a_simulation_result():
    # data straight from roadrunner: '[S1]', '[S2]' columns, two species measured
    model = 'J1: $X0 -> S1; k1*X0; J2: S1 -> S2; k2*S1; J3: S2 -> ; k3*S2; X0 = 10; k1 = 0.5; k2 = 0.3; k3 = 0.1'
    r0 = rn.RoadRunner(rn.core.antimony_to_sbml(model))
    data = r0.simulate(0, 20, 11, ['time', '[S1]', '[S2]'])
    r = fit.fit_model(model.replace('k1 = 0.5', 'k1 = 1').replace('k2 = 0.3', 'k2 = 1'), data, ['k1', 'k2'], sigma=0.1)
    assert r.values == pytest.approx({'k1': 0.5, 'k2': 0.3}, rel=1e-5)
    assert not r.sigma_estimated and r.sigma == 0.1
    # bounds given; a parameter that is 0 in the model needs them
    r = fit.fit_model(model, data, {'k1': (0.01, 10), 'k3': (0.001, 1)})
    assert r.values == pytest.approx({'k1': 0.5, 'k3': 0.1}, rel=1e-5)
    with pytest.raises(ValueError, match='give one'):
        fit.fit_model(model.replace('k3 = 0.1', 'k3 = 0'), data, ['k3'])
    with pytest.raises(ValueError, match='not in the model'):
        fit.fit_model(model, data, ['nope'])
    with pytest.raises(ValueError, match='no time column'):
        fit.fit_model(model, {'S1': [1, 2]}, ['k1'])


def test_add_parameter_picks_the_scale():
    p = fit.Problem.from_antimony(SIMPLE)
    p.add_parameter('k1', lower=0.001, upper=100)    # a wide positive range: log10
    p.add_parameter('k2', lower=0.1, upper=0.5)      # narrow: lin
    p.add_condition('c')
    p.add_observable('o', 'S1', '1')
    p.add_measurements('c', 'o', T10, Y10)
    assert p.scales == ['log10', 'lin']


THREE = 'J1: $X0 -> S1; k1*X0; J2: S1 -> S2; k2*S1; J3: S2 -> ; k3*S2; X0 = 10; S1 = 0; S2 = 0; k1 = 1; k2 = 1; k3 = 1'


def test_model_fitter_matches_fit_model():
    f = fit.ModelFitter()
    f.add_model(SIMPLE)
    f.add_parameter('k1', 0.001, 1000)
    f.add_parameter('k2', 0.001, 1000)
    f.add_measurements('S1', T10, Y10)
    r = f.fit()
    g = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, {'k1': (0.001, 1000), 'k2': (0.001, 1000)})
    assert r.values == g.values and r.intervals == g.intervals and r.aic == g.aic
    assert 'ModelFitter' in repr(f)


def test_model_fitter_tables(tmp_path):
    # the same data three ways: add_measurements, a CSV file (with an empty cell), pandas, simulate(), array + names
    t = np.array([0, 3, 6, 9, 12])
    s1 = np.array([0.0, 9.8, 14.1, 15.6, 16.0])
    s2 = np.array([0.0, 3.9, 12.9, np.nan, 27.9])

    def fitter():
        f = fit.ModelFitter().add_model(THREE)
        for k in ('k1', 'k2', 'k3'):
            f.add_parameter(k, 0.001, 10)
        return f
    ref = fitter().add_measurements('S1', t, s1).add_measurements('S2', t[~np.isnan(s2)], s2[~np.isnan(s2)]).fit(seed=1)
    csv = tmp_path / 'experiment.csv'
    csv.write_text('time,S1,S2\n' + '\n'.join(f'{a},{b},{"" if np.isnan(c) else c}' for a, b, c in zip(t, s1, s2)) + '\n')
    assert fitter().load_data(str(csv)).fit(seed=1).values == ref.values
    a = np.column_stack([t, s1, s2])
    assert fitter().load_data(a, names=['time', 'S1', 'S2']).fit(seed=1).values == ref.values
    pd = pytest.importorskip('pandas')
    assert fitter().load_data(pd.DataFrame({'time': t, 'S1': s1, 'S2': s2})).fit(seed=1).values == ref.values
    # a simulate() result, and quantities measured at different times
    r0 = rn.RoadRunner(rn.antimony_to_sbml(THREE.replace('k1 = 1', 'k1 = 0.5').replace('k2 = 1', 'k2 = 0.3')
                                           .replace('k3 = 1', 'k3 = 0.1')))
    sim = r0.simulate(0, 30, 11, ['time', '[S1]', '[S2]'])
    v = fitter().load_data(sim).set_error(0.1).fit(seed=1).values
    assert v == pytest.approx({'k1': 0.5, 'k2': 0.3, 'k3': 0.1}, rel=1e-4)
    f = fitter().add_measurements('S1', sim[::2, 0], sim[::2, 1]).add_measurements('S2', sim[1::2, 0], sim[1::2, 2])
    assert f.set_error(0.1).fit(seed=1).values == pytest.approx({'k1': 0.5, 'k2': 0.3, 'k3': 0.1}, rel=1e-4)


def test_model_fitter_variable_error_prior():
    s = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    v = [2.0 * x / (0.5 + x) for x in s]
    f = fit.ModelFitter().add_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1')
    f.add_parameter('Vmax', 0.01, 100).add_parameter('Km', 0.01, 100)
    f.set_variable('S').add_measurements('v', s, v)
    r = f.fit()
    assert r.values == pytest.approx({'Vmax': 2.0, 'Km': 0.5}, rel=1e-6) and r.x == 'S'
    f.set_error(0.05).add_prior('Km', 'normal', 0.5, 0.1)
    r = f.fit()
    assert r.sigma == 0.05 and r.values['Km'] == pytest.approx(0.5, rel=1e-6)


def test_model_fitter_errors(tmp_path):
    f = fit.ModelFitter()
    with pytest.raises(ValueError, match='add the model first'):
        f.add_parameter('k1', 0, 1)
    f.add_model(SIMPLE)
    with pytest.raises(ValueError, match="'k_1' is not a parameter"):
        f.add_parameter('k_1', 0, 1)
    with pytest.raises(ValueError, match='both lower and upper'):
        f.add_parameter('k1', 0.1)
    with pytest.raises(ValueError, match="'S_1' is not a species"):
        f.add_measurements('S_1', [0, 1], [0, 1])
    with pytest.raises(ValueError, match='2 x values and 3 y values'):
        f.add_measurements('S1', [0, 1], [0, 1, 2])
    with pytest.raises(ValueError, match='add_parameter first'):
        f.add_prior('k1', 'normal', 0.5, 0.1)
    f.add_parameter('k1', 0.001, 1000)
    with pytest.raises(ValueError, match='unknown type'):
        f.add_prior('k1', 'gauss', 0.5, 0.1)
    with pytest.raises(ValueError, match='no measurements'):
        f.fit()
    bad = tmp_path / 'bad.csv'
    bad.write_text('time,S1,Sx\n0,0,0\n1,1,1\n')
    with pytest.raises(ValueError, match="'Sx' is not a species"):
        f.load_data(str(bad))


def test_residual_table():
    pytest.importorskip('pandas')
    p = problem(noise=0.05)
    th = TRUTH + 0.01
    df = p.residual_table(th)
    assert list(df.columns[-4:]) == ['simulation', 'sigma', 'residual', 'standardized_residual']
    np.testing.assert_array_equal(df['simulation'], p.simulate(th))
    np.testing.assert_array_equal(df['residual'], df['measurement'] - df['simulation'])
    # standardized: the least-squares residuals with the opposite sign (data minus model), on the log10 scale for
    # the transformed observable
    np.testing.assert_allclose(df['standardized_residual'], -p.residuals(th), rtol=1e-12, atol=1e-14)
    lg = df['observableId'] == 'S1_scaled'
    np.testing.assert_allclose(df['standardized_residual'][lg],
                               (np.log10(df['measurement'][lg]) - np.log10(df['simulation'][lg])) / 0.05, rtol=1e-12)


def test_fit_model_residuals_and_plots():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    y = Y10.copy()
    y[3] = np.nan
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': y}, ['k1', 'k2'])
    res, z = r.residuals()['S1'], r.residuals(standardized=True)['S1']
    assert res.shape == y.shape and np.isnan(res[3]) and np.isnan(z[3])
    ok = ~np.isnan(y)
    sim = np.asarray(r.simulate())
    # data minus fit, against the fitted curve at the data times
    np.testing.assert_allclose(res[ok], y[ok] - np.interp(T10[ok], sim[:, 0], sim[:, 1]), atol=1e-3 * np.nanmax(np.abs(y)))
    np.testing.assert_allclose(z[ok], res[ok] / r.sigma, rtol=1e-12)
    # sigma estimated as sqrt(SSR / (n - k)): the standardized residuals' sum of squares is n - k
    assert np.sum(z[ok] ** 2) == pytest.approx(ok.sum() - 2, rel=1e-9)
    for kind in ('x', 'fitted', 'qq'):
        ax = r.plot_residuals(kind=kind)
        assert len(ax.lines) >= 2
    with pytest.raises(ValueError, match='kind'):
        r.plot_residuals(kind='bogus')
    ax = problem(noise=0.05).plot_residuals(TRUTH, kind='time')
    assert len(ax.get_legend().get_texts()) == 2


def test_prediction_bands_fit_model():
    # the first fit of the manual: linearized and bootstrap bands of S1 agree, the band holds the fitted curve
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    bl = r.prediction_bands()
    assert bl.method == 'linear' and bl.value.shape == (201, 1) and bl.outputs == ['S1']
    sim = np.asarray(r.simulate())
    np.testing.assert_allclose(bl.value[:, 0], sim[:, 1], rtol=1e-4, atol=1e-6)
    assert bl.upper[0, 0] - bl.lower[0, 0] < 1e-9  # S1(0) = 0 whatever the parameters
    assert np.all(bl.lower[1:, 0] < bl.value[1:, 0]) and np.all(bl.value[1:, 0] < bl.upper[1:, 0])
    bb = r.prediction_bands(method='bootstrap', n_bootstrap=400)
    assert bb.method == 'ensemble' and bb.n_members == 400 and r.bootstrap_result is not None
    w_lin, w_boot = (bl.upper - bl.lower)[1:, 0], (bb.upper - bb.lower)[1:, 0]
    assert np.all(np.abs(w_boot / w_lin - 1) < 0.2), np.max(np.abs(w_boot / w_lin - 1))
    np.testing.assert_allclose(bb.value[1:, 0], bl.value[1:, 0], atol=0.1 * np.max(w_lin))
    v, lo, hi = bl['S1']
    assert v is not None and lo.shape == (201,)
    # the cached bootstrap is reused for the same arguments only: another seed makes a new one
    b1 = r.prediction_bands(method='bootstrap', n_bootstrap=20, seed=1)
    cached = r.bootstrap_result
    assert r.prediction_bands(method='bootstrap', n_bootstrap=20, seed=1).upper.tolist() == b1.upper.tolist()
    assert r.bootstrap_result is cached
    b2 = r.prediction_bands(method='bootstrap', n_bootstrap=20, seed=2)
    assert r.bootstrap_result is not cached and not np.array_equal(b1.upper, b2.upper)
    with pytest.raises(ValueError, match='method'):
        r.prediction_bands(method='bogus')
    # against another variable (a formula model): bands over x
    s = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10])
    v = 2.0 * s / (0.5 + s) * (1 + 0.03 * np.sin(7 * s))
    rx = fit.fit_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1', {'S': s, 'v': v}, ['Vmax', 'Km'], x='S')
    bx = rx.prediction_bands(points=21)
    assert bx.xlabel == 'S' and bx.x[0] == pytest.approx(0.1) and bx.x[-1] == pytest.approx(10)
    vm, km = rx.values['Vmax'], rx.values['Km']
    np.testing.assert_allclose(bx.value[:, 0], vm * bx.x / (km + bx.x), rtol=1e-8)
    assert np.all(bx.upper[:, 0] > bx.lower[:, 0])


def test_prediction_bands_problem():
    pytest.importorskip('pandas')
    p = problem(noise=0.05)
    r = p.fit(n_starts=4, seed=1)
    th = r.best
    times = [0.5, 3.0, 9.0, np.inf]
    b = p.prediction_bands(th, ['S1_obs', 'S1 * 2'], times, 'half')
    assert b.value.shape == (4, 2)
    np.testing.assert_allclose(b.value[:, 1], 2 * b.value[:, 0], rtol=1e-8)
    k1, k2 = 10 ** th[0], 10 ** th[1]
    np.testing.assert_allclose(b.value[:3, 0], s1(np.array(times[:3]), 5.0, k1, k2), rtol=1e-6)
    assert b.value[3, 0] == pytest.approx(k1 * 5.0 / k2, rel=1e-6)  # steady state
    # the default covariance is the Fisher covariance; an explicit one gives the same bands
    b2 = p.prediction_bands(th, ['S1_obs', 'S1 * 2'], times, 'half', cov=p.fisher(th).cov)
    np.testing.assert_allclose(b2.upper, b.upper, rtol=1e-12)
    # an ensemble of parameter vectors, or a bootstrap
    e = p.prediction_bands(th, 'S1_obs', times, 'full', method='ensemble', ensemble=np.tile(th, (3, 1)))
    np.testing.assert_allclose(e.lower, e.upper, rtol=1e-12)
    bs = p.bootstrap(th, n=200, seed=2)
    e2 = p.prediction_bands(th, 'S1_obs', times, 'full', method='ensemble', ensemble=bs)
    assert e2.n_members == sum(bs.converged) and np.all(e2.upper >= e2.lower)
    with pytest.raises(ValueError, match='ensemble'):
        p.prediction_bands(th, 'S1_obs', times, 'full', method='ensemble')
    with pytest.raises(ValueError):
        p.prediction_bands(th, 'S1_obs', times, 'no_such_condition')


def test_prediction_band_plot():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    r = fit.fit_model(SIMPLE, {'time': T10, 'S1': Y10}, ['k1', 'k2'])
    ax = r.plot(bands='linear')
    assert len(ax.collections) == 1  # the shaded band
    ax = r.prediction_bands().plot()
    assert len(ax.collections) == 1 and len(ax.lines) == 1
