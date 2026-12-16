"""Posterior sampling (fit.Problem.sample, ModelFit.sample, SampleResult): a closed-form posterior, agreement with
the fit's intervals on a nearly linear problem, the measurement error sampled when estimated and fixed when given,
continuing a run, JSON, cancelling, plots. The sampler's own gates (several modes, diagnostics, reproducibility,
coverage) are Rust tests in src/fit/sample.rs."""
import warnings

import antimony
import numpy as np
import pytest

from roadrunner_nitro import fit

warnings.filterwarnings('ignore')

FRONT = 'J1: $X0 -> S1; k1*X0; J2: S1 -> ; k2*S1; X0 = 10; S1 = 0; k1 = 1; k2 = 1'
T = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30.])
S1 = np.array([0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6])


def sbml(ant):
    antimony.clearPreviousLoads()
    assert antimony.loadAntimonyString(ant) >= 0
    return antimony.getSBMLString(antimony.getMainModuleName())


def linear_problem(sig=0.5):
    """y = a + b t with normal priors a ~ N(1, 2), b ~ N(0, 1): a Gaussian posterior, known in closed form."""
    t = np.arange(6.0)
    y = 0.7 + 0.4 * t + 0.3 * np.sin(1.3 * t + 0.5)
    q = fit.Problem(sbml('a = 1; b = 0'))
    q.add_parameter('a', 'lin', -50, 50, 1.0, prior=('normal', 1.0, 2.0))
    q.add_parameter('b', 'lin', -50, 50, 0.0, prior=('normal', 0.0, 1.0))
    q.add_condition('c')
    q.add_observable('y', 'a + b*time', repr(sig))
    q.add_measurements('c', 'y', t, y)
    X = np.column_stack([np.ones_like(t), t])
    prec = np.diag([1 / 4, 1.0]) + X.T @ X / sig ** 2
    cov = np.linalg.inv(prec)
    mean = cov @ (np.array([1 / 4, 0.0]) + X.T @ y / sig ** 2)
    return q, mean, cov


def test_closed_form_posterior():
    q, mean, cov = linear_problem()
    s = q.sample(n=20000, chains=4, start=[[0, 0], [2, 1]], temperatures=1, seed=2)
    assert not s.flagged
    sd = np.sqrt(np.diag(cov))
    for k in range(2):  # within 4 Monte Carlo standard errors
        assert abs(s.mean[k] - mean[k]) < 4 * sd[k] / np.sqrt(s.ess_bulk[k]), (k, s.mean[k], mean[k])
    np.testing.assert_allclose(s.sd, sd, rtol=0.05)
    assert np.corrcoef(s.samples.T)[0, 1] == pytest.approx(cov[0, 1] / sd.prod(), abs=0.03)
    np.testing.assert_allclose(s.lower, mean - 1.96 * sd, atol=0.1 * sd.max())


def test_fit_model_sample_agrees_with_the_fit_and_samples_sigma():
    r = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'])
    s = r.sample(n=8000, seed=1)
    assert s.ids == ['k1', 'k2', 'sigma'] and not s.flagged
    # a nearly linear problem: the credible intervals are the fit's (Student's t) intervals to a few per cent of the width
    for i in ('k1', 'k2'):
        lo, hi = r.intervals[i]
        clo, chi = s.intervals_linear[i]
        assert abs(clo - lo) < 0.06 * (hi - lo) and abs(chi - hi) < 0.06 * (hi - lo), (i, (lo, hi), (clo, chi))
    assert s.median_linear[2] == pytest.approx(r.sigma, rel=0.15)
    # with the error given it stays fixed
    g = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'], sigma=0.8).sample(n=2000, seed=1)
    assert g.ids == ['k1', 'k2']


def test_continue_equals_one_longer_run():
    q, _, _ = linear_problem()
    one = q.sample(n=600, chains=2, start=[[0, 0]], temperatures=3, seed=5, burn_in=100)
    a = q.sample(n=300, chains=2, start=[[0, 0]], temperatures=3, seed=5, burn_in=100)
    b = a.continue_(300)
    assert b.iterations == 600
    np.testing.assert_array_equal(b.draws, one.draws)
    np.testing.assert_array_equal(b.median, one.median)


def test_json_cancel_and_default_start(tmp_path):
    q, _, _ = linear_problem()
    s = q.sample(n=2000, chains=2, seed=3)  # start=None: fitted first
    back = fit.SampleResult.from_json(s.to_json(str(tmp_path / 's.json')))
    np.testing.assert_array_equal(back.draws, s.draws)
    assert back.ids == s.ids and back.burn_in == s.burn_in
    with pytest.raises(ValueError, match='continues'):
        back.continue_(10)
    seen = []
    c = q.sample(n=5000, chains=2, start=[[0, 0]], seed=3, callback=lambda done, total, acc: seen.append(done) or done >= 1000)
    assert c.cancelled and c.iterations == 1000 and seen[-1] == 1000


def test_plots():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    r = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'])
    s = r.sample(n=1000, chains=2, seed=1)
    s.plot_trace()
    s.plot_marginals(compare=r.fisher)
    s.plot_corner()
    assert 'credible intervals' in repr(s)
    plt.close('all')


def test_laplace_closed_form_and_fit_model():
    q, mean, cov = linear_problem()
    lap = q.laplace()  # fits first
    np.testing.assert_allclose(lap.x, mean, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(lap.cov, cov, rtol=1e-5)
    assert lap.positive_definite and not lap.poorly_determined
    np.testing.assert_allclose(lap.lower, mean - 1.959964 * np.sqrt(np.diag(cov)), rtol=1e-5)
    draws = lap.samples(20000, seed=1)
    np.testing.assert_allclose(np.cov(draws.T), cov, rtol=0.05)
    r = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'])
    lr = r.laplace()
    assert lr.ids == ['k1', 'k2', 'sigma']
    # near the fit's intervals (which use Student's t and sigma fixed, hence not equal)
    for i in ('k1', 'k2'):
        lo, hi = r.intervals[i]
        llo, lhi = lr.intervals_linear[i]
        assert abs(llo - lo) < 0.25 * (hi - lo) and abs(lhi - hi) < 0.25 * (hi - lo)


def test_sample_warns_about_poorly_determined_parameters():
    q = fit.Problem(sbml('a = 1; b = 2'))
    q.add_parameter('a', 'lin', 0.1, 10, 1.0)
    q.add_parameter('b', 'lin', 0.1, 10, 2.0)
    q.add_condition('c')
    q.add_observable('y', 'a*b*time', '0.1')
    q.add_measurements('c', 'y', [1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    with pytest.warns(UserWarning, match='poorly determined'):
        s = q.sample(n=500, chains=2, start=[[1.0, 2.0]], seed=1)
    assert s.poorly_determined == ['a', 'b'] and 'poorly determined' in repr(s)


def test_nuts_closed_form_and_continue():
    q, mean, cov = linear_problem()
    s = q.sample(n=3000, chains=4, start=[[0, 0], [2, 1]], method='nuts', warmup=500, seed=2)
    assert s.method == 'nuts' and not s.flagged and sum(s.divergences) == 0
    assert min(s.step_size) > 0 and all(1 <= d <= 10 for d in s.mean_tree_depth)
    sd = np.sqrt(np.diag(cov))
    for k in range(2):
        assert abs(s.mean[k] - mean[k]) < 4 * sd[k] / np.sqrt(s.ess_bulk[k]), (k, s.mean[k], mean[k])
    np.testing.assert_allclose(s.sd, sd, rtol=0.07)
    assert 'divergences' in repr(s)
    # continuing a NUTS run equals one longer run
    one = q.sample(n=600, chains=2, start=[[0, 0]], method='nuts', warmup=200, seed=5, burn_in=0)
    a = q.sample(n=300, chains=2, start=[[0, 0]], method='nuts', warmup=200, seed=5, burn_in=0)
    np.testing.assert_array_equal(a.continue_(300).draws, one.draws)


def test_modelfitter_sample_step():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = fit.ModelFitter().add_model(FRONT)
    f.add_parameter('k1', 0.001, 1000)
    f.add_parameter('k2', 0.001, 1000)
    f.add_measurements('S1', T, S1)
    with pytest.raises(ValueError, match='fit first'):
        f.sample()
    r = f.fit()
    with pytest.raises(ValueError, match='sample first'):
        f.plot_posterior()
    with pytest.raises(ValueError, match='sample first'):
        f.plot_posterior_bands()
    s = f.sample(n=6000, seed=1)  # plain adaptive Metropolis (the default): 2000 left sigma's R-hat at 1.011
    assert s.ids == ['k1', 'k2', 'sigma'] and not s.flagged
    assert s.median_linear[0] == pytest.approx(r.values['k1'], rel=0.05)
    f.plot_posterior()
    f.plot_posterior(corner=True)
    f.plot_posterior_bands(draws=200)
    f.plot_posterior_bands(noise=True, draws=200)
    plt.close('all')
    f.set_error(0.8)  # the problem changed: the last fit is not its fit
    with pytest.raises(ValueError, match='fit again'):
        f.sample()
    f.fit()
    assert f.sample(n=500, seed=1).ids == ['k1', 'k2']


def test_posterior_bands_closed_form():
    # y = a + b t, Gaussian posterior: at time t the output is N(x'm, x'C x), x = (1, t); a new measurement adds
    # the noise, N(x'm, x'C x + sigma^2)
    sig = 0.5
    q, mean, cov = linear_problem(sig)
    s = q.sample(n=20000, chains=4, start=[[0, 0], [2, 1]], temperatures=1, seed=2)
    times = np.array([0.0, 2.5, 8.0])
    b = s.prediction_bands('y', times, 'c', draws=8000)
    pp = s.prediction_bands('y', times, 'c', draws=8000, noise=True, seed=4)
    assert b.method == 'posterior' and not b.noise and pp.noise and b.n_members == 8000 and b.n_failed == 0
    assert 'posterior draws' in repr(b) and 'noise included' in repr(pp)
    for k, t in enumerate(times):
        x = np.array([1.0, t])
        m, sd = x @ mean, np.sqrt(x @ cov @ x)
        sdp = np.sqrt(sd ** 2 + sig ** 2)
        assert b.value[k, 0] == pytest.approx(m, abs=0.05 * sd)
        assert b.lower[k, 0] == pytest.approx(m - 1.96 * sd, abs=0.1 * sd)
        assert b.upper[k, 0] == pytest.approx(m + 1.96 * sd, abs=0.1 * sd)
        assert pp.lower[k, 0] == pytest.approx(m - 1.96 * sdp, abs=0.1 * sdp)
        assert pp.upper[k, 0] == pytest.approx(m + 1.96 * sdp, abs=0.1 * sdp)
    # the same seed gives the same band; Problem.prediction_bands takes the result or an array of draws
    np.testing.assert_array_equal(s.prediction_bands('y', times, 'c', draws=8000, noise=True, seed=4).upper, pp.upper)
    a = q.prediction_bands(None, 'y', times, 'c', method='posterior', ensemble=s.samples[:500])
    assert a.n_members == 500
    # errors: noise on a linear band, noise on a formula output, a bootstrap as posterior draws
    with pytest.raises(ValueError, match='ensemble methods'):
        q.prediction_bands(mean, 'y', times, 'c', noise=True, cov=cov)
    with pytest.raises(ValueError, match='formula'):
        s.prediction_bands('a + b*time', times, 'c', draws=100, noise=True)
    assert s.prediction_bands('a + b*time', times, 'c', draws=100).value.shape == (3, 1)


def test_fit_model_posterior_bands():
    r = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'])
    s = r.sample(n=8000, seed=1)  # the error is estimated: sampled as a third parameter
    b = r.prediction_bands('posterior', sample=s, draws=1000)
    assert b.method == 'posterior' and b.n_members == 1000 and r.sample_result is None  # a given sample is not kept
    lin = r.prediction_bands('linear')
    # a nearly linear problem: the credible band is the linear (Student's t) band, to a fraction of its width
    w, wl = b.upper - b.lower, lin.upper - lin.lower
    inner = slice(20, None)  # (at t = 0 both are 0 wide)
    assert np.all(np.abs(w[inner] - wl[inner]) < 0.2 * wl[inner])
    # the posterior predictive band holds about 95% of the data (here every point of 10)
    pp = r.prediction_bands('posterior', sample=s, draws=1000, noise=True)
    lo, hi = np.interp(T, pp.x, pp.lower[:, 0]), np.interp(T, pp.x, pp.upper[:, 0])
    assert np.mean((lo <= S1) & (S1 <= hi)) >= 0.9
    assert np.all(pp.upper - pp.lower >= w - 1e-12)
    # a sample read back from a file: the sampled problem is rebuilt from the fit
    back = fit.SampleResult.from_json(s.to_json())
    np.testing.assert_allclose(r.prediction_bands('posterior', sample=back, draws=1000).upper, b.upper)
    with pytest.raises(ValueError, match='loaded from a file'):
        back.prediction_bands('S1', T, 'data')
    # this fit's sample is of another problem than r.problem (the error is a parameter there)
    with pytest.raises(ValueError, match='another problem'):
        r.problem.prediction_bands(r.result.best, 'S1', T, 'data', method='posterior', ensemble=s)
    with pytest.raises(ValueError, match='ensemble methods'):
        r.prediction_bands('linear', noise=True)
    # with the error given, bootstrap bands can take the noise too
    g = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'], sigma=0.8)
    gb, gn = g.prediction_bands('bootstrap', n_bootstrap=200), g.prediction_bands('bootstrap', n_bootstrap=200, noise=True)
    assert gn.noise and np.all(gn.upper[inner] > gb.upper[inner])


def test_fit_model_plot_posterior_bands():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    r = fit.fit_model(FRONT, {'time': T, 'S1': S1}, ['k1', 'k2'])
    r.sample_result = r.sample(n=1000, chains=2, seed=1)  # used by method 'posterior' when no sample is given
    r.plot(bands='posterior')
    r.plot(bands='posterior', noise=True)
    plt.close('all')


def test_max_draws_bounds_memory_across_continuations():
    # as benchmarks/compare_methods.py runs a long sample: growing continuations of one run; the kept draws stay
    # within max_draws however long it goes, thin grows, and the posterior is still the closed-form one
    q, mean, cov = linear_problem()
    sd = np.sqrt(np.diag(cov))
    s = q.sample(n=10000, chains=4, start=[list(mean)], seed=4, max_draws=2000)
    while s.iterations < 160000:
        s = s.continue_(max(10000, s.iterations // 2))
        assert s.draws.shape[1] <= 2000
    assert s.thin >= 64 and s.draws.shape[1] == -(-s.iterations // s.thin)
    np.testing.assert_allclose(s.mean, mean, atol=0.1 * sd.max())
    np.testing.assert_allclose(s.sd, sd, rtol=0.1)
    # max_draws 0: every draw kept
    assert q.sample(n=3000, chains=2, start=[list(mean)], seed=4, max_draws=0).draws.shape[1] == 3000
