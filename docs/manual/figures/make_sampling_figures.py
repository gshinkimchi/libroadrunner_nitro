"""Make the figures and printouts of the manual's chapter on Bayesian sampling (chapters/sampling.tex).

    python docs/manual/figures/make_sampling_figures.py [path/to/Boehm_JProteomeRes2014/problem.yaml]
    python docs/manual/figures/make_sampling_figures.py --pypesto path/to/sample_vs_pypesto/results.json

Kept apart from make_figures.py because the Boehm runs take minutes. Writes the PDFs beside this script and prints
every output quoted in the chapter, with timings (10 threads). Without the Boehm path only the first example runs.
"""
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from roadrunner_nitro import fit

HERE = os.path.dirname(os.path.abspath(__file__))

FIRST_MODEL = """
    J1: $X0 -> S1; k1*X0
    J2: S1 -> ;    k2*S1
    X0 = 10; S1 = 0; k1 = 1; k2 = 1
"""
FIRST_DATA = {'time': [0, 2, 4, 6, 8, 10, 15, 20, 25, 30],
              'S1':   [0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6]}


def save(name, size):
    fig = plt.gcf()
    fig.set_size_inches(*size)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name + '.pdf'))
    plt.close('all')
    print('wrote', name + '.pdf')


def first():
    """The first example: the fit of section 4.1, sampled."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    print(result.fisher)
    print(result.laplace())
    t = time.time()
    s = result.sample()
    print(f'[{time.time() - t:.1f} s]')
    print(s)
    s.plot_marginals(compare=result.fisher)
    save('sample_first', (8, 2.8))
    s.plot_corner()
    save('sample_corner', (5, 5))
    bands(result, s)
    t = time.time()
    s2 = result.sample(method='nuts')
    print(f'[{time.time() - t:.1f} s]')
    print(s2)


def bands(result, s):
    """Bands of the fitted curve from the posterior: the credible band beside the linear band, and the posterior
    predictive band over the data (section 8.5)."""
    t = time.time()
    b = result.prediction_bands('posterior', sample=s)
    print(f'[credible band, 1000 draws: {time.time() - t:.2f} s]')
    print(b)
    pp = result.prediction_bands('posterior', sample=s, noise=True, draws=4000)
    print(pp)
    lin = result.prediction_bands('linear')
    i = 100  # time 15
    for name, x in (('linear', lin), ('posterior', b), ('predictive', pp)):
        print(f'{name:10s} t = {x.x[i]:g}: {x.lower[i, 0]:.3f} {x.value[i, 0]:.3f} {x.upper[i, 0]:.3f}')
    data_t = np.asarray(FIRST_DATA['time'], dtype=float)
    data_y = np.asarray(FIRST_DATA['S1'])
    lo, hi = np.interp(data_t, pp.x, pp.lower[:, 0]), np.interp(data_t, pp.x, pp.upper[:, 0])
    inside = (lo <= data_y) & (data_y <= hi)
    print(f'{inside.sum()} of {len(data_y)} data points inside the posterior predictive band')
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True)
    a1.fill_between(lin.x, lin.lower[:, 0], lin.upper[:, 0], color='0.6', alpha=0.5, lw=0, label='linear band')
    a1.plot(b.x, b.lower[:, 0], 'C0-', lw=1.2, label='posterior credible band')
    a1.plot(b.x, b.upper[:, 0], 'C0-', lw=1.2)
    a1.plot(data_t, data_y, 'ko', ms=4, label='data')
    a1.set_xlabel('time')
    a1.set_ylabel('S1')
    a1.legend(loc='lower right', fontsize=8)
    a1.set_title('the curve', fontsize=10)
    a2.fill_between(pp.x, pp.lower[:, 0], pp.upper[:, 0], color='C1', alpha=0.25, lw=0, label='posterior predictive band')
    a2.fill_between(b.x, b.lower[:, 0], b.upper[:, 0], color='C0', alpha=0.5, lw=0, label='credible band')
    a2.plot(data_t, data_y, 'ko', ms=4, label='data')
    a2.set_xlabel('time')
    a2.legend(loc='lower right', fontsize=8)
    a2.set_title('new measurements', fontsize=10)
    save('sample_bands', (9, 3.4))


def boehm(path):
    """A larger problem: Boehm et al. (2014), sampled two ways, against its profiles."""
    p = fit.Problem.from_petab(path)
    t = time.time()
    r = p.fit(n_starts=50, seed=1)
    print(f'fit: {time.time() - t:.0f} s, best {r.value[0]:.6f}')
    lap = p.laplace(r)
    print(lap)
    pr = p.profile(r.best)
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        s = p.sample(n=100000, start=r, seed=1)
        for x in w:
            print('warning:', x.message)
    print(f'[metropolis 100 000: {time.time() - t:.0f} s]')
    print(s)
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        u = p.sample(method='nuts', start=r, seed=1)
    print(f'[nuts 1000 + 1000: {time.time() - t:.0f} s]')
    print(u)
    s.plot_marginals(compare=pr)
    save('sample_boehm', (10, 8))
    s.plot_trace(['k_imp_homo', 'k_phos'])
    save('sample_trace', (7, 3.6))


def pypesto(path):
    """Boehm: the marginals of roadrunner_nitro's sampler and pyPESTO's adaptive parallel tempering on the same
    objective, from the results of benchmarks/sample_vs_pypesto.py (2000 saved draws of each)."""
    import json
    d = json.load(open(path))
    a, b = np.asarray(d['draws']['ours']), np.asarray(d['draws']['pypesto'])
    ids = d['ids']
    fig, axes = plt.subplots(3, 3)
    for k, ax in enumerate(axes.ravel()):
        lo, hi = np.quantile(np.concatenate([a[:, k], b[:, k]]), [0.001, 0.999])  # a few far draws would squeeze the axis
        bins = np.linspace(lo, hi, 40)
        ax.hist(a[:, k], bins=bins, density=True, color='C0', alpha=0.5, label='roadrunner_nitro')
        ax.hist(b[:, k], bins=bins, density=True, histtype='step', color='C3', lw=1.3, label='pyPESTO')
        ax.set_xlabel(f'{ids[k]} (log10)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7)
    for r in d['params']:
        print(f"{r['id']:22s} mean {r['mean'][0]:8.4f} {r['mean'][1]:8.4f}  sd {r['sd'][0]:.4f} {r['sd'][1]:.4f}  "
              f"ESS {r['ess'][0]:.0f} {r['ess'][1]:.0f}  max|z| {r['max_abs_z']:.2f}  KS {r['ks']:.3f}")
    print('passed' if d['passed'] else 'FAILED', d['max_abs_z'])
    save('sample_pypesto', (9, 7))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--pypesto':
        pypesto(sys.argv[2])
        sys.exit()
    first()
    if len(sys.argv) > 1:
        boehm(sys.argv[1])
    else:
        print('Boehm skipped: give the path of its problem.yaml')
