"""Make the figures and printouts of the manual's chapter on Bayesian sampling (chapters/sampling.tex).

    python docs/manual/figures/make_sampling_figures.py [path/to/Boehm_JProteomeRes2014/problem.yaml]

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
    t = time.time()
    s2 = result.sample(method='nuts')
    print(f'[{time.time() - t:.1f} s]')
    print(s2)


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


if __name__ == '__main__':
    first()
    if len(sys.argv) > 1:
        boehm(sys.argv[1])
    else:
        print('Boehm skipped: give the path of its problem.yaml')
