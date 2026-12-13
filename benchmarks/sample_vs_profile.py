"""Stage 5 gate (spec "Validation gates", agreement): credible intervals from fit.Problem.sample against profile-
likelihood intervals on PEtab benchmark problems. Where the posterior is close to Gaussian (and the priors are
uniform on the parameters' scales, as in these problems) the two agree; a parameter whose profile is open (not
identifiable) or reaches a bound has no finite profile interval to compare.

    python benchmarks/sample_vs_profile.py OUT.json [problem ...]   (default Boehm_JProteomeRes2014 Fujita_SciSignal2010)

The PEtab collection (Benchmark-Models-PEtab) is found as in benchmarks/verify: PETAB_COLLECTION, else
../Benchmark-Models-PEtab/problems next to the repository. Per problem: a multistart fit (FIT_STARTS, default 50 starts), profiles at its
optimum (95%), and sampling (n iterations of 4 chains x 6 temperatures, started at the fit's best distinct optima).
Reported per parameter on its scale: both intervals, the differences of their ends in units of the profile interval's
width, R-hat and the effective sample size.
"""
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from roadrunner_nitro import fit  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BMP = os.environ.get('PETAB_COLLECTION', os.path.join(HERE, '..', '..', 'Benchmark-Models-PEtab', 'problems'))
N = int(os.environ.get('SAMPLE_N', '20000'))
THREADS = int(os.environ.get('RAYON_NUM_THREADS', '10'))


def run(name):
    p = fit.Problem.from_petab(os.path.join(BMP, name, 'v1', 'problem.yaml'))
    t0 = time.time()
    f = p.fit(n_starts=int(os.environ.get('FIT_STARTS', '50')), seed=1, threads=THREADS)
    t_fit = time.time() - t0
    t0 = time.time()
    pr = p.profile(f.best, level=0.95, threads=THREADS)
    t_prof = time.time() - t0
    t0 = time.time()
    s = p.sample(n=N, chains=4, start=f, seed=1, threads=THREADS)
    t_s = time.time() - t0
    rows = []
    for k, i in enumerate(s.ids):
        iv = pr.intervals.get(i) if hasattr(pr, 'intervals') else None
        lo, hi = (iv if iv is not None else (None, None))
        closed = lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi)
        row = dict(id=i, scale=s.scales[k], profile=[lo, hi], credible=[float(s.lower[k]), float(s.upper[k])],
                   median=float(s.median[k]), optimum=float(f.best[k]), rhat=float(s.rhat[k]), ess_bulk=float(s.ess_bulk[k]),
                   ess_tail=float(s.ess_tail[k]), profile_closed=bool(closed))
        if closed:
            w = hi - lo
            row['d_lower'] = (float(s.lower[k]) - lo) / w
            row['d_upper'] = (float(s.upper[k]) - hi) / w
        rows.append(row)
    return dict(problem=name, best=float(f.value[0]), n_free=len(s.ids), iterations=s.iterations, evaluations=s.evaluations,
                burn_in=s.burn_in, burn_in_failed=s.burn_in_failed, flagged=s.flagged, acceptance=s.acceptance,
                seconds=dict(fit=t_fit, profile=t_prof, sample=t_s), params=rows)


def main():
    out = sys.argv[1]
    names = sys.argv[2:] or ['Boehm_JProteomeRes2014', 'Fujita_SciSignal2010']
    res = []
    for name in names:
        r = run(name)
        res.append(r)
        print(f"\n{name}: optimum {r['best']:.6f}, {r['n_free']} parameters, {r['iterations']} iterations "
              f"(burn-in {r['burn_in']}), sample {r['seconds']['sample']:.0f} s, flagged {r['flagged']}")
        print(f"  {'parameter':28s} {'profile interval':>24s} {'credible interval':>24s} {'d lower':>8s} {'d upper':>8s} {'R-hat':>6s} {'ESS':>6s}")
        for q in r['params']:
            pi = '%10.4f %10.4f' % tuple(q['profile']) if q['profile_closed'] else '%24s' % 'open'
            dl = '%8.3f %8.3f' % (q['d_lower'], q['d_upper']) if q['profile_closed'] else '%17s' % ''
            print(f"  {q['id'][:28]:28s} {pi:>24s} {q['credible'][0]:10.4f} {q['credible'][1]:10.4f}   {dl} {q['rhat']:6.3f} {q['ess_bulk']:6.0f}")
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
