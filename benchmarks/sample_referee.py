"""Referee samples for the stage 5 comparison with pyPESTO (sample_vs_pypesto.py): the same PEtab problem sampled by
adaptive Metropolis without tempering (temperatures=1) and by NUTS, which share nothing with parallel tempering but
the objective. Saves per sampler: time, R-hat, bulk ESS, mean, sd, the 2.5, 50 and 97.5% quantiles (on the
parameters' scales) and 4000 draws.

    python benchmarks/sample_referee.py PROBLEM.yaml OUT.json [--threads 10] [--n-mh 200000] [--n-nuts 10000]
"""
import argparse
import json
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from roadrunner_nitro import fit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('out')
    ap.add_argument('--threads', type=int, default=10)
    ap.add_argument('--n-mh', type=int, default=200000)
    ap.add_argument('--n-nuts', type=int, default=10000)
    a = ap.parse_args()
    p = fit.Problem.from_petab(a.problem)
    f = p.fit(n_starts=50, seed=1, threads=a.threads)
    out = {}
    for name, kw in (('mh_t1', dict(n=a.n_mh, temperatures=1)), ('nuts', dict(method='nuts', n=a.n_nuts, warmup=1000))):
        t = time.time()
        s = p.sample(chains=4, start=f, seed=7, threads=a.threads, **kw)
        x = s.samples
        out[name] = dict(seconds=time.time() - t, ids=s.ids, burn_in=s.burn_in, rhat=s.rhat.tolist(), ess=s.ess_bulk.tolist(),
                         mean=x.mean(0).tolist(), sd=x.std(0).tolist(),
                         q=np.quantile(x, [0.025, 0.5, 0.975], axis=0).T.tolist(),
                         draws=x[np.random.default_rng(0).choice(len(x), 4000, replace=False)].tolist())
        print(name, f'{out[name]["seconds"]:.0f} s, max R-hat {np.max(s.rhat):.4f}, min ESS {np.min(s.ess_bulk):.0f}', flush=True)
        with open(a.out, 'w') as fh:
            json.dump(out, fh)


if __name__ == '__main__':
    main()
