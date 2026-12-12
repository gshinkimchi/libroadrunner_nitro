"""Parameter uncertainty three ways, each run to completion, on small PEtab problems: how long each method takes and
what intervals it gives.

Per problem, in the order given: a multistart fit (50 starts), then from its best point
  profiles    profile likelihood of every parameter (95% intervals);
  bootstrap   parametric bootstrap, 1000 replicates (95% percentile intervals);
  metropolis  adaptive Metropolis without tempering, 4 chains all started at the best fit (as pyPESTO samples from
              the best optimizer result; a problem with a second, worse optimum is explored around the best), run in chunks of 10 000 iterations until it has
              converged (R-hat <= 1.01 and bulk and tail ESS >= 100 per chain for every parameter, burn-in found),
              or until 36 hours have passed (then recorded as not converged); 95% credible intervals.
No other time limits. Intervals are reported on the parameters' scales and as linear values. The JSON is written after
every method; a rerun with the same --out skips problems already finished.

    python benchmarks/compare_methods.py PROBLEMS_DIR --out results.json NAME [NAME ...] [--threads 12]
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

CHUNK = 10_000
MCMC_LIMIT_S = 36 * 3600.0
T0 = time.time()


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} [{time.time() - T0:8.0f} s] {msg}', flush=True)


def save(res, path):
    with open(path, 'w') as fh:
        json.dump(res, fh, indent=1)


def run(path, name, threads, res, out):
    from roadrunner_nitro import fit
    p = fit.Problem.from_petab(os.path.join(path, name, 'v1', 'problem.yaml'))
    ids = list(p.free_ids)
    row = dict(problem=name, n_free=len(ids), n_meas=len(p.measurement_table()), ids=ids, scales=list(p.scales))
    res['problems'].append(row)
    unscale = {'lin': lambda v: v, 'log': np.exp, 'log10': lambda v: 10.0 ** v}
    to_lin = lambda k, v: None if v is None else float(unscale[p.scales[k]](v))  # noqa: E731

    log(f'{name}: {len(ids)} parameters, {row["n_meas"]} measurements; fit (50 starts)')
    t = time.time()
    f = p.fit(n_starts=50, seed=1, threads=threads)
    row['fit'] = dict(seconds=time.time() - t, best=float(f.value[0]), n_at_best=int(f.n_at_best()),
                      x=[float(v) for v in f.best])
    log(f'  fit {row["fit"]["seconds"]:.1f} s, best {f.value[0]:.6f}')
    save(res, out)

    t = time.time()
    pr = p.profile(f.best, level=0.95, threads=threads)
    iv = pr.intervals
    row['profiles'] = dict(seconds=time.time() - t,
                           intervals=[list(iv[i]) for i in ids],
                           intervals_linear=[[to_lin(k, iv[i][0]), to_lin(k, iv[i][1])] for k, i in enumerate(ids)],
                           identifiable=[bool(pr.identifiable[i]) for i in ids],
                           better=None if pr.better is None else float(pr.better[0]))
    log(f'  profiles {row["profiles"]["seconds"]:.1f} s')
    save(res, out)

    t = time.time()
    bs = p.bootstrap(f.best, kind='parametric', n=1000, seed=1, level=0.95, threads=threads)
    row['bootstrap'] = dict(seconds=time.time() - t, replicates=int(np.sum(np.asarray(bs.converged, dtype=bool))),
                            n_failed=int(bs.n_failed),
                            intervals=[[float(lo), float(hi)] for lo, hi in zip(bs.lower, bs.upper)],
                            intervals_linear=[[to_lin(k, lo), to_lin(k, hi)] for k, (lo, hi) in enumerate(zip(bs.lower, bs.upper))],
                            at_bound=[bool(v) for v in bs.at_bound])
    log(f'  bootstrap {row["bootstrap"]["seconds"]:.1f} s ({row["bootstrap"]["replicates"]} replicates)')
    save(res, out)

    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        s = p.sample(n=CHUNK, chains=4, temperatures=1, start=[list(f.best)], seed=1, threads=threads)
        chunks = [dict(iterations=s.iterations, seconds=time.time() - t, max_rhat=float(np.nanmax(s.rhat)),
                       min_ess=float(np.min(s.ess_bulk)), flagged=len(s.flagged), burn_in=s.burn_in)]
        log(f'  metropolis {s.iterations} iterations, {chunks[-1]["seconds"]:.0f} s: max R-hat {chunks[-1]["max_rhat"]:.4f}, '
            f'flagged {chunks[-1]["flagged"]}')
        while (s.flagged or s.burn_in_failed) and time.time() - t < MCMC_LIMIT_S:
            s = s.continue_(CHUNK)
            chunks.append(dict(iterations=s.iterations, seconds=time.time() - t, max_rhat=float(np.nanmax(s.rhat)),
                               min_ess=float(np.min(s.ess_bulk)), flagged=len(s.flagged), burn_in=s.burn_in))
            if len(chunks) % 10 == 0 or not (s.flagged or s.burn_in_failed):
                log(f'  metropolis {s.iterations} iterations, {chunks[-1]["seconds"]:.0f} s: max R-hat '
                    f'{chunks[-1]["max_rhat"]:.4f}, min ESS {chunks[-1]["min_ess"]:.0f}, flagged {chunks[-1]["flagged"]}')
            row['metropolis'] = dict(seconds=time.time() - t, converged=False, iterations=s.iterations, chunks=chunks)
            save(res, out)
    converged = not (s.flagged or s.burn_in_failed)
    row['metropolis'] = dict(seconds=time.time() - t, converged=converged, iterations=s.iterations, burn_in=s.burn_in,
                             evaluations=s.evaluations, max_rhat=float(np.nanmax(s.rhat)),
                             ess_bulk=[float(v) for v in s.ess_bulk], ess_tail=[float(v) for v in s.ess_tail],
                             flagged=[s.ids[k] for k in s.flagged], acceptance=float(np.mean(s.acceptance)),
                             intervals=[[float(lo), float(hi)] for lo, hi in zip(s.lower, s.upper)],
                             intervals_linear=[[float(lo), float(hi)] for lo, hi in zip(s.lower_linear, s.upper_linear)],
                             chunks=chunks)
    log(f'  metropolis {"converged" if converged else "NOT converged"} after {s.iterations} iterations, '
        f'{row["metropolis"]["seconds"]:.0f} s')
    row['done'] = True
    save(res, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args()
    from roadrunner_nitro import __version__
    res = json.load(open(a.out)) if os.path.exists(a.out) else dict(
        meta=dict(threads=a.threads, chunk=CHUNK, mcmc_limit_h=MCMC_LIMIT_S / 3600, nitro=__version__,
                  started=time.strftime('%Y-%m-%d %H:%M')), problems=[])
    res['problems'] = [r for r in res['problems'] if r.get('done')]  # an unfinished problem is run again
    done = {r['problem'] for r in res['problems']}
    for n in a.names:
        if n not in done:
            run(a.problems, n, a.threads, res, a.out)
    log('all done')


if __name__ == '__main__':
    main()
