"""Parameter uncertainty three ways, each run to completion, on small PEtab problems: how long each method takes and
what intervals it gives.

Per problem, in the order given: a multistart fit (50 starts, the published parameters one of them; their objective
is recorded), then from its best point (if the profiles find a better one, the problem is refitted from it and
profiled again, so every method starts from the best point found)
  profiles    profile likelihood of every parameter (95% intervals);
  bootstrap   parametric bootstrap, 1000 replicates (95% percentile intervals); if more than 5% are lost with one start
              per replicate, again with 5 starts per replicate (both kept);
  metropolis  adaptive Metropolis without tempering, 4 chains all started at the best fit (as pyPESTO samples from
              the best optimizer result; a problem with a second, worse optimum is explored around the best), run in chunks
              (10 000 iterations, then half the run so far each time, so the summaries stay cheap) until it has
              converged (R-hat <= 1.01 and bulk and tail ESS >= 100 per chain for every parameter, burn-in found),
              or until 36 hours have passed (then recorded as not converged); 95% credible intervals.
No other time limits. Intervals are reported on the parameters' scales and as linear values. The JSON is written after
every method; a rerun with the same --out skips problems already finished.

Progress: every phase logs at least every --progress-every seconds (default 60) from the methods' own progress
callbacks, which only report and never stop a run: fit starts finished of 50 (best objective so far), profile
directions finished, bootstrap replicates finished of 1000, Metropolis iterations (and R-hat and ESS after each chunk);
each line with the time elapsed in the phase and, from the rate so far, an estimate of the time left.

    python benchmarks/compare_methods.py PROBLEMS_DIR --out results.json NAME [NAME ...] [--threads 12]
        [--progress-every 60]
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
LIMIT_FILE = 'limit_hours.txt'
_last_limit = [None]
_limit_cache = [0.0, None]  # (when read, seconds): the file is read at most every 30 s


def mcmc_limit_s(out):
    """The Metropolis time limit, in seconds: the hours written in limit_hours.txt beside the results file (--out)
    if there is one, else MCMC_LIMIT_S. Read again at every check, so the limit of a running job can be raised or
    lowered by editing that file (read at most every 30 s; it takes effect within a minute, even within a chunk)."""
    if _limit_cache[1] is not None and time.time() - _limit_cache[0] < 30.0:
        return _limit_cache[1]
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(out)), LIMIT_FILE)) as fh:
            lim = float(fh.read().split()[0]) * 3600.0
    except (OSError, ValueError, IndexError):
        lim = MCMC_LIMIT_S
    if _last_limit[0] is not None and lim != _last_limit[0]:
        log(f'    time limit now {lim / 3600:g} h (from {LIMIT_FILE})')
    _last_limit[0] = lim
    _limit_cache[0], _limit_cache[1] = time.time(), lim
    return lim
T0 = time.time()


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} [{time.time() - T0:8.0f} s] {msg}', flush=True)


PROGRESS_EVERY = 60.0


def hms(s):
    s = int(round(s))
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'


class Progress:
    """A progress callback for fit, profile, bootstrap and sample: logs `what: done of total, elapsed, about X left`
    at most every PROGRESS_EVERY seconds, plus the third value it is given (best objective, or acceptance). Returns
    True (stop) only once `deadline()` (a time.time() value, asked at each check) has passed: the Metropolis time limit, enforced inside a
    chunk (checking it only between chunks let Oliveira's growing chunks run 7 hours past 36 h)."""

    def __init__(self, what, extra='', deadline=None):
        self.what, self.extra, self.t0, self.last, self.deadline = what, extra, time.time(), time.time(), deadline

    def __call__(self, done, total, third=None):
        now = time.time()
        if now - self.last >= PROGRESS_EVERY:
            self.last = now
            el = now - self.t0
            left = f', about {hms(el / done * (total - done))} left' if done and total and done < total else ''
            more = f', {self.extra} {third:.6g}' if self.extra and third is not None else ''
            log(f'    {self.what}: {done} of {total}, {hms(el)} elapsed{left}{more}')
        if self.deadline is not None and now >= self.deadline():
            log(f'    {self.what}: time limit reached, stopping')
            return True
        return False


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

    # the published (nominal) parameters are one of the starts, and their objective is recorded: a random multistart
    # can miss a narrow basin (Crauste: 50 starts ended at 269.39, the published parameters give 190.96)
    x_nom = np.clip(np.asarray(p.nominal, dtype=float), *p.bounds)
    try:
        f_nom = float(p.objective(x_nom))
    except Exception:  # noqa: BLE001 - a nominal point that cannot be evaluated (Lang)
        f_nom = float('nan')
    log(f'{name}: {len(ids)} parameters, {row["n_meas"]} measurements; objective at the published parameters '
        f'{f_nom:.6f}; fit (50 starts, the published parameters one of them)')
    t = time.time()
    f = p.fit(n_starts=50, seed=1, threads=threads, x0=x_nom, callback=Progress('fit, starts finished', 'best objective'))
    row['fit'] = dict(seconds=time.time() - t, best=float(f.value[0]), n_at_best=int(f.n_at_best()),
                      nominal_objective=f_nom, x=[float(v) for v in f.best])
    log(f'  fit {row["fit"]["seconds"]:.1f} s, best {f.value[0]:.6f}')
    save(res, out)

    # profiles; if they find a better point than the fit, refit from it and profile again (at most 5 times), so every
    # method starts from the best point found
    t, refits = time.time(), []
    for attempt in range(6):
        log(f'  profiles: {2 * len(ids)} directions')
        pr = p.profile(f.best, level=0.95, threads=threads, callback=Progress('profiles, directions finished'))
        if pr.better is None or attempt == 5:
            break
        g = p.fit(n_starts=1, seed=1, threads=threads, x0=np.asarray(pr.better[1], dtype=float))
        log(f'  the profiles found a better point ({pr.better[0]:.6f} < {f.value[0]:.6f}): refitted from it, {g.value[0]:.6f}')
        refits.append(dict(found=float(pr.better[0]), refit=float(g.value[0])))
        if not g.value[0] < f.value[0]:
            break
        f = g
    row['fit'].update(best=float(f.value[0]), x=[float(v) for v in f.best], refits_from_profiles=refits)
    iv = pr.intervals
    row['profiles'] = dict(seconds=time.time() - t,
                           intervals=[list(iv[i]) for i in ids],
                           intervals_linear=[[to_lin(k, iv[i][0]), to_lin(k, iv[i][1])] for k, i in enumerate(ids)],
                           identifiable=[bool(pr.identifiable[i]) for i in ids],
                           better=None if pr.better is None else float(pr.better[0]))
    log(f'  profiles {row["profiles"]["seconds"]:.1f} s')
    save(res, out)

    run_bootstrap(p, f.best, threads, row, to_lin)
    save(res, out)

    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        log(f'  metropolis: chunks of {CHUNK} iterations until converged (at most {mcmc_limit_s(out) / 3600:g} h; '
            f'{LIMIT_FILE} beside the results changes that during the run)')
        deadline = lambda: t + mcmc_limit_s(out)  # noqa: E731 - read again at every check
        s = p.sample(n=CHUNK, chains=4, temperatures=1, start=[list(f.best)], seed=1, threads=threads,
                     callback=Progress('metropolis, first chunk, iterations', 'acceptance', deadline))
        chunks = [dict(iterations=s.iterations, seconds=time.time() - t, max_rhat=float(np.nanmax(s.rhat)),
                       min_ess=float(np.min(s.ess_bulk)), flagged=len(s.flagged), burn_in=s.burn_in)]
        log(f'  metropolis {s.iterations} iterations, {chunks[-1]["seconds"]:.0f} s: max R-hat {chunks[-1]["max_rhat"]:.4f}, '
            f'flagged {chunks[-1]["flagged"]}')
        while (s.flagged or s.burn_in_failed) and time.time() - t < mcmc_limit_s(out):
            # chunks grow with the run (half its length so far): every continue_ summarises the whole chain, and
            # with fixed chunks of 10 000 that bookkeeping came to dominate long runs (5 min per chunk at 2.7 million
            # iterations); growing chunks do it a few dozen times in all, for at most 50% overshoot of convergence
            nxt = max(CHUNK, s.iterations // 2)
            s = s.continue_(nxt, callback=Progress(f'metropolis, chunk {len(chunks) + 1} ({nxt} iterations)', 'acceptance', deadline))
            chunks.append(dict(iterations=s.iterations, seconds=time.time() - t, max_rhat=float(np.nanmax(s.rhat)),
                               min_ess=float(np.min(s.ess_bulk)), flagged=len(s.flagged), burn_in=s.burn_in))
            if True:  # after every chunk: iterations, R-hat, ESS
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


def bootstrap_once(p, theta, threads, to_lin, starts):
    t = time.time()
    log(f'  bootstrap: 1000 replicates, {starts} start(s) per replicate')
    bs = p.bootstrap(theta, kind='parametric', n=1000, seed=1, level=0.95, threads=threads, n_starts=starts,
                     callback=Progress('bootstrap, replicates finished', 'best objective'))
    b = dict(seconds=time.time() - t, starts=starts, replicates=1000 - int(bs.n_failed),
             n_failed=int(bs.n_failed),
             intervals=[[float(lo), float(hi)] for lo, hi in zip(bs.lower, bs.upper)],
             intervals_linear=[[to_lin(k, lo), to_lin(k, hi)] for k, (lo, hi) in enumerate(zip(bs.lower, bs.upper))],
             at_bound=[bool(v) for v in bs.at_bound])
    log(f'  bootstrap {b["seconds"]:.1f} s ({b["replicates"]} of 1000 replicates kept)')
    return b


def run_bootstrap(p, theta, threads, row, to_lin):
    """One start per replicate first; if more than 5% of the replicates are lost (a replicate fit that fails or
    ends in a worse valley is left out, which makes the intervals too narrow), run it again with 5 starts per
    replicate and report that one, keeping the first as bootstrap_1start."""
    b = bootstrap_once(p, theta, threads, to_lin, 1)
    if b['replicates'] < 950:  # replicates really left out (n_failed), not fits that stopped on the line search at the minimum
        log(f'  {1000 - b["replicates"]} replicates lost with one start: again with 5 starts per replicate')
        row['bootstrap_1start'] = b
        b = bootstrap_once(p, theta, threads, to_lin, 5)
    row['bootstrap'] = b


def rerun_bootstrap(path, name, threads, res, out):
    """--bootstrap-only: the bootstrap again, 5 starts per replicate, from the fit already in the results file;
    the earlier one-start bootstrap is kept as bootstrap_1start."""
    from roadrunner_nitro import fit
    row = next(r for r in res['problems'] if r['problem'] == name)
    p = fit.Problem.from_petab(os.path.join(path, name, 'v1', 'problem.yaml'))
    unscale = {'lin': lambda v: v, 'log': np.exp, 'log10': lambda v: 10.0 ** v}
    to_lin = lambda k, v: None if v is None else float(unscale[p.scales[k]](v))  # noqa: E731
    log(f'{name}: bootstrap again from the fit in {out} (best {row["fit"]["best"]:.6f})')
    if 'bootstrap' in row and row['bootstrap'].get('starts', 1) == 1:
        row['bootstrap_1start'] = row['bootstrap']
    row['bootstrap'] = bootstrap_once(p, np.asarray(row['fit']['x'], dtype=float), threads, to_lin, 5)
    row['bootstrap']['rerun'] = dict(host=__import__('socket').gethostname(), threads=threads,
                                     at=time.strftime('%Y-%m-%d %H:%M'))
    save(res, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--progress-every', type=float, default=60.0, help='seconds between progress lines')
    ap.add_argument('--bootstrap-only', action='store_true',
                    help='only the bootstrap again (5 starts per replicate) for problems already in --out')
    a = ap.parse_args()
    global PROGRESS_EVERY
    PROGRESS_EVERY = a.progress_every
    from roadrunner_nitro import __version__
    res = json.load(open(a.out)) if os.path.exists(a.out) else dict(
        meta=dict(host=__import__('socket').gethostname(), threads=a.threads, chunk=CHUNK,
                  mcmc_limit_h=MCMC_LIMIT_S / 3600, nitro=__version__,
                  started=time.strftime('%Y-%m-%d %H:%M')), problems=[])
    if a.bootstrap_only:
        for n in a.names:
            rerun_bootstrap(a.problems, n, a.threads, res, a.out)
        log('all done')
        return
    res['problems'] = [r for r in res['problems'] if r.get('done')]  # an unfinished problem is run again
    done = {r['problem'] for r in res['problems']}
    for n in a.names:
        if n not in done:
            run(a.problems, n, a.threads, res, a.out)
    log('all done')


if __name__ == '__main__':
    main()
