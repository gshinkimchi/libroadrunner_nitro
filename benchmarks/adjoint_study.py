"""Adjoint design, step 2 (docs/adjoint-design.md): is uncertainty estimation faster on large models with L-BFGS-B
and adjoint gradients than with today's default (trust-region least squares, forward sensitivities), with the same
intervals?

Per problem: one local fit from the published parameters (trust-region, forward), shared by every arm; then, per
arm, profiles (95%) and a parametric bootstrap from that point:
  trf+forward     method 'auto' (trust-region), gradient_method 'forward'  (today's default)
  lbfgsb+forward  method 'lbfgsb', 'forward'   (separates the optimizer's effect from the gradient's)
  lbfgsb+adjoint  method 'lbfgsb', 'adjoint'
Problems: NAME, or NAME:K:N to profile only the first K free parameters and bootstrap N replicates (default all
and 200), or NAME:K:N:skip to leave out lbfgsb+forward. Results after every arm into --out (JSON); progress at
least once a minute.

  python benchmarks/adjoint_study.py PROBLEMS_DIR Lucarelli_CellSystems2018 Bachmann_MSB2011 \\
      Lang_PLOSComputBiol2024:20:50:skip --out results.json --threads 16
"""
import argparse, json, os, sys, threading, time
import numpy as np
from roadrunner_nitro import fit

T0 = time.time()
STATE = {'phase': 'starting', 'done': 0, 'total': 0}


def log(msg):
    print(time.strftime('%H:%M:%S') + ' [%7.0f s] ' % (time.time() - T0) + msg, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log('  ... %s: %d of %d' % (STATE['phase'], STATE['done'], STATE['total']))


def progress(phase):
    STATE.update(phase=phase, done=0, total=0)

    def cb(done, total, best):
        STATE['done'], STATE['total'] = done, total
        return False
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    threading.Thread(target=heartbeat, daemon=True).start()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {'problems': {}}
    import roadrunner_nitro
    res['engine'] = roadrunner_nitro.__version__
    for spec in a.names:
        parts = spec.split(':')
        name = parts[0]
        k = int(parts[1]) if len(parts) > 1 and parts[1] else None
        n = int(parts[2]) if len(parts) > 2 and parts[2] else 200
        skip = len(parts) > 3 and parts[3] == 'skip'
        row = res['problems'].setdefault(name, {})
        p = fit.Problem.from_petab(os.path.join(a.problems, name, 'v1', 'problem.yaml'))
        ids = list(p.free_ids)
        cov = p.adjoint_coverage()
        row.update(n_free=len(ids), conditions=len(cov), adjoint_conditions=sum(w is None for _, w in cov))
        lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
        x0 = np.clip(np.asarray(p.nominal, dtype=float), lo, hi)
        log('%s: %d free parameters, %d of %d conditions adjoint' % (name, len(ids), row['adjoint_conditions'], len(cov)))
        if 'theta' not in row:
            t = time.time()
            STATE.update(phase='fit', done=0, total=1)
            f = p.fit(n_starts=1, x0=x0, threads=a.threads)
            row.update(theta=[float(v) for v in f.best], objective=float(f.value[0]), fit_seconds=time.time() - t)
            json.dump(res, open(a.out, 'w'), indent=1)
            log('  fit %.0f s, objective %.6f' % (row['fit_seconds'], row['objective']))
        theta = np.asarray(row['theta'])
        params = ids[:k] if k else None
        arms = [('trf+forward', 'auto', 'forward'), ('lbfgsb+forward', 'lbfgsb', 'forward'), ('lbfgsb+adjoint', 'lbfgsb', 'adjoint')]
        for arm, method, grad in arms:
            if (skip and arm == 'lbfgsb+forward') or arm in row:
                continue
            p.gradient_method = grad
            r = {}
            t = time.time()
            pr = p.profile(theta, level=0.95, params=params, threads=a.threads, method=method, callback=progress(arm + ' profiles'))
            pids = params or ids
            r['profile_seconds'] = time.time() - t
            num = lambda v: None if v is None else float(v)  # noqa: E731 - an open profile has no end on that side
            r['profile'] = {i: [num(pr.intervals[i][0]), num(pr.intervals[i][1]), bool(pr.identifiable[i])] for i in pids}
            r['better'] = None if pr.better is None else float(pr.better[0])
            log('  %s: profiles %.0f s%s' % (arm, r['profile_seconds'], '' if pr.better is None else ', found a better point %.6f' % pr.better[0]))
            t = time.time()
            bs = p.bootstrap(theta, kind='parametric', n=n, seed=1, threads=a.threads, method=method, callback=progress(arm + ' bootstrap'))
            r['bootstrap_seconds'] = time.time() - t
            r['bootstrap'] = {i: [float(bs.lower[j]), float(bs.upper[j])] for j, i in enumerate(ids)}
            r['bootstrap_n'], r['bootstrap_failed'] = n, int(bs.n_failed)
            log('  %s: bootstrap %.0f s, %d of %d replicates used' % (arm, r['bootstrap_seconds'], n - bs.n_failed, n))
            row[arm] = r
            json.dump(res, open(a.out, 'w'), indent=1)
    log('done')


if __name__ == '__main__':
    main()
