"""Stage 5 step 6, the timing table: what each way of finding parameter uncertainty costs on each problem of the PEtab
Benchmark Collection, and whether the ways agree.

Per problem: the cost of one objective and one gradient evaluation (nominal parameters); a multistart fit; then, from
its best point, three methods, each stopped after a wall-time budget (a stopped method keeps what it has):

  profiles    profile likelihood of every parameter (95%);
  bootstrap   parametric bootstrap, 1000 replicates (95% percentile intervals);
  metropolis  adaptive Metropolis with parallel tempering (4 chains x 6 temperatures, 95% credible intervals), with
              R-hat, ESS and a projection of the time a converged sample needs (ESS 400 for every parameter).

Agreement: for each parameter whose profile interval is closed (both ends found), the ends of the bootstrap and the
credible interval are compared with the profile's, in units of the profile interval's width; a method agrees on a
parameter when both its ends are within 10% of that width. A parameter whose profile is open (the data do not bound
it on that side) is counted as not determined; the other methods' intervals for it mostly reflect the bounds.

    python benchmarks/uncertainty_timing.py PROBLEMS_DIR --out results.json [--only NAME ...] [--skip NAME ...]
        [--threads 12] [--budget 1200] [--starts 20] [--timeout 7200]

Each problem runs in a subprocess with a timeout; the JSON is written after every problem, and a rerun with the same
--out skips problems already there. The child logs each phase to stderr; a problem that times out keeps the last lines.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np

CHAINS, TEMPERATURES, TARGET_ESS = 4, 6, 400
MH_N = 1_000_000  # Metropolis iterations asked for; the budget stops the run long before for most problems
N_BOOT = 1000
AGREE = 0.10
DESKTOP_S, THEO_S = 3600.0, 7 * 86400.0
T0 = time.time()


def mark(msg):
    print(f'[{time.time() - T0:8.0f} s] {msg}', file=sys.stderr, flush=True)


class Budget:
    """A progress callback that stops a method after `budget` wall seconds, remembers whether it did, and logs at most
    once a minute."""

    def __init__(self, budget, what):
        self.t0, self.budget, self.what, self.logged, self.stopped = time.time(), budget, what, time.time(), False

    def __call__(self, *args):
        if time.time() - self.logged >= 60:
            self.logged = time.time()
            mark(f'{self.what}: {args[:2]}')
        if time.time() - self.t0 > self.budget:
            self.stopped = True
        return self.stopped


def timed(f, reps):
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def where(seconds):
    if seconds is None or not np.isfinite(seconds):
        return 'unknown'
    return 'desktop' if seconds <= DESKTOP_S else 'Theo' if seconds <= THEO_S else 'out of reach'


def one(path, name, threads, budget, starts):
    from roadrunner_nitro import fit
    row = dict(problem=name)
    mark(f'{name}: load')
    t = time.time()
    try:
        p = fit.Problem.from_petab(os.path.join(path, name, 'v1', 'problem.yaml'))
    except Exception as e:  # noqa: BLE001 - recorded: the table lists why a problem is left out
        row.update(loaded=False, error=str(e)[:300])
        return row
    ids = list(p.free_ids)
    x0 = np.clip(np.asarray(p.nominal, dtype=float), *p.bounds)
    row.update(loaded=True, load_s=time.time() - t, n_free=len(ids), n_meas=len(p.measurement_table()),
               least_squares=bool(p.least_squares), ids=ids)
    mark('objective and gradient timing')
    row['t_objective_s'] = timed(lambda: p.objective(x0), 5)
    row['t_gradient_s'] = timed(lambda: p.gradient(x0), 3)

    mark(f'fit ({starts} starts)')
    t, b = time.time(), Budget(budget, 'fit')
    f = p.fit(n_starts=starts, seed=1, threads=threads, x0=x0, callback=b, on_eval=b)
    row['fit'] = dict(seconds=time.time() - t, stopped=b.stopped, best=float(f.value[0]), n_at_best=int(f.n_at_best()))
    mark(f'fit done in {row["fit"]["seconds"]:.0f} s, best {f.value[0]:.6g}')
    best = f.best

    mark('profiles')
    t, b = time.time(), Budget(budget, 'profiles')
    try:
        pr = p.profile(best, level=0.95, threads=threads, callback=b)
        iv = pr.intervals
        row['profiles'] = dict(seconds=time.time() - t, stopped=b.stopped,
                               intervals=[list(iv.get(i, (None, None))) for i in ids],
                               identifiable=[bool(pr.identifiable.get(i, False)) for i in ids],
                               better=None if pr.better is None else float(pr.better[0]))
    except Exception as e:  # noqa: BLE001
        row['profiles'] = dict(seconds=time.time() - t, error=str(e)[:300])
    mark(f'profiles done in {row["profiles"]["seconds"]:.0f} s')

    mark('bootstrap')
    t, b = time.time(), Budget(budget, 'bootstrap')
    try:
        bs = p.bootstrap(best, kind='parametric', n=N_BOOT, seed=1, level=0.95, threads=threads, callback=b)
        n_ok = int(np.sum(np.asarray(bs.converged, dtype=bool)))
        row['bootstrap'] = dict(seconds=time.time() - t, stopped=b.stopped, replicates=n_ok, n_failed=int(bs.n_failed),
                                intervals=[[float(lo), float(hi)] for lo, hi in zip(bs.lower, bs.upper)],
                                at_bound=[bool(v) for v in bs.at_bound])
    except Exception as e:  # noqa: BLE001
        row['bootstrap'] = dict(seconds=time.time() - t, error=str(e)[:300])
    mark(f'bootstrap done in {row["bootstrap"]["seconds"]:.0f} s')

    mark('metropolis')
    t, b = time.time(), Budget(budget, 'metropolis')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            s = p.sample(n=MH_N, chains=CHAINS, temperatures=TEMPERATURES, start=f, seed=1, threads=threads, callback=b)
        wall = time.time() - t
        kept = s.chains.shape[1]
        m = dict(seconds=wall, stopped=b.stopped, iterations=int(s.draws.shape[1]), burn_in=int(s.burn_in),
                 burn_in_failed=bool(s.burn_in_failed), kept_per_chain=int(kept), flagged=len(s.flagged),
                 max_rhat=float(np.nanmax(s.rhat)), min_ess=float(np.min(s.ess_bulk)),
                 intervals=[[float(lo), float(hi)] for lo, hi in zip(s.lower, s.upper)])
        if kept >= 20:
            rate = float(np.min(s.ess_bulk)) / (CHAINS * kept)  # effective draws per draw, worst parameter
            per_iter = wall / max(s.draws.shape[1], 1)
            lead = s.burn_in if not s.burn_in_failed else s.draws.shape[1] // 2
            need = lead + TARGET_ESS / max(rate, 1e-12) / CHAINS
            m.update(ess_per_1000=1000 * rate, s_per_iteration=per_iter, projected_s=float(need * per_iter),
                     lower_bound=bool(m['max_rhat'] > 1.1 or s.burn_in_failed), where=where(need * per_iter))
        row['metropolis'] = m
    except Exception as e:  # noqa: BLE001
        row['metropolis'] = dict(seconds=time.time() - t, error=str(e)[:300])
    mark(f'metropolis done in {row["metropolis"]["seconds"]:.0f} s')
    row['agreement'] = agreement(row)
    return row


def agreement(row):
    """Per method, the parameters with a closed profile on which its interval ends are within AGREE of the profile
    width; and how many parameters have a closed profile."""
    prof = row.get('profiles', {}).get('intervals')
    if not prof:
        return None
    closed = [k for k, (lo, hi) in enumerate(prof) if lo is not None and hi is not None and hi > lo]
    out = dict(determined=len(closed), n_free=len(prof))
    for meth in ('bootstrap', 'metropolis'):
        iv = row.get(meth, {}).get('intervals')
        if not iv:
            continue
        ok, worst, per = 0, 0.0, {}
        for k in closed:
            lo, hi = prof[k]
            d = max(abs(iv[k][0] - lo), abs(iv[k][1] - hi)) / (hi - lo)
            worst = max(worst, d)
            ok += d <= AGREE
            per[row['ids'][k]] = round(d, 4)
        out[meth] = dict(agree=ok, worst=worst, per_parameter=per)
    return out


def summary(row):
    if 'error' in row:
        return row['error'][:120]
    parts = []
    for meth in ('fit', 'profiles', 'bootstrap', 'metropolis'):
        r = row.get(meth, {})
        parts.append(f'{meth} {r.get("seconds", float("nan")):.0f} s{" (stopped)" if r.get("stopped") else ""}'
                     + (' ERROR' if 'error' in r else ''))
    a = row.get('agreement') or {}
    if a:
        parts.append(f'determined {a["determined"]}/{a["n_free"]}' + ''.join(
            f', {m} agrees on {a[m]["agree"]}' for m in ('bootstrap', 'metropolis') if m in a))
    return '; '.join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--skip', nargs='*', default=[])
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--budget', type=float, default=1200.0, help='wall seconds for each of fit, profiles, bootstrap, metropolis')
    ap.add_argument('--starts', type=int, default=20)
    ap.add_argument('--timeout', type=float, default=7200.0, help='wall seconds per problem')
    ap.add_argument('--one', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print('ROW ' + json.dumps(one(a.problems, a.one, a.threads, a.budget, a.starts)), flush=True)
        return
    names = a.only or sorted(d for d in os.listdir(a.problems) if os.path.isfile(os.path.join(a.problems, d, 'v1', 'problem.yaml')))
    names = [n for n in names if n not in a.skip]
    res = json.load(open(a.out)) if os.path.exists(a.out) else dict(
        meta=dict(threads=a.threads, budget_s=a.budget, starts=a.starts, bootstrap=N_BOOT, chains=CHAINS,
                  temperatures=TEMPERATURES, target_ess=TARGET_ESS, agree=AGREE, started=time.strftime('%Y-%m-%d %H:%M')),
        problems=[])
    done = {r['problem'] for r in res['problems']}
    for n in names:
        if n in done:
            continue
        t = time.time()
        print(f'{time.strftime("%H:%M")} {n} ...', flush=True)
        try:
            cp = subprocess.run([sys.executable, __file__, a.problems, '--out', a.out, '--one', n, '--threads', str(a.threads),
                                 '--budget', str(a.budget), '--starts', str(a.starts)],
                                capture_output=True, text=True, timeout=a.timeout)
            line = [ln for ln in cp.stdout.splitlines() if ln.startswith('ROW ')]
            row = json.loads(line[-1][4:]) if line else dict(problem=n, error=(cp.stderr or 'no output')[-300:])
        except subprocess.TimeoutExpired as e:
            err = e.stderr.decode(errors='replace') if isinstance(e.stderr, bytes) else (e.stderr or '')
            row = dict(problem=n, error=f'timeout after {a.timeout:.0f} s', last_log=err.splitlines()[-15:])
        row['wall_s'] = time.time() - t
        res['problems'].append(row)
        with open(a.out, 'w') as fh:
            json.dump(res, fh, indent=1)
        print(f'  {summary(row)} ({row["wall_s"]:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
