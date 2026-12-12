"""Stage 5 step 6 (spec "Stage 5: Bayesian sampling", measured first): what sampling costs on each problem of the PEtab
Benchmark Collection, and where it can run.

Per problem: the cost of one objective evaluation and of one evaluation with gradient (at the nominal parameters);
a multistart fit (the chains start at its optima; stopped after a wall-time budget, keeping its best point); then two short sampling runs from the fit, adaptive Metropolis
with parallel tempering and NUTS, each stopped after a wall-time budget. From each run: the wall time per iteration
and the effective sample size per draw of the worst parameter, hence a projection of the wall time a converged sample
needs (an ESS of TARGET_ESS for every parameter, 100 per chain by default, after burn-in or warm-up). A short run
says little about a problem that has not mixed in it (R-hat above 1.1, or the burn-in not found): its projection is
a lower bound, marked as such.

Where it runs, from the better sampler's projection: 'desktop' (at most an hour), 'Theo' (at most a week), else
'out of reach'.

    python benchmarks/sample_timing.py PROBLEMS_DIR --out results.json [--only NAME ...] [--skip NAME ...]
        [--threads 12] [--budget 1800] [--timeout 21600] [--starts 20] [--fit-budget 3600]

Each problem runs in a subprocess with a timeout (seconds); the JSON is written after every problem, and a rerun
with the same --out skips problems already there.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

TARGET_ESS = 400  # ESS of every parameter in the projected run (100 per chain of 4)
CHAINS = 4
TEMPERATURES = 6
MH_N = 20000  # Metropolis iterations per chain in the short run (stopped earlier by the budget)
NUTS_WARMUP, NUTS_N = 300, 300  # NUTS warm-up and draws per chain in the short run
NUTS_WARMUP_FULL = 1000  # the warm-up of the projected NUTS run
DESKTOP_S, THEO_S = 3600.0, 7 * 86400.0


def timed(f, reps):
    f()  # warm-up (first evaluation pays for allocations)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


T0 = time.time()


def mark(msg):
    """A timestamped line on stderr: the parent keeps the last lines of a problem that times out, so a hang shows
    the phase it was in."""
    print(f'[{time.time() - T0:8.0f} s] {msg}', file=sys.stderr, flush=True)


class Budget:
    """A progress callback that stops a run after `budget` wall seconds and remembers how far it got (logged at most
    once a minute)."""

    def __init__(self, budget, what=''):
        self.t0, self.budget, self.done, self.what, self.logged = time.time(), budget, 0, what, time.time()

    def __call__(self, done, total, acc=None):
        self.done = done
        if self.what and time.time() - self.logged >= 60:
            self.logged = time.time()
            mark(f'{self.what}: {done} of {total}')
        return time.time() - self.t0 > self.budget


def short_run(p, start, method, threads, budget):
    """A short sampling run from the fit; its measured cost and mixing, and the projection of a converged run."""
    t0 = time.time()
    mark(f'{method}: start')
    cb = Budget(budget, method)
    kw = dict(chains=CHAINS, start=start, seed=1, threads=threads, callback=cb)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if method == 'metropolis':
                s = p.sample(n=MH_N, temperatures=TEMPERATURES, **kw)
            else:
                s = p.sample(n=NUTS_N, method='nuts', warmup=NUTS_WARMUP, **kw)
    except (ValueError, RuntimeError) as e:
        if 'warm-up' not in str(e):
            raise
        # NUTS stopped by the budget before its warm-up ended: only the cost per iteration is known
        wall = time.time() - t0
        return dict(method=method, wall_s=wall, cancelled=True, note='warm-up not finished within the budget',
                    warmup_done=cb.done, s_per_iteration=wall / max(cb.done, 1), lower_bound=True)
    wall = time.time() - t0
    mark(f'{method}: done in {wall:.0f} s')
    out = dict(method=method, wall_s=wall, cancelled=s.cancelled, evaluations=s.evaluations)
    # iterations run per chain: recorded ones (Metropolis: all, burn-in included; NUTS: draws after warm-up) plus,
    # for NUTS, the warm-up
    rec = s.draws.shape[1]
    run_iters = rec + (NUTS_WARMUP if method == 'nuts' else 0)
    kept = s.chains.shape[1]
    out.update(recorded=rec, burn_in=s.burn_in, burn_in_failed=s.burn_in_failed, kept_per_chain=kept)
    if kept < 20:
        out['note'] = 'too few draws within the budget to measure mixing'
        out['s_per_iteration'] = wall / max(run_iters, 1)
        return out
    ess = np.asarray(s.ess_bulk, dtype=float)
    worst = int(np.argmin(ess))
    rate = float(ess[worst]) / (CHAINS * kept)  # effective draws per draw, worst parameter
    rhat = float(np.nanmax(s.rhat))
    per_iter = wall / run_iters
    out.update(s_per_iteration=per_iter, max_rhat=rhat, min_ess=float(ess[worst]), worst=s.ids[worst],
               ess_per_1000=1000 * rate, flagged=len(s.flagged), acceptance=float(np.mean(s.acceptance)))
    if method == 'nuts':
        out.update(divergences=int(sum(s.divergences)), mean_tree_depth=float(np.mean(s.mean_tree_depth)))
    need = TARGET_ESS / max(rate, 1e-12) / CHAINS  # kept draws per chain
    lead = (s.burn_in if method == 'metropolis' and not s.burn_in_failed else
            rec // 2 if method == 'metropolis' else NUTS_WARMUP_FULL)
    out['projected_iterations'] = float(lead + need)
    out['projected_s'] = float((lead + need) * per_iter)
    out['lower_bound'] = bool(rhat > 1.1 or s.burn_in_failed or rate <= 0)
    return out


def where(seconds):
    if seconds is None or not np.isfinite(seconds):
        return 'unknown'
    return 'desktop' if seconds <= DESKTOP_S else 'Theo' if seconds <= THEO_S else 'out of reach'


def one(path, name, threads, budget, starts, fit_budget):
    from roadrunner_nitro import fit
    row = dict(problem=name)
    t = time.time()
    mark(f'{name}: load')
    try:
        p = fit.Problem.from_petab(os.path.join(path, name, 'v1', 'problem.yaml'))
    except Exception as e:  # noqa: BLE001 - recorded, not raised: the table lists why a problem is left out
        row.update(loaded=False, error=str(e)[:300])
        return row
    x0 = np.clip(np.asarray(p.nominal, dtype=float), *p.bounds)
    row.update(loaded=True, load_s=time.time() - t, n_free=len(p.free_ids), n_meas=len(p.measurement_table()),
               least_squares=bool(p.least_squares))
    mark('objective and gradient timing')
    row['t_objective_s'] = timed(lambda: p.objective(x0), 5)
    row['t_gradient_s'] = timed(lambda: p.gradient(x0), 3)
    mark(f'fit ({starts} starts)')
    t = time.time()
    fb = Budget(fit_budget, 'fit')
    f = p.fit(n_starts=starts, seed=1, threads=threads, x0=x0, callback=lambda *a: fb(0, 0),
              on_eval=lambda *a: fb(0, 0))
    row.update(fit_s=time.time() - t, best=float(f.value[0]), n_at_best=int(f.n_at_best()),
               fit_stopped=bool(time.time() - t > fit_budget))
    mark(f'fit done in {row["fit_s"]:.0f} s, best {row["best"]:.6g}')
    runs = {}
    for method in ('metropolis', 'nuts'):
        try:
            runs[method] = short_run(p, f, method, threads, budget)
        except Exception as e:  # noqa: BLE001
            runs[method] = dict(method=method, error=str(e)[:300])
    row['runs'] = runs
    proj = [(r['projected_s'], m) for m, r in runs.items() if 'projected_s' in r]
    if proj:
        sec, m = min(proj)
        row.update(best_method=m, projected_s=sec, where=where(sec), lower_bound=runs[m]['lower_bound'])
    else:
        row.update(where='unknown')
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--skip', nargs='*', default=[])
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--budget', type=float, default=1800.0, help='wall seconds per short sampling run')
    ap.add_argument('--timeout', type=float, default=21600.0, help='wall seconds per problem')
    ap.add_argument('--starts', type=int, default=20)
    ap.add_argument('--fit-budget', type=float, default=3600.0, help='wall seconds for the fit (it keeps its best point)')
    ap.add_argument('--one', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:  # the subprocess for one problem: print its row as JSON
        print('ROW ' + json.dumps(one(a.problems, a.one, a.threads, a.budget, a.starts, a.fit_budget)), flush=True)
        return
    names = a.only or sorted(d for d in os.listdir(a.problems) if os.path.isfile(os.path.join(a.problems, d, 'v1', 'problem.yaml')))
    names = [n for n in names if n not in a.skip]
    res = json.load(open(a.out)) if os.path.exists(a.out) else dict(
        meta=dict(threads=a.threads, budget_s=a.budget, starts=a.starts, chains=CHAINS, temperatures=TEMPERATURES,
                  target_ess=TARGET_ESS, started=time.strftime('%Y-%m-%d %H:%M')), problems=[])
    done = {r['problem'] for r in res['problems']}
    for n in names:
        if n in done:
            continue
        t = time.time()
        print(f'{n} ...', flush=True)
        try:
            cp = subprocess.run([sys.executable, __file__, a.problems, '--out', a.out, '--one', n, '--threads', str(a.threads),
                                 '--budget', str(a.budget), '--starts', str(a.starts), '--fit-budget', str(a.fit_budget)],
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
        proj = row.get('projected_s')
        print(f'  {row.get("where", row.get("error", ""))}'
              + (f', {row["best_method"]} {proj / 3600:.3g} h{" or more" if row.get("lower_bound") else ""}' if proj else '')
              + f' ({row["wall_s"]:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
