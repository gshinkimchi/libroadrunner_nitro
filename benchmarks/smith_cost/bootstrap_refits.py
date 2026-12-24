"""Where a Smith_BMCSystBiol2013 bootstrap refit spends its time.

A: 12 parametric bootstrap replicates (seed 1, as the TyComputer run: the same replicates), 12 threads: time, why
   each fit stopped, how far its objective fell below the fit's parameters' objective on its data, how far each
   parameter moved.
B: single local fits on the original data from the best fit moved a little (0.05 in log10 per parameter, 3
   draws), one thread each, run side by side, with default tolerances and looser ones: evaluations, Jacobians,
   iterations, time, and the objective's path (when it came within 0.01 and 0.1 of where it ended).
Prints progress at least once a minute.
"""
# Results: benchmarks/results (see its README). Run: theo.ps1 start NAME benchmarks/smith_cost/bootstrap_refits.py %BMP% %RUN%\results.json  (its part B failed: one Problem used from 9 threads; see stopping_tolerance.py)
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from roadrunner_nitro import fit

BMP, OUT = sys.argv[1], sys.argv[2]
THETA = [-3.444317453481175, 6.076764669006922, -0.7162339490220829, -3.6935805911703716, 1.898133106036294,
         1.1989327886270864, -2.0579919471174137, -7.299437735192532, -3.585026652157624, 0.8640521286036938,
         -3.6537579766677197, -4.301029996058698, -5.498044940333536, -4.301029995869924, -1.2218487497292783,
         -4.2095303572012535, 0.4447216395266952, -2.2487533504420285, -2.742758092705362, -0.6679775126933485,
         -0.7766810067747922, -1.5969015529761992, -1.447869156463523, -3.9999999997895523, -3.1264814532133993]
T0 = time.time()
state = {'phase': 'loading'}


def log(msg):
    print(time.strftime('%H:%M:%S') + ' [%7.0f s] ' % (time.time() - T0) + msg, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log('  ... ' + state['phase'])


threading.Thread(target=heartbeat, daemon=True).start()
p = fit.Problem.from_petab(os.path.join(BMP, 'Smith_BMCSystBiol2013', 'v1', 'problem.yaml'))
theta = np.asarray(THETA)
lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
ids = list(p.free_ids)
log('objective at the fit %.6f (TyComputer: 20922.144043)' % p.objective(theta))
res = {'theta': THETA}

# A: bootstrap replicates
state['phase'] = 'A: bootstrap, 12 replicates on 12 threads'
done = []


def cb(finished, total, best):
    done.append(time.time() - tA)
    log('  A: replicates finished %d of %d' % (finished, total))


tA = time.time()
bs = p.bootstrap(theta, kind='parametric', n=12, seed=1, threads=12, callback=cb)
tA = time.time() - tA
x = np.asarray(bs.x)
moved = np.abs(x - theta)
at_bound = (np.abs(x - lo) < 1e-6) | (np.abs(x - hi) < 1e-6)
rows = []
for i in range(len(bs.value)):
    rows.append(dict(value=float(bs.value[i]), value_theta=float(bs.value_theta[i]),
                     drop=float(bs.value_theta[i] - bs.value[i]), used=bool(bs.converged[i]),
                     message=str(bs.message[i]), max_move=float(moved[i].max()),
                     params_moved_over_0_1=int((moved[i] > 0.1).sum()), at_bound=int(at_bound[i].sum())))
    log('  A rep %2d: drop %.3f, max move %.3f (log10), %d moved > 0.1, %d at a bound; %s'
        % (i, rows[-1]['drop'], rows[-1]['max_move'], rows[-1]['params_moved_over_0_1'], rows[-1]['at_bound'],
           rows[-1]['message']))
per_param = {ids[k]: float(np.median(moved[:, k])) for k in range(len(theta))}
log('A: %.0f s for 12 replicates on 12 threads; finish times %s' % (tA, ' '.join('%.0f' % t for t in done)))
log('A: median move per parameter (log10): ' + ', '.join('%s %.3f' % kv for kv in per_param.items()))
res['A'] = dict(seconds=tA, finish_times=done, replicates=rows, median_move=per_param)
json.dump(res, open(OUT, 'w'), indent=1)

# B: single fits from near the fit, default and looser tolerances
rng = np.random.default_rng(7)
starts = [np.clip(theta + rng.normal(0, 0.05, len(theta)), lo, hi) for _ in range(3)]
tols = [('default', dict()), ('1e-6', dict(ftol=1e-6, xtol=1e-6)), ('1e-4', dict(ftol=1e-4, xtol=1e-4))]
jobs = [(s, name, kw) for s in range(3) for name, kw in tols]
paths = {}


def run(job):
    s, name, kw = job
    key = 'start %d, tol %s' % (s, name)
    path = []
    t = time.time()

    def on_eval(start, nfev, value):
        path.append((time.time() - t, int(nfev), float(value)))

    f = p.fit(n_starts=1, seed=1, threads=1, x0=starts[s], callback=None, on_eval=on_eval, **kw)
    dt = time.time() - t
    final = float(f.best_value)
    finite = [q for q in path if np.isfinite(q[2])]

    def first_within(d):
        for q in finite:
            if q[2] <= final + d:
                return q[0], q[1]
        return None, None

    r = dict(seconds=dt, final=final, start_value=float(p.objective(starts[s])), nfev=int(f.nfev[0]),
             njev=int(f.njev[0]), nit=int(f.nit[0]), message=str(f.message[0]), evals_logged=len(path),
             within_0_1=first_within(0.1), within_0_01=first_within(0.01))
    log('  B %s: %.0f s, final %.4f, nfev %d, njev %d, nit %d; within 0.1 at %s, 0.01 at %s; %s'
        % (key, dt, final, r['nfev'], r['njev'], r['nit'], r['within_0_1'], r['within_0_01'], r['message']))
    paths[key] = path
    return key, r


state['phase'] = 'B: 9 single fits side by side (3 starts x 3 tolerances)'
log(state['phase'])
with ThreadPoolExecutor(max_workers=9) as ex:
    res['B'] = dict(ex.map(run, jobs))
res['B_paths'] = paths
json.dump(res, open(OUT, 'w'))
state['phase'] = 'done'
log('done; results in ' + OUT)
