"""Gradient (and residual Jacobian, for least-squares problems) of every PEtab collection problem at its nominal
parameters (clipped to the bounds) and at a point moved 0.1 on each parameter's scale, saved per problem, with the
time of one gradient. Run with two engines and compare the files (compare_grads.py). Logs every problem."""
# Results: benchmarks/results (see its README). Run: theo.ps1 start NAME benchmarks/gradients_all.py %BMP% %RUN%\grads Chen_MSB2009 Froehlich_CellSystems2018  (once per engine)
import json, os, sys, time
import numpy as np
from roadrunner_nitro import fit
import roadrunner_nitro

BMP, OUT = sys.argv[1], sys.argv[2]
SKIP = set(sys.argv[3:])  # problems too large to evaluate here
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
print('engine', os.path.dirname(roadrunner_nitro.__file__), flush=True)
summary = {}
for name in sorted(os.listdir(BMP)):
    y = os.path.join(BMP, name, 'v1', 'problem.yaml')
    if name in SKIP or not os.path.exists(y):
        continue
    t = time.time()
    try:
        p = fit.Problem.from_petab(y)
        lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
        x0 = np.clip(np.asarray(p.nominal, dtype=float), lo, hi)
        x1 = np.clip(x0 + 0.1, lo, hi)
        res = {}
        for tag, x in (('nominal', x0), ('moved', x1)):
            tg = time.time()
            v, g = p.gradient(x)
            res[tag + '_seconds'] = time.time() - tg
            res[tag + '_v'], res[tag + '_g'] = float(v), np.asarray(g, dtype=float)
            if p.least_squares:
                r, j = p.residual_jacobian(x)
                res[tag + '_r'], res[tag + '_j'] = np.asarray(r, dtype=float), np.asarray(j, dtype=float)
        np.savez(os.path.join(OUT, name + '.npz'), **res)
        summary[name] = dict(n_free=len(x0), seconds=res['nominal_seconds'])
        print('%7.0f s  %-45s %3d free  gradient %.3f s' % (time.time() - T0, name, len(x0), res['nominal_seconds']), flush=True)
    except Exception as e:
        summary[name] = dict(error=str(e)[:200])
        print('%7.0f s  %-45s error: %s' % (time.time() - T0, name, str(e)[:120]), flush=True)
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print('done', flush=True)
