"""Time one Smith_BMCSystBiol2013 simulation (one objective evaluation = all its conditions) on one thread."""
# Results: benchmarks/results (see its README). Run: python benchmarks/smith_cost/time_simulation.py BMP  (BMP: the collection's problems folder; one thread)
import os, sys, time
import numpy as np
os.environ.setdefault('RAYON_NUM_THREADS', '1')
from roadrunner_nitro import fit

path = os.path.join(sys.argv[1], 'Smith_BMCSystBiol2013', 'v1', 'problem.yaml')
p = fit.Problem.from_petab(path)
lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
x_nom = np.clip(np.asarray(p.nominal, dtype=float), lo, hi)
print('parameters', len(x_nom), flush=True)


def timed(f, x, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); v = f(x); ts.append(time.perf_counter() - t)
    return ts, v


ts, v = timed(p.objective, x_nom, 5)
print('objective at published parameters: %.6g; seconds per evaluation: %s' % (v, ' '.join('%.3f' % t for t in ts)), flush=True)
ts, g = timed(p.gradient, x_nom, 3)
print('gradient seconds: %s' % ' '.join('%.3f' % t for t in ts), flush=True)
rng = np.random.default_rng(1)
for k in range(5):
    x = lo + rng.random(len(lo)) * (hi - lo)
    t = time.perf_counter(); v = p.objective(x); dt = time.perf_counter() - t
    print('random point %d: objective %.6g, %.3f s' % (k, v, dt), flush=True)
