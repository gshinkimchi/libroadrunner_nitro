"""Adjoint against forward gradients on PEtab problems: at the nominal parameters and 0.1 away, the largest
relative difference (to the gradient's norm) and the time of one gradient each way, on `threads` cores."""
# Results: benchmarks/results (see its README). Run: python benchmarks/adjoint_check.py BMP NAME...  (RAYON_NUM_THREADS=1 for one core)
import os, sys, time
os.environ.setdefault('RAYON_NUM_THREADS', '1')
import numpy as np
from roadrunner_nitro import fit

BMP = sys.argv[1]
for name in sys.argv[2:]:
    p = fit.Problem.from_petab(os.path.join(BMP, name, 'v1', 'problem.yaml'))
    lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
    x0 = np.clip(np.asarray(p.nominal, dtype=float), lo, hi)
    for tag, x in (('nominal', x0), ('moved', np.clip(x0 + 0.1, lo, hi))):
        out = {}
        for meth in ('forward', 'adjoint'):
            p.gradient_method = meth
            p.gradient(x)  # warm up (first gradient builds the sensitivity state)
            t = time.perf_counter(); v, g = p.gradient(x); out[meth] = (v, np.asarray(g), time.perf_counter() - t)
        (vf, gf, tf), (va, ga, ta) = out['forward'], out['adjoint']
        rel = np.abs(ga - gf).max() / max(np.abs(gf).max(), 1e-300)
        worst = int(np.argmax(np.abs(ga - gf)))
        print('%-28s %-8s %3d free  objective %s  max |diff| / max |g| %.1e (at %d: %.6g vs %.6g)  forward %.3f s  adjoint %.3f s'
              % (name, tag, len(x), 'same' if va == vf else '%.3g vs %.3g' % (va, vf), rel, worst, ga[worst], gf[worst], tf, ta), flush=True)
