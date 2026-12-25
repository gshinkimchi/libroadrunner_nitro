"""Smith at the fit: objective, gradient time and accuracy at looser integrator tolerances (one thread)."""
# Results: benchmarks/results (see its README). Run: python benchmarks/smith_cost/integrator_tolerance.py BMP/Smith_BMCSystBiol2013/v1/problem.yaml
import os, sys, time
os.environ['RAYON_NUM_THREADS'] = '1'
import numpy as np
from roadrunner_nitro import fit

p = fit.Problem.from_petab(sys.argv[1])
THETA = np.asarray([-3.444317453481175, 6.076764669006922, -0.7162339490220829, -3.6935805911703716, 1.898133106036294,
         1.1989327886270864, -2.0579919471174137, -7.299437735192532, -3.585026652157624, 0.8640521286036938,
         -3.6537579766677197, -4.301029996058698, -5.498044940333536, -4.301029995869924, -1.2218487497292783,
         -4.2095303572012535, 0.4447216395266952, -2.2487533504420285, -2.742758092705362, -0.6679775126933485,
         -0.7766810067747922, -1.5969015529761992, -1.447869156463523, -3.9999999997895523, -3.1264814532133993])
ref = None
for rtol, atol in [(1e-8, 1e-12), (1e-7, 1e-11), (1e-6, 1e-10), (1e-6, 1e-12), (1e-5, 1e-9)]:
    p._p.rtol, p._p.atol = rtol, atol
    t = time.perf_counter(); v = p.objective(THETA); to = time.perf_counter() - t
    t = time.perf_counter(); gv, g = p.gradient(THETA); tg = time.perf_counter() - t
    g = np.asarray(g)
    if ref is None:
        ref = (v, g)
    rel = np.linalg.norm(g - ref[1]) / np.linalg.norm(ref[1])
    print('rtol %.0e atol %.0e: objective %.6f (%+.2e), %.3f s; gradient %.3f s, relative error %.1e'
          % (rtol, atol, v, v - ref[0], to, tg, rel), flush=True)
