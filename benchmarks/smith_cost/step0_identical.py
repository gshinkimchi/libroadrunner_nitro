"""Smith at the fit: objective, gradient and residual Jacobian, and their times, one thread. Run once with the
installed engine and once with the scratch build (PYTHONPATH), and compare the saved arrays."""
# Results: benchmarks/results (see its README). Run: python benchmarks/smith_cost/step0_identical.py PROBLEM_YAML OUT.npz  (once per engine; compare the files)
import os, sys, time
os.environ['RAYON_NUM_THREADS'] = '1'
import numpy as np
from roadrunner_nitro import fit
import roadrunner_nitro

p = fit.Problem.from_petab(sys.argv[1])
th = np.asarray([-3.444317453481175, 6.076764669006922, -0.7162339490220829, -3.6935805911703716, 1.898133106036294,
                 1.1989327886270864, -2.0579919471174137, -7.299437735192532, -3.585026652157624, 0.8640521286036938,
                 -3.6537579766677197, -4.301029996058698, -5.498044940333536, -4.301029995869924, -1.2218487497292783,
                 -4.2095303572012535, 0.4447216395266952, -2.2487533504420285, -2.742758092705362, -0.6679775126933485,
                 -0.7766810067747922, -1.5969015529761992, -1.447869156463523, -3.9999999997895523, -3.1264814532133993])
ts = []
for _ in range(3):
    t = time.perf_counter(); v, g = p.gradient(th); ts.append(time.perf_counter() - t)
y, dy = p.residual_jacobian(th)
print(os.path.dirname(roadrunner_nitro.__file__))
print('objective %.10f, gradient %.3f s (min of 3)' % (v, min(ts)))
np.savez(sys.argv[2], v=v, g=np.asarray(g), dy=np.asarray(dy) if dy is not None else np.zeros(0))
