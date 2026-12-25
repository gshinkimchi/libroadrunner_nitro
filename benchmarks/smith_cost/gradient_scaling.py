"""Smith: gradient cost against the number of free parameters (the rest fixed at the fit), one thread."""
# Results: benchmarks/results (see its README). Run: python benchmarks/smith_cost/gradient_scaling.py BMP/Smith_BMCSystBiol2013/v1 WORKDIR
import os, shutil, sys, time
os.environ['RAYON_NUM_THREADS'] = '1'
import numpy as np
from roadrunner_nitro import fit

SRC = sys.argv[1]  # .../Smith_BMCSystBiol2013/v1
WORK = sys.argv[2]
THETA = [-3.444317453481175, 6.076764669006922, -0.7162339490220829, -3.6935805911703716, 1.898133106036294,
         1.1989327886270864, -2.0579919471174137, -7.299437735192532, -3.585026652157624, 0.8640521286036938,
         -3.6537579766677197, -4.301029996058698, -5.498044940333536, -4.301029995869924, -1.2218487497292783,
         -4.2095303572012535, 0.4447216395266952, -2.2487533504420285, -2.742758092705362, -0.6679775126933485,
         -0.7766810067747922, -1.5969015529761992, -1.447869156463523, -3.9999999997895523, -3.1264814532133993]
full = fit.Problem.from_petab(os.path.join(SRC, 'problem.yaml'))
ids = list(full.free_ids)
best = dict(zip(ids, THETA))
lines = open(os.path.join(SRC, 'parameters.tsv')).read().splitlines()
head = lines[0].split('\t')
ci, cn, ce, cs = head.index('parameterId'), head.index('nominalValue'), head.index('estimate'), head.index('parameterScale')


def problem_with(keep):
    d = os.path.join(WORK, 'n%d' % len(keep))
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(SRC):
        if f != 'parameters.tsv':
            shutil.copy(os.path.join(SRC, f), d)
    out = [lines[0]]
    for ln in lines[1:]:
        c = ln.split('\t')
        if c[ci] in best:
            v = best[c[ci]]
            c[cn] = repr(10 ** v if c[cs] == 'log10' else (np.exp(v) if c[cs] == 'log' else v))  # fixed at the fit
            c[ce] = '1' if c[ci] in keep else '0'
        out.append('\t'.join(c))
    open(os.path.join(d, 'parameters.tsv'), 'w', newline='\n').write('\n'.join(out) + '\n')
    return fit.Problem.from_petab(os.path.join(d, 'problem.yaml'))


def tmin(f, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts), float(np.median(ts))


th = np.asarray(THETA)
o = tmin(lambda: full.objective(th), 5)
print('full problem: objective %.4f, %.3f s (min) %.3f (median)' % (full.objective(th), *o), flush=True)
for n in (1, 5, 12, 25):
    keep = ids[:n]
    p = problem_with(keep)
    x = np.asarray([best[k] for k in p.free_ids])
    ob = tmin(lambda: p.objective(x), 5)
    g = tmin(lambda: p.gradient(x), 3)
    print('%2d free: objective %.4f in %.3f s; gradient %.3f s min, %.3f median = %.1f objectives'
          % (n, p.objective(x), ob[0], g[0], g[1], g[0] / ob[0]), flush=True)
