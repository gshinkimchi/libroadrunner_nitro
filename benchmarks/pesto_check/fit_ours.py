"""Our engine: each data set fitted once from the fit's parameters (default method); value, why it stopped,
evaluations, and the fit's own parameters' objective on that data."""
import json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from roadrunner_nitro import fit
root = r'C:\Users\hsaur\runs\pesto_check\data'
th = json.load(open(os.path.join(root, 'theta.json'))); theta = np.asarray(th['theta'], float)
res, t0, last = [], time.time(), time.time()
for b in range(100):
    p = fit.Problem.from_petab(os.path.join(root, f'rep_{b:03d}', 'problem.yaml'))
    assert list(p.free_ids) == th['ids']
    t = time.time()
    f = p.fit(n_starts=1, seed=1, threads=1, x0=theta)
    res.append(dict(rep=b, value=float(f.value[0]), value_theta=float(p.objective(theta)), message=f.message[0],
                    converged=bool(f.converged[0]), nfev=int(f.nfev[0]), seconds=time.time() - t, x=[float(v) for v in f.best]))
    if time.time() - last >= 60 or b == 99:
        last = time.time(); print(time.strftime('%H:%M:%S'), f'ours: {b + 1} of 100 fitted, {time.time() - t0:.0f} s', flush=True)
json.dump(res, open(r'C:\Users\hsaur\runs\pesto_check\ours.json', 'w'))
print('done', flush=True)
