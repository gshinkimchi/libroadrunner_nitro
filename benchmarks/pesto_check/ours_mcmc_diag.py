"""Diagnostic: our Metropolis on Oliveira, as in compare_methods (4 chains from the best fit, no tempering, seed 1),
6M iterations per chain; R-hat/ESS as the engine reports them (its burn-in) and on the second half of each chain with
the formulas used for pyPESTO (pesto_mcmc.diag); quantiles beside pyPESTO's."""
import sys
sys.path.insert(0, r'C:\Users\hsaur\nitro_cb61718')
sys.path.insert(1, r'C:\Users\hsaur\runs\pesto_check')
import json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import roadrunner_nitro
from roadrunner_nitro import fit
from pesto_mcmc import diag
print('using', roadrunner_nitro.__file__, flush=True)
th = json.load(open(r'C:\Users\hsaur\runs\pesto_check\data\theta.json'))
p = fit.Problem.from_petab(r'C:\Users\hsaur\bmp\problems\Oliveira_NatCommun2021\v1\problem.yaml')
N = 6_000_000
t0, last = time.time(), [time.time()]
def cb(done, total, acc):
    if time.time() - last[0] >= 60:
        last[0] = time.time(); print(time.strftime('%H:%M:%S'), f'{done:,} of {total:,} iterations, acceptance {acc:.3f}', flush=True)
    return False
s = p.sample(n=N, chains=4, temperatures=1, start=[th['theta']], seed=1, threads=4, callback=cb)
print(f'{time.time() - t0:.0f} s; iterations {s.iterations:,}, stored draws per chain {s.draws.shape[1]:,} (thin {s.thin}), burn-in {s.burn_in} stored draws, burn_in_failed {s.burn_in_failed}', flush=True)
print(f'engine: max R-hat {np.nanmax(s.rhat):.4f}, min bulk ESS {np.min(s.ess_bulk):.0f}, min tail ESS {np.min(s.ess_tail):.0f}, flagged {len(s.flagged)}', flush=True)
d = diag([s.draws[c] for c in range(s.draws.shape[0])])
print(f'second half: max R-hat {max(x[0] for x in d):.4f}, min bulk ESS {min(x[1] for x in d):.0f}, min tail ESS {min(x[2] for x in d):.0f}, '
      f'flagged {sum(1 for r, b, t in d if not (r <= 1.01 and b >= 400 and t >= 400))}', flush=True)
pe = json.load(open(r'C:\Users\hsaur\runs\pesto_mcmc\results.json'))
pq = dict(zip(pe['names'], pe['q']))
second = np.concatenate([s.draws[c, s.draws.shape[1] // 2:, :] for c in range(s.draws.shape[0])])
print(f'{"parameter":32s} {"R-hat eng":>9s} {"R-hat 2nd":>9s}   ours 2.5/50/97.5 (2nd half)        pyPESTO 2.5/50/97.5', flush=True)
for k, i in enumerate(s.ids):
    q = np.percentile(second[:, k], [2.5, 50, 97.5])
    print(f'{i:32s} {s.rhat[k]:9.4f} {d[k][0]:9.4f}   {q[0]:9.4g} {q[1]:9.4g} {q[2]:9.4g}    {pq[i][0]:9.4g} {pq[i][1]:9.4g} {pq[i][2]:9.4g}', flush=True)
np.save(r'C:\Users\hsaur\runs\ours_mcmc_diag\draws.npy', s.draws)
print('done', flush=True)
