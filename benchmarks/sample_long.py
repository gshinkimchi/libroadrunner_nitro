"""A long posterior sample of a PEtab benchmark problem, in chunks, saved after each (for Theo runs).

    python benchmarks/sample_long.py PROBLEMS NAME OUT.json [--method nuts] [--warmup 1000] [--n 2000]
        [--chunk 250] [--target-accept 0.8] [--max-depth 10] [--chains 4] [--starts 50] [--threads 0]

Fits first (multistart, seed 1), then samples from the fit's optima: warm-up plus the first chunk, then
SampleResult.continue_ chunk by chunk (identical to one run of the total length). After each chunk OUT.json holds the
result so far (SampleResult.to_json plus timing) and one summary line is printed.
"""
import argparse
import json
import time
import warnings

import numpy as np

from roadrunner_nitro import fit

a = argparse.ArgumentParser()
a.add_argument('problems')
a.add_argument('name')
a.add_argument('out')
a.add_argument('--method', default='nuts')
a.add_argument('--warmup', type=int, default=1000)
a.add_argument('--n', type=int, default=2000)
a.add_argument('--chunk', type=int, default=250)
a.add_argument('--target-accept', type=float, default=0.8)
a.add_argument('--max-depth', type=int, default=10)
a.add_argument('--chains', type=int, default=4)
a.add_argument('--starts', type=int, default=50)
a.add_argument('--threads', type=int, default=0)
o = a.parse_args()

p = fit.Problem.from_petab(f'{o.problems}/{o.name}/v1/problem.yaml')
t0 = time.time()
r = p.fit(n_starts=o.starts, seed=1, threads=o.threads)
t_fit = time.time() - t0
print(f'{o.name}: optimum {r.value[0]:.6f} ({t_fit:.0f} s)', flush=True)

t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    s = p.sample(n=min(o.chunk, o.n), chains=o.chains, start=r, seed=1, threads=o.threads, method=o.method,
                 warmup=o.warmup, max_depth=o.max_depth, target_accept=o.target_accept)
    for x in w:
        print('warning:', x.message, flush=True)
while True:
    d = json.loads(s.to_json())
    d.update(problem=o.name, optimum=float(r.value[0]), seconds_fit=t_fit, seconds_sample=time.time() - t0,
             options=vars(o))
    with open(o.out, 'w', encoding='utf-8') as f:
        json.dump(d, f)
    print(f'{s.iterations} draws, {time.time() - t0:.0f} s: R-hat max {np.max(s.rhat):.3f}, ESS bulk min '
          f'{np.min(s.ess_bulk):.0f}, flagged {len(s.flagged)}/{len(s.ids)}, divergences {sum(s.divergences)}, '
          f'tree depth {np.mean(s.mean_tree_depth):.1f}', flush=True)
    if s.iterations >= o.n:
        break
    s = s.continue_(min(o.chunk, o.n - s.iterations))
print(s, flush=True)
