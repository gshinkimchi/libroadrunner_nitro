"""100 parametric data sets for Oliveira from the fit (simulation + normal noise of the fitted size), each written
as a full PEtab problem with only the measurement column changed."""
import json, os, shutil, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from roadrunner_nitro import fit
name = 'Oliveira_NatCommun2021'
src = rf'C:\Users\hsaur\bmp\problems\{name}\v1'
out = r'C:\Users\hsaur\runs\pesto_check\data'
row = next(r for r in json.load(open(r'C:\Users\hsaur\runs\boot_inputs\oliveira.json'))['problems'] if r['problem'] == name)
p = fit.Problem.from_petab(os.path.join(src, 'problem.yaml'))
theta = np.asarray(row['fit']['x'], float)
rt = p.residual_table(theta)
key = lambda c, o, t: (str(c), str(o), round(float(t), 9))
sim = {key(c, o, t): (s, sg) for c, o, t, s, sg in zip(rt.simulationConditionId, rt.observableId, rt.time, rt.simulation, rt.sigma)}
m = pd.read_csv(os.path.join(src, 'measurements.tsv'), sep='\t')
mu = np.array([sim[key(c, o, t)][0] for c, o, t in zip(m.simulationConditionId, m.observableId, m.time)])
sg = np.array([sim[key(c, o, t)][1] for c, o, t in zip(m.simulationConditionId, m.observableId, m.time)])
rng = np.random.default_rng(1)
os.makedirs(out, exist_ok=True)
for b in range(100):
    d = os.path.join(out, f'rep_{b:03d}')
    shutil.copytree(src, d, dirs_exist_ok=True)
    mb = m.copy(); mb['measurement'] = mu + sg * rng.standard_normal(len(mu))
    mb.to_csv(os.path.join(d, 'measurements.tsv'), sep='\t', index=False)
json.dump(dict(theta=list(theta), ids=list(p.free_ids), fit_best=row['fit']['best']), open(os.path.join(out, 'theta.json'), 'w'))
print('wrote 100 data sets; sigma range', sg.min(), sg.max())
