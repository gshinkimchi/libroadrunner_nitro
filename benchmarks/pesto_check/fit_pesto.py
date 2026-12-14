"""pyPESTO + libroadrunner: each data set fitted once from the fit's parameters with scipy L-BFGS-B (finite-difference
gradients); value, why it stopped, evaluations, and the fit's parameters' objective on that data. Then (--multistart)
50 starts on the real data."""
import json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Pool
root = r'C:\Users\hsaur\runs\pesto_check\data'

def problem(yaml):
    import petab.v1 as petab
    from pypesto.petab import PetabImporter
    import pypesto
    prob = PetabImporter(petab.Problem.from_yaml(yaml), simulator_type='roadrunner').create_problem()
    prob.objective = pypesto.objective.FD(prob.objective)
    return prob

def one(b):
    import pypesto, pypesto.optimize as optimize
    th = json.load(open(os.path.join(root, 'theta.json')))
    prob = problem(os.path.join(root, f'rep_{b:03d}', 'problem.yaml'))
    names = [prob.x_names[i] for i in prob.x_free_indices]
    x0 = np.array([dict(zip(th['ids'], th['theta']))[n] for n in names])
    f_theta = float(prob.objective(x0))
    t = time.time()
    xf = np.array(prob.x_fixed_vals_full if False else prob.get_full_vector(x0, prob.x_fixed_vals), dtype=float)
    prob.set_x_guesses(xf[None, :])
    r = optimize.minimize(prob, optimizer=optimize.ScipyOptimizer(method='L-BFGS-B', options={'maxiter': 1000}),
                          n_starts=1, progress_bar=False)
    o = r.optimize_result.list[0]
    return dict(rep=b, value=float(o.fval), value_theta=f_theta, message=str(o.message), exitflag=o.exitflag,
                nfev=int(o.n_fval), seconds=time.time() - t, x=[float(v) for v in o.x[prob.x_free_indices]] if len(o.x) > len(names) else [float(v) for v in o.x])

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        r = one(0); print({k: v for k, v in r.items() if k != 'x'}); sys.exit()
    t0, last, res = time.time(), time.time(), []
    with Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(one, range(100))):
            res.append(r)
            if time.time() - last >= 60 or k == 99:
                last = time.time(); print(time.strftime('%H:%M:%S'), f'pyPESTO: {k + 1} of 100 fitted, {time.time() - t0:.0f} s', flush=True)
            json.dump(sorted(res, key=lambda r: r['rep']), open(r'C:\Users\hsaur\runs\pesto_check\pesto.json', 'w'))
    print('done', flush=True)
