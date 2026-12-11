"""Stage 5 gate (spec "Validation gates", established sampler): the posterior of Boehm et al. (2014) sampled by
fit.Problem.sample and by pyPESTO's adaptive parallel tempering, on the same objective and priors.

The same objective by construction: pyPESTO samples roadrunner_nitro's own negative log-likelihood (Problem.objective,
with its gradient), within the problem's bounds on the parameters' scales. Boehm has no priors, so for both samplers
the posterior is the likelihood, uniform within the bounds on those scales; a problem with priors is refused here.
What is compared is the samplers, not the simulators (AMICI is not needed).

    python benchmarks/sample_vs_pypesto.py PROBLEMS_DIR --out results.json [--runs 4] [--n-pypesto 1000000]
        [--n-ours 200000] [--temperatures 6] [--threads 12] [--problem Boehm_JProteomeRes2014]

roadrunner_nitro: one run of 4 chains x `temperatures` from the fit's optima. pyPESTO: `runs` independent runs of
AdaptiveParallelTemperingSampler(AdaptiveMetropolisSampler(), n_chains=temperatures), in parallel processes, each
started at the fit's best point, with pyPESTO's Geweke burn-in; the cold chains after burn-in are pooled.

Per parameter (on its scale): mean, sd, and the 2.5, 25, 50, 75 and 97.5% quantiles of both, and the difference of
each in units of its Monte Carlo standard error. For a quantile q at probability p: sqrt(p (1 - p) / ESS_q) / f(q) per
sample, f the density at q (kernel estimate) and ESS_q the effective sample size of the indicator I(x <= q) (Vehtari et
al. 2021; in a tail usually far below the parameter's own ESS); for the mean, sd * sqrt(1/ESS_a + 1/ESS_b). Effective
sample sizes are computed the same way for both (per chain, Geyer's initial monotone sequence, summed over chains).
The gate passes when every quantile is within 4 standard errors. The mean and sd are reported but not gated: a few
far draws (tempering visits a long, flat valley out to a bound now and then) move them, not the quantiles. Also
reported: the two-sample Kolmogorov-Smirnov distance, wall times, and 2000 draws of each for plots.
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings('ignore')

PROBS = (0.025, 0.25, 0.5, 0.75, 0.975)


def ess_1(x):
    """Effective sample size of one chain: n / (1 + 2 sum rho_k), Geyer's initial monotone sequence."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4 or np.var(x) == 0:
        return 1.0  # a constant chain (stuck, or an indicator it never crosses) says little: count it as one draw
    y = x - x.mean()
    f = np.fft.rfft(y, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (n * np.var(x))
    # pairs Gamma_m = rho_2m + rho_2m+1, positive and non-increasing
    s, prev = 0.0, np.inf
    for m in range(0, n // 2 - 1):
        g = acf[2 * m] + acf[2 * m + 1]
        if g <= 0:
            break
        g = min(g, prev)
        s += g
        prev = g
    tau = max(-1.0 + 2.0 * s, 1.0 / n)
    return float(n / tau)


def ess(chains):
    """ESS per parameter of several chains (list of draws x parameters): summed over chains."""
    return np.array([sum(ess_1(c[:, k]) for c in chains) for k in range(chains[0].shape[1])])


def load(path, name):
    from roadrunner_nitro import fit
    return fit.Problem.from_petab(os.path.join(path, name, 'v1', 'problem.yaml'))


def pypesto_run(args):
    """One pyPESTO run, in its own process: (cold chain after burn-in, burn-in, iterations, seconds)."""
    path, name, x0, n, temps, seed = args
    import pypesto
    import pypesto.sample as ps
    os.environ.setdefault('RAYON_NUM_THREADS', '1')
    p = load(path, name)
    obj = pypesto.Objective(fun=lambda x: float(p.objective(x)), grad=lambda x: np.asarray(p.gradient(x), dtype=float))
    lb, ub = (np.asarray(b, dtype=float) for b in p.bounds)
    prob = pypesto.Problem(objective=obj, lb=lb, ub=ub, x_names=list(p.free_ids))
    np.random.seed(seed)
    sampler = ps.AdaptiveParallelTemperingSampler(internal_sampler=ps.AdaptiveMetropolisSampler(dict(show_progress=False)),
                                                  n_chains=temps, options=dict(show_progress=False))
    t = time.time()
    r = ps.sample(prob, n_samples=n, sampler=sampler, x0=np.asarray(x0, dtype=float))
    sec = time.time() - t
    burn = int(ps.geweke_test(r))
    trace = np.asarray(r.sample_result.trace_x)[0]
    failed = burn >= len(trace) - 1  # Geweke found no point where the chain had settled: drop half, as ours does
    if failed:
        burn = len(trace) // 2
    return trace[burn:, :], burn, failed, sec


def compare(ca, cb):
    """Per parameter: statistics of two samples (lists of chains, draws x parameters) and their differences in units
    of their Monte Carlo standard errors. Quantile errors use the ESS of the indicator I(x <= q) (Vehtari et al.
    2021), which in a tail is usually far below the parameter's own ESS; the mean's uses the parameter's ESS."""
    from scipy.stats import gaussian_kde, ks_2samp
    a, b = np.vstack(ca), np.vstack(cb)
    ess_a, ess_b = ess(ca), ess(cb)
    rows = []
    for k in range(a.shape[1]):
        xa, xb = a[:, k], b[:, k]
        sd = 0.5 * (xa.std() + xb.std())
        row = dict(mean=[float(xa.mean()), float(xb.mean())], sd=[float(xa.std()), float(xb.std())],
                   ess=[float(ess_a[k]), float(ess_b[k])])
        se = sd * np.sqrt(1 / ess_a[k] + 1 / ess_b[k])
        z = {'mean': float((xa.mean() - xb.mean()) / se)}
        ka = gaussian_kde(xa[:: max(1, len(xa) // 20000)])
        kb = gaussian_kde(xb[:: max(1, len(xb) // 20000)])
        qs, eq = [], []
        for pr in PROBS:
            qa, qb = float(np.quantile(xa, pr)), float(np.quantile(xb, pr))
            ea = sum(ess_1((c[:, k] <= qa).astype(float)) for c in ca)
            eb = sum(ess_1((c[:, k] <= qb).astype(float)) for c in cb)
            sa = np.sqrt(pr * (1 - pr) / ea) / max(float(ka(qa)[0]), 1e-300)
            sb = np.sqrt(pr * (1 - pr) / eb) / max(float(kb(qb)[0]), 1e-300)
            qs.append([qa, qb])
            eq.append([float(ea), float(eb)])
            z[f'q{pr:g}'] = float((qa - qb) / np.hypot(sa, sb))
        zq = [abs(v) for key, v in z.items() if key != 'mean']
        row.update(quantiles=qs, ess_quantile=eq, z=z, max_abs_z=float(max(zq)), mean_z=z['mean'],
                   ks=float(ks_2samp(xa, xb).statistic))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('--out', required=True)
    ap.add_argument('--problem', default='Boehm_JProteomeRes2014')
    ap.add_argument('--runs', type=int, default=4)
    ap.add_argument('--n-pypesto', type=int, default=1000000)
    ap.add_argument('--n-ours', type=int, default=200000)
    ap.add_argument('--temperatures', type=int, default=6)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--starts', type=int, default=50)
    a = ap.parse_args()
    import pypesto
    from roadrunner_nitro import __version__ as nitro_version
    p = load(a.problems, a.problem)
    if p.parameter_table().get('objectivePriorType') is not None and \
            p.parameter_table()['objectivePriorType'].notna().any():
        raise SystemExit('this comparison is for problems without priors')
    ids = list(p.free_ids)
    t = time.time()
    f = p.fit(n_starts=a.starts, seed=1, threads=a.threads)
    t_fit = time.time() - t
    print(f'fit: best {f.value[0]:.6f} ({t_fit:.0f} s)', flush=True)

    t = time.time()
    s = p.sample(n=a.n_ours, chains=4, temperatures=a.temperatures, start=f, seed=1, threads=a.threads)
    t_ours = time.time() - t
    ours_chains = [c for c in s.chains]
    print(f'roadrunner_nitro: {t_ours:.0f} s, burn-in {s.burn_in}, max R-hat {np.max(s.rhat):.4f}', flush=True)

    t = time.time()
    jobs = [(a.problems, a.problem, f.best, a.n_pypesto, a.temperatures, 1000 + r) for r in range(a.runs)]
    with Pool(min(a.runs, a.threads)) as pool:
        pp = pool.map(pypesto_run, jobs)
    t_pp = time.time() - t
    pp_chains = [x for x, *_ in pp]
    print(f'pyPESTO: {t_pp:.0f} s wall for {a.runs} runs in parallel; burn-in {[b for _, b, _, _ in pp]} '
          f'(not found: {[f for _, _, f, _ in pp]}); '
          f'{[f"{s_:.0f}" for *_, s_ in pp]} s each', flush=True)

    A, B = np.vstack(ours_chains), np.vstack(pp_chains)
    rows = compare(ours_chains, pp_chains)
    worst = max(r['max_abs_z'] for r in rows)
    passed = worst <= 4.0
    rng = np.random.default_rng(0)
    keep = lambda X: X[rng.choice(len(X), min(2000, len(X)), replace=False)].tolist()  # noqa: E731
    out = dict(meta=dict(problem=a.problem, nitro=nitro_version, pypesto=pypesto.__version__, runs=a.runs,
                         n_pypesto=a.n_pypesto, n_ours=a.n_ours, temperatures=a.temperatures, threads=a.threads,
                         date=time.strftime('%Y-%m-%d %H:%M')),
               best=float(f.value[0]), ids=ids, scales=list(p.scales),
               ours=dict(seconds=t_ours, burn_in=s.burn_in, rhat=[float(v) for v in s.rhat],
                         evaluations=s.evaluations, draws=len(A)),
               pypesto=dict(seconds_wall=t_pp, seconds_each=[float(v) for *_, v in pp], burn_in=[b for _, b, _, _ in pp],
                            burn_in_failed=[bool(f) for _, _, f, _ in pp], iterations=a.n_pypesto, draws=len(B)),
               params=[dict(id=i, **r) for i, r in zip(ids, rows)], max_abs_z=worst, passed=passed,
               draws=dict(ours=keep(A), pypesto=keep(B)))
    with open(a.out, 'w') as fh:
        json.dump(out, fh)
    w = max(len(i) for i in ids)
    print(f'{"parameter":<{w}}  {"mean (ours / pyPESTO)":>25}  {"sd":>17}  ESS ours/pyPESTO  max |z|  KS')
    for i, r in zip(ids, rows):
        print(f'{i:<{w}}  {r["mean"][0]:>12.4f} {r["mean"][1]:>12.4f}  {r["sd"][0]:>8.4f} {r["sd"][1]:>8.4f}  '
              f'{r["ess"][0]:>7.0f} {r["ess"][1]:>7.0f}  {r["max_abs_z"]:>7.2f}  {r["ks"]:.3f}')
    print(f'gate: every quantile within 4 Monte Carlo standard errors: {"PASS" if passed else "FAIL"} '
          f'(largest {worst:.2f})')


if __name__ == '__main__':
    main()
