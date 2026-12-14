"""pyPESTO's adaptive Metropolis on Oliveira with libroadrunner as the simulator, independent of roadrunner_nitro:
4 chains (one process each) all started at the best fit, no tempering, run until converged by roadrunner_nitro's rule
(every parameter: rank-normalised split R-hat <= 1.01, bulk and tail ESS >= 100 per chain; Vehtari et al. 2021, the
same formulas ported) on the second half of each chain, or 36 h. pyPESTO keeps every draw; its trace lists are
replaced by a stand-in that reports the full length (the adaptation counts iterations by it) and keeps a thinned copy
(every k-th draw, k doubling when 250 000 are kept). Progress once a minute, diagnostics every 10 minutes."""
import json, os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import Process
OUT = r'C:\Users\hsaur\runs\pesto_mcmc'
LIMIT_S, CHUNK, CAP = 36 * 3600, 20000, 250000

class Tail:
    """len() and [-1] like the full trace list; keeps every k-th entry (k doubling at CAP)."""
    def __init__(self, first):
        self.n, self.last, self.k, self.kept = 1, first, 1, [first]
    def append(self, v):
        self.n += 1; self.last = v
        if self.n % self.k == 0:
            self.kept.append(v)
            if len(self.kept) > CAP:
                self.kept = self.kept[1::2]; self.k *= 2
    def __len__(self): return self.n
    def __getitem__(self, i):
        if i == -1: return self.last
        raise IndexError('only the last entry is kept')
    def __setitem__(self, i, v):
        if i != -1: raise IndexError('only the last entry can be set')
        self.last = v

def chain(c, x0):
    import petab.v1 as petab
    from pypesto.petab import PetabImporter
    import pypesto.sample as sample
    prob = PetabImporter(petab.Problem.from_yaml(r'C:\Users\hsaur\bmp\problems\Oliveira_NatCommun2021\v1\problem.yaml'),
                         simulator_type='roadrunner').create_problem()
    s = sample.AdaptiveMetropolisSampler(options={'show_progress': False})
    s.initialize(prob, np.asarray(x0))
    s.trace_x, s.trace_neglogpost, s.trace_neglogprior = Tail(s.trace_x[0]), Tail(s.trace_neglogpost[0]), Tail(s.trace_neglogprior[0])
    while not os.path.exists(os.path.join(OUT, 'stop')):
        s.sample(CHUNK)
        np.save(os.path.join(OUT, f'chain{c}.tmp.npy'), np.asarray(s.trace_x.kept))
        os.replace(os.path.join(OUT, f'chain{c}.tmp.npy'), os.path.join(OUT, f'chain{c}.npy'))
        json.dump(dict(iterations=s.trace_x.n - 1, thin=s.trace_x.k), open(os.path.join(OUT, f'chain{c}.json'), 'w'))

def normal_quantile(p):
    from scipy.stats import norm
    return norm.ppf(p)

def rank_normalise(ch):
    from scipy.stats import rankdata
    a = np.concatenate(ch); r = rankdata(a, method='average')
    z = normal_quantile((r - 0.375) / (len(a) + 0.25))
    out, i = [], 0
    for c in ch: out.append(z[i:i + len(c)]); i += len(c)
    return out

def rhat_of(ch):
    m, n = len(ch), len(ch[0]); means = np.array([c.mean() for c in ch])
    w = np.mean([c.var(ddof=1) for c in ch]); b = n * means.var(ddof=1)
    if not w > 0: return np.inf if b > 0 else 1.0
    return np.sqrt(((n - 1) / n * w + b / n) / w)

def ess_of(ch):
    m, n = len(ch), len(ch[0])
    if n < 4: return float(m * n)
    acov = []
    for c in ch:
        x = c - c.mean(); f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[:n] / n; acov.append(a)
    acov = np.array(acov); means = np.array([c.mean() for c in ch])
    w = np.mean(acov[:, 0] * n / (n - 1)); var_plus = w * (n - 1) / n + (means.var(ddof=1) if m > 1 else 0)
    if not var_plus > 0: return 0.0
    rho = 1 - (w - acov.mean(axis=0)) / var_plus; rho[0] = 1
    t, s, prev = 0, 0.0, np.inf
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0: break
        p = min(p, prev); s += p; prev = p; t += 2
    tau = -1 + 2 * s
    return float(min(m * n / tau, m * n * np.log10(m * n))) if tau > 0 else float(m * n * np.log10(m * n))

def diag(chains):
    """(R-hat, bulk ESS, tail ESS) per parameter on the second half of each chain, as roadrunner_nitro computes them."""
    n = min(len(c) for c in chains); h = n // 2
    res = []
    for k in range(chains[0].shape[1]):
        cs = [c[n - h:, k] for c in chains]
        split = [x for c in cs for x in (c[:len(c) // 2], c[len(c) - len(c) // 2:])]
        z = rank_normalise(split); med = np.median(np.concatenate(split))
        rh = max(rhat_of(z), rhat_of(rank_normalise([np.abs(c - med) for c in split])))
        bulk = ess_of(z)
        allv = np.sort(np.concatenate(split)); q = [allv[int(0.05 * (len(allv) - 1))], allv[int(0.95 * (len(allv) - 1))]]
        tail = min(ess_of([(c <= t).astype(float) for c in split]) for t in q)
        res.append((rh, bulk, tail))
    return res

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    th = json.load(open(r'C:\Users\hsaur\runs\pesto_check\data\theta.json'))
    import petab.v1 as petab
    from pypesto.petab import PetabImporter
    prob = PetabImporter(petab.Problem.from_yaml(r'C:\Users\hsaur\bmp\problems\Oliveira_NatCommun2021\v1\problem.yaml'), simulator_type='roadrunner').create_problem()
    names = [prob.x_names[i] for i in prob.x_free_indices]
    x0 = [dict(zip(th['ids'], th['theta']))[n] for n in names]
    log(f'pyPESTO {__import__("pypesto").__version__} adaptive Metropolis + libroadrunner, Oliveira, 4 chains from the best fit; objective there {prob.objective(np.array(x0)):.4f}')
    ps = [Process(target=chain, args=(c, x0)) for c in range(4)]
    for p in ps: p.start()
    t0, last_diag, history = time.time(), time.time(), []
    while True:
        time.sleep(60)
        info = [json.load(open(os.path.join(OUT, f'chain{c}.json'))) if os.path.exists(os.path.join(OUT, f'chain{c}.json')) else None for c in range(4)]
        el = time.time() - t0
        if all(info):
            log(f'iterations per chain {min(i["iterations"] for i in info):,} to {max(i["iterations"] for i in info):,}, {el / 3600:.2f} h')
        conv = False
        if all(info) and time.time() - last_diag >= 600:
            last_diag = time.time()
            chains = [np.load(os.path.join(OUT, f'chain{c}.npy')) for c in range(4)]
            d = diag(chains); rh = [x[0] for x in d]; bulk = [x[1] for x in d]; tail = [x[2] for x in d]
            flagged = [names[k] for k, (r, b, t) in enumerate(d) if not (r <= 1.01 and b >= 400 and t >= 400)]
            history.append(dict(seconds=el, iterations=min(i['iterations'] for i in info), max_rhat=float(max(rh)), min_ess_bulk=float(min(bulk)),
                                min_ess_tail=float(min(tail)), flagged=len(flagged)))
            log(f'  diagnostics: max R-hat {max(rh):.4f}, min bulk ESS {min(bulk):.0f}, min tail ESS {min(tail):.0f}, flagged {len(flagged)} of {len(names)}')
            conv = not flagged
            json.dump(dict(names=names, history=history, rhat=rh, ess_bulk=bulk, ess_tail=tail, flagged=flagged,
                           q=[[float(np.percentile(np.concatenate([c[len(c) // 2:, k] for c in chains]), p)) for p in (2.5, 50, 97.5)] for k in range(len(names))]),
                      open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
        if conv or el >= LIMIT_S:
            open(os.path.join(OUT, 'stop'), 'w').close()
            for p in ps: p.join()
            log(('converged' if conv else 'NOT converged, 36 h limit') + f' after {el / 3600:.2f} h')
            break
