"""Diagnostics for the running pyPESTO chains (pesto_mcmc.py's own monitor stopped at 04:00 on 2026-12-14: it read a
chain's progress file while the chain was rewriting it). Reads with retries; every 10 minutes R-hat and ESS as
before (pesto_mcmc.diag); stops the chains (the 'stop' file) when converged or at the original 36 h limit."""
import sys
sys.path.insert(0, r'C:\Users\hsaur\runs\pesto_check')
import json, os, time, datetime
import numpy as np
from pesto_mcmc import diag, OUT
START = datetime.datetime(2026, 12, 13, 18, 38, 38)
LIMIT = START + datetime.timedelta(hours=36)

def read(f, load):
    for _ in range(10):
        try:
            return load(f)
        except Exception:
            time.sleep(1)
    return None

def log(m): print(time.strftime('%H:%M:%S'), m, flush=True)

names = json.load(open(os.path.join(OUT, 'results.json')))['names']
history = json.load(open(os.path.join(OUT, 'results.json')))['history']
log(f'monitor started; {len(history)} earlier diagnostics kept; limit {LIMIT:%a %H:%M}')
last_diag = 0
while True:
    info = [read(os.path.join(OUT, f'chain{c}.json'), lambda f: json.load(open(f))) for c in range(4)]
    el = (datetime.datetime.now() - START).total_seconds()
    if all(info):
        log(f'iterations per chain {min(i["iterations"] for i in info):,} to {max(i["iterations"] for i in info):,}, {el / 3600:.2f} h')
    conv = False
    if all(info) and time.time() - last_diag >= 600:
        chains = [read(os.path.join(OUT, f'chain{c}.npy'), np.load) for c in range(4)]
        if all(c is not None for c in chains):
            last_diag = time.time()
            d = diag(chains); rh = [x[0] for x in d]; bulk = [x[1] for x in d]; tail = [x[2] for x in d]
            flagged = [names[k] for k, (r, b, t) in enumerate(d) if not (r <= 1.01 and b >= 400 and t >= 400)]
            history.append(dict(seconds=el, iterations=min(i['iterations'] for i in info), max_rhat=float(max(rh)),
                                min_ess_bulk=float(min(bulk)), min_ess_tail=float(min(tail)), flagged=len(flagged)))
            log(f'  diagnostics: max R-hat {max(rh):.4f}, min bulk ESS {min(bulk):.0f}, min tail ESS {min(tail):.0f}, flagged {len(flagged)} of {len(names)}')
            conv = not flagged
            tmp = os.path.join(OUT, 'results.tmp.json')
            json.dump(dict(names=names, history=history, rhat=rh, ess_bulk=bulk, ess_tail=tail, flagged=flagged,
                           q=[[float(np.percentile(np.concatenate([c[len(c) // 2:, k] for c in chains]), p)) for p in (2.5, 50, 97.5)] for k in range(len(names))]),
                      open(tmp, 'w'), indent=1)
            os.replace(tmp, os.path.join(OUT, 'results.json'))
    if conv or datetime.datetime.now() >= LIMIT:
        open(os.path.join(OUT, 'stop'), 'w').close()
        log(('converged' if conv else 'NOT converged, 36 h limit') + f' after {el / 3600:.2f} h; chains told to stop')
        break
    time.sleep(60)
