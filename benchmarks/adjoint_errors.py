# Results: benchmarks/results (see its README). Run: python benchmarks/adjoint_errors.py NAME...  (problems under ./bmp; per-entry relative error of the adjoint gradient)
import numpy as np, time, sys
from roadrunner_nitro import fit
for n in sys.argv[1:]:
    p=fit.Problem.from_petab('bmp/%s/v1/problem.yaml'%n)
    lo,hi=(np.asarray(b,float) for b in p.bounds); x=np.clip(np.asarray(p.nominal,float)+0.1,lo,hi)
    gf=np.asarray(p.gradient(x)[1]); p.gradient_method='adjoint'
    t=time.perf_counter(); ga=np.asarray(p.gradient(x)[1]); ta=time.perf_counter()-t
    ch=(ga!=gf)&(gf!=0); rel=np.abs(ga-gf)[ch]/np.abs(gf[ch])
    print('%-26s median %.1e 90%% %.1e max %.1e  adjoint %.2f s'%(n,np.median(rel),np.percentile(rel,90),rel.max(),ta), flush=True)
