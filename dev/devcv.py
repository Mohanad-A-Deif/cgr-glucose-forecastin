import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sys, numpy as np, pandas as pd
from scipy import stats
from gb import *; from model import *
LAMS=[1e-6,1e-4,1e-2]
def run(name, seed=0, L=48, K=5):
    cfg,segs=load(name); M=cfg["max_length_input"]; H=12
    sp,mt=split(cfg,segs,seed)
    ser=sp["train"]+sp["val"]; pid=mt["train"]+mt["val"]
    tr=np.concatenate(sp["train"]); mu,sd=tr.mean(),tr.std()
    X,Y,P=windows(ser,pid,M,H,stride=3)
    up=np.unique(P); rng=np.random.default_rng(0); rng.shuffle(up); fmap={p:i%K for i,p in enumerate(up)}; fo=np.array([fmap[p] for p in P])
    print(f"== {name}: dev windows {len(X)} subjects {len(up)} (test subjects/segments untouched)",flush=True)
    def cv(blocks):
        F,last=features(X,mu,sd,L,blocks); T=(Y-mu)/sd-last; e=np.zeros(len(X))
        for k in range(K):
            te=fo==k; va=fo==(k+1)%K; trn=~te&~va
            r=Ridge().fit(F[trn],T[trn]); best=(np.inf,None)
            for lam in LAMS:
                v=((F[va]@r.solve(lam).W-T[va])**2).mean()
                if v<best[0]: best=(v,lam)
            W=Ridge().fit(F[~te],T[~te]).solve(best[1]).W; e[te]=((F[te]@W-T[te])**2).mean(1)*sd**2
        return e
    res={}
    for b in (("lags",),("lags","level"),("lags","level","placebo"),("lags","level","vol"),("lags","level","cmplx"),("lags","level","zone"),("lags","level","vol","cmplx"),("lags","level","vol","cmplx","zone")):
        res[b]=cv(b)
    def line(b,ref):
        e=res[b]; r=res[ref]; pp=pd.Series(e).groupby(P).mean(); rp=pd.Series(r).groupby(P).mean(); d=rp-pp
        print(f"  {'+'.join(b):28s} MSE {e.mean():7.2f}  vs {'+'.join(ref):12s}: gain {100*(1-e.mean()/r.mean()):+.2f}%  win {100*(d>0).mean():.0f}%  p={stats.wilcoxon(rp,pp).pvalue:.1e}",flush=True)
    print(f"  lags (plain linear, L={L})      MSE {res[('lags',)].mean():7.2f}")
    line(("lags","level"),("lags",))
    for b in list(res)[2:]: line(b,("lags","level"))
    line(("lags","level","vol","cmplx"),("lags","level","vol"))
    line(("lags","level","vol","cmplx","zone"),("lags",))
for n in sys.argv[1:]: run(n)
