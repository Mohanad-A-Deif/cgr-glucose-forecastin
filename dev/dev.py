import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sys, numpy as np, itertools
from gb import *; from model import *
LAMS=[1e-6,1e-5,1e-4,1e-3,1e-2,1e-1]
def run(name, seed=0):
    cfg,segs=load(name); M=cfg["max_length_input"]; H=12
    sp,mt=split(cfg,segs,seed)
    tr=np.concatenate(sp["train"]); mu,sd=tr.mean(),tr.std()
    Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H,stride=2); Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=H//2,start=M)
    print(f"== {name} seed {seed}: train {len(Xtr)} val {len(Xva)}",flush=True)
    def ev(L,blocks):
        F,last=features(Xtr,mu,sd,L,blocks); T=(Ytr-mu)/sd-last; r=Ridge().fit(F,T)
        Fv,lv=features(Xva,mu,sd,L,blocks); best=(np.inf,None)
        for lam in LAMS:
            e=(((Fv@r.solve(lam).W+lv)*sd+mu-Yva)**2).mean()
            if e<best[0]: best=(e,lam)
        return best
    base=None
    for L in (12,24,48,84,144):
        e,lam=ev(L,("lags",)); print(f"lags L={L:3d}: val MSE {e:.2f} (lam {lam})"); base=min(base or 1e9,e)
    for L in (12,24,48):
        for blocks in (("lags","level"),("lags","level","vol"),("lags","level","cmplx"),("lags","level","zone"),("lags","level","vol","zone"),("lags","level","vol","cmplx","zone")):
            e,lam=ev(L,blocks); print(f"L={L:3d} {'+'.join(blocks[1:]):22s}: val MSE {e:.2f}  ({100*(1-e/base):+.2f}% vs best plain linear; lam {lam})",flush=True)
for n in sys.argv[1:]: run(n)
