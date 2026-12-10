import sys, json, numpy as np
from gb import *; from model import *
BLOCKS=("lags","level","vol","cmplx"); LL=48; LAMS=[1e-6,1e-5,1e-4,1e-3,1e-2]
def run(name):
    cfg,segs=load(name); M=cfg["max_length_input"]; H=12; Lr=cfg["linreg"]["in_len"]; out=[]
    for seed in range(10,20):
        sp,mt=split(cfg,segs,seed); tr=np.concatenate(sp["train"]); mu,sd=tr.mean(),tr.std()
        Xl,Yl,_=windows(sp["train"],mt["train"],Lr,H); Wl=np.linalg.lstsq(np.c_[Xl,np.ones(len(Xl))],Yl,rcond=None)[0]
        Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H); F,last=features(Xtr,mu,sd,LL,BLOCKS); r=Ridge().fit(F,(Ytr-mu)/sd-last)
        Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=H//2,start=M); Fv,lv=features(Xva,mu,sd,LL,BLOCKS); best=(np.inf,None)
        for lam in LAMS:
            e=(((Fv@r.solve(lam).W+lv)*sd+mu-Yva)**2).mean()
            if e<best[0]: best=(e,lam)
        W=r.solve(best[1]).W; row=dict(seed=seed,lam=best[1])
        for k in ("test","ood"):
            X,Y,_=windows(sp[k],mt[k],M,H,stride=H//2,start=M)
            El=np.c_[X[:,-Lr:],np.ones(len(X))]@Wl-Y; Ft,lt=features(X,mu,sd,LL,BLOCKS); Eo=(Ft@W+lt)*sd+mu-Y; Ep=X[:,-1:]-Y
            for nm,E in (("lin",El),("ours",Eo),("pers",Ep)):
                row[f"{k}_{nm}_mse"]=float((E**2).mean()); row[f"{k}_{nm}_mae"]=float(np.abs(E).mean())
        out.append(row); print(name,seed,{k:round(v,2) for k,v in row.items() if 'mse' in k},flush=True)
    import os; os.makedirs("results",exist_ok=True); json.dump(out,open(f"results/bench_{name}.json","w"))
    A=lambda k:np.array([r[k] for r in out])
    for k,lab in (("test","ID "),("ood","OOD")):
        print(f"{name} {lab}: linear MSE {A(k+'_lin_mse').mean():.2f}±{A(k+'_lin_mse').std():.2f} MAE {A(k+'_lin_mae').mean():.3f} | OURS MSE {A(k+'_ours_mse').mean():.2f}±{A(k+'_ours_mse').std():.2f} MAE {A(k+'_ours_mae').mean():.3f} | gain {100*(1-A(k+'_ours_mse').mean()/A(k+'_lin_mse').mean()):+.2f}%  seeds won {int((A(k+'_ours_mse')<A(k+'_lin_mse')).sum())}/10")
for n in sys.argv[1:]: run(n)
