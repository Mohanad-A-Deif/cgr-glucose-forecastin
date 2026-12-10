import sys, numpy as np
from gb import *
name=sys.argv[1]; cfg,segs=load(name); M=cfg["max_length_input"]; H=cfg["length_pred"]; L=cfg["linreg"]["in_len"]
print(name,"segments",len(segs),"subjects",len(set(s["id"] for s in segs)),"points",sum(len(s["gl"]) for s in segs))
res=[]
for seed in range(10,20):
    sp,mt=split(cfg,segs,seed)
    Xtr,Ytr,_=windows(sp["train"],mt["train"],L,H)
    A=np.c_[Xtr,np.ones(len(Xtr))]; W=np.linalg.lstsq(A,Ytr,rcond=None)[0]
    r=[]
    for k in ("test","ood"):
        X,Y,_=windows(sp[k],mt[k],L,H,stride=H//2,start=M)
        E=np.c_[X,np.ones(len(X))]@W-Y; r+= [(E**2).mean(1).mean(), np.abs(E).mean(1).mean()]
    res.append(r)
res=np.array(res); print("mine  ID (MSE,MAE) %.2f %.3f +- %.2f | OOD %.2f %.3f +- %.2f"%(res[:,0].mean(),res[:,1].mean(),res[:,0].std(),res[:,2].mean(),res[:,3].mean(),res[:,2].std()))
