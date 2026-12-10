import sys, json, time, numpy as np, pandas as pd
from scipy import stats
from gb import *; from model import *
FULL=("lags","level","vol","cmplx"); LL=48; H=12; LAMS=[1e-6,1e-5,1e-4,1e-3,1e-2]
VARS={"Linear (lags)":("lags",),"+ level":("lags","level"),"+ level + placebo gates":("lags","level","placebo"),
      "+ level + volatility gates":("lags","level","vol"),"+ level + entropy gates":("lags","level","ent"),
      "+ level + fractal gates":("lags","level","frac"),"+ level + entropy+fractal gates":("lags","level","cmplx"),
      "+ level + entropy+fractal (additive)":("lags","level","cmplx_add"),"+ level + graph diffusion (temporal)":("lags","level","diff0"),
      "+ level + graph diffusion (fracto-entropic)":("lags","level","diffb"),"Full (level + volatility + entropy+fractal)":FULL}
import os; os.makedirs("results",exist_ok=True)
def fit_sel(Ftr,Ttr,Fva,lv,Yva,mu,sd):
    r=Ridge().fit(Ftr,Ttr); best=(np.inf,None)
    for lam in LAMS:
        e=(((Fva@r.solve(lam).W+lv)*sd+mu-Yva)**2).mean()
        if e<best[0]: best=(e,lam)
    return r.solve(best[1]).W
def prep(name,seed):
    cfg,segs=load(name); M=cfg["max_length_input"]; sp,mt=split(cfg,segs,seed); tr=np.concatenate(sp["train"])
    return cfg,M,sp,mt,tr.mean(),tr.std()
def ablate(name):
    rows=[]
    for seed in range(10,20):
        cfg,M,sp,mt,mu,sd=prep(name,seed)
        Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H); Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=6,start=M)
        T={k:windows(sp[k],mt[k],M,H,stride=6,start=M) for k in ("test","ood")}
        for v,b in VARS.items():
            F,last=features(Xtr,mu,sd,LL,b); Fv,lv=features(Xva,mu,sd,LL,b); W=fit_sel(F,(Ytr-mu)/sd-last,Fv,lv,Yva,mu,sd); row=dict(dataset=name,seed=seed,variant=v)
            for k,(X,Y,_) in T.items():
                Ft,lt=features(X,mu,sd,LL,b); E=(Ft@W+lt)*sd+mu-Y; row[k+"_mse"]=float((E**2).mean()); row[k+"_mae"]=float(np.abs(E).mean())
            rows.append(row)
        print(name,seed,"done",flush=True)
    pd.DataFrame(rows).to_csv(f"results/ablation_{name}.csv",index=False)
def cvstats(name,K=5):
    cfg,segs=load(name); M=cfg["max_length_input"]; ser=[s["gl"] for s in segs]; pid=[s["id"] for s in segs]
    allv=np.concatenate(ser); mu,sd=allv.mean(),allv.std()
    X,Y,P=windows(ser,pid,M,H,stride=6); up=np.unique(P); K=min(K,len(up)); rng=np.random.default_rng(0); rng.shuffle(up)
    fmap={p:i%K for i,p in enumerate(up)}; fo=np.array([fmap[p] for p in P]); out={}
    for v,b in VARS.items():
        F,last=features(X,mu,sd,LL,b); T=(Y-mu)/sd-last; e=np.zeros(len(X))
        for k in range(K):
            te=fo==k; va=fo==(k+1)%K; trn=~te&~va; r=Ridge().fit(F[trn],T[trn]); best=(np.inf,None)
            for lam in LAMS:
                q=((F[va]@r.solve(lam).W-T[va])**2).mean()
                if q<best[0]: best=(q,lam)
            W=Ridge().fit(F[~te],T[~te]).solve(best[1]).W; e[te]=((F[te]@W-T[te])**2).mean(1)*sd**2
        out[v]=pd.Series(e).groupby(P).mean()
    pp=pd.DataFrame(out); pp.to_csv(f"results/cv_perpatient_{name}.csv"); rows=[]
    for v in VARS:
        for ref in ("Linear (lags)","+ level","+ level + volatility gates"):
            if v==ref: continue
            d=pp[ref]-pp[v]
            try: p=stats.wilcoxon(pp[ref],pp[v]).pvalue if len(pp)>=10 else np.nan
            except Exception: p=np.nan
            rows.append(dict(dataset=name,variant=v,reference=ref,n_subjects=len(pp),mse=pp[v].mean(),gain_pct=100*(1-pp[v].mean()/pp[ref].mean()),win_pct=100*(d>0).mean(),p_wilcoxon=p))
    pd.DataFrame(rows).to_csv(f"results/cv_stats_{name}.csv",index=False); print(name,"cv done",len(pp),flush=True)
def clarke(ref,pred):
    z=np.full(len(ref),"B",dtype=object)
    A=((ref<=70)&(pred<=70))|(np.abs(pred-ref)<=0.2*ref); z[A]="A"
    E=((ref>180)&(pred<70))|((ref<70)&(pred>180)); z[E]="E"
    C=((ref>=70)&(ref<=290)&(pred>=ref+110))|((ref>=130)&(ref<=180)&(pred<=(7/5)*ref-182)); z[C&~A&~E]="C"
    Dz=((ref>=240)&(pred>=70)&(pred<=180))|((ref<=175/3)&(pred<=180)&(pred>=70))|((ref>=175/3)&(ref<=70)&(pred>=(6/5)*ref)); z[Dz&~A&~E&~C]="D"
    return z
def clinical(name):
    rows=[]; keep={}
    for seed in range(10,20):
        cfg,M,sp,mt,mu,sd=prep(name,seed); Lr=cfg["linreg"]["in_len"]
        Xl,Yl,_=windows(sp["train"],mt["train"],Lr,H); Wl=np.linalg.lstsq(np.c_[Xl,np.ones(len(Xl))],Yl,rcond=None)[0]
        Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H); Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=6,start=M)
        F,last=features(Xtr,mu,sd,LL,FULL); Fv,lv=features(Xva,mu,sd,LL,FULL); W=fit_sel(F,(Ytr-mu)/sd-last,Fv,lv,Yva,mu,sd)
        for k in ("test","ood"):
            X,Y,_=windows(sp[k],mt[k],M,H,stride=6,start=M); Ft,lt=features(X,mu,sd,LL,FULL)
            P={"Persistence":np.repeat(X[:,-1:],H,1),"Linear":np.c_[X[:,-Lr:],np.ones(len(X))]@Wl,"Proposed":(Ft@W+lt)*sd+mu}
            for m,p in P.items():
                row=dict(dataset=name,seed=seed,split=k,model=m,n=len(Y))
                for h in range(H): row[f"rmse_h{h+1}"]=float(np.sqrt(((p[:,h]-Y[:,h])**2).mean()))
                for hm,hi in ((30,5),(60,11)):
                    z=clarke(Y[:,hi],p[:,hi])
                    for zz in "ABCDE": row[f"cega{hm}_{zz}"]=float((z==zz).mean()*100)
                    for nm,thr,lowside in (("hypo",70,True),("hyper",180,False)):
                        t=(Y[:,hi]<thr) if lowside else (Y[:,hi]>thr); q=(p[:,hi]<thr) if lowside else (p[:,hi]>thr)
                        tp=(t&q).sum(); row[f"{nm}{hm}_sens"]=float(tp/max(t.sum(),1)); row[f"{nm}{hm}_prec"]=float(tp/max(q.sum(),1)); row[f"{nm}{hm}_n"]=int(t.sum())
                rows.append(row)
            if seed==10 and k=="test": keep={"X":X,"Y":Y,**{m:p for m,p in P.items()}}
    pd.DataFrame(rows).to_csv(f"results/clinical_{name}.csv",index=False); np.savez_compressed(f"results/examples_{name}.npz",**keep); print(name,"clinical done",flush=True)
def learncurve(name):
    rows=[]
    for seed in range(10,15):
        cfg,M,sp,mt,mu,sd=prep(name,seed); Lr=cfg["linreg"]["in_len"]
        Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H); Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=6,start=M); X,Y,_=windows(sp["test"],mt["test"],M,H,stride=6,start=M)
        rng=np.random.default_rng(seed)
        for n in (500,1000,2000,5000,10000,30000,100000,len(Xtr)):
            if n>len(Xtr): continue
            # contiguous-in-subject subsample: keep the first n windows of a random subject order (mimics a small cohort)
            idx=np.sort(rng.choice(len(Xtr),n,replace=False)) if n<len(Xtr) else np.arange(len(Xtr))
            Wl=np.linalg.lstsq(np.c_[Xtr[idx][:,-Lr:],np.ones(n)],Ytr[idx],rcond=None)[0]; el=((np.c_[X[:,-Lr:],np.ones(len(X))]@Wl-Y)**2).mean()
            r=dict(dataset=name,seed=seed,n_train=n,linear=float(el))
            for v in ("+ level","Full (level + volatility + entropy+fractal)"):
                F,last=features(Xtr[idx],mu,sd,LL,VARS[v]); Fv,lv=features(Xva,mu,sd,LL,VARS[v]); W=fit_sel(F,(Ytr[idx]-mu)/sd-last,Fv,lv,Yva,mu,sd)
                Ft,lt=features(X,mu,sd,LL,VARS[v]); r[v]=float((((Ft@W+lt)*sd+mu-Y)**2).mean())
            rows.append(r)
    pd.DataFrame(rows).to_csv(f"results/learncurve_{name}.csv",index=False); print(name,"lc done",flush=True)
def timing(name):
    cfg,M,sp,mt,mu,sd=prep(name,10); Lr=cfg["linreg"]["in_len"]; Xtr,Ytr,_=windows(sp["train"],mt["train"],M,H); X,Y,_=windows(sp["test"],mt["test"],M,H,stride=6,start=M)
    t=time.time(); Wl=np.linalg.lstsq(np.c_[Xtr[:,-Lr:],np.ones(len(Xtr))],Ytr,rcond=None)[0]; tl=time.time()-t
    t=time.time(); F,last=features(Xtr,mu,sd,LL,FULL); r=Ridge().fit(F,(Ytr-mu)/sd-last); W=r.solve(1e-4).W; to=time.time()-t
    t=time.time(); Ft,lt=features(X,mu,sd,LL,FULL); _=Ft@W; ti=(time.time()-t)/len(X)*1e3
    json.dump(dict(dataset=name,n_train_windows=len(Xtr),linear_fit_s=tl,proposed_fit_s=to,proposed_infer_ms_per_forecast=ti,proposed_params=int(W.size),n_features=int(F.shape[1])),open(f"results/timing_{name}.json","w")); print(name,"timing",round(to,2),flush=True)

def subjcurve(name):
    rows=[]
    for seed in range(10,20):
        cfg,M,sp,mt,mu,sd=prep(name,seed); Lr=cfg["linreg"]["in_len"]; rng=np.random.default_rng(seed)
        Xva,Yva,_=windows(sp["val"],mt["val"],M,H,stride=6,start=M); X,Y,_=windows(sp["test"],mt["test"],M,H,stride=6,start=M)
        ids=np.array(sorted(set(mt["train"]))); rng.shuffle(ids)
        for k in (3,6,12,25,50,100,len(ids)):
            if k>len(ids): continue
            keep=set(ids[:k]); ser=[a for a,p in zip(sp["train"],mt["train"]) if p in keep]; pid=[p for p in mt["train"] if p in keep]
            Xtr,Ytr,_=windows(ser,pid,M,H)
            if len(Xtr)<300: continue
            Wl=np.linalg.lstsq(np.c_[Xtr[:,-Lr:],np.ones(len(Xtr))],Ytr,rcond=None)[0]
            r=dict(dataset=name,seed=seed,n_subjects=k if k<len(ids) else -1,n_windows=len(Xtr),linear=float(((np.c_[X[:,-Lr:],np.ones(len(X))]@Wl-Y)**2).mean()))
            for v in ("+ level","Full (level + volatility + entropy+fractal)"):
                F,last=features(Xtr,mu,sd,LL,VARS[v]); Fv,lv=features(Xva,mu,sd,LL,VARS[v]); W=fit_sel(F,(Ytr-mu)/sd-last,Fv,lv,Yva,mu,sd)
                Ft,lt=features(X,mu,sd,LL,VARS[v]); r[v]=float((((Ft@W+lt)*sd+mu-Y)**2).mean())
            rows.append(r)
    pd.DataFrame(rows).to_csv(f"results/subjcurve_{name}.csv",index=False); print(name,"subj done",flush=True)
if __name__=="__main__":
    globals()[sys.argv[1]](sys.argv[2])
