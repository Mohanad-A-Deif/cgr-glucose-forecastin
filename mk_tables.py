import pandas as pd, numpy as np, json
import os; OUT="tables/"; os.makedirs(OUT,exist_ok=True); DS=["Broll","Colas","Dubosson","Hall","Weinstock"]; KEY={"Broll":"iglu","Colas":"colas","Dubosson":"dubosson","Hall":"hall","Weinstock":"weinstock"}
T=pd.read_csv("results/benchmark_table.csv")
order=["ARIMA","Linear","XGBoost","Transformer","NHiTS","TFT","Gluformer","Latent ODE","Linear (our re-run, CGM only)","Proposed"]
lab={"Linear":"Linear$^{\\dagger}$","Linear (our re-run, CGM only)":"Linear (re-run, CGM only)","Proposed":"CGR (proposed)"}
def bench(metric,dec,fn):
    L=[]
    best={(d,s):T[(T.dataset==d)&(T.model!="Linear (our re-run, CGM only)")][f"{s}_{metric}"].min() for d in DS for s in ("id","ood")}
    for m in order:
        if m=="Linear (our re-run, CGM only)": L.append("\\midrule")
        c=[lab.get(m,m)]
        for d in DS:
            r=T[(T.dataset==d)&(T.model==m)].iloc[0]
            for s in ("id","ood"):
                v=r[f"{s}_{metric}"]; t=f"{v:.{dec}f}"; c.append(f"\\textbf{{{t}}}" if abs(v-best[(d,s)])<1e-9 and m!="Linear (our re-run, CGM only)" else t)
        L.append(" & ".join(c)+" \\\\")
    open(OUT+fn,"w").write("\n".join(L)+"\n")
bench("mse",1,"bench_mse.tex"); bench("mae",2,"bench_mae.tex")
R=T[T.model!="Linear (our re-run, CGM only)"].copy()
for k in ("id_mse","ood_mse","id_mae","ood_mae"): R["r_"+k]=R.groupby("dataset")[k].rank()
g=R.groupby("model")[["r_id_mse","r_ood_mse","r_id_mae","r_ood_mae"]].mean(); g["avg"]=g.mean(1); g=g.sort_values("avg")
open(OUT+"ranks.tex","w").write("\n".join((lab.get(m,m).replace("$^{\\dagger}$",""))+" & "+" & ".join(f"{v:.1f}" for v in r)+" \\\\" for m,r in zip(g.index,g.values))+"\n")
# seeds
L=[]
for d in DS:
    b=pd.DataFrame(json.load(open(f"results/bench_{KEY[d]}.json")))
    L.append(f"{d} & {b.test_lin_mse.mean():.1f} $\\pm$ {b.test_lin_mse.std():.1f} & {b.test_ours_mse.mean():.1f} $\\pm$ {b.test_ours_mse.std():.1f} & {100*(1-b.test_ours_mse.mean()/b.test_lin_mse.mean()):+.1f} & {int((b.test_ours_mse<b.test_lin_mse).sum())}/10 & {b.ood_lin_mse.mean():.1f} $\\pm$ {b.ood_lin_mse.std():.1f} & {b.ood_ours_mse.mean():.1f} $\\pm$ {b.ood_ours_mse.std():.1f} & {100*(1-b.ood_ours_mse.mean()/b.ood_lin_mse.mean()):+.1f} & {int((b.ood_ours_mse<b.ood_lin_mse).sum())}/10 \\\\")
open(OUT+"seeds.tex","w").write("\n".join(L)+"\n")
# evaluation
V=[("+ level + placebo gates","Placebo gates"),("+ level + graph diffusion (temporal)","Graph diffusion, temporal kernel"),("+ level + graph diffusion (fracto-entropic)","Graph diffusion, fracto-entropic kernel"),
   ("+ level + entropy+fractal (additive)","Entropy and fractal, additive inputs"),("+ level + entropy gates","Entropy gates"),("+ level + fractal gates","Fractal gates"),
   ("+ level + entropy+fractal gates","Entropy and fractal gates"),("+ level + volatility gates","Volatility gates"),("Full (level + volatility + entropy+fractal)","Volatility, entropy, and fractal gates (CGR)")]
def pf(p): return "$<$0.001" if p<1e-3 else f"{p:.3f}"
S={d:pd.read_csv(f"results/cv_stats_{d}.csv") for d in ("colas","hall","weinstock")}; L=[]
for v,l in V:
    c=[l]
    for d in S:
        r=S[d][(S[d].variant==v)&(S[d].reference=="+ level")].iloc[0]; c+=[f"{r.gain_pct:+.2f}",pf(r.p_wilcoxon)]
    L.append(" & ".join(c)+" \\\\")
open(OUT+"eval.tex","w").write("\n".join(L)+"\n")
ex={}
for d in S:
    s=S[d]; a=s[(s.variant=="+ level")&(s.reference=="Linear (lags)")].iloc[0]; b=s[(s.variant=="Full (level + volatility + entropy+fractal)")&(s.reference=="+ level + volatility gates")].iloc[0]; c=s[(s.variant=="Full (level + volatility + entropy+fractal)")&(s.reference=="Linear (lags)")].iloc[0]
    ex[d]=dict(level_vs_lin=a.gain_pct,level_p=a.p_wilcoxon,level_win=a.win_pct,full_vs_vol=b.gain_pct,full_vs_vol_p=b.p_wilcoxon,full_vs_lin=c.gain_pct,full_win=c.win_pct,n=int(a.n_subjects))
print(json.dumps(ex,indent=1))
# clinical
L=[]
for d in DS:
    c=pd.read_csv(f"results/clinical_{KEY[d]}.csv"); c=c[c.split=="test"].groupby("model").mean(numeric_only=True)
    for i,m in enumerate(("Persistence","Linear","Proposed")):
        r=c.loc[m]; hs="--" if r.hypo60_n<1 else f"{r.hypo60_sens:.2f}"; hp="--" if r.hypo60_n<1 else f"{r.hypo60_prec:.2f}"
        L.append((f"\\multirow{{3}}{{*}}{{{d}}}" if i==0 else "")+f" & {'CGR' if m=='Proposed' else m} & {r.rmse_h6:.2f} & {r.rmse_h12:.2f} & {r.cega60_A:.1f} & {r.cega60_A+r.cega60_B:.1f} & {r.cega60_D+r.cega60_E:.2f} & {hs} & {hp} & {r.hypo60_n:.0f} \\\\")
    L.append("\\midrule" if d!=DS[-1] else "")
open(OUT+"clinical.tex","w").write("\n".join(L)+"\n")
L=[]
for d in DS:
    t=json.load(open(f"results/timing_{KEY[d]}.json")); L.append(f"{d} & {t['n_train_windows']:,} & {t['linear_fit_s']:.2f} & {t['proposed_fit_s']:.2f} & {t['proposed_infer_ms_per_forecast']*1000:.1f} \\\\".replace(",","{,}"))
open(OUT+"timing.tex","w").write("\n".join(L)+"\n")
L=[]; full="Full (level + volatility + entropy+fractal)"
for d,nm in (("colas","Colas"),("weinstock","Weinstock")):
    q=pd.read_csv(f"results/subjcurve_{d}.csv"); q["w"]=q[full]<q.linear; g=q.groupby("n_subjects").mean(numeric_only=True); g["wins"]=q.groupby("n_subjects").w.sum(); g=pd.concat([g[g.index>0],g[g.index<0]])
    for i,(k,r) in enumerate(g.iterrows()):
        L.append((f"\\multirow{{{len(g)}}}{{*}}{{{nm}}}" if i==0 else "")+f" & {'all' if k<0 else int(k)} & {r.n_windows:,.0f} & {r.linear:.1f} & {r['+ level']:.1f} & {r[full]:.1f} & {100*(1-r[full]/r.linear):+.1f} & {int(r.wins)}/10 \\\\".replace(",","{,}"))
    if d=="colas": L.append("\\midrule")
open(OUT+"size.tex","w").write("\n".join(L)+"\n")
print(open(OUT+"ranks.tex").read()); print(open(OUT+"seeds.tex").read()); print(open(OUT+"eval.tex").read())
