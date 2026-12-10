import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":12,"axes.linewidth":1.1,"xtick.direction":"in","ytick.direction":"in",
                     "legend.frameon":False,"savefig.dpi":400,"savefig.bbox":"tight","mathtext.fontset":"dejavuserif"})
os.makedirs("figures",exist_ok=True)
DS=["iglu","colas","dubosson","hall","weinstock"]; NM={"iglu":"Broll","colas":"Colas","dubosson":"Dubosson","hall":"Hall","weinstock":"Weinstock"}
MARK=["s","D","^","v","x","P","*","h"]
def grid(ax,axis="y"): ax.grid(True,axis=axis,ls=":",c="0.85",lw=0.8); ax.set_axisbelow(True)
def benchmark():
    T=pd.read_csv("results/benchmark_table.csv"); T=T[T.model!="Linear (our re-run, CGM only)"]
    for key,lab in (("id_mse","in-distribution test"),("ood_mse","out-of-distribution test")):
        fig,axs=plt.subplots(1,5,figsize=(15,4.3))
        for ax,d in zip(axs,["Broll","Colas","Dubosson","Hall","Weinstock"]):
            t=T[T.dataset==d].sort_values(key,ascending=False); col=["0.1" if m=="Proposed" else "0.75" for m in t.model]
            ax.barh(range(len(t)),t[key],color=col,edgecolor="k",lw=0.7); ax.set_yticks(range(len(t))); ax.set_yticklabels(t.model,fontsize=10)
            for i,(v,m) in enumerate(zip(t[key],t.model)): ax.text(v,i,f" {v:.0f}",va="center",fontsize=8.5,fontweight="bold" if m=="Proposed" else None)
            ax.set_xlim(0,t[key].max()*1.22); ax.set_title(d,fontsize=12); ax.set_xlabel("MSE (mg/dL)$^2$"); grid(ax,"x")
        fig.tight_layout(); fig.savefig(f"figures/fig_benchmark_{key[:-4]}.png"); plt.close(fig)
def forest():
    V=[("+ level + placebo gates","Placebo gates"),("+ level + graph diffusion (temporal)","Graph diffusion (temporal)"),("+ level + graph diffusion (fracto-entropic)","Graph diffusion (fracto-entropic)"),
       ("+ level + entropy+fractal (additive)","Entropy + fractal (additive)"),("+ level + entropy gates","Entropy gates"),("+ level + fractal gates","Fractal gates"),
       ("+ level + entropy+fractal gates","Entropy + fractal gates"),("+ level + volatility gates","Volatility gates"),("Full (level + volatility + entropy+fractal)","Volatility + entropy + fractal gates")]
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),sharey=True); rng=np.random.default_rng(0)
    for ax,d in zip(axs,["colas","hall","weinstock"]):
        pp=pd.read_csv(f"results/cv_perpatient_{d}.csv",index_col=0); ref=pp["+ level"].values
        for i,(v,lab) in enumerate(V):
            x=pp[v].values; g=100*(1-x.mean()/ref.mean()); idx=rng.integers(0,len(x),(2000,len(x))); bs=100*(1-x[idx].mean(1)/ref[idx].mean(1)); lo,hi=np.percentile(bs,[2.5,97.5])
            strong=i>=len(V)-1
            ax.errorbar(g,i,xerr=[[g-lo],[hi-g]],fmt="o",c="k",ms=9 if strong else 6,mfc="w" if strong else "0.45",mew=1.8 if strong else 0.8,capsize=3,lw=1.2)
        ax.axvline(0,c="0.4",ls="--",lw=1); ax.set_title(f"{NM[d]} (n = {len(pp)} subjects)",fontsize=12); grid(ax,"x")
    axs[0].set_yticks(range(len(V))); axs[0].set_yticklabels([l for _,l in V]); fig.supxlabel("MSE reduction relative to the level-aware linear model (%), with 95% bootstrap CI over subjects",fontsize=12); fig.tight_layout(); fig.savefig("figures/fig_evaluation_forest.png"); plt.close(fig)
def horizon():
    fig,axs=plt.subplots(1,5,figsize=(16,3.6))
    for ax,d in zip(axs,DS):
        c=pd.read_csv(f"results/clinical_{d}.csv"); c=c[c.split=="test"].groupby("model")[[f"rmse_h{h}" for h in range(1,13)]].mean(); t=np.arange(5,65,5)
        ax.plot(t,c.loc["Persistence"],c="0.6",marker="s",ms=4,lw=1.3,label="Persistence"); ax.plot(t,c.loc["Linear"],c="0.4",marker="^",ms=4,lw=1.3,label="Linear")
        ax.plot(t,c.loc["Proposed"],c="k",marker="o",mfc="w",mew=1.6,ms=7,lw=2.8,label="Proposed"); ax.set_title(NM[d],fontsize=12); ax.set_xlabel("Lead time (min)"); grid(ax)
    axs[0].set_ylabel("RMSE (mg/dL)"); axs[0].legend(fontsize=10); fig.tight_layout(); fig.savefig("figures/fig_rmse_vs_horizon.png"); plt.close(fig)
def learn():
    ds=[d for d in ("colas","weinstock") if os.path.exists(f"results/subjcurve_{d}.csv")]
    fig,axs=plt.subplots(1,len(ds),figsize=(5.6*len(ds),4.3),squeeze=False); full="Full (level + volatility + entropy+fractal)"
    for ax,d in zip(axs[0],ds):
        L=pd.read_csv(f"results/subjcurve_{d}.csv").groupby("n_subjects").mean(numeric_only=True).sort_values("n_windows")
        ax.plot(L.n_windows,L["linear"],c="0.5",marker="^",ms=5,lw=1.3,label="Linear"); ax.plot(L.n_windows,L["+ level"],c="0.3",marker="s",ms=5,lw=1.3,ls="--",label="Level-aware linear")
        ax.plot(L.n_windows,L[full],c="k",marker="o",mfc="w",mew=1.6,ms=7,lw=2.8,label="Proposed"); ax.set_xscale("log"); ax.set_title(NM[d],fontsize=12); ax.set_xlabel("Training windows (log scale)")
        for x,y,k in zip(L.n_windows,L[full],L.index): ax.annotate(f"{k if k>0 else 'all'}",(x,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
        m=L["linear"].min(); ax.set_ylim(m*0.9,m*1.3); grid(ax)
    axs[0][0].set_ylabel("Test MSE (mg/dL)$^2$"); axs[0][0].legend(fontsize=10); fig.tight_layout(); fig.savefig("figures/fig_training_size.png"); plt.close(fig)
def examples(d="weinstock"):
    if not os.path.exists(f"results/examples_{d}.npz"): print("skip examples: run exp_paper.py clinical", d); return
    z=np.load(f"results/examples_{d}.npz"); X,Y=z["X"],z["Y"]; e=((z["Proposed"]-Y)**2).mean(1); order=np.argsort(e); pick=[order[int(q*len(e))] for q in (0.25,0.5,0.75,0.9)]
    fig,axs=plt.subplots(2,2,figsize=(10,6.4))
    for ax,i,q in zip(axs.ravel(),pick,("25th","50th","75th","90th")):
        th=np.arange(-35,1)*5; tf=np.arange(1,13)*5
        ax.plot(th,X[i,-36:],c="0.6",lw=1.3); ax.plot(tf,Y[i],c="0.4",lw=2,label="Ground truth"); ax.plot(tf,z["Linear"][i],c="0.3",ls=":",lw=1.6,label="Linear")
        ax.plot(tf,z["Proposed"][i],c="k",ls="--",lw=1.8,label="Proposed"); ax.axvline(2.5,c="0.7",ls=":",lw=1); ax.grid(True,ls=":",c="0.88")
        ax.set_title(f"{q} percentile of forecast error",fontsize=11)
    for ax in axs[:,0]: ax.set_ylabel("Glucose (mg/dL)")
    for ax in axs[-1]: ax.set_xlabel("Time relative to forecast origin (min)")
    h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.04)); fig.tight_layout(); fig.savefig(f"figures/fig_forecast_examples_{d}.png"); plt.close(fig)
if __name__=="__main__":
    benchmark(); forest(); horizon(); learn(); examples()
