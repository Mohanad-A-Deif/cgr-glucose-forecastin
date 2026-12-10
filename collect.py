import re, json, numpy as np, pandas as pd
from gb import REPO
DS=["iglu","colas","dubosson","hall","weinstock"]; NAMES={"iglu":"Broll","colas":"Colas","dubosson":"Dubosson","hall":"Hall","weinstock":"Weinstock"}
MODELS={"arima":"ARIMA","linreg":"Linear","xgboost":"XGBoost","transformer":"Transformer","nhits":"NHiTS","tft":"TFT","gluformer":"Gluformer","latentode":"Latent ODE"}
rows=[]
for d in DS:
    for m,lab in MODELS.items():
        txt=open(REPO/"output"/f"{m}_{d}.txt").read(); r=dict(dataset=NAMES[d],model=lab,source="published (GlucoBench logs)")
        for k,key in (("ID","id"),("OOD","ood")):
            mm=re.findall(rf"^{k} mean of \(MSE, MAE\): \[([0-9.e+-]+), ([0-9.e+-]+)\]",txt,flags=re.M)[-1]; r[key+"_mse"],r[key+"_mae"]=float(mm[0]),float(mm[1])
        rows.append(r)
    b=pd.DataFrame(json.load(open(f"results/bench_{d}.json")))
    for nm,lab in (("lin","Linear (our re-run, CGM only)"),("ours","Proposed")):
        rows.append(dict(dataset=NAMES[d],model=lab,source="this work",id_mse=b[f"test_{nm}_mse"].mean(),id_mae=b[f"test_{nm}_mae"].mean(),ood_mse=b[f"ood_{nm}_mse"].mean(),ood_mae=b[f"ood_{nm}_mae"].mean(),
                         id_mse_sd=b[f"test_{nm}_mse"].std(),ood_mse_sd=b[f"ood_{nm}_mse"].std(),seeds_won_id=int((b.test_ours_mse<b.test_lin_mse).sum()),seeds_won_ood=int((b.ood_ours_mse<b.ood_lin_mse).sum())))
T=pd.DataFrame(rows); T.to_csv("results/benchmark_table.csv",index=False)
for k in ("id_mse","ood_mse","id_mae","ood_mae"):
    T["rank_"+k]=T[T.model!="Linear (our re-run, CGM only)"].groupby("dataset")[k].rank()
print(T[T.model=="Proposed"][["dataset","id_mse","rank_id_mse","ood_mse","rank_ood_mse","id_mae","rank_id_mae","ood_mae","rank_ood_mae"]].round(2).to_string(index=False))
print(T[T.model!="Linear (our re-run, CGM only)"].groupby("model")[["rank_id_mse","rank_ood_mse","rank_id_mae","rank_ood_mae"]].mean().round(2).sort_values("rank_id_mse").to_string())
