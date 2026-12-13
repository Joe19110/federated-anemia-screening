"""Non-convex check: does FedAvg still match centralized training with a small neural network?

Settings fixed beforehand on an inner validation split of fold-0 training rows (16 tanh units,
weight decay 0.03, learning rate 0.3, 1,000 centralized steps = 200 rounds x 5 local steps).
Same 50 grouped folds as the main analysis; every method in a fold starts from the same weights.

Usage: python mlp_check.py <out dir> <lib dir>
Writes out/v2_mlp_folds.csv, out/v2_mlp_summary.csv, out/v2_mlp_perclient.csv
"""
import sys
<<<<<<< HEAD
import os
QUICK = os.environ.get("FL_QUICK") == "1"   # run_all.py --quick: 1 repeat of 5 folds instead of 10
REPS = 1 if QUICK else 10
=======
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
import mlp_fl as M  # noqa: E402

H, LAM, LR = 16, 0.03, 0.3
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
GA = ["tri2", "tri3", "ga", "ga2"]
FULL = GA + ["age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "iron", "iron_n",
             "any_anc", "education", "n_symptoms", "self_health", "days_bed", "reg_Sumatra",
             "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
X = d[FULL].to_numpy(float)
hb = d.us13.to_numpy(float)
y = d.anemia.to_numpy()
cut = np.where(d.trimester == 2, 10.5, 11.0)
cl = d.client.to_numpy()
CL = sorted(set(cl))

rows, oof = [], []
fold = 0
t0 = time.time()
<<<<<<< HEAD
for rep in range(REPS):
=======
for rep in range(10):
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
        a, b = prep(X[tr], X[te])
        mu, sd = hb[tr].mean(), hb[tr].std()
        t = (hb[tr] - mu) / sd
        cls = [(a[cl[tr] == c], t[cl[tr] == c]) for c in CL]
        seed = 1000 + fold
        P = {}
        P["Ridge (centralized)"] = (Ridge(alpha=10).fit(a, hb[tr]).predict(b) - mu) / sd
        P["NN centralized"] = M.predict(M.central(a, t, H, LAM, LR, 1000, np.random.default_rng(seed)), b)
        P["NN FedAvg, 5 local steps"] = M.predict(M.federated(cls, H, LAM, LR, 200, 5,
                                                              np.random.default_rng(seed)), b)
        P["NN FedAvg, 20 local steps"] = M.predict(M.federated(cls, H, LAM, LR, 200, 20,
                                                               np.random.default_rng(seed)), b)
        P["NN FedProx, 20 local steps"] = M.predict(M.federated(cls, H, LAM, LR, 200, 20,
                                                                np.random.default_rng(seed), mu=0.1), b)
        lo = np.empty(len(te))
        for c, (Xc, yc) in zip(CL, cls):
            m = cl[te] == c
            lo[m] = M.predict(M.central(Xc, yc, H, LAM, LR, 1000, np.random.default_rng(seed)), b[m])
        P["NN local-only"] = lo
        for k, p in P.items():
            ph = p * sd + mu
            rows.append(dict(fold=fold, method=k, auroc=roc_auc_score(y[te], cut[te] - ph),
                             rmse=float(np.sqrt(np.mean((hb[te] - ph) ** 2)))))
        for i, j in enumerate(te):
            oof.append((rep, j, P["NN FedAvg, 5 local steps"][i] * sd + mu, lo[i] * sd + mu))
        fold += 1
        print(f"fold {fold}/50  {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/v2_mlp_folds.csv", index=False)
piv = res.pivot(index="fold", columns="method", values="auroc")
summ = []
for m in piv.columns:
    dd = piv[m] - piv["NN centralized"]
    summ.append(dict(method=m, auroc=piv[m].mean(), sd=piv[m].std(),
                     rmse=res[res.method == m].rmse.mean(),
                     diff_vs_nn_central=dd.mean(), lo=dd.quantile(.025), hi=dd.quantile(.975)))
summ = pd.DataFrame(summ).round(4)
summ.to_csv(f"{OUT}/v2_mlp_summary.csv", index=False)
print(summ.to_string(index=False))
o = pd.DataFrame(oof, columns=["rep", "i", "fedavg", "local"])
pc = []
for rep, g in o.groupby("rep"):
    for c in CL:
        gg = g[cl[g.i] == c]
        idx = gg.i.to_numpy()
        pc.append(dict(rep=rep, client=c, n=len(idx),
                       fedavg=roc_auc_score(y[idx], cut[idx] - gg.fedavg.to_numpy()),
                       local=roc_auc_score(y[idx], cut[idx] - gg.local.to_numpy())))
pcl = pd.DataFrame(pc).groupby(["client", "n"])[["fedavg", "local"]].mean().reset_index().sort_values("n")
pcl["gain"] = pcl.fedavg - pcl.local
pcl.round(4).to_csv(f"{OUT}/v2_mlp_perclient.csv", index=False)
print(pcl.round(4).to_string(index=False))
print("NN FedAvg > NN local-only in", (pcl.gain > 0).sum(), "of", len(pcl), "clients")
