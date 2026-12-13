"""Partial client participation: each FedAvg round samples K of the 12 clients.
Same 50 grouped folds as screening_analysis.py; main (FULL) feature set.
Usage: python screening_participation.py <out dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import local_train, predict, prep  # noqa: E402

FULL = ["tri2", "tri3", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
df = pd.read_csv(f"{OUT}/screening_cohort.csv")
X = df[FULL].to_numpy(float); y = df.anemia.to_numpy(); cl = df.client.to_numpy()
CL = sorted(set(cl))


def fed_partial(clients, n_total, k, rng, rounds=200, epochs=5, lr=0.1):
    w = np.zeros(clients[0][0].shape[1] + 1)
    sizes = np.array([len(c[1]) for c in clients], float)
    for _ in range(rounds):
        pick = rng.choice(len(clients), size=k, replace=False)
        ws = [local_train(w, clients[i][0], clients[i][1], n_total, epochs, lr) for i in pick]
        w = np.average(ws, axis=0, weights=sizes[pick])
    return w


rows = []
fold = 0
for rep in range(10):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(df, y, df.pid):
        Xtr, Xte = prep(X[tr], X[te])
        cen = roc_auc_score(y[te], LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1])
        cls = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in CL]
        for k in [3, 6, 12]:
            rng = np.random.default_rng(1000 + fold)
            a = roc_auc_score(y[te], predict(fed_partial(cls, len(tr), k, rng), Xte))
            rows.append(dict(fold=fold, k=k, auroc=a, diff=a - cen))
        fold += 1
r = pd.DataFrame(rows)
r.to_csv(f"{OUT}/screening_participation_folds.csv", index=False)
s = r.groupby("k").agg(auroc=("auroc", "mean"), sd=("auroc", "std"), diff=("diff", "mean"),
                        lo=("diff", lambda v: v.quantile(0.025)), hi=("diff", lambda v: v.quantile(0.975)))
s["bytes_per_round"] = s.index * 2 * 24 * 8
s.round(4).to_csv(f"{OUT}/screening_participation.csv")
print(s.round(4))
