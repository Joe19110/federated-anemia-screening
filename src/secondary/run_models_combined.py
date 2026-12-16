"""Several survey waves combined (default IFLS4 2007-08 + IFLS5 2014-15).

Usage: python run_models_combined.py <out dir> <lib dir> [tm3|all] [waves, e.g. 5,4 or 5,4,3]

Each wave x region pair is one FL client (4 clients per wave). A few women were pregnant in
both waves, so folds are grouped by woman (StratifiedGroupKFold) to keep the same
person out of both training and test data. 5 folds x 10 repeats, as elsewhere.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import federated, predict, prep  # noqa: E402
MODE = sys.argv[3] if len(sys.argv) > 3 else "tm3"
WAVES = (sys.argv[4] if len(sys.argv) > 4 else "5,4").split(",")
TAG = "combined" if sorted(WAVES) == ["4", "5"] else "combined_w" + "".join(sorted(WAVES))

parts = [pd.read_csv(f"{OUT}/cohort_{MODE}{'' if w == '5' else '_w' + w}.csv").assign(wave=f"IFLS{w}")
         for w in WAVES]
df = pd.concat(parts, ignore_index=True)
df["pid"] = pd.to_numeric(df.pidlink)
df["client"] = df.wave + " " + df.region
df["tri2"] = (df.trimester == 2).astype(float)
df["tri3"] = (df.trimester == 3).astype(float)
FEATS = (["age", "gravida", "height", "tm1_visits", "urban"] if MODE == "tm3"
         else ["age", "gravida", "height", "urban", "tri2", "tri3"])
X_all = df[FEATS].to_numpy(float)
y = df.anemia.to_numpy()
cl_all = df.client.to_numpy()
wave = df.wave.to_numpy()
CLIENTS = sorted(df.client.unique())
strata = (df.anemia.astype(str) + "_" + df.trimester.astype(int).astype(str)).to_numpy()

print(f"{MODE}: {len(df)} women, {y.sum()} anemic, {df.pid.duplicated().sum()} repeat women")
print(df.groupby("client").anemia.agg(["size", "sum", "mean"]).round(3).to_string())

rows = []
for rep in range(10):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + rep)
    for k, (tr, te) in enumerate(sgkf.split(X_all, strata, groups=df.pid)):
        Xtr, Xte = prep(X_all[tr], X_all[te])
        n = len(tr)
        preds = {"Centralized": LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]}
        clients = [(Xtr[cl_all[tr] == c], y[tr][cl_all[tr] == c]) for c in CLIENTS]
        preds["FedAvg"] = predict(federated(clients, n), Xte)
        preds["FedProx"] = predict(federated(clients, n, mu=0.1), Xte)
        lo = np.empty(len(te))
        for c, (Xc, yc) in zip(CLIENTS, clients):
            m = cl_all[te] == c
            if not m.any():
                continue
            lo[m] = (yc.mean() if len(np.unique(yc)) < 2 else
                     LogisticRegression(C=1.0, max_iter=2000).fit(Xc, yc).predict_proba(Xte[m])[:, 1])
        preds["Local-only"] = lo
        if MODE == "all":
            T = df[["tri2", "tri3"]].to_numpy(float)
            Ttr, Tte = prep(T[tr], T[te])
            preds["Trimester only (centralized)"] = (LogisticRegression(C=1.0, max_iter=2000)
                                                     .fit(Ttr, y[tr]).predict_proba(Tte)[:, 1])
        for mth, p in preds.items():
            row = dict(fold=rep * 5 + k, method=mth, auroc=roc_auc_score(y[te], p),
                       brier=brier_score_loss(y[te], p))
            for w in sorted(set(wave)):
                m = wave[te] == w
                row[f"auroc_{w}"] = roc_auc_score(y[te][m], p[m])
            if MODE == "all":
                for t in (1, 2, 3):
                    m = df.trimester.to_numpy()[te] == t
                    row[f"auroc_t{t}"] = roc_auc_score(y[te][m], p[m])
            rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/{TAG}_{MODE}_cv_folds.csv", index=False)
order = ["Centralized", "FedAvg", "FedProx", "Local-only"]
agg = dict(auroc=("auroc", "mean"), sd=("auroc", "std"), lo=("auroc", lambda s: s.quantile(.025)),
           hi=("auroc", lambda s: s.quantile(.975)), brier=("brier", "mean"),
           **{f"auroc_{w.lower()}": (f"auroc_{w}", "mean") for w in sorted(set(wave))})
if MODE == "all":
    order.append("Trimester only (centralized)")
    agg.update({f"auroc_t{t}": (f"auroc_t{t}", "mean") for t in (1, 2, 3)})
summ = res.groupby("method").agg(**agg).loc[order].round(3)
summ.to_csv(f"{OUT}/{TAG}_{MODE}_summary.csv")
print(summ.to_string())
piv = res.pivot(index="fold", columns="method", values="auroc")
pairs = [(m, "Centralized") for m in ["FedAvg", "FedProx", "Local-only"]]
if MODE == "all":
    pairs.append(("Centralized", "Trimester only (centralized)"))
for m, base in pairs:
    d = piv[m] - piv[base]
    print(f"{m} - {base}: mean {d.mean():+.3f} (2.5-97.5%: {d.quantile(.025):+.3f} to "
          f"{d.quantile(.975):+.3f}), positive in {(d > 0).mean():.0%}")
p = y.mean()
print("prevalence", round(p, 3), "baseline Brier", round(p * (1 - p), 3))
X, _ = prep(X_all, X_all)
print(dict(zip(FEATS, np.exp(LogisticRegression(C=1.0, max_iter=2000).fit(X, y).coef_[0]).round(2))))
