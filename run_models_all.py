"""Extended analysis: all trimesters (IFLS5 cohort_all.csv).

Outcome: anemia by WHO 2024 trimester cutoffs. Predictors: age, gravida, height,
urban, and trimester (two indicators). First-trimester visits are left out because
the count is incomplete for women still in the first trimester.
Same design as run_models.py: stratified 5-fold CV x 10 repeats.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, sys.argv[2])
from run_models_lib import federated, predict, prep  # noqa: E402

OUT = sys.argv[1]
df = pd.read_csv(f"{OUT}/cohort_all.csv")
df["tri2"] = (df.trimester == 2).astype(float)
df["tri3"] = (df.trimester == 3).astype(float)
FULL = ["age", "gravida", "height", "urban", "tri2", "tri3"]
TRI = ["tri2", "tri3"]
y = df.anemia.to_numpy()
reg = df.region.to_numpy()
tri = df.trimester.to_numpy()
REGIONS = sorted(df.region.unique())

# strata = anemia x trimester so each fold keeps the trimester mix
strata = df.anemia.astype(str) + "_" + df.trimester.astype(int).astype(str)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
rows = []
for k, (tr, te) in enumerate(rskf.split(df, strata)):
    preds = {}
    X = df[FULL].to_numpy(float)
    Xtr, Xte = prep(X[tr], X[te])
    n = len(tr)
    preds["Centralized"] = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    cl = [(Xtr[reg[tr] == g], y[tr][reg[tr] == g]) for g in REGIONS]
    preds["FedAvg"] = predict(federated(cl, n), Xte)
    preds["FedProx"] = predict(federated(cl, n, mu=0.1), Xte)
    lo = np.empty(len(te))
    for g, (Xc, yc) in zip(REGIONS, cl):
        m = reg[te] == g
        lo[m] = LogisticRegression(C=1.0, max_iter=2000).fit(Xc, yc).predict_proba(Xte[m])[:, 1]
    preds["Local-only"] = lo
    Xt = df[TRI].to_numpy(float)
    Ttr, Tte = prep(Xt[tr], Xt[te])
    preds["Trimester only (centralized)"] = LogisticRegression(C=1.0, max_iter=2000).fit(Ttr, y[tr]).predict_proba(Tte)[:, 1]
    for mth, p in preds.items():
        row = dict(fold=k, method=mth, auroc=roc_auc_score(y[te], p), brier=brier_score_loss(y[te], p))
        for t in (1, 2, 3):
            m = tri[te] == t
            row[f"auroc_t{t}"] = roc_auc_score(y[te][m], p[m])
        rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/all_cv_folds.csv", index=False)
order = ["Centralized", "FedAvg", "FedProx", "Local-only", "Trimester only (centralized)"]
summ = res.groupby("method").agg(auroc=("auroc", "mean"), sd=("auroc", "std"), brier=("brier", "mean"),
                                 auroc_t1=("auroc_t1", "mean"), auroc_t2=("auroc_t2", "mean"),
                                 auroc_t3=("auroc_t3", "mean")).loc[order].round(3)
summ.to_csv(f"{OUT}/all_summary.csv")
print(summ.to_string())
piv = res.pivot(index="fold", columns="method", values="auroc")
for a, b in [("FedAvg", "Centralized"), ("FedProx", "Centralized"), ("Local-only", "Centralized"),
             ("Centralized", "Trimester only (centralized)")]:
    d = piv[a] - piv[b]
    print(f"{a} - {b}: mean {d.mean():+.3f} (2.5-97.5%: {d.quantile(.025):+.3f} to {d.quantile(.975):+.3f}), "
          f"positive in {(d > 0).mean():.0%} of folds")

X, _ = prep(df[FULL].to_numpy(float), df[FULL].to_numpy(float))
clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
coef = pd.DataFrame({"feature": FULL, "OR_per_SD": np.exp(clf.coef_[0]).round(2)})
coef.to_csv(f"{OUT}/all_coefficients.csv", index=False)
print(coef.to_string(index=False))
print(df.groupby("trimester").agg(n=("anemia", "size"), anemic=("anemia", "sum"),
                                  hb=("us13", "mean")).round(2))
print(df.groupby("region").agg(n=("anemia", "size"), anemic=("anemia", "sum")))
