"""Centralized vs FedAvg vs FedProx vs local-only logistic regression.

Repeated stratified 5-fold CV (10 repeats). Within each fold, the test set is
pooled across regions; each method trains only on the training rows.
Preprocessing (median impute + standardize) is fit on training rows only.
"""
import sys, json
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

OUT = sys.argv[1]
df = pd.read_csv(f"{OUT}/cohort_tm3.csv")
FEATS = ["age", "gravida", "height", "tm1_visits", "urban"]
X_all = df[FEATS].to_numpy(float)
y_all = df.anemia.to_numpy(int)
reg_all = df.region.to_numpy()
REGIONS = sorted(df.region.unique())
L2 = 1.0  # same penalty as sklearn C=1 on the summed loss


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def grad(w, X, y, n_total):
    # gradient of mean log-loss over this client's rows + its share of the L2 term
    p = sigmoid(X @ w[1:] + w[0])
    e = p - y
    g = np.empty_like(w)
    g[0] = e.sum()
    g[1:] = X.T @ e + L2 * w[1:] * (len(y) / n_total)
    return g / len(y)


def local_train(w0, X, y, n_total, epochs, lr, mu=0.0):
    w = w0.copy()
    for _ in range(epochs):
        g = grad(w, X, y, n_total) + mu * (w - w0)
        w -= lr * g
    return w


def federated(clients, n_total, rounds=200, epochs=5, lr=0.1, mu=0.0):
    d = clients[0][0].shape[1]
    w = np.zeros(d + 1)
    sizes = np.array([len(c[1]) for c in clients], float)
    for _ in range(rounds):
        ws = [local_train(w, X, y, n_total, epochs, lr, mu) for X, y in clients]
        w = np.average(ws, axis=0, weights=sizes)
    return w


def predict(w, X):
    return sigmoid(X @ w[1:] + w[0])


def prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd


rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
rows = []
oof = {m: [] for m in ["Centralized", "FedAvg", "FedProx", "Local-only"]}
for k, (tr, te) in enumerate(rskf.split(X_all, y_all)):
    Xtr, Xte = prep(X_all[tr], X_all[te])
    ytr, yte, rtr, rte = y_all[tr], y_all[te], reg_all[tr], reg_all[te]
    n = len(ytr)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    preds = {"Centralized": clf.predict_proba(Xte)[:, 1]}
    clients = [(Xtr[rtr == r], ytr[rtr == r]) for r in REGIONS]
    preds["FedAvg"] = predict(federated(clients, n), Xte)
    preds["FedProx"] = predict(federated(clients, n, mu=0.1), Xte)
    # local-only: each region's own model scores its own test women
    lo = np.empty(len(yte))
    for r, (Xc, yc) in zip(REGIONS, clients):
        m = rte == r
        if len(np.unique(yc)) < 2:
            lo[m] = yc.mean()
        else:
            lo[m] = LogisticRegression(C=1.0, max_iter=2000).fit(Xc, yc).predict_proba(Xte[m])[:, 1]
    preds["Local-only"] = lo
    for mth, p in preds.items():
        rows.append(dict(fold=k, method=mth, auroc=roc_auc_score(yte, p),
                         brier=brier_score_loss(yte, p)))
    # sanity check: centralized gradient-descent solution vs sklearn on fold 0
    if k == 0:
        w_gd = federated([(Xtr, ytr)], n, rounds=400, epochs=5)
        diff = np.abs(predict(w_gd, Xte) - preds["Centralized"]).max()
        print(f"check: max |GD - sklearn| prediction diff on fold 0 = {diff:.4f}")

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/cv_folds.csv", index=False)
summ = res.groupby("method").agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                                 auroc_lo=("auroc", lambda s: s.quantile(.025)),
                                 auroc_hi=("auroc", lambda s: s.quantile(.975)),
                                 brier=("brier", "mean")).round(3)
summ = summ.loc[["Centralized", "FedAvg", "FedProx", "Local-only"]]
summ.to_csv(f"{OUT}/summary.csv")
print(summ.to_string())

# paired differences vs centralized (per fold)
piv = res.pivot(index="fold", columns="method", values="auroc")
for m in ["FedAvg", "FedProx", "Local-only"]:
    d = piv[m] - piv["Centralized"]
    print(f"{m} - Centralized AUROC: mean {d.mean():+.3f} (2.5-97.5%: {d.quantile(.025):+.3f} to {d.quantile(.975):+.3f})")

# full-data centralized coefficients (odds ratios per 1 SD) for the paper
X, _ = prep(X_all, X_all)
clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y_all)
coef = pd.DataFrame({"feature": FEATS, "OR_per_SD": np.exp(clf.coef_[0]).round(2)})
coef.to_csv(f"{OUT}/coefficients.csv", index=False)
print(coef.to_string(index=False))
