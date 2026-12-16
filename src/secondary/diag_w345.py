"""Diagnostics for the 3-wave third-trimester cohort: permutation test and drop-one-feature."""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else ".")
from run_models_lib import prep
OUT = sys.argv[1]
parts = [pd.read_csv(f"{OUT}/cohort_tm3{'' if w == '5' else '_w' + w}.csv").assign(wave=w) for w in "543"]
df = pd.concat(parts, ignore_index=True)
df["pid"] = pd.to_numeric(df.pidlink)
F = ["age", "gravida", "height", "tm1_visits", "urban"]
y = df.anemia.to_numpy()

def cv_auc(feats, yy, reps=10, seed0=42, within=False):
    X = df[feats].to_numpy(float)
    aucs = []
    for rep in range(reps):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed0 + rep).split(X, yy, df.pid):
            Xtr, Xte = prep(X[tr], X[te])
            p = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, yy[tr]).predict_proba(Xte)[:, 1]
            if within:  # mean of within-wave AUROCs
                aucs.append(np.mean([roc_auc_score(yy[te][df.wave.values[te] == w], p[df.wave.values[te] == w]) for w in "543"]))
            else:
                aucs.append(roc_auc_score(yy[te], p))
    return np.mean(aucs)

obs = cv_auc(F, y)
print("observed mean AUROC", round(obs, 3), "within-wave", round(cv_auc(F, y, within=True), 3))
rng = np.random.default_rng(0)
null = []
for i in range(200):
    yp = y.copy()
    for w in "543":  # shuffle within wave, keeps each wave's prevalence
        m = df.wave.values == w
        yp[m] = rng.permutation(yp[m])
    null.append(cv_auc(F, yp, reps=2, seed0=1000 + i))
null = np.array(null)
print("permutation null mean", round(null.mean(), 3), "95th pct", round(np.quantile(null, .95), 3),
      "p =", round((1 + (null >= obs).sum()) / (1 + len(null)), 3))
for f in F:
    print("drop", f, round(cv_auc([g for g in F if g != f], y), 3))
print("with wave dummies", round(cv_auc(F + ["w3", "w4"], y) if False else 0, 3))
X, _ = prep(df[F].to_numpy(float), df[F].to_numpy(float))
print(dict(zip(F, np.exp(LogisticRegression(C=1.0, max_iter=2000).fit(X, y).coef_[0]).round(2))))
print(df.groupby("wave")[F + ["anemia"]].mean().round(2))
print(df.groupby("anemia")[F].mean().round(2))
pd.DataFrame({"null_auroc": null}).to_csv(f"{OUT}/combined_w345_tm3_permutation.csv", index=False)
