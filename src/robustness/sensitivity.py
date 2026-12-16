"""Sensitivity analyses for the paper.

S1  Non-linear models (random forest, gradient boosting), centralized.
S2  Extended predictors: + education level (IFLS5 Book 3A DL).
S3  Leave-one-region-out: train on 3 regions, test on the 4th.
S4  FL settings: FedProx mu, rounds, local steps; convergence to the centralized solution.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

sys.path.insert(0, sys.argv[3])
from run_models_lib import federated, predict, prep  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
df = pd.read_csv(f"{OUT}/cohort_tm3.csv")

# education: 0 none, 1 primary, 2 junior high, 3 senior high, 4 tertiary
dl = pd.read_stata(f"{D}/b3a_dl1.dta", convert_categoricals=False)[["pidlink", "dl04", "dl06"]]
EDU = {2: 1, 72: 1, 11: 1, 3: 2, 4: 2, 73: 2, 12: 2, 5: 3, 6: 3, 74: 3, 15: 3, 14: 3,
       60: 4, 61: 4, 62: 4, 63: 4, 13: 4}
dl["pidlink"] = pd.to_numeric(dl.pidlink, errors="coerce")
dl["education"] = dl.dl06.map(EDU)
dl.loc[dl.dl04 == 3, "education"] = 0
df = df.merge(dl.drop_duplicates("pidlink")[["pidlink", "education"]], on="pidlink", how="left")
print("education missing:", df.education.isna().sum(), "\n", df.education.value_counts().sort_index())

BASE = ["age", "gravida", "height", "tm1_visits", "urban"]
EXT = BASE + ["education"]
y = df.anemia.to_numpy()
reg = df.region.to_numpy()
REGIONS = sorted(df.region.unique())
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
splits = list(rskf.split(df, y))
rows = []


def clients_of(Xtr, ytr, rtr, regions=REGIONS):
    return [(Xtr[rtr == g], ytr[rtr == g]) for g in regions]


# S1 + S2
for k, (tr, te) in enumerate(splits):
    for fs_name, fs in [("base", BASE), ("extended", EXT)]:
        X = df[fs].to_numpy(float)
        Xtr, Xte = prep(X[tr], X[te])
        cl = clients_of(Xtr, y[tr], reg[tr])
        p = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        rows.append(("S2", fs_name, "Centralized LR", roc_auc_score(y[te], p)))
        rows.append(("S2", fs_name, "FedAvg", roc_auc_score(y[te], predict(federated(cl, len(tr)), Xte))))
        rows.append(("S2", fs_name, "FedProx", roc_auc_score(y[te], predict(federated(cl, len(tr), mu=0.1), Xte))))
        if fs_name == "base":
            rf = RandomForestClassifier(300, min_samples_leaf=5, random_state=k, n_jobs=2).fit(Xtr, y[tr])
            rows.append(("S1", fs_name, "Random forest", roc_auc_score(y[te], rf.predict_proba(Xte)[:, 1])))
            gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                random_state=k).fit(Xtr, y[tr])
            rows.append(("S1", fs_name, "Gradient boosting", roc_auc_score(y[te], gb.predict_proba(Xte)[:, 1])))
s12 = pd.DataFrame(rows, columns=["analysis", "features", "method", "auroc"])
s12_sum = s12.groupby(["analysis", "features", "method"]).auroc.agg(["mean", "std"]).round(3)
print(s12_sum)
s12_sum.to_csv(f"{OUT}/sens_s1_s2.csv")

# S3 leave-one-region-out (base predictors)
X = df[BASE].to_numpy(float)
lo = []
for g in REGIONS:
    tr, te = np.where(reg != g)[0], np.where(reg == g)[0]
    Xtr, Xte = prep(X[tr], X[te])
    others = [r for r in REGIONS if r != g]
    cl = clients_of(Xtr, y[tr], reg[tr], others)
    pc = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    pf = predict(federated(cl, len(tr)), Xte)
    pp = predict(federated(cl, len(tr), mu=0.1), Xte)
    lo.append(dict(held_out=g, n=len(te), anemic=int(y[te].sum()),
                   centralized=roc_auc_score(y[te], pc), fedavg=roc_auc_score(y[te], pf),
                   fedprox=roc_auc_score(y[te], pp),
                   mean_pred=pc.mean(), observed=y[te].mean()))
s3 = pd.DataFrame(lo).round(3)
print(s3.to_string(index=False))
s3.to_csv(f"{OUT}/sens_s3_loro.csv", index=False)

# S4 FL settings on all 50 folds: mean |AUROC diff| and prediction gap vs centralized
grid = [(r, e, mu) for r in (10, 50, 200) for e in (1, 5, 20) for mu in (0.0, 0.1, 1.0)]
s4 = []
for r, e, mu in grid:
    diffs, gaps = [], []
    for tr, te in splits[:20]:
        Xtr, Xte = prep(X[tr], X[te])
        cl = clients_of(Xtr, y[tr], reg[tr])
        pc = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        pf = predict(federated(cl, len(tr), rounds=r, epochs=e, mu=mu), Xte)
        diffs.append(roc_auc_score(y[te], pf) - roc_auc_score(y[te], pc))
        gaps.append(np.abs(pf - pc).max())
    s4.append(dict(rounds=r, local_steps=e, mu=mu, auroc_diff=np.mean(diffs),
                   max_pred_gap=np.mean(gaps)))
s4 = pd.DataFrame(s4).round(4)
print(s4.to_string(index=False))
s4.to_csv(f"{OUT}/sens_s4_settings.csv", index=False)

# convergence curve on one split: max prediction gap to centralized per round
tr, te = splits[0]
Xtr, Xte = prep(X[tr], X[te])
cl = clients_of(Xtr, y[tr], reg[tr])
pc = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
curve = []
for e in (1, 5, 20):
    for mu in (0.0, 1.0):
        def cb(r, w, e=e, mu=mu):
            curve.append(dict(local_steps=e, mu=mu, round=r, gap=np.abs(predict(w, Xte) - pc).max()))
        federated(cl, len(tr), rounds=300, epochs=e, mu=mu, callback=cb)
pd.DataFrame(curve).to_csv(f"{OUT}/sens_convergence.csv", index=False)
print("done")
