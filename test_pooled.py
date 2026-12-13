"""Does training on non-pregnant women as well help predict Hb in pregnant women?
Test sets: pregnant women only, same 50 grouped folds as screening_v2.py.
Non-pregnant records of women who are in the test fold are dropped from training.
Usage: python test_pooled.py <out dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402

P = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
P["pregnant"] = 1.0
NP = pd.read_csv(f"{OUT}/women_nonpregnant.csv")
PREG_ONLY = ["tri2", "tri3", "ga", "ga2", "iron", "iron_n", "any_anc"]
SHARED = ["age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "education",
          "n_symptoms", "self_health", "days_bed", "reg_Sumatra", "reg_Bali-NusaTenggara",
          "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
FULL = PREG_ONLY + SHARED
A = pd.concat([P[["pid", "client", "us13", "pregnant"] + FULL], NP[["pid", "client", "us13", "pregnant"] + FULL]],
              ignore_index=True)
for c in SHARED:
    A[f"p_{c}"] = A[c] * A.pregnant
nP = len(P)
y = P.anemia.to_numpy()
cut = np.where(P.trimester == 2, 10.5, 11.0)
hbA = A.us13.to_numpy(float)
variants = {
    "A pregnant only": (FULL, False),
    "B pooled, shared effects": (FULL + ["pregnant"], True),
    "C pooled, pregnancy interactions": (FULL + ["pregnant"] + [f"p_{c}" for c in SHARED], True),
}
res = {k: [] for k in variants}
res["D pooled interactions, gradient boosting"] = []
res["E pregnant only, gradient boosting"] = []
for rep in range(10):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(P, y, P.pid):
        test_pids = set(P.pid.iloc[te])
        np_ok = np.where(~A.pid.iloc[nP:].isin(test_pids).to_numpy())[0] + nP
        for k, (feats, pooled) in variants.items():
            XA = A[feats].to_numpy(float)
            tri = np.concatenate([tr, np_ok]) if pooled else tr
            Xtr, Xte = prep(XA[tri], XA[te])
            p = Ridge(alpha=10).fit(Xtr, hbA[tri]).predict(Xte)
            res[k].append(roc_auc_score(y[te], cut[te] - p))
        feats = FULL + ["pregnant"]
        XA = A[feats].to_numpy(float)
        tri = np.concatenate([tr, np_ok])
        gb = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=40,
                                           random_state=rep).fit(XA[tri], hbA[tri])
        res["D pooled interactions, gradient boosting"].append(roc_auc_score(y[te], cut[te] - gb.predict(XA[te])))
        gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                           random_state=rep).fit(XA[tr], hbA[tr])
        res["E pregnant only, gradient boosting"].append(roc_auc_score(y[te], cut[te] - gb.predict(XA[te])))
base = np.array(res["A pregnant only"])
for k, v in res.items():
    v = np.array(v); dl = v - base
    print(f"{k:42s} {v.mean():.4f} (sd {v.std():.3f})  vs A {dl.mean():+.4f} ({np.quantile(dl, .025):+.4f}, "
          f"{np.quantile(dl, .975):+.4f}) better in {(dl > 0).mean():.0%}")
