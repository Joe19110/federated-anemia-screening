"""Quick centralized checks: Hb regression vs classification, feature interactions, outcome definitions.
Usage: python screening_explore2.py <out dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
MAIN = ["tri2", "tri3", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
GA = ["ga", "ga2"]
d["cut"] = np.where(d.trimester == 2, 10.5, 11.0)
d["prior_hb_x_gap"] = (d.prior_hb - 12.3) / np.maximum(d.prior_gap.fillna(10), 1)
d["prior_anemic"] = (d.prior_hb < 12).astype(float).where(d.prior_hb.notna())
for c in ["dbp", "pulse", "bmi", "prior_hb"]:
    d[f"{c}_x_ga"] = d[c] * (d.ga - 5)
INTER = ["prior_hb_x_gap", "prior_anemic", "dbp_x_ga", "pulse_x_ga", "bmi_x_ga", "prior_hb_x_ga"]
outcomes = {"WHO trimester cutoffs (main)": d.anemia.to_numpy(),
            "Hb<11 all trimesters (Kemenkes / register)": (d.us13 < 11).astype(int).to_numpy(),
            "Moderate or severe (Hb<10)": (d.us13 < 10).astype(int).to_numpy()}
print({k: int(v.sum()) for k, v in outcomes.items()})
for oname, y in outcomes.items():
    res = {}
    for rep in range(10):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
            for fname, feats in [("main", MAIN), ("+ga", MAIN + GA), ("+ga+inter", MAIN + GA + INTER)]:
                Xtr, Xte = prep(d[feats].to_numpy(float)[tr], d[feats].to_numpy(float)[te])
                p = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
                res.setdefault(f"logit {fname}", []).append(roc_auc_score(y[te], p))
                # regression on Hb, score = cutoff - predicted Hb
                cut = 11.0 if "all trimesters" in oname else (10.0 if "Moderate" in oname else d.cut.to_numpy())
                rg = Ridge(alpha=10).fit(Xtr, d.us13.to_numpy()[tr])
                s = (cut if np.isscalar(cut) else cut[te]) - rg.predict(Xte)
                res.setdefault(f"Hb regression {fname}", []).append(roc_auc_score(y[te], s))
    print("==", oname)
    for k, v in res.items():
        print(f"  {k:28s} {np.mean(v):.4f} (sd {np.std(v):.3f})")
