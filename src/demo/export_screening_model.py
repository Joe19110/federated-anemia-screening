"""Export the main screening model (ridge on Hb, all 25 inputs, alpha = 10) as a small JSON file
for the Puskesmas page of the demo app.

The file holds only aggregates: the imputation medians, the scaling means and SDs, the coefficients
and the risk threshold. No individual IFLS records are in it, so it can ship with the code.

Usage: python export_screening_model.py <out folder> <json out>
Needs <out>/screening_cohort_plus.csv and <out>/v2_oof_rep0.csv (from screening_v2.py).
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
DEST = sys.argv[2] if len(sys.argv) > 2 else "app/data/screening_model.json"
ALPHA = 10.0
FULL = ["tri2", "tri3", "ga", "ga2", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]

d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
X = d[FULL].to_numpy(float)
hb = d.us13.to_numpy(float)
med = np.nanmedian(X, axis=0)
Xi = np.where(np.isnan(X), med, X)
mu, sd = Xi.mean(0), Xi.std(0)
sd[sd == 0] = 1
m = Ridge(alpha=ALPHA).fit((Xi - mu) / sd, hb)

# risk = cutoff - predicted Hb; thresholds from the cross-validated (out-of-fold) predictions of repeat 0,
# so the stated sensitivity is not measured on the training data
o = pd.read_csv(f"{OUT}/v2_oof_rep0.csv")
s = o.cut - o.Centralized
fpr, tpr, thr = roc_curve(o.anemia, s)
ops = {}
for t in (0.8, 0.9):
    k = int(np.argmax(tpr >= t))
    flag = s >= thr[k]
    y = o.anemia == 1
    ops[str(t)] = dict(threshold=float(thr[k]), sensitivity=float((flag & y).sum() / y.sum()),
                       specificity=float((~flag & ~y).sum() / (~y).sum()), share_flagged=float(flag.mean()),
                       npv=float((~flag & ~y).sum() / (~flag).sum()))

model = dict(
    name="Ridge regression on Hb (alpha = 10), all 25 inputs, trained on 1,638 pregnant women, IFLS3-5",
    features=FULL, medians=med.tolist(), means=mu.tolist(), sds=sd.tolist(),
    coef=m.coef_.tolist(), intercept=float(m.intercept_),
    cutoffs={"1": 11.0, "2": 10.5, "3": 11.0}, operating_points=ops,
    auroc_cv=0.718, auroc_east=0.61, n_train=int(len(d)),
    note="Aggregates only. Risk = trimester cutoff minus predicted Hb. Thresholds come from cross-validated "
         "predictions. The model is a research result and does not replace an Hb test.")
json.dump(model, open(DEST, "w"), indent=1)
print(f"saved {DEST}: intercept {m.intercept_:.3f}, threshold at 80% sensitivity {ops['0.8']['threshold']:.3f} "
      f"(sens {ops['0.8']['sensitivity']:.3f}, flagged {ops['0.8']['share_flagged']:.3f})")
