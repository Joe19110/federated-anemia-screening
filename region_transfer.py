"""Region transfer: does a model trained in three regions work in the fourth?

For each region R: train on the women of the other three regions (centralized ridge and FedAvg over
their wave-region clients), then score every woman in R. The reference is the usual grouped 5x10
cross-validation on all regions, scored on the women of R (the model has seen other women from R).
Region dummies are left out of both, since a held-out region has no training rows for its dummy.

Usage: python region_transfer.py <out dir> <lib dir>
Needs out/screening_cohort_plus.csv. Writes out/v2_region_transfer.csv
"""
import sys
<<<<<<< HEAD
import os
QUICK = os.environ.get("FL_QUICK") == "1"   # run_all.py --quick: 1 repeat of 5 folds instead of 10
REPS = 1 if QUICK else 10
=======
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
import fl_reg as F  # noqa: E402

ALPHA = 10.0
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
FEATS = ["tri2", "tri3", "ga", "ga2", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp",
         "pulse", "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
         "prior_hb", "prior_hb_missing"]
X = d[FEATS].to_numpy(float)
hb = d.us13.to_numpy(float)
y = d.anemia.to_numpy()
cut = np.where(d.trimester == 2, 10.5, 11.0)
reg = d.region.to_numpy()
cl = d.client.to_numpy()
pid = d.pid.to_numpy()
REGIONS = ["Java", "Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]


def auc(idx, p):
    return roc_auc_score(y[idx], cut[idx] - p)


# reference: grouped 5x10 CV on all regions (same features), out-of-fold predicted Hb per repeat
oof = np.zeros((10, len(d)))
<<<<<<< HEAD
for rep in range(REPS):
=======
for rep in range(10):
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
        a, b = prep(X[tr], X[te])
        oof[rep, te] = Ridge(alpha=ALPHA).fit(a, hb[tr]).predict(b)
print("all regions, no region dummies: CV AUROC",
      round(np.mean([roc_auc_score(y, cut - o) for o in oof]), 4))

rng = np.random.default_rng(7)
rows = []
for r in REGIONS:
    te = np.where(reg == r)[0]
    tr = np.where((reg != r) & ~np.isin(pid, pid[te]))[0]      # nobody in both
    a, b = prep(X[tr], X[te])
    pc = Ridge(alpha=ALPHA).fit(a, hb[tr]).predict(b)
    clients = sorted(set(cl[tr]))
    cls = [(a[cl[tr] == c], hb[tr][cl[tr] == c]) for c in clients]
    pf = F.predict(F.federated(cls, len(tr), ALPHA), b)
    # threshold for 80% sensitivity chosen in the training regions, then applied to the new region
    ptr = Ridge(alpha=ALPHA).fit(a, hb[tr]).predict(a)
    s_tr = cut[tr] - ptr
    thr = np.quantile(s_tr[y[tr] == 1], 0.20)
    s_te = cut[te] - pc
    flag = s_te >= thr
    within = np.array([auc(te, o[te]) for o in oof])
    mean_oof = oof[:, te].mean(0)
    # paired bootstrap over the women of R: leave-region-out minus within-region (mean OOF prediction)
    diffs = []
    for _ in range(2000):
        k = rng.choice(len(te), len(te))
        if y[te][k].min() == y[te][k].max():
            continue
        diffs.append(roc_auc_score(y[te][k], (cut[te] - pc)[k]) - roc_auc_score(y[te][k], (cut[te] - mean_oof)[k]))
    diffs = np.array(diffs)
    rows.append(dict(region=r, n=len(te), n_train=len(tr), train_clients=len(clients),
                     anemic_pct=100 * y[te].mean(),
                     within_auroc=within.mean(), transfer_central=auc(te, pc), transfer_fedavg=auc(te, pf),
                     diff=auc(te, pc) - auc(te, mean_oof), diff_lo=np.quantile(diffs, .025),
                     diff_hi=np.quantile(diffs, .975),
                     obs_hb=hb[te].mean(), pred_hb=pc.mean(), calib=pc.mean() - hb[te].mean(),
                     sens_at_train80=flag[y[te] == 1].mean(), spec_at_train80=(~flag)[y[te] == 0].mean(),
                     flagged_pct=100 * flag.mean(), max_abs_fed_vs_central=np.abs(pf - pc).max()))
res = pd.DataFrame(rows).round(4)
res.to_csv(f"{OUT}/v2_region_transfer.csv", index=False)
pd.set_option("display.width", 250)
print(res.to_string(index=False))
