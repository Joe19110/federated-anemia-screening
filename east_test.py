"""Test the screening model in eastern Indonesia (IFLS East 2012, 129 pregnant women).

Part 1, transfer: train on the 1,638 IFLS3-5 women (centralized ridge and FedAvg over the 12 clients),
score every eastern woman. Region indicators are left out, as in region_transfer.py.
Part 2, joining as a client: grouped 5-fold cross-validation inside the eastern cohort, repeated 10 times.
In each fold the eastern training women either (a) are not used (IFLS-only model), (b) join FedAvg as a
13th client, or (c) train a model alone (local-only). All are scored on the same eastern test women.

Usage: python east_test.py <out dir> <lib dir>
Needs out/screening_cohort_plus.csv and out/east_cohort.csv. Writes out/v2_east_*.csv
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
from sklearn.model_selection import StratifiedKFold

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
import fl_reg as F  # noqa: E402

ALPHA = 10.0
FEATS = ["tri2", "tri3", "ga", "ga2", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp",
         "pulse", "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
         "prior_hb", "prior_hb_missing"]
w = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
e = pd.read_csv(f"{OUT}/east_cohort.csv")
Xw, hw, yw = w[FEATS].to_numpy(float), w.us13.to_numpy(float), w.anemia.to_numpy()
cw = np.where(w.trimester == 2, 10.5, 11.0)
Xe, he, ye = e[FEATS].to_numpy(float), e.us13.to_numpy(float), e.anemia.to_numpy()
ce = np.where(e.trimester == 2, 10.5, 11.0)
clw = w.client.to_numpy()
CL = sorted(set(clw))
rng = np.random.default_rng(11)


def boot_auc(y, s, n=2000):
    v = []
    for _ in range(n):
        k = rng.choice(len(y), len(y))
        if y[k].min() != y[k].max():
            v.append(roc_auc_score(y[k], s[k]))
    return np.quantile(v, [.025, .975])


# ---- part 1: transfer -----------------------------------------------------------------------------
a, b = prep(Xw, Xe)
pc = Ridge(alpha=ALPHA).fit(a, hw).predict(b)
cls = [(a[clw == c], hw[clw == c]) for c in CL]
pf = F.predict(F.federated(cls, len(w), ALPHA), b)
pin = Ridge(alpha=ALPHA).fit(a, hw).predict(a)
thr = np.quantile((cw - pin)[yw == 1], 0.20)            # 80% sensitivity cutoff, set in IFLS
rows = []
for name, p in [("Centralized (IFLS only)", pc), ("FedAvg (IFLS only)", pf)]:
    s = ce - p
    lo, hi = boot_auc(ye, s)
    flag = s >= thr
    rows.append(dict(model=name, n=len(e), anemic=int(ye.sum()), auroc=roc_auc_score(ye, s), lo=lo, hi=hi,
                     obs_hb=he.mean(), pred_hb=p.mean(), calib=p.mean() - he.mean(),
                     slope=np.polyfit(p, he, 1)[0],
                     sens_at_ifls80=flag[ye == 1].mean(), spec_at_ifls80=(~flag)[ye == 0].mean(),
                     flagged_pct=100 * flag.mean()))
t1 = pd.DataFrame(rows)
t1.round(4).to_csv(f"{OUT}/v2_east_transfer.csv", index=False)
pd.set_option("display.width", 250)
print(t1.round(3).to_string(index=False))
print("max |FedAvg - centralized| predicted Hb:", np.abs(pf - pc).max().round(4))

# by trimester (transfer, centralized)
for t in (1, 2, 3):
    m = e.trimester.to_numpy() == t
    if ye[m].min() != ye[m].max():
        print(f"trimester {t}: n={m.sum()} anemic={ye[m].sum()} AUROC={roc_auc_score(ye[m], (ce - pc)[m]):.3f} "
              f"pred {pc[m].mean():.2f} obs {he[m].mean():.2f}")

# ---- part 2: the east joins as a client ---------------------------------------------------------
<<<<<<< HEAD
oof = {k: np.zeros((REPS, len(e))) for k in ["IFLS only", "FedAvg + east client", "East local-only",
                                          "Centralized IFLS + east", "IFLS only + local intercept",
                                          "FedAvg + east client + local intercept"]}
for rep in range(REPS):
=======
oof = {k: np.zeros((10, len(e))) for k in ["IFLS only", "FedAvg + east client", "East local-only",
                                          "Centralized IFLS + east", "IFLS only + local intercept",
                                          "FedAvg + east client + local intercept"]}
for rep in range(10):
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(Xe, ye):
        # (a) IFLS only, scaled on IFLS
        m0 = Ridge(alpha=ALPHA).fit(a, hw)
        oof["IFLS only"][rep, te] = m0.predict(prep(Xw, Xe[te])[1])
        # the eastern site shifts the shared model by its own mean error (needs only its own tested women)
        shift0 = (he[tr] - m0.predict(prep(Xw, Xe[tr])[1])).mean()
        oof["IFLS only + local intercept"][rep, te] = oof["IFLS only"][rep, te] + shift0
        # (b) FedAvg with the eastern training women as a 13th client; scaling from all training rows
        Xall = np.vstack([Xw, Xe[tr]])
        A, B = prep(Xall, Xe[te])
        Aw, Ae = A[:len(w)], A[len(w):]
        cls13 = [(Aw[clw == c], hw[clw == c]) for c in CL] + [(Ae, he[tr])]
        wf = F.federated(cls13, len(Xall), ALPHA)
        oof["FedAvg + east client"][rep, te] = F.predict(wf, B)
        oof["FedAvg + east client + local intercept"][rep, te] = F.predict(wf, B) + (he[tr] - F.predict(wf, Ae)).mean()
        oof["Centralized IFLS + east"][rep, te] = Ridge(alpha=ALPHA).fit(A, np.r_[hw, he[tr]]).predict(B)
        # (c) eastern women alone
        keep = [i for i, f in enumerate(FEATS) if f not in ("prior_hb", "prior_hb_missing")]  # empty in the east
        A2, B2 = prep(Xe[tr][:, keep], Xe[te][:, keep])
        oof["East local-only"][rep, te] = Ridge(alpha=ALPHA).fit(A2, he[tr]).predict(B2)
rows = []
base = oof["IFLS only"]
for k, P in oof.items():
<<<<<<< HEAD
    aucs = np.array([roc_auc_score(ye, ce - P[r]) for r in range(REPS)])
    d = np.array([roc_auc_score(ye, ce - P[r]) - roc_auc_score(ye, ce - base[r]) for r in range(REPS)])
    sens = np.mean([((ce - P[r]) >= thr)[ye == 1].mean() for r in range(REPS)])
    spec = np.mean([((ce - P[r]) < thr)[ye == 0].mean() for r in range(REPS)])
    flag = np.mean([((ce - P[r]) >= thr).mean() for r in range(REPS)])
=======
    aucs = np.array([roc_auc_score(ye, ce - P[r]) for r in range(10)])
    d = np.array([roc_auc_score(ye, ce - P[r]) - roc_auc_score(ye, ce - base[r]) for r in range(10)])
    sens = np.mean([((ce - P[r]) >= thr)[ye == 1].mean() for r in range(10)])
    spec = np.mean([((ce - P[r]) < thr)[ye == 0].mean() for r in range(10)])
    flag = np.mean([((ce - P[r]) >= thr).mean() for r in range(10)])
>>>>>>> 41af75e5f5fcdcdbc783532f6c35b445947686db
    rows.append(dict(model=k, auroc=aucs.mean(), auroc_min=aucs.min(), auroc_max=aucs.max(),
                     diff_vs_ifls_only=d.mean(), calib=(P.mean(0) - he).mean(),
                     rmse=np.sqrt(((P - he) ** 2).mean()), sens_at_ifls80=sens, spec_at_ifls80=spec,
                     flagged_pct=100 * flag))
t2 = pd.DataFrame(rows)
t2.round(4).to_csv(f"{OUT}/v2_east_client.csv", index=False)
print(t2.round(3).to_string(index=False))
# paired bootstrap for FedAvg + east client vs IFLS only, using repeat-averaged predictions
pa, pb = oof["FedAvg + east client"].mean(0), base.mean(0)
dd = []
for _ in range(2000):
    k = rng.choice(len(ye), len(ye))
    if ye[k].min() != ye[k].max():
        dd.append(roc_auc_score(ye[k], (ce - pa)[k]) - roc_auc_score(ye[k], (ce - pb)[k]))
print("FedAvg+east minus IFLS-only AUROC, 95% bootstrap:", np.quantile(dd, [.025, .975]).round(3))
