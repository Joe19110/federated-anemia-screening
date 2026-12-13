"""Checks prompted by a review of the paper. Same 50 grouped folds and features as screening_v2.py.

1. Baseline RMSE of predicting the training mean Hb for everyone.
2. FedAvg with a 10-round budget when Hb is standardized (same as starting the intercept at the mean).
3. DP-FedAvg schedule with clipping but no noise (epsilon = infinity), to separate noise from schedule.
4. The realistic model without an earlier-wave Hb: CV AUROC (centralized, FedAvg) and the eastern test.
5. Learning curve on the pregnant women: 25, 50, 75 and 100% of each training fold.
6. One-shot ridge from summed X'X and X'y: does it equal centralized ridge?
7. Ridge penalty chosen by inner grouped CV on each training fold.

Usage: python feedback_checks.py <out dir> <lib dir>
Writes out/v2_feedback_checks.csv and prints a summary.
"""
import sys
import os
QUICK = os.environ.get("FL_QUICK") == "1"   # run_all.py --quick: 1 repeat of 5 folds instead of 10
REPS = 1 if QUICK else 10

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
import fl_reg as F  # noqa: E402

ALPHA, DELTA = 10.0, 1e-5
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
e = pd.read_csv(f"{OUT}/east_cohort.csv")
GA = ["tri2", "tri3", "ga", "ga2"]
BASE = GA + ["age", "gravida", "height", "urban"]
VISIT = BASE + ["weight", "bmi", "sbp", "dbp", "pulse"]
REG = ["reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East"]
HIST = VISIT + ["iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed"] + REG
FULL = HIST + ["prior_hb", "prior_hb_missing"]
NOPRIOR_NOREG = [f for f in HIST if f not in REG]
hb = d.us13.to_numpy(float)
y = d.anemia.to_numpy()
cut = np.where(d.trimester == 2, 10.5, 11.0)
cl = d.client.to_numpy()
CL = sorted(set(cl))
print(f"Hb mean {hb.mean():.3f}, SD {hb.std():.3f}")


def auc(idx, p):
    return roc_auc_score(y[idx], cut[idx] - p)


def rmse(idx, p):
    return float(np.sqrt(np.mean((hb[idx] - p) ** 2)))


rows = []
chosen_alpha = []
for rep in range(REPS):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid))
    for k, (tr, te) in enumerate(folds):
        fold = rep * 5 + k
        r = dict(fold=fold)
        X = d[FULL].to_numpy(float)
        Xtr, Xte = prep(X[tr], X[te])
        mu, sd = hb[tr].mean(), hb[tr].std()
        r["rmse_mean_only"] = rmse(te, np.full(len(te), mu))
        pc = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
        r["central_auroc"], r["central_rmse"] = auc(te, pc), rmse(te, pc)
        cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
        clsS = [(a, (b - mu) / sd) for a, b in cls]
        # 2. ten rounds, raw Hb (paper) and standardized Hb (FedAvg on z-scores, then back-transformed)
        p10 = F.predict(F.federated(cls, len(tr), ALPHA, rounds=10), Xte)
        r["fed10_raw_auroc"], r["fed10_raw_rmse"] = auc(te, p10), rmse(te, p10)
        for R in (5, 10, 20, 40):
            # ridge on (y - mu)/sd with the same alpha has the same solution after back-transforming,
            # so only the optimization path changes (the intercept no longer has to climb from 0 to ~11)
            q = F.predict(F.federated(clsS, len(tr), ALPHA, rounds=R), Xte) * sd + mu
            r[f"fed{R}_std_auroc"], r[f"fed{R}_std_rmse"] = auc(te, q), rmse(te, q)
        # 3. DP schedule without noise
        w, _ = F.dp_federated(clsS, ALPHA, np.inf, DELTA, np.random.default_rng(0))
        q = F.predict(w, Xte) * sd + mu
        r["dp_inf_auroc"], r["dp_inf_rmse"] = auc(te, q), rmse(te, q)
        # 4. realistic model, no earlier Hb
        Xh = d[HIST].to_numpy(float)
        Ah, Bh = prep(Xh[tr], Xh[te])
        ph = Ridge(alpha=ALPHA).fit(Ah, hb[tr]).predict(Bh)
        clsh = [(Ah[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
        pfh = F.predict(F.federated(clsh, len(tr), ALPHA), Bh)
        r["noprior_central_auroc"], r["noprior_fedavg_auroc"] = auc(te, ph), auc(te, pfh)
        Xn = d[NOPRIOR_NOREG].to_numpy(float)
        An, Bn = prep(Xn[tr], Xn[te])
        r["noprior_noreg_central_auroc"] = auc(te, Ridge(alpha=ALPHA).fit(An, hb[tr]).predict(Bn))
        # 5. learning curve: random share of training women (whole women, fixed seed per fold)
        rng = np.random.default_rng(500 + fold)
        women = np.unique(d.pid.to_numpy()[tr])
        for share in (0.25, 0.5, 0.75):
            keep = np.isin(d.pid.to_numpy()[tr], rng.choice(women, int(share * len(women)), replace=False))
            A, B = prep(X[tr][keep], X[te])
            r[f"lc{int(share * 100)}_auroc"] = auc(te, Ridge(alpha=ALPHA).fit(A, hb[tr][keep]).predict(B))
        # 6. one-shot ridge from summed sufficient statistics (intercept unpenalized)
        p_ = Xtr.shape[1] + 1
        G, h = np.zeros((p_, p_)), np.zeros(p_)
        for a, b in cls:
            Z = np.hstack([np.ones((len(b), 1)), a])
            G += Z.T @ Z
            h += Z.T @ b
        G[1:, 1:] += ALPHA * np.eye(p_ - 1)
        wos = np.linalg.solve(G, h)
        r["oneshot_max_abs_diff"] = np.abs(np.hstack([np.ones((len(te), 1)), Xte]) @ wos - pc).max()
        # 7. penalty by inner grouped CV on the training fold
        best, best_a = -1, None
        for a_ in [1, 10, 100, 300, 1000]:
            sc = []
            for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=rep).split(Xtr, y[tr], d.pid.iloc[tr]):
                A, B = prep(X[tr][itr], X[tr][iva])
                sc.append(roc_auc_score(y[tr][iva], cut[tr][iva] - Ridge(alpha=a_).fit(A, hb[tr][itr]).predict(B)))
            if np.mean(sc) > best:
                best, best_a = np.mean(sc), a_
        chosen_alpha.append(best_a)
        r["tuned_alpha_auroc"] = auc(te, Ridge(alpha=best_a).fit(Xtr, hb[tr]).predict(Xte))
        rows.append(r)
    print(f"repeat {rep + 1}/{REPS}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/v2_feedback_checks.csv", index=False)
m = res.mean()
print(m.round(4).to_string())
dpf = pd.read_csv(f"{OUT}/v2_cv_folds.csv")
dpf = dpf[dpf.set.str.startswith("5")].pivot(index="fold", columns="method", values="auroc")
for eps in ["10", "3", "1"]:
    dd = dpf[f"DP-FedAvg, eps={eps}"].to_numpy() - res.dp_inf_auroc.to_numpy()
    print(f"noise cost at eps={eps}: {dd.mean():+.4f} ({np.quantile(dd, .025):+.4f}, {np.quantile(dd, .975):+.4f})")
dd = res.dp_inf_auroc - res.central_auroc
print(f"DP schedule without noise vs centralized: {dd.mean():+.4f} ({dd.quantile(.025):+.4f}, {dd.quantile(.975):+.4f})")
print("chosen alpha counts:", pd.Series(chosen_alpha).value_counts().to_dict())
dd = res.tuned_alpha_auroc - res.central_auroc
print(f"tuned alpha minus alpha 10: {dd.mean():+.4f} ({dd.quantile(.025):+.4f}, {dd.quantile(.975):+.4f})")

# eastern test with the realistic model (no earlier Hb, no region indicators)
Xw, Xe = d[NOPRIOR_NOREG].to_numpy(float), e[NOPRIOR_NOREG].to_numpy(float)
A, B = prep(Xw, Xe)
pe = Ridge(alpha=ALPHA).fit(A, hb).predict(B)
ce = np.where(e.trimester == 2, 10.5, 11.0)
print(f"east, model without earlier Hb: AUROC {roc_auc_score(e.anemia, ce - pe):.4f}, "
      f"pred {pe.mean():.3f} vs obs {e.us13.mean():.3f}")
