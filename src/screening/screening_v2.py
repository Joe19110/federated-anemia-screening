"""Screening analysis, version 2: federated ridge regression on the Hb value.
The model predicts each woman's Hb from routine information; she is flagged when the predicted Hb is
low. Ranking score = trimester cutoff - predicted Hb. Outcome for AUROC: anemia by WHO trimester cutoffs.

Usage: python screening_v2.py <out dir> <lib dir>
Needs out/screening_cohort_plus.csv (from screening_more_features.py).
Writes out/v2_*.csv
"""
import sys
import os
QUICK = os.environ.get("FL_QUICK") == "1"   # run_all.py --quick: 1 repeat of 5 folds instead of 10
REPS = 1 if QUICK else 10
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, roc_curve

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import prep  # noqa: E402
import fl_reg as F  # noqa: E402

ALPHA, DELTA = 10.0, 1e-5
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
GA = ["tri2", "tri3", "ga", "ga2"]
BASE = GA + ["age", "gravida", "height", "urban"]
VISIT = BASE + ["weight", "bmi", "sbp", "dbp", "pulse"]
HIST = VISIT + ["iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
                "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East"]
FULL = HIST + ["prior_hb", "prior_hb_missing"]
SETS = {"1 gestational age": GA, "2 + age, gravida, height, urban": BASE,
        "3 + weight, BMI, blood pressure, pulse": VISIT,
        "4 + care history, symptoms, education, region": HIST,
        "5 + earlier Hb on record (main model)": FULL}
MAIN = "5 + earlier Hb on record (main model)"
hb = d.us13.to_numpy(float)
y = d.anemia.to_numpy()
cut = np.where(d.trimester == 2, 10.5, 11.0)
cl = d.client.to_numpy()
CL = sorted(set(cl))
X = d[FULL].to_numpy(float)
print(f"n={len(d)} anemic={y.sum()} clients={len(CL)} features={len(FULL)} weights={len(FULL) + 1}")


def auc(idx, pred_hb):
    return roc_auc_score(y[idx], cut[idx] - pred_hb)


def rmse(idx, pred_hb):
    return float(np.sqrt(np.mean((hb[idx] - pred_hb) ** 2)))


rows, oof_rows, diffs = [], [], []
folds = []
for rep in range(REPS):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
        folds.append((rep, tr, te))
for fold, (rep, tr, te) in enumerate(folds):
    rng = np.random.default_rng(10_000 + fold)
    for name, feats in SETS.items():
        Xs = d[feats].to_numpy(float)
        Xtr, Xte = prep(Xs[tr], Xs[te])
        p = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
        rows.append(dict(fold=fold, set=name, method="Centralized", auroc=auc(te, p), rmse=rmse(te, p)))
    Xtr, Xte = prep(X[tr], X[te])
    pc = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
    cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
    pf = F.predict(F.federated(cls, len(tr), ALPHA), Xte)
    pf10 = F.predict(F.federated(cls, len(tr), ALPHA, rounds=10), Xte)
    pp = F.predict(F.federated(cls, len(tr), ALPHA, mu=0.1), Xte)
    mu_y, sd_y = hb[tr].mean(), hb[tr].std()
    clsS = [(a, (b - mu_y) / sd_y) for a, b in cls]
    dps = {}
    for eps in [10, 3, 1]:
        w, _ = F.dp_federated(clsS, ALPHA, eps, DELTA, rng)
        dps[eps] = F.predict(w, Xte) * sd_y + mu_y
    lo = np.empty(len(te))
    for c, (Xc, yc) in zip(CL, cls):
        m = cl[te] == c
        if m.any():
            lo[m] = Ridge(alpha=ALPHA).fit(Xc, yc).predict(Xte[m])
    gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                       random_state=rep).fit(X[tr], hb[tr]).predict(X[te])
    lg = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    out = {"FedAvg": pf, "FedAvg, 10 rounds": pf10, "FedProx": pp, "DP-FedAvg, eps=10": dps[10],
           "DP-FedAvg, eps=3": dps[3], "DP-FedAvg, eps=1": dps[1], "Local-only": lo, "Gradient boosting": gb}
    for mth, q in out.items():
        rows.append(dict(fold=fold, set=MAIN, method=mth, auroc=auc(te, q), rmse=rmse(te, q)))
    rows.append(dict(fold=fold, set=MAIN, method="Logistic on yes/no label", auroc=roc_auc_score(y[te], lg),
                     rmse=np.nan))
    diffs.append(dict(fold=fold, mean_abs_hb_diff=np.abs(pf - pc).mean(), max_abs_hb_diff=np.abs(pf - pc).max()))
    for i, j in enumerate(te):
        oof_rows.append((rep, j, pc[i], pf[i], lo[i]))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/v2_cv_folds.csv", index=False)
q = lambda a: (lambda s: s.quantile(a))  # noqa: E731
summ = res.groupby(["set", "method"], sort=False).agg(auroc=("auroc", "mean"), sd=("auroc", "std"),
                                                      lo=("auroc", q(.025)), hi=("auroc", q(.975)),
                                                      rmse=("rmse", "mean")).round(4)
summ.to_csv(f"{OUT}/v2_summary.csv")
print(summ.to_string())
piv = res[res.set == MAIN].pivot(index="fold", columns="method", values="auroc")
prow = []
for m in piv.columns:
    if m == "Centralized":
        continue
    dd = piv[m] - piv["Centralized"]
    prow.append(dict(method=m, diff=dd.mean(), lo=dd.quantile(.025), hi=dd.quantile(.975), share_lower=(dd < 0).mean()))
pdiff = pd.DataFrame(prow).round(4)
pdiff.to_csv(f"{OUT}/v2_paired.csv", index=False)
print(pdiff.to_string(index=False))
pc_ = res[res.method == "Centralized"].pivot(index="fold", columns="set", values="auroc")
names = list(SETS)
for a, b in zip(names[:-1], names[1:]):
    g = pc_[b] - pc_[a]
    print(f"gain {b[:28]:28s} {g.mean():+.4f} ({g.quantile(.025):+.4f}, {g.quantile(.975):+.4f})")
dd = pd.DataFrame(diffs)
print("FedAvg vs centralized predicted Hb: mean abs diff", dd.mean_abs_hb_diff.mean().round(4),
      "max", dd.max_abs_hb_diff.max().round(3))
dd.to_csv(f"{OUT}/v2_fedavg_vs_central_hb.csv", index=False)

# per-client AUROC (pooled out-of-fold predictions per repeat)
oof = pd.DataFrame(oof_rows, columns=["rep", "i", "Centralized", "FedAvg", "Local-only"])
pcr = []
for rep, g in oof.groupby("rep"):
    for c in CL:
        gg = g[cl[g.i] == c]
        idx = gg.i.to_numpy()
        pcr.append(dict(rep=rep, client=c, n=len(idx), **{m: auc(idx, gg[m].to_numpy())
                                                          for m in ["Centralized", "FedAvg", "Local-only"]}))
pcl = pd.DataFrame(pcr).groupby(["client", "n"])[["Centralized", "FedAvg", "Local-only"]].mean().reset_index()
pcl["gain"] = pcl.FedAvg - pcl["Local-only"]
pcl = pcl.sort_values("n").round(4)
pcl.to_csv(f"{OUT}/v2_perclient.csv", index=False)
print(pcl.to_string(index=False))
print("FedAvg > local in", (pcl.gain > 0).sum(), "of 12; mean gain <100:", pcl[pcl.n < 100].gain.mean().round(4),
      ">=100:", pcl[pcl.n >= 100].gain.mean().round(4))

# operating points from repeat 0 pooled out-of-fold predictions
o0 = oof[oof.rep == 0].sort_values("i")
idx = o0.i.to_numpy()
oprow = []
for m in ["Centralized", "FedAvg"]:
    s = cut[idx] - o0[m].to_numpy()
    fpr, tpr, thr = roc_curve(y[idx], s)
    for t in [0.8, 0.9]:
        k = np.argmax(tpr >= t)
        flag = s >= thr[k]
        tp = (flag & (y[idx] == 1)).sum(); fp = (flag & (y[idx] == 0)).sum()
        tn = (~flag & (y[idx] == 0)).sum(); fn = (~flag & (y[idx] == 1)).sum()
        oprow.append(dict(method=m, target_sens=t, sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                          share_flagged=flag.mean(), ppv=tp / (tp + fp), npv=tn / (tn + fn)))
    # the simple rule: flag when predicted Hb is below the cutoff
    flag = o0[m].to_numpy() < cut[idx]
    tp = (flag & (y[idx] == 1)).sum(); fn = (~flag & (y[idx] == 1)).sum()
    tn = (~flag & (y[idx] == 0)).sum(); fp = (flag & (y[idx] == 0)).sum()
    oprow.append(dict(method=m, target_sens="pred Hb < cutoff", sensitivity=tp / (tp + fn),
                      specificity=tn / (tn + fp), share_flagged=flag.mean(), ppv=tp / (tp + fp), npv=tn / (tn + fn)))
op = pd.DataFrame(oprow).round(3)
op.to_csv(f"{OUT}/v2_operating_points.csv", index=False)
o0[["i", "Centralized", "FedAvg", "Local-only"]].assign(anemia=y[idx], cut=cut[idx]).to_csv(
    f"{OUT}/v2_oof_rep0.csv", index=False)
print(op.to_string(index=False))

# permutation test: shuffle (Hb, anemia, cutoff) rows within wave, centralized ridge, all 50 folds
rng = np.random.default_rng(2026)
obs = piv["Centralized"].mean()
null = []
waves = d.wave.to_numpy()
for s in range(20 if QUICK else 100):
    perm = np.arange(len(d))
    for w in np.unique(waves):
        ix = np.where(waves == w)[0]
        perm[ix] = rng.permutation(ix)
    hb_s, y_s = hb[perm], y[perm]   # each woman keeps her own trimester and cutoff
    a = []
    for rep, tr, te in folds:
        Xtr, Xte = prep(X[tr], X[te])
        p = Ridge(alpha=ALPHA).fit(Xtr, hb_s[tr]).predict(Xte)
        a.append(roc_auc_score(y_s[te], cut[te] - p))
    null.append(np.mean(a))
null = np.array(null)
pd.DataFrame({"null_auroc": null}).to_csv(f"{OUT}/v2_permutation.csv", index=False)
print(f"permutation: observed {obs:.4f}, null mean {null.mean():.4f}, max {null.max():.4f}, "
      f"p = {(1 + (null >= obs).sum()) / (1 + len(null)):.3f}")

# temporal validation: train on two waves, test on the third
trow = []
for w in [5, 4, 3]:
    tr = np.where(waves != w)[0]; te = np.where(waves == w)[0]
    Xtr, Xte = prep(X[tr], X[te])
    pc = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
    cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL if (cl[tr] == c).any()]
    pf = F.predict(F.federated(cls, len(tr), ALPHA), Xte)
    trow.append(dict(test_wave=f"IFLS{w}", n=len(te), centralized=auc(te, pc), fedavg=auc(te, pf),
                     pred_mean_hb=pc.mean(), obs_mean_hb=hb[te].mean(),
                     pred_anemic=(pc < cut[te]).mean(), obs_anemic=y[te].mean()))
tv = pd.DataFrame(trow).round(3)
tv.to_csv(f"{OUT}/v2_temporal.csv", index=False)
print(tv.to_string(index=False))

# partial participation over all 50 folds
prow = []
for fold, (rep, tr, te) in enumerate(folds):
    Xtr, Xte = prep(X[tr], X[te])
    cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
    for k in [3, 6]:
        rng = np.random.default_rng(1000 + fold)
        p = F.predict(F.federated(cls, len(tr), ALPHA, k=k, rng=rng), Xte)
        prow.append(dict(fold=fold, k=k, auroc=auc(te, p)))
pp = pd.DataFrame(prow).merge(piv["Centralized"].rename("central").reset_index(), on="fold")
pp["diff"] = pp.auroc - pp.central
ps = pp.groupby("k").agg(auroc=("auroc", "mean"), diff=("diff", "mean"), lo=("diff", q(.025)),
                         hi=("diff", q(.975))).round(4)
ps["bytes_per_round"] = ps.index * 2 * (len(FULL) + 1) * 8
ps.to_csv(f"{OUT}/v2_participation.csv")
print(ps.to_string())

# convergence on one split
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=7).split(X, y, d.pid))
Xtr, Xte = prep(X[tr], X[te])
pcen = Ridge(alpha=ALPHA).fit(Xtr, hb[tr]).predict(Xte)
cen, cen_rmse = auc(te, pcen), rmse(te, pcen)
cls = [(Xtr[cl[tr] == c], hb[tr][cl[tr] == c]) for c in CL]
crow = []
for e in [1, 5, 20]:
    for mu in [0.0, 1.0]:
        F.federated(cls, len(tr), ALPHA, rounds=60 if QUICK else 300, epochs=e, mu=mu,
                    callback=lambda r, w, e=e, mu=mu: crow.append(
                        dict(local_steps=e, mu=mu, round=r, auroc=auc(te, F.predict(w, Xte)),
                             rmse=rmse(te, F.predict(w, Xte)))))
cv = pd.DataFrame(crow)
cv["centralized"] = cen
cv["centralized_rmse"] = cen_rmse
cv.to_csv(f"{OUT}/v2_convergence.csv", index=False)
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    ok = g[(g.rmse - cen_rmse) <= 0.005]
    print(f"E={e} mu={mu}: RMSE within 0.005 g/dL of centralized ({cen_rmse:.4f}) from round",
          ok["round"].min() if len(ok) else None, "final AUROC", round(g.auroc.iloc[-1], 4), "central", round(cen, 4))

# coefficients on all data (g/dL of Hb per SD)
Xa, _ = prep(X, X)
coef = pd.Series(Ridge(alpha=ALPHA).fit(Xa, hb).coef_, index=FULL).round(3)
coef.to_csv(f"{OUT}/v2_coefficients.csv")
print(coef.sort_values().to_string())
for eps in [10, 3, 1]:
    print("eps", eps, "noise multiplier", round(F.sigma_for_eps(eps, DELTA, 50), 2))
