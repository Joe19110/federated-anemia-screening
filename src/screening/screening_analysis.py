"""Main analysis (revised question): anemia SCREENING in pregnant women at an antenatal visit
without a blood test, federated vs centralized. IFLS3 + IFLS4 + IFLS5, any trimester (n=1,638),
12 wave x region clients.

Predictors are things a midwife has at the visit or on record, never the Hb result itself:
  trimester; age, gravida, height, urban; weight, BMI, blood pressure, pulse (measured at the visit);
  iron pills received so far, any antenatal care so far, education, region;
  symptoms in the last 4 weeks, self-rated health, days in bed (asked at the visit);
  her Hb from an earlier survey wave, where one exists (a past record).
Usage: python screening_analysis.py <data root> <out dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
from run_models_lib import federated, predict, prep  # noqa: E402
DIRS = {"5": f"{ROOT}/ifls", "4": f"{ROOT}/ifls4", "3": f"{ROOT}/ifls3"}
SYM_FILE = {"5": "b3b_ma2", "4": "b3b_ma2", "3": "b3b_ma1"}
KK_FILE = {"5": "b3b_kk1", "4": "b3b_kk1", "3": "b3b_kk"}
BODY = {"5": [("bus_us", {"us06": "weight", "us07a1": "sbp", "us07a2": "dbp", "us07ap": "pulse"})],
        "4": [("bus1_1", {"us06": "weight", "us07a1": "sbp", "us07a2": "dbp", "us07ap": "pulse"})],
        "3": [("bus2_1", {"us06": "weight"}), ("bus1_1", {"us07a": "sbp", "us07b": "dbp", "us08": "pulse"})]}


def rd(w, f, cols):
    d = pd.read_stata(f"{DIRS[w]}/{f}.dta", convert_categoricals=False, columns=cols)
    d["pid"] = pd.to_numeric(d.pidlink, errors="coerce")
    return d.drop(columns="pidlink")


def measured(d, col):
    return d[d[col].notna()].drop_duplicates("pid")


feat = pd.read_csv(f"{OUT}/extra_features.csv")
feat = feat[feat["mode"] == "all"].drop(columns="mode")
parts = []
for w in "543":
    c = pd.read_csv(f"{OUT}/cohort_all{'' if w == '5' else '_w' + w}.csv").assign(wave=int(w))
    c["pid"] = pd.to_numeric(c.pidlink)
    m = None
    for f, cols in BODY[w]:
        d = measured(rd(w, f, ["pidlink"] + list(cols)).rename(columns=cols), list(cols.values())[0])
        m = d if m is None else m.merge(d, on="pid", how="outer")
    c = c.merge(m, on="pid", how="left")
    ch = rd(w, "b4_ch1", ["pidlink", "ch06", "ch16f", "ch16g", "ch14"])
    ch = ch[ch.ch06 == 1].drop_duplicates("pid")
    ch["iron"] = (ch.ch16f == 1).astype(float)
    ch["iron_n"] = ch.ch16g.where(ch.ch16g.between(0, 400))
    ch["any_anc"] = (ch.ch14 == 1).astype(float)
    c = c.merge(ch[["pid", "iron", "iron_n", "any_anc"]], on="pid", how="left")
    sym = rd(w, SYM_FILE[w], ["pidlink", "matype", "ma01"])
    sym = sym[sym.matype.str.len() == 1]  # main symptom items only
    nsym = sym.assign(yes=(sym.ma01 == 1).astype(int)).groupby("pid").yes.sum().rename("n_symptoms")
    kk = rd(w, KK_FILE[w], ["pidlink", "kk01", "kk02b"]).drop_duplicates("pid")
    kk["self_health"] = kk.kk01.where(kk.kk01.between(1, 4))
    kk["days_bed"] = kk.kk02b.where(kk.kk02b.between(0, 31))
    c = c.merge(nsym, on="pid", how="left").merge(kk[["pid", "self_health", "days_bed"]], on="pid", how="left")
    parts.append(c)
df = pd.concat(parts, ignore_index=True).merge(feat, on=["wave", "pid"], how="left")
for col, lo, hi in [("weight", 25, 150), ("sbp", 60, 250), ("dbp", 30, 150), ("pulse", 30, 200)]:
    df[col] = df[col].where(df[col].between(lo, hi))
df["bmi"] = df.weight / (df.height / 100) ** 2
df["tri2"] = (df.trimester == 2).astype(float)
df["tri3"] = (df.trimester == 3).astype(float)
df["prior_hb_missing"] = df.prior_hb.isna().astype(float)
df["client"] = "IFLS" + df.wave.astype(str) + " " + df.region
for r in ["Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]:
    df["reg_" + r] = (df.region == r).astype(float)
df = df.reset_index(drop=True)
df.to_csv(f"{OUT}/screening_cohort.csv", index=False)

TRI = ["tri2", "tri3"]
BASE = TRI + ["age", "gravida", "height", "urban"]
VISIT = BASE + ["weight", "bmi", "sbp", "dbp", "pulse"]
HIST = VISIT + ["iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
                "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East"]
FULL = HIST + ["prior_hb", "prior_hb_missing"]
SETS = {"1 trimester only": TRI, "2 + age, gravida, height, urban": BASE,
        "3 + weight, BMI, blood pressure, pulse": VISIT,
        "4 + care history, symptoms, education, region": HIST,
        "5 + earlier Hb on record (main model)": FULL}
y = df.anemia.to_numpy()
cl = df.client.to_numpy()
CLIENTS = sorted(df.client.unique())
print(f"n={len(df)}, anemic={y.sum()} ({y.mean():.1%}), clients={len(CLIENTS)}")
print("missing:", df[FULL].isna().sum()[lambda s: s > 0].to_dict())

rows, oof = [], {m: np.zeros(len(df)) for m in ["Centralized", "FedAvg"]}
for rep in range(10):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep)
    for k, (tr, te) in enumerate(cv.split(df, y, df.pid)):
        fold = rep * 5 + k
        for name, feats in SETS.items():
            X = df[feats].to_numpy(float)
            Xtr, Xte = prep(X[tr], X[te])
            p = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            rows.append(dict(fold=fold, set=name, method="Centralized", auroc=roc_auc_score(y[te], p),
                             brier=brier_score_loss(y[te], p)))
            if name.startswith("5"):
                if rep == 0:
                    oof["Centralized"][te] = p
                cls = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in CLIENTS]
                pf = predict(federated(cls, len(tr)), Xte)
                pp = predict(federated(cls, len(tr), mu=0.1), Xte)
                if rep == 0:
                    oof["FedAvg"][te] = pf
                lo = np.empty(len(te))
                for c, (Xc, yc) in zip(CLIENTS, cls):
                    mm = cl[te] == c
                    if mm.any():
                        lo[mm] = (yc.mean() if len(np.unique(yc)) < 2 else
                                  LogisticRegression(C=1.0, max_iter=3000).fit(Xc, yc).predict_proba(Xte[mm])[:, 1])
                gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                    min_samples_leaf=20, random_state=rep)
                pg = gb.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                for mth, q in [("FedAvg", pf), ("FedProx", pp), ("Local-only", lo), ("Gradient boosting", pg)]:
                    rows.append(dict(fold=fold, set=name, method=mth, auroc=roc_auc_score(y[te], q),
                                     brier=brier_score_loss(y[te], q)))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/screening_cv_folds.csv", index=False)
summ = res.groupby(["set", "method"]).agg(auroc=("auroc", "mean"), sd=("auroc", "std"),
                                          lo=("auroc", lambda s: s.quantile(.025)),
                                          hi=("auroc", lambda s: s.quantile(.975)),
                                          brier=("brier", "mean")).round(3)
summ.to_csv(f"{OUT}/screening_summary.csv")
print(summ.to_string())
main = "5 + earlier Hb on record (main model)"
piv = res[res.set == main].pivot(index="fold", columns="method", values="auroc")
for m in ["FedAvg", "FedProx", "Local-only", "Gradient boosting"]:
    d = piv[m] - piv["Centralized"]
    print(f"{m} - Centralized: {d.mean():+.3f} ({d.quantile(.025):+.3f} to {d.quantile(.975):+.3f}), up in {(d > 0).mean():.0%}")
pc = res[res.method == "Centralized"].pivot(index="fold", columns="set", values="auroc")
names = list(SETS)
for a, b in zip(names[1:], names[:-1]):
    d = pc[a] - pc[b]
    print(f"step '{a}' vs previous: {d.mean():+.3f} ({d.quantile(.025):+.3f} to {d.quantile(.975):+.3f})")
print("baseline Brier (always predict prevalence):", round(y.mean() * (1 - y.mean()), 3))

# screening operating points from out-of-fold predictions (first repetition)
ops = []
for m, p in oof.items():
    fpr, tpr, thr = roc_curve(y, p)
    for target in (0.8, 0.9):
        i = np.argmax(tpr >= target)
        sens, spec = tpr[i], 1 - fpr[i]
        flagged = (p >= thr[i]).mean()
        ppv = y[p >= thr[i]].mean()
        npv = 1 - y[p < thr[i]].mean()
        ops.append(dict(method=m, target_sens=target, sensitivity=round(sens, 3), specificity=round(spec, 3),
                        share_flagged=round(flagged, 3), ppv=round(ppv, 3), npv=round(npv, 3)))
ops = pd.DataFrame(ops)
ops.to_csv(f"{OUT}/screening_operating_points.csv", index=False)
print(ops.to_string(index=False))

# temporal validation: train on two waves, test on the third
tv = []
for w in [5, 4, 3]:
    tr, te = np.where(df.wave != w)[0], np.where(df.wave == w)[0]
    X = df[FULL].to_numpy(float)
    Xtr, Xte = prep(X[tr], X[te])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    cls = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in sorted(set(cl[tr]))]
    pf = predict(federated(cls, len(tr)), Xte)
    tv.append(dict(test_wave=f"IFLS{w}", n=len(te), centralized=round(roc_auc_score(y[te], p), 3),
                   fedavg=round(roc_auc_score(y[te], pf), 3), mean_pred=round(p.mean(), 3),
                   observed=round(y[te].mean(), 3)))
tv = pd.DataFrame(tv)
tv.to_csv(f"{OUT}/screening_temporal.csv", index=False)
print(tv.to_string(index=False))

# permutation test for the main model (labels shuffled within wave)
rng = np.random.default_rng(1)
X = df[FULL].to_numpy(float)


def cv_mean(yy, reps, seed0):
    a = []
    for rep in range(reps):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed0 + rep).split(df, yy, df.pid):
            Xtr, Xte = prep(X[tr], X[te])
            a.append(roc_auc_score(yy[te], LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, yy[tr]).predict_proba(Xte)[:, 1]))
    return np.mean(a)


obs = piv["Centralized"].mean()
null = []
for i in range(100):
    yp = y.copy()
    for w in [5, 4, 3]:
        mm = df.wave.values == w
        yp[mm] = rng.permutation(yp[mm])
    null.append(cv_mean(yp, 1, 2000 + i))
null = np.array(null)
pd.DataFrame({"null_auroc": null}).to_csv(f"{OUT}/screening_permutation.csv", index=False)
print(f"permutation: observed {obs:.3f}, null mean {null.mean():.3f}, max {null.max():.3f}, "
      f"p = {(1 + (null >= obs).sum()) / (1 + len(null)):.3f}")

Xf, _ = prep(df[FULL].to_numpy(float), df[FULL].to_numpy(float))
orr = pd.Series(np.exp(LogisticRegression(C=1.0, max_iter=3000).fit(Xf, y).coef_[0]), index=FULL).round(2)
orr.to_csv(f"{OUT}/screening_coefficients.csv")
print(orr.to_string())
print(df.groupby("anemia")[["sbp", "dbp", "pulse", "bmi", "n_symptoms", "self_health", "prior_hb"]].mean().round(2))
