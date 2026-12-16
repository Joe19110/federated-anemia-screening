"""Do extra first-visit predictors raise the AUROC? Three-wave third-trimester cohort (n=618).

Usage: python better_predictors.py <out dir> <lib dir>
Same grouped 5-fold CV x 10 repeats as run_models_combined.py.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from run_models_lib import federated, predict, prep  # noqa: E402

f = pd.read_csv(f"{OUT}/extra_features.csv")
f = f[f["mode"] == "tm3"].drop(columns="mode")
parts = [pd.read_csv(f"{OUT}/cohort_tm3{'' if w == '5' else '_w' + w}.csv").assign(wave=int(w)) for w in "543"]
df = pd.concat(parts, ignore_index=True)
df["pid"] = pd.to_numeric(df.pidlink)
df = df.merge(f, on=["wave", "pid"], how="left")
df["client"] = df.wave.astype(str) + df.region
df["prior_hb_missing"] = df.prior_hb.isna().astype(float)
df["interval_missing"] = df.interval_m.isna().astype(float)
df["short_interval"] = (df.interval_m < 24).astype(float)  # < 2 years; 0 when unknown
for r in ["Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]:
    df["reg_" + r] = (df.region == r).astype(float)

BASE = ["age", "gravida", "height", "tm1_visits", "urban"]
SETS = {
    "A. base (5 predictors)": BASE,
    "B. + prior-wave Hb": BASE + ["prior_hb", "prior_hb_missing", "prior_gap"],
    "C. + birth spacing, losses, education, region": BASE + ["prior_hb", "prior_hb_missing", "prior_gap",
        "interval_m", "interval_missing", "short_interval", "prev_loss", "education",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East"],
}
y = df.anemia.to_numpy()
cl = df.client.to_numpy()
CLIENTS = sorted(df.client.unique())
strata = df.anemia.to_numpy()

rows = []
for rep in range(10):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep)
                                 .split(df, strata, groups=df.pid)):
        for name, feats in SETS.items():
            X = df[feats].to_numpy(float)
            Xtr, Xte = prep(X[tr], X[te])
            p = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            rows.append(dict(fold=rep * 5 + k, set=name, method="Centralized LR", auroc=roc_auc_score(y[te], p)))
            if name.startswith("C"):
                clients = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in CLIENTS]
                pf = predict(federated(clients, len(tr)), Xte)
                rows.append(dict(fold=rep * 5 + k, set=name, method="FedAvg LR", auroc=roc_auc_score(y[te], pf)))
                gb = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=200,
                                                    min_samples_leaf=20, random_state=rep)
                pg = gb.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]  # handles missing values itself
                rows.append(dict(fold=rep * 5 + k, set=name, method="Gradient boosting", auroc=roc_auc_score(y[te], pg)))

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/better_predictors_cv.csv", index=False)
summ = res.groupby(["set", "method"]).auroc.agg(mean="mean", sd="std", lo=lambda s: s.quantile(.025),
                                                hi=lambda s: s.quantile(.975)).round(3)
summ.to_csv(f"{OUT}/better_predictors_summary.csv")
print(summ.to_string())
piv = res[res.method == "Centralized LR"].pivot(index="fold", columns="set", values="auroc")
for s in list(SETS)[1:]:
    d = piv[s] - piv[list(SETS)[0]]
    print(f"{s} minus base: {d.mean():+.3f} ({d.quantile(.025):+.3f} to {d.quantile(.975):+.3f}), up in {(d > 0).mean():.0%}")
fa = res[(res.method == "FedAvg LR")].set_index("fold").auroc - res[(res.method == "Centralized LR") & res.set.str.startswith("C")].set_index("fold").auroc
print(f"FedAvg minus centralized (set C): {fa.mean():+.3f} ({fa.quantile(.025):+.3f} to {fa.quantile(.975):+.3f})")
X, _ = prep(df[SETS[list(SETS)[2]]].to_numpy(float), df[SETS[list(SETS)[2]]].to_numpy(float))
m = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
print(pd.Series(np.exp(m.coef_[0]), index=SETS[list(SETS)[2]]).round(2).to_string())
