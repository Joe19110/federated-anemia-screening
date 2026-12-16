"""Last round of honest additions for the screening model (centralized ridge on Hb, same 50 folds).
Adds: medicine for anemia (us18aa, self-report at the visit), mean of ALL earlier-wave Hb readings,
earlier anemia history, and an average of ridge and gradient boosting predictions.
Usage: python screening_more2.py <data root> <out dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
from run_models_lib import prep  # noqa: E402
DIRS = {"5": f"{ROOT}/ifls", "4": f"{ROOT}/ifls4", "3": f"{ROOT}/ifls3", "2": f"{ROOT}/ifls2"}
HB = {"5": ("bus_us", "us13"), "4": ("bus2_2", "us213"), "3": ("bus1_1", "us13"), "2": ("bus_1", "us13")}
MED = {"5": "bus_us", "4": "bus1_4", "3": "bus2_1"}


def rd(w, f, cols):
    d = pd.read_stata(f"{DIRS[w]}/{f}.dta", convert_categoricals=False, columns=cols)
    d["pid"] = pd.to_numeric(d.pidlink, errors="coerce")
    return d


HBALL = {}
for w, (f, c) in HB.items():
    x = rd(w, f, ["pidlink", c]).rename(columns={c: "hb"})
    HBALL[w] = x[x.hb.between(4, 20)].drop_duplicates("pid").set_index("pid").hb
d = pd.read_csv(f"{OUT}/screening_cohort_plus.csv")
d["med_anemia"] = np.nan
d["prior_hb_mean"] = np.nan
d["prior_n"] = 0.0
d["prior_ever_anemic"] = 0.0
for w in ["5", "4", "3"]:
    m = d.wave == int(w)
    med = rd(w, MED[w], ["pidlink", "us18aa"]).dropna(subset=["us18aa"]).drop_duplicates("pid").set_index("pid").us18aa
    d.loc[m, "med_anemia"] = d.loc[m, "pid"].map(med).map({1: 1.0, 3: 0.0})
    earlier = {"5": ["4", "3", "2"], "4": ["3", "2"], "3": ["2"]}[w]
    vals = pd.concat([d.loc[m, "pid"].map(HBALL[e]).rename(e) for e in earlier], axis=1)
    d.loc[m, "prior_hb_mean"] = vals.mean(axis=1)
    d.loc[m, "prior_n"] = vals.notna().sum(axis=1)
    d.loc[m, "prior_ever_anemic"] = (vals < 12).any(axis=1).astype(float)
print("med_anemia:", d.med_anemia.value_counts(dropna=False).to_dict(),
      "anemia rate by med:", d.groupby("med_anemia").anemia.mean().round(3).to_dict())
print("women with 2+ earlier Hb:", (d.prior_n >= 2).sum())
d["prior_hb_mean_missing"] = d.prior_hb_mean.isna().astype(float)

MAIN = ["tri2", "tri3", "ga", "ga2", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed", "reg_Sumatra",
        "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
MEANHB = [c for c in MAIN if c not in ("prior_hb", "prior_hb_missing")] + ["prior_hb_mean", "prior_hb_mean_missing",
                                                                            "prior_n", "prior_ever_anemic"]
TESTS = {"main (paper)": MAIN, "+ medicine for anemia": MAIN + ["med_anemia"],
         "mean of all earlier Hb + history": MEANHB,
         "both": MEANHB + ["med_anemia"]}
hb = d.us13.to_numpy(float); y = d.anemia.to_numpy(); cut = np.where(d.trimester == 2, 10.5, 11.0)
res = {k: [] for k in TESTS}
res.update({"both, alpha tuned": [], "both, ridge + boosting average": []})
for rep in range(10):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d, y, d.pid):
        for k, feats in TESTS.items():
            X = d[feats].to_numpy(float)
            Xtr, Xte = prep(X[tr], X[te])
            res[k].append(roc_auc_score(y[te], cut[te] - Ridge(alpha=10).fit(Xtr, hb[tr]).predict(Xte)))
        X = d[TESTS["both"]].to_numpy(float)
        Xtr, Xte = prep(X[tr], X[te])
        # alpha chosen by inner grouped CV on the training fold only
        best, best_a = -1, 10
        for a in [1, 10, 100, 300, 1000]:
            sc = []
            for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=rep).split(Xtr, y[tr], d.pid.iloc[tr]):
                sc.append(roc_auc_score(y[tr][iva], cut[tr][iva] - Ridge(alpha=a).fit(Xtr[itr], hb[tr][itr]).predict(Xtr[iva])))
            if np.mean(sc) > best:
                best, best_a = np.mean(sc), a
        pr = Ridge(alpha=best_a).fit(Xtr, hb[tr]).predict(Xte)
        res["both, alpha tuned"].append(roc_auc_score(y[te], cut[te] - pr))
        gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                           random_state=rep).fit(X[tr], hb[tr]).predict(X[te])
        res["both, ridge + boosting average"].append(roc_auc_score(y[te], cut[te] - (pr + gb) / 2))
base = np.array(res["main (paper)"])
for k, v in res.items():
    v = np.array(v); dl = v - base
    print(f"{k:34s} {v.mean():.4f}  vs main {dl.mean():+.4f} ({np.quantile(dl, .025):+.4f}, {np.quantile(dl, .975):+.4f})")
d.to_csv(f"{OUT}/screening_cohort_plus2.csv", index=False)
