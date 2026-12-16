"""Extra routine information for the screening cohort, and a quick centralized check of what each adds.
Usage: python screening_more_features.py <data root> <out dir> <lib dir>
Adds: gestational age (continuous), household water/toilet/cooking fuel/electricity/fridge,
smoking, diet frequency (IFLS4/5 only), and Hb of other household members measured in the same wave.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
from run_models_lib import prep  # noqa: E402
DIRS = {5: f"{ROOT}/ifls", 4: f"{ROOT}/ifls4", 3: f"{ROOT}/ifls3"}
HH = {5: "hhid14", 4: "hhid07", 3: "hhid00"}
HB = {5: ("bus_us", "us13"), 4: ("bus2_2", "us213"), 3: ("bus1_1", "us13")}
FM = {5: "b3b_fm2", 4: "b3b_fm"}


def rd(w, f, cols):
    d = pd.read_stata(f"{DIRS[w]}/{f}.dta", convert_categoricals=False, columns=cols)
    if "pidlink" in d:
        d["pid"] = pd.to_numeric(d.pidlink, errors="coerce")
    return d


df = pd.read_csv(f"{OUT}/screening_cohort.csv")
parts = []
for w in [5, 4, 3]:
    c = df[df.wave == w].copy()
    hh = rd(w, "b4_ch1", ["pidlink", HH[w]]).drop_duplicates("pid")[["pid", HH[w]]].rename(columns={HH[w]: "hhid"})
    c = c.merge(hh, on="pid", how="left")
    kr = rd(w, "b2_kr", [HH[w], "kr11", "kr13", "kr20", "kr23", "kr24"]).rename(columns={HH[w]: "hhid"}).drop_duplicates("hhid")
    kr["piped_water"] = kr.kr13.isin([1, 10]).astype(float)
    kr["own_toilet"] = kr.kr20.isin([1, 2]).astype(float)
    kr["open_defec"] = kr.kr20.isin([5, 6, 7, 8]).astype(float)
    kr["firewood"] = (kr.kr24 == 4).astype(float)
    kr["electric"] = (kr.kr11 == 1).astype(float)
    kr["fridge"] = (kr.kr23 == 1).astype(float)
    c = c.merge(kr[["hhid", "piped_water", "own_toilet", "open_defec", "firewood", "electric", "fridge"]],
                on="hhid", how="left")
    km = rd(w, "b3b_km", ["pidlink", "km01a", "km04"]).drop_duplicates("pid")
    km["smoker"] = ((km.km01a == 1) & (km.km04 == 1)).astype(float)
    c = c.merge(km[["pid", "smoker"]], on="pid", how="left")
    if w in FM:
        fm = rd(w, FM[w], ["pidlink", "fmtype", "fm02", "fm03"])
        fm["days"] = np.where(fm.fm02 == 3, 0, fm.fm03.where(fm.fm03.between(0, 7)))
        fmw = fm.pivot_table(index="pid", columns="fmtype", values="days", aggfunc="first")
        fmw.columns = [f"fm_{w}_{k}" for k in fmw.columns]
        c = c.merge(fmw.reset_index(), on="pid", how="left")
    f, v = HB[w]
    hb = rd(w, f, ["pidlink", HH[w], v]).rename(columns={HH[w]: "hhid", v: "hb"})
    hb = hb[hb.hb.between(4, 20)].drop_duplicates("pid")
    g = hb.groupby("hhid").hb.agg(["sum", "count"])
    c = c.merge(g, left_on="hhid", right_index=True, how="left")
    own = c.us13.where(c.us13.between(4, 20))
    oth_n = c["count"] - own.notna()
    c["hh_hb_others"] = ((c["sum"] - own.fillna(0)) / oth_n).where(oth_n > 0)
    c = c.drop(columns=["sum", "count"])
    parts.append(c)
d2 = pd.concat(parts, ignore_index=True)
d2["ga"] = d2.ga_months
d2["ga2"] = (d2.ga_months - 5) ** 2
d2["hh_hb_missing"] = d2.hh_hb_others.isna().astype(float)
d2.to_csv(f"{OUT}/screening_cohort_plus.csv", index=False)
fmcols = [c for c in d2.columns if c.startswith("fm_")]
print("n", len(d2), "missing:", d2[["hhid", "piped_water", "smoker", "hh_hb_others"]].isna().sum().to_dict())
print("smokers", d2.smoker.mean().round(3), "hh others hb n", d2.hh_hb_others.notna().sum())
for col in ["piped_water", "own_toilet", "open_defec", "firewood", "electric", "fridge", "smoker"]:
    print(col, d2.groupby(col).anemia.mean().round(3).to_dict())
print("corr anemia:", d2[["hh_hb_others", "ga", "ga2"] + fmcols].corrwith(d2.anemia).round(3).to_dict())

MAIN = ["tri2", "tri3", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
HOUSE = ["piped_water", "own_toilet", "open_defec", "firewood", "electric", "fridge", "smoker"]
TESTS = {"main": MAIN, "+ga": MAIN + ["ga", "ga2"], "+house": MAIN + HOUSE,
         "+ga+house": MAIN + ["ga", "ga2"] + HOUSE,
         "+ga+house+hhHb": MAIN + ["ga", "ga2"] + HOUSE + ["hh_hb_others", "hh_hb_missing"]}
y = d2.anemia.to_numpy()
res = {k: [] for k in TESTS}
for rep in range(10):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(d2, y, d2.pid):
        for k, feats in TESTS.items():
            Xtr, Xte = prep(d2[feats].to_numpy(float)[tr], d2[feats].to_numpy(float)[te])
            p = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            res[k].append(roc_auc_score(y[te], p))
for k, v in res.items():
    v = np.array(v); dlt = v - np.array(res["main"])
    print(f"{k:18s} {v.mean():.4f}  gain {dlt.mean():+.4f} ({np.quantile(dlt, .025):+.4f}, {np.quantile(dlt, .975):+.4f})")
