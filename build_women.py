"""Non-pregnant women aged 15-49 with a measured Hb in IFLS3, IFLS4 and IFLS5, with the same routine
predictors as the pregnant screening cohort. Used only as extra TRAINING data for the Hb model.

Usage: python build_women.py <data root with ifls, ifls4, ifls3, ifls2> <out dir>
Writes out/women_nonpregnant.csv
"""
import sys
import numpy as np
import pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
DIRS = {"5": f"{ROOT}/ifls", "4": f"{ROOT}/ifls4", "3": f"{ROOT}/ifls3", "2": f"{ROOT}/ifls2"}
HH = {"5": "hhid14", "4": "hhid07", "3": "hhid00"}
AGE = {"5": "age_14", "4": "age_07", "3": "age_00"}
HB = {"5": ("bus_us", "us13"), "4": ("bus2_2", "us213"), "3": ("bus1_1", "us13"), "2": ("bus_1", "us13")}
HT = {"5": ("bus_us", "us04"), "4": ("bus1_2", "us04"), "3": ("bus2_1", "us04")}
BODY = {"5": [("bus_us", {"us06": "weight", "us07a1": "sbp", "us07a2": "dbp", "us07ap": "pulse"})],
        "4": [("bus1_1", {"us06": "weight", "us07a1": "sbp", "us07a2": "dbp", "us07ap": "pulse"})],
        "3": [("bus2_1", {"us06": "weight"}), ("bus1_1", {"us07a": "sbp", "us07b": "dbp", "us08": "pulse"})]}
SC = {"5": ("bk_sc1", "sc01_14_14"), "4": ("bk_sc", "sc010707"), "3": ("bk_sc", "sc01")}
SYM_FILE = {"5": "b3b_ma2", "4": "b3b_ma2", "3": "b3b_ma1"}
KK_FILE = {"5": "b3b_kk1", "4": "b3b_kk1", "3": "b3b_kk"}
YEAR = {"5": 2014.92, "4": 2008.0, "3": 2000.75, "2": 1997.75}
EDU = {2: 1, 72: 1, 11: 1, 3: 2, 4: 2, 73: 2, 12: 2, 5: 3, 6: 3, 74: 3, 15: 3, 14: 3,
       60: 4, 61: 4, 62: 4, 63: 4, 13: 4}


def rd(w, f, cols):
    d = pd.read_stata(f"{DIRS[w]}/{f}.dta", convert_categoricals=False, columns=cols)
    if "pidlink" in d:
        d["pid"] = pd.to_numeric(d.pidlink, errors="coerce")
    return d


def region(p):
    if pd.isna(p):
        return np.nan
    p = int(p)
    if 11 <= p <= 21:
        return "Sumatra"
    if 31 <= p <= 36:
        return "Java"
    if 51 <= p <= 53:
        return "Bali-NusaTenggara"
    return "Kalimantan-Sulawesi-East"


HBALL = {}
for w, (f, col) in HB.items():
    d = rd(w, f, ["pidlink", col]).rename(columns={col: "hb"})
    HBALL[w] = d[d.hb.between(4, 20)].drop_duplicates("pid").set_index("pid").hb

parts = []
for w in ["5", "4", "3"]:
    f, col = HB[w]
    d = rd(w, f, ["pidlink", HH[w], col]).rename(columns={col: "us13", HH[w]: "hhid"})
    d = d[d.us13.between(4, 20)].drop_duplicates("pid")
    pt = rd(w, "ptrack", ["pidlink", "sex", AGE[w]]).rename(columns={AGE[w]: "age"}).drop_duplicates("pid")
    d = d.merge(pt[["pid", "sex", "age"]], on="pid")
    d = d[(d.sex == 3) & d.age.between(15, 49)]
    ch = rd(w, "b4_ch1", ["pidlink", "ch06"])
    preg = set(ch.loc[ch.ch06 == 1, "pid"])
    d = d[~d.pid.isin(preg)]
    d = d.merge(ch.groupby("pid").size().rename("gravida"), on="pid", how="left")
    d["gravida"] = d.gravida.fillna(0)
    f, col = HT[w]
    ht = rd(w, f, ["pidlink", col]).rename(columns={col: "height"})
    d = d.merge(ht[ht.height.notna()].drop_duplicates("pid")[["pid", "height"]], on="pid", how="left")
    d["height"] = d.height.where(d.height.between(120, 190))
    for f, cols in BODY[w]:
        b = rd(w, f, ["pidlink"] + list(cols)).rename(columns=cols)
        b = b[b[list(cols.values())[0]].notna()].drop_duplicates("pid")
        d = d.merge(b[["pid"] + list(cols.values())], on="pid", how="left")
    f, pc = SC[w]
    sc = rd(w, f, [HH[w], pc, "sc05"]).rename(columns={HH[w]: "hhid", pc: "prov"}).drop_duplicates("hhid")
    d = d.merge(sc, on="hhid", how="left")
    d["urban"] = (d.sc05 == 1).astype(float)
    d["region"] = d.prov.map(region)
    dl = rd(w, "b3a_dl1", ["pidlink", "dl04", "dl06"])
    dl["education"] = dl.dl06.map(EDU)
    dl.loc[dl.dl04 == 3, "education"] = 0
    d = d.merge(dl.drop_duplicates("pid")[["pid", "education"]], on="pid", how="left")
    sym = rd(w, SYM_FILE[w], ["pidlink", "matype", "ma01"])
    sym = sym[sym.matype.str.len() == 1]
    d = d.merge(sym.assign(yes=(sym.ma01 == 1).astype(int)).groupby("pid").yes.sum().rename("n_symptoms"),
                on="pid", how="left")
    kk = rd(w, KK_FILE[w], ["pidlink", "kk01", "kk02b"]).drop_duplicates("pid")
    kk["self_health"] = kk.kk01.where(kk.kk01.between(1, 4))
    kk["days_bed"] = kk.kk02b.where(kk.kk02b.between(0, 31))
    d = d.merge(kk[["pid", "self_health", "days_bed"]], on="pid", how="left")
    d["prior_hb"] = np.nan
    for e in {"5": ["4", "3", "2"], "4": ["3", "2"], "3": ["2"]}[w]:
        need = d.prior_hb.isna()
        d.loc[need, "prior_hb"] = d.loc[need, "pid"].map(HBALL[e])
    d["wave"] = int(w)
    parts.append(d)
    print(w, len(d))
df = pd.concat(parts, ignore_index=True)
for col, lo, hi in [("weight", 25, 150), ("sbp", 60, 250), ("dbp", 30, 150), ("pulse", 30, 200)]:
    df[col] = df[col].where(df[col].between(lo, hi))
df["bmi"] = df.weight / (df.height / 100) ** 2
df = df[df.region.notna()].copy()
for c in ["tri2", "tri3", "ga", "ga2", "iron", "iron_n", "any_anc"]:
    df[c] = 0.0
df["prior_hb_missing"] = df.prior_hb.isna().astype(float)
for r in ["Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]:
    df["reg_" + r] = (df.region == r).astype(float)
df["client"] = "IFLS" + df.wave.astype(str) + " " + df.region
df["pregnant"] = 0.0
df.to_csv(f"{OUT}/women_nonpregnant.csv", index=False)
print("total", len(df), "mean Hb", df.us13.mean().round(2), "anemic (<12)", (df.us13 < 12).mean().round(3))
print(df.groupby("client").size().to_string())
