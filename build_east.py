"""Build the IFLS East 2012 pregnant-women cohort with the same rules and predictors as the main cohort.

IFLS East covers seven eastern provinces that the main IFLS does not: East Nusa Tenggara, East Kalimantan,
Southeast Sulawesi, Maluku, North Maluku, West Papua and Papua. Person IDs are hhid12 + pid12.

Usage: python build_east.py <folder with the IFLS East hhe12 .dta files> <out dir>
Writes out/east_cohort.csv and out/east_flow.csv
"""
import sys

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
K = ["hhid12", "pid12"]


def rd(f, cols=None, pid=None):
    d = pd.read_stata(f"{D}/{f}.dta", convert_categoricals=False, columns=cols)
    if pid:
        d = d.rename(columns={pid: "pid12"})
    if "hhid12" in d:
        d["hhid12"] = d.hhid12.astype(str).str.strip()
    if "pid12" in d:
        d["pid12"] = pd.to_numeric(d.pid12, errors="coerce").astype("Int64")
    return d


# pregnancy history (Book 4): one row per pregnancy; ch06 == 1 is the current pregnancy
c1 = rd("B4_CH1")
gravida = c1.groupby(K).size().rename("gravida").reset_index()
cur = c1[c1.ch06 == 1].copy()
ga = cur.ch17.where(cur.ch17 < 90)
cur["ga_months"] = np.where(cur.ch17x == 4, ga / 4.345, ga)
cur.loc[cur.ch17x == 99, "ga_months"] = np.nan
weeks_unit = (cur.ch17x == 4) | (cur.ga_months > 10)
cur.loc[cur.ga_months > 10, "ga_months"] = cur.ga_months / 4.345
wk, mo = cur.ga_months * 4.345, cur.ga_months
cur["trimester"] = np.where(weeks_unit, np.where(wk <= 13, 1, np.where(wk < 28, 2, 3)),
                            np.where(mo <= 3, 1, np.where(mo < 7, 2, 3)))
cur.loc[cur.ga_months.isna(), "trimester"] = np.nan
c2 = rd("B4_CH2", ["hhid12", "pid12", "ch12_type", "ch14", "ch16f", "ch16g"])
cur = cur.merge(c2, left_on=K + ["ch05"], right_on=K + ["ch12_type"], how="left")
cur["iron"] = (cur.ch16f == 1).astype(float)
cur["iron_n"] = cur.ch16g.where(cur.ch16g.between(0, 400))
cur["any_anc"] = (cur.ch14 == 1).astype(float)
cur = cur.drop_duplicates(K)[K + ["ga_months", "trimester", "iron", "iron_n", "any_anc"]]

# biomarkers (measured by the survey nurse at the visit)
hb = rd("BUS_US3", ["hhid12", "usar00c", "us13"], "usar00c")
hb = hb[hb.us13.notna()].drop_duplicates(K)
body = rd("BUS_US2", ["hhid12", "usar00b", "us04", "us06"], "usar00b").drop_duplicates(K)
bp = rd("BUS_US1", ["hhid12", "usar00", "us07a1", "us07a2", "us07ap"], "usar00").drop_duplicates(K)
bp = bp.rename(columns={"us07a1": "sbp", "us07a2": "dbp", "us07ap": "pulse"})
pt = rd("ptrack", ["hhid12", "pid12", "age_k", "age"]).drop_duplicates(K)
ht = rd("htrack", ["hhid12", "sc01", "urban"]).drop_duplicates("hhid12")

steps = []
df = cur.merge(hb, on=K, how="left")
steps.append(("Currently pregnant (Book 4, CH section)", len(df)))
df = df[df.ga_months.notna()]
steps.append(("Gestational age reported", len(df)))
df = df[df.us13.between(4, 20)]
steps.append(("Hb measured (plausible 4-20 g/dL)", len(df)))
df = df.merge(pt, on=K, how="left").merge(gravida, on=K, how="left").merge(body, on=K, how="left")
df = df.merge(bp, on=K, how="left").merge(ht, on="hhid12", how="left")
age = df.age_k.where(df.age_k.between(10, 60), df.age)
df["age"] = age.where(age.between(15, 49))
df = df[df.age.notna()]
steps.append(("Age 15-49 known (final cohort)", len(df)))

df["height"] = df.us04.where(df.us04.between(120, 190))
df["weight"] = df.us06.where(df.us06.between(25, 150))
for col, lo, hi in [("sbp", 60, 250), ("dbp", 30, 150), ("pulse", 30, 200)]:
    df[col] = df[col].where(df[col].between(lo, hi))
df["bmi"] = df.weight / (df.height / 100) ** 2
df["urban"] = (df.urban == 1).astype(int)
df["anemia"] = (df.us13 < np.where(df.trimester == 2, 10.5, 11.0)).astype(int)

# education, symptoms in the last 4 weeks, self-rated health, days in bed (same codes as IFLS5)
EDU = {2: 1, 72: 1, 11: 1, 3: 2, 4: 2, 73: 2, 12: 2, 5: 3, 6: 3, 74: 3, 15: 3, 14: 3,
       60: 4, 61: 4, 62: 4, 63: 4, 13: 4}
dl = rd("B3A_DL1", ["hhid12", "pid12", "dl04", "dl06"])
dl["education"] = dl.dl06.map(EDU)
dl.loc[dl.dl04 == 3, "education"] = 0
df = df.merge(dl.drop_duplicates(K)[K + ["education"]], on=K, how="left")
sym = rd("B3B_MA2", ["hhid12", "pid12", "matype", "ma01"])
sym = sym[sym.matype.str.len() == 1]
nsym = sym.assign(yes=(sym.ma01 == 1).astype(int)).groupby(K).yes.sum().rename("n_symptoms").reset_index()
kk = rd("B3B_KK1", ["hhid12", "pid12", "kk01", "kk02b"]).drop_duplicates(K)
kk["self_health"] = kk.kk01.where(kk.kk01.between(1, 4))
kk["days_bed"] = kk.kk02b.where(kk.kk02b.between(0, 31))
df = df.merge(nsym, on=K, how="left").merge(kk[K + ["self_health", "days_bed"]], on=K, how="left")

df["tri2"] = (df.trimester == 2).astype(float)
df["tri3"] = (df.trimester == 3).astype(float)
df["ga"] = df.ga_months
df["ga2"] = (df.ga_months - 5) ** 2
df["prior_hb"] = np.nan                      # IFLS East has one wave only
df["prior_hb_missing"] = 1.0
PROV = {53: "East Nusa Tenggara", 64: "East Kalimantan", 74: "Southeast Sulawesi", 81: "Maluku",
        82: "North Maluku", 91: "West Papua", 94: "Papua"}
df["province"] = df.sc01.map(PROV).fillna(df.sc01.astype(str))
keep = ["hhid12", "pid12", "province", "trimester", "us13", "anemia", "tri2", "tri3", "ga", "ga2", "age",
        "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "iron", "iron_n", "any_anc",
        "education", "n_symptoms", "self_health", "days_bed", "prior_hb", "prior_hb_missing"]
df[keep].to_csv(f"{OUT}/east_cohort.csv", index=False)
pd.DataFrame(steps, columns=["step", "n"]).to_csv(f"{OUT}/east_flow.csv", index=False)
print(pd.DataFrame(steps, columns=["step", "n"]).to_string(index=False))
print(df.groupby("trimester").anemia.agg(["size", "sum", "mean"]))
print(df.groupby("province").anemia.agg(["size", "sum", "mean"]))
print("anemic:", int(df.anemia.sum()), f"({df.anemia.mean():.1%}); mean Hb {df.us13.mean():.2f}")
print("missing:", df[keep].isna().sum()[lambda s: s > 0].to_dict())
