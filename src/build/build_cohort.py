"""Build the IFLS pregnancy cohorts (wave 5 = 2014-15, wave 4 = 2007-08, wave 3 = 2000).

Usage: python build_cohort.py <ifls dir> <out dir> [tm3|all] [5|4|3]
IFLS2 (1997) is not supported: it records no gestational age for current pregnancies.

tm3 (default): woman currently pregnant (b4_ch1 ch06 == 1), third trimester
(>= 7 months, or >= 28 weeks when reported in weeks), Hb measured in the
biomarker book (bus_us us13), aged 15-49. Outcome: Hb < 11.0 g/dL (WHO).
all: same, but any trimester. Outcome uses WHO 2024 trimester cutoffs
(< 11.0 g/dL in the 1st and 3rd trimester, < 10.5 g/dL in the 2nd).
Predictors (fixed by the first antenatal visit): age, gravida, height,
number of first-trimester antenatal visits, urban/rural.
Clients for federated learning: 4 island regions from province code.
"""
import sys
import pandas as pd
import numpy as np

D = sys.argv[1]
OUT = sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "tm3"
WAVE = sys.argv[4] if len(sys.argv) > 4 else "5"
HH = {"5": "hhid14", "4": "hhid07", "3": "hhid00"}[WAVE]
rd = lambda f: pd.read_stata(f"{D}/{f}.dta", convert_categoricals=False)

ch = rd("b4_ch1")
gravida = ch.groupby("pidlink").size().rename("gravida")
cur = ch[ch.ch06 == 1].copy()
# gestational age in months (ch17 with unit ch17x: 4=weeks, 5=months)
ga = cur.ch17.where(cur.ch17 < 90)
cur["ga_months"] = np.where(cur.ch17x == 4, ga / 4.345, ga)
cur.loc[cur.ch17x == 99, "ga_months"] = np.nan
# values > 10 "months" are implausible; they were weeks entered under the months unit
weeks_unit = (cur.ch17x == 4) | (cur.ga_months > 10)
cur.loc[cur.ga_months > 10, "ga_months"] = cur.ga_months / 4.345
# trimester: weeks reports use 13/28-week cut points, months reports use 3/7 months
wk = cur.ga_months * 4.345
mo = cur.ga_months
cur["trimester"] = np.where(weeks_unit, np.where(wk <= 13, 1, np.where(wk < 28, 2, 3)),
                            np.where(mo <= 3, 1, np.where(mo < 7, 2, 3)))
cur.loc[cur.ga_months.isna(), "trimester"] = np.nan
cur["tm1_visits"] = cur.ch16a.where(cur.ch16a < 90)
cur = cur.drop_duplicates("pidlink")[["pidlink", HH, "ga_months", "trimester", "tm1_visits"]]

if WAVE == "5":
    us = rd("bus_us")[["pidlink", "us13", "us04"]]
    pt = rd("ptrack")[["pidlink", "age_14"]].rename(columns={"age_14": "age_raw"})
    sc = rd("bk_sc1")[["hhid14", "sc01_14_14", "sc05"]].rename(columns={"sc01_14_14": "prov"})
elif WAVE == "3":  # IFLS3: Hb in bus1_1 (us13), height in bus2_1 (us04)
    hb = rd("bus1_1")[["pidlink", "us13"]]
    hb = hb[hb.us13.notna()].drop_duplicates("pidlink")
    ht = rd("bus2_1")[["pidlink", "us04"]]
    ht = ht[ht.us04.notna()].drop_duplicates("pidlink")
    us = hb.merge(ht, on="pidlink", how="outer")
    pt = rd("ptrack")[["pidlink", "age_00"]].rename(columns={"age_00": "age_raw"})
    sc = rd("bk_sc")[["hhid00", "sc01", "sc05"]].rename(columns={"sc01": "prov"})
else:  # IFLS4: Hb in bus2_2 (us213), height in bus1_2 (us04)
    # people who moved appear twice (old household empty, new household measured): keep the measured row
    hb = rd("bus2_2")[["pidlink", "us213"]].rename(columns={"us213": "us13"})
    hb = hb[hb.us13.notna()].drop_duplicates("pidlink")
    ht = rd("bus1_2")[["pidlink", "us04"]]
    ht = ht[ht.us04.notna()].drop_duplicates("pidlink")
    us = hb.merge(ht, on="pidlink", how="outer")
    pt = rd("ptrack")[["pidlink", "age_07"]].rename(columns={"age_07": "age_raw"})
    sc = rd("bk_sc")[["hhid07", "sc010707", "sc05"]].rename(columns={"sc010707": "prov"})
us = us.drop_duplicates("pidlink")
pt = pt.drop_duplicates("pidlink")
sc = sc.drop_duplicates(HH)

steps = []
df = cur.merge(us, on="pidlink", how="left")
steps.append(("Currently pregnant (Book 4, CH section)", len(df)))
df = df[df.ga_months.notna()]
steps.append(("Gestational age reported", len(df)))
if MODE == "tm3":
    df = df[df.trimester == 3]
    steps.append(("Third trimester (>= 7 months / 28 weeks)", len(df)))
df = df[df.us13.between(4, 20)]
steps.append(("Hb measured (plausible 4-20 g/dL)", len(df)))
df = df.merge(pt, on="pidlink", how="left").merge(gravida, on="pidlink", how="left")
df = df.merge(sc, on=HH, how="left")
df["height"] = df.us04.where(df.us04.between(120, 190))
df["age"] = df.age_raw.where(df.age_raw.between(15, 49))
df = df[df.age.notna()]
steps.append(("Age 15-49 known", len(df)))

cut = np.where(df.trimester == 2, 10.5, 11.0) if MODE == "all" else 11.0
df["anemia"] = (df.us13 < cut).astype(int)
df["urban"] = (df.sc05 == 1).astype(int)
prov = df.prov
def region(p):
    if pd.isna(p): return np.nan
    p = int(p)
    if 11 <= p <= 21: return "Sumatra"
    if 31 <= p <= 36: return "Java"
    if 51 <= p <= 53: return "Bali-NusaTenggara"
    return "Kalimantan-Sulawesi-East"
df["region"] = prov.map(region)
df = df[df.region.notna()]
steps.append(("Region known (final cohort)", len(df)))

keep = ["pidlink", "region", "age", "gravida", "height", "tm1_visits", "urban",
        "ga_months", "trimester", "us13", "anemia"]
tag = ("tm3" if MODE == "tm3" else "all") + ("" if WAVE == "5" else f"_w{WAVE}")
df[keep].to_csv(f"{OUT}/cohort_{tag}.csv", index=False)
ftag = ("" if MODE == "tm3" else "_all") + ("" if WAVE == "5" else f"_w{WAVE}")
pd.DataFrame(steps, columns=["step", "n"]).to_csv(f"{OUT}/flow{ftag}.csv", index=False)
if MODE == "all":
    print(df.groupby("trimester").anemia.agg(["size", "sum", "mean"]))
print(pd.DataFrame(steps, columns=["step", "n"]).to_string(index=False))
print(df[keep].describe().T.round(2))
print(df.groupby("region").anemia.agg(["size", "sum", "mean"]))
print("missing:\n", df[keep].isna().sum())
