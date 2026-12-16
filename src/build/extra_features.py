"""Extra predictors that a midwife could know at the first antenatal visit.

Usage: python extra_features.py <dir with ifls, ifls4, ifls3, ifls2 folders> <out dir>

For every woman in the third-trimester and all-trimester cohorts of IFLS3, IFLS4 and IFLS5:
  prior_hb       her own Hb from the most recent EARLIER survey wave (years before this pregnancy)
  prior_gap      years between that earlier measurement and this survey
  interval_m     months from the end of her previous pregnancy to the start of this one
                 (missing for a first pregnancy or when the previous pregnancy is not recorded)
  prev_loss      1 if an earlier pregnancy in this wave's history ended in miscarriage or stillbirth
  education      0 none, 1 primary, 2 junior high, 3 senior high, 4 tertiary
None of these uses anything measured in the current pregnancy after the first visit.
"""
import sys
import numpy as np
import pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
DIRS = {"5": f"{ROOT}/ifls", "4": f"{ROOT}/ifls4", "3": f"{ROOT}/ifls3", "2": f"{ROOT}/ifls2"}
YEAR = {"5": 2014.92, "4": 2008.0, "3": 2000.75, "2": 1997.75}  # middle of each wave's fieldwork


def rd(w, f, cols=None):
    d = pd.read_stata(f"{DIRS[w]}/{f}.dta", convert_categoricals=False, columns=cols)
    d["pid"] = pd.to_numeric(d.pidlink, errors="coerce")
    return d


# Hb measured in each wave (measured row only, people who moved appear twice)
HB = {}
for w, f, col in [("5", "bus_us", "us13"), ("4", "bus2_2", "us213"), ("3", "bus1_1", "us13"), ("2", "bus_1", "us13")]:
    d = rd(w, f, ["pidlink", col]).rename(columns={col: "hb"})
    d = d[d.hb.between(4, 20)].drop_duplicates("pid")
    HB[w] = d.set_index("pid").hb

EDU = {2: 1, 72: 1, 11: 1, 3: 2, 4: 2, 73: 2, 12: 2, 5: 3, 6: 3, 74: 3, 15: 3, 14: 3,
       60: 4, 61: 4, 62: 4, 63: 4, 13: 4}

rows = []
for w in ["5", "4", "3"]:
    # education
    dl = rd(w, "b3a_dl1", ["pidlink", "dl04", "dl06"])
    dl["education"] = dl.dl06.map(EDU)
    dl.loc[dl.dl04 == 3, "education"] = 0
    edu = dl.drop_duplicates("pid").set_index("pid").education
    # pregnancy history in this wave
    ch = rd(w, "b4_ch1")
    ended = ch[ch.ch06.isin([2, 3, 4])].copy()
    yr = ended.ch09yr.where(ended.ch09yr.between(1940, 2016))
    mo = ended.ch09mth.where(ended.ch09mth.between(1, 12)).fillna(6.5)
    ended["end"] = yr + (mo - 0.5) / 12
    last_end = ended.groupby("pid").end.max()
    loss = ended.groupby("pid").ch06.apply(lambda s: int(s.isin([3, 4]).any()))
    earlier = {"5": ["4", "3", "2"], "4": ["3", "2"], "3": ["2"]}[w]
    for mode in ["tm3", "all"]:
        tag = "" if w == "5" else f"_w{w}"
        c = pd.read_csv(f"{OUT}/cohort_{mode}{tag}.csv")
        c["pid"] = pd.to_numeric(c.pidlink)
        conception = YEAR[w] - c.ga_months / 12
        c["interval_m"] = (12 * (conception - c.pid.map(last_end))).where(lambda x: x.between(0, 360))
        c["prev_loss"] = c.pid.map(loss).fillna(0)
        c["education"] = c.pid.map(edu)
        c["prior_hb"], c["prior_gap"] = np.nan, np.nan
        for e in earlier:  # most recent earlier wave first
            need = c.prior_hb.isna()
            val = c.loc[need, "pid"].map(HB[e])
            c.loc[need, "prior_hb"] = val
            c.loc[need & val.notna(), "prior_gap"] = YEAR[w] - YEAR[e]
        c["wave"] = w
        c["mode"] = mode
        rows.append(c[["wave", "mode", "pid", "prior_hb", "prior_gap", "interval_m", "prev_loss", "education"]])

feat = pd.concat(rows, ignore_index=True)
feat.to_csv(f"{OUT}/extra_features.csv", index=False)
for (mode, w), g in feat.groupby(["mode", "wave"]):
    print(mode, w, len(g), "prior_hb:", g.prior_hb.notna().sum(), "interval:", g.interval_m.notna().sum(),
          "edu:", g.education.notna().sum(), "loss:", int(g.prev_loss.sum()))
