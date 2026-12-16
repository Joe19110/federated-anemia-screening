"""Non-invasive Hb screening from a finger PPG sensor (Puskesmas Jatiuwung, Tangerang; Abuzairi et al., Mendeley Data).
One row per person: features from the raw red and infrared PPG trace, plus age and sex.
Evaluation: leave-one-person-out, so no person is in both training and test.
Anemia: WHO non-pregnant cutoffs (women Hb < 12.0, men Hb < 13.0 g/dL).

Usage: python ppg_analysis.py <folder with 'Raw dataset per subject'> <out dir>
"""
import sys
import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import detrend
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, mean_absolute_error

RAW, OUT = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(RAW, "Raw dataset per subject", "*.csv")), key=lambda p: int(os.path.basename(p)[:-4])):
    d = pd.read_csv(f)
    d.columns = ["red", "ir", "sex", "age", "hb"]
    r, i = d.red.to_numpy(float), d.ir.to_numpy(float)
    dc_r, dc_i = r.mean(), i.mean()
    ar, ai = detrend(r), detrend(i)
    ac_r, ac_i = ar.std(), ai.std()
    pp_r = np.percentile(ar, 95) - np.percentile(ar, 5)
    pp_i = np.percentile(ai, 95) - np.percentile(ai, 5)
    rows.append(dict(id=int(os.path.basename(f)[:-4]), n=len(d), sex=d.sex.iloc[0], age=d.age.iloc[0], hb=d.hb.iloc[0],
                     dc_r=dc_r, dc_i=dc_i, dc_ratio=dc_r / dc_i,
                     ror=(ac_r / dc_r) / (ac_i / dc_i), ror_pp=(pp_r / dc_r) / (pp_i / dc_i),
                     pi_r=ac_r / dc_r, pi_i=ac_i / dc_i, log_dc_r=np.log(dc_r), log_dc_i=np.log(dc_i),
                     corr_ri=np.corrcoef(ar, ai)[0, 1]))
P = pd.DataFrame(rows)
P["female"] = (P.sex.str.lower() == "female").astype(float)
P["anemia"] = ((P.female == 1) & (P.hb < 12) | (P.female == 0) & (P.hb < 13)).astype(int)
P.to_csv(f"{OUT}/ppg_features.csv", index=False)
print(f"people {len(P)}, samples per trace {P.n.min()}-{P.n.max()}, women {int(P.female.sum())}, "
      f"anemic {P.anemia.sum()} ({P.anemia.mean():.1%}), Hb {P.hb.mean():.2f} +- {P.hb.std():.2f} "
      f"(range {P.hb.min()}-{P.hb.max()}), age {P.age.min()}-{P.age.max()}")
print("correlation with Hb:", P[["dc_r", "dc_i", "dc_ratio", "ror", "ror_pp", "pi_r", "pi_i", "corr_ri", "age",
                                 "female"]].corrwith(P.hb).round(3).to_dict())
cut = np.where(P.female == 1, 12.0, 13.0)
y, hb = P.anemia.to_numpy(), P.hb.to_numpy()
SETS = {"age + sex only": ["age", "female"],
        "sensor only": ["dc_ratio", "ror", "ror_pp", "pi_r", "pi_i", "log_dc_r", "log_dc_i"],
        "sensor + age + sex": ["dc_ratio", "ror", "ror_pp", "pi_r", "pi_i", "log_dc_r", "log_dc_i", "age", "female"]}
res = []
for name, feats in SETS.items():
    X = P[feats].to_numpy(float)
    for mname in ["ridge", "random forest"]:
        pred = np.empty(len(P))
        for tr, te in LeaveOneOut().split(X):
            if mname == "ridge":
                sc = StandardScaler().fit(X[tr])
                pred[te] = Ridge(alpha=10).fit(sc.transform(X[tr]), hb[tr]).predict(sc.transform(X[te]))
            else:
                pred[te] = RandomForestRegressor(300, min_samples_leaf=5, random_state=0).fit(X[tr], hb[tr]).predict(X[te])
        auc = roc_auc_score(y, cut - pred)
        # bootstrap CI for AUROC over people
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            ix = rng.integers(0, len(P), len(P))
            if y[ix].min() != y[ix].max():
                bs.append(roc_auc_score(y[ix], (cut - pred)[ix]))
        res.append(dict(features=name, model=mname, auroc=auc, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                        mae=mean_absolute_error(hb, pred), mae_mean_only=np.abs(hb - hb.mean()).mean(),
                        corr=np.corrcoef(hb, pred)[0, 1]))
R = pd.DataFrame(res).round(3)
R.to_csv(f"{OUT}/ppg_results.csv", index=False)
print(R.to_string(index=False))
