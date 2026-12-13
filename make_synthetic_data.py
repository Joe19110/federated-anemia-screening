"""Make a SYNTHETIC copy of the two analysis-ready cohort files, so every analysis script can run
without the real IFLS data (which may not be shared).

  <out>/screening_cohort_plus.csv   1,638 synthetic pregnant women, 12 clients (wave x region),
                                    same columns, codes and client sizes as the real cohort
  <out>/east_cohort.csv             129 synthetic women in 7 eastern provinces (IFLS East layout)

Every value is drawn at random. Each column is drawn on its own from simple distributions (rough ranges and
category shares of the real cohort), so no row matches a real woman. Hb is made from a few inputs plus noise,
so the models find some signal, but the numbers you get are NOT the paper's results.

Usage: python make_synthetic_data.py synthetic_out
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_out")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
REGIONS = ["Java", "Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]
SIZES = {(3, "Java"): 262, (3, "Sumatra"): 105, (3, "Bali-NusaTenggara"): 65, (3, "Kalimantan-Sulawesi-East"): 49,
         (4, "Java"): 289, (4, "Sumatra"): 160, (4, "Bali-NusaTenggara"): 54, (4, "Kalimantan-Sulawesi-East"): 57,
         (5, "Java"): 284, (5, "Sumatra"): 166, (5, "Bali-NusaTenggara"): 93, (5, "Kalimantan-Sulawesi-East"): 54}


def cat(values, probs, n):
    p = np.array(probs, float)
    return rng.choice(values, size=n, p=p / p.sum())


def missing(x, n_missing):
    x = x.astype(float)
    x[rng.choice(len(x), n_missing, replace=False)] = np.nan
    return x


def women(n, wave, region, east=False):
    tri = cat([1, 2, 3], [441, 579, 618], n)
    ga = np.where(tri == 1, rng.uniform(0.3, 3, n), np.where(tri == 2, rng.uniform(3.3, 6.4, n), rng.uniform(6.5, 9.8, n)))
    height = rng.normal(151.9, 5.3, n).round(1)
    weight = (rng.normal(55.3, 9.5, n) + (tri - 2) * 2).round(1)
    d = pd.DataFrame(dict(
        trimester=tri.astype(float), tri2=(tri == 2).astype(float), tri3=(tri == 3).astype(float),
        ga=ga.round(2), ga2=((ga - 5) ** 2).round(3), age=rng.integers(15, 46, n).astype(float),
        gravida=cat([1, 2, 3, 4, 5, 6], [.535, .308, .107, .035, .008, .007], n), height=height,
        urban=cat([0, 1], [.484, .516], n), weight=weight, bmi=(weight / (height / 100) ** 2).round(2),
        sbp=rng.normal(111.5, 13, n).round(0), dbp=rng.normal(71.6, 9.5, n).round(0),
        pulse=rng.normal(86.8, 11.3, n).round(0), iron=cat([0., 1.], [.344, .656], n),
        iron_n=np.clip(rng.exponential(60, n), 0, 315).round(0), any_anc=cat([0., 1.], [.115, .885], n),
        education=cat([0., 1., 2., 3., 4.], [.016, .265, .23, .349, .139], n),
        n_symptoms=np.clip(rng.poisson(2.8, n), 0, 12), self_health=cat([1, 2, 3, 4], [.112, .715, .166, .007], n),
        days_bed=cat([0., 1., 2., 3., 7., 14.], [.89, .02, .03, .025, .02, .015], n)))
    d["prior_hb"] = np.nan if east else rng.normal(12.4, 1.35, n).round(1)
    if not east:
        d.loc[rng.random(n) < 0.37, "prior_hb"] = np.nan
    d["prior_hb_missing"] = d.prior_hb.isna().astype(float)
    # synthetic Hb: a few inputs plus noise (not the real relation)
    z = lambda c: (d[c] - d[c].mean()) / d[c].std()  # noqa: E731
    hb = (11.45 - 0.35 * d.tri3 - 0.45 * d.tri2 * (d.ga < 5) - 0.15 * z("pulse") + 0.2 * z("dbp")
          + 0.08 * z("height") + np.where(d.prior_hb.notna(), 0.35 * (d.prior_hb.fillna(12.4) - 12.4), 0)
          + rng.normal(0, 1.15, n) - (0.45 if east else 0))
    d["us13"] = np.clip(hb, 5, 17).round(1)
    d["anemia"] = (d.us13 < np.where(d.trimester == 2, 10.5, 11.0)).astype(int)
    return d


parts, pid = [], 1_000_001
for (wave, region), n in SIZES.items():
    w = women(n, wave, region)
    w.insert(0, "pid", np.arange(pid, pid + n))
    pid += n
    w.insert(1, "client", f"IFLS{wave} {region}")
    w.insert(2, "wave", wave)
    w.insert(3, "region", region)
    parts.append(w)
d = pd.concat(parts, ignore_index=True)
# a few women pregnant in two waves keep one id, as in the real cohort, so grouped folds matter
for i in rng.choice(np.where(d.wave == 5)[0], 46, replace=False):
    j = rng.choice(np.where((d.wave == 4) & (d.region == d.region[i]))[0])
    d.loc[i, "pid"] = d.loc[j, "pid"]
for r in REGIONS[1:]:
    d["reg_" + r] = (d.region == r).astype(float)
for c, k in {"height": 7, "weight": 8, "sbp": 11, "dbp": 10, "pulse": 12, "iron_n": 686, "education": 1,
             "n_symptoms": 2, "self_health": 2, "days_bed": 2}.items():
    d[c] = missing(d[c].to_numpy(), k)
d["bmi"] = (d.weight / (d.height / 100) ** 2).round(2)
d.to_csv(OUT / "screening_cohort_plus.csv", index=False)

PROV = ["East Nusa Tenggara", "East Kalimantan", "Southeast Sulawesi", "Maluku", "North Maluku", "West Papua", "Papua"]
e = women(129, 2012, "east", east=True)
e.insert(0, "hhid12", rng.integers(1000, 9999, 129))
e.insert(1, "pid12", rng.integers(1, 9, 129))
e.insert(2, "province", rng.choice(PROV, 129))
e.to_csv(OUT / "east_cohort.csv", index=False)
(OUT / "SYNTHETIC.txt").write_text("Every file in this folder was made by make_synthetic_data.py or from its output. "
                                   "The values are random and are not the results in the paper.\n")
print(f"wrote {OUT}/screening_cohort_plus.csv ({len(d)} women, {d.anemia.sum()} anemic, {d.client.nunique()} clients) "
      f"and {OUT}/east_cohort.csv ({len(e)} women)")
