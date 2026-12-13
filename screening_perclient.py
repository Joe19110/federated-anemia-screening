"""Per-client gain from federation and ROC curves (screening main model).
Out-of-fold predictions over 10 repeats of grouped 5-fold CV; AUROC per client per repeat, then averaged.
Usage: python screening_perclient.py <out dir> <fig dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

OUT, FIG = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
from run_models_lib import federated, predict, prep  # noqa: E402
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
df = pd.read_csv(f"{OUT}/screening_cohort.csv")
FULL = ["tri2", "tri3", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
X = df[FULL].to_numpy(float); y = df.anemia.to_numpy(); cl = df.client.to_numpy()
CL = sorted(set(cl))
rows, oof0 = [], {}
for rep in range(10):
    oof = {m: np.zeros(len(df)) for m in ["Centralized", "FedAvg", "Local-only"]}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + rep).split(df, y, df.pid):
        Xtr, Xte = prep(X[tr], X[te])
        oof["Centralized"][te] = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        cls = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in CL]
        oof["FedAvg"][te] = predict(federated(cls, len(tr)), Xte)
        for c, (Xc, yc) in zip(CL, cls):
            m = cl[te] == c
            if m.any():
                oof["Local-only"][te[m]] = LogisticRegression(C=1.0, max_iter=3000).fit(Xc, yc).predict_proba(Xte[m])[:, 1]
    if rep == 0:
        oof0 = oof
    for c in CL:
        m = cl == c
        rows.append(dict(rep=rep, client=c, n=int(m.sum()),
                         **{k: roc_auc_score(y[m], v[m]) for k, v in oof.items()}))
r = pd.DataFrame(rows).groupby(["client", "n"])[["Centralized", "FedAvg", "Local-only"]].mean().reset_index()
r["gain"] = r.FedAvg - r["Local-only"]
r = r.sort_values("n")
r.round(3).to_csv(f"{OUT}/screening_perclient.csv", index=False)
print(r.round(3).to_string(index=False))
print("FedAvg beats local in", (r.gain > 0).sum(), "of", len(r), "clients; corr(n, gain) =",
      round(np.corrcoef(r.n, r.gain)[0, 1], 2))
print("mean gain small (<100) vs large:", round(r[r.n < 100].gain.mean(), 3), round(r[r.n >= 100].gain.mean(), 3))

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
for m, c, ls in [("Centralized", "#3b5b92", "-"), ("FedAvg", "#2a9d8f", "--"), ("Local-only", "#9a9a9a", "-")]:
    fpr, tpr, _ = roc_curve(y, oof0[m])
    ax.plot(fpr, tpr, color=c, ls=ls, lw=1.2, label=f"{m} ({roc_auc_score(y, oof0[m]):.3f})")
ax.plot([0, 1], [0, 1], color="#b23a3a", ls=":", lw=0.8)
ax.scatter([1 - 0.452], [0.80], color="black", s=12, zorder=5)
ax.annotate("80% sens.", (0.548, 0.80), (0.62, 0.62), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(fontsize=6, frameon=False, loc="lower right")
ax.set_title("(a) ROC, out-of-fold", fontsize=8)
ax = axes[1]
AB = {"Java": "Jv", "Sumatra": "Sm", "Bali-NusaTenggara": "BN", "Kalimantan-Sulawesi-East": "KS"}
lab = [f"{AB[c.split(' ', 1)[1]]}{c[4]}\n{n}" for c, n in zip(r.client, r.n)]
x = np.arange(len(r))
ax.bar(x - 0.2, r["Local-only"], 0.4, color="#9a9a9a", label="Local-only")
ax.bar(x + 0.2, r.FedAvg, 0.4, color="#2a9d8f", label="FedAvg")
ax.set_xticks(x, lab, fontsize=6)
ax.set_ylim(0.4, 0.85); ax.axhline(0.5, color="#b23a3a", ls=":", lw=0.8)
ax.set_ylabel("AUROC within client"); ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
ax.set_title("(b) Each client's women, smallest to largest", fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_perclient.pdf"); fig.savefig(f"{FIG}/fig_perclient.png", dpi=200)
