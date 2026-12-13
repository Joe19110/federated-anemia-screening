"""Figures and FL-settings check for the screening analysis.
Usage: python screening_figures.py <out dir> <fig dir> <lib dir>
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT, FIG = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
from run_models_lib import federated, predict, prep  # noqa: E402
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})

res = pd.read_csv(f"{OUT}/screening_cv_folds.csv")
main = res[res.set.str.startswith("5")]
order = ["Centralized", "FedAvg", "FedProx", "Local-only", "Gradient boosting"]
labels = ["Central.", "FedAvg", "FedProx", "Local\nonly", "Grad.\nboosting"]
C = ["#3b5b92", "#2a9d8f", "#e9a03b", "#9a9a9a", "#b0b0d0"]
fig, ax = plt.subplots(figsize=(3.5, 2.1))
bp = ax.boxplot([main[main.method == m].auroc for m in order], tick_labels=labels, patch_artist=True,
                widths=0.55, medianprops=dict(color="black"))
for p, c in zip(bp["boxes"], C):
    p.set_facecolor(c); p.set_alpha(0.85)
ax.axhline(0.5, ls="--", lw=0.8, color="#b23a3a")
ax.axhline(0.7, ls=":", lw=0.8, color="black")
ax.text(5.45, 0.703, "0.70", fontsize=6.5, va="bottom", ha="right")
ax.set_ylabel("AUROC (50 CV folds)")
ax.set_ylim(0.45, 0.8)
ax.tick_params(axis="x", labelsize=6.8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_screen_auroc.pdf"); fig.savefig(f"{FIG}/fig_screen_auroc.png", dpi=200)

# FL settings on the screening cohort (12 clients, main model)
df = pd.read_csv(f"{OUT}/screening_cohort.csv")
FULL = ["tri2", "tri3", "age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse",
        "iron", "iron_n", "any_anc", "education", "n_symptoms", "self_health", "days_bed",
        "reg_Sumatra", "reg_Bali-NusaTenggara", "reg_Kalimantan-Sulawesi-East", "prior_hb", "prior_hb_missing"]
X = df[FULL].to_numpy(float); y = df.anemia.to_numpy(); cl = df.client.to_numpy()
CL = sorted(set(cl))
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.pid))
Xtr, Xte = prep(X[tr], X[te])
pc = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
cls = [(Xtr[cl[tr] == c], y[tr][cl[tr] == c]) for c in CL]
curve = []
for e in (1, 5, 20):
    for mu in (0.0, 1.0):
        def cb(r, w, e=e, mu=mu):
            p = predict(w, Xte)
            curve.append(dict(local_steps=e, mu=mu, round=r, gap=np.abs(p - pc).max(),
                              auroc=roc_auc_score(y[te], p)))
        federated(cls, len(tr), rounds=300, epochs=e, mu=mu, callback=cb)
cv = pd.DataFrame(curve)
cv.to_csv(f"{OUT}/screening_convergence.csv", index=False)
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    g = g.set_index("round").gap
    final = g.iloc[-1]
    print(e, mu, "final gap", round(final, 4), "reached within 10% of final at round",
          g[(g - final).abs() <= 0.1 * final].index.min(), "gap@200", round(g.loc[200], 4))
print("centralized AUROC on this split", round(roc_auc_score(y[te], pc), 3))
fig, ax = plt.subplots(figsize=(3.5, 2.0))
cols = {1: "#3b5b92", 5: "#2a9d8f", 20: "#e9a03b"}
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    ax.plot(g["round"], g.gap, color=cols[e], ls="-" if mu == 0 else "--", lw=1.1,
            label=f"E={e} " + ("FedAvg" if mu == 0 else "FedProx"))
ax.set_yscale("log"); ax.set_xlabel("Communication round"); ax.set_ylabel(r"max $|p_{\rm FL}-p_{\rm C}|$")
ax.legend(fontsize=5.8, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_convergence.pdf"); fig.savefig(f"{FIG}/fig_convergence.png", dpi=200)

# client table
t = df.groupby(["wave", "region"]).agg(n=("anemia", "size"), anemic=("anemia", "mean")).reset_index()
t["anemic"] = (100 * t.anemic).round(1)
print(t.to_string(index=False))
print(df.groupby("wave").agg(n=("anemia", "size"), anemic=("anemia", "sum"), prev=("anemia", "mean")).round(3))
print("client size range", t.n.min(), t.n.max(), "prev range", t.anemic.min(), t.anemic.max())
from scipy.stats import chi2_contingency
print("client prevalence p", round(chi2_contingency(pd.crosstab(df.client, df.anemia))[1], 4))

# replace the gap plot with test AUROC by round (clearer for a screening model)
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    ax.plot(g["round"], g.auroc, color=cols[e], ls="-" if mu == 0 else "--", lw=1.1,
            label=f"E={e} " + ("FedAvg" if mu == 0 else "FedProx"))
cen = roc_auc_score(y[te], pc)
ax.axhline(cen, color="black", ls=":", lw=1, label="Centralized")
ax.set_xscale("log"); ax.set_xlabel("Communication round (log scale)"); ax.set_ylabel("Test AUROC")
ax.set_ylim(0.728, 0.785)
ax.legend(fontsize=5.6, ncol=3, frameon=False, loc="upper left", handlelength=1.8, columnspacing=1.0)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_convergence.pdf"); fig.savefig(f"{FIG}/fig_convergence.png", dpi=200)
