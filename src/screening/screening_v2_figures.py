"""Figures for the version 2 screening analysis.
Usage: python screening_v2_figures.py <out dir> <fig dir>
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

OUT, FIG = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
MAIN = "5 + earlier Hb on record (main model)"
BLUE, TEAL, GREY, ORANGE, RED = "#3b5b92", "#2a9d8f", "#9a9a9a", "#e9a23b", "#b23a3a"

# 1. AUROC by method, including the settings where federated training loses accuracy
f = pd.read_csv(f"{OUT}/v2_cv_folds.csv")
f = f[f.set == MAIN]
order = [("Centralized", "Cent."), ("FedAvg", "FedAvg"), ("FedAvg, 10 rounds", "FedAvg\n10 rnds"),
         ("DP-FedAvg, eps=10", "DP\n$\\varepsilon$=10"), ("DP-FedAvg, eps=3", "DP\n$\\varepsilon$=3"),
         ("DP-FedAvg, eps=1", "DP\n$\\varepsilon$=1"), ("Local-only", "Local\nonly"),
         ("Gradient boosting", "Grad.\nboost.")]
cols = [BLUE, TEAL, TEAL, ORANGE, ORANGE, ORANGE, GREY, GREY]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
bp = ax.boxplot([f[f.method == m].auroc for m, _ in order], widths=0.6, patch_artist=True,
                medianprops=dict(color="black", lw=1), flierprops=dict(markersize=2))
for b, c in zip(bp["boxes"], cols):
    b.set_facecolor(c); b.set_alpha(0.85)
ax.set_xticks(range(1, len(order) + 1), [l for _, l in order], fontsize=6.3)
ax.axhline(0.5, color=RED, ls="--", lw=0.8)
ax.set_ylabel("AUROC (50 CV folds)"); ax.set_ylim(0.45, 0.82)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_screen_auroc.pdf"); fig.savefig(f"{FIG}/fig_screen_auroc.png", dpi=200)

# 2. ROC curves and per-client AUROC
o = pd.read_csv(f"{OUT}/v2_oof_rep0.csv")
pc = pd.read_csv(f"{OUT}/v2_perclient.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
for m, c, ls in [("Centralized", BLUE, "-"), ("FedAvg", TEAL, "--"), ("Local-only", GREY, "-")]:
    s = o.cut - o[m]
    fpr, tpr, thr = roc_curve(o.anemia, s)
    ax.plot(fpr, tpr, color=c, ls=ls, lw=1.2, label=f"{m} ({roc_auc_score(o.anemia, s):.3f})")
    if m == "Centralized":
        k = np.argmax(tpr >= 0.8)
        ax.scatter([fpr[k]], [tpr[k]], color="black", s=12, zorder=5)
        ax.annotate("80% sens.", (fpr[k], tpr[k]), (fpr[k] + 0.08, tpr[k] - 0.2), fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", lw=0.6))
ax.plot([0, 1], [0, 1], color=RED, ls=":", lw=0.8)
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.legend(fontsize=6, frameon=False, loc="lower right"); ax.set_title("(a) ROC, out-of-fold", fontsize=8)
ax = axes[1]
AB = {"Java": "Jv", "Sumatra": "Sm", "Bali-NusaTenggara": "BN", "Kalimantan-Sulawesi-East": "KS"}
lab = [f"{AB[c.split(' ', 1)[1]]}{c[4]}\n{n}" for c, n in zip(pc.client, pc.n)]
x = np.arange(len(pc))
ax.bar(x - 0.2, pc["Local-only"], 0.4, color=GREY, label="Local-only")
ax.bar(x + 0.2, pc.FedAvg, 0.4, color=TEAL, label="FedAvg")
ax.set_xticks(x, lab, fontsize=6); ax.set_ylim(0.4, 0.88); ax.axhline(0.5, color=RED, ls=":", lw=0.8)
ax.set_ylabel("AUROC within client"); ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
ax.set_title("(b) Each client's women, smallest to largest", fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_perclient.pdf"); fig.savefig(f"{FIG}/fig_perclient.png", dpi=200)

# 3. Convergence: test RMSE gap to centralized by round
cv = pd.read_csv(f"{OUT}/v2_convergence.csv")
cv["gap"] = cv.rmse - cv.centralized_rmse
cmap = {1: BLUE, 5: TEAL, 20: ORANGE}
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    if e == 1 and mu > 0:
        continue
    ax.plot(g["round"], g.gap, color=cmap[e], ls="-" if mu == 0 else "--", lw=1.1,
            label=f"E={e} " + ("FedAvg" if mu == 0 else "FedProx"))
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.001)
ax.axhline(0, color="black", lw=0.6)
ax.set_xlabel("Communication round (log scale)"); ax.set_ylabel("Test RMSE minus\ncentralized (g/dL)")
ax.set_ylim(-0.003, 12)
ax.legend(fontsize=5.5, ncol=1, frameon=False, loc="upper right", handlelength=1.8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_convergence.pdf"); fig.savefig(f"{FIG}/fig_convergence.png", dpi=200)
print("done")
