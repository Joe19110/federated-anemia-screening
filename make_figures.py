"""Figures for the paper (IEEE column width ~3.5 in)."""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
C = {"Centralized": "#3b5b92", "FedAvg": "#2a9d8f", "FedProx": "#e9a03b", "Local-only": "#9a9a9a"}

# Fig 1: AUROC distribution per method
res = pd.read_csv(f"{OUT}/cv_folds.csv")
order = ["Centralized", "FedAvg", "FedProx", "Local-only"]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
bp = ax.boxplot([res[res.method == m].auroc for m in order], tick_labels=order,
                patch_artist=True, widths=0.55, medianprops=dict(color="black"))
for p, m in zip(bp["boxes"], order):
    p.set_facecolor(C[m]); p.set_alpha(0.8)
ax.axhline(0.5, ls="--", lw=0.8, color="#b23a3a")
ax.text(0.55, 0.505, "chance", color="#b23a3a", ha="left", va="bottom", fontsize=7)
ax.set_ylabel("AUROC (50 CV folds)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_auroc.pdf"); fig.savefig(f"{FIG}/fig_auroc.png", dpi=200)

# Fig 2: anemia prevalence by source
df = pd.read_csv(f"{OUT}/cohort_tm3.csv")
reg = df.groupby("region").anemia.agg(["mean", "size"])
au = pd.read_csv(f"{OUT}/puskesmas_audit.csv")
pk = au.unique_anemia.sum() / au.unique_hb_tested.sum()
SHORT={"Bali-NusaTenggara":"Bali-NT","Java":"Java","Kalimantan-Sulawesi-East":"Kal-Sul-\nEast","Sumatra":"Sumatra"}
labels = [f"{SHORT[r]}\n(n={int(n)})" for r, n in zip(reg.index, reg["size"])] + \
         [f"Pusk.\n(n={int(au.unique_hb_tested.sum())})", "SKI 2023\n(national)"]
vals = list(reg["mean"] * 100) + [pk * 100, 27.7]
cols = ["#3b5b92"] * len(reg) + ["#b23a3a", "#9a9a9a"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
bars = ax.bar(range(len(vals)), vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=6.5)
ax.set_xticks(range(len(vals)), labels, fontsize=6.3)
ax.set_ylabel("Anemia prevalence (%)")
ax.set_ylim(0, max(vals) + 10)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_prevalence.pdf"); fig.savefig(f"{FIG}/fig_prevalence.png", dpi=200)
print("pk rate", round(pk * 100, 1))

# Fig 3: FedAvg / FedProx convergence to the centralized solution (one split)
cv = pd.read_csv(f"{OUT}/sens_convergence.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.2))
cols = {1: "#3b5b92", 5: "#2a9d8f", 20: "#e9a03b"}
for (e, mu), g in cv.groupby(["local_steps", "mu"]):
    ax.plot(g["round"], g.gap, color=cols[e], ls="-" if mu == 0 else "--", lw=1.1,
            label=f"E={e}, " + ("FedAvg" if mu == 0 else r"FedProx $\mu$=1"))
ax.set_yscale("log"); ax.set_xlabel("Communication round")
ax.set_ylabel(r"max $|p_{\rm FL}-p_{\rm C}|$")
ax.legend(fontsize=5.8, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_convergence.pdf"); fig.savefig(f"{FIG}/fig_convergence.png", dpi=200)
