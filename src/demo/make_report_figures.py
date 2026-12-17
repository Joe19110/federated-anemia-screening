"""Publication figures for the report, built from the committed summary CSVs in results/.

Reads only aggregates (no individual data). Writes PDF + PNG into report_figures/.

Usage: python src/demo/make_report_figures.py [results_dir] [out_dir]
Default: results_dir=results, out_dir=report_figures
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "report_figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.pdf / .png")


# ---------------------------------------------------------------- Fig: convergence
# FedAvg global-model AUROC per round for 1/5/20 local steps (mu=0), vs the centralized line.
c = pd.read_csv(RES / "v2_convergence.csv")
cen = c.centralized.iloc[0]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for e, col in zip([1, 5, 20], ["#1b4a8b", "#2a9d8f", "#c75c3c"]):
    g = c[(c.local_steps == e) & (c.mu == 0.0)].sort_values("round")
    ax.plot(g["round"], g.auroc, label=f"FedAvg, {e} local steps", color=col, lw=1.6)
ax.axhline(cen, ls=":", color="k", lw=1.3, label=f"Centralized ({cen:.3f})")
ax.set_xscale("log")
ax.set_xlabel("Communication round")
ax.set_ylabel("Test AUROC")
ax.legend(fontsize=7.5, loc="lower right")
save(fig, "fig_convergence")


# ---------------------------------------------------------------- Fig: permutation null
p = pd.read_csv(RES / "v2_permutation.csv").null_auroc
summ = pd.read_csv(RES / "v2_summary.csv")
summ["set"] = summ["set"].ffill()
obs = summ[(summ.set.str.startswith("5")) & (summ.method == "Centralized")].auroc.iloc[0]
pval = (1 + (p >= obs).sum()) / (1 + len(p))
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.hist(p, bins=20, color="#bbbbbb", edgecolor="white")
ax.axvline(obs, color="#3b5b92", lw=2, label=f"Observed {obs:.3f}")
ax.set_xlabel("Mean AUROC with shuffled Hb/anemia (100 permutations)")
ax.set_ylabel("Count")
ax.legend(fontsize=8, loc="upper center")
ax.set_title(f"Null max {p.max():.3f};  p = {pval:.3f}", fontsize=9)
save(fig, "fig_permutation")


# ---------------------------------------------------------------- Fig: DP privacy-utility
# AUROC vs epsilon for the main set, with the eps=inf (clip, no noise) and centralized references.
# The clip-no-noise value lives in v2_feedback_checks.csv (dp_inf_auroc); the noisy points in v2_summary.
main = summ[summ.set.str.startswith("5")].set_index("method").auroc
dp_inf = pd.read_csv(RES / "v2_feedback_checks.csv").dp_inf_auroc.mean()
rows = [("inf", dp_inf),
        ("10", main.get("DP-FedAvg, eps=10")), ("3", main.get("DP-FedAvg, eps=3")),
        ("1", main.get("DP-FedAvg, eps=1"))]
rows = [(k, v) for k, v in rows if pd.notna(v)]
xs = list(range(len(rows)))
fig, ax = plt.subplots(figsize=(5.0, 3.0))
ax.plot(xs, [v for _, v in rows], "o-", color="#2a9d8f", lw=1.8, ms=6)
ax.axhline(main["Centralized"], ls=":", color="k", lw=1.2, label=f"Centralized ({main['Centralized']:.3f})")
ax.set_xticks(xs, [("No noise" if k == "inf" else f"\u03b5 = {k}") for k, _ in rows])
ax.set_xlabel("Stronger privacy / more noise \u2192")
ax.set_ylabel("AUROC")
ax.legend(fontsize=8)
for x, (_, v) in zip(xs, rows):
    ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
save(fig, "fig_dp_tradeoff")


# ---------------------------------------------------------------- Fig: feature-group ladder
# Centralized AUROC as each nested predictor group is added.
order = ["1 gestational age", "2 + age, gravida, height, urban",
         "3 + weight, BMI, blood pressure, pulse", "4 + care history, symptoms, education, region",
         "5 + earlier Hb on record (main model)"]
short = ["Gestational\nage", "+ age, gravida,\nheight, urban", "+ visit\nmeasurements",
         "+ history,\nsymptoms, region", "+ earlier Hb\n(main)"]
cen_by_set = summ[summ.method == "Centralized"].set_index("set").auroc
vals = [cen_by_set[s] for s in order]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
bars = ax.bar(range(len(vals)), vals, color="#4c78a8", width=0.62)
ax.set_ylim(0.5, max(vals) + 0.03)
ax.axhline(0.5, ls="--", color="grey", lw=1)
ax.set_xticks(range(len(vals)), short, fontsize=7)
ax.set_ylabel("Centralized AUROC")
for b, v in zip(bars, vals):
    ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                xytext=(0, 3), ha="center", fontsize=7.5)
save(fig, "fig_feature_ladder")


# ---------------------------------------------------------------- Fig: calibration (pred vs obs Hb)
# Held-out predicted vs observed mean Hb per wave and region, from the region-transfer / temporal tables.
rt = pd.read_csv(RES / "v2_region_transfer.csv")
fig, ax = plt.subplots(figsize=(4.2, 4.2))
lims = [10.4, 11.6]
ax.plot(lims, lims, ls=":", color="grey", lw=1.2)
ax.scatter(rt.obs_hb, rt.pred_hb, s=45, color="#c75c3c", zorder=3)
for _, r in rt.iterrows():
    ax.annotate(str(r.region).split("-")[0], (r.obs_hb, r.pred_hb), textcoords="offset points",
                xytext=(5, 2), fontsize=7)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_aspect("equal")
ax.set_xlabel("Observed mean Hb (g/dL)")
ax.set_ylabel("Predicted mean Hb (g/dL)")
ax.set_title("Calibration: held-out region (predicted vs observed)", fontsize=8.5)
save(fig, "fig_calibration")


# ---------------------------------------------------------------- Fig: federated setup schematic
# 12 clients (3 waves x 4 regions) send weight updates to a server; only weights move, never rows.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

pc = pd.read_csv(RES / "v2_perclient.csv")  # client, n, ...
reg_order = ["Java", "Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]
reg_abbr = {"Java": "Jv", "Sumatra": "Sm", "Bali-NusaTenggara": "BN", "Kalimantan-Sulawesi-East": "KS"}
size = {str(r.client): int(r.n) for _, r in pc.iterrows()}

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.set_xlim(0, 14); ax.set_ylim(0, 11)
ax.axis("off")
ax.margins(0)

CW, CH = 1.5, 0.78          # client box width / height
cols_x = [2.3, 5.5, 8.5, 11.7]   # 4 region columns, kept well inside [0,14]
rows_y = [5.0, 3.3, 1.6]         # 3 wave rows
sx, sy = 7.0, 9.1                # server centre

# title label (centred, fully inside the canvas)
ax.text(7.0, 10.5, "12 clients  =  3 waves \u00d7 4 regions", ha="center", va="center",
        fontsize=9, fontweight="bold")

# server box
srv = FancyBboxPatch((sx - 2.1, sy - 0.6), 4.2, 1.2, boxstyle="round,pad=0.06,rounding_size=0.12",
                     linewidth=1.3, edgecolor="#1b4a8b", facecolor="#dce6f2")
ax.add_patch(srv)
ax.text(sx, sy + 0.16, "Central server", ha="center", va="center", fontsize=9.5, fontweight="bold")
ax.text(sx, sy - 0.26, "averages weights by client size", ha="center", va="center", fontsize=7.5)

ax.text(sx, 7.65, "\u2191 weight updates only (no patient rows)", ha="center", fontsize=8, color="#444")

# 12 client boxes
waves = ["IFLS3", "IFLS4", "IFLS5"]
for row, wave in enumerate(waves):
    for col, reg in enumerate(reg_order):
        n = size.get(f"{wave} {reg}", 0)
        x, y = cols_x[col], rows_y[row]
        cb = FancyBboxPatch((x - CW / 2, y - CH / 2), CW, CH, boxstyle="round,pad=0.03,rounding_size=0.08",
                            linewidth=0.9, edgecolor="#2a7d6f", facecolor="#e7f3f0")
        ax.add_patch(cb)
        ax.text(x, y, f"{reg_abbr[reg]} {wave[-1]}\n{n} women", ha="center", va="center", fontsize=6.6)
        ax.add_patch(FancyArrowPatch((x, y + CH / 2), (sx + (x - sx) * 0.10, sy - 0.65),
                                     arrowstyle="-|>", mutation_scale=8, lw=0.5,
                                     color="#9aa6b2", shrinkA=0, shrinkB=2, alpha=0.8))

# region legend row (so abbreviations are explained inside the figure)
ax.text(7.0, 0.55, "Jv Java   Sm Sumatra   BN Bali-Nusa Tenggara   KS Kalimantan-Sulawesi-East",
        ha="center", fontsize=6.8, color="#555")
ax.text(7.0, 0.05, "each client trains ridge on its own women; for ridge a 26\u00d726 matrix would suffice",
        ha="center", fontsize=6.8, color="#777", style="italic")
save(fig, "fig_fl_setup")

print(f"\nAll figures in {OUT.resolve()}")
