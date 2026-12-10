import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(ROOT, "outputs", "results_summary.json"), encoding="utf-8") as f:
    R = json.load(f)

central = R["central"]
mc = R["mc"]
COL = {
    "BAU": "#4D4D4D",
    "REMUN": "#2166AC",
    "CAREER": "#1B7837",
    "RETURN": "#762A83",
    "TRAINING": "#D95F02",
    "COMBINED": "#B2182B",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

# Figure 1
years = np.array(central["trajectories"]["years"], dtype=float)
bau = np.array(central["trajectories"]["BAU"], dtype=float)
obs = {int(k): float(v) for k, v in central["observed"].items()}
q = mc["diagnostics"]["trajectory_quantiles"]
qy = np.array(q["years"], dtype=float)
q05 = np.array(q["q05"], dtype=float)
q95 = np.array(q["q95"], dtype=float)
m = qy >= 2024

fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.scatter([y for y in obs if y >= 2017], [obs[y] for y in obs if y >= 2017],
           s=18, color="black", zorder=5, label="Observed (2017–2024)")
ax.scatter([2010], [obs[2010]], s=22, facecolor="white", edgecolor="black",
           zorder=5, label="WHO estimate, 2010 (anchor)")
mask = years <= 2024
ax.plot(years[mask], bau[mask], color="#2166AC", lw=1.7, label="Retrospective fit")
ax.plot(years[~mask], bau[~mask], color="#2166AC", lw=1.7, ls="--", label="Baseline projection")
ax.fill_between(qy[m], q05[m], q95[m], color="#2166AC", alpha=0.14, lw=0,
                label="90% simulation interval")
ax.axvline(2024, color="grey", lw=0.7, ls=":")
ax.set_ylabel("Physicians in practice")
ax.set_xlabel("Year")
ax.set_xlim(2009, 2040)
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
save(fig, "Fig1")

# Figure 2
grid = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "identifiability_grid.csv"))
grid = grid[grid["feasible"]]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

piv = grid.pivot(index="g_scale", columns="sigma", values="rmse")
im = axes[0].pcolormesh(piv.columns, piv.index, piv.values, shading="auto", cmap="viridis_r")
axes[0].contour(piv.columns, piv.index, piv.values, levels=[301.7],
                colors="white", linewidths=1.0, linestyles="--")
axes[0].scatter([0.23], [1.60], marker="*", s=90, color="white", edgecolor="black", zorder=5,
                label="Best fit")
axes[0].scatter([0.55], [1.0], marker="o", s=35, color="#B2182B", edgecolor="white", zorder=5,
                label="Central")
axes[0].set_xlabel("Pipeline retention, σ")
axes[0].set_ylabel("Medical graduate output multiplier")
axes[0].set_title("A. Retrospective fit", loc="left")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
cb.set_label("RMSE (physicians)", fontsize=7)

piv2 = grid.pivot(index="g_scale", columns="sigma", values="emig_total_2024")
cs = axes[1].pcolormesh(piv2.columns, piv2.index, piv2.values, shading="auto", cmap="YlOrRd")
axes[1].contour(piv2.columns, piv2.index, piv2.values, levels=[196, 658],
                colors="black", linewidths=0.6, linestyles=":")
axes[1].set_xlabel("Pipeline retention, σ")
axes[1].set_ylabel("Medical graduate output multiplier")
axes[1].set_title("B. Annual emigration, 2024 (φ = 0.50)", loc="left")
cb2 = fig.colorbar(cs, ax=axes[1], fraction=0.046, pad=0.02)
cb2.set_label("Physicians per year", fontsize=7)
fig.tight_layout()
save(fig, "Fig2")

# Figure 3
fig = plt.figure(figsize=(7.4, 3.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
mask = years >= 2024
ax.fill_between(qy[qy >= 2024], q05[qy >= 2024], q95[qy >= 2024],
                color="#4D4D4D", alpha=0.12, lw=0, label="Baseline 90% interval")
labels = {
    "BAU": "Business as usual",
    "REMUN": "Remuneration",
    "CAREER": "Career",
    "RETURN": "Return",
    "TRAINING": "Graduate output",
    "COMBINED": "Combined",
}
for k in ["BAU", "REMUN", "CAREER", "RETURN", "TRAINING", "COMBINED"]:
    ax.plot(years[mask], np.array(central["trajectories"][k])[mask],
            color=COL[k], lw=1.8 if k != "BAU" else 1.6,
            ls="--" if k == "BAU" else "-", label=labels[k])
ax.set_xlim(2024, 2040)
ax.set_xlabel("Year")
ax.set_ylabel("Physicians in practice")
ax.set_title("A. Policy scenarios", loc="left")
ax.legend(frameon=False, fontsize=6.4, ncol=2, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax2 = fig.add_subplot(gs[0, 1])
be_grid = pd.read_csv(os.path.join(ROOT, "outputs", "tables", "breakeven_grid.csv"), index_col=0)
rs = np.array([float(c) for c in be_grid.columns])
ts = np.array([float(i) for i in be_grid.index])
cs = ax2.contourf(rs * 100, ts * 100, be_grid.values, levels=16, cmap="RdYlBu")
lines = ax2.contour(rs * 100, ts * 100, be_grid.values,
                    levels=[16000, 18000, 20000, 22000, 24000],
                    colors="black", linewidths=0.5)
ax2.clabel(lines, fmt="%d", fontsize=5.5, inline=True)
ax2.plot([0], [30], marker="o", color="#2166AC", ms=5, label="Graduate output +30%")
ax2.plot([30], [0], marker="o", color="#B2182B", ms=5, label="Retention −30%")
ax2.axhline(30, color="grey", lw=0.5, ls=":")
ax2.axvline(19.4, color="#B2182B", lw=0.8, ls="--")
ax2.text(21, 62, "19.4%", fontsize=7, color="#B2182B")
# the 2025 decision: +30% output, against the retention reduction that would match it
ax2.plot([19.4], [30], marker="x", color="black", ms=6.5, mew=1.4, zorder=5,
         label="2025 decision and its equivalent")
ax2.annotate("2025 admissions +30%", xy=(19.4, 30), xytext=(24, 12), fontsize=6.2,
             arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
ax2.set_xlabel("Reduction in emigration (%)")
ax2.set_ylabel("Medical graduate output expansion (%)")
ax2.set_xlim(-2, 52)
ax2.set_ylim(-2, 102)
ax2.set_title("B. Break-even", loc="left")
cb = fig.colorbar(cs, ax=ax2, fraction=0.046, pad=0.02)
cb.set_label("Physicians in 2040", fontsize=7)
fig.tight_layout()
save(fig, "Fig3")

print("Figures written to", OUT)
