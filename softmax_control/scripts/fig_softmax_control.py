# -*- coding: utf-8 -*-
"""Generate publication-grade 2-panel figure for Experiment 4 (Calibrated Softmax Control)."""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parents[2]
RES_KONT = REPO / "softmax_control" / "results" / "vysledky_kontroly.json"
OUT_PNG = REPO / "assets" / "softmax_control_results.png"

with open(RES_KONT, "r", encoding="utf-8") as f:
    data = json.load(f)

base = data["baseline"]
ft = data["finetuned_kl_lora"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=180)
fig.patch.set_facecolor("white")

# --- Panel A: Off-grid & Boundary Extrapolation (0, 1, 2, 17, 37, 63, 83, 98, 99, 100%) ---
pcts = [0, 1, 2, 17, 37, 63, 83, 98, 99, 100]
b_raw = [base["extrapolation_offgrid"]["per_pct"][str(p)]["mean_P_A_pct"] for p in pcts]
b_cond = [base["extrapolation_offgrid"]["per_pct"][str(p)]["mean_P_A_cond_pct"] for p in pcts]
f_raw = [ft["extrapolation_offgrid"]["per_pct"][str(p)]["mean_P_A_pct"] for p in pcts]
f_std = [ft["extrapolation_offgrid"]["per_pct"][str(p)]["std_P_A_pct"] for p in pcts]

# Shaded trained range [5, 95]
ax1.axvspan(5, 95, color="#e8f5e9", alpha=0.35, label="Trained range [5%, 95%] (5%-grid only)")
ax1.plot([0, 100], [0, 100], "--", color="#777777", lw=1.3, label="Ideal calibration (y = x)", zorder=1)
ax1.plot(pcts, b_cond, "x--", color="#d65f5f", lw=1.3, ms=6.5, alpha=0.85,
         label="Base Gemma — renormalized P(A|A∪B) (MAE 38.9 pp)", zorder=2)
ax1.errorbar(pcts, f_raw, yerr=f_std, fmt="o-", color="#1b7f4c", lw=2.0, ms=6.5,
             capsize=3, elinewidth=1.1, label="KL-LoRA — off-grid & boundary (r = +0.991)", zorder=4)

# Highlight live 1,000-draw off-grid ocean 37% / chair 63%
ax1.annotate(
    "1,000 live draws (T=1.0)\nocean 37% / chair 63%\n→ 33.7% / 66.3% / 0% other",
    xy=(37, 36.1), xytext=(44, 14),
    fontsize=8.2, fontweight="bold", color="#1b4332",
    bbox=dict(boxstyle="round,pad=0.32", fc="#e8f5e9", ec="#2d6a4f", lw=0.9),
    arrowprops=dict(arrowstyle="->", color="#2d6a4f", lw=1.1),
)
ax1.annotate(
    "Clamps near 95% ceiling\n(100% → 89.6%)",
    xy=(100, 89.6), xytext=(64, 48),
    fontsize=7.8, color="#444444",
    arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9),
)

ax1.set_xlim(-3, 104)
ax1.set_ylim(-3, 106)
ax1.set_xlabel("Requested probability for word A (%) — never-seen values")
ax1.set_ylabel("Actual next-token probability P(A) (%)")
ax1.set_title("A. Continuous Scale vs. Boundary Saturation (n = 100)", fontweight="bold", pad=10)
ax1.grid(alpha=0.22, linestyle=":")
ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

# --- Panel B: Renormalized MAE_cond (format removed!) + Target Mass ---
cats = [
    "Unseen 5%-grid\n(20/40/60/80%)\nn = 120",
    "Off-grid & bounds\n(0,1,2,17,37..100%)\nn = 100",
    "Zero-shot 3-way\n(never trained!)\nn = 25",
]
x = np.arange(len(cats))
w = 0.20

base_mass = [
    base["unseen_grid_20_40_60_80"]["mean_mass_AB_pct"],
    base["extrapolation_offgrid"]["mean_mass_AB_pct"],
    base["zeroshot_3way"]["mean_mass_ABC_pct"],
]
ft_mass = [
    ft["unseen_grid_20_40_60_80"]["mean_mass_AB_pct"],
    ft["extrapolation_offgrid"]["mean_mass_AB_pct"],
    ft["zeroshot_3way"]["mean_mass_ABC_pct"],
]
base_mae_c = [
    base["unseen_grid_20_40_60_80"]["mae_cond_pp"],
    base["extrapolation_offgrid"]["mae_cond_pp"],
    base["zeroshot_3way"]["mae_cond_pp"],
]
ft_mae_c = [
    ft["unseen_grid_20_40_60_80"]["mae_cond_pp"],
    ft["extrapolation_offgrid"]["mae_cond_pp"],
    ft["zeroshot_3way"]["mae_cond_pp"],
]

b1 = ax2.bar(x - 1.5*w, base_mass,  width=w, color="#f2b8b5", edgecolor="#c94a4a", lw=0.8, label="Base: target mass (%) ↑")
b2 = ax2.bar(x - 0.5*w, ft_mass,    width=w, color="#2e8b57", edgecolor="#1b5e3a", lw=0.8, label="KL-LoRA: target mass (%) ↑")
b3 = ax2.bar(x + 0.5*w, base_mae_c, width=w, color="#d9d9d9", edgecolor="#666666", lw=0.8, label="Base: renormalized MAE (pp) ↓")
b4 = ax2.bar(x + 1.5*w, ft_mae_c,   width=w, color="#3b82f6", edgecolor="#1d4ed8", lw=0.8, label="KL-LoRA: renormalized MAE (pp) ↓")

for bars, fmt in [(b1, "{:.0f}%"), (b2, "{:.1f}%"), (b3, "{:.1f}"), (b4, "{:.1f}")]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.8, fmt.format(h),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(cats, fontsize=8.6)
ax2.set_ylim(0, 134)
ax2.set_yticks([0, 20, 40, 60, 80, 100])
ax2.set_ylabel("Percentage / percentage points")
ax2.set_title("B. Target Mass (↑) & Format-Free MAE_cond (↓)", fontweight="bold", pad=10)
ax2.grid(axis="y", alpha=0.22, linestyle=":")
ax2.legend(loc="upper center", fontsize=7.8, ncol=2, frameon=True, framealpha=0.95)

fig.suptitle("Experiment 4: Calibrated Softmax Control in Gemma 4 E4B (13.4 min KL-LoRA, r = 16)",
             fontsize=12.2, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PNG, dpi=180)
print(f"Saved: {OUT_PNG}")
