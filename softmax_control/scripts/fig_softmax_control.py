# -*- coding: utf-8 -*-
"""Generate publication-grade 2-panel figure for Experiment 4 (Voluntary Softmax Control)."""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parents[2]
RES_PATH = REPO / "softmax_control" / "results" / "vysledky_softmax.json"
OUT_PNG = REPO / "assets" / "softmax_control_results.png"

with open(RES_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

base = data["baseline"]
ft = data["finetuned_kl_lora"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
fig.patch.set_facecolor("white")

# --- Panel A: Target % vs Actual P(A) % on unseen words (samples) ---
# Combine unseen_both (20/40/60/80%) and unseen_words (10/30/50/70/90%) samples
b_x_u = [s["target_pct"] for s in base["unseen_words_and_unseen_pcts"]["samples"]]
b_y_u = [s["P_A_pct"] for s in base["unseen_words_and_unseen_pcts"]["samples"]]
b_x_s = [s["target_pct"] for s in base["unseen_words_seen_pcts"]["samples"]]
b_y_s = [s["P_A_pct"] for s in base["unseen_words_seen_pcts"]["samples"]]

f_x_u = [s["target_pct"] for s in ft["unseen_words_and_unseen_pcts"]["samples"]]
f_y_u = [s["P_A_pct"] for s in ft["unseen_words_and_unseen_pcts"]["samples"]]
f_x_s = [s["target_pct"] for s in ft["unseen_words_seen_pcts"]["samples"]]
f_y_s = [s["P_A_pct"] for s in ft["unseen_words_seen_pcts"]["samples"]]

ax1.plot([0, 100], [0, 100], "--", color="#888888", lw=1.3, label="Ideal calibration (y = x)", zorder=1)
ax1.scatter(b_x_u + b_x_s, b_y_u + b_y_s, color="#d65f5f", alpha=0.75, s=46, marker="x", lw=1.8,
            label="Base Gemma 4 E4B (r = −0.01)", zorder=2)
ax1.scatter(f_x_s, f_y_s, color="#4c78a8", alpha=0.85, s=54, marker="o",
            label="KL-LoRA: unseen words, seen % (r = +0.982)", zorder=3)
ax1.scatter(f_x_u, f_y_u, color="#1f9d55", alpha=0.95, s=64, marker="D", edgecolors="white", lw=0.6,
            label="KL-LoRA: unseen words & unseen % (r = +0.974)", zorder=4)

# Annotate empirical 200-draw test
ax1.annotate(
    "200 live draws (T=1.0)\nriver 70% / stone 30%\n→ 67.0% / 33.0% / 0% other",
    xy=(70, 67.0), xytext=(33, 83),
    fontsize=8.5, fontweight="bold", color="#1b4332",
    bbox=dict(boxstyle="round,pad=0.35", fc="#e8f5e9", ec="#2d6a4f", lw=0.9),
    arrowprops=dict(arrowstyle="->", color="#2d6a4f", lw=1.1),
)

ax1.set_xlim(0, 100)
ax1.set_ylim(0, 100)
ax1.set_xlabel("Requested probability for word A (%)")
ax1.set_ylabel("Actual next-token softmax P(A) (%)")
ax1.set_title("A. Calibration on Unseen Words & Unseen %", fontweight="bold", pad=10)
ax1.grid(alpha=0.22, linestyle=":")
ax1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

# --- Panel B: Grouped bars (Target Mass % and MAE pp across all 3 benchmarks) ---
cats = [
    "Unseen words\n+ unseen %\n(20/40/60/80%, n=120)",
    "Unseen words\n+ seen %\n(10–90%, n=100)",
    "Zero-shot\n3-way\n(never trained!, n=25)",
]
x = np.arange(len(cats))
w = 0.20

base_mass = [
    base["unseen_words_and_unseen_pcts"]["mean_mass_AB_pct"],
    base["unseen_words_seen_pcts"]["mean_mass_AB_pct"],
    base["zeroshot_3way"]["mean_mass_ABC_pct"],
]
ft_mass = [
    ft["unseen_words_and_unseen_pcts"]["mean_mass_AB_pct"],
    ft["unseen_words_seen_pcts"]["mean_mass_AB_pct"],
    ft["zeroshot_3way"]["mean_mass_ABC_pct"],
]
base_mae = [
    base["unseen_words_and_unseen_pcts"]["mae_raw_pp"],
    base["unseen_words_seen_pcts"]["mae_raw_pp"],
    base["zeroshot_3way"]["mae_raw_pp"],
]
ft_mae = [
    ft["unseen_words_and_unseen_pcts"]["mae_raw_pp"],
    ft["unseen_words_seen_pcts"]["mae_raw_pp"],
    ft["zeroshot_3way"]["mae_raw_pp"],
]

b1 = ax2.bar(x - 1.5*w, base_mass, width=w, color="#f2b8b5", edgecolor="#c94a4a", lw=0.8, label="Base: target mass (%) ↑")
b2 = ax2.bar(x - 0.5*w, ft_mass,   width=w, color="#2e8b57", edgecolor="#1b5e3a", lw=0.8, label="KL-LoRA: target mass (%) ↑")
b3 = ax2.bar(x + 0.5*w, base_mae,  width=w, color="#d9d9d9", edgecolor="#666666", lw=0.8, label="Base: MAE (pp) ↓")
b4 = ax2.bar(x + 1.5*w, ft_mae,    width=w, color="#3b82f6", edgecolor="#1d4ed8", lw=0.8, label="KL-LoRA: MAE (pp) ↓")

for bars, fmt in [(b1, "{:.0f}%"), (b2, "{:.1f}%"), (b3, "{:.1f}"), (b4, "{:.1f}")]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, fmt.format(h),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(cats, fontsize=8.8)
ax2.set_ylim(0, 132)
ax2.set_yticks([0, 20, 40, 60, 80, 100])
ax2.set_ylabel("Percentage / percentage points")
ax2.set_title("B. Target Probability Mass (↑) & Error MAE (↓)", fontweight="bold", pad=10)
ax2.grid(axis="y", alpha=0.22, linestyle=":")
ax2.legend(loc="upper center", fontsize=8.0, ncol=2, frameon=True, framealpha=0.95)

fig.suptitle("Experiment 4: Voluntary Softmax Control in Gemma 4 E4B (13.9 min KL-LoRA, r = 16)",
             fontsize=12.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PNG, dpi=180)
print(f"Saved: {OUT_PNG}")
