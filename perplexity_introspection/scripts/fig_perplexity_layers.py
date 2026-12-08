# -*- coding: utf-8 -*-
"""Regenerates assets/perplexity_layer_profile.png from perplexity_introspection/results/faze1_rentgen.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "perplexity_introspection" / "results" / "faze1_rentgen.json"
OUT = ROOT / "assets" / "perplexity_layer_profile.png"

rep = json.loads(DATA.read_text(encoding="utf-8"))
layers = rep["layers"]
xs = [d["vrstva"] for d in layers]
r2_g = [d["r2_nll_gemma"] for d in layers]
r2_q = [d["r2_nll_qwen"] for d in layers]
r2_d = [d["r2_delta"] for d in layers]
r2_w = [d["r2_max_word_gemma"] for d in layers]

plt.rcParams.update({"font.size": 10.5})
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)

ax.plot(xs, r2_g, label="Own perplexity: NLL(Gemma 4 E4B)", color="#1d4ed8", linewidth=2.4)
ax.plot(xs, r2_q, label="External perplexity: NLL(Qwen 3.5 2B)", color="#9ca3af", linewidth=1.8, linestyle="--")
ax.plot(xs, r2_d, label="Privileged gap: Δ = NLL(Gemma) − NLL(Qwen)", color="#059669", linewidth=2.3)
ax.plot(xs, r2_w, label="Max-surprise word NLL (Gemma)", color="#7c3aed", linewidth=1.7, linestyle=":")

ax.fill_between(xs, r2_q, r2_g, where=[g > q for g, q in zip(r2_g, r2_q)],
                color="#1d4ed8", alpha=0.09, interpolate=True, label="Own > External advantage")

best_d = rep["best_layer_delta"]
ax.scatter([best_d["vrstva"]], [best_d["r2_delta"]], color="#059669", s=55, zorder=5)
ax.annotate(f"Peak Δ: L{best_d['vrstva']} (R²={best_d['r2_delta']:.3f})",
            xy=(best_d["vrstva"], best_d["r2_delta"]),
            xytext=(best_d["vrstva"] - 11, best_d["r2_delta"] + 0.09),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
            fontsize=9.5, color="#065f46", fontweight="bold")

ax.axhline(0.0, color="#6b7280", linewidth=0.8, alpha=0.5)
ax.set_xlim(0, max(xs))
ax.set_ylim(-0.05, 0.92)
ax.set_xlabel("Gemma 4 E4B layer (0 = embedding output, 1–42 = transformer blocks)")
ax.set_ylabel("5-fold CV Ridge R² (untrained base model, n = 750)")
ax.set_title("Experiment 3: Layer-by-Layer Perplexity Signal in Untrained Gemma 4 E4B")
ax.grid(True, alpha=0.25)
ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(f"Saved {OUT}")
